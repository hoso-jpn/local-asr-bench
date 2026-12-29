#!/usr/bin/env python3
"""速さと電力を測る。結果は 1 回ごとに JSONL へ 1 行ずつ足す。

  bench_speed.py idle  <作業フォルダ> <出力 JSONL>
  bench_speed.py cold  <作業フォルダ> <出力 JSONL> <gpu|cpu> <モデル> <スレッド数> <0|1 キャッシュ>
  bench_speed.py warm  <作業フォルダ> <出力 JSONL> <gpu|cpu> <モデル> <スレッド数> <D の先頭から何秒か。0 は全部> <回の名前> [--settle] [--need-rapl]

- Warm：新しいサーバーを起動し、準備運転（短い音声 2 回と、D でいちばん長い区切り 1 回）のあと、D の区切りを先頭から 1 本ずつ送る。
  最初の区切りを送ってから、最後の区切りの文が返るまでを測る。応答は本文だけ（json）
- 記録は別のプロセスで取る：GPU の電力（NVML の積算）、CPU パッケージの電力（RAPL、一周を補正）、VRAM・RAM の最大、PCIe の転送量、
  動いていたスレッドがどの論理 CPU にいたか、システム全体の CPU 使用率
- 読めなかったものは null。推測で埋めない
"""
import csv
import ctypes
import json
import mmap
import multiprocessing as mp
import os
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import pynvml

sys.path.insert(0, str(Path(__file__).parent))
from run_crispasr import MODELS, post  # noqa: E402

RAPL = Path("/sys/class/powercap/intel-rapl:0")
COLD_WAV = "9552781918205264174.wav"
PORT = 18300
LIMIT_S = 1800  # 本計測で 1 回がこれを超えたら止める


def rapl():
    try:
        return int((RAPL / "energy_uj").read_text())
    except OSError:
        return None


def rapl_range():
    try:
        return int((RAPL / "max_energy_range_uj").read_text())
    except OSError:
        return None


def nvml():
    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetHandleByIndex(0)


def gpu_state(g):
    procs = pynvml.nvmlDeviceGetComputeRunningProcesses(g) + pynvml.nvmlDeviceGetGraphicsRunningProcesses(g)
    names = {}
    for p in procs:
        try:
            names[p.pid] = Path(os.readlink(f"/proc/{p.pid}/exe")).name
        except OSError:
            try:
                names[p.pid] = Path(f"/proc/{p.pid}/comm").read_text().strip()
            except OSError:
                names[p.pid] = "?"
    return {"pstate": pynvml.nvmlDeviceGetPerformanceState(g), "util": pynvml.nvmlDeviceGetUtilizationRates(g).gpu,
            "watt": round(pynvml.nvmlDeviceGetPowerUsage(g) / 1000, 1), "temp": pynvml.nvmlDeviceGetTemperature(g, 0), "procs": sorted(names.values())}


def settle(g, sec=30, limit=300):
    """P8・使用率 0 % が sec 秒続くまで待つ。落ち着かなければ止める"""
    t0 = calm = time.perf_counter()
    while time.perf_counter() - calm < sec:
        if pynvml.nvmlDeviceGetPerformanceState(g) != 8 or pynvml.nvmlDeviceGetUtilizationRates(g).gpu > 0:
            calm = time.perf_counter()
        if time.perf_counter() - t0 > limit:
            raise SystemExit(f"GPU が {limit} 秒待っても P8・使用率 0 % に落ち着かない。測らずに止める: {gpu_state(g)}")
        time.sleep(0.25)
    return round(time.perf_counter() - t0, 1)


def stat():
    v = list(map(int, open("/proc/stat").readline().split()[1:9]))
    return sum(v), v[3] + v[4]


def monitor(pid, go, stop, q):
    g = nvml()
    tick = os.sysconf("SC_CLK_TCK")

    def cpu_s():
        f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) / tick

    go.wait()
    e0, c0, s0, t0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(g), cpu_s(), stat(), time.perf_counter()
    last, wrap, used, r_t = rapl(), rapl_range(), 0, t0
    first = last
    cores, vram, util, rx, tx, ps, n = Counter(), 0, [], [], [], Counter(), 0
    done = False
    while not done:
        done = stop.wait(0.1)  # 止める合図のあと、最後にもう一度読む
        now = rapl()
        if now is not None and last is not None:
            used += now - last if now >= last else now - last + wrap
            last, r_t = now, time.perf_counter()
        if done:
            break
        n += 1
        try:
            for t in os.listdir(f"/proc/{pid}/task"):
                f = open(f"/proc/{pid}/task/{t}/stat").read().rsplit(")", 1)[1].split()
                if f[0] == "R":
                    cores[int(f[36])] += 1
        except OSError:
            pass
        if n % 2 == 0:
            util.append(pynvml.nvmlDeviceGetUtilizationRates(g).gpu)
            ps[pynvml.nvmlDeviceGetPerformanceState(g)] += 1
            rx.append(pynvml.nvmlDeviceGetPcieThroughput(g, pynvml.NVML_PCIE_UTIL_RX_BYTES) / 1024)
            tx.append(pynvml.nvmlDeviceGetPcieThroughput(g, pynvml.NVML_PCIE_UTIL_TX_BYTES) / 1024)
            vram = max([vram] + [p.usedGpuMemory or 0 for p in pynvml.nvmlDeviceGetComputeRunningProcesses(g) if p.pid == pid])
    t1, e1, c1, s1 = time.perf_counter(), pynvml.nvmlDeviceGetTotalEnergyConsumption(g), cpu_s(), stat()
    mean = lambda v: round(sum(v) / len(v), 1) if v else None
    q.put({"mon_s": round(t1 - t0, 3), "gpu_w": round((e1 - e0) / 1000 / (t1 - t0), 1), "gpu_util_mean": mean(util),
           "pstates": dict(ps), "pcie_rx_mb_s": mean(rx), "pcie_tx_mb_s": mean(tx), "pcie_rx_max": round(max(rx), 1) if rx else None, "pcie_tx_max": round(max(tx), 1) if tx else None,
           "pcie_gen": pynvml.nvmlDeviceGetCurrPcieLinkGeneration(g), "pcie_width": pynvml.nvmlDeviceGetCurrPcieLinkWidth(g),
           "gpu_mem_mib": round(vram / 2 ** 20), "cpu_w": round(used / 1e6 / (r_t - t0), 1) if first is not None else None,
           "cpu_cores_used": round((c1 - c0) / (t1 - t0), 2), "system_cpu_pct": round(100 * (1 - (s1[1] - s0[1]) / (s1[0] - s0[0])), 1),
           "other_cores_used": round(((s1[0] - s0[0]) - (s1[1] - s0[1])) / tick / (t1 - t0) - (c1 - c0) / (t1 - t0), 2),  # 送る側・記録係・常駐の処理
           "logical_cpus": {str(k): v for k, v in sorted(cores.items())}})


class Server:
    def __init__(self, work, model, device, threads, log):
        backend, mfile = MODELS[model]
        self.weights = work / "models" / mfile
        cmd = [str(work / f"build-{'cuda' if device == 'gpu' else 'cpu'}/bin/crispasr"), "--server", "--host", "127.0.0.1", "--port", str(PORT),
               "--backend", backend, "-m", str(self.weights), "-l", "ja", "-t", str(threads), "-tp", "0", "-nf", "-bo", "1"]
        self.fields = {"language": "ja", "temperature": "0", "response_format": "json", "no_fallback": "true"}
        if backend == "cohere_v2":
            cmd += ["--transcript-mode", "verbatim"]
        if backend == "whisper":
            self.fields["no_timestamps"] = "true"
        if device == "cpu":
            cmd.append("-ng")
        self.env = {**os.environ, "GGML_CUDA_PDL": "0", **({"CRISPASR_HAAS_MODE": "verbatim"} if backend == "haas" else {})}
        self.cmd, self.log = cmd, log

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.proc = subprocess.Popen(self.cmd, stdout=open(self.log, "w"), stderr=subprocess.STDOUT, env=self.env)
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except OSError:
                pass
            if self.proc.poll() is not None or time.perf_counter() - self.t0 > 600:
                self.proc.kill()
                raise SystemExit(f"サーバーが起動しない: {self.log}")
            time.sleep(0.005)
        self.ready = time.perf_counter() - self.t0
        return self

    def ask(self, wav):
        return post(f"http://127.0.0.1:{PORT}/v1/audio/transcriptions", wav, self.fields).get("text", "")

    def __exit__(self, *_):
        self.proc.terminate()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def set_cache(path, want):
    fd = os.open(path, os.O_RDONLY)
    if want:
        while os.read(fd, 1 << 24):
            pass
    else:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def cached_pct(path):
    n, fd = os.path.getsize(path), os.open(path, os.O_RDONLY)
    libc = ctypes.CDLL(None)
    libc.mmap.restype, libc.mmap.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    p, pages = libc.mmap(None, n, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0), (n + 4095) // 4096
    vec = (ctypes.c_ubyte * pages)()
    libc.mincore(ctypes.c_void_p(p), ctypes.c_size_t(n), vec)
    libc.munmap(ctypes.c_void_p(p), ctypes.c_size_t(n))
    os.close(fd)
    return round(100 * sum(b & 1 for b in vec) / pages, 1)


def main():
    mode, work, out = sys.argv[1], Path(sys.argv[2]).expanduser(), Path(sys.argv[3]).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    g = nvml()
    row = {"mode": mode, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if mode == "idle":
        row["before"] = gpu_state(g)
        row["waited_s"] = settle(g)
        r0, e0, s0, t0, w, bad = rapl(), pynvml.nvmlDeviceGetTotalEnergyConsumption(g), stat(), time.perf_counter(), [], 0
        while time.perf_counter() - t0 < 60:
            w.append(pynvml.nvmlDeviceGetPowerUsage(g) / 1000)
            bad += pynvml.nvmlDeviceGetPerformanceState(g) != 8 or pynvml.nvmlDeviceGetUtilizationRates(g).gpu > 0
            time.sleep(0.5)
        r1, s1, wall = rapl(), stat(), time.perf_counter() - t0
        used = None if r0 is None else (r1 - r0 if r1 >= r0 else r1 - r0 + rapl_range())
        row.update(seconds=round(wall, 1), gpu_w=round(sum(w) / len(w), 1), gpu_w_min=min(w), gpu_w_max=max(w), samples=len(w), samples_not_idle=bad,
                   cpu_w=None if used is None else round(used / 1e6 / wall, 1), system_cpu_pct=round(100 * (1 - (s1[1] - s0[1]) / (s1[0] - s0[0])), 2), after=gpu_state(g))
    else:
        device, model, threads = sys.argv[4], sys.argv[5], int(sys.argv[6])
        row.update(device=device, model=model, threads=threads)
        srv = Server(work, model, device, threads, out.parent / f"server_{mode}_{device}_{model}_{threads}.log")
        short = work / "data/fleurs/wav16" / COLD_WAV
        if mode == "cold":
            if device == "gpu":
                row["waited_s"] = settle(g, 5)
            set_cache(srv.weights, sys.argv[7] == "1")
            row["weights_cached_pct"] = cached_pct(srv.weights)
            with srv:
                text = srv.ask(short)
                row.update(ready_s=round(srv.ready, 3), first_text_s=round(time.perf_counter() - srv.t0, 3), got_text=bool(text.strip()))
        else:
            until, name = float(sys.argv[7]), sys.argv[8]
            if "--need-rapl" in sys.argv and rapl() is None:
                raise SystemExit("CPU の電力（RAPL）が読めない。測らずに止める")
            seg = [(r["file"], float(r["end"]), float(r["length_s"])) for r in csv.DictReader(open(work / "data/d/seg/segments.tsv", encoding="utf-8"), delimiter="\t")]
            longest = max(seg, key=lambda s: s[2])[0]
            whole = json.loads((work / "data/d/seg/vad.json").read_text())["duration_s"]
            if until:  # 終わりの時刻が、いちばん近い区切りまで
                seg = seg[:min(range(len(seg)), key=lambda i: abs(seg[i][1] - until)) + 1]
            row.update(run=name, segments=len(seg), audio_s=round(seg[-1][1] if until else whole, 3), chunks_s=round(sum(s[2] for s in seg), 3))
            if "--settle" in sys.argv:
                row["waited_s"] = settle(g)
            row["gpu_before"] = gpu_state(g)
            set_cache(srv.weights, True)
            folder = work / "data/d/seg"
            with srv:
                for w in (short, short, folder / longest):
                    srv.ask(w)
                go, stop, q = mp.Event(), mp.Event(), mp.Queue()
                p = mp.Process(target=monitor, args=(srv.proc.pid, go, stop, q))
                p.start()
                time.sleep(0.5)
                go.set()
                time.sleep(0.05)
                chars, lap, cut = 0, [], False
                t0 = time.perf_counter()
                for f, _, _ in seg:
                    a = time.perf_counter()
                    chars += len(srv.ask(folder / f))
                    lap.append(round(time.perf_counter() - a, 4))
                    if time.perf_counter() - t0 > LIMIT_S:
                        cut = True
                        break
                wall = time.perf_counter() - t0
                stop.set()
                m = q.get(timeout=30)
                p.join()
                rss = next(int(x.split()[1]) // 1024 for x in open(f"/proc/{srv.proc.pid}/status") if x.startswith("VmHWM"))
                on_gpu = srv.proc.pid in [x.pid for x in pynvml.nvmlDeviceGetComputeRunningProcesses(g)]
            row.update(wall_s=round(wall, 3), done=len(lap), cut_off=cut, rtf=None if cut else round(wall / row["audio_s"], 5),
                       rtf_chunks=None if cut else round(wall / row["chunks_s"], 5), chars=chars, rss_peak_mib=rss, server_on_gpu=on_gpu, ready_s=round(srv.ready, 3), **m, laps=lap)
            assert on_gpu == (device == "gpu"), "GPU の使い方が想定と違う"
    with open(out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k not in ("laps", "logical_cpus", "chars")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
