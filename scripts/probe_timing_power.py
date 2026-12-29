#!/usr/bin/env python3
"""読み込みと推論を分けて測れるか、電力と PCIe を読めるかを確かめる。

- OS のキャッシュに重みがある場合／無い場合の両方で、起動〜受付開始と 1 本目・2 本目以降の時間を測る
  （キャッシュは posix_fadvise(DONTNEED) で落とす。root は要らない。残りは mincore で確かめる）
- 推論中の GPU 電力・使用率・PCIe 転送量を NVML で、サーバーの CPU 使用時間を /proc で読む
- RAPL が読めれば CPU パッケージの電力も出す。読めなければ null
使い方: python probe_timing_power.py <作業フォルダ> <出力 JSON> <gpu|cpu> [<モデル> ...]
（モデルを書かなければ、待機電力だけを測り直す）
"""
import ctypes
import csv
import json
import mmap
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pynvml

sys.path.insert(0, str(Path(__file__).parent))
from run_crispasr import MODELS, post  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RAPL = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
work, out, device, names = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
os.environ.setdefault("GGML_CUDA_PDL", "0")  # run_crispasr.py と同じ
pynvml.nvmlInit()
gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]


def cached_ratio(path):
    n = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    p = libc.mmap(None, n, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    pages = (n + 4095) // 4096
    vec = (ctypes.c_ubyte * pages)()
    libc.mincore(ctypes.c_void_p(p), ctypes.c_size_t(n), vec)
    libc.munmap(ctypes.c_void_p(p), ctypes.c_size_t(n))
    os.close(fd)
    return sum(b & 1 for b in vec) / pages


def set_cache(path, want):
    fd = os.open(path, os.O_RDONLY)
    if want:
        while os.read(fd, 1 << 24):
            pass
    else:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def rapl():
    try:
        return int(RAPL.read_text())
    except OSError:
        return None


def cpu_seconds(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def idle_power(settle=30, sec=60):
    """GPU が落ち着いてから待機電力を測る。

    使用率 0 %・省電力の状態（P8）が settle 秒続いてから、sec 秒の平均を取る。
    直前の処理のクロックが下がりきる前に測ると、高く出る（最初の版は 129 W になっていた）。
    """
    calm, t0 = time.perf_counter(), time.perf_counter()
    while time.perf_counter() - calm < settle:
        if pynvml.nvmlDeviceGetPerformanceState(gpu) != 8 or pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu > 0:
            calm = time.perf_counter()
        if time.perf_counter() - t0 > 600:
            return {"error": "600 秒待っても落ち着かなかった"}
        time.sleep(0.5)
    waited, v, busy = time.perf_counter() - t0, [], 0
    r0, a = rapl(), time.perf_counter()
    while time.perf_counter() - a < sec:
        v.append(pynvml.nvmlDeviceGetPowerUsage(gpu) / 1000)
        busy += pynvml.nvmlDeviceGetPerformanceState(gpu) != 8
        time.sleep(0.5)
    r1, wall = rapl(), time.perf_counter() - a
    return {"gpu_w_mean": round(sum(v) / len(v), 1), "gpu_w_min": round(min(v), 1), "gpu_w_max": round(max(v), 1),
            "samples_not_p8": busy, "samples": len(v), "seconds": round(wall, 1), "waited_s": round(waited, 1),
            "cpu_package_w": round((r1 - r0) / 1e6 / wall, 1) if r0 is not None and r1 > r0 else None}


with open(REPO / "public/results/sample100.tsv", encoding="utf-8", newline="") as fh:
    files = [str(work / "data/fleurs/wav16" / r["file"]) for r in csv.DictReader(fh, delimiter="\t")]
res = {"idle": idle_power(), "rapl_readable": rapl() is not None, "runs": []}
for name in names:
    backend, mfile = MODELS[name]
    model = work / "models" / mfile
    for cached in (False, True):
        set_cache(model, cached)
        ratio = cached_ratio(model)
        build = "cuda" if device == "gpu" else "cpu"
        cmd = [str(work / f"build-{build}/bin/crispasr"), "--server", "--port", "18090", "--backend", backend, "-m", str(model),
               "-l", "ja", "-t", "16", "-tp", "0", "-nf", "-bo", "1"]
        fields = {"language": "ja", "temperature": "0", "response_format": "json"}
        if backend == "whisper":
            fields["no_timestamps"] = "true"
        if device == "cpu":
            cmd.append("-ng")
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            while True:
                try:
                    urllib.request.urlopen("http://127.0.0.1:18090/health", timeout=2).read()
                    break
                except OSError:
                    if proc.poll() is not None:
                        raise SystemExit(f"{name}: server exited")
                    time.sleep(0.005)
            ready = time.perf_counter() - t0
            url = "http://127.0.0.1:18090/v1/audio/transcriptions"
            t = []
            for _ in range(4):
                a = time.perf_counter()
                post(url, files[0], fields)
                t.append(time.perf_counter() - a)
            row = {"model": name, "device": device, "weights_cached_before": round(ratio, 3), "ready_s": round(ready, 3),
                   "first_s": round(t[0], 3), "warm_s": round(sorted(t[1:])[1], 3),
                   "cold_to_first_text_s": round(ready + t[0], 3)}
            if cached:  # 電力などは、キャッシュありの回で 1 度だけ
                s = {"w": [], "util": [], "rx": [], "tx": []}
                stop = threading.Event()

                def sample():
                    while not stop.is_set():
                        s["w"].append(pynvml.nvmlDeviceGetPowerUsage(gpu) / 1000)
                        s["util"].append(pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu)
                        s["rx"].append(pynvml.nvmlDeviceGetPcieThroughput(gpu, pynvml.NVML_PCIE_UTIL_RX_BYTES) / 1024)
                        s["tx"].append(pynvml.nvmlDeviceGetPcieThroughput(gpu, pynvml.NVML_PCIE_UTIL_TX_BYTES) / 1024)
                        stop.wait(0.05)

                th = threading.Thread(target=sample)
                e0, c0, r0, a = pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu), cpu_seconds(proc.pid), rapl(), time.perf_counter()
                th.start()
                for f in files if device == "gpu" else files[:10]:
                    post(url, f, fields)
                wall = time.perf_counter() - a
                stop.set()
                th.join()
                e1, r1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu), rapl()
                m = lambda x: round(sum(x) / len(x), 1)  # noqa: E731
                row.update(run_s=round(wall, 2), gpu_w_mean_sampled=m(s["w"]), gpu_w_mean_energy=round((e1 - e0) / 1000 / wall, 1),
                           gpu_util_mean=m(s["util"]), pcie_rx_mb_s=m(s["rx"]), pcie_tx_mb_s=m(s["tx"]),
                           pcie_gen=pynvml.nvmlDeviceGetCurrPcieLinkGeneration(gpu), pcie_width=pynvml.nvmlDeviceGetCurrPcieLinkWidth(gpu),
                           cpu_cores_used=round((cpu_seconds(proc.pid) - c0) / wall, 2),
                           cpu_w=round((r1 - r0) / 1e6 / wall, 1) if r0 is not None and r1 > r0 else None)
            res["runs"].append(row)
            print(json.dumps(row), flush=True)
        finally:
            proc.terminate()
            proc.wait(20)
if out.exists():
    old = json.loads(out.read_text())
    res["runs"] = [r for r in old["runs"] if (r["model"], r["device"]) not in {(n, device) for n in names}] + res["runs"]
out.write_text(json.dumps(res, indent=1) + "\n")
