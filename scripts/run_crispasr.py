#!/usr/bin/env python3
"""CrispASR のサーバーを起動し、音声を 1 本ずつ順に送って、本文と時間を JSONL に残す。

- 読み込み時間（起動〜/health が ok になるまで）と、推論時間（1 本ごと）を分けて測る
- サーバーは 127.0.0.1 だけで待ち受け、終わったら必ず止める
- 日本語固定・貪欲法・温度 0・温度フォールバックなし・verbatim・VAD なし

使い方:
  run_crispasr.py --work ~/asr-bench-work --model nano --device gpu --out out.jsonl a.wav b.wav ...
  run_crispasr.py ... --list sample100.tsv --audio-dir ~/asr-bench-work/data/fleurs/wav16
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import wave
from pathlib import Path

MODELS = {
    "whisper": ("whisper", "ggml-large-v3-turbo.bin"),
    "cohere": ("cohere_v2", "cohere-transcribe-2-f16.gguf"),
    "nano": ("cohere_v2", "cohere-transcribe-2-nano-f16.gguf"),
    "haas": ("haas", "haas-ja-v1.5-f16.gguf"),
    "qwen3": ("qwen3", "qwen3-asr-1.7b-f16.gguf"),
}


def post(url, path, fields):
    b = uuid.uuid4().hex
    body = b""
    for k, v in fields.items():
        body += f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    body += (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
             "Content-Type: audio/wav\r\n\r\n").encode() + Path(path).read_bytes() + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(url, body, {"Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def gpu_mem(pid):
    p = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    for line in p.stdout.splitlines():
        a = [x.strip() for x in line.split(",")]
        if a[0] == str(pid):
            return int(a[1])
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--model-file", type=Path, help="既定の F16 以外を使うとき")
    ap.add_argument("--device", choices=["gpu", "cpu"], required=True)
    ap.add_argument("--build", choices=["cpu", "cuda"], help="既定は device に合わせる")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--list", type=Path)
    ap.add_argument("--audio-dir", type=Path)
    ap.add_argument("--field", action="append", default=[], help="key=value を追加で送る（ヒントなど）")
    ap.add_argument("--server-arg", action="append", default=[])
    ap.add_argument("--env", action="append", default=[], help="サーバーだけに渡す環境変数 KEY=VALUE")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()

    files = list(a.files)
    if a.list:
        with open(a.list, encoding="utf-8", newline="") as fh:
            files += [str(a.audio_dir / r["file"]) for r in csv.DictReader(fh, delimiter="\t")]
    backend, mfile = MODELS[a.model]
    model = a.model_file or a.work / "models" / mfile
    build = a.build or ("cuda" if a.device == "gpu" else "cpu")
    cmd = [str(a.work / f"build-{build}/bin/crispasr"), "--server", "--host", "127.0.0.1", "--port", str(a.port),
           "--backend", backend, "-m", str(model), "-l", "ja", "-t", str(a.threads), "-tp", "0", "-nf", "-bo", "1", "-v"]
    if backend == "cohere_v2":
        cmd += ["--transcript-mode", "verbatim"]
    if backend == "whisper":
        a.field.insert(0, "no_timestamps=true")  # 公式実装の既定に合わせる
    if a.device == "cpu":
        cmd.append("-ng")
    cmd += a.server_arg
    env = dict(os.environ)
    if backend == "haas":
        env["CRISPASR_HAAS_MODE"] = "verbatim"
    # この版の ggml は、CUDA の PDL が有効だと whisper と qwen3 の出力が崩れる（results/pdl_note.md）。全モデルで切る
    env.setdefault("GGML_CUDA_PDL", "0")
    env.update(x.split("=", 1) for x in a.env)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    log = open(a.out.with_suffix(".server.log"), "w")
    url = f"http://127.0.0.1:{a.port}"
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        while True:
            if proc.poll() is not None:
                sys.exit(f"server exited {proc.returncode} during load; see {log.name}")
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except OSError:
                pass
            if time.perf_counter() - t0 > 600:
                sys.exit("load timeout")
            time.sleep(0.02)
        load_s = time.perf_counter() - t0
        peak = [0]
        stop = threading.Event()

        def watch():
            while not stop.is_set():
                peak[0] = max(peak[0], gpu_mem(proc.pid))
                stop.wait(0.5)

        th = threading.Thread(target=watch, daemon=True)
        th.start()
        meta = {"type": "meta", "model": a.model, "device": a.device, "build": build, "threads": a.threads,
                "file": Path(model).name, "env": {k: env[k] for k in ("GGML_CUDA_PDL", "CRISPASR_HAAS_MODE") if k in env}, "cmd": cmd[1:], "extra_fields": a.field, "load_s": round(load_s, 3)}
        n_audio = n_proc = 0.0
        errors = 0
        with open(a.out, "w", encoding="utf-8") as out:
            out.write(json.dumps(meta, ensure_ascii=False) + "\n")
            for k in range(a.repeat):
                for f in files:
                    with wave.open(f) as w:
                        sec = w.getnframes() / w.getframerate()
                    fields = {"language": "ja", "temperature": "0", "response_format": "verbose_json", "no_fallback": "true"}
                    fields.update(x.split("=", 1) for x in a.field)
                    t = time.perf_counter()
                    try:
                        r = post(url + "/v1/audio/transcriptions", f, fields)
                        rec = {"text": r.get("text", "")}
                    except (OSError, ValueError) as e:
                        errors += 1
                        rec = {"text": None, "error": repr(e)}
                    dt = time.perf_counter() - t
                    n_audio += sec
                    n_proc += dt
                    out.write(json.dumps({"type": "utt", "file": Path(f).name, "round": k, "sec": round(sec, 3),
                                          "infer_s": round(dt, 4), "t_start": round(t, 6), **rec}, ensure_ascii=False) + "\n")
                    out.flush()
                    if proc.poll() is not None:
                        errors += 1
                        break
        stop.set()
        th.join()
        rss = next((int(l.split()[1]) // 1024 for l in open(f"/proc/{proc.pid}/status") if l.startswith("VmHWM")), None) \
            if proc.poll() is None else None
        summary = {"type": "summary", "alive": proc.poll() is None, "errors": errors, "audio_s": round(n_audio, 1),
                   "infer_s": round(n_proc, 2), "rtf": round(n_proc / n_audio, 5) if n_audio else None,
                   "vram_peak_mib": peak[0], "rss_peak_mib": rss}
        with open(a.out, "a", encoding="utf-8") as out:
            out.write(json.dumps(summary) + "\n")
        print(a.model, a.device, "load", round(load_s, 2), json.dumps(summary))
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
