#!/usr/bin/env python3
"""環境と版を集めて public/results/env.json に書く。

sudo は使わない。読めない項目は null にし、理由を notes に残す。
使い方: python3 public/scripts/collect_env.py [作業フォルダ]
"""
import datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "asr-bench-work")
CRISP = WORK / "src/CrispASR"


def run(*cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def sha_table(name):
    text = read(WORK / "logs" / name)
    return dict(reversed(l.split(None, 1)) for l in text.splitlines()) if text else None


def cmake_cache(kind):
    text = read(WORK / f"build-{kind}/CMakeCache.txt")
    if text is None:
        return None
    keys = ("CMAKE_BUILD_TYPE", "GGML_NATIVE", "GGML_CUDA", "GGML_LLAMAFILE", "GGML_OPENMP",
            "GGML_BLAS", "CMAKE_CUDA_ARCHITECTURES", "CMAKE_CUDA_COMPILER")
    got = dict(re.findall(r"^([A-Z_0-9]+):[A-Z]+=(.*)$", text, re.M))
    return {k: got.get(k) for k in keys}


def main():
    q = "name,driver_version,vbios_version,memory.total,power.limit,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max"
    row = run("nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader")
    gpu = dict(zip(q.split(","), [v.strip() for v in row.split(",")])) if row else None
    cuda = run("/usr/local/cuda-12.8/bin/nvcc", "--version")
    l3 = {}
    for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cache/index3"):
        l3[read(p / "shared_cpu_list")] = read(p / "size")
    old = json.loads(read(REPO / "public/results/env.json") or "{}")
    env = {
        "collected_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        # カーネルの版は公開する記録に残さない（機械を特定する手がかりになる）。項目は形をそろえるために残す。
        "os": {"kernel": "[kernel-version-redacted]", "distro": run("lsb_release", "-ds")},
        "gpu": gpu,
        "cuda": {"driver_max_api": (re.search(r"CUDA Version: ([\d.]+)", run("nvidia-smi") or "") or [None, None])[1],
                 "toolkit": (re.search(r"V([\d.]+)", cuda or "") or [None, None])[1]},
        "cpu": {"model": (re.search(r"model name\s*: (.*)", read("/proc/cpuinfo") or "") or [None, None])[1],
                "physical_cores": len({read(p) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/core_id")}), "logical": os.cpu_count(),
                "l3_by_ccd": l3,
                "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                "epp": read("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"),
                "driver": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver")},
        "ram": {"total_kib": int(re.search(r"MemTotal:\s+(\d+)", read("/proc/meminfo"))[1]),
                "speed_mts": None, "modules": None,
                "note": "速さと枚数は dmidecode（root）が要る。計画の記載は 4 枚・3600 MT/s"},
        "disk_free": run("df", "-h", "--output=target,avail", "/home", "/data"),
        "compilers": {"gcc": (run("gcc", "--version") or "").splitlines()[:1], "cmake": (run("cmake", "--version") or "").splitlines()[:1]},
        "crispasr": {"commit": run("git", "-C", str(CRISP), "rev-parse", "HEAD"),
                     "describe": run("git", "-C", str(CRISP), "describe", "--tags"),
                     "ggml_commit": run("git", "-C", str(CRISP / "ggml"), "rev-parse", "HEAD"),
                     "build_cpu": cmake_cache("cpu"), "build_cuda": cmake_cache("cuda")},
        "jacer": {"tag": "v1.2.0", "commit": run("git", "-C", str(WORK / "src/jacer"), "rev-parse", "HEAD"),
                  "metrics_version": "v1.2", "packages": "freeze_jacer.txt"},
        "official": {"haas-asr": {"version": "1.5.0", "commit": run("git", "-C", str(WORK / "src/Haas-ASR"), "rev-parse", "HEAD"), "install": "uv sync --frozen --no-dev"},
                     "qwen-asr": {"version": "0.0.6", "wheel_sha256": "b9c55a38413298f3a990a4475467399daec6e8f4172363053fc42e2166c2dfd3"},
                     "whisper・cohere・nano": "transformers 5.27.1（USE_HUB_KERNELS=NO）", "packages": "freeze_off-*.txt"},
        "runtime_env": {"GGML_CUDA_PDL": "0（GPU の全モデル）", "CRISPASR_HAAS_MODE": "verbatim", "cohere_v2": "--transcript-mode verbatim"},
        "sha256": {"ggml_files": sha_table("gguf_sha256.txt"), "official": sha_table("official_sha256.txt")},
        "sources": json.loads(read(REPO / "public/scripts/sources.json") or "{}"),
    }
    if "ram" in old and old["ram"].get("speed_mts"):
        env["ram"] = old["ram"]
    out = REPO / "public/results/env.json"
    out.write_text(json.dumps(env, ensure_ascii=False, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
