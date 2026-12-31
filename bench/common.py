"""Shared paths, system detection and helpers for the GPU benchmark harness."""
from __future__ import annotations

import datetime as dt
import json
import os
import platform
import re
import subprocess
from pathlib import Path

import psutil
import pynvml

ROOT = Path(__file__).resolve().parent.parent
BASALT_DIR = ROOT / "third_party" / "basalt"
BASALT_BIN = BASALT_DIR / "bin"
MODEL = ROOT / "models" / "Qwen4-35B-A3B-MXFP8.basalt"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"  # raw sessions (gitignored); bench/organize.py splits them into results/
CUDA13_LIB = "/usr/local/cuda-13.0/lib64"

# Turing (sm_75): Basalt-Ampere needs sm_80+, so 2x Turing cards run hicaonmb/basalt-turing's 2-card TP2 engine
# (built with FNX_HOSTRING=1: the cards exchange through host memory, no NVLink/P2P needed) on an IQ4_NL GGUF.
TURING_DIR = ROOT / "third_party" / "basalt-turing"
TURING_MODEL_DIR = ROOT / "models" / "qwen4-turing"
# Ada (sm_89): KurrynDev13/Basalt-Ada (the upstream Basalt-Ampere forks from), built with -DCMAKE_CUDA_ARCHITECTURES=89
# in a git worktree of the basalt checkout (remote "ada"), so the hardware FP8 paths are compiled in
BASALT_ADA_DIR = ROOT / "third_party" / "basalt-ada"
BACKENDS = {
    "basalt-ampere": {"engine": "Basalt-Ampere", "dir": BASALT_DIR, "model": "Qwen4-35B-A3B MXFP8"},
    "basalt-ada": {"engine": "Basalt-Ada", "dir": BASALT_ADA_DIR, "model": "Qwen4-35B-A3B MXFP8"},
    "basalt-turing-tp2": {"engine": "basalt-turing TP2", "dir": TURING_DIR,
                          "model": "Qwen4-35B-A3B UD-IQ4_NL (Q8_0 PLE)"},
}


def backend_for(gpus: list[dict]) -> str:
    cc = min(float(g.get("compute_capability", "0")) for g in gpus)
    if cc < 8.0:
        return "basalt-turing-tp2"
    return "basalt-ada" if cc >= 8.9 else "basalt-ampere"


def basalt_env() -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = CUDA13_LIB + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def _s(x):
    return x.decode() if isinstance(x, bytes) else x


def gpu_inventory() -> list[dict]:
    """Static facts per GPU in NVML order (which matches CUDA order with CUDA_DEVICE_ORDER=PCI_BUS_ID)."""
    pynvml.nvmlInit()
    out = []
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        g = {
            "index": i,
            "name": _s(pynvml.nvmlDeviceGetName(h)),
            "uuid": _s(pynvml.nvmlDeviceGetUUID(h)),
            "pci_bus_id": _s(pynvml.nvmlDeviceGetPciInfo(h).busId),
            "vram_total_mib": mem.total // 2**20,
            "vram_used_idle_mib": mem.used // 2**20,
            "vbios": _s(pynvml.nvmlDeviceGetVbiosVersion(h)),
            "pcie_gen_max": pynvml.nvmlDeviceGetMaxPcieLinkGeneration(h),
            "pcie_width_max": pynvml.nvmlDeviceGetMaxPcieLinkWidth(h),
            "power_limit_w": pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000,
            "sm_clock_max_mhz": pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM),
            "mem_clock_max_mhz": pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_MEM),
        }
        try:
            g["display_active"] = bool(pynvml.nvmlDeviceGetDisplayActive(h))
        except pynvml.NVMLError:
            g["display_active"] = None
        try:
            cc = pynvml.nvmlDeviceGetCudaComputeCapability(h)
            g["compute_capability"] = f"{cc[0]}.{cc[1]}"
        except pynvml.NVMLError:
            pass
        out.append(g)
    g0 = pynvml.nvmlSystemGetDriverVersion()
    for g in out:
        g["driver"] = _s(g0)
    return out


def short_gpu_name(name: str) -> str:
    n = name.replace("NVIDIA ", "").replace("GeForce ", "")
    return re.sub(r"\s+", "", n)


def card_id(g: dict) -> str:
    """Stable per-card folder name: model, VRAM and the first 8 hex digits of the GPU UUID.
    GeForce boards report no serial number through NVML, so the UUID stands in for it."""
    short = g["uuid"].removeprefix("GPU-").split("-")[0]
    return f"{short_gpu_name(g['name'])}-{round(g['vram_total_mib'] / 1024)}G_{short}"


def combo_id(gpus: list[dict]) -> str:
    """e.g. 2x_RTX3080-20G, or RTX3090-24G+RTX3080-20G for mixed sets (ordered by GPU index)."""
    parts = [f"{short_gpu_name(g['name'])}-{round(g['vram_total_mib'] / 1024)}G" for g in gpus]
    if len(set(parts)) == 1:
        return f"{len(parts)}x_{parts[0]}"
    return "+".join(parts)


def system_info(backend: str | None = None) -> dict:
    cpu_model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gpus = gpu_inventory()
    backend = backend or backend_for(gpus)
    try:
        basalt_commit = subprocess.run(["git", "-C", str(BACKENDS[backend]["dir"]), "describe", "--tags", "--always"],
                                       capture_output=True, text=True).stdout.strip()
    except OSError:
        basalt_commit = ""
    return {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "kernel": platform.release(),
        "cpu_model": cpu_model,
        "cpu_cores": psutil.cpu_count(logical=False),
        "cpu_threads": psutil.cpu_count(logical=True),
        "ram_total_gib": round(psutil.virtual_memory().total / 2**30, 1),
        "backend": backend,
        "engine": BACKENDS[backend]["engine"],
        "basalt_version": basalt_commit,
        "model": BACKENDS[backend]["model"],
        "gpus": gpus,
    }


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
