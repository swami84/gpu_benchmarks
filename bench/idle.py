"""Idle thermal / power baseline with no engine running.

Waits until GPU temperatures settle (core temp falls by <= 1 C over 60 s, up to --settle-max seconds), then
samples for --seconds. Writes idle.csv (one row per GPU: mean / min / max) and idle_telemetry.csv into --out.

  python bench/idle.py --out results/<combo>/<stamp>
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from telemetry import Telemetry  # noqa: E402

METRICS = ["temp_core_c", "temp_hotspot_c", "temp_vram_c", "power_w", "fan_pct", "vram_used_mib", "sm_clock_mhz",
           "mem_clock_mhz", "pcie_gen", "util_gpu_pct"]


def stats(rows: list[dict], gpu: int, prefix: str = "") -> dict:
    r = [x for x in rows if x["gpu"] == gpu]
    out = {}
    for m in METRICS:
        v = [x[m] for x in r if x.get(m) is not None]
        if v:
            out[f"{prefix}{m}_mean"] = round(sum(v) / len(v), 1)
            out[f"{prefix}{m}_min"] = min(v)
            out[f"{prefix}{m}_max"] = max(v)
    return out


def wait_settled(tel: Telemetry, settle_max: float, window_s: float = 60, tol_c: float = 1.0) -> float:
    t0 = time.time()
    while time.time() - t0 < settle_max:
        time.sleep(10)
        rows = tel.slice(0)
        now = rows[-1]["t"]
        if now - rows[0]["t"] < window_s:
            continue
        settled = True
        for g in {x["gpu"] for x in rows}:
            old = [x["temp_core_c"] for x in rows if x["gpu"] == g and now - window_s - 5 <= x["t"] <= now - window_s + 5]
            new = [x["temp_core_c"] for x in rows if x["gpu"] == g and x["t"] >= now - 5]
            if not old or not new or (sum(old) / len(old)) - (sum(new) / len(new)) > tol_c:
                settled = False
        if settled:
            break
    return round(time.time() - t0, 1)


def measure_idle(out_dir: Path, seconds: float = 60, settle_max: float = 600) -> list[dict]:
    tel = Telemetry(out_dir / "idle_telemetry.csv").start()
    try:
        tel.phase = "idle_settle"
        settle_s = wait_settled(tel, settle_max)
        tel.phase = "idle"
        start = tel.mark()
        time.sleep(seconds)
        rows = tel.slice(start)
    finally:
        tel.stop()
    out = []
    for g in sorted({x["gpu"] for x in rows}):
        out.append({"gpu": g, "settle_s": settle_s, "sample_s": seconds, **stats(rows, g)})
    with (out_dir / "idle.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"idle GPU{r['gpu']}: core {r.get('temp_core_c_mean')} C  hotspot {r.get('temp_hotspot_c_mean')} C  "
              f"VRAM {r.get('temp_vram_c_mean')} C  power {r.get('power_w_mean')} W  fan {r.get('fan_pct_mean')}%  "
              f"(settled after {r['settle_s']} s)", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--settle-max", type=float, default=600)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    measure_idle(a.out, a.seconds, a.settle_max)
