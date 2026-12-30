"""FurMark-style stress test with gpu-burn (CUDA, headless): each card alone, then all cards at once.

Per run: wait for temps to settle, 20 s baseline, --seconds of gpu-burn, then --cooldown seconds of recovery.
Telemetry (temps, power, clocks, fan, throttle reasons) is sampled throughout.

Writes into the raw session folder runs/<combo>/<stamp>/ (default: latest one for the installed combo, else a
new one), then splits it into results/cards/ and results/combos/ (bench/organize.py):
  stress.csv            one row per run x GPU: steady-state (last 60 s) and peak figures, throttle shares, result
  stress_telemetry.csv  raw samples, phases "<run>|settle|pre|stress|cooldown"
  logs/stress_<run>.log gpu-burn output (kept local)

  python bench/stress.py                    # 300 s per run, FP32 burn
  python bench/stress.py --seconds 600 --mode tc
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, combo_id, system_info, write_json  # noqa: E402
from organize import organize  # noqa: E402
from idle import wait_settled  # noqa: E402
from telemetry import Telemetry  # noqa: E402

GPU_BURN_DIR = ROOT / "third_party" / "gpu-burn"
GPU_BURN = GPU_BURN_DIR / "gpu_burn"
MODES = {"fp32": [], "tc": ["-tc"], "fp64": ["-d"]}
STEADY_S = 60
PRE_S = 20

# NVML clock-event reason bits
THR_POWER = 0x4            # SW power cap
THR_THERMAL = 0x20 | 0x40  # SW / HW thermal slowdown
THR_HW = 0x8 | 0x80        # HW slowdown / HW power brake


def latest_run_dir(combo: str) -> Path | None:
    d = RUNS / combo
    runs = sorted(p for p in d.iterdir() if (p / "system.json").exists()) if d.exists() else []
    return runs[-1] if runs else None


def burn(gpus: list[int], seconds: int, mode: str, log: Path) -> tuple[dict[int, str], dict[int, list[float]]]:
    """Run gpu-burn; return per-GPU OK/FAULTY and the Gflop/s series it printed."""
    args = [str(GPU_BURN), "-m", "90%", *MODES[mode]]
    if len(gpus) == 1:
        args += ["-i", str(gpus[0])]
    args.append(str(seconds))
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if len(gpus) > 1:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        subprocess.run(args, cwd=GPU_BURN_DIR, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=seconds + 180)
    return parse_log(log, gpus)


def parse_log(log: Path, gpus: list[int]) -> tuple[dict[int, str], dict[int, list[float]]]:
    text = log.read_text(errors="replace")
    gflops: dict[int, list[float]] = {g: [] for g in gpus}
    for chunk in re.split(r"[\r\n]", text):
        if "proc'd:" not in chunk:
            continue
        vals = [float(x) for x in re.findall(r"\(([\d.]+) Gflop/s\)", chunk)]
        for g, v in zip(gpus, vals):
            if v > 0:
                gflops[g].append(v)
    result = {g: "NO_RESULT" for g in gpus}
    for i, verdict in re.findall(r"GPU (\d+): (OK|FAULTY)", text):
        if int(i) < len(gpus):
            result[gpus[int(i)]] = verdict
    return result, gflops


def mean(v):
    v = [x for x in v if x is not None]
    return round(sum(v) / len(v), 1) if v else None


def summarize(name, gpus_loaded, tel_rows, t_cool1, result, gflops, mode, seconds, driver):
    """Burn window per loaded GPU = stress-phase samples between its first and last >= 90 % busy sample
    (excludes gpu-burn start-up and its ~25 s tear-down). Steady state = last STEADY_S seconds of that window."""
    def window(gs):
        busy = [x["t"] for x in tel_rows if x["phase"] == f"{name}|stress" and x["gpu"] in gs
                and (x["util_gpu_pct"] or 0) >= 90]
        return (min(busy), max(busy)) if busy else (0.0, 0.0)
    out = []
    for g in sorted({r["gpu"] for r in tel_rows}):
        b0, b1 = window([g] if g in gpus_loaded else gpus_loaded)  # idle cards: span of the loaded ones
        r = [x for x in tel_rows if x["gpu"] == g]
        pre = [x for x in r if x["phase"] == f"{name}|pre"]
        st = [x for x in r if x["phase"] == f"{name}|stress" and b0 <= x["t"] <= b1]
        ss = [x for x in st if x["t"] >= b1 - STEADY_S]
        cool_end = [x for x in r if t_cool1 - 10 <= x["t"] <= t_cool1]
        col = lambda rows, k: [x[k] for x in rows]
        pk = lambda rows, k: max((v for v in col(rows, k) if v is not None), default=None)
        thr = [int(x["throttle_reasons"] or 0) for x in st]
        share = lambda mask: round(100 * sum(1 for t in thr if t & mask) / len(thr), 1) if thr else None
        loaded = g in gpus_loaded
        gf = gflops.get(g, [])
        out.append({
            "run": name, "gpu": g, "loaded": loaded, "mode": mode, "seconds": seconds, "driver": driver,
            "result": result.get(g, "") if loaded else "", "burn_s": round(b1 - b0, 1),
            "gflops_steady": mean(gf[len(gf) // 2:]) if loaded else None,
            "pre_temp_core_c": mean(col(pre, "temp_core_c")),
            "pre_temp_hotspot_c": mean(col(pre, "temp_hotspot_c")),
            "pre_temp_vram_c": mean(col(pre, "temp_vram_c")),
            "pre_power_w": mean(col(pre, "power_w")),
            "power_steady_w": mean(col(ss, "power_w")),
            "power_peak_w": pk(st, "power_w"),
            "sm_clock_steady_mhz": mean(col(ss, "sm_clock_mhz")),
            "sm_clock_steady_min_mhz": min((v for v in col(ss, "sm_clock_mhz") if v), default=None),
            "mem_clock_steady_mhz": mean(col(ss, "mem_clock_mhz")),
            "temp_core_steady_c": mean(col(ss, "temp_core_c")),
            "temp_hotspot_steady_c": mean(col(ss, "temp_hotspot_c")),
            "temp_vram_steady_c": mean(col(ss, "temp_vram_c")),
            "temp_core_peak_c": pk(st, "temp_core_c"),
            "temp_hotspot_peak_c": pk(st, "temp_hotspot_c"),
            "temp_vram_peak_c": pk(st, "temp_vram_c"),
            "fan_steady_pct": mean(col(ss, "fan_pct")),
            "fan_peak_pct": pk(st, "fan_pct"),
            "thr_power_cap_pct": share(THR_POWER),
            "thr_thermal_pct": share(THR_THERMAL),
            "thr_hw_slowdown_pct": share(THR_HW),
            "cooldown_temp_core_c": mean(col(cool_end, "temp_core_c")),
            "cooldown_temp_hotspot_c": mean(col(cool_end, "temp_hotspot_c")),
            "cooldown_temp_vram_c": mean(col(cool_end, "temp_vram_c")),
        })
    return out


def resummarize(run_dir: Path):
    old = list(csv.DictReader((run_dir / "stress.csv").open()))
    num = lambda v: None if v in ("", None) else float(v)
    tel = []
    for x in csv.DictReader((run_dir / "stress_telemetry.csv").open()):
        tel.append({k: (v if k == "phase" else num(v)) for k, v in x.items()})
        tel[-1]["gpu"] = int(tel[-1]["gpu"])
    rows = []
    for name in dict.fromkeys(o["run"] for o in old):
        meta = [o for o in old if o["run"] == name]
        gpus = [int(o["gpu"]) for o in meta if o["loaded"] == "True"]
        cool = [x["t"] for x in tel if x["phase"] == f"{name}|cooldown"]
        result, gflops = parse_log(run_dir / "logs" / f"stress_{name}.log", gpus)
        m = meta[0]
        recs = summarize(name, gpus, tel, max(cool), result, gflops, m["mode"], int(m["seconds"]), m["driver"])
        for r in recs:
            r["settle_s"] = num(m["settle_s"])
        rows += recs
    with (run_dir / "stress.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"stress.csv rebuilt -> {run_dir}")
    organize(run_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=int, default=300, help="burn time per run")
    ap.add_argument("--cooldown", type=int, default=120, help="recovery sampled after each burn")
    ap.add_argument("--settle-max", type=float, default=600, help="max wait for temps to settle before each run")
    ap.add_argument("--mode", choices=list(MODES), default="fp32")
    ap.add_argument("--runs", help="comma list of run names (gpu0,gpu1,all); default every card alone, then all")
    ap.add_argument("--out", type=Path, help="session folder (default: latest runs/<combo>/<stamp>)")
    ap.add_argument("--resummarize", type=Path, metavar="RUN_DIR",
                    help="rebuild stress.csv from stress_telemetry.csv + logs in RUN_DIR (no burn)")
    args = ap.parse_args()
    if args.resummarize:
        return resummarize(args.resummarize)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if not GPU_BURN.exists():
        sys.exit(f"{GPU_BURN} missing: see README (build gpu-burn)")

    sysinfo = system_info()
    sysinfo["combo"] = combo_id(sysinfo["gpus"])
    run_dir = args.out or latest_run_dir(sysinfo["combo"])
    if run_dir is None:
        run_dir = RUNS / sysinfo["combo"] / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    if not (run_dir / "system.json").exists():
        write_json(run_dir / "system.json", sysinfo)
    driver = sysinfo["gpus"][0].get("driver", "")
    idx = [g["index"] for g in sysinfo["gpus"]]
    runs = [(f"gpu{g}", [g]) for g in idx] + ([("all", idx)] if len(idx) > 1 else [])
    if args.runs:
        runs = [r for r in runs if r[0] in args.runs.split(",")]
    print(f"stress {sysinfo['combo']} mode={args.mode} {args.seconds}s/run -> {run_dir}", flush=True)

    rows: list[dict] = []
    tel = Telemetry(run_dir / "stress_telemetry.csv").start()
    try:
        for name, gpus in runs:
            tel.phase = f"{name}|settle"
            settle = wait_settled(tel, args.settle_max)
            tel.phase = f"{name}|pre"
            time.sleep(PRE_S)
            tel.phase = f"{name}|stress"
            result, gflops = burn(gpus, args.seconds, args.mode, run_dir / "logs" / f"stress_{name}.log")
            tel.phase = f"{name}|cooldown"
            time.sleep(args.cooldown)
            t2 = time.time()
            recs = summarize(name, gpus, tel.slice(0), t2, result, gflops, args.mode, args.seconds, driver)
            for r in recs:
                r["settle_s"] = settle
            rows += recs
            for r in recs:
                if r["loaded"]:
                    print(f"{name} GPU{r['gpu']}: {r['result']}  {r['gflops_steady']} Gflop/s  "
                          f"{r['power_steady_w']} W  {r['sm_clock_steady_mhz']} MHz  core/hotspot/VRAM "
                          f"{r['temp_core_steady_c']}/{r['temp_hotspot_steady_c']}/{r['temp_vram_steady_c']} C  "
                          f"fan {r['fan_steady_pct']}%  power-cap {r['thr_power_cap_pct']}%  "
                          f"thermal {r['thr_thermal_pct']}%", flush=True)
    finally:
        tel.phase = "done"
        tel.stop()
        if rows:
            with (run_dir / "stress.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(f"stress.csv -> {run_dir}", flush=True)
    organize(run_dir)


if __name__ == "__main__":
    main()
