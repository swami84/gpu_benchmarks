"""Split a raw session (runs/<combo>/<stamp>/) into one folder per card plus one per multi-GPU combination.

  results/cards/<card_id>/<stamp>/   single-card data: idle, host<->GPU PCIe, single-card sweep layout, solo stress
  results/combos/<combo>/<stamp>/    multi-GPU data: peer sweep layouts, GPU<->GPU PCIe, all-cards stress

card_id = <model>-<VRAM>G_<first 8 hex of the NVIDIA GPU UUID>, e.g. RTX3080-20G_56cce3af. GeForce boards do
not expose the sticker serial through NVML, so the UUID (in system.json and the README table) identifies a card.
Re-running is safe: each target <stamp> folder is rebuilt from the session.

  python bench/organize.py runs/<combo>/<stamp>
  python bench/organize.py --all
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, RUNS, card_id, write_json  # noqa: E402

GPU_COL = re.compile(r"^(pf|dc|li)_gpu(\d+)_")


def _read(p: Path) -> pd.DataFrame | None:
    return pd.read_csv(p) if p.exists() and p.stat().st_size else None


def _write(df: pd.DataFrame | None, p: Path):
    if df is not None and not df.empty:
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)


def _keep_gpu_cols(df: pd.DataFrame, keep: set[int]) -> pd.DataFrame:
    drop = [c for c in df.columns if (m := GPU_COL.match(c)) and int(m.group(2)) not in keep]
    return df.drop(columns=drop)


def organize(session: Path) -> list[Path]:
    sysinfo = json.loads((session / "system.json").read_text())
    stamp = session.name
    gpus = sysinfo["gpus"]
    for g in gpus:
        g["card_id"] = card_id(g)
    single = {f"gpu{g['index']}" for g in gpus}
    sweep, layouts = _read(session / "sweep.csv"), _read(session / "layouts.csv")
    idle, idle_tel = _read(session / "idle.csv"), _read(session / "idle_telemetry.csv")
    pcie = _read(session / "pcie.csv")
    stress, stress_tel = _read(session / "stress.csv"), _read(session / "stress_telemetry.csv")
    out_dirs = []

    for g in gpus:
        i, cid = g["index"], g["card_id"]
        dest = RESULTS / "cards" / cid / stamp
        shutil.rmtree(dest, ignore_errors=True)
        info = {**sysinfo, "card_id": cid, "uuid": g["uuid"], "session_combo": sysinfo.get("combo"),
                "session_gpu_index": i, "session_cards": [x["card_id"] for x in gpus], "gpus": [g]}
        write_json(dest / "system.json", info)
        lay = f"gpu{i}"
        if sweep is not None:
            _write(_keep_gpu_cols(sweep[sweep.layout == lay], {i}), dest / "sweep.csv")
        if layouts is not None:
            _write(_keep_gpu_cols(layouts[layouts.layout == lay], {i}), dest / "layouts.csv")
        if idle is not None:
            _write(idle[idle.gpu == i], dest / "idle.csv")
        if idle_tel is not None:
            _write(idle_tel[idle_tel.gpu == i], dest / "idle_telemetry.csv")
        if pcie is not None:
            _write(pcie[(pcie.src_gpu == i) & ~pcie.test.str.startswith("p2p")], dest / "pcie.csv")
        if stress is not None:
            _write(stress[(stress.run == lay) & (stress.gpu == i)], dest / "stress.csv")
        if stress_tel is not None:
            _write(stress_tel[stress_tel.phase.str.startswith(f"{lay}|") & (stress_tel.gpu == i)],
                   dest / "stress_telemetry.csv")
        for f in session.glob(f"telemetry_{lay}_spec-*.csv"):
            t = _read(f)
            if t is not None:
                _write(t[t.gpu == i], dest / f.name)
        out_dirs.append(dest)

    if len(gpus) > 1:
        dest = RESULTS / "combos" / sysinfo["combo"] / stamp
        shutil.rmtree(dest, ignore_errors=True)
        write_json(dest / "system.json", {**sysinfo, "cards": [g["card_id"] for g in gpus]})
        if sweep is not None:
            _write(sweep[~sweep.layout.isin(single)], dest / "sweep.csv")
        if layouts is not None:
            _write(layouts[~layouts.layout.isin(single)], dest / "layouts.csv")
        _write(idle, dest / "idle.csv")
        _write(idle_tel, dest / "idle_telemetry.csv")
        if pcie is not None:
            _write(pcie[pcie.test.str.startswith("p2p")], dest / "pcie.csv")
        if stress is not None:
            _write(stress[~stress.run.isin(single)], dest / "stress.csv")
        if stress_tel is not None:
            _write(stress_tel[~stress_tel.phase.str.split("|").str[0].isin(single | {"done"})],
                   dest / "stress_telemetry.csv")
        for f in session.glob("telemetry_*_spec-*.csv"):
            if f.stem.split("_")[1] not in single:
                shutil.copy2(f, dest / f.name)
        out_dirs.append(dest)
    for d in out_dirs:
        print(f"organized -> {d.relative_to(RESULTS.parent)}")
    return out_dirs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?", type=Path)
    ap.add_argument("--all", action="store_true", help="every session under runs/")
    a = ap.parse_args()
    sessions = sorted(p.parent for p in RUNS.glob("*/*/system.json")) if a.all else [a.session]
    for s in sessions:
        organize(s)
