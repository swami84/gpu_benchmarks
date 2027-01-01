"""Plots for each card / combo run (results/{cards,combos}/<id>/<stamp>/plots/), a cross-run comparison
and the README cards table.

Usage:
  python bench/plot.py results/cards/<card>/<stamp>   # one run
  python bench/plot.py --all                          # every run + cards.csv, summary.csv, compare png, README
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS  # noqa: E402

# Validated default categorical palette (light surface), fixed order - never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE_DARK, BLUE_LIGHT = "#1757ac", "#84b9f3"  # sequential blue steps: GPU0 / GPU1 identity in per-GPU bars
LAYOUT_ORDER = ["gpu0", "gpu1", "gpu2", "gpu3", "2gpu-peer", "2gpu-split", "2gpu-tensor", "2gpu-tp2"]
SPEC_STYLE = {"off": dict(linestyle="-", marker="o"), "on": dict(linestyle="--", marker="s")}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.labelcolor": INK2, "font.size": 10, "lines.linewidth": 2, "lines.markersize": 7,
})


def layout_color(name: str, order: list[str]) -> str:
    return SERIES[order.index(name) % len(SERIES)]


def depth_label(d) -> str:
    return f"{int(d) // 1024}K"


def ordered_layouts(df) -> list[str]:
    present = list(df["layout"].unique())
    return [l for l in LAYOUT_ORDER if l in present] + sorted(l for l in present if l not in LAYOUT_ORDER)


def agg(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes("number").columns.difference(["rep", "depth_target"])
    g = df.groupby(["combo", "layout", "gpu_mode", "spec", "depth_target"], as_index=False)
    mean = g[list(num)].mean()
    std = g[["prefill_tps", "decode_tps"]].std().rename(columns={"prefill_tps": "prefill_tps_std",
                                                                 "decode_tps": "decode_tps_std"})
    return mean.merge(std, on=["combo", "layout", "gpu_mode", "spec", "depth_target"])


def throughput(a: pd.DataFrame, title: str, out: Path):
    layouts = ordered_layouts(a)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, metric, label in [(axes[0], "prefill_tps", "Prefill (tokens/s)"), (axes[1], "decode_tps", "Decode (tokens/s)")]:
        for lay in layouts:
            for spec in ("off", "on"):
                d = a[(a.layout == lay) & (a.spec == spec)].sort_values("depth_target")
                if d.empty:
                    continue
                ax.errorbar(d.depth_target, d[metric], yerr=d[f"{metric}_std"].fillna(0), capsize=3,
                            color=layout_color(lay, layouts), label=f"{lay} · spec {spec}", **SPEC_STYLE[spec])
        ax.set_xscale("log", base=2)
        depths = sorted(a.depth_target.unique())
        ax.set_xticks(depths, [depth_label(x) for x in depths])
        ax.minorticks_off()
        ax.set_xlabel("Context depth (prompt tokens)")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.set_title(label.split(" (")[0] + " vs context depth", loc="left")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.005, "Mean of reps, error bars = 1 SD. Solid/circle = speculative decoding off; dashed/square = on.",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def per_gpu_bars(a: pd.DataFrame, gpus: list[int], metrics: list[tuple[str, str, str]], title: str, out: Path,
                 ref: dict | None = None):
    """Grouped bars: x = layout, one bar per GPU, one panel per metric. Uses the decode phase at the deepest depth."""
    depth = a.depth_target.max()
    d = a[(a.depth_target == depth) & (a.spec == "off")]
    layouts = ordered_layouts(d)
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 4.4), squeeze=False)
    w = 0.8 / max(1, len(gpus))
    gpu_colors = [BLUE_DARK, BLUE_LIGHT] + SERIES[2:]
    for ax, (tmpl, label, unit) in zip(axes[0], metrics):
        for gi, g in enumerate(gpus):
            col = tmpl.format(g=g)
            xs, ys = [], []
            for li, lay in enumerate(layouts):
                row = d[d.layout == lay]
                if col in row and row[col].notna().any():
                    xs.append(li + (gi - (len(gpus) - 1) / 2) * w)
                    ys.append(float(row[col].iloc[0]))
            bars = ax.bar(xs, ys, width=w - 0.04, color=gpu_colors[gi], label=f"GPU{g}", edgecolor=SURFACE, linewidth=2)
            for b, y in zip(bars, ys):
                ax.text(b.get_x() + b.get_width() / 2, y, f"{y:.0f}", ha="center", va="bottom", fontsize=8, color=INK2)
        if ref and tmpl in ref:
            ax.axhline(ref[tmpl], color=INK2, linewidth=1, linestyle=":")
            ax.text(len(layouts) - 0.5, ref[tmpl], f" {ref[tmpl]:.0f} {unit} total", va="bottom", ha="right",
                    fontsize=8, color=INK2)
        ax.set_xticks(range(len(layouts)), layouts, rotation=20, ha="right")
        ax.set_ylabel(f"{label} ({unit})")
        ax.set_title(label, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(f"{title} — decode phase at {depth_label(depth)} context, spec off", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def temp_states(run: Path, a: pd.DataFrame, gpus: list[int], title: str, out: Path):
    """Per GPU x temperature sensor: system idle (dotted line), loaded idle, prefill peak, decode peak per layout.
    Load peaks are the max over all depths with spec off."""
    idle = pd.read_csv(run / "idle.csv") if (run / "idle.csv").exists() else None
    lay = pd.read_csv(run / "layouts.csv") if (run / "layouts.csv").exists() else None
    d = a[a.spec == "off"]
    layouts = ordered_layouts(d)
    sensors = [("temp_core_c", "Core"), ("temp_hotspot_c", "Hotspot"), ("temp_vram_c", "VRAM junction")]
    states = [("li", "Loaded idle", SERIES[0]), ("pf", "Prefill peak", SERIES[1]), ("dc", "Decode peak", SERIES[2])]
    fig, axes = plt.subplots(len(gpus), 3, figsize=(15, 3.9 * len(gpus)), squeeze=False)
    w = 0.26
    for ri, g in enumerate(gpus):
        used = [l for l in layouts if not d[(d.layout == l)].filter(like=f"dc_gpu{g}_").dropna(axis=1, how="all").empty]
        for ci, (sensor, sname) in enumerate(sensors):
            ax = axes[ri][ci]
            for si, (st, sl, color) in enumerate(states):
                xs, ys = [], []
                for li, l in enumerate(used):
                    if st == "li":
                        col = f"li_gpu{g}_{sensor}_mean"
                        rows = lay[(lay.layout == l) & (lay.spec == "off")] if lay is not None else None
                        v = rows[col].iloc[0] if rows is not None and col in rows and not rows.empty else None
                    else:
                        col = f"{st}_gpu{g}_{sensor[:-2]}_peak_c"  # temp_core_c -> pf_gpu0_temp_core_peak_c
                        v = d[d.layout == l][col].max() if col in d else None
                    if v is not None and pd.notna(v):
                        xs.append(li + (si - 1) * w)
                        ys.append(float(v))
                bars = ax.bar(xs, ys, width=w - 0.03, color=color, label=sl, edgecolor=SURFACE, linewidth=1.5)
                for b, y in zip(bars, ys):
                    ax.text(b.get_x() + b.get_width() / 2, y, f"{y:.0f}", ha="center", va="bottom", fontsize=7.5,
                            color=INK2)
            if idle is not None:
                row = idle[idle.gpu == g]
                col = f"{sensor}_mean"
                if not row.empty and col in row and pd.notna(row[col].iloc[0]):
                    y = float(row[col].iloc[0])
                    ax.axhline(y, color=INK2, linewidth=1.2, linestyle=":", label="System idle")
                    ax.text(len(used) - 0.5, y, f"idle {y:.0f}", ha="right", va="bottom", fontsize=8, color=INK2)
            ax.set_xticks(range(len(used)), used, rotation=15, ha="right")
            ax.set_ylabel("°C")
            ax.set_ylim(0, 100)
            ax.set_title(f"GPU{g} · {sname}", loc="left")
            ax.grid(axis="x", visible=False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    axes[0][-1].legend(handles, labels, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(f"{title} — temperatures: idle vs load (spec off, load = max over depths)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def host_bars(a: pd.DataFrame, title: str, out: Path):
    depth = a.depth_target.max()
    d = a[(a.depth_target == depth) & (a.spec == "off")]
    layouts = ordered_layouts(d)
    metrics = [("pf_engine_cpu_mean_pct", "Engine CPU, prefill", "% of one core"),
               ("dc_engine_cpu_mean_pct", "Engine CPU, decode", "% of one core"),
               ("dc_engine_rss_peak_gib", "Engine RAM (RSS) peak", "GiB")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, (col, label, unit) in zip(axes, metrics):
        ys = [float(d[d.layout == l][col].iloc[0]) if col in d and not d[d.layout == l].empty else 0 for l in layouts]
        bars = ax.bar(range(len(layouts)), ys, color=[layout_color(l, layouts) for l in layouts], width=0.6)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y, f"{y:.0f}", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_xticks(range(len(layouts)), layouts, rotation=20, ha="right")
        ax.set_ylabel(unit)
        ax.set_title(label, loc="left")
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"{title} — host CPU / RAM at {depth_label(depth)} context, spec off", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def pcie_plot(pcie_csv: Path, title: str, out: Path):
    p = pd.read_csv(pcie_csv)
    p = p[p.size_mb == p.size_mb.max()]
    names = {"h2d_pinned": "host→GPU, pinned", "d2h_pinned": "GPU→host, pinned", "h2d_pageable": "host→GPU, pageable",
             "d2h_pageable": "GPU→host, pageable", "bidir_pinned": "bidirectional, pinned",
             "p2p_direct": "GPU→GPU, direct P2P", "p2p_via_host": "GPU→GPU, via host"}
    p["label"] = p.apply(lambda r: f"GPU{r.src_gpu}  {names.get(r.test, r.test)}" if r.src_gpu == r.dst_gpu
                         else f"GPU{r.src_gpu}→GPU{r.dst_gpu}  {names.get(r.test, r.test)}", axis=1)
    p = p.iloc[::-1]  # first test on top
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(p) + 1.4))
    cols = [BLUE_DARK if r.src_gpu == 0 else BLUE_LIGHT for r in p.itertuples()]
    bars = ax.barh(range(len(p)), p.gbps, color=cols, height=0.7)
    for b, r in zip(bars, p.itertuples()):
        txt = f" {r.gbps:.1f} GB/s" + (f"  (Gen{int(r.link_gen)} x{int(r.link_width)})" if pd.notna(r.link_gen) else "")
        ax.text(r.gbps, b.get_y() + b.get_height() / 2, txt, va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(p)), p.label, fontsize=9)
    ax.set_xlabel("GB/s")
    ax.set_xlim(0, p.gbps.max() * 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{title} — PCIe bandwidth, {int(p.size_mb.max())} MiB transfers", loc="left")
    fig.text(0.01, 0.005, "Link gen/width sampled during the transfer (idle links drop to Gen1).", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=140)
    plt.close(fig)


TEMP_COLS = [("temp_core_c", "core", SERIES[0]), ("temp_hotspot_c", "hotspot", SERIES[1]),
             ("temp_vram_c", "VRAM junction", SERIES[2])]
# Phase bands (light tints, drawn behind the lines)
PHASE_BANDS = [("system idle", "#e6e6e6"), ("loaded idle", "#d2f1e9"), ("prefill", "#cce3fd"), ("decode", "#ffe4cc")]
PHASE_NOTE = "Bands: grey = system idle (no engine) · green = loaded idle (model in VRAM, no requests) · blue = prefill · orange = decode"


def phase_kind(phase: str, segment: str) -> str:
    p = phase or ""
    if segment == "idle" and p == "idle":
        return "system idle"
    if p.endswith("|loaded_idle"):
        return "loaded idle"
    if p.endswith("|prefill"):
        return "prefill"
    if p.endswith("|decode"):
        return "decode"
    return ""


def shade_phases(axes, h: pd.DataFrame, x: str):
    kinds = h["kind"]
    for kind, color in PHASE_BANDS:
        mask = kinds == kind
        starts = h[x][mask & ~mask.shift(fill_value=False)]
        ends = h[x][mask & ~mask.shift(-1, fill_value=False)]
        for s0, s1 in zip(starts, ends):
            for ax in axes:
                ax.axvspan(s0, s1, color=color, alpha=0.7, linewidth=0, zorder=0)


def timeseries(tel_csv: Path, title: str, out: Path):
    """One layout: temps, power, utilisation, VRAM, CPU over time with phase bands."""
    t = pd.read_csv(tel_csv)
    if t.empty:
        return
    t["s"] = t.t - t.t.min()
    t["kind"] = [phase_kind(p, "layout") for p in t.phase.fillna("")]
    gpus = sorted(t.gpu.unique())
    fig, axes = plt.subplots(5, 1, figsize=(13, 13), sharex=True)
    gstyle = ["-", "--", ":", "-."]
    for gi, g in enumerate(gpus):
        d = t[t.gpu == g]
        for col, lab, c in TEMP_COLS:
            axes[0].plot(d.s, d[col], color=c, linestyle=gstyle[gi], linewidth=1.4, label=f"GPU{g} {lab}")
        axes[1].plot(d.s, d.power_w, color=SERIES[gi], linewidth=1.4, label=f"GPU{g}")
        axes[2].plot(d.s, d.util_gpu_pct, color=SERIES[gi], linewidth=1.4, label=f"GPU{g}")
        axes[3].plot(d.s, d.vram_used_mib / 1024, color=SERIES[gi], linewidth=1.4, label=f"GPU{g}")
    h = t[t.gpu == gpus[0]].reset_index(drop=True)
    axes[4].plot(h.s, h.engine_cpu_pct / 100, color=SERIES[0], linewidth=1.4, label="engine")
    axes[4].plot(h.s, h.cpu_pct / 100 * (os.cpu_count() or 1), color=SERIES[1], linewidth=1.4, label="whole system")
    shade_phases(axes, h, "s")
    axes[0].set_ylabel("°C"); axes[0].set_title("Temperatures", loc="left")
    axes[1].set_ylabel("W"); axes[1].set_title("Board power", loc="left")
    axes[2].set_ylabel("%"); axes[2].set_ylim(0, 105); axes[2].set_title("GPU utilisation", loc="left")
    axes[3].set_ylabel("GiB"); axes[3].set_title("VRAM used", loc="left")
    axes[4].set_ylabel("cores busy"); axes[4].set_title("CPU use", loc="left")
    axes[4].set_xlabel("seconds since server start")
    for ax in axes:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.005, PHASE_NOTE, color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out, dpi=120)
    plt.close(fig)


GAP_S = 30


def run_timeline(run: Path) -> pd.DataFrame | None:
    """Every telemetry file of a run (system idle + each layout) on one clock, in time order."""
    frames = []
    for f in sorted(run.glob("telemetry_*.csv")) + ([run / "idle_telemetry.csv"] if (run / "idle_telemetry.csv").exists() else []):
        t = pd.read_csv(f)
        if t.empty:
            continue
        seg = "idle" if f.name == "idle_telemetry.csv" else f.stem.replace("telemetry_", "")
        t["segment"] = seg
        t["kind"] = [phase_kind(p, seg) for p in t.phase.fillna("")]
        if seg != "idle" and not t.kind.isin(["prefill", "decode", "loaded idle"]).any():
            continue  # layout that failed to start
        frames.append(t)
    if not frames:
        return None
    t = pd.concat(frames, ignore_index=True).sort_values(["t", "gpu"]).reset_index(drop=True)
    # shorten idle gaps between segments (other cards' runs, cool-down before the idle sample) to GAP_S
    spans = t.groupby("segment").t.agg(["min", "max"]).sort_values("min")
    shift, prev_end, offsets = 0.0, None, {}
    for seg, r in spans.iterrows():
        if prev_end is not None and r["min"] - prev_end > GAP_S:
            shift += r["min"] - prev_end - GAP_S
        offsets[seg] = shift
        prev_end = r["max"] if prev_end is None else max(prev_end, r["max"])
    t["min"] = (t.t - t.segment.map(offsets) - t.t.min()) / 60
    # a NaN row per GPU between segments so lines break across gaps (server restarts, cool-down before idle)
    gaps = []
    for g, d in t.groupby("gpu"):
        brk = d[d.segment != d.segment.shift()].iloc[1:]
        for _, r in brk.iterrows():
            gaps.append({"gpu": g, "t": r.t - 1e-3, "min": r["min"] - 1e-5, "segment": r.segment, "kind": ""})
    if gaps:
        t = pd.concat([t, pd.DataFrame(gaps)], ignore_index=True).sort_values(["t", "gpu"]).reset_index(drop=True)
    return t


def label_segments(ax, h: pd.DataFrame):
    """Layout name at the top of each segment, with a thin divider."""
    ymax = ax.get_ylim()[1]
    for seg, d in h.groupby("segment", sort=False):
        x0, x1 = d["min"].min(), d["min"].max()
        ax.axvline(x0, color=INK2, linewidth=0.6, alpha=0.6, zorder=1)
        name = "system idle" if seg == "idle" else seg.replace("_spec-", "\nspec ")
        ax.text((x0 + x1) / 2, ymax, name, ha="center", va="bottom", fontsize=7, color=INK2)


def run_timeseries(run: Path, title: str, plots: Path):
    t = run_timeline(run)
    if t is None:
        return
    gpus = sorted(t.gpu.unique())
    host = t[t.gpu == gpus[0]].reset_index(drop=True)
    width = 16

    # temperatures: one panel per GPU, a line per sensor
    fig, axes = plt.subplots(len(gpus), 1, figsize=(width, 3.6 * len(gpus) + 0.8), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, g in zip(axes, gpus):
        d = t[t.gpu == g]
        for col, lab, c in TEMP_COLS:
            ax.plot(d["min"], d[col], color=c, linewidth=1.0, label=lab)
        ax.set_ylabel("°C")
        ax.set_ylim(0, max(100, float(d[[c for c, _, _ in TEMP_COLS]].max().max()) + 5))
        ax.set_title(f"GPU{g} temperatures", loc="left", pad=22)
        ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1), fontsize=8)
    shade_phases(axes, host, "min")
    for ax in axes:
        label_segments(ax, host)
    axes[-1].set_xlabel("minutes since run start (gaps between segments shortened to 30 s)")
    fig.suptitle(f"{title} — temperatures, idle and under load", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.005, PHASE_NOTE, color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(plots / "ts_temps_run.png", dpi=120)
    plt.close(fig)

    # power and utilisation: one panel each, a line per GPU
    fig, axes = plt.subplots(2, 1, figsize=(width, 8), sharex=True)
    for gi, g in enumerate(gpus):
        d = t[t.gpu == g]
        axes[0].plot(d["min"], d.power_w, color=SERIES[gi], linewidth=1.0, label=f"GPU{g}")
        axes[1].plot(d["min"], d.util_gpu_pct, color=SERIES[gi], linewidth=1.0, label=f"GPU{g}")
    axes[0].set_ylabel("W"); axes[0].set_title("Board power", loc="left", pad=22)
    axes[1].set_ylabel("%"); axes[1].set_ylim(0, 105); axes[1].set_title("GPU utilisation", loc="left", pad=22)
    shade_phases(axes, host, "min")
    for ax in axes:
        label_segments(ax, host)
        ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1), fontsize=8)
    axes[-1].set_xlabel("minutes since run start (gaps between segments shortened to 30 s)")
    fig.suptitle(f"{title} — power and utilisation, idle and under load", x=0.01, ha="left", fontsize=13,
                 fontweight="bold")
    fig.text(0.01, 0.005, PHASE_NOTE, color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(plots / "ts_power_util_run.png", dpi=120)
    plt.close(fig)


STRESS_BANDS = [("stress", "#fbdada"), ("cooldown", "#e6e6e6")]
STRESS_NOTE = "gpu-burn stress test · bands: red = burn · grey = cool-down · unshaded = settle + 20 s baseline"


def stress_plots(run: Path, title: str, plots: Path):
    """gpu-burn stress: timeline of temps / power / clocks / fan, and steady-state bars per run."""
    t = pd.read_csv(run / "stress_telemetry.csv")
    t = t[~t.phase.isin(["done"])]
    if t.empty:
        return
    t["min"] = (t.t - t.t.min()) / 60
    t["segment"] = t.phase.str.split("|").str[0]
    t["kind"] = t.phase.str.split("|").str[1].fillna("")
    gpus = sorted(t.gpu.unique())
    host = t[t.gpu == gpus[0]].reset_index(drop=True)
    n = len(gpus) + 3
    fig, axes = plt.subplots(n, 1, figsize=(16, 3.2 * n + 0.8), sharex=True)
    for ax, g in zip(axes, gpus):
        d = t[t.gpu == g]
        for col, lab, c in TEMP_COLS:
            ax.plot(d["min"], d[col], color=c, linewidth=1.0, label=lab)
        ax.set_ylabel("°C")
        ax.set_ylim(0, max(100, float(d[[c for c, _, _ in TEMP_COLS]].max().max()) + 5))
        ax.set_title(f"GPU{g} temperatures", loc="left", pad=22)
    pa, ca, fa = axes[len(gpus):]
    for gi, g in enumerate(gpus):
        d = t[t.gpu == g]
        pa.plot(d["min"], d.power_w, color=SERIES[gi], linewidth=1.0, label=f"GPU{g}")
        ca.plot(d["min"], d.sm_clock_mhz, color=SERIES[gi], linewidth=1.0, label=f"GPU{g}")
        fa.plot(d["min"], d.fan_pct, color=SERIES[gi], linewidth=1.0, label=f"GPU{g}")
    pa.set_ylabel("W"); pa.set_title("Board power", loc="left", pad=22)
    ca.set_ylabel("MHz"); ca.set_title("SM clock", loc="left", pad=22)
    fa.set_ylabel("%"); fa.set_ylim(0, 105); fa.set_title("Fan speed", loc="left", pad=22)
    for kind, color in STRESS_BANDS:
        mask = host.kind == kind
        starts = host["min"][mask & ~mask.shift(fill_value=False)]
        ends = host["min"][mask & ~mask.shift(-1, fill_value=False)]
        for s0, s1 in zip(starts, ends):
            for ax in axes:
                ax.axvspan(s0, s1, color=color, alpha=0.7, linewidth=0, zorder=0)
    for ax in axes:
        ymax = ax.get_ylim()[1]
        for seg, d in host[host.kind == "stress"].groupby("segment", sort=False):
            name = "all GPUs" if seg == "all" else seg.upper()
            ax.text((d["min"].min() + d["min"].max()) / 2, ymax, name, ha="center", va="bottom", fontsize=8,
                    color=INK2)
        ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1), fontsize=8)
    axes[-1].set_xlabel("minutes since stress test start")
    fig.suptitle(f"{title} — gpu-burn stress test", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.005, STRESS_NOTE, color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(plots / "stress_timeline.png", dpi=120)
    plt.close(fig)

    s = pd.read_csv(run / "stress.csv")
    s = s[s.loaded]
    if s.empty:
        return
    metrics = [("temp_core_steady_c", "Core (steady)", "°C"), ("temp_hotspot_steady_c", "Hotspot (steady)", "°C"),
               ("temp_vram_steady_c", "VRAM junction (steady)", "°C"), ("power_steady_w", "Board power (steady)", "W"),
               ("sm_clock_steady_mhz", "SM clock (steady)", "MHz"), ("fan_steady_pct", "Fan (steady)", "%")]
    runs = list(dict.fromkeys(s.run))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    w = 0.8 / len(gpus)
    for ax, (col, lab, unit) in zip(axes.flat, metrics):
        for gi, g in enumerate(gpus):
            xs, ys = [], []
            for ri, r in enumerate(runs):
                v = s[(s.run == r) & (s.gpu == g)][col]
                if len(v) and pd.notna(v.iloc[0]):
                    xs.append(ri + (gi - (len(gpus) - 1) / 2) * w)
                    ys.append(float(v.iloc[0]))
            color = [BLUE_DARK, BLUE_LIGHT][gi % 2] if len(gpus) <= 2 else SERIES[gi]
            bars = ax.bar(xs, ys, width=w * 0.92, color=color, label=f"GPU{g}")
            ax.bar_label(bars, fmt="%.0f", fontsize=8, color=INK2, padding=2)
        ax.set_xticks(range(len(runs)), ["all GPUs" if r == "all" else f"{r.upper()} alone" for r in runs])
        ax.set_title(lab, loc="left"); ax.set_ylabel(unit)
        ax.margins(y=0.12)
        ax.grid(axis="x", visible=False)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=len(l), fontsize=9)
    fig.suptitle(f"{title} — gpu-burn steady state (last 60 s of each burn)", x=0.01, ha="left", fontsize=13,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(plots / "stress_summary.png", dpi=120)
    plt.close(fig)


def plot_run(run: Path) -> pd.DataFrame | None:
    sweep = run / "sweep.csv"
    sysinfo = json.loads((run / "system.json").read_text())
    unit = sysinfo.get("card_id") or sysinfo["combo"]
    if (run / "stress.csv").exists():
        (run / "plots").mkdir(exist_ok=True)
        stress_plots(run, unit, run / "plots")
    if not sweep.exists():
        print(f"skip sweep plots for {run}: no sweep.csv")
        return None
    df = pd.read_csv(sweep)
    a = agg(df)
    plots = run / "plots"
    plots.mkdir(exist_ok=True)
    gnames = ", ".join(f"GPU{g['index']} {g['name'].replace('NVIDIA GeForce ', '')} {round(g['vram_total_mib']/1024)}GB"
                       for g in sysinfo["gpus"])
    title = f"{unit}  ·  {sysinfo.get('model', 'Qwen4-35B-A3B MXFP8')}  ·  {gnames}"
    gpus = [g["index"] for g in sysinfo["gpus"]]
    a.to_csv(run / "sweep_summary.csv", index=False)
    throughput(a, title, plots / "throughput.png")
    per_gpu_bars(a, gpus, [("dc_gpu{g}_vram_peak_mib", "VRAM peak", "MiB")], title, plots / "vram.png",
                 ref={"dc_gpu{g}_vram_peak_mib": sysinfo["gpus"][0]["vram_total_mib"]})
    per_gpu_bars(a, gpus, [("dc_gpu{g}_temp_core_peak_c", "Core temp peak", "°C"),
                           ("dc_gpu{g}_temp_hotspot_peak_c", "Hotspot temp peak", "°C"),
                           ("dc_gpu{g}_temp_vram_peak_c", "VRAM junction peak", "°C")], title, plots / "temps.png")
    per_gpu_bars(a, gpus, [("dc_gpu{g}_power_mean_w", "Power mean", "W"),
                           ("dc_gpu{g}_util_mean_pct", "GPU utilisation", "%"),
                           ("dc_gpu{g}_pcie_rx_mean_mbps", "PCIe RX (host→GPU)", "MB/s")], title, plots / "power_util_pcie.png")
    host_bars(a, title, plots / "host.png")
    temp_states(run, a, gpus, unit, plots / "temps_idle_vs_load.png")
    run_timeseries(run, unit, plots)
    if (run / "pcie.csv").exists():
        pcie_plot(run / "pcie.csv", unit, plots / "pcie.png")
    for tel in sorted(run.glob("telemetry_*.csv")):
        timeseries(tel, f"{unit} · {tel.stem.replace('telemetry_', '')}", plots / f"ts_{tel.stem[10:]}.png")
    print(f"plots -> {plots}")
    return a


def compare(summary: pd.DataFrame, out_dir: Path):
    """Best layout per card / combo (spec off and on), prefill and decode vs depth."""
    combos = list(dict.fromkeys(summary.unit))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, metric, label in [(axes[0], "prefill_tps", "Prefill (tokens/s)"), (axes[1], "decode_tps", "Decode (tokens/s)")]:
        for ci, combo in enumerate(combos):
            for spec in ("off", "on"):
                d = summary[(summary.unit == combo) & (summary.spec == spec)]
                if d.empty:
                    continue
                best = d.loc[d.groupby("depth_target")[metric].idxmax()].sort_values("depth_target")
                ax.plot(best.depth_target, best[metric], color=SERIES[ci % len(SERIES)],
                        label=f"{combo} · spec {spec}", **SPEC_STYLE[spec])
        ax.set_xscale("log", base=2)
        depths = sorted(summary.depth_target.unique())
        ax.set_xticks(depths, [depth_label(x) for x in depths])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Context depth (prompt tokens)")
        ax.set_ylabel(label)
        ax.set_title(label.split(" (")[0] + " — per card, and best layout per GPU combo", loc="left")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "compare_throughput.png", dpi=140)
    plt.close(fig)


README = RESULTS.parent / "README.md"
TABLE_START, TABLE_END = "<!-- cards-table:start -->", "<!-- cards-table:end -->"
TABLE_DEPTHS = [4096, 16384, 65536, 131072]


def _fmt_series(d: pd.DataFrame, col: str, k: bool = False) -> str:
    vals = []
    for depth in TABLE_DEPTHS:
        v = d[d.depth_target == depth][col]
        if v.empty or pd.isna(v.iloc[0]):
            vals.append("–")
        else:
            x = float(v.iloc[0])
            vals.append(f"{x / 1000:.1f}K" if k and x >= 1000 else f"{x:.0f}")
    return " / ".join(vals)


def _temps(vals) -> str:
    return " / ".join("–" if v is None or pd.isna(v) else f"{v:.0f}" for v in vals)


def card_row(run: Path, a: pd.DataFrame | None) -> dict:
    """README facts for one card run: identity, PCIe, idle + inference-load temps, single-card throughput."""
    info = json.loads((run / "system.json").read_text())
    g = info["gpus"][0]
    i = g["index"]
    sensors = ["temp_core_c", "temp_hotspot_c", "temp_vram_c"]
    row = {"card": info["card_id"], "name": g["name"].replace("NVIDIA ", ""), "uuid": g["uuid"],
           "vram_gib": round(g["vram_total_mib"] / 1024), "run": run.name}
    pcie = run / "pcie.csv"
    if pcie.exists():
        p = pd.read_csv(pcie)
        h2d = p[p.test == "h2d_pinned"]
        h2d = h2d[h2d.size_mb == h2d.size_mb.max()]
        row["pcie_link"] = f"Gen{int(p.link_gen.max())} x{int(p.link_width.max())}"
        row["pcie_h2d_gbps"] = round(float(h2d.gbps.mean()), 1) if not h2d.empty else None
    idle = run / "idle.csv"
    if idle.exists():
        r = pd.read_csv(idle).iloc[0]
        row.update({f"idle_{s}": r.get(f"{s}_mean") for s in sensors})
    stress = run / "stress.csv"
    if stress.exists():  # gpu-burn with this card alone: steady FP32 throughput and power (last 60 s)
        st = pd.read_csv(stress).dropna(subset=["gflops_steady"])
        if not st.empty:
            row["gpuburn_tflops"] = round(float(st.gflops_steady.iloc[0]) / 1000, 1)
            row["gpuburn_power_w"] = round(float(st.power_steady_w.iloc[0]))
    tels = [run / f"telemetry_gpu{i}_spec-off.csv"]
    if not tels[0].exists():  # no single-card mode (e.g. Turing TP2): this card's samples from the multi-GPU run
        tels = sorted((RESULTS / "combos" / info.get("session_combo", "") / run.name).glob("telemetry_*_spec-off.csv"))
        row["load_from"] = ",".join(f.stem.split("_")[1] for f in tels)
    frames = [pd.read_csv(f) for f in tels if f.exists()]
    if frames:
        t = pd.concat(frames)
        t = t[(t.gpu == i) & t.phase.fillna("").str.contains(r"\|(?:prefill|decode)$")]
        row.update({f"load_{s}": t[s].mean() for s in sensors})
    elif stress.exists() and "gpuburn_tflops" in row:  # stress-only session: gpu-burn steady temps instead
        st = pd.read_csv(stress).dropna(subset=["gflops_steady"]).iloc[0]
        row.update({f"load_{s}": st.get(s[:-2] + "_steady_c") for s in sensors})
        row["load_from"] = "gpu-burn"
    if a is not None:
        d = a[(a.layout == f"gpu{i}") & (a.spec == "off")]
        don = a[(a.layout == f"gpu{i}") & (a.spec == "on")]
        row["prefill"] = _fmt_series(d, "prefill_tps", k=True)
        row["decode"] = _fmt_series(d, "decode_tps")
        row["decode_spec"] = _fmt_series(don, "decode_tps")
        for depth in TABLE_DEPTHS:
            for col, src in [("prefill_tps", d), ("decode_tps", d)]:
                v = src[src.depth_target == depth][col]
                row[f"{col}_{depth // 1024}k"] = round(float(v.iloc[0]), 1) if not v.empty else None
            v = don[don.depth_target == depth]["decode_tps"]
            row[f"decode_spec_tps_{depth // 1024}k"] = round(float(v.iloc[0]), 1) if not v.empty else None
    return row


def combo_row(run: Path, a: pd.DataFrame | None) -> dict | None:
    info = json.loads((run / "system.json").read_text())
    if a is None or a.empty:
        return None
    best = {}
    for spec in ("off", "on"):
        d = a[a.spec == spec]
        if d.empty:
            continue
        lay = d.groupby("layout").decode_tps.mean().idxmax()
        best[spec] = d[d.layout == lay]
    off = best.get("off", pd.DataFrame(columns=["depth_target"]))
    on = best.get("on", pd.DataFrame(columns=["depth_target"]))
    return {"combo": f"[{info['combo']}](results/combos/{info['combo']})", "cards": ", ".join(f"`…{g['uuid'][-6:]}`" for g in info.get("gpus", [])) or ", ".join(info.get("cards", [])),
            "engine": f"{info.get('engine', 'Basalt-Ampere')} · {info.get('model', 'Qwen4-35B-A3B MXFP8').replace('Qwen4-35B-A3B ', '')}"
                      + ("".join(x for x, on in [(" · host ring", "exchange" in info.get("sweep", {})),
                                                  (", FP16 unlocked", info.get("sweep", {}).get("turing_unlock"))] if on)),
            "run": run.name,
            "layout": off.layout.iloc[0] if len(off) else "", "prefill": _fmt_series(off, "prefill_tps", k=True),
            "decode": _fmt_series(off, "decode_tps"), "decode_spec": _fmt_series(on, "decode_tps")}


def _date(stamp: str) -> str:
    """Run folder stamp (YYYYMMDD-HHMMSS[_tag]) to YYYY-MM-DD."""
    return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}" if stamp[:8].isdigit() else "–"


def update_readme(cards: list[dict], combos: list[dict]):
    hdr = ("| Card | UUID | Tested | VRAM | PCIe link · H2D | Idle temp °C | Load temp °C | gpu-burn FP32 | "
           "Prefill t/s | Decode t/s | Decode t/s, spec on |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for r in cards:
        pcie = f"{r['pcie_link']} · {r.get('pcie_h2d_gbps', '–')} GB/s" if pd.notna(r.get("pcie_link")) else "–"
        load_note = f" ({r['load_from']})" if r.get("load_from") else ""
        burn = (f"{r['gpuburn_tflops']:.1f} TFLOPS · {r['gpuburn_power_w']} W"
                if pd.notna(r.get("gpuburn_tflops")) else "–")
        lines.append(f"| [{r['name']}](results/cards/{r['card']}) | `…{r['uuid'][-6:]}` | {_date(r['run'])} | "
                     f"{r['vram_gib']} GB | {pcie} | "
                     f"{_temps([r.get('idle_temp_core_c'), r.get('idle_temp_hotspot_c'), r.get('idle_temp_vram_c')])} | "
                     f"{_temps([r.get('load_temp_core_c'), r.get('load_temp_hotspot_c'), r.get('load_temp_vram_c')])}{load_note} | {burn} | "
                     f"{r.get('prefill', '–')} | {r.get('decode', '–')} | {r.get('decode_spec', '–')} |")
    md = hdr + "\n".join(lines) + "\n"
    md += ("\nUUID = last 6 hex digits of the NVIDIA GPU UUID (full UUID in [results/cards.csv](results/cards.csv) and each "
           "run's system.json). Tested = date of the run shown.\n"
           "Temps are core / hotspot / VRAM junction. Idle = no engine loaded, after temps settle. "
           "Load = mean over prefill + decode, single card, spec off "
           "(a layout name in brackets: the card has no single-card mode, so its share of that multi-GPU run; "
           "(gpu-burn): no inference run, gpu-burn steady temps instead).\n"
           "gpu-burn FP32 = steady SGEMM throughput and power over the last 60 s of a 5 min run, card alone "
           "(FP32 CUDA cores, not tensor cores; every card ran at its power limit).\n"
           "Throughput is at 4K / 16K / 64K / 128K context, single card. PCIe H2D = pinned host→GPU copy, 1 GiB.\n"
           "Full rows: [results/cards.csv](results/cards.csv).\n")
    if combos:
        md += ("\n**Multi-GPU combinations** (best layout by decode speed):\n\n"
               "| Combo | Cards | Tested | Engine · quant | Layout | Prefill t/s | Decode t/s | Decode t/s, spec on |\n"
               "|---|---|---|---|---|---|---|---|\n")
        md += "\n".join(f"| {c['combo']} | {c['cards']} | {_date(c['run'])} | {c['engine']} | `{c['layout']}` | {c['prefill']} | {c['decode']} | "
                        f"{c['decode_spec']} |" for c in combos) + "\n"
    text = README.read_text()
    block = f"{TABLE_START}\n{md}{TABLE_END}"
    if TABLE_START in text:
        text = re.sub(re.escape(TABLE_START) + r".*?" + re.escape(TABLE_END), lambda _: block, text, flags=re.S)
    else:
        text = text.replace("\n## Results\n", f"\n## Cards tested\n\n{block}\n\n## Results\n", 1)
    README.write_text(text)
    print(f"README table -> {README}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", type=Path)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.run:
        plot_run(args.run)
        return
    frames, cards, combos = [], [], []
    for kind in ("cards", "combos"):
        base = RESULTS / kind
        for unit_dir in sorted(p for p in base.iterdir() if p.is_dir()) if base.exists() else []:
            runs = sorted(p for p in unit_dir.iterdir() if (p / "system.json").exists())
            # the latest run with a sweep feeds the summary and README (a stress-only session, e.g. a new pair of an
            # already-tested model, must not hide the pair's throughput); with no sweep at all, the latest run
            swept = [p for p in runs if (p / "sweep.csv").exists()]
            ref = swept[-1] if swept else runs[-1] if runs else None
            for run in runs:
                a = plot_run(run)
                if run != ref:
                    continue
                if a is not None:
                    a = a.copy()
                    a.insert(0, "unit", unit_dir.name)
                    a.insert(1, "run", run.name)
                    frames.append(a)
                if kind == "cards":
                    cards.append(card_row(run, a))
                elif (r := combo_row(run, a)) is not None:
                    combos.append(r)
    if frames:
        summary = pd.concat(frames, ignore_index=True)
        summary.to_csv(RESULTS / "summary.csv", index=False)
        compare(summary, RESULTS)
        print(f"summary -> {RESULTS / 'summary.csv'}")
    if cards:
        pd.DataFrame(cards).to_csv(RESULTS / "cards.csv", index=False)
        update_readme(cards, combos)


if __name__ == "__main__":
    main()
