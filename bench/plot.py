"""Plots for one sweep run (results/<combo>/<stamp>/plots/) and a cross-combo comparison (results/).

Usage:
  python bench/plot.py results/<combo>/<stamp>     # one run
  python bench/plot.py --all                        # every run + results/summary.csv + results/compare_*.png
"""
from __future__ import annotations

import argparse
import json
import os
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
LAYOUT_ORDER = ["gpu0", "gpu1", "gpu2", "gpu3", "2gpu-peer", "2gpu-split", "2gpu-tensor"]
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


def timeseries(tel_csv: Path, title: str, out: Path):
    t = pd.read_csv(tel_csv)
    if t.empty:
        return
    t["s"] = t.t - t.t.min()
    gpus = sorted(t.gpu.unique())
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    temp_cols = [("temp_core_c", "core", SERIES[0]), ("temp_hotspot_c", "hotspot", SERIES[1]),
                 ("temp_vram_c", "VRAM junction", SERIES[2])]
    gstyle = ["-", "--", ":", "-."]
    for gi, g in enumerate(gpus):
        d = t[t.gpu == g]
        for col, lab, c in temp_cols:
            axes[0].plot(d.s, d[col], color=c, linestyle=gstyle[gi], linewidth=1.4, label=f"GPU{g} {lab}")
        axes[1].plot(d.s, d.power_w, color=SERIES[gi], linewidth=1.4, label=f"GPU{g}")
        axes[2].plot(d.s, d.vram_used_mib / 1024, color=SERIES[gi], linewidth=1.4, label=f"GPU{g}")
    h = t[t.gpu == gpus[0]]
    axes[3].plot(h.s, h.engine_cpu_pct / 100, color=SERIES[0], linewidth=1.4, label="engine (cores busy)")
    axes[3].plot(h.s, h.cpu_pct / 100 * (os.cpu_count() or 1), color=SERIES[1], linewidth=1.4,
                 label="whole system (cores busy)")
    # phase shading: prefill vs decode
    phase = h.phase.fillna("")
    for kind, color in (("prefill", "#cce3fd"), ("decode", "#ffe4cc")):
        mask = phase.str.endswith("|" + kind)
        starts = h.s[mask & ~mask.shift(fill_value=False)]
        ends = h.s[mask & ~mask.shift(-1, fill_value=False)]
        for s0, s1 in zip(starts, ends):
            for ax in axes:
                ax.axvspan(s0, s1, color=color, alpha=0.5, linewidth=0)
    axes[0].set_ylabel("°C"); axes[0].set_title("Temperatures", loc="left")
    axes[1].set_ylabel("W"); axes[1].set_title("Board power", loc="left")
    axes[2].set_ylabel("GiB"); axes[2].set_title("VRAM used", loc="left")
    axes[3].set_ylabel("cores"); axes[3].set_title("Engine CPU use (100% = one core)", loc="left")
    axes[3].set_xlabel("seconds since server start   (blue band = prefill, orange band = decode)")
    for ax in axes:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_run(run: Path) -> pd.DataFrame | None:
    sweep = run / "sweep.csv"
    if not sweep.exists():
        print(f"skip {run}: no sweep.csv")
        return None
    sysinfo = json.loads((run / "system.json").read_text())
    df = pd.read_csv(sweep)
    a = agg(df)
    plots = run / "plots"
    plots.mkdir(exist_ok=True)
    gnames = ", ".join(f"GPU{g['index']} {g['name'].replace('NVIDIA GeForce ', '')} {round(g['vram_total_mib']/1024)}GB"
                       for g in sysinfo["gpus"])
    title = f"{sysinfo['combo']}  ·  Qwen4-35B-A3B MXFP8  ·  {gnames}"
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
    if (run / "pcie.csv").exists():
        pcie_plot(run / "pcie.csv", sysinfo["combo"], plots / "pcie.png")
    for tel in sorted(run.glob("telemetry_*.csv")):
        timeseries(tel, f"{sysinfo['combo']} · {tel.stem.replace('telemetry_', '')}", plots / f"ts_{tel.stem[10:]}.png")
    print(f"plots -> {plots}")
    return a


def compare(summary: pd.DataFrame, out_dir: Path):
    """Best layout per combo (spec off and on), prefill and decode vs depth."""
    combos = list(dict.fromkeys(summary.combo))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, metric, label in [(axes[0], "prefill_tps", "Prefill (tokens/s)"), (axes[1], "decode_tps", "Decode (tokens/s)")]:
        for ci, combo in enumerate(combos):
            for spec in ("off", "on"):
                d = summary[(summary.combo == combo) & (summary.spec == spec)]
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
        ax.set_title(label.split(" (")[0] + " — best layout per GPU combo", loc="left")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "compare_throughput.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", type=Path)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.run:
        plot_run(args.run)
        return
    frames = []
    for combo_dir in sorted(p for p in RESULTS.iterdir() if p.is_dir() and not p.name.startswith("_")):
        runs = sorted(p for p in combo_dir.iterdir() if (p / "sweep.csv").exists())
        for run in runs:
            a = plot_run(run)
            if a is not None and run == runs[-1]:  # latest run per combo goes in the summary
                a.insert(1, "run", run.name)
                frames.append(a)
    if frames:
        summary = pd.concat(frames, ignore_index=True)
        summary.to_csv(RESULTS / "summary.csv", index=False)
        compare(summary, RESULTS)
        print(f"summary -> {RESULTS / 'summary.csv'}")


if __name__ == "__main__":
    main()
