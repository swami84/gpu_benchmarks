"""PCIe bandwidth test: per-GPU H2D / D2H (pinned + pageable), bidirectional, and GPU<->GPU copies.
Samples the live PCIe link gen/width under load via NVML (idle links drop to Gen1 to save power)."""
from __future__ import annotations

import argparse
import csv
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import pynvml  # noqa: E402
import torch  # noqa: E402

SIZE_MB = [16, 64, 256, 1024]
ITERS = 10


def link_under_load(gpu: int, stop: threading.Event, out: dict):
    h = pynvml.nvmlDeviceGetHandleByIndex(gpu)
    gens, widths = [], []
    while not stop.is_set():
        gens.append(pynvml.nvmlDeviceGetCurrPcieLinkGeneration(h))
        widths.append(pynvml.nvmlDeviceGetCurrPcieLinkWidth(h))
        time.sleep(0.05)
    out["gen"] = max(gens) if gens else None
    out["width"] = max(widths) if widths else None


def timed_copy(dst, src, iters, streams=None):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def gbps(nbytes, sec):
    return nbytes / sec / 1e9


def run(out_csv: Path):
    pynvml.nvmlInit()
    n = torch.cuda.device_count()
    rows = []
    for g in range(n):
        dev = torch.device(f"cuda:{g}")
        torch.cuda.set_device(dev)
        name = torch.cuda.get_device_name(g)
        for mb in SIZE_MB:
            nbytes = mb * 2**20
            pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
            pageable = torch.empty(nbytes, dtype=torch.uint8)
            d = torch.empty(nbytes, dtype=torch.uint8, device=dev)
            d.copy_(pinned)  # warm
            for test, dst, src in [("h2d_pinned", d, pinned), ("d2h_pinned", pinned, d),
                                   ("h2d_pageable", d, pageable), ("d2h_pageable", pageable, d)]:
                stop, link = threading.Event(), {}
                th = threading.Thread(target=link_under_load, args=(g, stop, link))
                th.start()
                sec = timed_copy(dst, src, ITERS)
                stop.set(); th.join()
                rows.append({"test": test, "src_gpu": g, "dst_gpu": g, "gpu_name": name, "size_mb": mb,
                             "gbps": round(gbps(nbytes, sec), 2), "link_gen": link["gen"], "link_width": link["width"]})
            # bidirectional: H2D and D2H at once on two streams
            d2 = torch.empty(nbytes, dtype=torch.uint8, device=dev)
            pinned2 = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
            s1, s2 = torch.cuda.Stream(dev), torch.cuda.Stream(dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(ITERS):
                with torch.cuda.stream(s1):
                    d.copy_(pinned, non_blocking=True)
                with torch.cuda.stream(s2):
                    pinned2.copy_(d2, non_blocking=True)
            torch.cuda.synchronize()
            sec = (time.perf_counter() - t0) / ITERS
            rows.append({"test": "bidir_pinned", "src_gpu": g, "dst_gpu": g, "gpu_name": name, "size_mb": mb,
                         "gbps": round(gbps(2 * nbytes, sec), 2), "link_gen": None, "link_width": None})
            del pinned, pageable, d, d2, pinned2
            torch.cuda.empty_cache()
    # GPU <-> GPU
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            p2p = torch.cuda.can_device_access_peer(a, b)
            for mb in SIZE_MB:
                nbytes = mb * 2**20
                src = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{a}")
                dst = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{b}")
                dst.copy_(src)
                torch.cuda.synchronize(a); torch.cuda.synchronize(b)
                t0 = time.perf_counter()
                for _ in range(ITERS):
                    dst.copy_(src, non_blocking=True)
                torch.cuda.synchronize(a); torch.cuda.synchronize(b)
                sec = (time.perf_counter() - t0) / ITERS
                rows.append({"test": "p2p_direct" if p2p else "p2p_via_host", "src_gpu": a, "dst_gpu": b,
                             "gpu_name": torch.cuda.get_device_name(a), "size_mb": mb,
                             "gbps": round(gbps(nbytes, sec), 2), "link_gen": None, "link_width": None})
                del src, dst
                torch.cuda.empty_cache()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for r in run(args.out):
        if r["size_mb"] == 1024:
            print(f"{r['test']:14s} {r['src_gpu']}->{r['dst_gpu']}  {r['gbps']:6.2f} GB/s  "
                  f"link Gen{r['link_gen']} x{r['link_width']}" if r["link_gen"] else
                  f"{r['test']:14s} {r['src_gpu']}->{r['dst_gpu']}  {r['gbps']:6.2f} GB/s")
