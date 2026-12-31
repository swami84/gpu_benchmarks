"""Background telemetry sampler: NVML (VRAM, power, clocks, PCIe link + throughput, throttle reasons),
gputemps (core / hotspot-junction / VRAM temps via sudo), and psutil (system + engine CPU / RAM)."""
from __future__ import annotations

import csv
import json
import subprocess
import threading
import time
from pathlib import Path

import psutil
import pynvml

FIELDS = [
    "t", "phase", "gpu", "vram_used_mib", "util_gpu_pct", "util_mem_pct", "power_w", "sm_clock_mhz", "mem_clock_mhz",
    "pcie_gen", "pcie_width", "pcie_tx_mbps", "pcie_rx_mbps", "fan_pct", "throttle_reasons",
    "temp_core_c", "temp_hotspot_c", "temp_vram_c",
    "cpu_pct", "engine_cpu_pct", "ram_used_gib", "engine_rss_gib",
]


class GpuTemps:
    """Reads `sudo -n gputemps --json` lines in a background process; keeps the latest reading per GPU."""

    def __init__(self, refresh_ms: int):
        self.latest: dict[int, dict] = {}
        self.ok = False
        try:
            self.proc = subprocess.Popen(["sudo", "-n", "/usr/local/bin/gputemps", "--json", "--refresh-ms",
                                          str(refresh_ms)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         text=True, bufsize=1)
            threading.Thread(target=self._read, daemon=True).start()
        except OSError:
            self.proc = None

    def _read(self):
        for line in self.proc.stdout:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            for g in obj.get("gpus", []):
                self.latest[g["index"]] = g
            self.ok = True

    def stop(self):
        if self.proc:
            self.proc.terminate()


class Telemetry:
    def __init__(self, out_csv: Path, interval_s: float = 0.5):
        self.out_csv = out_csv
        self.interval = interval_s
        self.phase = "idle"
        self.engine_pids: list[int] = []
        self._stop = threading.Event()
        self.rows: list[dict] = []
        self._lock = threading.Lock()
        pynvml.nvmlInit()
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        self.temps = GpuTemps(int(interval_s * 1000))
        self._procs: dict[int, psutil.Process] = {}

    # --- engine process tracking (server + its engine child) ---
    def set_engine_root(self, pid: int | None):
        self._procs = {}
        if pid is None:
            return
        try:
            root = psutil.Process(pid)
            for p in [root] + root.children(recursive=True):
                p.cpu_percent(None)
                self._procs[p.pid] = p
        except psutil.NoSuchProcess:
            pass

    def _engine_usage(self):
        cpu = rss = 0.0
        # pick up children spawned after set_engine_root
        for p in list(self._procs.values()):
            try:
                for c in p.children(recursive=True):
                    if c.pid not in self._procs:
                        c.cpu_percent(None)
                        self._procs[c.pid] = c
            except psutil.NoSuchProcess:
                pass
        for pid, p in list(self._procs.items()):
            try:
                cpu += p.cpu_percent(None)
                rss += p.memory_info().rss
            except psutil.NoSuchProcess:
                self._procs.pop(pid, None)
        return cpu, rss / 2**30

    def _sample(self):
        t = time.time()
        cpu = psutil.cpu_percent(None)
        vm = psutil.virtual_memory()
        ecpu, erss = self._engine_usage()
        rows = []
        for i, h in enumerate(self.handles):
            def q(fn, *a, default=None):
                try:
                    return fn(h, *a)
                except pynvml.NVMLError:
                    return default
            mem = q(pynvml.nvmlDeviceGetMemoryInfo)
            util = q(pynvml.nvmlDeviceGetUtilizationRates)
            tmp = self.temps.latest.get(i, {})
            rows.append({
                "t": round(t, 3), "phase": self.phase, "gpu": i,
                "vram_used_mib": mem.used // 2**20 if mem else None,
                "util_gpu_pct": util.gpu if util else None, "util_mem_pct": util.memory if util else None,
                "power_w": (q(pynvml.nvmlDeviceGetPowerUsage) or 0) / 1000,
                "sm_clock_mhz": q(pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_SM),
                "mem_clock_mhz": q(pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_MEM),
                "pcie_gen": q(pynvml.nvmlDeviceGetCurrPcieLinkGeneration),
                "pcie_width": q(pynvml.nvmlDeviceGetCurrPcieLinkWidth),
                "pcie_tx_mbps": round((q(pynvml.nvmlDeviceGetPcieThroughput, pynvml.NVML_PCIE_UTIL_TX_BYTES) or 0) / 1024, 1),
                "pcie_rx_mbps": round((q(pynvml.nvmlDeviceGetPcieThroughput, pynvml.NVML_PCIE_UTIL_RX_BYTES) or 0) / 1024, 1),
                "fan_pct": q(pynvml.nvmlDeviceGetFanSpeed),
                "throttle_reasons": q(pynvml.nvmlDeviceGetCurrentClocksEventReasons, default=0),
                "temp_core_c": tmp.get("core", q(pynvml.nvmlDeviceGetTemperature, pynvml.NVML_TEMPERATURE_GPU)),
                "temp_hotspot_c": tmp.get("junction") or None,  # gputemps reports 0 when a card has no such sensor
                "temp_vram_c": tmp.get("vram") or None,
                "cpu_pct": cpu, "engine_cpu_pct": round(ecpu, 1),
                "ram_used_gib": round((vm.total - vm.available) / 2**30, 2), "engine_rss_gib": round(erss, 2),
            })
        with self._lock:
            self.rows.extend(rows)

    def _loop(self):
        psutil.cpu_percent(None)
        while not self._stop.is_set():
            t0 = time.time()
            self._sample()
            self._stop.wait(max(0.0, self.interval - (time.time() - t0)))

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def mark(self) -> int:
        with self._lock:
            return len(self.rows)

    def slice(self, start: int, end: int | None = None) -> list[dict]:
        with self._lock:
            return self.rows[start:end]

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)
        self.temps.stop()
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with self.out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(self.rows)


def summarize(rows: list[dict], gpus: list[int], prefix: str) -> dict:
    """Peak / mean figures over a telemetry slice, per GPU in `gpus` plus host figures."""
    out = {}
    for g in gpus:
        r = [x for x in rows if x["gpu"] == g]
        if not r:
            continue
        def mx(k):
            v = [x[k] for x in r if x[k] is not None]
            return max(v) if v else None
        def mean(k):
            v = [x[k] for x in r if x[k] is not None]
            return round(sum(v) / len(v), 1) if v else None
        out.update({
            f"{prefix}gpu{g}_vram_peak_mib": mx("vram_used_mib"),
            f"{prefix}gpu{g}_power_mean_w": mean("power_w"),
            f"{prefix}gpu{g}_power_peak_w": mx("power_w"),
            f"{prefix}gpu{g}_util_mean_pct": mean("util_gpu_pct"),
            f"{prefix}gpu{g}_temp_core_peak_c": mx("temp_core_c"),
            f"{prefix}gpu{g}_temp_hotspot_peak_c": mx("temp_hotspot_c"),
            f"{prefix}gpu{g}_temp_vram_peak_c": mx("temp_vram_c"),
            f"{prefix}gpu{g}_sm_clock_mean_mhz": mean("sm_clock_mhz"),
            f"{prefix}gpu{g}_pcie_gen_max": mx("pcie_gen"),
            f"{prefix}gpu{g}_pcie_rx_mean_mbps": mean("pcie_rx_mbps"),
            f"{prefix}gpu{g}_pcie_tx_mean_mbps": mean("pcie_tx_mbps"),
        })
    host = [x for x in rows if x["gpu"] == (gpus[0] if gpus else 0)]
    if host:
        out[f"{prefix}cpu_mean_pct"] = round(sum(x["cpu_pct"] for x in host) / len(host), 1)
        out[f"{prefix}engine_cpu_mean_pct"] = round(sum(x["engine_cpu_pct"] for x in host) / len(host), 1)
        out[f"{prefix}ram_used_peak_gib"] = max(x["ram_used_gib"] for x in host)
        out[f"{prefix}engine_rss_peak_gib"] = max(x["engine_rss_gib"] for x in host)
    return out
