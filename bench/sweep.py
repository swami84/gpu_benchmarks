"""Prefill / decode sweep over context depths for every GPU layout of the installed cards.

For each layout (each card alone, then peer mode across two cards) and each speculation setting
(--spec 0 and the pack's default drafter), it starts `basalt serve`, warms up, then sends streamed chat
requests of N prompt tokens with 256 forced output tokens (EOS banned), 3 repetitions per depth, each with a
unique prefix so nothing comes from the prompt cache. Telemetry runs throughout; per-request rows carry the
engine timings and the peak / mean telemetry of the prefill and decode phases.

Raw session under runs/<combo>/<stamp>/ (system.json, idle, pcie, sweep, telemetry, logs/), then split by
bench/organize.py into results/cards/<card>/<stamp>/ and results/combos/<combo>/<stamp>/.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BACKENDS, BASALT_DIR, MODEL, ROOT, RUNS, TURING_DIR, TURING_MODEL_DIR, basalt_env,  # noqa: E402
                    combo_id, system_info, write_json)
from telemetry import Telemetry, summarize  # noqa: E402
from organize import organize  # noqa: E402
from idle import measure_idle, stats as idle_stats  # noqa: E402

DEPTHS = [4096, 16384, 65536, 131072]
DECODE_TOKENS = 256
REPS = 3
PORT = 8080
MAX_CONTEXT = 135000
URL = f"http://127.0.0.1:{PORT}"
EOS_TEXT = "<|im_end|><|endoftext|>"
DONE_RE = re.compile(r"done\s+pp=(\d+)/(\d+)c.*?(?:hit=([\d.]+)%)?\s*(?:pcie=([\d.]+)%)?\s*$")
LOADED_RE = re.compile(r"loaded\s+([\d.]+)GiB\s+([\d.]+)s\s+(.*)$")
BACKEND = "basalt-ampere"  # set in main() from the installed cards (common.backend_for)
# basalt-turing TP2: MTP drafter depth + n-gram lookup for spec on, both 0 for spec off (the fork's defaults)
TP2_SPEC = {"on": {"spec": 3, "lookup": 15}, "off": {"draft": "none", "spec": 1, "lookup": 0}}  # engine needs spec 1..15
# engine settings from the fork's basalt_qwen4-tp2-nvlink-example.sh (IQ4_NL, context <= 700K: all experts in VRAM)
TP2_ENV = {"FNX_EXPERT_RAM_GIB": "0", "FNX_PF_PASS": "4", "FNX_PF_HCSPLIT_F16": "1", "FNX_PFX_ATTN_I8": "1",
           "FNX_MTP_EXPERTS": "q4_0", "FNX_L39_ZERO_HEADS": "1", "BASALT_TP2_GRAMMAR": "0"}


def layouts(n_gpus: int) -> list[dict]:
    if BACKEND == "basalt-turing-tp2":
        # the TP2 engine shards every layer over exactly two identical sm_75 cards; it has no single-card mode
        return [{"name": "2gpu-tp2", "gpu": "0,1", "mode": "tensor"}] if n_gpus >= 2 else []
    out = [{"name": f"gpu{i}", "gpu": str(i), "mode": None} for i in range(n_gpus)]
    if n_gpus >= 2:
        # MXFP8 packs run multi-GPU only in peer mode: split refuses MXFP8 experts, tensor needs an NVFP4 pack
        for mode in ("peer",):
            out.append({"name": f"2gpu-{mode}", "gpu": "0,1", "mode": mode})
    return out


def corpus_text() -> str:
    """Natural English text for prompts: Basalt + CUTLASS docs, repeated if short."""
    files = sorted((BASALT_DIR / "docs").rglob("*.md")) + sorted((ROOT / "third_party" / "cutlass").rglob("*.md"))
    text = "\n\n".join(f.read_text(errors="ignore") for f in files)
    while len(text) < 2_000_000:
        text += "\n\n" + text
    return text


class Server:
    def __init__(self, layout: dict, spec: str, log_path: Path):
        self.layout, self.spec, self.log_path = layout, spec, log_path
        self.proc = None

    def _tp2_cmd(self) -> tuple[list[str], dict, Path]:
        cfg = TURING_MODEL_DIR / f"tp2_spec-{self.spec}.json"
        write_json(cfg, {"version": 2, "engine": {
            "native": str(TURING_MODEL_DIR / "split-native-iq4nl-q8ple.gguf"),
            "mtp": str(TURING_MODEL_DIR / "mtp-bf16" / "rt-lr288-v2"),
            "max-context": MAX_CONTEXT, **TP2_SPEC[self.spec], "conversation-cache-mib": 0},
            "models": [{"model": str(TURING_MODEL_DIR / "tp2-meta.basalt"), "alias": "qwen4-35b-a3b-iq4nl-tp2",
                        "gpu": [int(g) for g in self.layout["gpu"].split(",")], "gpu-mode": "tensor"}]})
        cmd = [str(TURING_DIR / ".venv" / "bin" / "python"), "-m", "serve.server", "--engine-bin",
               "tools/tp2_engine.py", "--config", str(cfg), "--host", "127.0.0.1", "--port", str(PORT)]
        env = {**basalt_env(), "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": self.layout["gpu"], **TP2_ENV}
        if self.spec == "off":
            env["FNX_SPECULATE"] = "0"  # one row a window, no drafts
        return cmd, env, TURING_DIR

    def start(self, timeout_s=900) -> dict:
        if BACKEND == "basalt-turing-tp2":
            cmd, env, cwd = self._tp2_cmd()
        else:
            cmd = [str(BACKENDS[BACKEND]["dir"] / "bin" / "basalt"), "serve", "--model", str(MODEL), "--gpu", self.layout["gpu"],
                   "--max-context", str(MAX_CONTEXT), "--kv", "int8", "--port", str(PORT)]
            if self.layout["mode"]:
                cmd += ["--gpu-mode", self.layout["mode"]]
            if self.spec == "off":
                cmd += ["--spec", "0"]
            env, cwd = basalt_env(), ROOT
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("w")
        self.log.write("# " + " ".join(cmd) + "\n")
        self.log.flush()
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env,
                                     cwd=str(cwd), start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited ({self.proc.returncode}); see {self.log_path}")
            try:
                h = requests.get(URL + "/health", timeout=2).json()
                if h.get("loaded"):
                    return {"load_s": round(time.time() - t0, 1), **self.placement()}
            except (requests.RequestException, ValueError):
                pass
            time.sleep(3)
        raise TimeoutError("server did not load")

    def placement(self) -> dict:
        for line in self.log_path.read_text(errors="ignore").splitlines():
            m = LOADED_RE.search(line)
            if m:
                return {"weights_gib": float(m.group(1)), "placement": m.group(3).strip()}
        return {}

    def last_done(self) -> dict:
        lines = [l for l in self.log_path.read_text(errors="ignore").splitlines() if " done " in l and "pp=" in l]
        if not lines:
            return {}
        line = lines[-1]
        hit = re.search(r"hit=([\d.]+)%", line)
        pcie = re.search(r"pcie=([\d.]+)%", line)
        return {"expert_hit_pct": float(hit.group(1)) if hit else None,
                "experts_over_pcie_pct": float(pcie.group(1)) if pcie else None}

    def stop(self):
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()
        time.sleep(5)  # let VRAM free and clocks settle


class Prompter:
    def __init__(self, text: str):
        self.ids = requests.post(URL + "/tokenize", json={"content": text}, timeout=600).json()["tokens"]
        self.eos = requests.post(URL + "/tokenize", json={"content": EOS_TEXT}, timeout=30).json()["tokens"]
        self.rng = random.Random(1)

    def make(self, n_tokens: int) -> str:
        nonce = f"[benchmark request {uuid.uuid4().hex}]\n"
        n = n_tokens - 66  # nonce + instruction + chat template overhead (measured)
        start = self.rng.randrange(0, len(self.ids) - n)
        body = requests.post(URL + "/detokenize", json={"tokens": self.ids[start:start + n]}, timeout=120).json()
        body = body.get("content", body.get("text", ""))
        # the TP2 engine cannot ban EOS (no logit_bias), so ask for a long reply; decode_tokens records what came back
        tail = " Write at least 800 words." if BACKEND == "basalt-turing-tp2" else ""
        return nonce + body + "\n\nContinue writing this document." + tail


def stream_chat(prompt: str, max_tokens: int, eos_ids: list[int], tel: Telemetry, phase: str) -> dict:
    payload = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0,
               "stream": True, "chat_template_kwargs": {"enable_thinking": False}}
    if BACKEND != "basalt-turing-tp2":
        payload["logit_bias"] = {str(t): -100 for t in eos_ids}
    tel.phase = phase + "|prefill"
    m_pre = tel.mark()
    t0 = time.perf_counter()
    ttft = None
    timings, usage = {}, {}
    m_dec = None
    with requests.post(URL + "/v1/chat/completions", json=payload, stream=True, timeout=3600) as r:
        r.raise_for_status()
        for raw in r.iter_lines():
            if not raw or not raw.startswith(b"data: "):
                continue
            data = raw[6:]
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if ttft is None and obj.get("choices") and obj["choices"][0].get("delta", {}).get("content"):
                ttft = time.perf_counter() - t0
                tel.phase = phase + "|decode"
                m_dec = tel.mark()
            if obj.get("timings"):
                timings = obj["timings"]
            if obj.get("usage"):
                usage = obj["usage"]
    wall = time.perf_counter() - t0
    m_end = tel.mark()
    tel.phase = "idle"
    return {"timings": timings, "usage": usage, "ttft_s": ttft, "wall_s": wall,
            "tel_prefill": tel.slice(m_pre, m_dec or m_end), "tel_decode": tel.slice(m_dec, m_end) if m_dec else []}


def run_layout(layout, spec, run_dir, text, tel, gpu_ids, writer, sysinfo, depths, reps, layout_writer,
               loaded_idle_s):
    tag = f"{layout['name']}_spec-{spec}"
    srv = Server(layout, spec, run_dir / "logs" / f"serve_{tag}.log")
    tel.phase = f"{tag}|load"
    info = srv.start()
    tel.set_engine_root(srv.proc.pid)
    print(f"[{tag}] loaded in {info['load_s']}s  {info.get('placement', '')}", flush=True)
    try:
        used = [int(g) for g in layout["gpu"].split(",")]
        # loaded idle: weights in VRAM, server up, no requests
        lrow = {"combo": sysinfo["combo"], "layout": layout["name"], "gpus": layout["gpu"],
                "gpu_mode": layout["mode"] or "single", "spec": spec, "load_s": info["load_s"],
                "weights_gib": info.get("weights_gib"), "placement": info.get("placement"),
                "loaded_idle_s": loaded_idle_s}
        if loaded_idle_s > 0:
            tel.phase = f"{tag}|loaded_idle"
            m = tel.mark()
            time.sleep(loaded_idle_s)
            li = tel.slice(m)
            tel.phase = "idle"
            for g in used:
                lrow.update(idle_stats(li, g, f"li_gpu{g}_"))
            host = [x for x in li if x["gpu"] == used[0]]
            if host:
                lrow["li_engine_cpu_mean_pct"] = round(sum(x["engine_cpu_pct"] for x in host) / len(host), 1)
                lrow["li_engine_rss_gib"] = max(x["engine_rss_gib"] for x in host)
            print(f"[{tag}] loaded idle: " + "  ".join(
                f"GPU{g} core {lrow.get(f'li_gpu{g}_temp_core_c_mean')} / hotspot {lrow.get(f'li_gpu{g}_temp_hotspot_c_mean')}"
                f" / VRAM {lrow.get(f'li_gpu{g}_temp_vram_c_mean')} C, {lrow.get(f'li_gpu{g}_power_w_mean')} W"
                for g in used), flush=True)
        layout_writer(lrow)
        pr = Prompter(text)
        stream_chat(pr.make(1024), 64, pr.eos, tel, f"{tag}|warmup")
        for depth in depths:
            for rep in range(1, reps + 1):
                res = stream_chat(pr.make(depth), DECODE_TOKENS, pr.eos, tel, f"{tag}|{depth}|{rep}")
                t = res["timings"]
                row = {
                    "combo": sysinfo["combo"], "layout": layout["name"], "gpus": layout["gpu"],
                    "gpu_mode": layout["mode"] or "single", "spec": spec, "depth_target": depth, "rep": rep,
                    "prompt_tokens": t.get("prompt_n"), "cached_tokens": t.get("cache_n"),
                    "prefill_ms": t.get("prompt_ms"), "prefill_tps": t.get("prompt_per_second"),
                    "decode_tokens": t.get("predicted_n"), "decode_ms": t.get("predicted_ms"),
                    "decode_tps": t.get("predicted_per_second"),
                    "ttft_s": round(res["ttft_s"], 3) if res["ttft_s"] else None, "wall_s": round(res["wall_s"], 3),
                    "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
                    "draft_accept_pct": round(100 * t["draft_n_accepted"] / t["draft_n"], 1) if t.get("draft_n") else None,
                    "tokens_per_window": round(t["decode_window_tokens"] / t["decode_windows"], 2)
                    if t.get("decode_windows") else None,
                    "load_s": info["load_s"], "weights_gib": info.get("weights_gib"), "placement": info.get("placement"),
                    **srv.last_done(),
                }
                row.update(summarize(res["tel_prefill"], used, "pf_"))
                row.update(summarize(res["tel_decode"], used, "dc_"))
                writer(row)
                print(f"[{tag}] depth={depth:>6} rep={rep}  pp={row['prompt_tokens']} "
                      f"prefill={row['prefill_tps']} t/s  decode={row['decode_tps']} t/s "
                      f"({row['decode_tokens']} tok)  cached={row['cached_tokens']}", flush=True)
    finally:
        tel.set_engine_root(None)
        srv.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layouts", help="comma list of layout names (default: all for the installed cards)")
    ap.add_argument("--spec", default="off,on", help="off,on | off | on")
    ap.add_argument("--depths", default=",".join(map(str, DEPTHS)))
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--skip-pcie", action="store_true")
    ap.add_argument("--idle-seconds", type=float, default=60, help="system idle sample at start (0 = skip)")
    ap.add_argument("--loaded-idle-seconds", type=float, default=30, help="idle sample with the model loaded, per layout")
    ap.add_argument("--tag", default="", help="suffix for the run folder")
    ap.add_argument("--append", type=Path, metavar="SESSION",
                    help="add layouts/spec settings to an existing runs/<combo>/<stamp> (skips idle + PCIe; "
                         "replaces that session's rows and failures for the layouts run again)")
    args = ap.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    global BACKEND
    sysinfo = system_info()
    sysinfo["combo"] = combo_id(sysinfo["gpus"])
    BACKEND = sysinfo["backend"]
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + (f"_{args.tag}" if args.tag else "")
    run_dir = args.append or RUNS / sysinfo["combo"] / stamp
    all_layouts = layouts(len(sysinfo["gpus"]))
    if args.layouts:
        want = args.layouts.split(",")
        all_layouts = [l for l in all_layouts if l["name"] in want]
    depths = [int(x) for x in args.depths.split(",")]
    sysinfo["sweep"] = {"layouts": [l["name"] for l in all_layouts], "spec": args.spec, "depths": depths,
                        "decode_tokens": DECODE_TOKENS, "reps": args.reps, "max_context": MAX_CONTEXT,
                        "kv": "int8" if BACKEND in ("basalt-ampere", "basalt-ada") else "engine default",
                        "eos_banned": BACKEND in ("basalt-ampere", "basalt-ada")}
    if BACKEND == "basalt-turing-tp2":
        sysinfo["sweep"].update({"tp2_spec": TP2_SPEC, "tp2_env": TP2_ENV, "exchange": "host ring (FNX_HOSTRING=1)",
                                 "turing_unlock": "turing_unlock.targets=" in Path("/proc/cmdline").read_text()})
    if args.append:
        sysinfo = json.loads((run_dir / "system.json").read_text())
        args.idle_seconds, args.skip_pcie = 0, True
        if BACKEND == "basalt-turing-tp2":
            sysinfo["sweep"]["tp2_spec"] = TP2_SPEC
        write_json(run_dir / "system.json", sysinfo)
    else:
        write_json(run_dir / "system.json", sysinfo)
    print(f"combo {sysinfo['combo']}  ->  {run_dir}", flush=True)

    if args.idle_seconds > 0:
        measure_idle(run_dir, args.idle_seconds)

    if not args.skip_pcie:
        subprocess.run([sys.executable, str(Path(__file__).parent / "pcie_test.py"), "--out", str(run_dir / "pcie.csv")],
                       check=True)

    text = corpus_text()
    sweep_csv = run_dir / "sweep.csv"
    header_written = False
    redo = {(l["name"], sp) for l in all_layouts for sp in args.spec.split(",")}
    keep = lambda r: (r.get("layout"), r.get("spec")) not in redo
    rows_buf: list[dict] = [r for r in csv.DictReader(sweep_csv.open())
                            if keep(r)] if args.append and sweep_csv.exists() else []

    def writer(row):
        nonlocal header_written
        rows_buf.append(row)
        keys = []
        for r in rows_buf:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with sweep_csv.open("w", newline="") as f:  # rewrite: column set can grow across layouts
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows_buf)

    lay_csv = run_dir / "layouts.csv"
    layout_rows: list[dict] = [r for r in csv.DictReader(lay_csv.open())
                               if keep(r)] if args.append and lay_csv.exists() else []
    fail = run_dir / "failures.txt"
    if args.append and fail.exists():
        left = [l for l in fail.read_text().splitlines() if l.split(":")[0] not in {f"{a}_spec-{b}" for a, b in redo}]
        fail.write_text("".join(x + "\n" for x in left)) if left else fail.unlink()

    def layout_writer(row):
        layout_rows.append(row)
        keys = list(dict.fromkeys(k for r in layout_rows for k in r))
        with (run_dir / "layouts.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(layout_rows)

    gpu_ids = [g["index"] for g in sysinfo["gpus"]]
    for layout in all_layouts:
        for spec in args.spec.split(","):
            tel = Telemetry(run_dir / f"telemetry_{layout['name']}_spec-{spec}.csv").start()
            try:
                run_layout(layout, spec, run_dir, text, tel, gpu_ids, writer, sysinfo, depths, args.reps,
                           layout_writer, args.loaded_idle_seconds)
            except Exception as e:  # keep going with the next layout
                print(f"[{layout['name']}_spec-{spec}] FAILED: {e}", flush=True)
                with (run_dir / "failures.txt").open("a") as f:
                    f.write(f"{layout['name']}_spec-{spec}: {e}\n")
            finally:
                tel.stop()
    print(f"done -> {run_dir}", flush=True)
    organize(run_dir)


if __name__ == "__main__":
    main()
