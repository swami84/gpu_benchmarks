# GPU LLM inference benchmarks

Benchmarks whatever NVIDIA GPUs are installed with one fixed model, so GPU combinations can be compared over time.

- **Engine:** [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) `v0.12.0-ampere.1` (sm_86 build, CUTLASS projection on)
- **Model:** Qwen4-35B-A3B, `MXFP8` pack ([jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)).
  No BF16 Basalt pack exists; MXFP8 is the closest to BF16. Experts that do not fit in VRAM run from system RAM.
- **Sweep:** context depths 4K / 16K / 64K / 128K, 256 forced decode tokens, 3 repetitions, int8 KV cache,
  speculative decoding off (`--spec 0`) and on (pack drafter). Every request has a unique prefix, so nothing comes from the prompt cache.
- **Layouts:** each card alone, then `peer` mode across two cards (Basalt runs MXFP8 packs on two GPUs only in `peer` mode).
- **Thermal states:** system idle (no engine, sampled after temps settle), loaded idle (model in VRAM, no requests),
  and load (prefill / decode phase peaks).
- **Telemetry (500 ms):** VRAM, power, clocks, utilisation, PCIe link + throughput, throttle reasons (NVML);
  core / hotspot / VRAM-junction temperatures ([gputemps](https://github.com/ThomasBaruzier/gddr6-core-junction-vram-temps));
  system and engine CPU and RAM (psutil).
- **PCIe:** host↔GPU pinned / pageable / bidirectional bandwidth and GPU↔GPU copies, with the link gen/width sampled under load.
- **Stress test (FurMark-style):** [gpu-burn](https://github.com/wilicc/gpu-burn) FP32 burn, 5 min per card alone, then all cards at once.
  Each burn starts after temps settle and ends with 2 min of cool-down. Steady state = last 60 s of each card's busy window (≥90 % utilisation).

## Results

One folder per GPU combination, one sub-folder per run:

```
results/
  summary.csv                    # mean per combo / layout / spec / depth (latest run per combo)
  compare_throughput.png         # best layout per combo
  <combo>/<stamp>/
    system.json                  # GPUs, VRAM, driver, VBIOS, PCIe max link, CPU, RAM, engine version
    idle.csv                     # system idle per GPU (no engine, after temps settle): temps, power, fan, clocks
    layouts.csv                  # per layout: load time, weight placement, loaded-idle temps/power (model in VRAM, no requests)
    pcie.csv                     # PCIe bandwidth test
    sweep.csv                    # one row per request: timings + prefill/decode-phase telemetry peaks/means
    sweep_summary.csv            # mean ± SD over repetitions
    telemetry_<layout>_spec-<x>.csv
    stress.csv                   # gpu-burn per run x GPU: steady/peak temps, power, clocks, fan, throttle shares, OK/FAULTY
    stress_telemetry.csv
    plots/                       # throughput, VRAM, temps, power/util/PCIe, host CPU/RAM, PCIe, time series, stress
```

## Setup (Ubuntu 24.04, NVIDIA driver ≥ 580)

```sh
# 1. Engine + temperature sensor sources
mkdir -p third_party && cd third_party
git clone https://github.com/dunkman/Basalt-Ampere.git basalt && git -C basalt checkout v0.12.0-ampere.1
git clone --depth 1 --branch v4.9.1 https://github.com/NVIDIA/cutlass.git cutlass
git clone https://github.com/ThomasBaruzier/gddr6-core-junction-vram-temps.git gddr6
git clone https://github.com/wilicc/gpu-burn.git && make -C gpu-burn CUDAPATH=/usr/local/cuda-12.8 COMPUTE=86
cd ..

# 2. Root setup: CUDA 13.0 toolkit, gputemps + NOPASSWD sudoers entry, iomem=relaxed kernel param. Reboot after.
sudo bash setup/root_setup.sh

# 3. Build Basalt for Ampere
cd third_party/basalt
CUTLASS_PATH=$PWD/../cutlass CUDACXX=/usr/local/cuda-13.0/bin/nvcc \
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
PATH=/usr/local/cuda-13.0/bin:$PATH cmake --build build
cd ../..

# 4. Model (62 GB)
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-MXFP8.basalt --local-dir models
```

`iomem=relaxed` and the sudoers entry give root-level device-memory reads to one binary; use them on a dedicated benchmark machine only.

Python deps: `torch`, `pynvml`, `psutil`, `pandas`, `matplotlib`, `requests`.

## Running

```sh
python bench/sweep.py              # detects the GPUs, runs PCIe test + full sweep -> results/<combo>/<stamp>/
python bench/stress.py             # gpu-burn stress test -> latest run folder for this combo
python bench/plot.py --all         # plots for every run, results/summary.csv, results/compare_throughput.png
```

Useful options: `--layouts gpu0,2gpu-peer`, `--spec off`, `--depths 4096,16384`, `--reps 1`, `--skip-pcie`,
`--idle-seconds 60`, `--loaded-idle-seconds 30`, `--tag note`.
Stress options: `--seconds 300`, `--cooldown 120`, `--mode fp32|tc|fp64`, `--runs gpu0,all`, `--out <run folder>`, `--resummarize <run folder>` (rebuild stress.csv from saved telemetry).

## Notes

- Prefill / decode figures are the engine's request-level timings (`prompt_per_second`, `predicted_per_second`), streamed via `/v1/chat/completions` with EOS banned so every request decodes exactly 256 tokens.
