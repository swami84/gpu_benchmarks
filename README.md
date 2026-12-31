# GPU LLM inference benchmarks

LLM inference and stress benchmarks for the installed NVIDIA GPUs, one fixed model, comparable across card swaps.

**System:** ASRock Rack ROMED8-2T · AMD EPYC 7C13 (64C / 128T) · 512 GB RAM · Ubuntu 24.04 (kernel 6.8) ·
NVIDIA driver 580 (CUDA 13.0) · all cards on PCIe 4.0 x16 CPU lanes

- **Engine / model:** [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) `v0.12.0-ampere.1` (sm_86) ·
  [Qwen4-35B-A3B](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) `MXFP8`. Experts beyond VRAM run from system RAM.
- **Sweep:** 4K / 16K / 64K / 128K context · 256 decode tokens · 3 reps · int8 KV · speculative decoding off and on.
- **Turing (sm_75):** [basalt-turing](https://github.com/hicaonmb/basalt-turing) 2-card TP2 · Qwen4-35B-A3B `UD-IQ4_NL`;
  cards exchange through host memory (no NVLink). Not directly comparable with the MXFP8 runs.
- **Layouts:** each card alone, then 2-GPU `peer` (Ampere) or `tp2` (Turing, pairs only).
- **Telemetry (500 ms):** VRAM, power, clocks, utilisation, PCIe, throttling (NVML) · core / hotspot / VRAM temps
  ([gputemps](https://github.com/ThomasBaruzier/gddr6-core-junction-vram-temps)) · CPU and RAM (psutil).
- **Temps:** system idle, loaded idle (model in VRAM) and under load.
- **PCIe:** host↔GPU and GPU↔GPU bandwidth.
- **Stress:** [gpu-burn](https://github.com/wilicc/gpu-burn) FP32, 5 min per card, then all cards; steady state = last 60 s.

## Cards tested

<!-- cards-table:start -->
| Card | UUID (serial) | VRAM | PCIe link · H2D | Idle temp °C | Load temp °C | Prefill t/s | Decode t/s | Decode t/s, spec on |
|---|---|---|---|---|---|---|---|---|
| [GeForce RTX 2080 Ti](results/cards/RTX2080Ti-22G_2d0afe38) | `GPU-2d0afe38-0915-94c4-bf77-990435f03c11` | 22 GB | Gen3 x16 · 13.1 GB/s | 24 / 37 / – | 56 / 70 / – (2gpu-tp2) | – | – | – |
| [GeForce RTX 2080 Ti](results/cards/RTX2080Ti-22G_765a4ad3) | `GPU-765a4ad3-dba5-7441-bb4a-ba7061cd5fbe` | 22 GB | Gen3 x16 · 13.1 GB/s | 37 / 50 / – | 65 / 80 / – (2gpu-tp2) | – | – | – |
| [GeForce RTX 3080](results/cards/RTX3080-20G_56cce3af) | `GPU-56cce3af-4af9-a44f-d444-5dca8e6b2465` | 20 GB | Gen4 x16 · 23.1 GB/s | 24 / 33 / 34 | 56 / 67 / 63 | 1.7K / 2.4K / 2.5K / 2.5K | 100 / 96 / 87 / 84 | 161 / 182 / 142 / 152 |
| [GeForce RTX 3080](results/cards/RTX3080-20G_72c3fa81) | `GPU-72c3fa81-e368-2bf1-64d2-5ea1d247f4da` | 20 GB | Gen4 x16 · 21.9 GB/s | 33 / 43 / 42 | 65 / 75 / 72 | 1.8K / 2.4K / 2.5K / 2.5K | 93 / 95 / 84 / 81 | 174 / 155 / 125 / 142 |

Temps are core / hotspot / VRAM junction. Idle = no engine loaded, after temps settle. Load = mean over prefill + decode, single card, spec off (a layout name in brackets: the card has no single-card mode, so its share of that multi-GPU run).
Throughput is at 4K / 16K / 64K / 128K context, single card. PCIe H2D = pinned host→GPU copy, 1 GiB.
Full rows: [results/cards.csv](results/cards.csv).

**Multi-GPU combinations** (best layout by decode speed):

| Combo | Cards | Engine · quant | Layout | Prefill t/s | Decode t/s | Decode t/s, spec on |
|---|---|---|---|---|---|---|
| [2x_RTX2080Ti-22G](results/combos/2x_RTX2080Ti-22G) | RTX2080Ti-22G_2d0afe38, RTX2080Ti-22G_765a4ad3 | basalt-turing TP2 · UD-IQ4_NL (Q8_0 PLE) · host ring, FP16 unlocked | `2gpu-tp2` | 4.4K / 5.6K / 6.1K / 5.9K | 112 / 112 / 112 / 110 | 231 / 200 / 210 / 218 |
| [2x_RTX3080-20G](results/combos/2x_RTX3080-20G) | RTX3080-20G_56cce3af, RTX3080-20G_72c3fa81 | Basalt-Ampere · MXFP8 | `2gpu-peer` | 1.7K / 2.3K / 3.4K / 4.0K | 105 / 103 / 97 / 89 | 258 / 219 / 267 / 257 |
<!-- cards-table:end -->

## Results

One folder per card and one per multi-GPU combination, one sub-folder per run (session timestamp).
A card is identified by its NVIDIA GPU UUID: GeForce boards do not report their sticker serial number in software.
The folder name is `<model>-<VRAM>G_<first 8 hex digits of the UUID>`.

```
results/
  cards.csv                      # one row per card (latest run): the table above, with every depth as a column
  summary.csv                    # mean per card or combo / layout / spec / depth (latest run of each)
  compare_throughput.png         # each card alone + best layout per combo
  cards/<model>-<VRAM>G_<uuid8>/<stamp>/
    system.json                  # card: name, UUID, VRAM, VBIOS, PCIe max link, power limit; host CPU/RAM; driver; engine
    idle.csv                     # system idle (no engine, after temps settle): temps, power, fan, clocks
    pcie.csv                     # host<->GPU bandwidth, pinned / pageable / bidirectional
    sweep.csv                    # single-card layout, one row per request: timings + prefill/decode telemetry
    sweep_summary.csv            # mean ± SD over repetitions
    layouts.csv                  # load time, weight placement, loaded-idle temps/power
    stress.csv                   # gpu-burn on this card alone: steady/peak temps, power, clocks, fan, throttling, OK/FAULTY
    telemetry_gpu<i>_spec-<x>.csv, idle_telemetry.csv, stress_telemetry.csv
    plots/                       # throughput, VRAM, temps, power/util/PCIe, host CPU/RAM, PCIe, time series, stress
  combos/<combo>/<stamp>/        # same files for multi-GPU layouts (peer), GPU<->GPU copies and the all-cards stress run;
                                 # system.json lists the cards used
```

Raw sessions are captured in `runs/<combo>/<stamp>/` (gitignored). `bench/organize.py` splits them into the folders above.
`<i>` is the card's GPU index in that session.

## Setup (Ubuntu 24.04, NVIDIA driver ≥ 580)

```sh
# 1. Engine + temperature sensor sources
mkdir -p third_party && cd third_party
git clone https://github.com/dunkman/Basalt-Ampere.git basalt && git -C basalt checkout v0.12.0-ampere.1
git clone --depth 1 --branch v4.9.1 https://github.com/NVIDIA/cutlass.git cutlass
git clone https://github.com/ThomasBaruzier/gddr6-core-junction-vram-temps.git gddr6
git clone https://github.com/wilicc/gpu-burn.git && make -C gpu-burn CUDAPATH=/usr/local/cuda-12.8 COMPUTE=75  # PTX: runs on sm_75+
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

### Turing (sm_75, e.g. 2x RTX 2080 Ti)

Basalt-Ampere needs sm_80+. Two identical Turing cards run [basalt-turing](https://github.com/hicaonmb/basalt-turing)'s
2-card tensor-parallel (TP2) engine on an IQ4_NL GGUF instead; the harness picks it from the compute capability.

```sh
cd third_party
git clone https://github.com/hicaonmb/basalt-turing.git && cd basalt-turing   # tested at 2a10e5080
git apply ../../setup/patches/basalt-turing-hostring-f32conv.patch   # host-memory card exchange (no NVLink/P2P); F16 conv fix
CUDACXX=/usr/local/cuda-13.0/bin/nvcc cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=qwen4exp -DBASALT_TP2=ON -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
PATH=/usr/local/cuda-13.0/bin:$PATH cmake --build build --target basalt-tp2 && uv sync
cd ../..
bash setup/turing_model.sh        # ~43 GB download, converts to models/qwen4-turing/

# Optional: full-speed FP16 tensor cores (nlzy/turing-unlock; high power, use at your own risk). Cold boot after.
git clone https://github.com/nlzy/turing-unlock.git third_party/turing-unlock
git -C third_party/turing-unlock am ../../setup/patches/turing-unlock-arch-nvidia-utils.patch   # dead CachyOS URL
bash setup/turing_unlock.sh
```

`iomem=relaxed` and the sudoers entry give root-level device-memory reads to one binary; use them on a dedicated benchmark machine only.

Python deps: `torch`, `pynvml`, `psutil`, `pandas`, `matplotlib`, `requests`.

## Running

```sh
python bench/sweep.py              # detects the GPUs, runs idle + PCIe + full sweep -> runs/, then results/cards + results/combos
python bench/stress.py             # gpu-burn stress test into the latest session, then re-splits it
python bench/plot.py --all         # plots for every run, results/cards.csv, summary.csv, compare_throughput.png, README table
```

Useful options: `--layouts gpu0,2gpu-peer`, `--spec off`, `--depths 4096,16384`, `--reps 1`, `--skip-pcie`,
`--idle-seconds 60`, `--loaded-idle-seconds 30`, `--tag note`.
Stress options: `--seconds 300`, `--cooldown 120`, `--mode fp32|tc|fp64`, `--runs gpu0,all`, `--out <session folder>`, `--resummarize <session folder>` (rebuild stress.csv from saved telemetry).
Re-split a session by hand: `python bench/organize.py runs/<combo>/<stamp>` (or `--all`).

## Notes

- Prefill / decode figures are the engine's request-level timings (`prompt_per_second`, `predicted_per_second`), streamed via `/v1/chat/completions` with EOS banned so every request decodes exactly 256 tokens.
  The Turing TP2 engine cannot ban EOS: its prompts ask for a long reply and `decode_tokens` records the count (a few stop early).
