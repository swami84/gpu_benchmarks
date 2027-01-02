# GPU LLM inference benchmarks

LLM inference and stress benchmarks for the installed NVIDIA GPUs, one fixed model, comparable across card swaps.

**System:** ASRock Rack ROMED8-2T · AMD EPYC 7C13 (64C / 128T) · 512 GB RAM · Ubuntu 24.04 (kernel 6.8) ·
NVIDIA driver 580 (CUDA 13.0) · all cards on PCIe 4.0 x16 CPU lanes

- **Engine / model:** [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) `v0.12.0-ampere.1` (Ampere, sm_86) or
  [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) `v0.12.0-ada.3` (Ada, sm_89; hardware FP8) ·
  [Qwen4-35B-A3B](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) `MXFP8`. Experts beyond VRAM run from system RAM.
- **Sweep:** 4K / 16K / 64K / 128K context · 256 decode tokens · 3 reps · int8 KV · speculative decoding off and on.
- **Turing (sm_75):** [basalt-turing](https://github.com/hicaonmb/basalt-turing) 2-card TP2 · Qwen4-35B-A3B `UD-IQ4_NL`;
  cards exchange through host memory (no NVLink). Not directly comparable with the MXFP8 runs.
- **Layouts:** each card alone, then 2-GPU `peer` (Ampere / Ada) or `tp2` (Turing, pairs only).
- **Telemetry (500 ms):** VRAM, power, clocks, utilisation, PCIe, throttling (NVML) · core / hotspot / VRAM temps
  ([gputemps](https://github.com/ThomasBaruzier/gddr6-core-junction-vram-temps)) · CPU and RAM (psutil).
- **Temps:** system idle, loaded idle (model in VRAM) and under load.
- **PCIe:** host↔GPU and GPU↔GPU bandwidth.
- **Stress:** [gpu-burn](https://github.com/wilicc/gpu-burn) FP32, 5 min per card, then all cards; steady state = last 60 s.

## Cards tested

<!-- cards-table:start -->
| Card | UUID | Tested | VRAM | PCIe link · H2D | Idle temp °C | Load temp °C | gpu-burn FP32 | Prefill t/s | Decode t/s | Decode t/s, spec on |
|---|---|---|---|---|---|---|---|---|---|---|
| [GeForce RTX 2080 Ti](results/cards/RTX2080Ti-22G_2d0afe38) | `…f03c11` | 2026-12-30 | 22 GB | Gen3 x16 · 13.1 GB/s | 24 / 37 / – | 56 / 70 / – (2gpu-tp2) | 13.1 TFLOPS · 244 W | – | – | – |
| [GeForce RTX 2080 Ti](results/cards/RTX2080Ti-22G_364c280d) | `…2a3af0` | 2027-01-01 | 22 GB | – | 33 / 48 / – | 62 / 77 / – (gpu-burn) | 10.0 TFLOPS · 239 W | – | – | – |
| [GeForce RTX 2080 Ti](results/cards/RTX2080Ti-22G_4445b140) | `…205156` | 2027-01-02 | 22 GB | – | 33 / 46 / – | 73 / 88 / – (gpu-burn) | 11.1 TFLOPS · 242 W | – | – | – |
| [GeForce RTX 2080 Ti](results/cards/RTX2080Ti-22G_4a9b9184) | `…3dbe4e` | 2027-01-02 | 22 GB | – | 24 / 37 / – | 63 / 76 / – (gpu-burn) | 12.8 TFLOPS · 246 W | – | – | – |
| [GeForce RTX 2080 Ti](results/cards/RTX2080Ti-22G_75b04181) | `…e81ec2` | 2027-01-01 | 22 GB | – | 27 / 41 / – | 66 / 81 / – (gpu-burn) | 12.9 TFLOPS · 245 W | – | – | – |
| [GeForce RTX 2080 Ti](results/cards/RTX2080Ti-22G_765a4ad3) | `…cd5fbe` | 2026-12-30 | 22 GB | Gen3 x16 · 13.1 GB/s | 37 / 50 / – | 65 / 80 / – (2gpu-tp2) | 10.3 TFLOPS · 243 W | – | – | – |
| [GeForce RTX 2080 Ti](results/cards/RTX2080Ti-22G_7ab2a0c6) | `…6b016a` | 2027-01-01 | 22 GB | – | 29 / 46 / – | 66 / 86 / – (gpu-burn) | 12.8 TFLOPS · 242 W | – | – | – |
| [GeForce RTX 2080 Ti](results/cards/RTX2080Ti-22G_80b16acb) | `…27747b` | 2027-01-01 | 22 GB | – | 37 / 51 / – | 71 / 85 / – (gpu-burn) | 13.0 TFLOPS · 248 W | – | – | – |
| [GeForce RTX 2080 Ti](results/cards/RTX2080Ti-22G_95a4ec44) | `…a25454` | 2027-01-01 | 22 GB | – | 52 / 66 / – | 71 / 87 / – (gpu-burn) | 9.7 TFLOPS · 244 W | – | – | – |
| [GeForce RTX 3080](results/cards/RTX3080-20G_34976464) | `…78bfc9` | 2027-01-01 | 20 GB | – | 44 / 55 / 56 | 65 / 75 / 78 (gpu-burn) | 20.2 TFLOPS · 317 W | – | – | – |
| [GeForce RTX 3080](results/cards/RTX3080-20G_56cce3af) | `…6b2465` | 2026-12-29 | 20 GB | Gen4 x16 · 23.1 GB/s | 24 / 33 / 34 | 56 / 67 / 63 | 21.7 TFLOPS · 318 W | 1.7K / 2.4K / 2.5K / 2.5K | 100 / 96 / 87 / 84 | 161 / 182 / 142 / 152 |
| [GeForce RTX 3080](results/cards/RTX3080-20G_72c3fa81) | `…47f4da` | 2026-12-29 | 20 GB | Gen4 x16 · 21.9 GB/s | 33 / 43 / 42 | 65 / 75 / 72 | 20.9 TFLOPS · 318 W | 1.8K / 2.4K / 2.5K / 2.5K | 93 / 95 / 84 / 81 | 174 / 155 / 125 / 142 |
| [GeForce RTX 3080](results/cards/RTX3080-20G_8e58f6db) | `…cd7806` | 2027-01-01 | 20 GB | – | 22 / 32 / 32 | 63 / 72 / 78 (gpu-burn) | 21.8 TFLOPS · 318 W | – | – | – |
| [GeForce RTX 4080](results/cards/RTX4080-32G_0beaad54) | `…837590` | 2027-01-01 | 32 GB | – | 35 / 42 / 41 | 66 / 80 / 66 (gpu-burn) | 33.3 TFLOPS · 317 W | – | – | – |
| [GeForce RTX 4080](results/cards/RTX4080-32G_3d85ee8a) | `…c6666e` | 2027-01-01 | 32 GB | – | 31 / 39 / 41 | 63 / 74 / 68 (gpu-burn) | 32.0 TFLOPS · 318 W | – | – | – |
| [GeForce RTX 4080](results/cards/RTX4080-32G_61911054) | `…d00fbc` | 2026-12-31 | 32 GB | Gen4 x16 · 19.0 GB/s | 31 / 39 / 38 | 54 / 62 / 56 | 30.4 TFLOPS · 319 W | 7.8K / 9.4K / 9.9K / 9.6K | 118 / 114 / 102 / 99 | 317 / 215 / 157 / 197 |
| [GeForce RTX 4080](results/cards/RTX4080-32G_d1f19613) | `…27cb06` | 2026-12-31 | 32 GB | Gen4 x16 · 21.1 GB/s | 24 / 30 / 26 | 47 / 54 / 49 | 33.5 TFLOPS · 316 W | 8.1K / 9.4K / 10.1K / 9.8K | 122 / 119 / 106 / 103 | 324 / 248 / 159 / 223 |

UUID = last 6 hex digits of the NVIDIA GPU UUID (full UUID in [results/cards.csv](results/cards.csv) and each run's system.json). Tested = date of the run shown.
Temps are core / hotspot / VRAM junction. Idle = no engine loaded, after temps settle. Load = mean over prefill + decode, single card, spec off (a layout name in brackets: the card has no single-card mode, so its share of that multi-GPU run; (gpu-burn): no inference run, gpu-burn steady temps instead).
gpu-burn FP32 = steady SGEMM throughput and power over the last 60 s of a 5 min run, card alone (FP32 CUDA cores, not tensor cores; every card ran at its power limit).
Throughput is at 4K / 16K / 64K / 128K context, single card. PCIe H2D = pinned host→GPU copy, 1 GiB.
Full rows: [results/cards.csv](results/cards.csv).

**Multi-GPU combinations** (best layout by decode speed):

| Combo | Cards | Tested | Engine · quant | Layout | Prefill t/s | Decode t/s | Decode t/s, spec on |
|---|---|---|---|---|---|---|---|
| [2x_RTX2080Ti-22G](results/combos/2x_RTX2080Ti-22G) | `…f03c11`, `…cd5fbe` | 2026-12-30 | basalt-turing TP2 · UD-IQ4_NL (Q8_0 PLE) · host ring, FP16 unlocked | `2gpu-tp2` | 4.4K / 5.6K / 6.1K / 5.9K | 112 / 112 / 112 / 110 | 231 / 200 / 210 / 218 |
| [2x_RTX3080-20G](results/combos/2x_RTX3080-20G) | `…6b2465`, `…47f4da` | 2026-12-29 | Basalt-Ampere · MXFP8 | `2gpu-peer` | 1.7K / 2.3K / 3.4K / 4.0K | 105 / 103 / 97 / 89 | 258 / 219 / 267 / 257 |
| [2x_RTX4080-32G](results/combos/2x_RTX4080-32G) | `…27cb06`, `…d00fbc` | 2026-12-31 | Basalt-Ada · MXFP8 | `2gpu-peer` | 6.8K / 8.1K / 8.8K / 11.9K | 120 / 119 / 115 / 109 | 333 / 264 / 266 / 277 |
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

# 3b. Ada (sm_89, RTX 40-series): Basalt-Ada as a worktree of the same checkout (basalt builds one arch at a time)
git remote add ada https://github.com/KurrynDev13/Basalt-Ada.git && git fetch ada --tags
git worktree add --detach ../basalt-ada v0.12.0-ada.3 && cd ../basalt-ada
CUTLASS_PATH=$PWD/../cutlass CUDACXX=/usr/local/cuda-13.0/bin/nvcc \
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=qwen4exp \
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
- The harness picks the engine from the cards' compute capability: < 8.0 basalt-turing TP2, 8.0–8.6 Basalt-Ampere, ≥ 8.9 Basalt-Ada.
- In `peer` mode, prompts that leave too little VRAM on the main card are split by layer across both cards ("prompt split", layers 20–39 on the second card); on the 4080s this kicks in at 128K and lifts prefill above the 64K figure.
