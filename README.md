# llama-tq

<div align="center">

<b>A llama.cpp fork for consumer GPUs: quantized KV cache types, LoRA fine-tuning on quantized models, tensor split without P2P. CUDA first, with Vulkan and the CPU</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/LL4nc33/llama-tq?color=brightgreen)](https://github.com/LL4nc33/llama-tq/releases)
[![Upstream](https://img.shields.io/badge/upstream-llama.cpp-orange)](https://github.com/ggml-org/llama.cpp)

![The web UI of llama-server, dark and light, with Qwen4-35B-A3B](docs/images/llama-tq-ui.png)

</div>

llama-tq runs and fine-tunes models on GPUs from 12 GB up, with CUDA as the main backend and Vulkan and the CPU for
both inference and training. It is tested on NVIDIA: developed on two RTX 2060 12 GB without P2P, RTX 30, 40 and 50
cards and an A40 measured on rented cloud GPUs.

## What it adds

- [TurboQuant KV cache](docs/turboquant.md): 2.6 to 6.5 bits per value (bpw; `q8_0` 8.5, f16 16). `ktq4` / `vtq4` (4.6 bpw)
  is more accurate than `q4_0` (4.5 bpw) on the three models measured, but decodes slower; the 2-bit types are clearly
  less accurate ([measurements](docs/benchmarks/README.md#kv-cache-types-against-q4_0-one-gpu))
- [Faster than upstream](#supported-gpus) with a quantized KV cache at long context, as accurate as upstream within the
  measurement error (KL divergence against an f32 reference, Qwen3.8-27B and Gemma 4 12B, two RTX 2060)
- [MTP speculative decoding](docs/speculative.md#draft_mtp-guidance) for Qwen3.5/3.6/3.8 and Gemma 4
- [Faster tensor split without P2P](docs/tensor-split.md): Qwen3.8-27B Q4_K_M on two RTX 2060 at 27.9 t/s (upstream
  26.5), on code with MTP 57.7 (49.5), 2026-10-29 / 2026-11-01
- [LoRA fine-tuning](docs/finetune.md) directly on quantized GGUFs, also MoE and larger than VRAM; experimental, see
  [Status](#status)
- [Vulkan](docs/vulkan.md): the TurboQuant KV cache types without CUDA; tested on NVIDIA GPUs only (RTX 2060, RTX 3060),
  AMD and Intel are untested
- [Qwen4-35B-A3B](docs/models.md#qwen4-35b-a3b-qwen4exp) with up to 512k context on one 12 GB GPU; on two RTX 2060 with `-sm tensor`
  it decodes as fast as Strata (another inference engine) and 20-27 % faster than upstream, but prefills a 27k prompt slower than both
  ([comparison](docs/benchmarks/README.md#against-other-engines-two-gpus), 2026-12-12)

## Status

A checklist per backend, with the test behind every item: [status.md](docs/status.md).

| | State | Tested on |
|---|---|---|
| **CUDA** | main backend, kernels tuned on Turing | 2× RTX 2060 (own); RTX 3060, 3090, A40, 4060 Ti, 4090, 5090 and PRO 6000 on rented cloud GPUs |
| **Vulkan** | upstream backend with the TurboQuant types and the Qwen4 ops | RTX 2060 (own), RTX 3060 (cloud); AMD and Intel untested |
| **Metal** | upstream code, not built or tested by this fork | – |
| **CPU** | upstream backend; the `ktq*_1` / `vtq*_1` types decode as fast as `q8_0`, the trellis and `_3s` types 29 % slower | x86-64 |
| **TurboQuant KV cache** | CUDA (sm_75 and newer) and Vulkan | Qwen3-4B, Gemma 4 12B, Qwen3.8-27B, Qwen4-35B-A3B and the models in [models.md](docs/models.md) |
| **Tensor split without P2P** | CUDA (faster than `-sm layer` on Qwen4-35B-A3B); Vulkan: prompt as fast as `-sm layer`, decoding slower | dense 27B models and Qwen4-35B-A3B on 2× RTX 2060 |
| **LoRA training** | experimental; every new architecture needs its backward ops checked | CUDA: 13 models and Qwen4-35B-A3B on one task; CPU: Qwen3.5-0.8B and Qwen4-35B-A3B (one epoch to 100 %); Vulkan: Qwen3.5-0.8B and a MoE model to 100 %, 1.2 to 1.8 times the time of CUDA |

## Quick start

- **Download** a Linux build (CPU, Vulkan, CUDA per GPU generation, e.g. `sm75` for an RTX 20) from the
  [releases page](https://github.com/LL4nc33/llama-tq/releases) ([what each archive needs](docs/build.md#release-archives)),
  or **Docker** (CPU): `ghcr.io/ll4nc33/llama-tq:server`
- **Build** with CUDA: `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 && cmake --build build -j`
  with your GPU's value (75 Turing, 86 Ampere, 89 Ada, 120 Blackwell; [build guide](docs/build.md)); with Vulkan:
  `cmake -B build -DGGML_VULKAN=ON`. The programs are in `build/bin/`.
- **Models:** any GGUF file; the models tested here, with their sources, are in [models](docs/models.md).

Accurate 8-bit KV cache:

```sh
llama-server -m model.gguf -ngl 99 -fa on -ctk q8_0 -ctv q8_0
```

More context: 4.6 bpw, more accurate than `q4_0` on the models measured but decodes slower (`ktq2` / `vtq2` go down to
2.6 bpw and lose accuracy):

```sh
llama-server -m model.gguf -ngl 99 -fa on -ctk ktq4 -ctv vtq4
```

LoRA directly on the quantized GGUF:

```sh
llama-finetune -m model.gguf -f train.jsonl -o task.gguf -ngl 99 -c 512 \
  --lora-train-target '^blk\.[0-9]+\.attn_(q|k|v|output)\.weight$' --lora-train-rank 16
```

`train.jsonl` holds one example per line ([format](docs/finetune.md)); the adapter is written as `task.lora.gguf` and
loaded with `llama-server -m model.gguf --lora task.lora.gguf`.

## Supported GPUs

Last column: Qwen3-4B-Instruct-2507 Q4_K_M, `q8_0` KV cache, decode at 32k context, t/s, upstream → llama-tq (RTX 2060:
2026-10-29; the other cards: rented cloud GPUs, 2026-11-01, upstream b11866 against v2026.10.31).

| GPU generation | CUDA | Measured on | Decode at 32k |
| --- | --- | --- | ---: |
| Turing (RTX&nbsp;20, T4) | 75 | RTX&nbsp;2060, TITAN&nbsp;RTX (tests) | 20.3 → **44.3** (2×&nbsp;2060) |
| Ampere (RTX&nbsp;30, A100) | 80, 86 | RTX&nbsp;3060, RTX&nbsp;3090, RTX&nbsp;A40 | 74.0 → **103.3** (3090) |
| Ada (RTX&nbsp;40, L4) | 89 | RTX&nbsp;4060&nbsp;Ti, RTX&nbsp;4090 | 40.6 → **48.7** (4060&nbsp;Ti) |
| Blackwell (RTX&nbsp;50, RTX&nbsp;PRO&nbsp;6000) | 120 | RTX&nbsp;5090, RTX&nbsp;PRO&nbsp;6000 | 140.9 → **183.2** (5090) |

More models: [benchmarks](docs/benchmarks/README.md#against-upstream-two-gpus).

## Limitations

- Kernels are tuned on Turing (RTX 20). On an RTX 3090 and RTX 4060 Ti prefill is up to 4 % slower than upstream, and on an
  RTX 3090 MTP on code up to 5 %.
- The trellis types (`ktq2`-`ktq4`, `vtq2`-`vtq4`) are more accurate per bit than the codebook types (`ktq*_1`,
  `vtq*_1`), but decode 12-34 % slower ([benchmarks](docs/benchmarks/README.md#trellis-and-codebook-types-two-gpus)).
- The TurboQuant kernels are written for CUDA, Vulkan and the CPU; on the CPU the trellis and `_3s` types decode 29 %
  slower than `q8_0` at 4k context ([numbers](docs/turboquant.md); the `ktq*_1` / `vtq*_1` types are as fast as
  `q8_0`), other backends (Metal, ROCm, SYCL) use the upstream KV types. On an RTX 2060 the Vulkan build decodes 7 %
  (Qwen3-4B) to 18 % (Qwen4-35B-A3B) slower than CUDA, on two RTX 2060 25 % (Qwen4-35B-A3B, `-sm layer`).
- The web UI's own look (colors, type, motion, settings layout on top of upstream's Llama Chat) is experimental.
- GGUFs with the architecture `bienenelfe1` (Kolibri-1 under the name upstream llama.cpp gives it since 2026-12-10) do
  not load yet; GGUFs with `kolibri1` do.
- Long prompts prefill slower than current upstream on Qwen4-35B-A3B (27k tokens on two RTX 2060: 1024-1237 against
  1666 t/s): upstream's prefill changes for this model of December are not in this fork yet.
- Fine-tuning is tested most with CUDA (13 models, Qwen4-35B-A3B on two 12 GB GPUs). CPU and Vulkan reach the
  same result (Qwen3.5-0.8B 100 % on the appointment task; Vulkan also a MoE model, the CPU Qwen4-35B-A3B). Both are
  slower: Vulkan takes 1.2 to 1.8 times the time of CUDA on the same GPU (Qwen3.5-0.8B, Granite-4.0-H-350M), the CPU
  far more. Vulkan is tested on NVIDIA GPUs only. What each backend has passed: [status](docs/status.md).

## Help wanted

llama-tq is developed and measured on two RTX 2060. Numbers from other hardware help most: AMD and Intel GPUs (Vulkan),
newer NVIDIA cards (RTX 30, 40 and 50) and large CPUs. A short script measures a fixed set and prints a report to paste
into a [benchmark report](https://github.com/LL4nc33/llama-tq/issues/new?template=benchmark-report.yml):

- Linux: `scripts/bench-report.sh -b path/to/bin` ([script](scripts/bench-report.sh))
- Windows: `powershell -ExecutionPolicy Bypass -File scripts\bench-report.ps1 -BinDir path\to\bin` ([script](scripts/bench-report.ps1); measurement runs untested, feedback welcome)

It downloads two small models (3.3 GB) once and takes a few minutes; the report holds no host name, user name or path.

## Documentation

- [Models and setups](docs/models.md), [benchmarks](docs/benchmarks/README.md), [changelog](CHANGELOG.md),
  [roadmap](ROADMAP.md), [Claude Code against llama-tq](docs/claude-code.md), [Vulkan](docs/vulkan.md),
  [KTQ codebooks](docs/calibrating-ktq.md), [Docker](docs/docker.md), [LoRA training options](examples/training/README.md),
  [bare-metal setup](docs/deploy/bare-metal-setup.md) (Ubuntu with an NVIDIA GPU from a fresh install),
  [archive](docs/history/README.md) (earlier design notes and logs)
- Upstream: [server](tools/server/README.md), [cli](tools/cli/README.md), [multimodal](docs/multimodal.md),
  [function calling](docs/function-calling.md)

MIT license, inherited from llama.cpp.
