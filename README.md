# llama-tq

<div align="center">

<b>llama.cpp fork for consumer GPUs. Quantized KV cache, LoRA on quantized models, tensor split without P2P. CUDA, Vulkan, CPU.</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/LL4nc33/llama-tq?color=brightgreen)](https://github.com/LL4nc33/llama-tq/releases)
[![Upstream](https://img.shields.io/badge/upstream-llama.cpp-orange)](https://github.com/ggml-org/llama.cpp)

![The web UI of llama-server, dark and light, with Qwen4-35B-A3B](docs/images/llama-tq-ui.png)

</div>

Tested on NVIDIA: two RTX 2060 12 GB (development), RTX 30, 40 and 50 and A40 (cloud).

## Features

- [TurboQuant KV cache](docs/turboquant.md): 2.6 to 6.5 bits per value. `ktq4` / `vtq4` (4.6 bpw) is more accurate
  than `q4_0`, but decodes slower.
- [MTP speculative decoding](docs/speculative.md#draft_mtp-guidance): Qwen3.5, 3.6, 3.8 and Gemma 4.
- [Tensor split without P2P](docs/tensor-split.md): two GPUs over plain PCIe.
- [LoRA fine-tuning](docs/finetune.md) on quantized GGUFs, also MoE and models larger than VRAM. Experimental.
- [Vulkan](docs/vulkan.md): the TurboQuant types without CUDA.
- [Qwen4-35B-A3B](docs/models.md#qwen4-35b-a3b-qwen4exp): up to 512k context on one 12 GB GPU.
- [Benchmarks](docs/benchmarks/README.md): against upstream and other engines, same model files.

## Status

Every item with its test: [status.md](docs/status.md).

| | State | Tested on |
|---|---|---|
| **CUDA** | main backend, tuned on Turing | 2× RTX 2060; RTX 30, 40, 50, A40, PRO 6000 (cloud) |
| **Vulkan** | TurboQuant types, Qwen4 ops | RTX 2060, RTX 3060; AMD and Intel untested |
| **CPU** | TurboQuant types | x86-64 |
| **Metal** | upstream code, untested | – |
| **LoRA training** | experimental | CUDA: 14 models; CPU and Vulkan: fewer |

## Quick start

- **Download:** Linux builds for CPU, Vulkan and CUDA per GPU generation on the
  [releases page](https://github.com/LL4nc33/llama-tq/releases) ([requirements](docs/build.md#release-archives)).
  Docker (CPU): `ghcr.io/ll4nc33/llama-tq:server`.
- **Build:** `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 && cmake --build build -j`
  (75 Turing, 86 Ampere, 89 Ada, 120 Blackwell). Vulkan: `-DGGML_VULKAN=ON`. Programs in `build/bin/`.
  [Build guide](docs/build.md).
- **Models:** any GGUF. Tested models: [models.md](docs/models.md).

```sh
# 8-bit KV cache
llama-server -m model.gguf -ngl 99 -fa on -ctk q8_0 -ctv q8_0

# 4.6-bit KV cache, more context
llama-server -m model.gguf -ngl 99 -fa on -ctk ktq4 -ctv vtq4

# LoRA on the quantized GGUF, writes task.lora.gguf
llama-finetune -m model.gguf -f train.jsonl -o task.gguf -ngl 99 -c 512 \
  --lora-train-target '^blk\.[0-9]+\.attn_(q|k|v|output)\.weight$' --lora-train-rank 16
llama-server -m model.gguf --lora task.lora.gguf
```

Training data format: [finetune.md](docs/finetune.md).

## Supported GPUs

Decode at 32k context, Qwen3-4B Q4_K_M, `q8_0` KV cache, t/s, upstream → llama-tq.

| GPU generation | CUDA | Measured on | Decode at 32k |
| --- | --- | --- | ---: |
| Turing (RTX&nbsp;20, T4) | 75 | RTX&nbsp;2060 | 20.3 → **44.3** (2×&nbsp;2060) |
| Ampere (RTX&nbsp;30, A100) | 80, 86 | RTX&nbsp;3060, RTX&nbsp;3090, RTX&nbsp;A40 | 74.0 → **103.3** (3090) |
| Ada (RTX&nbsp;40, L4) | 89 | RTX&nbsp;4060&nbsp;Ti, RTX&nbsp;4090 | 40.6 → **48.7** (4060&nbsp;Ti) |
| Blackwell (RTX&nbsp;50, RTX&nbsp;PRO&nbsp;6000) | 120 | RTX&nbsp;5090, RTX&nbsp;PRO&nbsp;6000 | 140.9 → **183.2** (5090) |

RTX 2060: 2026-10-29. Other cards: 2026-11-01. More: [benchmarks](docs/benchmarks/README.md#against-upstream-two-gpus).

## Limitations

- Kernels are tuned on Turing. On newer GPUs prefill can be up to 4 % slower than upstream.
- Trellis types (`ktq2`-`ktq4`, `vtq2`-`vtq4`): more accurate per bit, 12-34 % slower decode than `ktq*_1` / `vtq*_1`.
- TurboQuant types run on CUDA, Vulkan and the CPU. Metal, ROCm and SYCL use the upstream KV types.
- Vulkan decodes 7-25 % slower than CUDA on an RTX 2060. Tested on NVIDIA only.
- Qwen4-35B-A3B: long prompts prefill slower than current upstream.
- Fine-tuning: tested most on CUDA. Vulkan takes 1.2 to 1.8 times as long, the CPU much longer.
- GGUFs with the architecture name `bienenelfe1` do not load yet; `kolibri1` does.
- The web UI look is experimental.

## Help wanted

Numbers from AMD and Intel GPUs, RTX 30, 40 and 50 and large CPUs help most. Run the script and paste its output into
a [benchmark report](https://github.com/LL4nc33/llama-tq/issues/new?template=benchmark-report.yml):

- Linux: `scripts/bench-report.sh -b path/to/bin`
- Windows: `powershell -ExecutionPolicy Bypass -File scripts\bench-report.ps1 -BinDir path\to\bin` (untested)

It downloads two small models (3.3 GB) and takes a few minutes. The report holds no host name, user name or path.

## Documentation

- [Models](docs/models.md), [benchmarks](docs/benchmarks/README.md), [changelog](CHANGELOG.md), [roadmap](ROADMAP.md)
- [TurboQuant](docs/turboquant.md), [Vulkan](docs/vulkan.md), [tensor split](docs/tensor-split.md),
  [speculative decoding](docs/speculative.md), [fine-tuning](docs/finetune.md)
- [Build](docs/build.md), [Docker](docs/docker.md), [bare-metal setup](docs/deploy/bare-metal-setup.md),
  [Claude Code against llama-tq](docs/claude-code.md), [KTQ codebooks](docs/calibrating-ktq.md),
  [archive](docs/history/README.md)
- Upstream: [server](tools/server/README.md), [cli](tools/cli/README.md), [multimodal](docs/multimodal.md),
  [function calling](docs/function-calling.md)

MIT license, inherited from llama.cpp.
