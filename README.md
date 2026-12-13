# llama-tq

<div align="center">

![The llama-tq web UI: a coding answer, an explanation in the light theme, then an agent that fixes a failing test](docs/images/llama-tq-ui.svg)

Run and fine-tune models with long contexts on consumer GPUs. An accurate quantized KV cache, on CUDA, Vulkan and CPU.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/LL4nc33/llama-tq?color=brightgreen)](https://github.com/LL4nc33/llama-tq/releases)

</div>

## Features

- [TurboQuant KV cache](docs/turboquant.md) from 2.6 to 6.5 bits per value
- [LoRA training](docs/finetune.md) directly on quantized GGUFs, MoE included
- [Tensor split](docs/tensor-split.md) for GPUs without P2P, partial sums added on the host
- [Qwen4-35B-A3B](docs/models.md#qwen4-35b-a3b-qwen4exp) with up to 512k context on one 12 GB GPU

## Install

Download a Linux build from the [releases page](https://github.com/LL4nc33/llama-tq/releases), or use Docker (CPU).
The recording below unpacks the CPU archive of v2026.12.12, starts the server with a TurboQuant KV cache (Qwen3.5-0.8B
Q8_0, 8192 cells: 27.75 MiB of K and V) and asks one question (Ryzen 7 4800H laptop, 2026-12-13):

![Terminal: unpack the release archive, start llama-server with -ctk ktq4 -ctv vtq4, one answer from curl](docs/images/term-install.svg)


```sh
docker pull ghcr.io/ll4nc33/llama-tq:server
```

Build with CUDA:

```sh
cmake -B build -DGGML_CUDA=ON && cmake --build build -j
```

Build with Vulkan:

```sh
cmake -B build -DGGML_VULKAN=ON && cmake --build build -j
```

The programs end up in `build/bin/`. Details: [build guide](docs/build.md).

## Usage

Start a server with the 4.6-bit KV cache:

```sh
llama-server -m model.gguf -ngl 99 -fa on -ctk ktq4 -ctv vtq4
```

Train a LoRA on a quantized model; `-o task.gguf` writes `task.lora.gguf` ([data format](docs/finetune.md)):

```sh
llama-finetune -m model.gguf -f train.jsonl -o task.gguf -ngl 99 -c 512 --lora-train-target 'attn_(q|k|v|output)\.weight'
```

Load the adapter:

```sh
llama-server -m model.gguf --lora task.lora.gguf
```

## Benchmarks

Qwen3-4B Q4_K_M, `q8_0` KV cache, decode at 32k context in t/s:

| GPU | upstream | llama-tq |
|---|---:|---:|
| 2× RTX 2060 | 20.3 | 44.3 |
| RTX 3090 | 74.0 | 103.3 |
| RTX 4060 Ti | 40.6 | 48.7 |
| RTX 5090 | 140.9 | 183.2 |

This is the case the fork is built for. With an f16 KV cache or a short context the speed is close to upstream.
The RTX 2060 numbers come from the development machine (2026-10-29, upstream 3f03b17724), the other cards are rented
cloud GPUs (2026-11-01, upstream b11866). More models and GPUs: [benchmarks](docs/benchmarks/README.md).

## Backends

| Backend | State |
|---|---|
| CUDA | main backend, tuned on Turing (RTX 20) |
| Vulkan | TurboQuant types and tensor split, tested on NVIDIA |
| CPU | TurboQuant types and training, tested on x86-64; inference also on arm64 |
| Metal | upstream code, untested |

Every item with its test, or the reason it is still open: [status](docs/status.md).

## Known issues

- Newer GPUs are less tested than Turing.
- Vulkan decodes slower than CUDA.
- Qwen4-35B-A3B prefills long prompts slower than current upstream.
- Fine-tuning and the web UI look are experimental.
- GGUFs with the architecture `bienenelfe1` (Kolibri-1, renamed upstream on 2026-12-10) do not load yet; `kolibri1`
  GGUFs do.

## Docs

[TurboQuant](docs/turboquant.md) · [Fine-tuning](docs/finetune.md) · [Tensor split](docs/tensor-split.md) ·
[Speculative decoding](docs/speculative.md) · [Vulkan](docs/vulkan.md) · [Models](docs/models.md) · [Web UI](docs/web-ui.md) ·
[Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md)

## Contributing

Benchmark numbers from other GPUs are welcome. The release archives contain the benchmark script. In the unpacked
folder run:

```sh
./bench-report.sh
```

From your own build:

```sh
scripts/bench-report.sh -b build/bin
```

On Windows, from your own build (measurement runs untested, feedback welcome):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bench-report.ps1 -BinDir build\bin\Release
```

It downloads two small models once (3.3 GB) and takes a few minutes. Post its output as a
[benchmark report](https://github.com/LL4nc33/llama-tq/issues/new?template=benchmark-report.yml).

A run with the small model only (`--small-only`), CPU archive of v2026.12.12 on a Ryzen 7 4800H laptop, 2026-12-13:
78.0 t/s prompt (pp512) and 17.0 t/s generation (tg128) with Qwen3.5-0.8B Q8_0.

![Terminal: bench-report.sh --small-only prints the system and the llama-bench results as a Markdown report](docs/images/term-bench-report.svg)

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp). MIT license.
