# llama-tq

A llama.cpp fork with a quantized KV cache (TurboQuant), LoRA training on quantized models and tensor split without
P2P. Runs on CUDA, Vulkan and the CPU.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/LL4nc33/llama-tq?color=brightgreen)](https://github.com/LL4nc33/llama-tq/releases)
[![Upstream](https://img.shields.io/badge/upstream-llama.cpp-orange)](https://github.com/ggml-org/llama.cpp)

![The web UI of llama-server](docs/images/llama-tq-ui.png)

## Install

Linux builds are on the [releases page](https://github.com/LL4nc33/llama-tq/releases). Docker (CPU):
`ghcr.io/ll4nc33/llama-tq:server`. To build it yourself:

```sh
cmake -B build -DGGML_CUDA=ON    # or -DGGML_VULKAN=ON
cmake --build build -j
```

More in the [build guide](docs/build.md).

## Usage

```sh
# KV cache at 4.6 bits per value
llama-server -m model.gguf -ngl 99 -fa on -ctk ktq4 -ctv vtq4

# train a LoRA on a quantized model, then load it
llama-finetune -m model.gguf -f train.jsonl -o task.gguf -ngl 99 -c 512 \
  --lora-train-target 'attn_(q|k|v|output)\.weight'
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

More models and GPUs: [benchmarks](docs/benchmarks/README.md).

## Status

Developed on two RTX 2060 and tested on NVIDIA only. Fine-tuning and the web UI look are experimental. What works on
which backend: [status](docs/status.md).

## Docs

[TurboQuant](docs/turboquant.md) · [Fine-tuning](docs/finetune.md) · [Tensor split](docs/tensor-split.md) ·
[Speculative decoding](docs/speculative.md) · [Vulkan](docs/vulkan.md) · [Models](docs/models.md) ·
[Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md)

## Contributing

Benchmark numbers from other GPUs are welcome: run `scripts/bench-report.sh` (Linux) or `scripts/bench-report.ps1`
(Windows) and post the output as a
[benchmark report](https://github.com/LL4nc33/llama-tq/issues/new?template=benchmark-report.yml).

MIT license, like llama.cpp.
