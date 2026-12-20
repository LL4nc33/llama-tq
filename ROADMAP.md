# Roadmap

What works, what is in flight and what is planned (as of 2026-12-20). Measured numbers are on the [benchmarks page](docs/benchmarks/README.md),
the history in the [changelog](CHANGELOG.md).

## What works today

| Area | Summary | Details |
|------|---------|---------|
| **TurboQuant KV cache** | `ktq*` (K) and `vtq*` (V) cache types, codebook (`*_1`) and trellis (short names `ktq2`-`ktq4`, `vtq2`-`vtq4`); every K/V pair of them, f16, `q8_0`, `q5_0` and `q4_0` runs on CUDA, with GQA, vector and tensor-core decode kernels (CUDA sm_75+), and on Vulkan. | [turboquant.md](docs/turboquant.md), [vulkan.md](docs/vulkan.md) |
| **Fine-tuning on quantized models** | LoRA directly on quantized GGUFs: attention, MoE experts, Gated DeltaNet and hyper-connection layers, flash attention backward, gradient checkpointing, chat JSONL with loss mask, resume, models larger than VRAM, quantization-aware training on the GPU, backward passes for GELU, every GLU form and Mamba; 14 evaluated models at 100 % on the held-out test task with CUDA; the CPU and Vulkan train to the same result on the models tested there. | [finetune.md](docs/finetune.md) |
| **Tensor split without P2P** | `-sm tensor` across GPUs without peer access or NCCL, partial sums reduced through pinned host memory. | [tensor-split.md](docs/tensor-split.md) |
| **Speculative decoding** | MTP drafts from the model's own head (Qwen3.5/3.6/3.8, several slots) or from a separate assistant model (Gemma 4), n-gram modes, DFlash / DFlash2 block diffusion; verify batches of 2-16 queries read the quantized KV cache directly. A vision projector can be loaded next to it (requests with images run without speculation). | [speculative.md](docs/speculative.md) |
| **Ternary weights** | `PQ2_0` / `PTQ1_0` group-128 ternary types with Hadamard-rotated activations, CUDA mat-vec / MMQ kernels. | [models.md](docs/models.md) |
| **More architectures** | Kolibri-1 as `kolibri1` (upstream names it `bienenelfe1` since 2026-12-10), K2-Horizon-MoVA-36B-A4B, Qwen3.8, Qwen3.8-Flash-Next and Ternary-Bonsai-2. | [models.md](docs/models.md) |
| **Automatic placement** | `-fit` (on by default) places layers, experts in RAM and context to the free device memory. | [models.md](docs/models.md) |
| **Claude Code** | Anthropic-compatible `/v1/messages` with `cache_control` prompt caching (non-streaming requests, needs `--slot-save-path`), launcher script. | [claude-code.md](docs/claude-code.md) |
| **Releases** | Linux CPU and Vulkan (x64, arm64), one CUDA archive per GPU generation (sm75, sm86, sm89, sm120), CPU Docker images. | [build.md](docs/build.md#release-archives), [docker.md](docs/docker.md) |
| **Vulkan backend** | Current upstream `ggml-vulkan` with the TurboQuant cache types and the Qwen4 ops; tested on NVIDIA GPUs (RTX 2060, RTX 3060). Fine-tuning runs the backward ops of the tested models on the GPU (1.2 to 1.8 times the time of CUDA); `-sm tensor` sums through host memory, its prompt is as fast as `-sm layer`, decoding still slower. | [vulkan.md](docs/vulkan.md) |

## In flight

- **Mistral 5 Nano** (NemoChonk architecture): its tokenizer, the built-in MTP head with rollback of the
  recurrent state, kernels for the gated delta product and the hyper-connections, sparse attention over the
  indexer selection at long context.
- **CPU prompt processing:** tiled matrix multiply for k-quant and IQ weights in larger batches, for MoE experts
  in system RAM ([#18](https://github.com/LL4nc33/llama-tq/issues/18), [cpu-optimization.md](docs/cpu-optimization.md)).
- **Loading `bienenelfe1` GGUFs** (Kolibri-1 under its upstream name) next to `kolibri1`: done on a branch, not
  released yet ([#15](https://github.com/LL4nc33/llama-tq/issues/15)).

## Planned

- **Kolibri 1.1** (named Bienenelfe-1.1 upstream, [#16](https://github.com/LL4nc33/llama-tq/issues/16)).
- **Draft heads and distillation from a quantized GGUF:** train an MTP-style draft head for models without one,
  and a distillation mode for LoRA training that learns from a teacher's token distribution.
- **TurboQuant on every RTX generation:** the kernels are tuned on Turing only; tune them on Ampere, Ada and Blackwell
  (decode close to f16), better 2- and 3-bit K accuracy, a cheaper encoder scale search.
- **Long-context decode:** split the KV length across SMs (Stream-K style) for single-sequence decode at long context.
- **Upstream sync:** the quantized matmul (MMQ) refactor and its fused gate/up launch (upstream #24127, #29948).
- **Speculative decoding:** an Eagle3 drafter (hidden-state extraction and GGUF plumbing are in; the drafter itself is
  not implemented).
- **Prefill of Qwen4-35B-A3B:** the upstream prefill changes for this model of December (sparse attention over K/V
  row lists, fused hyper-connection and Gated DeltaNet ops); long prompts prefill slower than current upstream.
- **Fine-tuning:** a faster CPU path and layer prefetch for experts in RAM; fewer small kernels on Turing; Ternary-Bonsai-2-27B and
  Qwen3.8-Flash-Next trained again after the gradient fixes of 2026-12-09. → [finetune.md](docs/finetune.md)
- **Releases:** the Blackwell archive built with CUDA 12.8 instead of 12.9 (possible since the CUDA code no longer uses
  relocatable device code),
  a CUDA release for arm64 (GH200, DGX Spark).
- **Vulkan:** tests on AMD and Intel GPUs; decoding as fast as CUDA on the same GPU. → [vulkan.md](docs/vulkan.md)
- **CPU:** the remaining items of [cpu-optimization.md](docs/cpu-optimization.md): long-context decode, MTP on
  the CPU, a tiled prompt kernel for a TurboQuant cache, trellis decode (the trellis and `_3s` types still decode
  29 % slower than `q8_0` at 4k context), NEON and AVX-512.

## Known issues

- **TurboQuant:** the trellis types are slower than the codebook types (first prompt 1.5-1.9 times as long, decode
  12-34 % slower); 2- and 3-bit codebook K lose a lot of
  accuracy, and gpt-oss needs 8-bit K. Details: [turboquant.md#known-issues](docs/turboquant.md#known-issues).
- **Fine-tuning:** examples packed into one window are not isolated from each other; with Vulkan it takes 1.2 to 1.8
  times as long as with CUDA ([finetune.md](docs/finetune.md#known-issues)).
- **Model-specific** (e.g. Gemma 4 perplexity on wikitext): [models.md#known-limitations](docs/models.md#known-limitations)
