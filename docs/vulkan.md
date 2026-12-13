# Vulkan Backend

`llama-tq` ships with the upstream `ggml-vulkan` backend, extended with the TurboQuant KV cache types and the ops
of the models this fork adds (Qwen4).

## Status

- **Standard quants** (Q4_K_M, IQ-types, F16, etc.): supported through the
  upstream shaders (the fork measured the models in the table below).
- **TurboQuant KV cache**: the codebook types (`ktq1_1`..`ktq4_1`, `vtq1_1`..`vtq4_1`) and the trellis types of the
  CLI (`vtq2`, `vtq3`, `vtq4`, `ktq2`, `ktq3`, `ktq4`, i.e. `vtq*_2s` / `ktq*_3s`) run on Vulkan: the cache is quantized
  on the GPU and flash attention reads it directly. The trellis encoder needs 64-bit floats in shaders
  (`shaderFloat64`, which NVIDIA and AMD desktop drivers have). The older trellis forms `vtq*_2`, `vtq*_3` and
  `vtq3_v8` have flash-attention kernels but no Vulkan encoder, so their cache is quantized on the CPU. Accuracy matches CUDA on the same model and cache type.
- **Qwen4 (sparse attention, hyper-connections)**: the indexer, the top-k mask and the hyper-connection ops have
  Vulkan shaders. The folded gate activations of the gated delta net stay CUDA/CPU only; on Vulkan the model uses the
  plain delta net op.
- **Multi-GPU**: select the devices with `--device` (or `GGML_VK_VISIBLE_DEVICES`), then `--main-gpu` and
  `--tensor-split`.

## When Vulkan helps

| GPU class                  | CUDA vs Vulkan |
|----------------------------|----------------|
| **RTX 2060 (Turing)**      | measured: CUDA leads by 7-18 % on decode on one GPU (25 % with Qwen4-35B-A3B UD-IQ4_XS on two with `-sm layer`, [status](status.md#vulkan-inference)), Vulkan by 3-4 % on prompt processing (table below) |
| Other NVIDIA generations   | not measured with this fork |
| AMD, Intel Arc             | no CUDA path; Vulkan, ROCm or SYCL are the GPU options |
| Apple Silicon              | Metal is upstream code; this fork has not measured it |

The Turing CUDA edge comes from CUDA's IQ-quant mat-vec path, which has
multi-year tuning that the Vulkan path doesn't have a direct equivalent
for yet. TG on IQ-quants is memory-bandwidth-bound (~80% SoL); further closing
the gap requires a DP4A MMVQ shader for IQ2 (sign-flip makes packed-int-dot
non-trivial).

## Measured (2026-12, one RTX 2060 12 GB)

`llama-bench -fa 1`, 512-token prompt and 64 generated tokens, the same GPU and source tree for both backends:

| Model                              | KV cache         | Test  | CUDA     | Vulkan   | Δ      |
|------------------------------------|------------------|-------|----------|----------|--------|
| Qwen3-4B-Instruct-2507 Q4_K_M      | f16              | pp512 | 2516 t/s | 2590 t/s | +3 %   |
| Qwen3-4B-Instruct-2507 Q4_K_M      | f16              | tg64  | 95.3 t/s | 88.9 t/s | -7 %   |
| Qwen4-35B-A3B UD-IQ2_XXS           | q8_0             | pp512 | 1064 t/s | 1106 t/s | +4 %   |
| Qwen4-35B-A3B UD-IQ2_XXS           | q8_0             | tg64  | 66.0 t/s | 54.1 t/s | -18 %  |
| Qwen4-35B-A3B UD-IQ2_XXS           | ktq4_1 / vtq4_1  | tg64  |          | 52.3 t/s |        |

## Build prerequisites

For best performance, install the LunarG Vulkan SDK rather than distro
shader tooling. Ubuntu 24.04 ships shaderc 2023.8 which lacks
`coopmat2`, `int_dot_product`, and `bf16` shader features. The LunarG
SDK ships shaderc 2025.2 / glslang 15.3:

```bash
curl -fsSL https://packages.lunarg.com/lunarg-signing-key-pub.asc \
  | sudo gpg --dearmor -o /etc/apt/trusted.gpg.d/lunarg.gpg
curl -fsSL https://packages.lunarg.com/vulkan/lunarg-vulkan-noble.list \
  | sudo tee /etc/apt/sources.list.d/lunarg-vulkan-noble.list
sudo apt-get update
sudo apt-get install -y --allow-downgrades shaderc vulkan-sdk
```

Distro-only fallback (slower path):

```bash
sudo apt-get install -y libvulkan-dev glslc spirv-tools spirv-headers
```

Arch:

```bash
sudo pacman -S vulkan-devel shaderc spirv-tools spirv-headers
```

macOS (Apple Silicon, via MoltenVK):

```bash
brew install molten-vk shaderc spirv-headers
```

## Building

```bash
./scripts/build-vulkan.sh
```

Produces `build-vulkan/bin/llama-{server,bench,cli}`. The script keeps
the Vulkan build in a separate directory so a CUDA build can live in
`build/` side by side.

Custom configuration:

```bash
BUILD_DIR=build-vk-debug BUILD_TYPE=Debug ./scripts/build-vulkan.sh
JOBS=8 ./scripts/build-vulkan.sh llama-server
```

## Running

Vulkan binaries auto-detect available devices on startup; with `-v` (`--verbose`) they print one line per device. With
the LunarG SDK and a current driver, expect a Turing device line like (the fields differ between versions):

```
ggml_vulkan: 0 = NVIDIA GeForce RTX 2060 (NVIDIA) | uma: 0 | fp16: 1 | bf16: 1 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: NV_coopmat2
```

`bf16: 1`, `int dot: 1`, and `matrix cores: NV_coopmat2` depend on the driver and on a shaderc new enough to build
those shaders: if any of them say `0` or `KHR_coopmat`, update the driver or the shaderc on the build host.

To restrict to one GPU:

```bash
GGML_VK_VISIBLE_DEVICES=0 ./build-vulkan/bin/llama-bench -m model.gguf -ngl 99 -p 256 -n 64
```

## Caveats

- Fine-tuning gives the same losses as the CPU and CUDA backends and takes 1.23 to 1.8 times the time of CUDA on the same GPU
  (Qwen3.5-0.8B, Granite-4.0-H-350M); the backward ops of the tested models run on the GPU. Products with f32 operands (LoRA matrices, gradients) run in f32 since 2026-12-09; on
  MoE models the first steps differed from the CPU by a few percent before that ([fine-tuning](finetune.md#known-issues)).
- `-sm tensor` sums the partial results of the GPUs through host memory (since 2026-12-11; before, every sum went
  through the generic copies of the scheduler). Qwen4-35B-A3B on two RTX 2060, prompt 512 / decoding: 920 / 44.8 t/s
  against 820 to 1060 / 47.5 t/s with `-sm layer` (384 / 39.7 t/s before 2026-12-12, when the experts' outputs were
  summed across the GPUs one by one; [tensor split](tensor-split.md)).
- Matrix products with f16 or quantized weights use f16 (or 8-bit) activations, as CUDA does for f16 weights; products
  of two f32 tensors run in f32. Before 2026-12-09 f32 products also rounded to f16 and lost values below about 6e-8,
  and `tanh` lost small inputs; the small random Muse Spark model of `test-llama-archs` failed for both reasons and
  passes now.
- TG on IQ-quants is memory-bandwidth-bound at this point; further gains
  require a DP4A MMVQ shader for IQ2_XXS (sign-flip makes packed-int-dot
  non-trivial — see `mul_mat_vecq_funcs.glsl` for the IQ1_S/M reference).
- On heterogeneous systems (NVIDIA + AMD + Intel in one box) Vulkan will
  enumerate every visible device. Select the ones to use with `-dev`
  (or `GGML_VK_VISIBLE_DEVICES`); `-mg` sets the main GPU and `-ts` the split.

## Verified on

- 2× RTX 2060 12 GB (Turing) — development machine: op tests, models, perplexity, fine-tuning
- RTX 3060 (Ampere, rented cloud GPU) — op tests of the release build (2026-12-08)
- LunarG SDK 1.4.363, vulkan1.3 + SPIR-V 1.6

AMD and Intel GPUs are untested. Reports from them, and from other NVIDIA generations, are welcome as GitHub issues.
