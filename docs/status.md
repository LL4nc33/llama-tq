# Status

Where each backend stands for inference and for training, as a checklist. Every item is either done, with the test or
measurement that shows it, or open, with the reason. The percentage is the share of done items, so it changes only
when an item changes; it does not weigh the items against each other. Items that need hardware this project does not
have (AMD and Intel GPUs) count as open.

State of 2026-12-14.

## Summary

| | Done | Share |
|---|---|---|
| [CUDA inference](#cuda-inference) | 11 of 11 | 100 % |
| [CUDA training](#cuda-training) | 12 of 13 | 92 % |
| [CPU inference](#cpu-inference) | 5 of 7 | 71 % |
| [CPU training](#cpu-training) | 5 of 5 | 100 % |
| [Vulkan inference](#vulkan-inference) | 6 of 10 | 60 % |
| [Vulkan training](#vulkan-training) | 9 of 10 | 90 % |
| **Total** | **48 of 56** | **86 %** |

## CUDA inference

- [x] Every case of `test-backend-ops` passes (17102 of 17102, RTX 2060). On an RTX 3060 two copy cases failed after a
  CUDA graph of another source type was replayed; graphs compare the source types since 2026-12-09 (`CPY` 157 of 157).
- [x] `test-llama-archs` passes for every architecture, also with `-sm tensor` on two GPUs for every architecture that takes it (474 of 474;
  `hrm_text` does not take `-sm tensor`).
- [x] The TurboQuant KV cache types are measured for accuracy (KL divergence against an f32 reference) on several
  models ([turboquant.md](turboquant.md)).
- [x] Two GPUs without P2P: `-sm layer` and `-sm tensor` ([tensor-split.md](tensor-split.md)).
- [x] DGX Spark (GB10, arm64, CUDA 13.0, built for `121a-real`): the TurboQuant, matrix and flash-attention cases of
  `test-backend-ops` pass and LoRA training reaches 100 % on the appointment task
  ([benchmarks](benchmarks/README.md#dgx-spark)).
- [x] MTP speculative decoding for Qwen3.5/3.6/3.8 and Gemma 4 ([speculative.md](speculative.md)).
- [x] Tested in real use: Qwen4-35B-A3B on two RTX 2060 with a coding agent and an app benchmark
  ([models.md](models.md#tested-in-use-on-two-rtx-2060-2026-12-09)).
- [x] Built and run on Turing, Ampere, Ada and Blackwell GPUs.
- [x] Release archives are checked for completeness before upload.
- [x] Prefill at long context compared with upstream (2026-12-09, Qwen4-35B-A3B on two RTX 2060): up to 32k on par
  (`-sm tensor` 1074 / 1034 / 998 t/s at 4k / 16k / 32k against upstream's 1013 / 1050 / 1041 of that day,
  its fastest setting each); upstream's prefill changes of December are faster at 27k since (benchmarks of 2026-12-12).
- [x] At 64k `-sm layer` is on par with upstream again (976 against 995 t/s, `-sm tensor` 895 against 708): the sparse
  attention of Qwen4 split a 512-token ubatch into two chunks from about 64k on, and the chunked graph kept the two GPUs
  from computing at the same time (691 t/s before, 2026-12-10).

## CUDA training

The training scores here (exact match, or the answer contained in the reply) are measured on held-out examples
that are not in the training data, partly asked in phrasings never trained ([finetune.md](finetune.md)).

- [x] 13 models reach 100 % on the held-out test task ([finetune.md](finetune.md)).
- [x] Qwen4-35B-A3B trains on two 12 GB GPUs (100 % on the held-out test task).
- [x] LoRA on MoE experts, models larger than VRAM, flash attention backward, resume with optimizer state.
- [x] Gated DeltaNet gradients checked against a reference after the fix of 2026-12-09 (Qwen3.5-0.8B, per tensor within
  1e-5).
- [x] The backward ops are compared with the CPU in `test-backend-ops`.
- [x] Chat data with a loss mask, examples longer than the window; tool calls and reasoning are read like a request to
  the server, and a template that drops them is reported instead of training an empty answer (2026-12-09).
- [x] Gradient clipping, validation split, early stop.
- [ ] Re-runs after the gradient fixes of 2026-12-09: open for Qwen3.8-Flash-Next and Ternary-Bonsai-2-27B; done for
  Qwen4-35B-A3B (94 % → 100 %), Qwen3.5-0.8B, Qwen3.6-35B-A3B (the task matrix, and LoRA on its MoE experts: 100 %) and
  Qwen3.8-27B (100 %) (two RTX 2060, 2026-12-10).
- [x] Plain GELU (tanh, erf, quick) and every GLU feed-forward form, split or fused into one tensor, have a backward
  pass (2026-12-09).
- [x] Multi-turn chats and agent traces train each answer after the prompt it was generated from, also where the
  template renders earlier turns differently once later messages follow (2026-12-09).
- [x] Mamba layers (Mamba-1 and Mamba-2 scan) have a backward pass, checked against float64 finite differences and
  end to end: one SGD step on the test models of Mamba, Mamba-2, Jamba, Granite hybrid, Nemotron-H, Falcon-H1 and
  PLaMo-2 lowers the loss as the gradient predicts (2026-12-10). `SSM_SCAN_BACK` runs on CPU, CUDA and Vulkan; the
  Mamba-2 hybrid Granite-4.0-H-350M reaches 100 % on the test task with CUDA and with Vulkan (2026-12-11).
- [x] The softmax gradient is checked on a weighted output: the plain sum of a softmax is constant, so its gradient
  check passed without checking anything (no sinks) or failed on rounding (sinks); both pass now (2026-12-10).
- [x] Quantization-aware training runs on the GPU for `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0` and `iq4_nl`, compared
  with the CPU in `test-backend-ops` (2026-12-10); K-quants, `iq4_xs` and the TurboQuant types have no GPU quantizer and
  stay on the CPU.

## CPU inference

- [x] Every op is the reference of `test-backend-ops`; permuted and strided inputs are tested separately.
- [x] `test-llama-archs` runs every architecture.
- [x] The TurboQuant KV cache types run, compared with the reference implementation in `test-backend-ops`.
- [x] Decoding with a TurboQuant cache is as fast as `q8_0` for the `ktq*_1`/`vtq*_1` types (Qwen3.5-0.8B at 4k
  context, `ktq2_1`/`vtq2_1`: 21.1 against 20.6 t/s; 19.2 before 2026-12-10, 4.85 before 2026-12-09): K dot products
  in the rotated domain, shared K/V rows for the query heads of a KV head, AVX2 V decoders, partial results in buffers
  of their thread.
- [ ] The trellis and `_3s` types decode 29 % slower than `q8_0` (Qwen3.5-0.8B at 4k context, `ktq3`/`vtq3`: 14.6
  against 20.6 t/s, before 11.0; 2026-12-10). The flash attention takes 1.7 times as long as with `q8_0` (before 3.2
  times), and every decoded token runs the Viterbi encoder for its new K and V blocks: ~0.6 ms per block, by that
  estimate about 14 of the 20 ms per token that this model takes longer than with `q8_0` (3 threads). The encoder runs
  its Viterbi DP with AVX2 since 2026-12-11 (3.5 times faster than the scalar loop, the same blocks): with the
  weights on the GPU and the cache on the CPU (`-nkvo`, 3 threads) `ktq3`/`vtq3` decode at 60.3 t/s against 34.6
  before and 72.7 with `q8_0`.
  Prefill with a TurboQuant cache has no tiled CPU kernel; no NEON code for ARM.
- [ ] As fast as upstream on the CPU. Qwen4-35B-A3B on a Ryzen 7 5700X (8 threads, 2026-12-14) against upstream b13265:
  prompt processing 23 to 38 % slower, decoding 2 to 9 % slower at 4k and 10 to 23 % slower at 32k
  ([benchmarks](benchmarks/README.md#cpu-only-one-machine), plan: [cpu-optimization.md](cpu-optimization.md)).
- [x] ARM: on a DGX Spark (Cortex-X925 and Cortex-A725, 2026-12-13) the CPU backend is the reference that
  `test-backend-ops` compares CUDA with, every TurboQuant flash-attention, `SET_ROWS` and `GET_ROWS` case passes
  ([benchmarks](benchmarks/README.md#dgx-spark)). The release archives for arm64 are not tested on ARM hardware yet.

## CPU training

- [x] The backward ops are the reference that CUDA and Vulkan are compared with in `test-backend-ops`; a LoRA run on
  Qwen3.5-0.8B follows the losses of CUDA.
- [x] MoE models train (the softmax backward fix of 2026-12-08).
- [x] LoRA training keeps the model memory-mapped: the base weights are not copied into private memory.
- [x] Qwen4-35B-A3B trains on the CPU alone: the `klassen` task from 28 % to 100 % (held out) in one epoch (KL divergence to the
  base model 0.08, CUDA 0.09), 1.5 h on 84 threads of a Xeon E5-2699 v4 (2026-12-10).
- [x] A model larger than 4B completes a run on the CPU (the Qwen4-35B-A3B run above, with evaluation and KL divergence).

## Vulkan inference

- [x] `test-backend-ops` without flash attention passes (RTX 3060).
- [x] The TurboQuant KV cache types run.
- [x] The ops of Qwen4 run.
- [x] The flash attention cases of `test-backend-ops` pass to the end (7338 of 7338, RTX 2060, 2026-12-10).
- [x] `test-llama-archs` passes for every architecture (RTX 2060). The small random Muse Spark model failed until
  2026-12-09: f32 matrix products rounded to f16 and `tanh` lost small inputs ([vulkan.md](vulkan.md)).
- [ ] `-sm tensor` decodes slower than `-sm layer` (Qwen4-35B-A3B, two RTX 2060, 2026-12-12: 44.8 against 47.5 t/s); its prompt
  processing reaches 920 t/s against 820 to 1060 t/s with `-sm layer` (384 t/s before 2026-12-12, when the experts'
  outputs were reduced before their sum). The partial sums go through host memory since 2026-12-11 (decoding 16.2 t/s before). With CUDA,
  `-sm tensor` is faster than `-sm layer` (same run: prompt 1167 against 1130, decoding 72.5 against 65 t/s; `llama-bench`
  values in [tensor-split.md](tensor-split.md#qwen4-35b-a3b)).
- [ ] Decoding is slower than CUDA on an RTX 2060: 7 % on Qwen3-4B (prefill 3 % faster) and 18 % on Qwen4-35B-A3B
  UD-IQ2_XXS on one GPU ([vulkan.md](vulkan.md), 2026-12-06); 25 % on Qwen4-35B-A3B UD-IQ4_XS on two GPUs with
  `-sm layer` (Vulkan 49.1 against CUDA 65.8 t/s; Vulkan 46.6 before the kernel choice for Turing of 2026-12-11). The `iq4_xs` expert products take about
  twice the time of CUDA's, the `q6_K` products with one super block per row 1.6 times.
- [ ] Not tested on AMD GPUs.
- [ ] Not tested on Intel GPUs.
- [x] Tested in real use: Qwen4-35B-A3B on two RTX 2060 (`-sm layer`, 64k context) with a coding agent (9 of 9 runs
  green) and the app benchmark (0.965, CUDA 0.962, thinking off; at temperature 0 single apps differ both ways). Perplexity matches
  CUDA (6.0894 and 6.0892) since 2026-12-11: before, an asynchronous Vulkan copy read the result of a CPU split after
  the next ubatch had overwritten it, when one decode call held several ubatches.

## Vulkan training

- [x] Quantization-aware training runs on the GPU for `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `iq4_nl`, `q1_0` and
  `q2_0`, compared with the CPU in `test-backend-ops` (2026-12-10).
- [x] Gradients and losses follow the CPU and CUDA (Qwen3.5-0.8B; fixed on 2026-12-09, before that the prompt
  positions were trained as well).
- [x] Every op of a dense Gated DeltaNet model runs on the GPU (`out_prod`, the Gated DeltaNet backward, accumulation
  into permuted views).
- [x] The MoE gradients run on the GPU (`mul_mat_id_grad_as` and `mul_mat_id_grad_b`, compared with the CPU in
  `test-backend-ops`, also with quantized experts).
- [x] The flash attention backward runs on the GPU (compared with the CPU in `test-backend-ops`: GQA, masks, ALiBi,
  softcap, sinks, F16 K/V); training keeps flash attention on.
- [x] The Gated DeltaNet backward runs on the GPU for head sizes 16, 32, 64 and 128 (devices with subgroup arithmetic),
  also for heads smaller than the subgroup (adds within clusters; compared with the CPU in `test-backend-ops`, 2026-12-11).
- [x] A complete run reaches the target: Qwen3.5-0.8B on the appointment task, 100 % exact match on held-out examples, the validation loss
  of the CUDA run ([finetune.md](finetune.md)).
- [x] A MoE model trained to the end: Granite-3.1-1B-A400M (32 experts, LoRA on attention and experts) reaches 100 %
  (held out) on two of the training tasks (classification, dialog over several turns), with the validation loss and the KL
  divergence to the base model of the CUDA runs (2026-12-09). The first three losses follow the CPU within 4 %; per
  tensor the gradients differ by up to 28 %, about as much as the CPU and CUDA differ from each other (17 %), since
  close expert choices of the router tip with any change in the order of the arithmetic.
- [x] Products of f32 tensors (LoRA matrices, gradients) run in f32 since 2026-12-09; before, they rounded to f16 and
  lost small gradients. `MUL_MAT` 1261 of 1261 and `MUL_MAT_ID` 847 of 847 on RTX 2060 and RTX 3060, also with tiny
  activations.
- [ ] 1.23 to 1.8 times slower than CUDA on the same GPU (Qwen3.5-0.8B LoRA 0.51 against 0.41 s per step of 512 tokens, 2026-12-12,
  Granite-4.0-H-350M 182 against 100 s for a run, [finetune.md](finetune.md);
  5 times before 2026-12-11, when CUDA took 0.48 s). The input gradients of the matrix products against quantized
  weights are the largest part (both on the tensor cores in scaled f16; the product with the output head takes 35 ms
  against 17 ms with CUDA). The flash attention backward runs in matrix products as on CUDA since 2026-12-11: 2.0 ms
  against 1.6 ms for a layer of 8 query heads of 256 at 512 tokens (20 ms before).
