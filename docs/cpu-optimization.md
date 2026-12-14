# CPU optimization plan

A plan, nothing of it is implemented yet. It starts from the CPU run of 2026-12-14
([benchmarks](benchmarks/README.md#cpu-only-one-machine)): Qwen4-35B-A3B UD-IQ2_XXS and UD-IQ4_XS on a Ryzen 7 5700X
(8 cores, DDR4), llama-tq v2026.12.12 against upstream b13265, 8 threads.

## Where the time goes

| | Prompt (pp512 at 4k) | Decode at 4k | Decode at 32k |
|---|---|---|---|
| llama-tq against upstream | 23 to 38 % slower | 2 to 9 % slower | 10 to 23 % slower |
| TurboQuant types against f16 (llama-tq) | `ktq2_1`/`vtq2_1` 9 to 13 % slower, `ktq3`/`vtq3` about the same | `ktq2_1` the same, `ktq3` 4 to 6 % slower | `ktq2_1` 3 % slower, `ktq3` 13 % slower |

Prompt processing is the largest gap, and it is there with f16 as well, so it does not come from the TurboQuant types.
It is compute work: upstream gets 1.3 to 1.6 times as many prompt tokens per second out of the same eight cores.

Decoding is close to upstream at 4k and falls behind as the context grows. The gap at 32k is there with f16 and
`q8_0` too, so it comes from the attention side of the graph (flash attention, the sparse-attention indexer), not
from the cache types.

Distance to the memory bandwidth, as an estimate: with about 3B active parameters a decoded token reads about 1.2 GB
of IQ2_XXS weights (3.3 bits per weight averaged over the file) or 1.7 GB of IQ4_XS weights (4.5 bits). At 12.5 and
10.9 t/s that is 16 and 19 GB/s, a third of the 51 GB/s of dual-channel DDR4-3200 (the container does not show the
memory speed; DDR4-3200 is the usual setup of this CPU). Upstream is only a few percent faster at 4k, so decoding on
this CPU is limited by the dot-product kernels of the i-quants and by latency more than by bandwidth.

## Work items, by benefit

| # | Item | Measured | Estimated gain | Effort |
|---|---|---|---|---|
| 1 | Prompt processing to upstream's level | 23 to 38 % behind upstream, also with f16 | prompt +30 to +60 % | medium |
| 2 | Decoding at long context | 10 to 16 % behind upstream at 32k with f16 and `q8_0` | decode at 32k +10 to +20 % | medium |
| 3 | MTP on the CPU | not measured on the CPU | decode 0 to +30 %, by the kind of text | low |
| 4 | Tiled prompt kernel for a TurboQuant cache | `ktq2_1`/`vtq2_1` 9 to 13 % behind f16 at 4k | prompt +5 to +10 % at 4k, more at long context | medium |
| 5 | Trellis decode (Viterbi encoder) | `ktq3`/`vtq3` 4 to 6 % behind f16 at 4k, 13 % at 32k | decode with `ktq3` up to +13 % | high |
| 6 | NEON for ARM | no NEON code for the TurboQuant types | large for the TurboQuant types on ARM, not measured | medium to high |
| 7 | AVX-512 paths for the TurboQuant types | this CPU has no AVX-512 | 0 to +10 % on Zen 4/5 and Xeon, not measured | medium |

### 1. Prompt processing

The first step is a per-op comparison of one prompt step in both builds on the same machine: the expert matrix
products of the i-quants (`MUL_MAT_ID`), the dense matrix products, flash attention, and the ops of the qwen4exp graph
(indexer, hyper-connections). Candidates are upstream CPU kernel changes the fork does not have and graph ops that run
single-threaded or unfused. `test-backend-ops perf` with the matrix shapes of Qwen4 and both builds narrows it down
without a model. The gain applies to every model, not only Qwen4.

### 2. Decoding at long context

The gap grows from 2 % at 4k to 10 to 16 % at 32k with the same cache types, so the work is in the attention path at
depth: the CPU flash attention for f16 and `q8_0`, and the indexer of the sparse attention. A profile of one decoded
token at 4k and at 32k in both builds shows which op grows.

### 3. MTP on the CPU

On one RTX 2060 MTP decodes the similar Qwen3.6-35B-A3B 3 % faster on prose and 20 to 32 % faster on code
([benchmarks](benchmarks/README.md#mtp-one-gpu)); the draft (the MTP layer and the output over the full vocabulary)
costs about half a decoded token there. On the CPU a verify step of a few tokens costs little more than one token as
long as the matrix products are limited by memory and latency, but the draft is not cheaper either. The test needs a
GGUF that carries the MTP layer and a check that the CPU path runs the verify as one batch. It is the item with the
least effort, so it should be measured first even though its gain is the most uncertain.

### 4. Tiled prompt kernel for a TurboQuant cache

During prompt processing the CPU flash attention reads a TurboQuant cache row by row; there is no tiled kernel as for
f16. At 4k this costs 9 to 13 % with `ktq2_1`/`vtq2_1`; the share grows with the context. `ktq3`/`vtq3` show no such
cost at 4k; why is part of the profile of item 1.

### 5. Trellis decode

Every decoded token runs the Viterbi encoder for its new K and V blocks. Its AVX2 path (2026-12-11) made it 3.5 times
faster; at 32k `ktq3`/`vtq3` still decode 13 % slower than f16. The remaining time is in the dynamic program itself;
encoding several layers in one pass or reusing the search of the previous token are possible next steps, both with
a high effort for at most this gap.

### 6. NEON for ARM

The flash attention for the TurboQuant types and the Viterbi encoder have AVX2 code but no NEON code, so on ARM they
run the scalar loops. On x86 the AVX2 path of the Viterbi encoder brought 3.5 times, and the CPU work of 2026-12-09 and 2026-12-10
(AVX2 V decoders among other changes) took the decode of `ktq2_1`/`vtq2_1` from 4.85 to 21.1 t/s (Qwen3.5-0.8B). A comparable step on ARM is likely, but it needs ARM hardware for every measurement
(a rented DGX Spark costs about 0.30 $/h).

### 7. AVX-512

The TurboQuant kernels use AVX2 only. Wider registers help the prompt kernels more than decoding, which is close to
memory and latency limits. Without a machine with AVX-512 there is no measurement; it comes last.

## Order

Measure MTP on the CPU first (item 3, little effort), then find the cause of the prompt gap (item 1), because it
applies to every model and every cache type. Items 2 and 4 follow from the same profiles. Items 5 to 7 only after
that.
