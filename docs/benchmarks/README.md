# Benchmarks

Decode, prefill and speculative decoding speed per GPU and KV type (2026-10-09 to 2026-12-12, the date is given per
table; most RTX 2060 tables are from the tree of 2026-10-29, the cloud GPU rows from 2026-10-09 to 2026-10-16 and 2026-11-01). Accuracy,
fine-tuning and per-model setups each have their own page (links at the end), so every number lives in one place. The own
RTX 2060 numbers are measured in a virtual machine with GPU passthrough on Proxmox; passthrough can shift PCIe transfers
and latencies a little, which matters most for the tensor split without P2P. Older logs are in [history/](history/); their numbers
are not comparable with these.

## Decode speed, one GPU

Qwen3-4B-Instruct-2507 Q4_K_M, `llama-bench -fa 1 -n 128`, empty context (RTX 2060 row 2026-10-12, RTX 5090, RTX 4090
and RTX A40 2026-10-16 on the release tree, the other rows 2026-10-10 unless marked):

| GPU | f16 KV | `q8_0` KV | `ktq2_1` / `vtq2_1` KV |
|---|---:|---:|---:|
| RTX 5090 | 332 t/s | 298 t/s | 320 t/s |
| RTX 4090 | 261 t/s | 244 t/s | 239 t/s |
| RTX A40 | 175 t/s | 164 t/s | 159 t/s |
| RTX 3090 | 203 t/s | | 176 t/s ¹ |
| RTX 3060 | 103 t/s | | 96 t/s ¹ |
| RTX 4060 Ti | 95 t/s | | 90 t/s ¹ |
| RTX 2060 | 92 t/s | 89 t/s | 88 t/s |

¹ measured 2026-10-09, before the K/V rotations ran as the fast Walsh-Hadamard transform (RTX 5090 then: 272 t/s, RTX
4090 217 t/s).
The encoder scale search of 2026-10-11 costs 1–2 % of the TurboQuant numbers in the rows measured before it.

Same model on one RTX 2060, decode at empty / 16k / 32k context and prefill at 32k (`llama-bench -fa 1 -t 4 -n 64
-d 0,16384,32768 -r 2`, tree of 2026-10-29, pairs run forwards and then backwards, mean of both rounds):

| KV cache | bpw | decode empty / 16k / 32k | `pp512` at 32k |
|---|---:|---:|---:|
| f16 / f16 | 16 | 92.2 / 53.0 / 37.3 t/s | 762 t/s |
| `q8_0` / `q8_0` | 8.5 | 89.8 / 59.5 / 43.9 t/s | 718 t/s |
| `q8_0` / `vtq4_1` | 6.5 | 87.4 / 60.2 / 45.3 t/s | 707 t/s |
| `q8_0` / `vtq2_1` | 5.5 | 89.1 / 61.7 / 46.5 t/s | 711 t/s |
| `ktq4_1` / `vtq4_1` | 5.0 | 88.3 / 60.8 / 46.4 t/s | 734 t/s |
| `q4_0` / `q4_0` | 4.5 | 89.5 / 64.0 / 50.1 t/s | 724 t/s |
| `ktq2_1` / `vtq2_1` | 3.0 | 88.6 / 63.4 / 49.2 t/s | 733 t/s |

f16 keeps the tensor-core decode kernel and is fastest on an empty cache; from 16k on every quantized pair decodes
faster (at 32k by 18-34 %), because the GQA decode kernel of 2026-10-14 reads one K/V block for all query heads that
share it. Pairs that mix f16 with a quantized type or K and V of different families (`q8_0` / `q4_0`,
`ktq4_1` / `q8_0`, f16 / `vtq4_1`) converted the whole cache to f16 at every decode step before that change
(10-18 t/s at 32k); they now decode at 41-44 t/s at 32k (2026-10-13). Qwen3.6-35B-A3B Q4_K_M on two RTX 2060 at 32k,
same change: `q8_0` / `q8_0` 69.8 → 70.4 t/s, `ktq4_1` / `q8_0` 41.3 → 70.9 t/s.


Same model at 32k context on newer GPUs, start of the 2026-10-14 work (20b81a751) → now (`llama-bench -fa 1 -t 4
-r 2 -d 32768`, builds alternated, 2026-10-14; "verify n" is a batch of n queries as speculative decoding sends it):

| KV cache | GPU | decode | verify 2 | verify 4 | verify 8 | verify 16 | `pp512` |
|---|---|---:|---:|---:|---:|---:|---:|
| `ktq4_1` / `vtq4_1` ² | RTX A6000 | 82.5 → 99.5 | 52 → 139 | 59 → 255 | 238 → 339 | 513 → 644 | 2430 → 2514 |
| `ktq4_1` / `vtq4_1` ² | RTX 4090 | 141.7 → 158.3 | 107 → 202 | 132 → 404 | 416 → 556 | 836 → 1003 | 5737 → 5917 |
| `q8_0` / `vtq4_1` | RTX A6000 | 86.3 → 93.3 | 50 → 136 | 56 → 254 | 179 → 322 | 381 → 513 | 2267 → 2399 |
| `q8_0` / `vtq4_1` | RTX 4090 | 142.0 → 149.7 | 102 → 216 | 126 → 437 | 322 → 576 | 647 → 781 | 5335 → 5581 |
| `q8_0` / `q8_0` | RTX A6000 | 90.2 → 93.4 | 72 → 134 | 136 → 246 | 234 → 311 | 507 (=) | |
| `q8_0` / `q8_0` | RTX 4090 | 137.6 → 140.0 | 171 → 207 | 212 → 412 | 379 → 559 | 760 (=) | |
| `q4_0` / `q4_0` | RTX A6000 | 90.5 → 101.3 | | | | | |
| `q4_0` / `q4_0` | RTX 4090 | 159.9 → 166.2 | | | | | |
| f16 / f16 | RTX A6000 | 81.2 (=) | | | | | 2606 → 2609 |
| f16 / f16 | RTX 4090 | 113.7 (=) | | | | | 6265 → 6160 ¹ |

All in t/s. Decode on an empty context is unchanged on both GPUs (within ±0.5 %). ¹ f16 code path unchanged; the two
base runs alone spread 1.8 % (6209, 6320), the RTX A6000 and RTX 2060 show no change. ² Verify and `pp512` cells:
`llama-bench -p` keeps a KTQ K cache in f16 staging until the first decode step, so they show f16 K with `vtq4_1` V;
the decode cells run on the quantized K.

### Release check on newer GPUs

The release tree of 2026-10-16 (one CUDA 12.8 build for sm_75/80/86/89/120a) on one cloud GPU each, same model,
`llama-bench -fa 1 -t 4 -p 512 -n 128 -d 0,32768 -r 2`, the pairs run forwards and then backwards and the two rounds
averaged (RTX 5090: one round). Decode at empty / 32k context in t/s:

| KV cache | bpw | RTX A40 | RTX 4090 | RTX 5090 |
|---|---:|---:|---:|---:|
| f16 / f16 | 16 | 175 / 77 | 261 / 112 | 332 / 161 |
| `q8_0` / `q8_0` | 8.5 | 164 / 92 | 244 / 138 | 298 / 189 |
| `q8_0` / `vtq4_1` | 6.5 | 155 / 93 | 232 / 148 | 283 / 188 |
| `ktq4_1` / `vtq4_1` | 5.0 | 158 / 99 | 236 / 157 | 300 / 186 |
| `q4_0` / `q4_0` | 4.5 | 162 / 101 | 240 / 165 | 306 / 210 |
| `ktq3_1` / `vtq3_1` | 4.25 | 157 / 96 | 235 / 158 | 290 / 189 |
| `ktq2_1` / `vtq2_1` | 3.0 | 159 / 98 | 239 / 163 | 320 / 212 |
| `ktq4` / `vtq4` | 4.6 | 79 / 51 | 123 / 90 | 142 / 107 |
| `ktq3` / `vtq3` | 3.6 | 88 / 54 | 139 / 97 | 164 / 122 |
| `ktq2` / `vtq2` | 2.6 | 86 / 55 | 138 / 98 | 166 / 120 |

At 32k context the codebook pairs and `q4_0` decode 16-47 % faster than f16 (`q8_0` 17-23 %); the trellis pairs
(encoder per token) stay 35-48 % below the codebook pairs and below f16 (on two RTX 2060, in the trellis table above: 31-34 % below the
codebook pairs). Verify batches of 16 queries at 32k
(speculative decoding): `ktq3` / `vtq3` 706 / 1151 / 1413 t/s, `ktq4_1` / `vtq4_1` 574 / 979 / 1290, `q8_0` / `q8_0` 463 /
741 / 992 (A40 / 4090 / 5090). In the same run `test-backend-ops` passed every TurboQuant `SET_ROWS`, `GET_ROWS` and
flash-attention case it reached on all three GPUs and on a TITAN RTX (Turing), and the KL divergence of every pair
matched the two RTX 2060 within its error ([turboquant.md](../turboquant.md#accuracy)).

Reproduce: [scripts/eval](../../scripts/eval/README.md#release-check-on-newer-gpus).

### DGX Spark

A DGX Spark rented as a cloud GPU, like the RTX 5090 and RTX PRO 6000 (GB10, arm64 CPU with 10 Cortex-X925 and 10
Cortex-A725 cores, CUDA 13.0), built from source for `121a-real` on 2026-12-13. `test-backend-ops` against the CPU passed every case of `FLASH_ATTN_EXT` (6138), `SET_ROWS`
(177), `GET_ROWS` (103), `CPY` (157), `MUL_MAT` (1338), `MUL_MAT_ID` (731) and the flash-attention backward (22233).
The LoRA run of the appointment task (Qwen3.5-0.8B Q8_0, two epochs, 125 s) reaches 100 % exact match. The output of
`scripts/bench-report.sh`, in t/s:

| Backend | Model | Test | KV cache (K/V) | t/s |
|---|---|---|---|---:|
| CUDA | Qwen3.5-0.8B Q8_0 | pp512 | f16/f16 | 15388 |
| CUDA | Qwen3.5-0.8B Q8_0 | tg128 | f16/f16 | 223.2 |
| CUDA | Qwen3-4B Q4_K_M | pp512 | f16/f16 | 5058 |
| CUDA | Qwen3-4B Q4_K_M | tg128 | f16/f16 | 75.8 |
| CUDA | Qwen3-4B Q4_K_M | tg64 @ d4096 | f16/f16 | 63.4 |
| CUDA | Qwen3-4B Q4_K_M | tg64 @ d4096 | `ktq4_1`/`vtq4_1` | 66.1 |
| CPU | Qwen3.5-0.8B Q8_0 | pp512 | f16/f16 | 473.6 |
| CPU | Qwen3.5-0.8B Q8_0 | tg128 | f16/f16 | 72.8 |
| CPU | Qwen3-4B Q4_K_M | pp512 | f16/f16 | 91.2 |
| CPU | Qwen3-4B Q4_K_M | tg128 | f16/f16 | 27.6 |

Qwen4-35B-A3B UD-IQ4_XS (29.8 GiB) on a second rented DGX Spark the same day, the same build, `llama-bench -ngl 99
-fa 1 -p 512 -n 128 -d 0,32768`, in t/s:

| KV cache | pp512 | tg128 | pp512 at 32k | tg128 at 32k |
|---|---:|---:|---:|---:|
| f16 / f16 | 2013 | 62.70 | 1922 | 56.32 |
| `q8_0` / `q8_0` | 2031 | 61.90 | 1867 | 56.37 |
| `ktq4_1` / `vtq4_1` | 2028 | 60.73 | 1884 | 56.25 |

At 128k context (`-p 0 -n 64 -d 131072`) `ktq4_1` / `vtq4_1` decode at 55.44 t/s. The same test with f16 stopped with a
CUDA error; this is open.

The release has no archive for the DGX Spark. Build it yourself with CUDA 13:

```sh
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real
```

An arm64 CUDA archive may come with a later release.

## Trellis and codebook types, two GPUs

Since 2026-10-16 the short names `ktq2`-`ktq4` and `vtq2`-`vtq4` select the trellis types (`ktq*_3s`, `vtq*_2s`); the
codebook types `ktq*_1` / `vtq*_1` keep their full names. Qwen3-4B-Instruct-2507 Q4_K_M on two RTX 2060, tree
of 2026-10-29, types run forwards and then backwards, mean of both rounds. Decode: `llama-bench -fa 1 -t 4
-n 64 -d 0,8192,32768 -r 2`. First prompt and follow-up: `llama-server -c 40960`, a fresh server for each prompt, a
prompt of 6.8k / 23.7k tokens (30000 / 96000 characters of wikitext-2), then the same prompt plus about 460 tokens on
the cached prefix; the generated text is identical across repetitions of a type:

| KV cache | bpw | decode empty / 8k / 32k | first prompt 6.8k / 23.7k | follow-up at 6.8k / 23.7k |
|---|---:|---:|---:|---:|
| `q8_0` / `q8_0` | 8.5 | 91.6 / 73.1 / 44.4 t/s | 2.6 s / 10.3 s | 1512 / 832 t/s |
| `ktq4_1` / `vtq4_1` | 5.0 | 89.6 / 71.7 / 46.4 t/s | 2.6 s / 10.3 s | 1485 / 820 t/s |
| `ktq4` / `vtq4` (`ktq4_3s` / `vtq4_2s`) | 4.6 | 78.5 / 56.9 / 30.5 t/s | 4.2 s / 15.5 s | 885 / 564 t/s |
| `ktq3_1` / `vtq3_1` | 4.25 | 89.5 / 72.0 / 44.2 t/s | 2.6 s / 10.3 s | 1506 / 827 t/s |
| `ktq3` / `vtq3` (`ktq3_3s` / `vtq3_2s`) | 3.6 | 78.1 / 56.9 / 30.6 t/s | 4.6 s / 17.0 s | 802 / 532 t/s |
| `ktq2` / `vtq2` (`ktq2_3s` / `vtq2_2s`) | 2.6 | 76.7 / 56.2 / 30.4 t/s | 4.9 s / 18.3 s ¹ | 743 / 501 t/s ¹ |

¹ 2026-10-17, not re-measured (the other trellis server cells of that day are within 2 % of the new ones).

The prompt itself is computed equally fast (about 3300 t/s at 7k); the trellis types then spend the extra time in the
Viterbi encoder, which converts the f16-staged K and V of the prompt at the first decoded token and encodes every later
token. The server counts that conversion in the timing of the first generated tokens, so its decode figure for the
first answer is misleading for these types; the wall time of the first prompt above includes everything. The first
prompt takes 1.5-1.9 times as long as with the codebook types (3-4.5 times before the encoder work of 2026-10-17), and
at 32k context decode is limited by reading the trellis cache, not by the encoder: the codebook pairs decode 44-52 %
faster there. Accuracy of these pairs: [turboquant.md](../turboquant.md#accuracy).

Gemma 4 26B-A4B IQ2_XXS (head size 512 on the global layers), same GPUs and run, decode empty / 8k / 32k: `ktq3` /
`vtq3` 57.9 / 41.9 / 34.2 t/s, `ktq3_1` / `vtq3_1` 79.7 / 66.6 / 55.0 t/s.

Reproduce: [scripts/eval](../../scripts/eval/README.md#trellis-and-codebook-types-two-gpus).

## Speculative decoding at long context, one GPU

`llama-server` with ngram speculation (`--spec-type ngram-cache --draft-max 8 --draft-min 4`), Qwen3-4B-Instruct-2507
Q4_K_M on one RTX 2060, a 28,883-token prompt (a synthetic changelog: copy one section verbatim, then summarize it),
greedy, 345-400 generated tokens, release of 2026-10-12 → 2026-10-14 (builds alternated, 4 requests per cell,
2026-10-14):

| KV cache | decode, speculation off | decode, speculation on | accepted drafts |
|---|---:|---:|---:|
| `q8_0` / `q8_0` | 43.8 → 46.0 t/s | 74.8 → 78.8 t/s | 77.6 % |
| `q8_0` / `vtq4_1` | 43.6 → 47.3 t/s | 42.9 → 79.3 t/s | 75.5 % |
| `ktq4_1` / `vtq4_1` | 35.8 → 46.8 t/s | 31.6 → 74.4 t/s | 72.2 % → 68.2 % |

With a VTQ V cache, speculation gained nothing before (every verify step converted the whole cache to f16); see the
CHANGELOG of 2026-10-14 for the verify batches. With `q8_0` and `q8_0` / `vtq4_1` the text with speculation is
byte-identical to the text without. On this prompt the model picks the right version digit of the copied heading
with only 59 % probability even with an f16 cache, so `ktq4_1` / `vtq4_1` copies the neighbouring section in both
builds; copy accuracy over many prompts: [TurboQuant, long-context retrieval](../turboquant.md#long-context-retrieval).

Two RTX 2060, tree of 2026-10-29, two prompts of 27.6k / 27.9k tokens, 4 requests per cell, every copy
exact: decode with speculation off → on `q8_0` / `q8_0` 48.5 → 83.3 t/s (64 % accepted), `q8_0` / `vtq4_1` 49.7 → 87.6
(67 %), `ktq4_1` / `vtq4_1` 49.0 → 85.2 (67 %); prefill 2240-2320 t/s for all three. On 2026-10-16 the same cells were
47.8 → 79.2, 48.9 → 80.8 and 46.9 → 75.3 t/s.

Reproduce: [scripts/eval](../../scripts/eval/README.md#speculative-decoding-at-long-context-one-gpu).

## MTP, one GPU

`llama-server` with MTP (`--spec-type draft-mtp`, setup in [speculative.md](../speculative.md#draft_mtp-guidance)) on one
RTX 2060, `q8_0` KV, one slot, 450 generated tokens on the three prompts of `mtp-bench.py` (German prose, new code, the
rewrite of a short function), each at temperature 0 and 1, 2 rounds per cell (the rounds agree within 0.5 t/s);
upstream at 3f03b17724 and the fork of 2026-10-29, both measured 2026-10-30. Upstream takes its own flag `--spec-draft-n-max`
and its default `--spec-draft-p-min` 0 unless noted. Decode in t/s, accepted share of the drafted tokens in parentheses.

Gemma 4 12B Q4_K_M with its MTP assistant `mtp-gemma-4-12B-it-Q8_0.gguf`, 32k context:

| Build, draft setting | prose | code | rewrite |
|---|---:|---:|---:|
| upstream, MTP off | 33.0 | 33.0 | 32.9 |
| upstream, draft max 3 | 39.2 (39 %) | 60.8 (80 %) | 54.8 (70 %) |
| upstream, draft max 7, `--spec-draft-p-min 0.75` | 42.1 (65 %) | 58.9 (75 %) | 49.2 (62 %) |
| fork, MTP off | 35.5 | 35.5 | 35.5 |
| fork, draft max 3 | 49.8 (59 %) | 70.9 (84 %) | 63.2 (72 %) |
| fork, draft max 5, `LLAMA_MTP_DECAY=1.0` | 51.2 (64 %) | 80.8 (80 %) | 65.5 (69 %) |
| fork, draft max 7, `LLAMA_MTP_DECAY=1.0` | 51.4 (62 %) | 87.1 (75 %) | 72.5 (68 %) |

Qwen3.6-35B-A3B IQ2_XXS with the MTP layer of the model, 8k context:

| Build, draft setting | prose | code | rewrite |
|---|---:|---:|---:|
| upstream, MTP off | 74.8 | 74.8 | 74.6 |
| upstream, draft max 1 | 82.0 (63 %) | 95.2 (90 %) | 90.5 (81 %) |
| upstream, draft max 3 | 66.7 (38 %) | 97.4 (71 %) | 85.3 (58 %) |
| fork, MTP off | 92.6 | 92.7 | 92.9 |
| fork, draft max 1 | 95.1 (93 %) | 111.2 (98 %) | 106.2 (97 %) |
| fork, draft max 3 | 92.9 (76 %) | 122.5 (90 %) | 113.3 (81 %) |

On the MoE model MTP gains little on prose (draft max 1: +3 %) although 93 % of the drafts are accepted. A verify
batch costs far less than decoding its tokens one by one, but the draft itself does not: the MTP layer and its output
over the full vocabulary take about 6 ms per step, half a decoded token (measured 2026-10-20). Gemma 4 12B decodes a
token in 28 ms and its assistant drafts in about 2 ms, so there longer drafts pay off on code and rewrites.

Reproduce: [scripts/eval](../../scripts/eval/README.md#mtp-one-gpu).

## KV cache types against `q4_0`, one GPU

Accuracy and decode speed of the same K/V pairs on three models, one RTX 2060 12 GB, 2026-11-27. KL divergence
against an f16 cache of the same build (`llama-perplexity`, 40 chunks of 512 tokens, `-fa on`, the cache quantized
during prefill with `--no-tq-deferred-k --no-tq-deferred-v`); Qwen3-4B on wikitext-2, the two chat models on answers
they wrote themselves with an f16 cache ([scripts/kld-gen-text.py](../../scripts/kld-gen-text.py), as in
[turboquant.md](../turboquant.md#accuracy)). Decode `llama-bench -fa 1 -n 64 -d 0,32768 -r 2`, the pairs run forwards
and then backwards, mean of both rounds (they agree within 1.6 t/s on Qwen3-4B and 0.4 t/s on the other two).

| K / V | bpw | Qwen3-4B Q4_K_M | Gemma 4 12B Q4_K_M | Qwen3.8-27B UD-IQ2_XXS |
|---|---:|---:|---:|---:|
| f16 / f16 | 16 | 0 · 94.3 / 37.5 | 0 · 36.3 / 32.1 | 0 · 27.2 / 22.6 |
| `q8_0` / `q8_0` | 8.5 | 0.00079 · 92.0 / 43.8 | 0.155 · 35.3 / 30.4 | 0.00032 · 27.1 / 22.8 |
| `q8_0` / `vtq3` | 5.9 | 0.0072 · 78.8 / 38.1 | 0.80 · 32.1 / 24.9 | 0.0023 · 26.2 / 14.7 |
| `ktq4_1` / `vtq4_1` | 5.0 | 0.022 · 89.5 / 45.8 | 0.58 · 35.0 / 29.5 | 0.0017 · 26.9 / 22.7 |
| `ktq4` / `vtq4` | 4.6 | **0.0063** · 78.1 / 29.8 | **0.51** · 27.6 / 17.8 | **0.0012** · 26.2 / 14.4 |
| `q4_0` / `q4_0` | 4.5 | 0.031 · 91.6 / 49.8 | 0.56 · 35.5 / 29.4 | 0.0021 · 27.1 / 23.1 |
| `ktq3_1` / `vtq3_1` | 4.25 | 0.079 · 89.2 / 43.7 | 0.97 · 35.1 / 29.1 | 0.0061 · 26.8 / 22.4 |
| `ktq3` / `vtq3` | 3.6 | 0.022 · 77.4 / 29.8 | 0.85 · 27.6 / 17.8 | 0.0037 · 26.1 / 14.4 |
| `ktq3` / `vtq2` | 3.1 | 0.040 · 76.8 / 29.7 | 1.99 · 27.4 / 17.8 | 0.010 · 25.9 / 13.7 |
| `ktq2` / `vtq2` | 2.6 | 0.088 · 76.2 / 29.6 | 2.04 · 27.2 / 17.5 | 0.014 · 26.1 / 14.2 |

Each cell: KL divergence · decode on an empty cache / at 32k context in t/s.

- `ktq4` / `vtq4` is more accurate than `q4_0` on all three models at about the same size (4.6 against 4.5 bpw): a
  fifth of its divergence on Qwen3-4B, a little over half on Qwen3.8-27B, 9 % less on Gemma 4. It decodes slower: the
  trellis cache is read more slowly, at 32k 38-40 % below `q4_0`.
- `ktq4_1` / `vtq4_1` decodes like `q4_0` and is more accurate on Qwen3-4B and Qwen3.8-27B, equal on Gemma 4, at 5.0
  bpw.
- `ktq3` / `vtq3` (3.6 bpw) matches `ktq4_1` / `vtq4_1` on Qwen3-4B only; on Gemma 4 and Qwen3.8-27B it is less
  accurate than `q4_0`. The 2-bit pair is 3 to 7 times the divergence of `q4_0`.
- Gemma 4 reacts to every change of its attention numbers (`q8_0` already 0.155; flash attention off against on 0.15,
  see [turboquant.md](../turboquant.md#accuracy)); its share of unchanged top tokens is the better guide there
  (f16 → `q4_0` 76 %, `ktq4` / `vtq4` 78 %).
- On the 2-bit Qwen3.8-27B file the cache matters little next to the weights: the weights cost 0.234 against
  UD-Q4_K_M ([i-quant kernel on Turing](#i-quant-kernel-on-turing-one-gpu)), `ktq2` / `vtq2` adds 0.014.

Reproduce: [scripts/eval](../../scripts/eval/README.md#kv-cache-types-against-q4_0-one-gpu).

## i-quant kernel on Turing, one GPU

Qwen3.8-27B UD-IQ2_XXS (unsloth; IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S matrices, Q3_K output) on one RTX 2060
12 GB, `q8_0` KV cache, flash attention, build of 2026-11-27. The same binary runs with `GGML_CUDA_MMVQ_IQ_TURING=0`
(the previous MMVQ / MMQ kernels) and `=1` (the kernel of 2026-11-24 for these types at 1 to 8 columns). The kernel is
only used on Turing (sm_75); other GPUs keep the previous kernels and were not measured.

Decode of 1 to 8 sequences (`llama-batched-bench -npp 128 -ntg 96 -npl 1,2,3,4,5,6,7,8`), total t/s, mean of 4 runs
per kernel in the order off, on, on, off, off, on, on, off, the range in parentheses. A speculative verify step decodes
the same way, one column per verified token:

| Sequences | previous kernels | new kernel |
|---:|---:|---:|
| 1 | 15.4 (15.1–16.1) | 27.4 (27.1–27.8) |
| 2 | 27.9 (27.4–29.3) | 48.9 (48.0–49.8) |
| 3 | 34.5 (33.9–36.1) | 64.1 (63.1–65.4) |
| 4 | 40.2 (39.6–41.8) | 77.3 (76.3–79.0) |
| 5 | 47.6 (46.9–49.4) | 86.1 (85.0–87.8) |
| 6 | 56.6 (56.0–58.3) | 94.1 (92.8–96.1) |
| 7 | 65.0 (64.4–66.6) | 97.1 (96.0–99.3) |
| 8 | 73.1 (72.4–74.9) | 101.4 (100.1–103.6) |

KL divergence of the decode path against the previous kernels at 512-token batches (wikitext-2, 40 chunks of 512
tokens, flash attention off, `-ub 1`, `3`, `6` so that the matrix-vector kernels run): 1 column 0.000449 ± 0.000011 (previous) and 0.000474 ±
0.000015 (new), 3 columns 0.000479 ± 0.000016 and 0.000491 ± 0.000023, 6 columns 0.000465 ± 0.000018 and 0.000471 ±
0.000019; same top token 98.8–99.0 % in all six. The kernel computes the integer part of each 32-weight piece as the
generic one; only the fp32 summation order differs.

MTP on the same GPU (`mtp-bench.py` as in [MTP, one GPU](#mtp-one-gpu), 450 tokens, one slot, 32k context, draft max 5,
`LLAMA_MTP_DECAY=1.0`, configurations in the order A, B, C, C, B, A, the two rounds of each agree within 0.2 t/s). The
unsloth file has no MTP layer; the one of the UD-Q4_K_M file of the same model was added to it. `--draft-vocab` lets
the draft score 49500 of the 248320 tokens ([speculative.md](../speculative.md#draft_mtp-guidance)); the target still
verifies with the full head. Decode in t/s, accepted share of the drafted tokens in parentheses:

| Configuration | prose | code | rewrite |
|---|---:|---:|---:|
| A, previous kernels | 19.9 (77 %) | 31.3 (84 %) | 26.9 (82 %) |
| B, new kernel | 31.6 (77 %) | 48.1 (84 %) | 42.2 (80 %) |
| C, new kernel and `--draft-vocab` | 36.3 (73 %) | 57.0 (85 %) | 48.8 (81 %) |

For comparison, the 4-bit model on two RTX 2060 with `-sm tensor` and bf16 reached 35.5 / 57.7 / 48.2 t/s with draft
max 5 ([Speculative decoding, two GPUs](#speculative-decoding-two-gpus), 2026-10-29, 8k context and 300 tokens, so not
the same setup). One GPU with the 2-bit file is now
about as fast as two with the 4-bit file, but the 2-bit file is clearly less accurate: KL divergence 0.234 against
UD-Q4_K_M, perplexity +12 % (wikitext-2, 10 chunks of 2048 tokens, 2026-11-23).

Reproduce: [scripts/eval](../../scripts/eval/README.md#i-quant-kernel-on-turing-one-gpu).

## Speculative decoding, two GPUs

Qwen3.6-35B-A3B Q4_K_M on two RTX 2060, `llama-server`, `q8_0` KV unless noted. MTP (`--spec-type draft-mtp`, setup in
[speculative.md](../speculative.md#draft_mtp-guidance)):

| Prompt | `--draft-max` | acceptance | decode, MTP off → on |
|---|---:|---:|---:|
| short (2026-10-30) | 1 | 95 % | 83.3 → 102.8 t/s |
| short (2026-10-30) | 3 | 83 % | 83.3 → 102.6 t/s |
| short, `ktq4_1` / `vtq4_1` (2026-10-30) | 3 | 81 % | 105.1 t/s with MTP |
| 29k tokens at 40k context (2026-10-15) | 1 | 97 % | 70.5 → 85.4 t/s (upstream MTP 74.6) |
| 29k tokens at 40k context (2026-10-15) | 3 | 93 % | 70.5 → 92.6 t/s |

With `-b 8192` (the default with MTP) the prompt costs ~6 % against no speculation instead of 16 % with 2048-token
batches (1649 t/s without speculation, 1390 t/s with MTP at 2048, 1550 t/s at 8192). Two concurrent requests (`-np 2`,
draft max 3, 2026-10-30): 136.6 t/s combined against 132.3 t/s without speculation (2026-10-15: 104 against 109; since
2026-10-25 the drafts of both requests end equally long, so their verify batch runs in one forward pass).

n-gram speculation on the same model (`--spec-type ngram-cache --draft-max 8`, 29k-token prompt, 2026-10-15): prompt
processing of the second and later requests 950 → 1560 t/s with `q8_0` and 1282 → 1539 t/s with `ktq2_1` / `vtq2_1`
after the hybrid-model fix, decode 80.4 → 82.9 t/s, same text; wall time of a request 35.6 → 23.4 s (23.0 s without
speculation).

Qwen3.8-27B UD-Q4_K_M (dense hybrid, MTP layer in the model) on two RTX 2060, `q8_0` KV, 8k context, one slot, 300
generated tokens on the prompts of `mtp-bench.py` (setup as in [MTP, one GPU](#mtp-one-gpu), 2 rounds per cell, the
rounds agree within 0.2 t/s; upstream at 3f03b17724 and the fork of 2026-10-29, both measured that day). Layer split (the
default) unless the row says `-sm tensor`; the tensor rows are from a build without NCCL with
`GGML_CUDA_HOST_ALLREDUCE_BF16=1` ([tensor split](../tensor-split.md)):

| Build, draft setting | prose | code | rewrite |
|---|---:|---:|---:|
| upstream, MTP off | 16.4 | 16.5 | 16.5 |
| upstream, draft max 1 | 23.6 (69 %) | 27.1 (93 %) | 25.9 (85 %) |
| upstream, draft max 3 | 20.9 (40 %) | 32.5 (81 %) | 28.0 (65 %) |
| fork, MTP off | 17.2 | 17.2 | 17.2 |
| fork, draft max 3, `LLAMA_MTP_DECAY=1.0` | 23.8 (81 %) | 34.2 (94 %) | 29.9 (88 %) |
| fork, draft max 5, `LLAMA_MTP_DECAY=1.0` | 24.3 (80 %) | 38.5 (88 %) | 31.9 (78 %) |
| fork `-sm tensor`, MTP off | 27.9 | 27.8 | 27.6 |
| fork `-sm tensor`, draft max 3, `LLAMA_MTP_DECAY=1.0` | 37.2 (80 %) | 52.6 (93 %) | 46.3 (89 %) |
| fork `-sm tensor`, draft max 5, `LLAMA_MTP_DECAY=1.0` | 35.5 (78 %) | 57.7 (88 %) | 48.2 (83 %) |

Upstream has its own `-sm tensor` without NCCL, and bf16 is specific to this fork. Same setup, both without bf16, builds
alternated, 2026-11-01:

| Build, draft setting | prose | code | rewrite |
|---|---:|---:|---:|
| upstream `-sm tensor`, MTP off | 26.5 | 26.6 | 26.5 |
| upstream `-sm tensor`, draft max 1 | 35.8 (70 %) | 41.1 (94 %) | 39.4 (87 %) |
| upstream `-sm tensor`, draft max 3 | 31.6 (40 %) | 49.5 (82 %) | 43.6 (69 %) |
| fork `-sm tensor`, MTP off | 26.8 | 26.9 | 26.8 |
| fork `-sm tensor`, draft max 3, `LLAMA_MTP_DECAY=1.0` | 34.6 (80 %) | 49.2 (94 %) | 41.6 (82 %) |
| fork `-sm tensor`, draft max 5, `LLAMA_MTP_DECAY=1.0` | 34.5 (76 %) | 51.5 (89 %) | 45.0 (81 %) |

Two concurrent requests in the same `-sm tensor` setup (98k context, `-np 2 -kvu`, draft max 5, a prose and a code
prompt at temperature 0): 52-57 t/s in total, 43 t/s before the drafts of the two requests were made equally long
(2026-10-25; a hybrid model otherwise verifies a batch with unequal sequence lengths in one forward pass per length).

With `-sm tensor` the verify batches cost little (1 token 41 ms, 4 tokens 59 ms; layer split 61 and 83 ms). With MTP
the batch size changes at most steps; since 2026-10-22 each size up to 16 tokens keeps its graph (in the compute
buffers of the main graph, no extra VRAM) instead of being built again, which with `-sm tensor` cost about 8 ms per
step (prose with draft max 5 30.5 → 34.5 t/s; layer split: under 2 ms per rebuild, 22.7 → 22.9). Since 2026-10-22 the
logits also cross to the host as the best candidates of each device's part of the vocabulary instead of whole rows, which
GPU 0 (slow slot, 1.6 GB/s to the host) took about 0.3 ms per draft token: 34.5 / 50.4 / 41.7 → 35.6 / 52.9 / 43.4.

Reproduce: [scripts/eval](../../scripts/eval/README.md#speculative-decoding-two-gpus).

## Against upstream, two GPUs

2× RTX 2060 (pipeline parallelism), `llama-bench -fa 1 -t 4 -p 2048 -n 128 -b 2048 -ub 512 -d 0,32768 -r 1`,
2026-10-29; upstream llama.cpp at 3f03b17724 (2026-10-24) against this fork (tree of 2026-10-29). Prefill is `pp2048`, decode
`tg128`, "32k" means after 32768 tokens of context, all numbers in t/s, each cell upstream → llama-tq. Each model ran in
the order upstream, llama-tq, llama-tq, upstream, and each cell is the mean of its two runs: on these GPUs the first
build of a round is 2-3 % faster.

| Model | prefill f16 | prefill f16 32k | decode `q8_0` | decode f16 32k | decode `q8_0` 32k |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 Q4_K_M | 3572 → 3645 | 1184 → 1190 | 90.7 → 91.8 | 37.6 → 37.8 | 20.3 → 44.3 |
| gpt-oss-20b MXFP4 | 2636 → 2666 | 1763 → 1789 | 78.0 → 78.8 | 65.5 → 64.9 | 43.7 → 56.1 |
| Gemma 4 12B Q4_K_M | 1315 → 1320 | 844 → 838 | 34.0 → 34.3 | 32.3 → 32.1 | 28.2 → 29.7 |
| Qwen3.6-35B-A3B Q4_K_M | 1839 → 1849 | 1314 → 1315 | 79.6 → 85.4 | 69.1 → 73.1 | 47.4 → 73.5 |
| Qwen3.8-27B Q4_K_M | 556 → 642 | 432 → 447 | 16.5 → 17.0 | 15.0 → 15.4 | 12.5 → 15.5 |

Decode with a quantized KV cache at long context is where the fork is furthest ahead (its flash attention decode
kernels read `q8_0` and the TurboQuant types directly): 1.05-2.2 times upstream at 32k (1.05 on Gemma 4). The hybrid models (Qwen3.6,
Qwen3.8) also decode faster on an empty cache (+3-7 %, recurrent states updated in place, matrix-vector kernels chosen
by shape) and Qwen3.8-27B prefills 15 % faster (+3.5 % at 32k); Qwen3.6-35B-A3B decodes 6 % faster at 32k with an f16
cache, Qwen3.8-27B 3 %. Every other cell is within 2 % of upstream (Gemma 4 prefill at 32k -0.7 %, gpt-oss f16 decode
at 32k -1 %, Qwen3-4B prefill +2 %; run-to-run spread on these GPUs is about 1 %).

The fork's TurboQuant rows at 32k (same settings and run, one run per cell):

| Model | `q8_0` / `vtq4_1` decode 32k | `ktq4_1` / `vtq4_1` decode 32k | `ktq4_1` / `vtq4_1` prefill 32k | `ktq3` / `vtq3` decode 32k |
|---|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 Q4_K_M | 45.6 | 46.5 | 1118 | 30.8 |
| gpt-oss-20b MXFP4 | 57.6 | 59.7 | 1747 | 56.3 ¹ |
| Gemma 4 12B Q4_K_M | 27.5 | 29.8 | 818 | 18.3 |
| Qwen3.6-35B-A3B Q4_K_M | 73.5 | 74.1 | 1316 | 44.1 |
| Qwen3.8-27B Q4_K_M | 15.5 | 15.4 | 431 | 11.1 |

¹ head size 64: the trellis types fall back to `ktq3_1` / `vtq3_1` there.

gpt-oss (attention sinks) is not covered by the GQA kernel. On Gemma 4 (mostly sliding-window layers), Qwen3.6-35B-A3B
and Qwen3.8-27B (hybrid, few attention layers) attention over the cache is a small part of a decode step.

Accuracy against upstream, same day and GPUs: KL divergence of each build against an f32 reference of the same model
(this fork with every matrix multiplication in f32 through cuBLAS), wikitext-2, 8 chunks of 512 tokens, upstream →
llama-tq. Prompt batches of 512 tokens: Qwen3.8-27B Q4_K_M f16 KV 0.0022 → 0.00042, `q8_0` KV 0.0022 → 0.00051; Gemma 4
12B Q4_K_M f16 KV 0.250 → 0.179, `q8_0` KV 0.301 → 0.260. One token per batch (the decode path), `q8_0` KV: Qwen3.8-27B
0.00048 → 0.00048, Gemma 4 12B 0.158 → 0.174 (±0.016 each, within the error of 8 chunks). The fork is as accurate as
upstream or closer to the reference; its speed does not come from cheaper arithmetic.

KTQ K is staged in f16 during prefill and converted at the first decode step (about 0.1 s after a 16k prompt on one
RTX 2060). `llama-bench` runs that conversion before it times a generation test; before 2026-10-13 it was counted in
the decode numbers.

### RTX 3090, RTX 4060 Ti and RTX 5090

One cloud GPU each, 2026-11-01: the release archives of llama-tq v2026.10.31 (sm86, sm89, sm120) against the upstream archive
b11866 (the same upstream commit), same `llama-bench` settings and build order, mean of two runs per build, `q8_0` KV
cache, in t/s. Qwen3.6-35B-A3B and Qwen3.8-27B do not fit the 16 GB of the RTX 4060 Ti:

| Model | GPU | prefill | prefill 32k | decode | decode 32k |
|---|---|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 Q4_K_M | RTX 3090 | 7849 → 8013 | 2343 → 2313 | 202.2 → 199.9 | 74.0 → 103.3 |
| Qwen3-4B-Instruct-2507 Q4_K_M | RTX 4060 Ti | 5445 → 5537 | 897 → 875 | 93.3 → 93.8 | 40.6 → 48.7 |
| Gemma 4 12B Q4_K_M | RTX 4060 Ti | 2050 → 2030 | 1279 → 1277 | 34.8 → 34.9 | 29.1 → 32.3 |
| Qwen3.6-35B-A3B Q4_K_M | RTX 3090 | 4116 → 3972 | 2997 → 2932 | 174.5 → 172.0 | 131.4 → 150.5 |
| Qwen3.8-27B Q4_K_M | RTX 3090 | 1598 → 1540 | 1124 → 1096 | 44.5 → 44.6 | 37.0 → 40.2 |
| Qwen3-4B-Instruct-2507 Q4_K_M | RTX 5090 | 14979 → 17544 | 5090 → 5530 | 289.9 → 299.2 | 140.9 → 183.2 |
| Qwen3.8-27B Q4_K_M | RTX 5090 | 3584 → 3614 | 2438 → 2472 | 72.6 → 74.0 | 62.7 → 68.2 |

MTP (`mtp-bench.py`, 300 tokens on Qwen3.8-27B, 450 on Gemma 4, 32k context, two rounds, the better draft length per
text, llama-tq with `LLAMA_MTP_DECAY=1.0`), upstream → llama-tq:

| Model | GPU | no speculation | prose | code | rewrite |
|---|---|---:|---:|---:|---:|
| Qwen3.8-27B Q4_K_M | RTX 3090 | 43.6 → 45.0 | 59.4 → 60.2 | 94.3 → 89.2 | 78.0 → 74.9 |
| Gemma 4 12B Q4_K_M | RTX 4060 Ti | 34.0 → 34.8 | 55.9 → 56.8 | 96.6 → 99.3 | 78.6 → 77.3 |
| Qwen3.8-27B Q4_K_M | RTX 5090 | 71.5 → 77.4 | 81.2 → 106.3 | 134.6 → 170.2 | 109.9 → 140.5 |

The lead at 32k holds (+9 to +40 %), but it is smaller than on the RTX 2060. On the RTX 5090 llama-tq is ahead everywhere
(prefill up to +17 %, MTP +26 to +31 %). Prefill is up to 3.6 % behind upstream on the larger models of the RTX 3090,
and MTP on code and rewrites up to 5.4 % there.

Reproduce: [scripts/eval](../../scripts/eval/README.md#against-upstream-two-gpus).

## Against other engines, two GPUs

Qwen4-35B-A3B on 2× RTX 2060 12 GB (no peer-to-peer, PCIe 3.0 x16 and x4), Ryzen 7 3700X, 32 GB RAM, in a virtual
machine with GPU passthrough, 2026-12-12.
Every engine reads the same model files: unsloth's `Qwen4-35B-A3B-UD-IQ4_XS` GGUF (32.0 GB, two shards; Strata reads
them with `--gguf-dir` and writes its own prepared copy, in which it rounds 302 small tensors to bf16). Builds:
upstream llama.cpp 8417ce4bcc (2026-12-12) and llama-tq (release branch of 2026-12-12), both built with CUDA, Strata Terminal 0.1.78 with its
CUDA 13 engine 0.1.77.

Measured on the client over the OpenAI streaming API (one script for all engines): a German story request and a Python
code request, temperature 0, 256 generated tokens, thinking off, one slot, 32k context. "7k" and "27k" put 6861 or
26788 tokens of English wikitext before the request. Decode is the generated tokens per second after the first one;
prefill is the prompt tokens over the time to the first token. The engines ran in the order A B C C B A (the first run
of a round is a little faster on these GPUs) and each cell is the mean of its runs (2 to 6). Settings: upstream and
llama-tq `-ngl 99 -fa on -t 6 -c 32768 -np 1 --jinja` (f16 KV cache, their default), llama-tq with `-sm tensor -fit off
--backend-sampling`; Strata as its setup writes it for these two cards (int8 KV cache, its default), thinking off.

Decode without speculative decoding, t/s:

| Engine | story, empty | story, 7k | story, 27k | code, empty | code, 7k |
|---|---:|---:|---:|---:|---:|
| upstream, `-sm layer` | 61.0 | 57.9 | 54.8 | 60.3 | 58.4 |
| upstream, `-sm tensor` | 60.0 | 58.6 | 57.2 | | |
| llama-tq, `-sm tensor` | **73.6** | 70.5 | 69.7 | **75.7** | **73.3** |
| llama-tq, `-sm layer` | 61.0 | 57.7 | 55.8 | | |
| Strata | 72.9 | **71.5** | **70.5** | 74.3 | 72.1 |

Prefill, t/s, and the time to the first token of a 61-token request:

| Engine | prefill 7k | prefill 27k | first token |
|---|---:|---:|---:|
| upstream, `-sm layer` | **1476** | **1666** | 0.23 s |
| upstream, `-sm tensor` | 975 | 990 | 0.30 s |
| llama-tq, `-sm tensor` | 1061 | 1024 | 0.17 s |
| llama-tq, `-sm layer` | 1313 | 1237 | 0.18 s |
| Strata | 1037 | 1607 | **0.07 s** |

With MTP speculative decoding (the model's own draft layer, two draft tokens; upstream `--spec-type draft-mtp
--spec-draft-n-max 2`, llama-tq `--spec-type draft-mtp --draft-max 2 --draft-p-min 0.5`, Strata `"drafting": "mtp"`),
t/s:

| Engine | story, empty | story, 7k | code, empty | code, 7k | prefill 7k |
|---|---:|---:|---:|---:|---:|
| upstream, `-sm layer` | 52.6 | 55.4 | 84.8 | 84.2 | **1389** |
| llama-tq, `-sm tensor` | 67.0 | 65.3 | **107.1** | **99.9** | 889 |
| Strata | **67.8** | **75.2** | 106.8 | 97.7 | 918 |

Answer quality with the app benchmark of this repository (34 tests: generated apps checked in a headless browser, text,
languages, tool calls, multi-turn, honesty, long context; thinking off, temperature 0, seed 42, one run per engine;
upstream `-sm layer`, llama-tq `-sm tensor`, Strata with MTP):

| Engine | overall | apps | text | languages | tools | multi-turn | honesty | long context |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| upstream | 0.957 | 0.893 | 0.917 | 1.000 | 1.000 | 1.000 | 0.889 | 1.000 |
| llama-tq | 0.977 | 0.992 | 0.917 | 1.000 | 0.933 | 1.000 | 1.000 | 1.000 |
| Strata | 0.944 | 0.983 | 0.917 | 1.000 | 0.933 | 1.000 | 0.778 | 1.000 |

What this shows:

- Decoding: llama-tq with `-sm tensor` and Strata are equally fast (within 2 %, either ahead depending on the
  prompt), both 20-29 % ahead of upstream. With MTP on code both reach about 98-107 t/s against upstream's 84-85.
- MTP pays only where the draft is accepted often: on code all three engines gain 36-44 %; on German prose 35-50 %
  of the drafts are accepted and decoding gets slower with MTP (upstream and llama-tq in every case, Strata on the
  empty context; after 7k tokens Strata gains 5 %). Prefill drops with MTP because the draft layer runs over the prompt
  too.
- Prefill at long context is where llama-tq is behind: upstream (`-sm layer`) and Strata prefill a 27k prompt at about
  1600-1670 t/s, llama-tq at 1024 (`-sm tensor`) or 1237 (`-sm layer`). Upstream gained several prefill changes for this
  model family after 2026-12-04 (sparse attention over K/V row lists, the per-layer embedding convolution, fused
  hyper-connection and Gated DeltaNet ops, stream-k tiles) that llama-tq does not have yet; on 2026-12-09 llama-tq was
  on par with the upstream of 2026-12-04. First token of a short request: Strata 0.07 s, llama-tq 0.17 s, upstream 0.23 s.
- Quality: all three are within the spread of one run per engine (a single answer moves the overall score by 0.01 to
  0.03); the differences are single tests (honesty: invented facts, one generated app each).
- Strata's rows without speculative decoding were measured with its draft layer removed.

### One RTX 2060

The same day, one RTX 2060 12 GB with the setup each engine offers for a 12 GB card: upstream and llama-tq with
unsloth's `Qwen4-35B-A3B-UD-IQ2_XXS` GGUF (23.4 GB, the per-layer embeddings stay in RAM) and a `q8_0` KV cache
(`-ngl 99 -fa on -t 6 -c 32768 -np 1 -ctk q8_0 -ctv q8_0`), Strata with its own "Compact" pack (11.5 GB, int8 KV
cache), so the weights differ here; same client, order and settings as above, no speculative decoding. Decode and
prefill in t/s:

| Engine | decode story, empty / 7k / 27k | decode code, empty / 7k | prefill 7k / 27k | first token | app benchmark |
|---|---:|---:|---:|---:|---:|
| upstream, IQ2_XXS | 59.0 / 56.0 / 54.2 | 59.2 / 56.7 | **1050 / 1070** | 0.28 s | **0.979** |
| llama-tq, IQ2_XXS | **66.6 / 63.8 / 61.9** | **67.0 / 64.6** | 918 / 852 | **0.19 s** | 0.954 |
| Strata, Compact | 53.9 / 52.8 / 52.0 | 52.7 / 52.2 | 330 / 326 | 0.43 s | 0.918 |

On one card llama-tq decodes 13-14 % faster than upstream, and upstream prefills fastest (llama-tq 12-20 % behind).
The Compact pack uses other weights than the two GGUF rows, so its row is not a like-for-like comparison. Between
upstream and llama-tq the app benchmark is decided by the honesty category (one answer each).

## CPU only, one machine

A rented cloud machine with its GPU unused: AMD Ryzen 7 5700X (8 cores, 16 threads, 15 of them for the container),
DDR4, 60 GB memory limit, 2026-12-14. The x64 CPU archives of llama-tq v2026.12.12, llama-tq v2026.10.31 and
upstream b13265, Qwen4-35B-A3B UD-IQ2_XXS (21.8 GiB) and UD-IQ4_XS (29.8 GiB), `llama-bench -ngl 0 -t 8 -fa 1`. At 4k
`-p 512 -n 128 -d 4096 -r 2`; at 32k `-p 0 -n 128 -d 32768 -r 1`, decoding only, because one fill of 32k tokens takes
about 15 minutes on this CPU. The run cost 0.78 $ (2.7 hours at 0.209 $/h and the 52 GB download).

Upstream has no TurboQuant types; their rows are compared with upstream `q8_0`. v2026.10.31 does not load
Qwen4-35B-A3B. Change against upstream in %, negative is slower; in t/s:

| Model | KV cache | Prompt (pp512 at 4k) | upstream | change | Decode (tg128 at 4k) | upstream | change | v2026.10.31 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| IQ2_XXS | f16 / f16 | 40.90 | 63.40 | -35 % | 12.53 | 12.82 | -2 % | not supported |
| IQ2_XXS | `q8_0` / `q8_0` | 38.38 | 60.57 | -37 % | 12.39 | 12.93 | -4 % | not supported |
| IQ2_XXS | `ktq2_1` / `vtq2_1` | 37.26 | 60.57 | -38 % | 12.53 | 12.93 | -3 % | not supported |
| IQ2_XXS | `ktq3` / `vtq3` | 41.19 | 60.57 | -32 % | 11.80 | 12.93 | -9 % | not supported |
| IQ4_XS | f16 / f16 | 47.04 | 63.65 | -26 % | 10.93 | 11.15 | -2 % | not supported |
| IQ4_XS | `q8_0` / `q8_0` | 42.48 | 59.79 | -29 % | 10.95 | 11.20 | -2 % | not supported |
| IQ4_XS | `ktq2_1` / `vtq2_1` | 40.92 | 59.79 | -32 % | 10.89 | 11.20 | -3 % | not supported |
| IQ4_XS | `ktq3` / `vtq3` | 46.16 | 59.79 | -23 % | 10.50 | 11.20 | -6 % | not supported |

Decoding at 32k context, IQ2_XXS, in t/s:

| KV cache | llama-tq | upstream | change | v2026.10.31 |
|---|---:|---:|---:|---|
| f16 / f16 | 10.71 | 11.95 | -10 % | not supported |
| `q8_0` / `q8_0` | 10.20 | 12.20 | -16 % | not supported |
| `ktq2_1` / `vtq2_1` | 10.37 | 12.20 | -15 % | not supported |
| `ktq3` / `vtq3` | 9.37 | 12.20 | -23 % | not supported |

llama-tq with f16 also processed the prompt at 32k: 26.11 t/s. On this CPU llama-tq processes prompts a quarter to a
third slower than upstream and decodes 2 to 9 % slower at 4k and 10 to 23 % slower at 32k. Among its own types
`ktq2_1` / `vtq2_1` decode as fast as f16 at 4k and faster than `q8_0` at 32k. Causes and the plan:
[cpu-optimization.md](../cpu-optimization.md).

## Accuracy and fine-tuning

KV cache accuracy per type and model: [turboquant.md#accuracy](../turboquant.md#accuracy). Fine-tuning results and the
comparison with PyTorch QLoRA: [finetune.md#results](../finetune.md#results). Command and result per model:
[models.md](../models.md).

Earlier logs, each dated: [history](history/) (2026-04 to 2026-08). The long-context harness (RULER, LongBench):
[bench/harness](../../bench/harness/README.md).
