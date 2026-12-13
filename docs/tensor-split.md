# Tensor split without P2P

`-sm tensor` splits every weight matrix across the GPUs, so all GPUs work on each token at the same time (upstream's
default `-sm layer` gives each GPU a range of layers, which then run one after the other). It also runs without peer
access or NCCL, e.g. on two RTX 2060 on a B450 board with x16/x4 slots. Upstream adds up the partial results with its
own fallback there; this fork reduces them through mapped pinned host memory, as bf16.

The host reduction is used in builds without NCCL (the release archives, or a source build where NCCL is not installed
or `-DGGML_CUDA_NCCL=OFF` is set) and, in a build with NCCL, when the GPUs have no peer access. Small sums (decoding)
go through words that carry their own tag, one write and one read across the link; large sums (prompts) through the
copy engines, which keep both directions of a slow link busy. With `-sm tensor` CUDA graphs are on also on GPUs
before Ampere, where every device then launches the many small kernels of all layers. No variable is needed:

```bash
llama-server -m model.gguf -ngl 99 -fa on -sm tensor -fit off -c 65536 -ctk q8_0 -ctv q8_0
```

| Variable | Effect |
| --- | --- |
| `GGML_CUDA_HOST_ALLREDUCE_BF16=0` | sends the partial sums as f32 instead of bf16 (twice the traffic; on Qwen4-35B-A3B the KL divergence to `-sm layer` was 0.0188 with f32 and 0.0196 with bf16, within the noise) |
| `GGML_CUDA_HOST_ALLREDUCE=0` | disables the host reduction (upstream behavior) |
| `GGML_CUDA_ALLREDUCE_HOST=1` or `0` | uses the host reduction or NCCL in a build with NCCL, whatever the peer access |
| `GGML_CUDA_HOST_ALLREDUCE_LL=0` | the flag protocol also for small sums; a number above 1 sets the size of the small sums (default 32768 values, at most 65536) |
| `GGML_CUDA_HOST_ALLREDUCE_CE=0` | the flag protocol also for large sums; a number above 1 sets where large sums start (default 262144 values) |
| `GGML_CUDA_FORCE_GRAPHS=1` or `0` | CUDA graphs on or off whatever the split and the GPU |
| `GGML_CUDA_GRAPH_CACHE=n` | how many CUDA graphs a device keeps (default 256); with `-sm tensor` every part of every batch shape has its graph, the least recently used ones go first |
| `GGML_CUDA_P2P` | enables peer access between the GPUs when set to any value, `0` included; unset (the default) means off, because on boards with x16/x4 slots it routes traffic over the slow link (MoE prompt processing on Qwen3.6-35B-A3B was about 14 % slower) |

Qwen3.8-27B UD-Q4_K_M on two RTX 2060, in t/s; with MTP the better draft length per text and `LLAMA_MTP_DECAY=1.0`
([benchmarks](benchmarks/README.md#speculative-decoding-two-gpus)):

| | prose | code | rewrite |
| --- | ---: | ---: | ---: |
| upstream, `-sm layer` | 16.4 | 16.5 | 16.5 |
| llama-tq, `-sm layer` | 17.2 | 17.2 | 17.2 |
| upstream, `-sm tensor` | 26.5 | 26.6 | 26.5 |
| llama-tq, `-sm tensor` | 26.8 | 26.9 | 26.8 |
| llama-tq, `-sm tensor`, bf16 | **27.9** | **27.8** | **27.6** |
| upstream, `-sm layer`, MTP | 23.6 | 32.5 | 28.0 |
| llama-tq, `-sm layer`, MTP | 24.3 | 38.5 | 31.9 |
| upstream, `-sm tensor`, MTP | 35.8 | 49.5 | 43.6 |
| llama-tq, `-sm tensor`, MTP | 34.6 | 51.5 | 45.0 |
| llama-tq, `-sm tensor`, bf16, MTP | **37.2** | **57.7** | **48.2** |

Upstream has no bf16 option. The rows of 2026-11-01 (`-sm tensor` without bf16) and of 2026-10-29 (the others) are
separate runs.

bf16 costs no measurable accuracy here: KL divergence against an f32 reference (Qwen3.8-27B, `q8_0`, 8 chunks of 512
tokens, 2026-11-01), prompt batches of 512 tokens / one token per batch: `-sm tensor` with f32 partial sums 0.00044 / 0.00049, with bf16
0.00056 / 0.00049 (±0.00009 / ±0.00003), `-sm layer` 0.00051 / 0.00048. Upstream's `-sm tensor`: 0.0023 / 0.00050.

Where we measured it: decode of dense 27B models that fit the combined VRAM of 2× RTX 2060 (Qwen3.8-27B,
Ternary-Bonsai-2-27B, see [models.md](models.md)). For MoE models with experts in system RAM, or when one GPU holds the
whole model, we have no comparison; try `-sm layer` and a single GPU as well.
The TurboQuant KV types work with it; the 27B setups in [models.md](models.md) use both.

`test-llama-archs` passes with `-sm tensor` on every architecture that supports it, Kolibri-1 included (2026-12-09,
two RTX 2060, CUDA). Its models are small random ones; the real Kolibri-1 has not been run with `-sm tensor`. For
Vulkan see below.

Speculative decoding (MTP) works with `-sm tensor` since 2026-10-21; it samples on the CPU there, since the logits are
split along the vocabulary. Since 2026-10-22 each device selects the best candidates of its part of the vocabulary, and only
those cross to the host (the samplers that read only the k largest logits, as MTP drafts and greedy or top-k sampling do).

## Qwen4-35B-A3B

Qwen4 runs with `-sm tensor` as well: the gated delta net and attention heads, the routed experts and the output matrix
are split, the indexer, the hyper-connections and the shared expert run on every GPU. With about 3B active parameters
a token takes little compute, so the per-layer reductions and the many small kernels weigh more than on a dense model.
Two RTX 2060, UD-IQ4_XS, `llama-bench`:

| Split | Prompt (512) | Prompt (2048) | Decode | Decode at 32k |
| --- | ---: | ---: | ---: | ---: |
| `-sm layer` | 1125 t/s | 1454 t/s | 65.8 t/s | 59.5 t/s |
| `-sm tensor` | 1165 t/s | 1183 t/s | 73.4 t/s | 63.0 t/s |

With prompts of several ubatches `-sm layer` keeps both GPUs busy as a pipeline, so it reads long prompts faster.

```bash
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -ngl 99 -fa on -sm tensor -fit off -c 32768 \
  --spec-type draft-mtp --draft-max 2 --draft-p-min 0.5 --backend-sampling
```

With MTP (draft-max 2) and `--backend-sampling` the server is faster with `-sm tensor` as well (eight prompts of 400
tokens each, temperature 0.7, the same share of accepted drafts with both splits):

| Split | Code | Prose |
| --- | ---: | ---: |
| `-sm layer` | 95.1 t/s | 75.1 t/s |
| `-sm tensor` | 107.0 t/s | 83.7 t/s |

At long context the order stays (64k context, one 45k-token prompt, MTP as above):

| Split | Prompt (45k) | Decode at 45k |
| --- | ---: | ---: |
| `-sm layer` | 693 t/s | 66.8 t/s |
| `-sm tensor` | 726 t/s | 72.3 t/s |

The same prompt gives the same reply with either split, every time. The KL divergence of `-sm tensor` to `-sm layer` at
4k context is 0.017 (`-sm layer` against itself: 0): the partial sums cross the link as bf16 and are added in another
order. CUDA graphs add 2 to 11 % with MTP here (more for prose, where fewer drafts are accepted and the batch shape
changes less often).

The fit (`-fit`) is not implemented for `-sm tensor`: set `-fit off` and size the context yourself.

With the Vulkan backend `-sm tensor` gives the same perplexity as `-sm layer` within the error (Qwen4-35B-A3B UD-IQ4_XS,
6 chunks of 4096 tokens: 6.0996 against 6.0894 ± 0.14). Since 2026-12-11 the partial sums go through host memory as
with CUDA, and since 2026-12-12 the reduction of a mixture of experts layer waits for the experts' sum. In t/s on two
RTX 2060, prompt 512 / decoding: 920 / 44.8 against 820 to 1060 / 47.5 with `-sm layer` (2026-12-08: 158 / 15.7). The
prompt is about as fast as with `-sm layer`, decoding still a little slower, so `-sm layer` stays the choice with
Vulkan.

Changes in the CUDA backend that help here; all of them give the same results as before:

| Variable | Effect |
| --- | --- |
| `GGML_CUDA_Q8_REUSE=0` | turns off the reuse of quantized inputs: mat-vecs that read the same activations (the projections of one hidden state, the shared and the routed experts) quantize them once per graph |
| `GGML_CUDA_MMVQ_ROWS=0` | turns off the mat-vec kernels for rows of a single block, which give each row a group of 8 or 16 threads (one token and the few tokens of a speculative verify step); with `-sm tensor` the rows of the expert down projection are that short. `2` keeps only the one-token kernel, `3` only the one for several tokens |
| `GGML_CUDA_INDEXER_ROWS=0` | turns off reading the pooled indexer keys in place: by default the gather of all pooled keys for each token is skipped and the lightning indexer reads the picked rows of the cache itself, which saves a copy that grows with the context |

The indexer's top-k selection is deterministic: ties at the boundary go to the lowest positions, so repeated runs give
the same text and both GPUs of a split pick the same cells.

