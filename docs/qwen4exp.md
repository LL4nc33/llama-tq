# Qwen3.8-Flash-Next (`qwen4exp`)

Support for the `qwen4exp` architecture (Qwen3.8-Flash-Next, a preview of the Qwen4 design):
a 125B-A6B MoE hybrid with

- **Gated DeltaNet** linear attention on 3 of every 4 layers,
- **QSA sparse attention** on every 4th layer (a small indexer scores KV blocks, only the
  top-k blocks are attended; the indexer keys live in their own cache),
- **hyper-connections** (a low-rank, `hc`-wide residual stream in place of layer norms),
- **MoE** FFNs (512 experts, 10 active, gated shared expert),
- **PLE** n-gram hash embeddings on one layer: a ~51B-parameter lookup table
  (`per_layer_token_embd`) indexed by hashes of the last few tokens,
- interleaved M-RoPE (IMRoPE).

The architecture follows the upstream implementation on the `llama_model_base` pattern.

## Running it

The n-gram table is tens of GiB, but each token only gathers a handful of its rows. It is
meant to stay on disk and be paged in on demand:

```sh
llama-server -m Qwen3.8-Flash-Next-IQ4_XS.gguf \
    --tensor-read-lazy auto   # default; 'on' forces it, 'off' keeps the table resident
```

- `--tensor-read-lazy {on,auto,off}` (default `auto`): tensors an architecture marks as lazy
  (here the n-gram table) are excluded from `MAP_POPULATE`/prefetch and advised as random
  access, so their rows are read from disk when a token needs them. `auto` applies this to
  marked tensors larger than 4 GiB. Requires mmap (do not combine with `--no-mmap`).
- The table is a layer-*input* tensor, so it stays in the host (mmap) buffer and is never
  offloaded to a GPU, whatever `-ngl` says. Plan VRAM/RAM for the core weights only.
- The indexer key cache is f16, or `q8_0` when the attention K cache is quantized. TurboQuant KV types
  (`-ctk ktq*`/`-ctv vtq*`) apply to the regular attention cache only.

## Converting

```sh
python convert_hf_to_gguf.py Qwen3.8-Flash-Next --outfile qwen4exp-f16.gguf --outtype f16
```

The n-gram table is streamed shard by shard (`gguf.LazyChunkedTensor`), so conversion does
not need the table in RAM. The PLE hash constants are written as exact `UINT64` arrays.

## Verification

All of this was checked against the upstream implementation, built locally from the
revision the port follows (upstream master of 2026-09-30):

| check | result |
|---|---|
| random-weight model covering every feature axis (GDN, QSA + indexer cache, HC, MoE, PLE), perplexity | bit-identical to upstream, with and without PLE |
| same, prompt split into small ubatches (`-ub 16`: recurrent state, PLE conv state and indexer cache carried across ubatches) | bit-identical to upstream |
| same, four sequences per batch, separate streams and unified cache (`-b 512`, `-kvu`) | bit-identical to upstream |
| `test-save-load-state`: sequence isolation, state load, sequence copy (host/device, contiguous/scattered), blob round-trip, failed restore | 9/9 on CPU and CUDA |
| `test-backend-ops -o DSV4_HC_PRE` / `DSV4_HC_POST` | see CUDA section |
| `test-llama-archs -a qwen4exp` (CPU vs reference, save/load roundtrip) | OK / OK |
| `llama-save-load-state` (whole-context and single-sequence restore) | identical output after restore |
| converter on a synthetic checkpoint with the real tensor names, config layout and tokenizer | GGUF byte-identical to the upstream converter (54 KVs, 113 tensors); perplexity through llama-tq matches upstream |
| `--tensor-read-lazy on/auto/off` | identical perplexity |

Regression checks on shared code: `test-llama-archs` OK for qwen3next, qwen35, qwen35moe,
kimi-linear, llama, gemma3, deepseek2.

### CUDA and a real model

- `test-llama-archs -a qwen4exp` on 2x RTX 2060 (Turing, sm_75): OK on each GPU and with the
  layer split across both, roundtrip OK. NMSE vs CPU is 7.9e-8 (qwen35moe: ~2e-14), within
  the test threshold; the likely cause is QSA's discrete top-k block selection, where a
  rounding difference can pick a different block.
- Note for small test models: the CUDA gated-delta-net kernel only supports certain head
  sizes (up to 128) and `q8_0` KV needs the head size to be a multiple of 32.
- **Real model**, Qwen3.8-Flash-Next UD-IQ1_S (67.6 GiB: 26.8 GiB n-gram table + 40.7 GiB
  core, 37.1 GiB of it experts) on 2x 12 GB VRAM, 8 cores (AVX2) and 31 GiB RAM:

  ```sh
  llama-server -m Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf \
      -ngl 99 -ot "blk\..*\.ffn_down_exps\.weight=CPU" -ts 23,25 \
      -c 65536 -ub 256 -t 6 -fa on --no-op-offload --tensor-read-lazy auto
  ```

  Keep the KV cache at f16 in this run (measured before the TurboQuant V fix of 2026-10-12, see
  [models.md](models.md)). A `q8_0` cache halves the attention cache (768 to 408 MiB at
  32k) and runs at the same speed with a short context, but generation with `q8_0` goes
  through the vector flash-attention kernel, which slows down with the filled context: at
  36k tokens of context it generates 13.0 tokens/s against 19.4 with f16 (same answer). At
  64k context the f16 cache uses 10.9 / 11.6 GiB of the two GPUs.
  Two parallel slots (`-np 2`) give 24.4 tokens/s in total but 13 per request.

  Generation with a growing context, f16 KV, one request at a time:

  | context | generation |
  |---|---|
  | short | 22.6 t/s |
  | 36k tokens | 19.4 t/s |

  Prompt processing stays at about 68-78 tokens/s however long the prompt (the CPU computes the
  down experts; two runs gave 68 and 78, to be re-measured), so a 36k-token prompt takes about 8-9 minutes. The server cannot reuse a cached
  prompt that ends exactly where the new one ends: the recurrent layers have no state for the
  last token, so it processes the prompt again.

  About 21.8 tokens/s generation with a warm cache (19 before the fused hyper-connection
  ops; 17 at 20k tokens of context) and 78 tokens/s prompt processing; answers correct and coherent (English, German, code, arithmetic), needle
  retrieval correct at every depth of a 5.4k- and a 20.5k-token context (the sparse
  attention looks at 2048 positions). Only the n-gram table is read from disk while
  generating (a few MiB per request).

### Placing the experts

The quantization is mixed *within* each layer: `ffn_gate_exps`/`ffn_up_exps` are IQ1_S or
IQ2_XXS (16 GiB over all 48 layers), `ffn_down_exps` is IQ4_NL (21 GiB). That decides the
split far more than layer order does:

| placement | RAM | generation | prompt |
|---|---|---|---|
| `-ncmoe 28 -ts 36,12` (experts of the first 28 layers on the CPU) | 19 GiB | 2.5 t/s | 1.6-3 t/s |
| same | 31 GiB | 5.2 t/s | 6-9 t/s |
| gate/up experts of all layers on the GPUs, down experts in RAM | 31 GiB | 19 t/s | 25-43 t/s |
| same, with `--no-op-offload` (command above) | 31 GiB | 19 t/s | 78 t/s |
| same, with the fused hyper-connection ops | 31 GiB | 21.8 t/s | - |

- UD-Q3_K_XL (83.8 GiB: gate/up experts 28.9 GiB IQ3_XXS, down experts 23.1 GiB IQ4_NL)
  does not fit VRAM + RAM; with the gate/up experts of 26 layers on the GPUs and the rest
  in RAM (the part that does not fit is paged from the SSD) it generates 15.4-15.9 tokens/s
  once the page cache is warm; the first requests after loading run at 5-11 tokens/s:

  ```sh
  llama-server -m Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf -ngl 99 -ts 1,1 \
      -ot "blk\.(1[2-9]|2[0-3]|3[89]|4[0-7])\.ffn_(gate|up)_exps\.weight=CPU" \
      -ot "blk\..*\.ffn_down_exps\.weight=CPU" \
      -c 32768 -ub 256 -fa on --no-op-offload --tensor-read-lazy auto
  ```

  This keeps the CPU busy with the IQ3_XXS experts of 22 layers while both GPUs run, which
  is the highest combined power draw of all placements.
- The low-bit types are slow on the CPU and small, so they belong on the GPUs; IQ4_NL is
  the one the CPU handles well. With the third row the CPU computes one expert matrix per
  layer instead of three for 28 layers.
- With too little RAM the CPU-side experts do not fit the page cache and are paged from the
  SSD as well; that, not compute, caused the first row.
- With `-ncmoe` the leading layers are light, so `-ts` must not be `1,1` (the second GPU
  would get all heavy layers).
- `--no-op-offload` matters for prompt processing: without it, batches make the first GPU
  compute the down experts and the weights are copied over for every ubatch (slower, and
  about 800 MiB more compute buffer on that GPU).
- QSA needs VRAM headroom that grows with the occupied context (sort buffers, and mask
  tensors of context x ubatch). Filling both GPUs to the brim crashed at about 12k tokens
  with a CUDA out-of-memory in the top-k; leave roughly 0.5 GiB free per GPU for 32k.
- What grows with the context while generating is mostly the QSA indexer, not the attention:
  it pools, normalises and rotates the keys of every block again for each token. Two fixes
  took the extra cost at 32k from 17 to about 6 ms per token: the CUDA `get_rows` used one
  block per requested row (32k blocks of 256 threads for rows of 128 or of a single value),
  and the pooling copied every member slice before adding. Sparse flash attention (below)
  makes the attention itself 4-8x faster from about 32k on.
- Moving a few down experts onto the GPUs as well filled the VRAM but did not change the
  speed, and neither did the thread count (4/6/8) or CUDA graphs. A profile shows the CPU
  threads mostly waiting; the limit is the number of small GPU operations per token (about
  8000 graph nodes, the same as upstream), so this is close to what the hardware gives.

## Changes outside the architecture

- `llama_kv_cache` takes an optional hparams override and tensor-name tag (used for the
  indexer cache: `idx_cache_k_l*`).
- KV-cache restore: `state_read` goes through `state_read_sinfo` (one code path); a
  whole-context restore no longer clears the cache once per stream, which dropped every
  stream but the last with `-np > 1`.
- `llama_kv_cell_ext` gained the cell token (for the PLE n-gram history), so
  `LLAMA_SESSION_VERSION` is 10 and `LLAMA_STATE_SEQ_VERSION` is 3: session files written by
  older builds for M-RoPE models are rejected instead of misread.
- The model saver writes `uint64` KVs, the qwen4exp keys and the hyper-connection/PLE
  tensors; the recurrent layer pattern is stored as `attention.recurrent_layers`.

- Gated DeltaNet keys and queries are normalised as the reference does
  (`x * rsqrt(sum(x^2) + eps)`), for every architecture that uses it (qwen35, qwen35moe,
  qwen3next, kimi-linear, bailingmoe3, qwen4exp).
- A failed state restore zeroes the K/V and recurrent rows it had already written. Before,
  a corrupt or mismatched state left that data in free cells, and later decodes in the same
  context could return NaN.
- The per-sequence position index of the KV cells holds (position, cell) pairs, so the
  tokens preceding a ubatch are found in O(log n) instead of a scan over the filled context.
- Rows of a lazily read table are prefetched (`MADV_WILLNEED` / `PrefetchVirtualMemory`) once
  a ubatch knows which rows it gathers.
- ggml gained `DSV4_HC_PRE` / `DSV4_HC_POST` (CPU and CUDA); qwen4exp uses them when every
  layer's backend supports them, which removes a chain of small ops per hyper-connection.
- The loader accepts `TENSOR_ALLOW_RESHAPE`: a tensor may be stored in any shape with the
  same number of elements.
- `ggml_flash_attn_ext_set_n_kv_max` tells a backend that each mask row has at most that many
  finite entries. CUDA (NVIDIA, Turing and newer, head size 256 with GQA tiles of 8) then turns
  the mask into index lists and the MMA kernel gathers only those K/V rows, once the context
  is at least twice as long as the gathered rows. Per QSA attention: generation at 64k 500 to
  128 us, at 128k 985 to 197 us; 256 prompt tokens at 128k 78 to 9 ms. Results match the dense
  kernel (`test-backend-ops -o FLASH_ATTN_EXT -p n_kv_max`).
- CUDA `get_rows` maps one thread per element when rows are shorter than a block.

## Known limits

- Multi-sequence tokens (one token in several sequences) are rejected by the PLE input: its
  n-gram history would be ambiguous.
- Only one PLE layer is supported, and it must be a linear-attention layer (as in the model).
- Partial rollback of the recurrent state (`n_rs_seq`) works as for qwen35 and qwen35moe
  when `n_rs_seq` is above 0; with 0, removing the last tokens of a sequence makes the
  server re-process the prompt or fall back to a checkpoint.
- The sparse gather path exists on CUDA (Turing and newer, head sizes 256, 512 and 576) and on
  Vulkan. On other backends a QSA layer walks the whole KV with a mask, so generation slows down as the context fills
  (about 19 to 17 tokens/s between a short and a 20k-token context, measured before the
  sparse path).
