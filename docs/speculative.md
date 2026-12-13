# Speculative Decoding

llama.cpp supports speculative decoding, a technique that can speed up token generation by predicting multiple tokens ahead of the main model.

[Speculative decoding](https://en.wikipedia.org/wiki/Transformer_(deep_learning)#Speculative_decoding) leverages the fact that computing n tokens in a batch (as in prompt processing) is more efficient than computing n sequentially (as in response generation). By generating draft tokens quickly and then verifying them with the target model in a single batch, this approach can achieve substantial speedups when the draft predictions are frequently correct.

## Implementations

The `llama-server` application supports several implementations of speculative decoding. An implementation with draft model can be mixed with an implementation without draft model.

### Draft Model (`draft`)

A much smaller model (called the _draft model_) generates drafts.
A draft model is the most used approach in speculative decoding.

### n-gram Cache (`ngram-cache`)

An n-gram is a sequence of n tokens. The n-gram cache implementation maintains statistics about short n-gram sequences.
A draft is computed using probabilities derived from these statistics. External statistics can also be loaded from files for improved accuracy.

See:

- #5479, #6828, #6848

### n-gram Map (`ngram-simple`, `ngram-map-*`)

These implementations search the token history for patterns and use matching sequences as draft candidates.
They require no additional model but rely on patterns that have already appeared in the generated text.
An example to use this approach can be the rewriting of source code by a LLM.

#### n-gram Map (`ngram-simple`)

This implementation looks for the last n-gram in history that matches the current n-gram and creates a draft using the m tokens following the matched n-gram. It is the simplest self-speculative approach with minimal overhead.

```
llama-server [...] --spec-type ngram-simple --draft-max 64
```

#### n-gram Map Key (`ngram-map-k`)

This implementation looks for the current n-gram of size n (called the _key_) in the token history. If the key n-gram is followed by the same m tokens (called the _mgram_) multiple times, it creates a draft using these m tokens. This approach requires a minimum number of occurrences (argument `--spec-ngram-min-hits`, default is 1) before generating drafts.

The number of accepted tokens is stored for each used n-gram.

**Example:**
```
llama-server [...] --spec-type ngram-map-k --draft-max 64
```

#### n-gram Map Key-4-Values (`ngram-map-k4v`)

This experimental implementation looks for the current n-gram of size n (called the _key_) in the token history. For each key, up to four _values_ (n-grams of size m, called _mgrams_) are tracked. An internal statistic counts the occurrences of each mgram after the key n-gram. If one mgram is significantly more frequent than the others, it is used as the draft.

The number of accepted tokens is stored for each used n-gram.

**Example:** Server options to be used if there are a lot of longer repetitions.
```
llama-server [...] --spec-type ngram-map-k4v --spec-ngram-size-n 8 --spec-ngram-size-m 8 --spec-ngram-min-hits 2 --draft-max 64
```

### n-gram Mod (`ngram-mod`)

Add basic ngram hasher for speculative decoding:

- For each ngram, compute a hash using LCG
- For each computed hash, store the next token
- During speculation, iteratively compute the rolling hash of the last n tokens and pick the next token from the storage

Some characteristics:

- Lightweight (~16 MB)
- Constant memory and complexity
- Can generate variable draft lengths (i.e. m is not fixed)

Currently, a single hash pool is shared across all server slots, so different requests can benefit from each other.

**Sample usage:**

```
# notes:
# - small `n` are not recommended
# - MoEs require long drafts
# - dense models: can reduce `--draft-min` and `--draft-max`

llama-server ... --spec-type ngram-mod --spec-ngram-size-n 24 --draft-min 48 --draft-max 64
```

Applications:

- Iterating over a block of text/code (e.g. in llama.vim)
- Reasoning models (when they have to repeat their thinking in the final answer)
- Summarization

Example Video:

- See #19164

### Differences between ngram-simple, ngram-map and ngram-mod

- ngram-simple looks for a previous matching n-gram and inserts the following m-gram.
- ngram-map-k looks for a previous matching n-gram and inserts the following m-gram but uses an internal hash-map of n-grams in the current context window.
- ngram-mod uses a hash pool which is shared across all server slots. The hash pool is a map from n-gram hash to the next token (not the next m-gram as in ngram-map).

## Command-Line Options

If a draft model is combined with a draftless decoding the draftless decoding has higher precedence.

```
--draft, --draft-n, --draft-max N       number of tokens to draft for speculative decoding (default: 16)
                                        (env: LLAMA_ARG_DRAFT_MAX)
--draft-min, --draft-n-min N            minimum number of draft tokens to use for speculative decoding
                                        (default: 0)
                                        (env: LLAMA_ARG_DRAFT_MIN)
[...]
--spec-type [none|ngram-cache|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod|draft-simple|draft-mtp|draft-dflash]
                                        type of speculative decoding to use when no draft model is provided
                                        (default: none)
--spec-ngram-size-n N                   ngram size N for ngram-simple/ngram-map speculative decoding, length
                                        of lookup n-gram (default: 12)
--spec-ngram-size-m N                   ngram size M for ngram-simple/ngram-map speculative decoding, length
                                        of draft m-gram (default: 48)
--spec-ngram-min-hits N                 minimum hits for ngram-map speculative decoding (default: 1)
```

### `--spec-type TYPE`

Selects the speculative decoding type; `draft-simple` and `draft-dflash` also need a draft model (`-md`).

| Type | Description |
|------|-------------|
| `none` | No speculative decoding (default) |
| `ngram-cache` | Use n-gram cache lookup |
| `ngram-simple` | Use simple n-gram pattern matching |
| `ngram-map-k` | Use n-gram pattern matching with n-gram-keys |
| `ngram-map-k4v` | Use n-gram pattern matching with n-gram-keys and up to four m-gram values (experimental) |
| `ngram-mod` | Use basic ngram hasher for speculative decoding with shared pool |
| `draft-simple` | Classic draft model given with `-md` |
| `draft-mtp` | The model's own MTP head as drafter |
| `draft-dflash` | DFlash / DFlash2 block-diffusion drafter given with `-md` (see below) |

**Example:** Server-instance used to refactor source code.
```bash
./llama-server [...] --spec-type ngram-simple
```

### `--spec-ngram-size-n N`

Sets the size N of the lookup n-gram for n-gram map based speculative decoding.
The n-gram size N determines how many tokens in a row to look back when searching for matching patterns.

### `--spec-ngram-size-m M`

Sets the size M of the draft m-gram for n-gram map based speculative decoding.
The m-gram size determines how many tokens to draft when a match is found.
Larger values can provide more speedup but may reduce acceptance rate.

### `--spec-ngram-min-hits H`

This option defines how often a key has to appear in the token history to be used as a draft (default is 1).

## Statistics
Each speculative decoding implementation prints statistics.

```
draft acceptance rate = 0.57576 (  171 accepted /   297 generated)
statistics ngram_simple: #calls = 15, #gen drafts = 5, #acc drafts = 5, #gen tokens = 187, #acc tokens = 73
statistics draft: #calls = 10, #gen drafts = 10, #acc drafts = 10, #gen tokens = 110, #acc tokens = 98
```

```
draft acceptance rate = 0.70312 (   90 accepted /   128 generated)
statistics ngram_mod: #calls = 810, #gen drafts = 15, #acc drafts = 15, #gen tokens = 960, #acc tokens = 730, dur(b,g,a) = 0.149, 0.347, 0.005 ms
```

```
statistics ngram_map_k: #calls(b,g,a) = 6 1690 26, #gen drafts = 26, #acc drafts = 26, #gen tokens = 1248, #acc tokens = 968, dur(b,g,a) = 2.234, 1.427, 0.016 ms
```


- `#calls(b,g,a)`: number of calls of begin (new prompt), generation and accumulation of this implementations
- `#gen drafts`: number of drafts generated by this implementation
- `#acc drafts`: number of drafts accepted (partially) by the main model
- `#gen tokens`: number of tokens generated by this implementation (including rejected tokens)
- `#acc tokens`: number of tokens accepted by the main model
- `dur(b,g,a): durations of begin (new prompt), generation and accumulation (process acceptance).

## llama-tq fork recommendations

### Model-class config matrix

Measured in 2026-06 on 2x RTX 2060 12 GB with a KTQ/VTQ KV cache. Builds of that time had a CUDA bug that negated every
K value of KTQ caches (fixed 2026-10-04), so these numbers are historical; re-measure with `q8_0` KV before relying on
them. Speed-up vs `--spec-type none`.

| Model | Quant | Baseline | Best spec config | Creative | Repeat |
|---|---|---|---|---|---|
| Qwen3.5-9B-MTP | IQ4_XS | 57.5 t/s | `--spec-type ngram-cache --draft-max 8 --draft-min 4` | 1.0-1.46x | up to 3.8x |
| Qwen3.6-27B-MTP-A3B | IQ2_XXS | 18.0 t/s | `--spec-type ngram-cache --draft-max 8 --draft-min 4` | 1.05-1.10x | 3.65x |
| Qwen3.6-35B-MTP-A3B | IQ2_XXS | 71.5 t/s | `--spec-type ngram-cache --draft-max 8 --draft-min 4` | 1.00-1.05x | 1.31x |
| Ministral-3-3B | Q4_K_M | ~110 t/s | `--spec-type ngram-cache --draft-max 8 --draft-min 4` | 1.0x | 1.5-2x |

Output check: with greedy sampling the first 140 characters of the outputs matched the baseline on several prompts.
Speculative decoding verifies every draft token against the target model, so the output should not change; a full-length
comparison was not done.

### DRAFT_MTP guidance

`--spec-type draft-mtp` drafts with the model's own MTP head and respects `--draft-p-min` (default 0.75). Until
2026-10-15 the head drafted from a wrong hidden state on Qwen3.5/3.6 and lost against `ngram-cache`; older notes saying
so are obsolete ([CHANGELOG 2026-10-15](../CHANGELOG.md#2026-10-15)). Measured acceptance and speed (Qwen3.6-35B-A3B on
two RTX 2060): [benchmarks](benchmarks/README.md#speculative-decoding-two-gpus). In short: on short prompts draft max 1
gains the most, at long context draft max 3. One GPU, Gemma 4 12B and Qwen3.6-35B-A3B against upstream:
[benchmarks](benchmarks/README.md#mtp-one-gpu).

- Gemma 4 has no MTP layer in the model file; its MTP assistant is a separate small model that reads the target's KV
  cache (`mtp-gemma-4-12B-it-Q8_0.gguf` from [ggml-org/gemma-4-12B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-12B-it-GGUF)):
  `-md mtp-gemma-4-12B-it-Q8_0.gguf -ngld 99 --spec-type draft-mtp --draft-max 7`. Qwen3.5/3.6/3.8 GGUFs usually carry the layer,
  so `--spec-type draft-mtp` alone is enough; some quantized files leave it out.
- Draft length: dense models gain from long drafts on code and rewrites (7 on Gemma 4 12B); prose gains little beyond
  draft max 3. On the MoE Qwen3.6-35B-A3B, MTP gains on code and rewrites with draft max 3 but little on prose (+3 %
  with draft max 1, +0.3 % with draft max 3), so for chat that is mostly prose it hardly pays.
- `LLAMA_MTP_DECAY=1.0` (the same `--draft-p-min` for every draft position) against the default 0.70 (2026-10-20, before the
  activation-sum fix of [2026-10-21](../CHANGELOG.md#2026-10-21)): on Gemma 4 12B with draft max 7 faster on prose and
  rewrites (+11 %) and within 2 % on code, on Qwen3.8-27B with draft max 3 faster on all three prompts, on
  Qwen3.6-35B-A3B within ±5 %.
- Smaller draft head (`--draft-vocab FILE[:N]`, a file of token ids, Qwen3.5/3.6/3.8 MTP): the draft scores only the
  tokens of a list instead of the whole vocabulary, the target still verifies with the full head, so a draft of a token
  outside the list is just a rejected draft. Make the list with `scripts/mtp-draft-vocab.py` from text like the expected
  requests. A list of only the first token ids misses German, whose tokens sit at ids 151k-200k in the Qwen
  vocabulary. Measurements: [benchmarks](benchmarks/README.md).

- The MTP layer is loaded only with `--spec-type draft-mtp`; otherwise its memory stays free (856 MiB on Qwen3.6).
- The draft context takes the target batch size and one output row per sequence, so MTP fits at 40k context with
  `q8_0` and at 32k with `ktq2_1` / `vtq2_1` on two 12 GB GPUs. Two identical requests draft identically.
- With MTP the server defaults to `-b 8192` unless `-b` is given: the draft context reads the target hidden states after
  every prompt batch, and larger batches keep the prompt cost at about 6 %.
- Several server slots work and share one draft state. On hybrid models (Qwen3.5/3.6/3.8) the drafts of all requests
  end equally long, so their verify batch runs in one forward pass and two concurrent requests decode faster than
  without speculation ([benchmarks](benchmarks/README.md#speculative-decoding-two-gpus)).

### Hybrid models (Gated DeltaNet)

On Qwen3.5/3.6 every ubatch takes the same rollback path, so speculation (n-gram, MTP or draft model) no longer makes
the scheduler re-reserve the graph for each verify length. A context with rollback raises `n_ubatch` to at least
`n_rs_seq + 2`; writing the state snapshots costs about 5 % prompt speed against a context without speculation. The
n-gram modes reserve output rows for one verify batch instead of the whole batch (output-device compute buffer 672 →
307 MiB on Qwen3.6-35B-A3B). Requests with images or audio run without speculation.

### Tuning knobs (env-gated)

| Env var | Default | Range | Effect |
|---|---|---|---|
| `LLAMA_SPEC_RELAX` | 0 | 0..50 | Lower ngram-cache acceptance thresholds for noisier-quant models |
| `LLAMA_MTP_DECAY` | 0.70 | 0.30..1.00 | DRAFT_MTP per-position p_min decay; 1.0 = strict at every step (faster on dense models, see DRAFT_MTP guidance) |
| `FORK_MTP_PROFILE_ACC=1` | — | — | Log the average time of the accept phase (sampling, `seq_rm`) every 50 verify steps, for every speculation type |
| `FORK_MTP_PROFILE_TGT=1` | — | — | Log the average target decode time every 50 calls (debug only) |
| `FORK_MTP_PROFILE=1`, `FORK_MTP_DEBUG=1` | — | — | MTP draft timing and debug log (debug only) |
| `FORK_MTP_SKIP_PROCESS=1` | — | — | Do not feed the target hidden states to the MTP head (debug only; drafts get worse) |
| `FORK_SPEC_TRACE=1` | — | — | Verbose spec-flow log (very noisy, debug only) |

### Static lookup-cache

The `--lookup-cache-static FILE` flag works in the server. Train a cache with:

```
llama-lookup-create -m TARGET.gguf -f corpus.txt -ngl 0 \
  --lookup-cache-static cache.bin
```

`LLAMA_NGRAM_STATIC` is set to 4 (was 2 upstream) for sharper keys. Static-cache
files trained with NGRAM_STATIC=2 must be regenerated. On IQ2 models the static
cache helps mostly with structured prompts; creative prompts see <5% boost from
static cache alone — the bottleneck is the model, not the lookup table.

### DFlash / DFlash2 (block-diffusion drafter)

DFlash drafts a whole block of tokens per step with a small block-diffusion model that reads
hidden states of the target model; DFlash2 adds a selector over the drafted lattice. Because
the drafts are verified in one parallel batch, this also works on hybrid recurrent targets
(Qwen3.5 / Qwen3.8).

```bash
llama-server -m Qwen3.8-27B-Q4_K_M.gguf -md dflash2-draft-Q4_K_M.gguf \
    --spec-type draft-dflash -ngl 99 -ngld 99 -fa on
```

The draft GGUF carries its target layer ids (`dflash.target_layers`). Measured in 2026-08 on 2x RTX 2060
12 GB with Qwen3.8-27B Q4_K_M: code generation about 26-28 t/s instead of 15.5 t/s, output
unchanged at temperature 0. Prose gains less; repeat-heavy text is still best served by
`ngram-mod`.

### Earlier notes on the 2x ceiling

With single-layer MTP heads and n-gram caches alone, a universal 2x was not reachable on
2x 12 GB with IQ2 MoE models; MTP drafts on dense Qwen3.8 even cost 10-14 % (2026-08, 2x RTX 2060 12 GB, before the
MTP fix of 2026-10-15; since then MTP gains on Qwen3.8-27B too, see [tensor-split.md](tensor-split.md)). Block drafting
(DFlash above) reaches about 1.7-1.8x on code. Repeat-heavy workloads (lists, code
boilerplate, log scanning) reach 1.5-3.8x with `ngram-cache` / `ngram-mod`.

### Hybrid-recurrent fix

Before a fix in June 2026, ngram-* and draft-simple spec types silently corrupted
output on hybrid-recurrent models (qwen35) because `need_n_rs_seq()` only
returned a non-zero value for DRAFT_MTP. With `n_rs_seq = 0`, partial seq_rm
on hybrid models fails and the server falls back to `spec_ckpt.load_tgt`
with PARTIAL_ONLY which wipes mem_attn — destroying the target's prompt KV
context. Fix in `common/common.h::need_n_rs_seq()` extends the check to all
spec types that emit target-verifiable drafts.
