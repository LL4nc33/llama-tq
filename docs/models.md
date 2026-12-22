# Models and tested setups

Models run on this fork, with the command used on 2× RTX 2060 12 GB (Turing, no P2P) and what that command
reaches. The `PQ2_0` / `PTQ1_0` ternary files load in this fork; Kolibri-1 loads here as `kolibri1` (upstream llama.cpp
names the architecture `bienenelfe1` since 2026-12-10, which this fork does not load yet). Comparisons across GPUs and KV types are on the
[benchmarks page](benchmarks/README.md); which KV type to pick: [turboquant.md](turboquant.md#recommendation).

All commands assume a CUDA build and `-fa on`. Tensor split: [tensor-split.md](tensor-split.md). The speed numbers
on this page were measured on one or two RTX 2060 between 2026-10-03 and 2026-12-12 (date per section); the ones from before
the KTQ/VTQ encoder change of 2026-10-11 decode 1–2 % faster with the TurboQuant types than the current code; current KV accuracy:
[turboquant.md](turboquant.md#accuracy).

## Ternary-Bonsai-2-27B (`PQ2_0`, `PTQ1_0`)

Ternary weights in groups of 128 with Hadamard-rotated activations. `PTQ1_0` packs the ternary weights at
1.75 bits, `PQ2_0` stores them as 2-bit codes at 2.125 bits ([format and kernels](bonsai-ternary.md)). Source: [prism-ml/Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf).

Two slots with 200k context each, vision:

```bash
llama-server -m Ternary-Bonsai-2-27B-PTQ1_0.gguf \
  --mmproj Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf \
  -ngl 99 -fa on -sm tensor -c 409600 --parallel 2 -ub 512 \
  -ctk ktq4_1 -ctv vtq4_1 --no-tq-deferred-k \
  --jinja --reasoning off
```

Decode (2026-10-04): 34 t/s short, 28 t/s at 23k, 22 t/s at 74k. One slot with f16 KV and tensor split (2026-10-03): 200k context, 37.8 t/s
short, 21.6 t/s at 171k ([bonsai-ternary.md](bonsai-ternary.md)).

## Qwen3.8-27B (hybrid, Gated DeltaNet)

Dense hybrid model: one in four layers has full attention, the rest are Gated DeltaNet, so the
KV cache is small. Source: [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF).

Full 256k context with `ktq4_1`/`vtq4_1`:

```bash
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf \
  -ngl 99 -fa on -sm tensor -c 262144 \
  -ctk ktq4_1 -ctv vtq4_1 --no-tq-deferred-k --jinja
```

Decode (2026-10-04): 22.5 t/s short, 17.1 t/s at 74k. Prefill 170–255 t/s. With f16 KV and `-sm tensor` the context ends at
96k (2026-10-05: 24.7 t/s short, 23.2 t/s at 44k).

With the MTP layer of the model (faster on code and rewrites, [benchmarks](benchmarks/README.md#speculative-decoding-two-gpus)),
two slots of 98k context (11.1 GB per GPU):

```bash
LLAMA_MTP_DECAY=1.0 llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf -ngl 99 -sm tensor \
  -fa on -c 98304 -np 2 -kvu -ctk q8_0 -ctv q8_0 --jinja --spec-type draft-mtp --draft-max 5
```

With the layer split instead (builds with NCCL, or without the host reduction), `-ts 36,30` in place of `-sm tensor`
moves layers to the first GPU: the output layer sits on the second one, which runs out of memory at this context with
the default split.

## Qwen3.8-Flash-Next (`qwen4exp`)

Port notes (architecture, status, known gaps): [qwen4exp.md](qwen4exp.md).

Hybrid MoE with a compressed-attention indexer that selects which cached tokens each query
reads. The fork runs this as sparse flash attention: the GQA decode kernel takes the index
lists directly. At IQ1_S the model is larger than 24 GB, so the down-projection experts stay
on the CPU:

```bash
llama-server -m Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf \
  -ngl 99 -fa on -ts 24,24 -c 131072 -ub 256 -t 6 \
  -ot "blk\..*\.ffn_down_exps\.weight=CPU" --no-op-offload \
  -ctk ktq4_1 -ctv vtq4_1 --no-tq-deferred-k --jinja
```

Decode (2026-10-04): 15.5 t/s at 118k with a peak of 11.6 GB per GPU, measured before the VTQ fix of 2026-10-12 for
this model (VTQ V gave wrong output here); to be re-measured.

The per-layer n-gram embedding table is tens of GB. `--tensor-read-lazy auto` (the default) reads the rows of
tensors over 4 GiB from disk on demand instead of keeping them resident (`on`: every such tensor, `off`: all resident;
needs mmap). For large models in general, `--mmap-huge` maps the file with 2 MB huge pages (Linux; needs a HugeTLB
pool or transparent huge pages).

## Qwen4-35B-A3B (`qwen4exp`)

The same architecture with a 4-token key pool: 30 Gated DeltaNet layers, 10 sparse attention layers that see at most
2051 cached tokens per query, and a per-layer n-gram embedding table that stays in host RAM (about 11 GB, read lazily).
Only the 10 attention layers and the indexer keep a cache, so long contexts are cheap. On one 12 GB GPU with the
UD-IQ2_XXS quant, a long context needs a quantized cache and some expert layers in RAM (`--n-cpu-moe`). Source:
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

```bash
# 256k context on one RTX 2060 12 GB
llama-server -m Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -ngl 99 -fa on -t 6 \
  -c 262144 -ctk ktq2_1 -ctv vtq2_1 --no-tq-deferred-k --no-tq-deferred-v \
  --n-cpu-moe 10 -fit off --jinja
```

| Context | KV cache          | `--n-cpu-moe` | Prompt (filled to)  | Decode at that depth |
|---------|-------------------|---------------|---------------------|----------------------|
| 32k     | q8_0              | 0             | 856 t/s (30k)       | 60 t/s               |
| 64k     | q8_0              | 4             | 653 t/s (53k)       | 49 t/s               |
| 128k    | ktq4_1 / vtq4_1   | 6             | 506 t/s (106k)      | 45 t/s               |
| 256k    | ktq2_1 / vtq2_1   | 10            | 539 t/s (208k)      | 39 t/s               |
| 256k    | ktq4_1 / vtq4_1   | 14            | 509 t/s (208k)      | 31 t/s               |

(one RTX 2060 12 GB, 2026-12-06, before the `q8_0` indexer cache of 2026-12-12; a single request; the prompt figure is
the whole prompt's average.)

Since 2026-12-12 the indexer cache of the sparse attention follows a quantized attention cache in `q8_0` (before: f16
always, as large as the attention cache): 680 instead of about 1280 MiB at 256k, perplexity and the long-context
needle tests unchanged. That brings 512k onto one RTX 2060 (`ktq2_1` / `vtq2_1`, `--n-cpu-moe 30`, 9.9 GB, 38 t/s on an
empty context); 1M does not fit one 12 GB GPU yet (6.5 GB of cache alone), two GPUs hold it.

```bash
# 512k context on one RTX 2060 12 GB (2026-12-12)
llama-server -m Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -ngl 99 -fa on -t 6 \
  -c 524288 -ctk ktq2_1 -ctv vtq2_1 --no-tq-deferred-k --no-tq-deferred-v \
  --n-cpu-moe 30 -fit off --jinja
```

The same command recorded with the CUDA archive of v2026.12.12 (2026-12-13, `--reasoning off` added): KV cache
1920 MiB, indexer cache 1360 MiB, 9910 MiB on the GPU, 37.8 t/s for a short answer.

![Terminal: llama-server with -c 524288 -ctk ktq2_1 -ctv vtq2_1 on one RTX 2060, the memory lines of the log, nvidia-smi and one answer](images/term-512k.svg)

- `--no-tq-deferred-k --no-tq-deferred-v`: without them the cache keeps an f16 staging copy of K as large as the
  context, which cancels the savings.
- `-fit off`: the automatic fit keeps about 1 GB in reserve and refuses these setups, which run.
- With sparse attention the prompt only expands to f16 the cache rows that the queries of a step can see, not the
  whole cache (`GGML_CUDA_KTQ_COMPACT_MIN`, default 8192 cells, sets from which cache length; 0 turns it off).
- On two GPUs (IQ4_XS, the default deployment) 64k with q8_0 fits without offloading.

### Tested in use on two RTX 2060 (2026-12-09)

The configuration below ran the tests of this section; each number is one run unless stated otherwise.

```bash
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -ngl 99 -fa on -t 6 \
  -sm tensor -fit off --backend-sampling -c 65536 -np 1 --jinja \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --suppress-scripts cjk \
  --spec-type draft-mtp --draft-max 2 --draft-p-min 0.5
```

- **Coding agent:** Claude Code (headless, against the server's `/v1/messages`) fixed bugs and implemented features in
  three small Python projects: 9 of 9 runs ended with all tests passing (10, 21 and 8 tests), without changing a test,
  in 23-56 s each.
- **App benchmark** (34 tests: five single-file web apps checked in a browser, text and code tasks, five languages,
  tool calls, multi-turn, questions without an answer, 8k and 32k context; 2026-12-09): 0.962 with thinking off, 0.921 with
  thinking on. All seven apps passed except one partial check (a sand simulation drew too few colors; with thinking
  on, the self-playing snake once scored nothing within 10 s). Long context, languages and multi-turn passed fully.
- **What failed, and why:**
  - Thinking off: two arithmetic mistakes (a train timetable, a weekday) and one invented law paragraph instead of
    "unknown"; three code answers were correct but wrapped in a markdown fence although the prompt forbade it.
  - Thinking on: the reasoning used up the 800-token budget of four short tasks before the answer was complete.
    Give thinking requests room (`max_tokens` of a few thousand) or turn thinking off for short answers.
  - Without thinking the model makes only one of two parallel tool calls when several tools are offered; with thinking
    it makes both. The raw output without the chat parser ends after the first call, so this is the model's choice,
    not the server's.
  - Without `--suppress-scripts cjk`, a German answer contained Chinese characters; with it, none of six German answers
    with thinking did. The suppression also hits requests that want these scripts: asked for the Japanese word for
    cat, the model answered ".cat". Such a request allows the scripts again with `"suppress_scripts": []` (then: 猫).
- **Also checked:** streaming, a fact hidden in a 36k-token prompt (found), a tool call and the answer to its result,
  no thinking text in the answer, 20 requests in a row (no error, memory stable), and switching to the single-GPU
  IQ2_XXS profile and back.

## K2-Horizon-MoVA-36B-A4B (`k2-horizon`)

MoE whose attention layers route the value projection through experts (mixture of value
experts). All 48 layers use full attention, so the KV cache grows quickly. Source:
[NANI-Nithin/K2-Horizon-MoVA-36B-A4B-GGUF](https://huggingface.co/NANI-Nithin/K2-Horizon-MoVA-36B-A4B-GGUF).

```bash
llama-server -m K2-Horizon-MoVA-36B-A4B-Q3_K_M.gguf \
  -ngl 99 -fa on -ts 25,23 -c 65536 -ub 512 -t 4 \
  -ctk ktq4_1 -ctv vtq4_1 --no-tq-deferred-k \
  --tq-protect-layers 4 --jinja
```

The KV accuracy of this model has not been measured with the cache quantized in prefill; if accuracy matters more than
context, use `-ctk q8_0 -ctv vtq4_1` ([turboquant.md](turboquant.md#accuracy)).

Decode (2026-10-04): 47 t/s short, 21 t/s at 21k. Prefill 640 t/s short, 335 t/s at 21k (`llama-bench` pp512: 862 t/s).

## Qwen3-Coder-Next (`UD-TQ1_0`)

The Qwen3-Next coding model with ternary weights (`TQ1_0`, about 1.7 bits) fits completely into 24 GB. Tool
calls stay valid JSON in the tests. Source:
[unsloth/Qwen3-Coder-Next-GGUF](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF).

```bash
llama-server -m Qwen3-Coder-Next-UD-TQ1_0.gguf \
  -ngl 99 -fa on -ts 12,12 -c 131072 \
  -ctk ktq4_1 -ctv vtq4_1 --no-tq-deferred-k --jinja
```

Decode (2026-10-04): 61 t/s short, 37 t/s at 72k.

## Mistral 5 Nano (`nemochonk`)

NemoChonk-Nano-95B-A7B: 40 mixer layers (32 gated delta product layers, 8 attention layers with sparse attention over an
indexer selection), mixture of experts with a latent projection, hyper-connections between the layers and a built-in
MTP head. Sources: [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
GGUF [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF).

The `UD-IQ2_XXS` file (26.8 GB) needs a few expert layers in RAM on two 12 GB GPUs. The `IQ1_S` down experts of some
layers are slow on the CPU, so it pays to pick the layers whose experts go to RAM by hand:

```bash
llama-server -m NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf -ngl 99 -fa on -t 8 \
    -ot "blk\.(5|8|9|10)\.ffn_(up|down)_exps=CPU"
```

Two RTX 2060 (2026-12-22): prompt 319 t/s at 512 tokens, 367 t/s at 2048. The MTP head runs when it is
part of the model GGUF (49.8 t/s on a code task with `--draft-max 2`); the repos ship it as a separate `mtp-*.gguf`,
loading that file next to the model is planned.

## Aleph Alpha Kolibri-1 (`kolibri1`)

78B MoE with 3.46B active parameters, trained on English and German with a tokenizer tuned for
German (about 4.7 bytes per token). 384 routed experts (top 6) plus one shared expert per layer;
four of five layers use a 513-token sliding window with RoPE, the other ten layers attend to the
full context without positional encoding, so the KV cache stays small and 262k context needs no
RoPE scaling. The router selects experts on logits plus bias and weights them with the unbiased
sigmoid. Sources: [Aleph-Alpha/Kolibri-1](https://huggingface.co/Aleph-Alpha/Kolibri-1),
GGUF [Eliasfpv28/Kolibri-1-Q3_K_S-GGUF](https://huggingface.co/Eliasfpv28/Kolibri-1-Q3_K_S-GGUF).
The port is based on the patches by Seraphiel102. GGUFs with the architecture `kolibri1` and with its current name
`bienenelfe1` load.

At Q3_K_S (31.5 GiB) part of the routed experts has to stay in RAM. The simplest setup lets `-fit`
(on by default) decide: it measures weights, KV cache and compute buffers and picks the layer split
and which layers keep their experts in RAM. When `-ngl`, `-ts` or `-ot` is set by hand, `-fit` keeps that placement and
only shrinks the context if it was not set (it logs that it stopped). fit gives those layers to the last device, and prompt
batches stream their weights to that GPU, so list the GPU with the widest PCIe link last (here GPU0,
x16, next to GPU1 on x4). Below `GGML_OP_OFFLOAD_MIN_BATCH` tokens the RAM experts run on the CPU
instead of being streamed, which cuts the time to the first token of short prompts by about 4x:

```bash
GGML_OP_OFFLOAD_MIN_BATCH=256 llama-server -m Kolibri-1-Q3_K_S.gguf -fa on -c 131072 -b 4096 -ub 4096 -t 4 \
  --device CUDA1,CUDA0 -ctk ktq4_1 -ctv vtq4_1 --no-tq-deferred-k \
  --temp 1.0 --top-p 0.97 --top-k 128 --jinja --reasoning off
```

2x RTX 2060 12 GB, 131k context, `-ub 4096`, server timings (time to the first token), 2026-10-06:

| Placement | Decode | 81 tok | 562 tok | 1.3k tok | 3.4k tok |
|---|---:|---:|---:|---:|---:|
| `-fit`, `--device CUDA1,CUDA0`, min batch 256 | 34.8 t/s | 1.0 s | 1.7 s | 2.7 s | 5.7 s (596 t/s) |
| `-fit`, default device order, min batch 1024 | 37.4 t/s | 0.9 s | 4.5 s | 7.0 s | 10.3 s (331 t/s) |
| `-fit`, default device order, min batch 32 (default) | 37.4 t/s | 3.7 s | 5.5 s | 7.0 s | 10.3 s |

An MoE expert cache in VRAM (tried as `--moe-cache-mib`, since removed) did not pay off here: with 5 GB of cache and a 91 % hit
rate, decode drops to 25 t/s. The cache serves only the layers on its own GPU. `--moe-pin-experts` registers the
expert weights kept in RAM as pinned host memory for asynchronous PCIe copies (Linux, CUDA; a failed registration
only warns); with gpt-oss and `--n-cpu-moe 12` it made no measurable difference to prompt speed.

Decode barely drops with context: 38 t/s at 10k in an earlier setup (2026-10-04: 32k context, f16 KV, experts of 20
layers in RAM). KV accuracy: [turboquant.md](turboquant.md#accuracy). Reasoning effort is set per request through `chat_template_kwargs`
(`reasoning_effort`: none, low, medium, high); tool calls use the Hermes format.

## gpt-oss-20b

Head size 64 with attention sinks; quantized KV goes through the tensor-core decode kernel. gpt-oss needs 8-bit K
([accuracy](turboquant.md#accuracy)). Accurate and compact (6.5 bpw):

```bash
llama-server -m gpt-oss-20b-MXFP4.gguf -ngl 99 -fa on -c 131072 -ctk q8_0 -ctv vtq4_1 --jinja
```

As fast as `q8_0`/`q8_0` ([benchmarks](benchmarks/README.md)). More context (5 bpw) with `ktq4_1`/`vtq4_1`:

```bash
llama-server -m gpt-oss-20b-MXFP4.gguf -ngl 99 -fa on -c 131072 \
  -ctk ktq4_1 -ctv vtq4_1 --no-tq-deferred-k --jinja
```

This is at `q4_0` accuracy on gpt-oss (KLD 0.36 instead of 0.035 for `q8_0`/`vtq4_1`,
[accuracy](turboquant.md#accuracy)). With this server command on 2× RTX 2060 (2026-10-04): 57 t/s at 22k, 40 t/s at
64k; prompt processing 1100-2300 t/s.

## Gemma 4

Global layers use head size 512 with GQA 8-16 and a quantized cache runs through the tensor-core
decode kernel. Gemma 4 is sensitive in V ([accuracy](turboquant.md#accuracy)), so the accurate setup keeps 8-bit K and V:

```bash
llama-server -m gemma-4-12b-it-Q4_K_M.gguf -ngl 99 -fa on -c 131072 -ctk q8_0 -ctv q8_0 --jinja
```

Compact (6.5 bpw): the same with `-ctv vtq4_1`. Speed: [benchmarks](benchmarks/README.md#against-upstream-two-gpus).

Faster decode with the MTP assistant of Gemma 4 12B (one GPU, [benchmarks](benchmarks/README.md#mtp-one-gpu)):

```bash
LLAMA_MTP_DECAY=1.0 llama-server -m gemma-4-12b-it-Q4_K_M.gguf -ngl 99 -fa on -c 32768 -ctk q8_0 -ctv q8_0 --jinja \
  -md mtp-gemma-4-12B-it-Q8_0.gguf -ngld 99 --spec-type draft-mtp --draft-max 7
```

## Known limitations

- **Gemma 4:** wikitext perplexity of the instruction-tuned models is in the hundreds to tens of
  thousands with any engine (upstream llama.cpp gives the same values, and they swing by a third
  between its own FA and non-FA paths), so it is no measure of KV quality for these models. Their KV accuracy is
  measured on their own prose instead ([accuracy](turboquant.md#accuracy)).
