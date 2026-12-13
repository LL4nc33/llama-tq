# Fine-tuning quantized GGUF models

`llama-finetune` trains LoRA adapters directly on quantized GGUF models (k-quants, IQ quants, MXFP4,
ternary types) without converting them back to full precision: attention, dense and MoE expert
feed-forward layers, Gated DeltaNet and Mamba layers, on one or two GPUs (CUDA or Vulkan) or the CPU, including models whose
experts sit in host memory. The adapter is written as a `.lora.gguf` that loads with `--lora` and merges
with `llama-export-lora` (it writes the merged tensors as F16, requantize with `llama-quantize`; split GGUFs cannot
be merged).

## Quick start

```bash
llama-finetune \
  -m Qwen3-4B-Instruct-2507-Q4_K_M.gguf -f train.jsonl -o task.gguf \
  --lora-train-target '^blk\.[0-9]+\.attn_(q|k|v|output)\.weight$' --lora-train-rank 16 --lora-train-alpha 32 \
  -opt adamw -lr 2e-4 --lr-warmup 20 --epochs 2 -val-split 0.1 \
  -ngl 99 -c 512 -b 512 -ub 512 --reasoning off
# writes task.lora.gguf (and task.lora.gguf.best, .opt, .state); always pass -o, a name without .gguf gets .lora.gguf appended

llama-server -m Qwen3-4B-Instruct-2507-Q4_K_M.gguf --lora task.lora.gguf --reasoning off
llama-export-lora -m Qwen3-4B-Instruct-2507-Q4_K_M.gguf --lora task.lora.gguf -o merged.gguf
```

Training data is JSONL, one example per line:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"text": "plain text, every token is trained"}
```

Chats are rendered with the model's chat template (`--chat-template` / `--chat-template-file` override
it) and only the assistant turns are trained, including the template's end-of-turn token. A line is read like an
OpenAI-compatible request to `llama-server`: `content` may also be `null` or a list of `{"type": "text", "text": ...}`
parts, assistant turns may carry `tool_calls` and `reasoning_content`, tool results are `tool` turns, and a `tools` list
on the line is rendered into the prompt as the server does. Tool calls and reasoning are trained in the model's own
format; train reasoning with `--reasoning on` and serve it the same way, since the template decides how a reasoning
block is rendered:

```json
{"tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {...}}}], "messages": [..., {"role": "assistant", "content": null, "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Linz\"}"}}]}]}
```

A line that is not JSON or has neither `messages` nor `text` stops the run with its line number; a chat the template
cannot render is skipped with its line number, a chat without an assistant turn is skipped and counted. Each
assistant turn is trained as the server would have generated it, after the prompt up to that turn: in place in the
whole conversation when that renders the turn and everything before it the same way, otherwise on its own after its
prompt. This happens in agent traces, where templates keep the reasoning of a turn only after the last user message;
the loader logs how many answers it trained on their own after their prompt. The last assistant turn is trained after the generation prompt
exactly as the server renders it (Gemma 4 with reasoning off adds an empty thought channel only there). With
`--reasoning off` the `reasoning_content` of the examples is left out, as the model writes none then.
`LLAMA_FINETUNE_SHOW_MASK=1` prints the start of the data with the trained spans in `[[ ]]` (the first 400 tokens; a number
above 1 sets how many). Any file whose name does not end in `.jsonl` is plain text and trains on every token.

**Train with the `--reasoning` setting you serve with.** The template renders the prompt differently
with thinking on or off (Gemma 4 adds `<|think|>` to the system turn, Qwen changes the generation
prompt), and an adapter trained on one form only partly transfers to the other.

A recorded run of the [appointment task](../examples/training/termine/README.md) (2026-12-13, CUDA archive of
v2026.12.12, one RTX 2060 12 GB, Qwen3-4B-Instruct-2507 Q4_K_M): two epochs in 304 s (shown 20 times faster),
validation loss 0.00001, then the server with `--lora termine.lora.gguf` reaches 100 % exact match on the 100 held-out
examples and answers a new message.

![Terminal: gen_termine.py, llama-finetune with an attention LoRA, eval_termine.py with 100 % exact match, one answer with the adapter](images/term-finetune.svg)

## Options

| Option | Effect |
|---|---|
| `--lora-train-target REGEX` | Create a LoRA pair for every model tensor matching the regex (3D expert tensors get one 3D pair with a slice per expert). All model tensors stay frozen; only the adapter trains. |
| `--lora-train-rank N`, `--lora-train-alpha A` | Rank (default 16) and alpha (default 32); the adapter scale is alpha / rank. |
| `-opt adamw\|sgd`, `-lr`, `-wd`, `--epochs`, `-val-split` | Optimizer (AdamW keeps two moments per trained value), learning rate (default 1e-5), weight decay (default 0), epochs (default 2), share of the data used for validation (default 0.05). |
| `--lr-warmup N` | Raise the learning rate linearly over the first N optimizer steps (default 0). After the warmup the learning rate stays constant unless `-lr-min` is set. |
| `-lr-min X`, `-decay-epochs N` | Lower the learning rate once per epoch, exponentially towards X; X itself is used from epoch N on (with the default N = `--epochs` it is not reached). |
| `--grad-clip N` | Clip the global gradient norm to N (default 1.0, 0 = off). |
| `--early-stop N` | Stop after N epochs without a lower validation loss. The adapter with the best validation loss is always kept as `<adapter>.best` (when there is a validation set: the last `-val-split` share of the windows, not a random sample). |
| `--reasoning on\|off\|auto` | Render chat data as the server does with this setting. |
| `--resume` | Continue a stopped run from the adapter, `<adapter>.opt` (step count, AdamW moments) and `<adapter>.state` (position, learning-rate step, early-stop state). The result is bit-identical to an uninterrupted run. Refuses an adapter with other targets, rank or alpha and an optimizer state that does not match; without `<adapter>.state` it warns and starts from scratch. LoRA only. |
| `--stop-after N` | Stop after N context windows and save everything for `--resume`. With LoRA, SIGINT/SIGTERM do the same after the current window (a second signal exits at once). |
| `--grad-checkpoint` | Gradient checkpointing: only the layer outputs are kept, each layer is recomputed in the backward pass (about one more forward pass; it uses the `l_out-<layer>` tensors of the model graph, so a graph without them trains without checkpointing). `GGML_OPT_CHECKPOINT=1` does the same. Same gradients; Qwen3-4B, `-c 512 -ub 512`, without flash attention, RTX 2060 (2026-10-09): 8.2 → 4.4 GB. |
| `--train-stride N` | Tokens between window starts. Default: the context size for chat JSONL (whole examples are packed into windows, an example that does not fit starts the next window; see [long examples](#examples-longer-than-the-window)), half of it for plain text. A stride below the context size turns the packing off. Resume with the same value. |
| `--checkpoint-every N` | Also save adapter and state every N training ubatches (at the end of a window). |
| `--train-skip-regex REGEX` | Without a LoRA target: train the model tensors not matching the regex directly (see below); ignored with `--lora-train-target`. |
| `GGML_BACKWARD_SKIP_INPLACE=1` | Only for recurrent models whose state ops have no backward (RWKV): other inplace ops, and ops without a backward pass, end the gradient instead of asserting (up to 16 warnings). KV cache writes never need it. |
| `GGML_OPT_PRINT_GRAD_NORM=1\|2` | Log the global gradient norm of every optimizer step (2: also per parameter). |
| `GGML_OPT_LINE_PROGRESS=1` | One progress line per step, for logs. |

Checkpoint files are written to a temporary file and renamed, the position last; an interrupted save
keeps the previous consistent checkpoint.

Full training turns memory mapping off, since it updates the weights in place; LoRA training keeps it, so the base
weights stay in the page cache instead of private memory (a server on the same model file shares those pages).
Training uses an F32 KV cache and disables CPU weight repacking. Flash attention
is on by default on CPU, CUDA and Vulkan (it does not store the attention probabilities of every layer, at the same speed, see
below) and off when another GPU backend is present; `-fa on`/`-fa off` overrides. The CUDA and Vulkan flash attention
backward take head sizes up to 576 with F16/F32 K/V (Gemma 4 global layers: 512, MLA: 576/512); larger heads run it on
the CPU. With `-ngl 0` op offload is turned off,
so the training graph stays on the CPU.

## What gets a gradient

The backward graph is built by ggml from the forward graph. For training on quantized weights the fork
adds or fixes:

- **Frozen quantized matmuls** pass the gradient to their input: `out_prod` with a quantized weight
  (dequantized in row chunks on CUDA), and for MoE experts `MUL_MAT_ID_GRAD_B` (CUDA groups the tokens by
  expert and dequantizes each used expert once). The adapter of an expert gets `MUL_MAT_ID_GRAD_AS`. The
  routing weights get their gradient through a batched `get_rows_back`, including the normalization of the
  selected weights (`CLAMP`, and `DIV`/`SUB` with a broadcast operand).
- **K and V through the KV cache.** Training graphs read the cache with the current ubatch's rows taken
  from `k_cur`/`v_cur` (`ggml_set`), so K, V and the layers below receive the gradient. The rows of
  earlier ubatches of the same window are constants: within a window the gradient is truncated at the
  ubatch boundary (with `-ub` = `-c` it is complete).
- **Gated DeltaNet** (Qwen3.5/3.6/3.8 hybrids and similar): new op `GATED_DELTA_NET_BACK` on CPU, CUDA and Vulkan;
  the recurrent states are recomputed per segment of ~sqrt(n_tokens) tokens from checkpoints. Also `SSM_CONV` and the
  `CONCAT` of the conv state. Raw gate folding is turned off for training.
- **Mamba layers** (Mamba, Mamba-2 and the hybrids built on them: Jamba, Granite hybrid, Nemotron-H, Falcon-H1,
  PLaMo-2): new op `SSM_SCAN_BACK` on CPU, CUDA and Vulkan with the gradients of x, dt, B, C, A and the initial state
  (the GPU kernels recompute the states from checkpoints every ~sqrt(n_tokens) tokens); `SSM_CONV` as above. The scan state at the start of a ubatch comes from the cache and is a
  constant: as with the KV cache, the gradient is truncated at the ubatch boundary. Training graphs read that state
  from a copy, since the forward pass writes the new state into the same cache rows before the backward pass runs.
- **Activations and other ops:** `TANH` (logit soft-capping), `GELU`, `GELU_QUICK`, `GELU_ERF` (through the
  new unary op `ERF`), all GLUs (`SWIGLU`, `GEGLU`, `GEGLU_ERF`, `GEGLU_QUICK`, `REGLU`, `SWIGLU_OAI` of gpt-oss,
  `SWIGLU_CLAMP`) in the split and in the fused (single-tensor, also swapped) form, `ADD_ID` (expert biases),
  `RMS_NORM` on strided views, and the cross-entropy loss with masked rows (positions with an all-zero label get
  no gradient; the loss is the mean over trained tokens).
- **Optimizer:** gradient accumulators are cleared after every step, moments and accumulators live next
  to their parameter (two GPUs), the state is kept per parameter (graphs may differ between ubatches),
  global-norm clipping, save/restore of the AdamW state.
- **Hyper-connections** (`DSV4_HC_PRE`, `DSV4_HC_POST`, Qwen3.8-Flash-Next): backward checked against float64
  gradients; the CPU `ACC` takes a strided first operand.
- **Flash attention** (`-fa on`): `GGML_OP_FLASH_ATTN_BACK` on CPU, CUDA and Vulkan recomputes the softmax from q
  and k instead of storing the attention probabilities (masks, GQA, softcap, ALiBi, sinks).

Not covered: the RWKV and gated linear attention ops have no backward; the rows added by `ADD_ID` (the expert biases
themselves) are not trainable.

## Results

Extracting an appointment from a German message as JSON with a fixed schema: 700 chat examples for
training, 100 held out, greedy decoding through `llama-server`. Runs of 2026-10-08 to 2026-12-11 on 2× RTX 2060 12 GB
unless a row names another GPU or date. Rows with packed windows (and the `same` rows that continue them) ran after the
training speed fixes of 2026-10-09; the other rows (overlapping windows) ran before them, so their times are not
comparable. Data generator, prompts, conventions,
the exact training input, evaluation script and the PyTorch reference are in
[examples/training/termine](../examples/training/termine/README.md).

All 14 evaluated models (the 13 named here and Qwen4-35B-A3B) reach 100 % exact match on the held-out examples, some only after tuning the learning rate or the
number of epochs (the table lists every run, including the ones that stopped below 100 %): Qwen3-4B, Qwen3.5-0.8B, Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen3.6-35B-A3B,
Ternary-Bonsai-2-27B, K2-Horizon-MoVA-36B-A4B, Kolibri-1, Gemma-4-12B, Gemma-4-26B-A4B, gpt-oss-20b, Ministral-3-3B,
Granite-4.0-H-350M (Mamba-2 hybrid, also with Vulkan).
Qwen4-35B-A3B, trained on two 12 GB GPUs with windows of 128 tokens, reaches 100 % (94 % before the Gated DeltaNet
gradient fix of 2026-12-09).
This is one task (structured extraction); it shows that training works on these architectures, not how well it
generalizes to other tasks. Most runs used CUDA, the CPU and Vulkan rows say so; rows marked RTX 5090 or RTX PRO 6000
ran on rented cloud GPUs. Training on the CPU alone and with Vulkan reaches 100 % as well (Qwen3.5-0.8B; with Vulkan
also Granite-4.0-H-350M, on the CPU also Qwen4-35B-A3B on the `klassen` task); Vulkan takes 1.23 to 1.8 times the time of CUDA on the same
GPU ([known issues](#known-issues)).

| Model | Setup | Time | Exact match before → after | Validation loss / accuracy |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 Q4_K_M | attention q/k/v/o, rank 16, AdamW 2e-4, 2 epochs | 28 min | 0 % → **100 %** | 1.27 / 88.9 % → 0.131 / 98.0 % |
| same, merged with `llama-export-lora` | | | **100 %** | perplexity equal to `--lora` |
| Gemma-4-12B Q4_K_M | attention q/k/v/o, rank 16, AdamW 5e-5, 1 epoch, `--reasoning off` | 28 min | 0 % → **94 %** | 0.080 / 97.8 % |
| same, trained with thinking on, served with it off | | 29 min | 0 % → 73 % | 0.109 / 97.0 % |
| same, packed windows, prompt as rendered by the server, 1 epoch / 3 epochs | | 15 min / 47 min | 0 % → 98 % / 99 % ("3.5.2027" read month first) | 0.0004 / 0.00001 |
| same, AdamW 1e-4, 2 epochs / attention + MLP 5e-5, 2 epochs (1× RTX 5090) | | 20 min / 19 min | 99 % / 99 % ("12.10 Uhr" → 10:12 / "3.5.2027") | |
| same, AdamW 1e-4, 3 epochs / attention + MLP, AdamW 1e-4, 2 epochs (1× RTX 5090) | | 30 min / 19 min | 0 % → **100 %** / **100 %** | 0.0007 / 0.00002 |
| Qwen3.6-35B-A3B IQ2_XXS (MoE, Gated DeltaNet) | routed experts only, rank 2, AdamW 2e-4, 1 epoch, `--reasoning off` | 82 min | 0 % → **89 %** | 0.217 / 95.8 % |
| same, with the gradient of the expert weight normalization (CLAMP/DIV fix) | | 83 min | 0 % → 86 % | 0.196 / 96.0 % |
| same, whole examples per window (packed, `-c 512`), 1 epoch | | 43 min | 0 % → 95 % | 0.004 / 99.9 % |
| same, 2 epochs | | 86 min | 0 % → 99 % (the miss: "7 Uhr" read as 19:00) | 0.0006 / 99.98 % |
| same, 3 epochs (1× RTX 5090) | | 30 min | 0 % → **100 %** | 0.0003 |
| experts + attention q/k/v/o, rank 2, 2 epochs (1× RTX 5090) | | 20 min | 0 % → **100 %** | 0.00006 |
| same, again with the gradient fixes of 2026-12-09 (2× RTX 2060 12 GB, 2026-12-10) | | 87 min | 0 % → **100 %** | 0.00001 |
| Qwen3.5-0.8B Q8_0 (Gated DeltaNet) | attention + GDN projections, rank 16, 1 epoch | 10 min | not recorded | 0.042 / 99.1 % |
| Qwen3.5-0.8B Q8_0 (Gated DeltaNet), attention + GDN projections, rank 16, AdamW 1e-4, 2 epochs, packed (1× RTX 5090) | | 51 s | 0 % → **100 %** | 0.00006 |
| same, CPU only (`-ngl 0`, 84 threads of a Xeon E5-2699 v4) | | 84 min | 0 % → **100 %** | 0.00028 |
| same, Vulkan (1× RTX 2060 12 GB, 2026-12-09, with the training fixes of that day) | | 15 min | 0 % → **100 %** | 0.00006 |
| Ternary-Bonsai-2-27B PTQ1_0 (ternary, Gated DeltaNet), same setup, `--grad-checkpoint` (1× RTX 5090) | | 10 min | 0 % → **100 %** | 0.00002 |
| Qwen3.8-27B UD-Q4_K_M (dense, Gated DeltaNet), same setup, `--grad-checkpoint` (1× RTX 5090) | | 6 min | 0 % → **100 %** | 0.00001 |
| same, again with the gradient fixes of 2026-12-09 (2× RTX 2060 12 GB, 2026-12-10) | | 46 min | 0 % → **100 %** | 0.00001 |
| Qwen3.8-Flash-Next UD-IQ1_S (qwen4exp: MoE, Gated DeltaNet, hyper-connections, sparse attention indexer, 72.5 GB), same setup, `--grad-checkpoint` (1× RTX PRO 6000 96 GB) | | 15 min | 0 % → **100 %** | < 0.00001 |
| Qwen4-35B-A3B UD-IQ4_XS (qwen4exp, 32 GB in two shards), same setup, `-c 128 -ub 128 --grad-checkpoint`, adapter of epoch 1 (2× RTX 2060 12 GB; `-c 256` does not fit) | | 69 min | 0 % → 94 % (all misses: "Ort: Baden (im Gemeindeamt)" kept in parentheses) | 0.0012 |
| same, again on 2026-12-09 with the Gated DeltaNet gradient fix of that day (epoch 1 and epoch 2 both 100 %; before: 94 % and 82 %) | | 70 min | 0 % → **100 %** | 0.00001 |
| Gemma-4-26B-A4B UD-IQ2_XXS (MoE), attention q/k/v/o, rank 16, AdamW 5e-5, 2 epochs, packed (1× RTX 5090) | | 6 min | 0 % → 99 % ("12.10 Uhr" → 12:00) | 0.0001 |
| same, AdamW 1e-4 (1× RTX 5090) | | 10 min | 0 % → **100 %** | 0.00006 |
| Granite-4.0-H-350M Q8_0 (Mamba-2 hybrid) | attention q/k/v/o + `ssm_in`/`ssm_out`, rank 16, AdamW 2e-4, 2 epochs, packed (1× RTX 2060, 2026-12-11) | 100 s | 0 % → **100 %** | 0.00005 / 100 % |
| same, Vulkan (1× RTX 2060) | | 182 s | 0 % → **100 %** | 0.00005 / 100 % |
| Ministral-3-3B Q4_K_M | attention q/k/v/o, rank 16, AdamW 1e-4, 1 epoch | 10 min | 0 % → **100 %** | 0.078 |
| same, packed windows, 1 epoch / 2 epochs (1× RTX 5090) | | 18 s / 31 s | 0 % → 99 % / **100 %** | 0.0002 / 0.00005 |
| gpt-oss-20b MXFP4 | attention q/k/v/o, rank 16, AdamW 1e-4, 1 epoch | 26 min | 0 % → **100 %** | 0.062 |
| same, packed windows (1× RTX 5090) | | 138 s | 0 % → **100 %** | 0.00003 |
| K2-Horizon-MoVA-36B-A4B Q3_K_M (MoE, routed value experts) | attention q/k/o, rank 16, AdamW 1e-4, 1 epoch, `--reasoning off` | 39 min | 0 % → **100 %** | 0.130 / 96.0 % |
| same, packed windows, `--grad-checkpoint` | | 19 min | 0 % → **100 %** | 0.0002 / 100 % |
| Kolibri-1 Q3_K_S (78B MoE, 31.5 GiB, experts of 32 layers in RAM) | attention, rank 16, AdamW 1e-4, 1 epoch on 300 examples, `--reasoning off` | 4 h 13 min | 0 % → **99 %** | 0.165 / 95.4 % |
| same, packed windows, all 700 examples, model fully in VRAM (1× RTX PRO 6000 96 GB), 1 epoch / 2 epochs | | 4 min / 8 min | 0 % → 99 % / **100 %** | 0.0001 / 0.00001 |

Short runs (60 windows, attention LoRA) also converge on Gemma-4-26B-A4B, Qwen3.8-27B and
Ternary-Bonsai-2-27B (PTQ1_0). In these early runs (2026-10-08, before packed windows) Gemma 4 diverged at 1e-4 and
trained at 5e-5; with packed windows 1e-4 trains Gemma-4-12B and Gemma-4-26B-A4B to 100 % (table above).

**Long context** (Qwen3-4B, peak memory): without flash attention `-c 4096 -ub 512` takes 18.7 GB,
`-c 8192 -ub 256` 19.2 GB and `-c 16384 -ub 128` 23.0 GB, because every layer keeps its attention
probabilities. With `-fa on`, `-c 4096 -ub 512` takes 9.8 GB on an RTX 2060 and 10.1 GB on an RTX 5090
(−48 %). A whole window in one ubatch (`-ub` = `-c`, so that the gradient is not cut at ubatch boundaries) is limited by
the stored activations of all layers; `--grad-checkpoint` keeps only the layer outputs. On a 12 GB RTX 2060:
`-c 2048 -ub 2048` runs out of memory without it and takes 9.1 GB with it; `-c 3072 -ub 3072` fits with
`--grad-checkpoint -fa on` (12.0 GB). On a 32 GB RTX 5090, `-c 4096 -ub 4096 --grad-checkpoint` takes 15.6 GB and
`-c 8192 -ub 8192 --grad-checkpoint` 28.0 GB (13 s per window). Logits are computed only for positions with a trained label, which keeps
the output projection (n_vocab per position) small for chat data. An out-of-memory training graph stops with a
message.

The CUDA flash attention backward runs on cuBLAS GEMMs (per block of query rows: S = K^T Q, dP = V^T dO,
dV += dO P^T, dQ = K dS, dK += Q dS^T), so `-fa on` is no slower than the non-flash path. First training step on an
RTX 2060 (Qwen3-4B, including setup): `-c 2048 -ub 2048 --grad-checkpoint` 16 s (non-flash 17 s), `-c 3072 -ub 3072
--grad-checkpoint` 20 s, `-c 4096 -ub 512` 23 s (the first, row-wise kernel: 33 s, 58 s, 82 s;
`GGML_CUDA_FA_BACK_NAIVE=1` still selects it). The flash attention forward rounds Q/K/V to F16: the first-step
loss differs from the non-flash path by 0.7 % on the CPU backend (Qwen3-4B) and by 1–2 % on CUDA.

**Compared with PyTorch QLoRA** (same model, data, LoRA setup — attention q/k/v/o, rank 16, AdamW 2e-4,
warmup 20, 2 epochs — and the same exact-match metric on the 100 held-out examples). The schedules differ: PEFT
decays the learning rate linearly to 0 and trains batches of 4 examples, llama-finetune keeps it constant after the
warmup and trains windows of the context size:

| System | | Exact match | Training time | Peak memory |
|---|---|---|---|---|
| 1× RTX 2060 12 GB | llama-finetune, Qwen3-4B Q4_K_M, packed windows (2026-10-09) | 100 % | 321 s | 7.2 GB |
| | llama-finetune, overlapping windows, flash attention | 100 % | 509 s | 7.2 GB |
| | llama-finetune, overlapping windows, without flash attention | 100 % | 513 s | 8.3 GB |
| | llama-finetune, before the fixes of 2026-10-09 | 100 % | 1585 s | 8.2 GB |
| | PyTorch + PEFT + bitsandbytes, nf4 | 100 % | 260 s | 10.5 GB |
| 1× RTX 5090 32 GB | llama-finetune, Qwen3-4B Q4_K_M, packed windows (2026-10-09) | 100 % | 54 s | 7.8 GB |
| | llama-finetune, before the fixes of 2026-10-09 | 100 % | 396 s | 20.3 GB |
| | PyTorch + PEFT + bitsandbytes, nf4 | 100 % | 102 s | 11.0 GB |

The adapters are equally good. Profiling the 2060 run showed where llama-finetune lost time: 108 `ACC` nodes of
the backward pass ran on the CPU (strided operand not supported by the CUDA kernel), the input gradient through
the quantized weights ran as f32 SGEMM without tensor cores, and the dense labels (311 MB per window) were copied
from host memory on every step. With these fixed (CUDA `ACC` for strided and permuted operands, `out_prod` on
f16 tensor cores with power-of-two scaling of the gradient, labels kept on the device) the same run takes 513 s
instead of 1585 s (3.1×). The remaining factor of about 1.6 was the data layout: windows overlapped by half (every token
trained twice per epoch), while PyTorch trains each example once. Chat examples are now packed whole into
non-overlapping windows (16 % padding), which takes 321 s, 1.2× the PyTorch time, at the same accuracy. In a step
the GPU is busy almost all the time; 48 % of the kernel time is the quantized forward matmul (MMQ) and the f16
GEMM of the input gradient. On an RTX 5090 the same run takes 54 s (82 ms per step), half the PyTorch time (102 s); there the
per-step overhead that the fixes removed had dominated (396 s before).
`LLAMA_TRAIN_TIMING=1` prints the time per step by phase.

**Models larger than VRAM.** Experts can stay in host memory (`-ot ...=CPU`); pass `--no-op-offload`,
otherwise the scheduler copies every host expert the training graph uses to the GPU at once. The host
experts then run forward and backward on the CPU (Kolibri-1 Q3_K_S, 31.5 GiB, experts of 32 of 50 layers in
host memory: ~52 s per 256-token window). Use `--checkpoint-every` for such runs: a run without checkpoints loses
all progress when it is interrupted; `--checkpoint-every 20` keeps a resumable checkpoint every 20 training ubatches. Serve
the adapter with the same placement (`-ot` for the host experts, small `-ub`): `--lora` adds compute buffers
that an automatic placement made without the adapter does not reserve.

## More tasks

The appointment task above shows that training works on many architectures, but it is a single kind of task. Five more
tasks check other skills, each with a fixed metric and nothing a base model can know already (invented facts, own labels
and formats); the generator (`gen_tasks.py`), the evaluation (`eval_tasks.py`) and `run_task.sh BIN_DIR MODEL TASK
OUT_DIR`, which trains and scores one task, are in [examples/training/tasks](../examples/training/tasks/run_task.sh):

| Task | Skill | Test |
|---|---|---|
| `klassen` | classification: a citizen's request to one of 12 departments | keyword pairs never seen together in training, in phrasings never trained |
| `werkzeug` | tool calls: one of 4 functions with normalized arguments (dates, times, fixed values), the tools in the request | the first tool call has the expected name and arguments |
| `mehrturn` | name, town, customer number and request over three user turns in varying order, then a summary as JSON | the summary equals the expected object |
| `denken` | an invoice total with 20 % VAT, the steps as reasoning (`--reasoning on`) | the answer line equals the expected total |
| `wissen` | 30 invented products with 4 facts each, trained with 4 question phrasings per fact | the 2 phrasings never trained; the answer contains the value |

Each run also measures how far the adapter moves the model on general text: the KL divergence to the base model on
wikitext-2 (lower keeps more of the base model).

Results of 2026-12-09, exact or contained answer on the held-out test set before → after training, and the KL
divergence of the adapter to the base model on wikitext-2 (KLD). LoRA rank 16, AdamW 1e-4, 2 epochs, windows of 512 tokens
(1024 for `werkzeug`), attention and Gated DeltaNet projections; Granite also the experts. `wissen` used windows of 128
tokens, 6 epochs and AdamW 2e-4. CUDA on an RTX 3060 (small models) and an A40 48 GB (large models), Vulkan on an RTX 2060.

| Model | Backend | `klassen` | `werkzeug` | `mehrturn` | `denken` | `wissen` |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B Q8_0 | CUDA | 0 → 99 % (0.09) | 39 → 99 % (0.01) | 0 → 100 % (0.07) | 0 → 86 % (0.07) | 2 → 9 % (2 epochs) |
| Qwen3.5-0.8B Q8_0 | Vulkan | 0 → 100 % (0.09) | 39 → 100 % (0.01) | 0 → 100 % (0.07) | 0 → 89 % (0.06) | 5 → 92 % (0.63) |
| Granite-3.1-1B-A400M Q8_0 (MoE) | CUDA | 0 → 100 % (0.09) | ¹ | 0 → 100 % (0.07) | ² | 1 → 14 % (2 epochs) |
| Granite-3.1-1B-A400M Q8_0 (MoE) | Vulkan | 0 → 100 % (0.06) | ¹ | 0 → 100 % (0.06) | ² | |
| Qwen3-4B-Instruct-2507 Q4_K_M | CUDA | 13 → 100 % (0.006) | 81 → 100 % (0.003) | | | |
| Qwen3-4B-Instruct-2507 Q4_K_M | Vulkan | 14 → 100 % (0.006) | 81 → 100 % (0.003) ⁵ | 2 → 100 % (0.004) | 0 → 90 % (0.016) | 2 → 93 % (0.12) |
| Qwen4-35B-A3B UD-IQ4_XS | CUDA | 26 → 100 % (0.09) | 86 → 100 % (0.04) ⁴ | 13 → 100 % (0.08) | 37 → 100 % (0.10) | 0 → 99 % (1.04) |
| Qwen4-35B-A3B UD-IQ4_XS | CPU | 28 → 100 % (0.08) ⁶ | | | | |
| Qwen3.6-35B-A3B UD-Q4_K_M | CUDA | 26 → 100 % (0.03) | 97 → 100 % (0.01) | 9 → 100 % (0.03) | 27 → 100 % (0.04) | 6 → 97 % (0.43) |
| Gemma-4-26B-A4B-it UD-Q4_K_M | CUDA | 42 → 100 % ³ | 98 → 100 % ³ | 1 → 100 % ³ | 99 → 99 % ³ | 1 → 48 % ³ |
¹ The Granite 3.1 template does not render the tool calls of an assistant turn; `llama-finetune` skips such examples
with a warning (it trained an empty answer before 2026-12-09). ² The template drops the reasoning block; only the answer
line would be trained. ³ No KL divergence: the instruction-tuned Gemma 4 models predict raw wikitext very poorly already
(perplexity about 440 for the 12B and 19,000 for the 26B model, the same with upstream llama.cpp), so the measure says
nothing about them. On `wissen` the validation loss stayed at 0.16 (Qwen 0.04): with LoRA on attention only, Gemma 4
learns new facts slowly; add the feed-forward or expert weights and more epochs for facts.
⁴ Windows of 1024 tokens with a physical batch of 256 (`-ub 256`): the training graph of 1024 at once did not fit
in the 46 GB of the card.
⁵ One epoch (stopped after the first; the validation loss was 0.00001).
⁶ CPU only, one epoch, 84 threads of a Xeon E5-2699 v4: 1.5 h of training, the same accuracy as with CUDA and a similar KL divergence
(0.08 against 0.09).

What the runs show:

- Behavior and format (a label, a tool call, a JSON summary after several turns, a reasoning layout) are learned in two
  epochs on every model, and the adapter moves the model little on general text (KLD 0.003-0.1).
- `denken` is limited by the model, not by training: the steps are trained on the 0.8B model as well, it then gets the
  arithmetic of 11-14 % of the invoices wrong, Qwen3-4B of 10 % (a wrong product or sum in the steps, once the VAT
  rounding off by a cent); the 35B models reach 100 %.
- New facts take far more steps, and they cost: with the recipe that reaches 99 % on Qwen4-35B-A3B the perplexity of
  wikitext-2 doubles (8.0 → 16.9). On Qwen3.5-0.8B the trade-off is direct (wikitext-2 perplexity of the base model 19.1):

  | Recipe | Facts | Perplexity | Same top token |
  |---|---|---|---|
  | 6 epochs, AdamW 2e-4 | 92 % | 31.8 | 71 % |
  | same, with the same amount of general text (wikitext-2 train, 209 pieces of 400 characters) | 78 % | 81.5 | 49 % |
  | 3 epochs, AdamW 1e-4 | 27 % | 25.7 | 80 % |

  A small fixed share of general text made it worse here: the model learns those pieces by heart. Mixing in general
  data needs much more of it and more variety than the facts themselves. Train facts on a copy of the model whose
  general quality may drop, and measure the KL divergence before using the adapter for everything else.


## Examples longer than the window

Packed examples share their window: an example attends to the examples before it in the same window. An example longer
than the window starts a window of its own, and every further window of it begins with the example's prompt (its
untrained tokens before the first trained one, at most half a window) and the quarter window of tokens just before its
new part, both untrained. Every trained token is trained once and sees the prompt it answers. The loader warns with the
number and length of such examples and the context that would hold them whole; a whole example in one window
(`-c` at least its length, with a smaller `-ub` if the memory is short) is still better.

Measured on a list task with mixed lengths (Qwen3.5-0.8B Q8_0, attention LoRA rank 16, 600 short and 200 long
examples, 3 orders of the training data, 80 short and 120 long test lists, 4× RTX 4090 rented cloud GPUs, 2026-12-08),
share of correct list entries on the long lists (mean, range):

| Layout | Correct entries |
|---|---|
| window 512, long examples split without their prompt (before) | 93.3 % (84.8–98.7) |
| window 512, long examples only moved to the start of a window | 91.8 % (77.1–99.6) |
| window 512, prompt repeated in every further window (now) | 99.3 % (98.8–99.96) |
| window 2048, every example whole, packed | 99.6 % (99.2–99.96) |
| window 2048, every example whole, one per window | 99.7 % (99.7–99.9) |

Packing did not change the result measurably; whole lists exactly right vary a lot between orders of the data (65–97 %
for the same layout), so the entries are the steadier measure.

## How it was checked

- `test-backend-ops grad` (numerical gradients) for every new or changed backward, `test-backend-ops`
  CPU vs. CUDA for the new kernels, `test-opt` (AdamW and SGD).
- Gated DeltaNet backward against a float64 reference: relative error 1–2e-7, across segment
  boundaries, shared q/k heads, per-row gates and the final-state gradient.
- Whole models: the gradient of a LoRA step on the CPU matches CUDA exactly on small F32/Q8 models (after the
  `rms_norm_back` fix). On a large 4-bit MoE model (Qwen4-35B-A3B UD-IQ4_XS, 2026-12-08) the first-step gradient norm
  differs by up to 40 % between any two backends, including two different GPUs with the same code: tiny rounding
  differences flip the expert choice of close calls. The losses of 20 steps agree within 1–2 %. An SGD step along the gradient lowers the loss by 0.85–0.92 of the first-order prediction on
  F32/Q8 models. On Q4/IQ2 models the quantized activations make the loss of a window jitter by
  ±0.02–0.1 under tiny weight changes, so such steps only confirm the direction there.
- Flash attention backward: `test-flash-attn-back` against float64 central differences of a float64
  forward (norm-relative error ~1e-7, GQA, sequences, softcap, ALiBi, sinks, no mask, DV != DK), CPU vs. CUDA
  in `test-backend-ops` on Turing (RTX 2060) and Blackwell (RTX 5090); a training step with `-fa on` matches
  the non-flash gradient norm within 0.5–1.4 % (the flash attention forward rounds K/V to F16).
- Resume: stopping (`--stop-after`, SIGTERM, within and across epochs) and resuming gives a bit-identical
  adapter with SGD and with AdamW + warmup.
- Regression run 2026-10-12 (after the KV cache and scheduler changes of that day, 2× RTX 2060): gpt-oss-20b,
  Gemma-4-12B and Ministral-3-3B give bit-identical loss and gradient norms over 60 steps compared with the previous
  build; Qwen3.5-0.8B and Qwen3.6-35B-A3B (Gated DeltaNet) differ by 0.2–0.3 % in the final loss. All train normally.

## Known issues

- **Two results are from before the gradient fixes of 2026-12-09:** Ternary-Bonsai-2-27B and Qwen3.8-Flash-Next were
  not trained again after them ([status](status.md#cuda-training)).
- **Packed windows are not isolated:** the examples packed into one window attend to the examples before them, and the
  recurrent state of Gated DeltaNet layers carries over from one example to the next. On the list task this did not
  change the result measurably ([long examples](#examples-longer-than-the-window)).
- **Vulkan:** 1.23 to 1.8 times slower than CUDA on an RTX 2060 (Qwen3.5-0.8B, LoRA, 512 tokens per step: 0.51 s against
  0.41 s, to be re-measured; Granite-4.0-H-350M 182 against 100 s for the whole run; 5 times before 2026-12-11, when the Gated DeltaNet backward used one workgroup per head, the input
  gradients of the matrix products, against the quantized weights, ran in a kernel with one value per thread and the
  flash attention backward took one query row per subgroup). Vulkan and CUDA both
  multiply the input gradients on the tensor cores in scaled f16 now; the flash attention backward uses f32 matrix
  products over blocks of query rows. Until 2026-12-09 the matrix products
  of f32 tensors (LoRA matrices, gradients) used half-precision activations; on a MoE model this tipped close expert
  choices of the router. Granite-3.1-1B-A400M (MoE) trains to the end with Vulkan since then, with the results of
  CUDA ([more tasks](#more-tasks)); the Gated DeltaNet
  backward runs on the GPU for head sizes 16, 32, 64 and 128 (on devices with subgroup arithmetic) since 2026-12-11. Before 2026-12-09
  Vulkan training also gave the positions without a label (the prompt) a gradient, which made its updates many times
  too large ([changelog](../CHANGELOG.md)).

## Training without LoRA

Without `--lora-train-target`, the model tensors themselves are trained, except those matching
`--train-skip-regex` (for example `'blk\.'` trains `output_norm` and, if it is F32, `output`; `token_embd` is never
trained, and only F32 tensors are). The
trained model is written back as a GGUF (`LLAMA_SAVER_ALLOW_UNTESTED=1` for architectures the saver has
not been checked with). Quantized tensors cannot be trained this way.

## Experimental

`--qat-target-quant TYPE` wraps the LoRA delta (the scaled B·A·x added to the output of the frozen weight) in a
fake-quantization op: each row is quantized to TYPE and dequantized again, and the backward pass hands the gradient
through unchanged (straight-through estimator), so that the adapter sees the quantization error of the target type.
TYPE needs a CPU quantizer (not the IQ1, IQ2 and IQ3 types), and the output size of every trained tensor must be a
whole number of TYPE blocks (32 values for `q4_0` to `q8_0` and `iq4_nl`, 256 for the K-quants). CUDA runs the op for
`q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0` and `iq4_nl`, Vulkan for these and `q1_0`, `q2_0`; the K-quants, `iq4_xs` and
the TurboQuant types have no quantizer on these GPUs and run the op on the CPU, with a copy to and from the GPU for
every LoRA pair. QAT has not been validated in training.

## History

In the [changelog](../CHANGELOG.md) (MoE LoRA from 2026-05, the full fine-tuning work from 2026-10-07).
