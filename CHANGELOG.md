# Changelog

## 2026-12-22

- **Mistral 5 Nano runs** (NemoChonk-Nano-95B-A7B, architecture `nemochonk`): its tokenizer, the gated delta product
  layers, the hyper-connections, sparse attention over the indexer selection and the built-in MTP head with a rollback of
  the recurrent state. On two RTX 2060 with the `UD-IQ2_XXS` GGUF and four expert layers on the CPU: prompt 319 t/s at
  512 tokens and 367 t/s at 2048, decoding 43 t/s, and 49.8 t/s with the MTP head (`--draft-max 2`, a code task, 88.7 %
  of the drafts accepted). The MTP head runs when it is part of the model GGUF; the GGUF repos ship it as a separate
  `mtp-*.gguf`, loading that file next to the model is planned. Its kernels run on CUDA and Vulkan
  ([models.md](docs/models.md#mistral-5-nano-nemochonk)).
- **Prompt processing of mixture of experts models is 2.5 to 15 % faster on CUDA.** The matmul of quantized weights
  picks its tiles per GPU architecture and lays out the tokens of the experts as one list of tiles, so the expert
  matrices of a batch run 1.3 to 2.8 times as fast (512 experts, 10 used, IQ2/IQ1 types, RTX 2060). Qwen3.6-35B-A3B
  `IQ2_XXS` on one RTX 2060: 1491 instead of 1313 t/s at 512 tokens; Qwen4-35B-A3B `IQ2_XXS` with six expert layers on
  the CPU: 923 instead of 859 t/s at 2048 tokens; Mistral 5 Nano on two RTX 2060: 367 instead of 346 t/s at 2048 tokens.
  Decoding and perplexity are unchanged.
- **Experts in system RAM:** the CPU multiplies K-quant and IQ weights in tiles at larger batches; a perplexity pass of
  Mistral 5 Nano with four expert layers on the CPU and `--no-op-offload` takes about a quarter less time.
- **GGUFs with the architecture `bienenelfe1`** (Kolibri-1 under its current name) load next to `kolibri1`.

## 2026-12-13

- **llama-tq runs on a DGX Spark.** Built from source for `121a-real` (GB10, arm64, CUDA 13.0), every TurboQuant,
  matrix and flash-attention case of `test-backend-ops` passes, also the flash-attention backward, and LoRA training
  reaches 100 % on the appointment task ([benchmarks](docs/benchmarks/README.md#dgx-spark)).
- **The benchmark script reads more machines correctly.** `bench-report.sh` names every core type of an ARM CPU with
  the right core count, shows memory shared with the CPU instead of `[N/A]` and marks a build without git info.
- **The web UI has its own page** ([web-ui.md](docs/web-ui.md)): start, chat, agent mode with the working folder and
  tool permissions, access from other machines and defaults.
- **The docs show five recorded terminal runs**: the release archive with a TurboQuant cache, the benchmark script,
  the KV cache types at 32k, LoRA training and 512k context on one RTX 2060.

## 2026-12-12

- **Vulkan with `-sm tensor`: prompt processing 2.4 times as fast** on two GPUs with a mixture of experts model (Qwen4-35B-A3B,
  two RTX 2060: 920 instead of 384 t/s, decoding 44.8 instead of 39.7 t/s). The all-reduce now runs after the experts'
  outputs are summed, as it already did with CUDA, instead of on every expert's output.
- **Longer contexts on one GPU for Qwen4-35B-A3B.** The indexer cache of the sparse attention follows a quantized
  attention cache in `q8_0` (before: always f16, as large as the attention cache itself): 680 instead of about 1280 MiB
  at 256k, perplexity and the long-context needle tests unchanged. 512k now fits one RTX 2060 12 GB.
- **MXFP4 weights dequantize 1.5 to 3.3 times faster on CPUs with AVX2** (contributed by Denis Konovalov). These CPU
  ops take about half of the CPU time of a gpt-oss LoRA run. A gpt-oss-20B LoRA run on the CPU only (Xeon E5-2697 v4,
  18 threads) takes 23:10 instead of 30:37 (1.32 times as fast) with the same loss and accuracy, one run each. CPUs
  without AVX2 keep the scalar code.
- **A UI served with `--path` loads again when an API key is set.** Its files answered 401. The tools of a tools
  runtime over SSH or in a container resolve `~` and `~/…` in paths and in the working folder.
- **The web UI has llama-tq's own look (experimental).** It takes the colours of the project's website, the pixel face
  as logo and favicon and the Geist typeface, with filled bubbles for your own messages, a floating chat form, status
  cards for tool permissions and settings as grouped lists, on the desktop as on the phone. Motion runs only where the
  system allows it.
- **The benchmarks compare llama-tq with other engines** on Qwen4-35B-A3B: with the same model files on two RTX
  2060, and with each engine's own setup for a 12 GB card on one ([benchmarks](docs/benchmarks/README.md#against-other-engines-two-gpus)).

**Known issues**

- GGUFs with the architecture `bienenelfe1` do not load yet: upstream llama.cpp renamed the Kolibri-1 architecture
  (`kolibri1`) to `bienenelfe1` on 2026-12-10. GGUFs with `kolibri1` keep working.

## 2026-12-11

- **Training on several GPUs: up to 3.6 times faster with CUDA.** The loss, the accuracy counts and the gradient of the
  outputs now run on the GPU that holds the output projection; before, every step copied the logits, the labels and
  their gradient between the GPUs (3 × 508 MB for Qwen3.5-0.8B at 512 tokens). A LoRA step on two RTX 2060 takes
  0.44 s instead of 1.6 s, and its loss equals the one-GPU run.
- **Training steps about 5 % faster on every backend.** The scheduler no longer clears arrays of millions of entries
  when a training step switches between its forward, gradient and optimizer graphs.
- **CUDA: Gated DeltaNet backward 1.2 times faster and deterministic.** Sixteen columns per block with sums in a fixed
  order, written to per-block slices instead of atomics when they fit (Qwen3.5-0.8B LoRA step 0.47 → 0.44 s); training
  runs now give the same losses on every run.
- **Vulkan: flash attention backward ten times as fast, input gradients on the tensor cores up to 1.6 times faster.**
  The attention backward runs in f32 matrix products over blocks of query rows, as on CUDA (20 → 2.0 ms for a layer of
  8 query heads of 256 at 512 tokens); the products with the quantized weights use 128 x 64 tiles, vector loads and
  prefetch (Qwen3.5-0.8B LoRA step 0.64 → 0.53 s, CUDA 0.44 s).
- **Training of Mamba layers on the GPU.** The backward pass of the state space scan (`SSM_SCAN_BACK`) has CUDA and
  Vulkan kernels; before, every training step copied it to the CPU. A Mamba-2 hybrid (Granite-4.0-H-350M) learns the
  test task to 100 % exact match on both backends.
- **CPU: the trellis TurboQuant caches encode 3.5 times faster with AVX2.** The Viterbi DP of the encoder computes eight
  butterflies per vector with the operations of the scalar loop, so the blocks stay identical to the CPU reference and
  the GPU encoders. Decoding with `ktq3`/`vtq3` and the cache on the CPU (Qwen3.5-0.8B at 4k, 3 threads): 34.6 → 60.3
  t/s, `q8_0` 72.7.
- **Vulkan on Turing GPUs: decoding up to 5 % faster.** For one token, `q8_0` and `iq4_xs` products and the `q4_K` expert
  products use the integer dot product path (with the activations in q8_1, as CUDA does), and `iq4_xs` reads four rows
  per workgroup (Qwen4-35B-A3B on two RTX 2060: 46.6 → 49.1 t/s; a dense `iq4_xs` product 59 → 44 µs).
- **Vulkan fine-tuning about 3.5 times faster** (Qwen3.5-0.8B LoRA on an RTX 2060: 2.3 → 0.64 s per step of 512 tokens,
  CUDA 0.48 s; the losses follow CUDA). The Gated DeltaNet backward gives each column of the state its own subgroup
  and a head several workgroups instead of one (31 → 5.6 ms per layer). The input gradient of a matrix product against
  quantized weights (`out_prod`) runs on the cooperative matrices with the gradient scaled to f16, as on CUDA, and the
  f32 kernel for the other operands computes 8 × 8 values per thread instead of one (together 8.5 times faster).
- **Vulkan fine-tuning runs the Gated DeltaNet backward of heads smaller than the subgroup on the GPU** (head size 16
  on NVIDIA); these went to the CPU before.
- **Vulkan `-sm tensor` sums the partial results through host memory.** The Vulkan backend had this all-reduce, but
  the split backend did not find it, so every sum went through generic copies (Qwen4-35B-A3B on two RTX 2060,
  prompt / decoding: 161 / 16.2 → 352 / 39.4 t/s; `-sm layer` 846 / 46.3).
- **Vulkan: perplexity and outputs match CUDA again when a decode call holds several ubatches.** The Vulkan backend
  copies a split input from host memory asynchronously and reads it only when the copy runs. The result of a CPU split
  (the token embeddings, for example) could be overwritten by the next ubatch before that, so later ubatches computed
  with the embeddings of other tokens (Qwen4-35B-A3B, `-b 4096 -ub 512`: perplexity 6.77 → 6.09, CUDA 6.09; speed
  unchanged). The scheduler now waits for such copies before the split runs. One ubatch per call, as in most chat
  requests, was not affected.

## 2026-12-10

- **Qwen4: prefill at long context as fast as at short context again.** The sparse attention split a 512-token ubatch
  into chunks from about 64k cells on, to bound the size of its selection masks; with two GPUs the chunked graph kept
  them from computing at the same time (64k prefill with `-sm layer`: 691 → 976 t/s, `-sm tensor`: 751 → 895 t/s, two
  RTX 2060). A ubatch of 512 tokens now stays whole up to 128k cells; the compute buffer grows by up to about 130 MiB
  per GPU at 128k.
- **CPU decoding with the trellis and `_3s` TurboQuant caches 1.3 times faster** (Qwen3.5-0.8B at 4k context,
  `ktq3`/`vtq3`: 11.0 → 14.6 t/s, `q8_0` 20.6; flash attention for one token 1.8-2 times faster, 1.7 times the time of
  `q8_0`). The 4 exact values of a `ktq*_3s` block are separate terms of the K dot product instead of being folded into
  the rotated row, the trellis V decoder reads a table premultiplied by its scale (same values as `to_float`), and the
  threads split the blocks when a decoded token writes a trellis cache row. The query heads of a KV head no longer
  write their partial results into cache lines that neighbouring threads write too, which also makes the codebook
  types (`ktq2_1`/`vtq2_1`: 19.2 → 21.1 t/s) as fast as `q8_0`. The reference path of `test-backend-ops` reads
  TurboQuant K and V through `vec_dot` and `to_float`, so the CPU decoders are now compared with them. Still slower
  than `q8_0`: each decoded token runs the Viterbi encoder for its new trellis blocks.
- **CUDA: `iq4_nl` and `mxfp4` data converted to f32 no longer writes past its end.** The conversion handled 256 values
  per thread block and rounded the block count up; data whose size is not a multiple of 256 values got values written
  behind it. Weights are such multiples, so this showed only with the fake quantization of small tensors.
- **The scheduler copies the host inputs of a CUDA split asynchronously** and no longer synchronizes on every reused graph
  with pipeline parallelism; a peer copy waits for the destination GPU instead. Results are unchanged (perplexity
  identical with `-sm layer`, `-sm tensor` and one GPU).
- **Builds with the RPC backend compile again.** The op count check of the RPC protocol had fallen behind the ops added
  since; the protocol patch version is now 5, servers and clients must come from the same version.
- **Gradient checks of `test-backend-ops` check what they claim.** An element whose analytic and numerical gradient were
  both zero made the error NaN, which passed every check; ops whose output sums to a constant (softmax, norm) had no
  gradient to check, and several smooth activations were checked with the step meant for kinks. All of these are now
  real checks; none found a wrong backward pass.
- **Quantization-aware training runs on the GPU.** The fake quantization of `--qat-target-quant` runs on CUDA for `q4_0`,
  `q4_1`, `q5_0`, `q5_1`, `q8_0` and `iq4_nl`, and on Vulkan for these and `q1_0`, `q2_0`, built from the quantizing
  copies and the dequantizers the backends already have; before, it ran on the CPU with a copy to and from the GPU.
  The K-quants and the other types stay on the CPU, as the GPUs have no quantizer for them. The CPU kernel now reads
  views whose rows are not evenly spaced, and the op refuses rows that are not whole blocks of the type (the end of
  such a row was undefined before).

## 2026-12-09

- **Mamba layers can be fine-tuned**: Mamba, Mamba-2 and the hybrids built on them, such as Jamba, Granite hybrid,
  Nemotron-H, Falcon-H1 and PLaMo-2. The selective scan has a backward pass (new op `SSM_SCAN_BACK`, CPU) with the
  gradients of its inputs, so LoRA on the projections around the scan and the layers below it get a gradient.
  `GGML_BACKWARD_SKIP_INPLACE=1` is no longer needed for them. Training graphs read the scan state from a copy, as the
  forward pass overwrites it before the backward pass runs. The gradient of a scaled tensor that is permuted
  afterwards (the LoRA output of PLaMo-2's input projection) no longer stops the backward pass.
- **Fine-tuning on agent traces and multi-turn chats: every answer is trained.** An answer was located in the
  rendering of the whole chat; templates that render earlier turns differently once later messages follow (reasoning
  kept only after the last user message, Qwen3.x) moved it into an earlier answer, which was trained twice while the
  current one was not trained at all. Each answer is now taken from the rendering where it is the last message, in
  place when the chat renders it the same way, otherwise on its own after its prompt. With `--reasoning off` the
  `reasoning_content` of the examples is left out, as the model writes none then.
- **GELU and GLU feed-forward layers can be fine-tuned.** GELU (tanh, erf, quick) and every GLU form, split or fused
  into one tensor, have a backward pass, and so do layer norm (`norm`) and `tri`.
- **CPU decoding with a TurboQuant KV cache 4 times faster** (Qwen3.5-0.8B at 4k context with `ktq2_1`/`vtq2_1`:
  4.85 → 18.2 t/s, `q8_0` 20.1): K dot products in the rotated domain, K/V rows shared by the query heads of a KV head,
  AVX2 decoders for V.
- **Vulkan: permuted f32 weights stay f32.** A non-contiguous f32 input of a matrix product was copied to f16 before
  the product, also where the f32 shaders exist; gradients of transposed LoRA products lost precision. `mul_mat_id`
  copied its activations to f16 also for an f32 kernel, which then read f16 data as f32; this broke the LoRA of MoE
  experts (training diverged after the first step).
- **Training tasks score knowledge answers as whole words or numbers.** "49 Euro" no longer matches "149 Euro", and
  adapters of an earlier run are removed before training.
- **Kernels fall back for layouts they do not take instead of failing.** CUDA flash attention backward, CUDA
  `mul_mat_id` gradients and Vulkan `out_prod` with a large quantized weight claim support only for the layouts and
  sizes their kernels take.
- **CUDA graphs compare the types of their inputs.** A captured CUDA graph was compared by the addresses, shapes and
  strides of its inputs but not by their types; a graph that copies bf16 to f32 was then replayed for f16 data with the
  same layout and addresses. Seen in `test-backend-ops` on an RTX 3060 (two copy cases, and wrong softmax gradients in
  the gradient tests).
- **Vulkan computes products of f32 tensors in f32, and `tanh` stays exact near zero.** The f16 and cooperative-matrix
  shaders rounded f32 by f32 products to f16, so LoRA matrices and gradients lost values below about 6e-8 and lost
  precision above; they now use the fp32 shaders. `tanh` cancelled for small inputs. Both together made the Muse Spark
  test model fail with Vulkan; every architecture of `test-llama-archs` passes now. The CPU computed `expm1` as
  `exp(x) - 1` and lost small inputs as well.
- **Fine-tuning data is written like a request to the server.** Assistant turns with `tool_calls` and
  `reasoning_content`, `tool` turns and a `tools` list are rendered with the model's template. A template that does not
  render the tool calls of a turn (Granite 3.1) now skips the example with a warning instead of training an empty
  answer; reasoning that the template drops is reported. An empty reasoning block that some templates put in front of
  the last answer (Qwen3 instruct models) is left out with `--reasoning off`, since the model answers right after the
  prompt: Qwen3-4B on a classification task 42 % before, 100 % now.
- **Flash attention backward takes head sizes up to 576 on CUDA and Vulkan** (Gemma 4 global layers, MLA).
- **New training tasks in `examples/training/tasks`.** Classification, tool calls, dialogs over several turns, reasoning
  and invented knowledge, each with a fixed metric, plus the KL divergence of the adapter to the base model on general
  text ([fine-tuning](docs/finetune.md#more-tasks)).
- **Fine-tuning of Gated DeltaNet models (Qwen3.5 and later, Qwen4): correct gradients.** The backward pass read the
  initial recurrent state from the cache rows that the forward pass had already overwritten with the final state, so
  every layer below a Gated DeltaNet layer got a wrong gradient (up to 5 % off per tensor in a test on Qwen3.5-0.8B).
  Training graphs now keep a copy of the initial state. Qwen4-35B-A3B on the appointment task: 94 % before, 100 %
  with the fix (same setup, validation loss 0.0012 before, 0.00001 now).
- **Fine-tuning with Vulkan: the prompt is no longer trained.** The Vulkan cross entropy backward gave the positions
  without a label (the prompt of a chat example) a gradient as well; on Qwen3.5-0.8B the gradient of the first step was
  about 20 times too large. Vulkan training now follows the losses of the CPU and CUDA, and the test covers positions
  without a label.
- **Fine-tuning with Vulkan is about 9 times faster.** `out_prod` (with quantized weights and with the transposed
  gradient as input), the Gated DeltaNet backward and accumulating into a permuted view run on the GPU. A LoRA step on
  Qwen3.5-0.8B took 20 s on an RTX 2060 and takes 2.2 s; CUDA takes 0.4 s on the same GPU. The flash attention backward
  and the MoE gradients still run on the CPU.
- **LoRA on MoE experts: correct expert gradients on the CPU and with CUDA.** The gradient of the expert weights read
  the routing of every token after the first from the wrong place, since the expert ids of a MoE layer are a view of
  the top columns of a ranking; it went to the wrong experts. A numerical gradient test now covers this case.
- **MoE gradients run on Vulkan** (`mul_mat_id_grad_as`, `mul_mat_id_grad_b`), compared with the CPU. The Vulkan
  backward of the router (`get_rows` per token) added the gradients of all tokens into the first one; on
  Granite-3.1-1B-A400M the gradient was about 90 times too large. It now handles every token, and the test covers this
  form.
- **Training keeps flash attention on with Vulkan**, as with the CPU and CUDA.
- **cumsum, xIELU and swiglu_clamp have backward passes** on every backend.
- **The CPU decodes faster with a quantized KV cache.** The threads split the KV positions for every cache type, not
  only for f16; the TurboQuant trellis K types apply their rotation to the query once instead of to every K block.
  Qwen3.5-0.8B at 4k context on 6 threads: `q8_0` 31.5 to 35 t/s, `ktq2`/`vtq2` 5.1 to 8.6 t/s.
- **LoRA training keeps the model memory-mapped.** Only full training, which changes the weights, loads them into
  private memory. The base weights of a LoRA run stay in the page cache and are shared with a server on the same file;
  on the CPU with Qwen3.5-0.8B the private memory drops by the size of the model, and the adapter is bit-identical.

## 2026-12-08

- **Fine-tuning on the CPU: MoE models train again.** The CPU softmax backward could write its result over its own
  input when the graph allocator placed it there; the router gradients of MoE models then became infinite in the
  first step. A new test runs every operation that may take over the memory of an input that way, on every backend.
- **Fine-tuning works without flash attention on models with a sparse attention indexer.** The selection mask is
  piecewise constant and no longer asks for a gradient. Floor, ceil, round and trunc, piecewise constant as well, pass
  no gradient instead of stopping the backward pass.
- **Training examples longer than the window keep their prompt.** Such an example starts a window of its own, and every
  further window of it begins with the prompt and the tokens just before its new part. On a list task with long
  examples the share of correct entries rose from 93 % (84-99 % over three data orders) to 99 % (98.8-99.96 %). The
  loader warns about such examples and names the context that would hold them whole ([fine-tuning](docs/finetune.md#examples-longer-than-the-window)).
- **CPU ops read permuted views correctly.** Mean, argmax, leaky ReLU, get rows and argsort read the elements of a row
  as if they were adjacent and gave wrong values for a transposed or permuted input, and the sum of all elements
  stopped with an assertion. They now read every element through its stride, and a new test compares every backend on
  such views.
- **GPU ops on permuted views fall back to another backend.** With Vulkan, get rows from a permuted source and
  accumulating into a view with swapped dimensions (the gradient of a permuted view) gave wrong values; with CUDA,
  argmax, count equal, leaky ReLU, argsort and top-k stopped the program on such a source.
- **`test-llama-archs` runs in release builds.** It did not load the backends of builds that load them at runtime and
  skipped every model without failing. `hrm_text` no longer takes `-sm tensor`, which it does not support.
- **`-sm tensor` loads and runs with Vulkan.** Weights split along rows are copied in one transfer per block, and the
  per-device views of the weights use the right buffer. It is slower than `-sm layer` with Vulkan, since the fast host
  reduction exists only for CUDA ([tensor split](docs/tensor-split.md)).
- **`-sm tensor` stays stable over long runs.** The CUDA graph cache is bounded (`GGML_CUDA_GRAPH_CACHE`, default 256)
  and keys graphs by their content, so repeated shapes reuse their graph; the per-device tensors of the split are
  reused instead of filling the 1 GB arena; the first token of a run is computed like all later ones (the device
  backend now optimizes the graph of the split as well).

## 2026-12-07

- **Qwen4-35B-A3B decodes about 15 % faster with `-sm tensor` than with `-sm layer`** on two RTX 2060
  ([tensor split](docs/tensor-split.md#qwen4-35b-a3b)). Both GPUs work on every token. Small sums between the GPUs take
  a single write and read across the link, mat-vecs that read the same activations quantize them once, and short rows
  (the expert down projection when split) use a kernel that keeps all threads busy; the results stay the same.
- **`-sm tensor` needs no environment variables.** CUDA graphs, the host reduction and bf16 transfers are the default
  there. Prompts are read about 15 % faster than before: large sums between the GPUs go through the copy engines, which keep both
  directions of a slow PCIe link busy.
- **Sparse attention reads long contexts in place and gives the same text on every run.** The indexer reads its pooled
  keys in place instead of copying all of them for every token, and its top-k selection is deterministic (before, ties
  among equal scores could be picked differently, also on the two GPUs of a split).

## 2026-12-06

- **Vulkan runs the TurboQuant KV cache types and Qwen4.** The Vulkan backend is now upstream's current one, extended
  with the codebook and trellis cache types (quantized on the GPU, read directly by flash attention) and the Qwen4 ops.
  Accuracy matches CUDA on the same model; on an RTX 2060 prompt processing is 3-4 % faster and decode 7-18 % slower
  than CUDA ([Vulkan](docs/vulkan.md)).
- **Qwen4-35B-A3B runs with 256k context on one 12 GB GPU** (UD-IQ2_XXS, `ktq2_1`/`vtq2_1`, 10 expert layers in RAM).
  With sparse attention a prompt now expands to f16 only the cache rows its queries can see instead of the whole cache,
  which keeps the memory flat over the context and makes long prompts faster ([models](docs/models.md#qwen4-35b-a3b-qwen4exp)).
- **The web UI is now Llama Chat from upstream** (ui/apps/chat) and replaces the web UI from May. It brings a model
  manager with Hugging Face search and download, an agent trace, slash commands and @mentions, Mermaid and SVG previews,
  a context gauge, conversation compaction, archive, groups and tabs, search, voice messages and dictation, and
  settings with essentials and advanced. It is named llama-tq and has an About page with version, sources and license.
- **Replies survive a dropped connection.** A chat completion with an `X-Conversation-Id` keeps generating after a
  disconnect, and the interface reattaches to it (resumable streams from upstream).
- **`/models/sse` reports the model state on a single-model server**, also while it loads.
- **`--suppress-scripts` keeps a model from slipping into another script.** `--suppress-scripts cjk,cyrillic` (or
  `suppress_scripts` per request) bans every token that starts a character of these scripts, such as Chinese
  characters in a German reply. Scripts: cjk, cyrillic, greek, hebrew, arabic, thai, indic.

## 2026-11-01

- **Measured against upstream on an RTX 3090, RTX 4060 Ti and RTX 5090** (release v2026.10.31 against b11866): decode with
  a `q8_0` cache at 32k is +9 to +40 %, and on the RTX 5090 MTP is +26 to +31 %. On the RTX 3090 prefill is up to 3.6 % behind
  and MTP on code and rewrites up to 5.4 % ([benchmarks](docs/benchmarks/README.md#rtx-3090-rtx-4060-ti-and-rtx-5090)).
- **Tensor split compared with upstream's own `-sm tensor`:** the earlier comparison set it against upstream's layer split.
  Two RTX 2060, Qwen3.8-27B: about equal without bf16, with bf16 +5 % decode and +17 % on code with MTP, and bf16 costs no
  measurable accuracy ([tensor split](docs/tensor-split.md)).

## 2026-10-29

- **Two requests with MTP on Qwen3.5/3.6/3.8 and other hybrid models: +20-30 %.** Drafts of the sequences in one
  verify batch now end equally long: the recurrent layers split a batch with unequal sequence lengths into one forward
  pass per length, so two requests almost always cost two full passes. Two RTX 2060, Qwen3.8-27B Q4_K_M `-sm tensor`,
  MTP draft-max 5, two concurrent requests: 43 -> 52-57 t/s in total; single requests unchanged (same texts).
- **Flash attention reads the quantized cache directly for GQA 6 at 2-5 queries** (Qwen3.6/3.8 27B: 24 query heads,
  4 KV heads); before, these batches converted the whole cache to f16 on every call. Two sequences decoding at 32k:
  32.3 -> 38.9 t/s (+20 %), at 8k +6 %; same accuracy.
- **`-sm tensor`: the host allreduce moves 16 bytes per thread.** +2-4.5 % with bit-identical results.
- **Prompt cache: restoring a saved state into scattered cells copies whole runs instead of single cells**
  (upstream #27991): seconds instead of up to a minute for long prompts with `-kvu -np 2`.
- **Fixes:** Qwen3/LLaMA models with an attention output scale applied it twice (upstream #22421), Mistral3 NVFP4
  checkpoints ignored their FFN scales (upstream #23629), BailingMoE3 loaded its SwiGLU limits but never applied them.
- **New architectures** (all checked against upstream on random models): Muse Glimmer (with vision encoder) and Muse
  Spark Open, DeepSeek V3.2 (DSA), Hy3 (with MTP), Cohere2-MoE (Tiny Aya), Granite SWA and Granite Switch,
  BailingMoE3 (Ling 3), Nanbeige 4.2, Mellum, Laguna, Spark 2.5, HRM-Text (Mimir 1B), EmbeddingGemma 2.
- **Benchmarks re-measured against upstream** (3f03b17724, two RTX 2060): decode with a `q8_0` cache at 32k is
  1.05-2.2 times upstream, Qwen3.8-27B prefills 15 % faster, the hybrid models decode 3-7 % faster on an empty cache,
  every other cell is within 2 % (Gemma 4 prefill is now even); KL divergence against an f32 reference is equal or lower than upstream's. One-GPU decode, trellis, n-gram on
  two GPUs, MTP and the speculative two-GPU rows of the benchmarks page are re-measured on this tree
  ([benchmarks](docs/benchmarks/README.md#against-upstream-two-gpus)).

## 2026-10-25

- **Parallel requests on Qwen3.5/3.6/3.8 and Qwen3-Next: +15-21 %, ahead of upstream.** The linear-attention layers
  no longer move their recurrent states around needlessly: the output projection takes all tokens of a batch in one
  pass over the weights (it read them once per sequence), the gated delta net writes its new state straight into the
  recurrent cache (the graph copied it there afterwards, 3 MB per sequence and layer for Qwen3.8), and states that stay
  in their cells are read where they are instead of being gathered first. The two state changes give bit-identical
  results. Two RTX 2060, 4 parallel requests: a TQ1_0 MoE model 105.8 -> 127.8 t/s (upstream 114.8), Qwen3.8-27B
  Q4_K_M layer split 36.9 -> 44.4 (upstream 41.9), -sm tensor 54.0 -> 62.0; MTP -sm tensor +2-4 %.
- **Turing: rms_norm reads rows as float4 (32 % faster), small matrices stay on MMVQ up to 5 columns, Stream-K
  launches no more blocks than there is work, snapshot copies are 2D copies.** Qwen3-Coder-30B-A3B, 4 parallel
  requests 209 -> 211 t/s; accuracy unchanged against a dequantize + cuBLAS f32 reference.
- **Security: grammars with more than 16384 parse states at once are refused.** A short nested grammar could keep the
  server busy for hours; such a grammar now fails like any invalid one, and an error while sampling ends only its
  request.

## 2026-10-24

- **Security: requests can no longer crash the server or take over its parser.** A request could load its own output
  parser (`chat_parser`) and trigger a use-after-free in it (CVE-2026-107183); the server now uses only the parser of
  the chat template. JSON nested deeper than 512 levels is rejected with 400 (deep tools or response formats overflowed
  the stack), as are grammars with groups nested deeper than 256 and JSON schemas deeper than 256; schema patterns
  the converter cannot handle are accepted as any string (CVE-2026-17500, -17501). Request values are bounded:
  penalty windows by the slot's context, `speculative.n_max` by `--draft-max`, negative `dry_allowed_length`
  (CVE-2026-43628) and `min_keep` are rejected, and `top_k` above 1024 or above a device's part of the vocabulary
  (`-sm tensor`) samples from whole rows. A shorter prompt after a longer one no longer aborts ngram-map speculation.
- **Security: crafted model files are rejected instead of writing out of bounds.** GGUF element counts, padding,
  dimensions, alignment and array types are checked; trellis outlier positions stay inside their block, KV-only
  types are refused as weights, and the CPU trellis dot product no longer puts a whole row on the stack. Vision and
  audio projectors are checked (pinpoints, mean/std, patch size, merge size, audio parameters; gemma4ua reports its
  real output width), and mel spectrograms of long audio use 64-bit sizes.
- **Security: `--cors-*` options; `--tools` and `--webui-mcp-proxy` only answer pages from localhost by default.** The
  server warns when every origin is allowed without an API key; IPv6 localhost (`http://[::1]`) counts as localhost.
- **Anthropic prompt cache: quota enforced, checkpoints restored only where they fit.** `--anthropic-cache-max-gb`
  is enforced (expired entries first, then the least recently used), checkpoint companions store the positions they
  cover and must match the restored tokens (a hybrid model no longer resumes from the state of the previous request),
  and cached requests run on the slot their snapshot is restored into.
- **cpp-httplib 0.40.0 -> 0.60.1.**

## 2026-10-23

- **First long prompt of a server on two GPUs at full speed (1330 -> 2467 t/s).** The top-k selection of the logits
  was left out of prompt batches without outputs, so their graph no longer matched the reserved one: the compute buffers
  were planned anew at every ubatch of the first long prompt (and of the first one after each change of k), and each plan
  synchronizes all devices, which stops the pipeline of a layer split. The selection now also runs on batches without
  outputs (no rows), and the graph keeps the largest k asked for, so requests that alternate between top-k and whole rows
  (a chat, then its title under a grammar) no longer re-reserve. Same texts. Qwen3-Coder-30B-A3B IQ4_XS, two RTX 2060,
  first 11.8k-token prompt: 1330 -> 2467 t/s (upstream 2506), later prompts 2540-2555 t/s like upstream.
- **Time to the first token: 77 -> 66 ms with the prompt cache, 79 -> 36 ms without (upstream 73 / 65).** The autoparser
  analyzed the chat template at every request, rendering it many times; the analysis is now kept per template. A request
  with `cache_prompt: false` no longer loads a cached prompt before clearing the slot. Qwen3.5-0.8B, one RTX 2060.
- **MTP: the draft graph is reused, 1-2.5 % faster.** A batch with both tokens and embeddings (every MTP draft batch)
  never reused its graph, so each draft step built and planned the draft graph anew, and the draft graphs cycled through
  all graph slots, so CUDA graphs (on by default from Ampere on) never captured them; such batches now reuse their graph
  (as upstream). Same texts. Two RTX 2060, prose / code / rewrites: Qwen3.8-27B `-sm tensor`, draft max 5:
  36.6 / 55.3 / 46.3 -> 37.1 / 56.2 / 47.0 t/s; Ternary-Bonsai-2-27B `-sm tensor`, draft max 3: 50.7 / 64.0 / 64.9 ->
  51.9 / 65.6 / 66.6 t/s; Gemma-4-12B with its MTP assistant, one GPU: 53.5 / 70.6 / 67.9 -> 53.8 / 71.2 / 68.5 t/s.
- **MTP with a draft model: `--spec-type draft-mtp` before `-md` drafts again (Gemma-4-12B 37 -> 52 t/s).** A draft
  model registered draft-simple unless `--spec-type draft-mtp` came after it, so with the type first both ran: they
  decoded into the same draft context, every MTP draft failed on its positions, and draft-simple drafted one token per
  step. `-md` now adds draft-simple only when no MTP or DFlash type is set. Gemma-4-12B Q4_K_M with its MTP assistant,
  draft max 3, one RTX 2060, prose / code / rewrites: 37.4 / 51.3 / 49.1 -> 52.0 / 69.2 / 67.7 t/s (as with `-md` first).
- **Q4_K and Q5_K matrix-vector products with 2-8 columns no longer unpack the scales once per column.** The unpack sat
  behind a branch the compiler could not hoist out of the column loop; it is branchless now (as upstream). Same results.
  RTX 2060: 5-8 % faster at 2-3 columns (MMQ from 4 on); on an RTX 3090 the old kernel took 5-37 % longer than upstream's
  at 2-8 columns (parallel requests, MTP verify).
- **`get_rows` of same-type rows copies 16 bytes per thread.** The row index and pointers are computed once per row
  instead of per element, and aligned rows are copied as int4 (as upstream). Qwen3.8-27B, two RTX 2060, 4 concurrent
  requests: the recurrent-state gather 1327 -> 1164 ms of GPU time in the request window (-12 %).
- **MoE models with a few tokens per step: gate, biases and GLU fused into the expert kernel, 3-4 % faster at 2-4
  requests.** The fusion of the experts' up and gate products with their GLU covered one token only; with parallel
  requests or a speculative verify batch they ran as three kernels. The vector kernel for a few tokens now fuses them,
  and the expert routing handles up to 8 rows in one block (as upstream). Same texts. Two RTX 2060, 2 / 4 concurrent
  requests: Qwen3-Coder-30B-A3B IQ4_XS 155.2 / 203.5 -> 159.4 / 209.5 t/s, Qwen3.6-35B-A3B IQ2_XXS 108.4 / 132.5 ->
  111.7 / 137.7 t/s.
- **`response_format: {"type": "json_object"}` constrains the output to JSON.** Without a schema it became an
  empty schema, which the chat parsers took as no response format; an absent or empty schema now means any object (as
  upstream).

## 2026-10-22

- **`-sm tensor`: only the best logits cross to the host, MTP 3-6 % faster.** With the logits split over the devices along
  the vocabulary, the top-k selection on the device was switched off, so every verify token and every MTP draft token
  copied whole rows to the host; on two RTX 2060 the GPU in the slow slot reads back at 1.6 GB/s, about 0.3 ms per draft
  token. Each device now selects the k best of its part of the vocabulary (the meta backend splits `TOP_K` and the
  `GET_ROWS` of their values along the parts), the context maps the indices to token ids, and the MTP draft asks for the
  candidates when its sampler cannot run on the device. Same texts. Qwen3.8-27B `-sm tensor`, draft max 5, prose / code /
  rewrites: 34.5 / 50.4 / 41.7 → 35.6 / 52.9 / 43.4 t/s, without speculation 26.7 → 27.1
  ([benchmarks](docs/benchmarks/README.md#speculative-decoding-two-gpus)); Ternary-Bonsai-2-27B, draft max 3:
  48.4 / 60.3 / 61.2 → 50.6 / 64.0 / 64.9 t/s.
- **MTP: each verify size keeps its graph, `-sm tensor` with MTP 6-20 % faster.** The verify batch of speculative
  decoding changes its size from step to step, and with one graph per context every change was a rebuild (with
  `-sm tensor` about 8 ms on two RTX 2060, layer split under 2 ms). Batches of up to 16 tokens now keep their graphs in
  up to 8 slots, each with its own scheduler; the slots place their graphs in the compute buffers of the main graph
  (new `ggml/include/ggml-backend-share.h`: an allocator borrows the buffers of another one when its graph fits, meta
  buffers through aliases with their own per-device tensor objects), so they cost no VRAM, and the meta backend keeps the
  split of each graph (up to 16) instead of only the last. Same texts; `test-llama-archs` passes. Two RTX 2060,
  Qwen3.8-27B `-sm tensor`, draft max 5, prose / code / rewrites: 30.5 / 47.5 / 38.6 → 34.5 / 50.4 / 41.7 t/s
  ([benchmarks](docs/benchmarks/README.md#speculative-decoding-two-gpus)); Ternary-Bonsai-2-27B with an MTP layer,
  `-sm tensor`, draft max 3: 40.4 / 49.0 / 49.7 → 48.6 / 60.5 / 61.3 t/s; layer split and one GPU 0-4 %.

## 2026-10-21

- **CUDA release archives on CPUs without AVX-512.** The CUDA archives of all releases so far (up to v2026.10.19) built
  their CPU backend for the CPU of the build machine, which has AVX-512: on a CPU without it (most desktop CPUs, all AMD
  Ryzen before Zen 4) `llama-server`, `llama-finetune` and the other tools stopped at startup with an illegal
  instruction (found on a Ryzen 7 3700X). The CUDA build of the release workflow now builds the CPU backend in all
  variants and loads the one for the CPU at hand (`GGML_BACKEND_DL`, `GGML_CPU_ALL_VARIANTS`), as the CPU and Vulkan
  archives already did, and `scripts/check-release-archive.sh` rejects AVX-512 code outside those variants.
- **Activation block sums from the quantized values (CUDA): prompt and verify batches more accurate.** Quantized matrix
  products quantize the activations to 8 bits in blocks of 32 and store each block's sum, which the dot products
  subtract for the offsets of `q4_0`, `q4_1`, `q4_K`, `q5_K` and similar weights. The CUDA quantizers summed the values
  before quantizing, the CPU reference after: the offset part then no longer matched the product of the quantized
  values, and the rounding errors of a block added up instead of cancelling. Now the sum is that of the quantized
  values, in the quantizers of the matrix products and in the Q quantization of flash attention (K `q4_0`, `q4_1`,
  `q5_0`, `q5_1`). Same speed. Gemma 4 12B Q4_K_M on its own prose, KL divergence against products without 8-bit
  activations (dequantized weights, cuBLAS with f32 accumulation, flash attention off, one token per batch; the same
  path in 512-token batches gives 0.050): batches of 512 tokens with flash attention 0.240 → 0.127. Batches of 4
  tokens (a speculative verify, now through the new `q4_K` kernel below) stay at the level of the kernel they replace: 0.18
  with flash attention and 0.12 without (before: 0.16 and 0.17; that kernel recomputes the sums itself), against 0.26 and
  0.37 with the old sums. One-token decode does not use the sums (0.200 with flash attention, 0.152 without: the
  remaining loss of the 8-bit activations). The KV accuracy table was measured again with the fix
  ([TurboQuant, Accuracy](docs/turboquant.md#accuracy)). Upstream llama.cpp (checked at `1af554f`, 2026-09-19) sums the same way as the old code.
- **MTP with the Gemma 4 assistant works.** With `-md mtp-gemma-4-12B-it-Q8_0.gguf --spec-type draft-mtp` the server
  aborted at the first draft (`GGML_ASSERT` in `llama-context.cpp`): the buffer of the next-token embeddings was sized
  with the width of the draft model (1024) and read with the width of the target (3840). After every target batch the
  server also copied the whole KV cache of the sequence through the host into the draft context (21 GB device to host
  in 30 s on Gemma 4 12B), although the assistant reads the target's cache directly; the copy is skipped now when the
  draft context shares the target's memory.
- **Fewer host transfers per token.** The rotation matrices of a quantized KV cache were graph inputs and crossed the
  bus with every graph (1.3 MB per token on Gemma 4 12B with `q8_0`); they now sit in a device buffer of the cache when
  all its layers use one buffer type. The MTP draft selects its 10 candidates on the GPU instead of copying all logits
  (1 MB per draft token at a 262k vocabulary). New `llama_set_logits_top_k` / `llama_get_logits_top_k_ith`: the graph
  keeps the k largest logits of each output row and only those cross to the host; `llama-server` sets k before each
  batch when the sampler chain of every active slot starts with top-k and nothing before it needs whole rows (grammar,
  logit bias, penalties, DRY, mirostat, `n_probs`), and not with `-sm tensor`. Texts unchanged (greedy and seeded
  temperature 1, one and two slots). Gemma 4 12B decode without speculation 33.0 → 35.2 t/s on one RTX 2060. The CUDA
  `top_k` takes the radix select also for fewer than 16 rows when CUB has no top-k (4 rows of 262144, k = 40: 2.6 ms →
  0.12 ms). New `test-backend-ops` cases: `TOP_K` with 1 and 4 rows of 262144.
- **Verify batches of 3-8 tokens on Turing.** The dp4a kernels for few columns (MMVQ) grow with every column on Turing,
  the int8 tensor-core kernels (MMQ) cost about the same for 1-8 columns: above a threshold per weight type (4 columns
  for `q4_K` and `q6_K`, 5 for `q8_0` and `iq2_xxs`, 7 for `PTQ1_0`, 3 for the rest) the batch now takes MMQ, and `q4_K` gets a kernel
  for 3-8 columns with one row per thread (4096 × 14336, 8 columns: 377 → 183 µs). Other GPUs unchanged. Gemma 4 12B
  Q4_K_M, time of a batch of 3 / 4 / 8 tokens: 37.4 / 45.0 / 80 → 35.8 / 40.7 / 44.8 ms (1 token 28.7). With all of
  the above, MTP on Gemma 4 12B decodes prose / code / rewrites at 49.1 / 85.1 / 72.3 t/s on one RTX 2060 (upstream
  41.4 / 58.5 / 54.0 at best; [benchmarks](docs/benchmarks/README.md#mtp-one-gpu)).
- **MTP with `-sm tensor`.** The graph aborted in the split of the state snapshots that speculation keeps for rollback
  on models with gated delta net layers (Qwen3.5/3.6/3.8; now viewed per head), and in the backend sampler of the draft
  (the logits are split along the vocabulary, so speculation samples on the CPU with `-sm tensor`). It then ran, but
  slower than the layer split: every change of the batch size (MTP verifies 1 token, then 4, then 1 ...) builds the
  graph again, and the meta backend then sent the weights and caches through the split callback of `llama-model.cpp`,
  which compiled its 29 regular expressions on every call (upstream #24710 makes them static) and was called again for
  the whole cache after any view of it changed (the states of a buffer's own tensors now sit apart from those of views).
  A rebuild costs about 68 → 14 ms. Qwen3.8-27B Q4_K_M on two RTX 2060, prose / code / rewrites: `-sm tensor` with MTP (draft
  max 5) 26.8 / 43.0 / 34.4 t/s against 22.7 / 35.7 / 30.5 with the layer split and 25.2 without speculation (upstream:
  23.1 / 32.4 / 28.4 at best, layer split; [benchmarks](docs/benchmarks/README.md#speculative-decoding-two-gpus)).
  Same text as before on one GPU.
- **Ternary-Bonsai-2-27B (`PTQ1_0`): verify batches of 4-7 tokens up to 1.7 times faster.** `PTQ1_0` fell under the Turing
  threshold of 3 columns above, so a speculative verify of 4 tokens took MMQ, which expands every weight to 8 bits
  (59 t/s for 4 tokens, as slow as 6); its own mat-vec kernel takes up to 7 columns now (4 tokens 100 t/s, 6 tokens 107
  instead of 87; at 8 MMQ is ahead). `PQ2_0` keeps 3.
- **`-sm tensor`: the meta backend keeps its bookkeeping out of the way.** A tensor's split state has room for 16
  segments on 16 devices (2 KiB, nearly all unused), and the meta backend zeroed and copied whole states for every node
  at each graph rebuild and looked one up per node at each evaluation: with MTP about a fifth of the host time. Lookups
  now read the cached state in place, copies take only the used entries, the caches are hash maps, and the split of a
  graph across the devices is kept while the same graph is evaluated again. Same texts. On two RTX 2060 a rebuild takes
  7.8 instead of 13.7 ms (Qwen3.8-27B) and 8.8 instead of 15.7 ms (Ternary-Bonsai-2-27B); Qwen3.8-27B with MTP
  ([benchmarks](docs/benchmarks/README.md#speculative-decoding-two-gpus)) and without speculation got 6-14 % faster.
- **`-sm tensor` with MTP and two or more slots no longer aborts.** When a batch held tokens of several sequences, the
  MTP hidden states were read back in runs per sequence, from an offset into the output, which the meta backend refused
  (`GGML_ASSERT(offset == 0)` in `ggml_backend_meta_get_tensor_async`; upstream has the same check, but reads from
  offset 0 only). Reads of whole rows from any offset work now; a read from offset 0 is unchanged. Qwen3.8-27B with
  2 and 4 slots, 2 and 4 requests at once: 10 rounds without error.
- **K2 Horizon with `-sm tensor` in `test-llama-archs`.** Its Q and K norm weights hold one value per element of all heads
  (other models: of one head) and were copied to every GPU, while Q and K are split by heads: the product aborted in the
  meta backend. They are now split like the Q and K bias. `test-llama-archs` passes with the tensor split on every
  architecture that supports it. The released K2 Horizon GGUF has no such norms and ran before.

## 2026-10-18

- **Faster flash-attention decode of trellis caches (`ktq2`-`ktq4`, 12-state-bit `vtq2`-`vtq4`).** Qwen3-4B on one RTX
  2060, decode empty / 8k / 32k: `ktq4` / `vtq4` 70.0 / 54.1 / 28.5 → 77.1 / 56.5 / 30.5 t/s, `ktq3` / `vtq3` 68.8 /
  53.5 / 28.4 → 76.2 / 56.2 / 30.6, `ktq2` / `vtq2` 67.9 / 53.5 / 28.6 → 75.3 / 55.9 / 30.5, `q8_0` / `vtq3` +1.5 %;
  Gemma 4 26B-A4B IQ2_XXS `ktq3` / `vtq3` 53.0 / 40.5 / 33.6 → 56.5 / 41.9 / 34.5, Gemma 4 12B Q4_K_M 26.1 / 21.1 / 17.9
  → 27.6 / 21.7 / 18.4. The outlier correction of a trellis K builds the 4 sign patterns of a lane's samples once (a
  Walsh transform) instead of negating per outlier, and the GQA decode kernel takes the KTQ signs from registers instead
  of shared memory; with a trellis K or a 12-state-bit trellis V, 256-thread blocks share the 16 KB state table (16
  instead of 12 warps per SM), chosen per launch only where their KV tiles still fill every SM. Caches of a single KQ
  tile (≤ 256 cells) with a trellis side now also take the GQA kernel: the per-head vector kernel decoded every trellis
  row once per Q head (68 µs per layer at ≤ 64 cells, now 26). Accuracy unchanged: `test-backend-ops` errors equal
  before and after on the same inputs, KL divergence against f16 within its noise. New `test-backend-ops` cases:
  `FLASH_ATTN_EXT` with a 16384-cell cache and a trellis K, V or both (heads 128 and 256).

## 2026-10-17

- **Faster trellis encoder (`ktq2`-`ktq4`, `vtq2`-`vtq4`).** Qwen3-4B on two RTX 2060, against the release tree:
  decode 59 → 71 t/s with `ktq4` / `vtq4` and 63 → 70 with `ktq3` / `vtq3` on an empty context (8k: 47 → 55 and
  49 → 54; 32k: +3-6 %), and the first prompt of 6.8k / 23.7k tokens takes 4.1 / 15.5 s instead of 11.8 / 41.2 s
  (`ktq3` / `vtq3`: 4.6 / 17.1 s instead of 9.2 / 32.1; the codebook types take 2.6 / 10.4 s). Gemma 4 26B-A4B decode
  50 → 54 t/s. These changes keep the output bit-identical to the release tree (perplexity, greedy text,
  `llama-server` answers; the encoder parity below then changes some blocks). What changed: the DP of the CUDA
  encoder reads shared memory without bank conflicts and one warp picks the outliers; the K and the V write of a
  decoded token run as one launch; the conversion after the prompt runs two CUDA blocks per SM; and on a model split
  over two GPUs both GPUs now convert their layers at the same time. Before, the conversion graph had
  more inputs per GPU than the scheduler allows in one split, and the f32 copy of the first layer on the second GPU ran
  on the first one, so the second GPU waited until the first had finished. New test: `SET_ROWS_KV_PAIR` in
  `test-backend-ops`. [Benchmarks](docs/benchmarks/README.md#trellis-and-codebook-types-two-gpus).
- **CPU and CUDA trellis encoders write identical blocks; the CPU encoder is 20-40 times faster.** The CUDA code is
  built with `-use_fast_math`, so the block norm and scales of the CUDA encoder were approximate, and the CPU encoder
  searched every state with its own order of operations: in rare blocks the two picked different paths, and
  `test-backend-ops` failed a trellis `SET_ROWS` case now and then (one run in twelve with the 1024-block cases). Both
  now run the same butterfly DP with fused multiply-adds, IEEE norms and scales, and sums in one fixed order; three full
  `SET_ROWS` runs with 16384-block cases pass. The CPU encoder now visits every butterfly instead of every state: 13 →
  0.6 ms per block at 12 state bits, 380 → 9 ms at 16 (one thread of a Ryzen 7 4800H). The GPU now picks a different,
  equally good path in some blocks: Qwen3-4B KLD `ktq4` / `vtq4` 0.0087 → 0.0090, `ktq3` / `vtq3` 0.025 → 0.024,
  `ktq2` / `vtq2` 0.095 → 0.091; exact copies in the retrieval test (36 prompts) 32 → 32, 30 → 31 and 26 → 29.
  Removed: the undocumented beam pruning of the CPU encoder (`GGML_TRELLIS_BEAM`).
- Documentation: the KL divergence instructions in [TurboQuant accuracy](docs/turboquant.md#accuracy) now give
  `-b 512`, with which the table was measured; with the default batch of 2048 the values come out a few percent
  different.
- **Release check of the tree of 2026-10-16.** One CUDA 12.8 build for sm_75/80/86/89/120a, tested on two RTX 2060
  and on one TITAN RTX, RTX A40, RTX 4090 and RTX 5090 (cloud): `test-backend-ops` passed every TurboQuant `SET_ROWS`,
  `GET_ROWS` and flash-attention case it ran (0 failures; the large flash-attention groups ran until their time
  limit because of the slow CPU reference for the trellis types). The KL divergence of every K/V pair on Qwen3-4B
  matches across the four GPU generations within ±6 %, the 36-prompt retrieval test gives the earlier counts
  (`ktq4` / `vtq4` 32/36, `ktq3` / `vtq3` 30/36, `q8_0` / `vtq3` 33/36, f16 32/36), and on the RTX 2060 decode,
  prefill and the comparison with upstream are within 2 % of the earlier runs (RTX 4090 at 32k context within 2 % of
  2026-10-14; RTX 5090 on an empty context 6-9 % faster with `q8_0` and `ktq2_1` / `vtq2_1` than on 2026-10-10). New tables:
  [release check on newer GPUs](docs/benchmarks/README.md#release-check-on-newer-gpus), more mixed pairs in
  [TurboQuant accuracy](docs/turboquant.md#accuracy).
- Fixed: `--tq-protect-layers N` never protected the last N layers of hybrid models (Qwen3.5/3.6/3.8: it compared the
  position among the attention layers with the count of all layers) and of sliding-window models (Gemma 4, gpt-oss:
  each of the two caches protected its own first N layers instead). Both options now count the attention layers of the
  whole model; models with attention in every layer (Qwen3-4B, K2-Horizon) keep the same layers. gpt-oss, KL divergence with
  `ktq4_1` / `vtq4_1`: `--tq-protect-layers 4` now protects layers 0-3 and 20-23 (0.180) instead of 0-7 (0.144); the
  first layers matter more on this model ([TurboQuant accuracy](docs/turboquant.md#accuracy)).
- Benchmarks: the long first prompt of the trellis/codebook table had been sent to a server that already held the
  short prompt, so about 7k of its tokens came from the cache. Measured again with a fresh server per prompt (release
  tree, 23.7k tokens): `ktq4` / `vtq4` 41.2 s, `ktq3` / `vtq3` 32.1 s, `ktq4_1` / `vtq4_1` 10.4 s, `q8_0` 10.3 s; the
  trellis types take 3-4.5 times as long as the codebook types for the first prompt (before: "3.5-4 times").
- Fixed: with `--tq-protect-sinks` and `--tq-protect-layers` together, the layer protection stored the V cache of the
  first attention layer in `q8_0` instead of the f16 of the sink protection; an f16 V now stays f16.
- Fixed: the bit budget of the experimental per-layer V types (`--tq-mixed-v --tq-v-budget-bpw`) counted the trellis
  V types as 8.5 / 12.5 / 16.5 bits per value instead of 2.25 / 3.25 / 4.25; the bits now come from the type traits.
- Help texts of `llama-finetune` (`--checkpoint-every` names `--resume`, the `--lora-train-target` example matches
  `attn_output`, `--train-skip-regex` is ignored with a LoRA target) and of the deferred K/V options corrected.
- Fixed (server): with `--reasoning off`, a request that asked for a reasoning effort (`reasoning_effort` in the
  request or in `chat_template_kwargs`, as the web UI sends it for Kolibri-1 and gpt-oss) got its thinking block in the
  answer text, `<think>` included. A reasoning effort other than `none` now turns thinking on for the request when the
  template can think, the template sees the same setting, and the OAI field `reasoning_effort` reaches templates that
  read the variable of that name; an `enable_thinking` in the request still wins.
- Documentation checked against the code: every fork option and environment variable is now described on its page
  (per-layer V types, sliding-window cache types, `GGML_CUDA_P2P`, `GGML_CUDA_VTQ_POOL_SLOTS`, `--tensor-read-lazy`,
  `--mmap-huge`, the MTP debug variables), the trellis K types in every TurboQuant section, MTP speed on the
  [benchmarks page](docs/benchmarks/README.md#speculative-decoding-two-gpus), fine-tuning limits (data format errors,
  activations without backward, what `llama-export-lora` writes), Blackwell with CUDA 12.8, and the roadmap with
  current plans and known issues.

## 2026-10-16

- **The short KV cache names select the trellis types.** `ktq2`, `ktq3`, `ktq4` are now `ktq{2,3,4}_3s` and `vtq2`,
  `vtq3`, `vtq4` are `vtq{2,3,4}_2s`, the fast trellis types with 12 state bits (the 16-bit `vtq*_2` types are slightly more accurate); `ktq1` / `vtq1` stay `ktq1_1` /
  `vtq1_1`, and the codebook types keep their full names (`ktq4_1`, …). Qwen3-4B, KLD against f16: `ktq4`/`vtq4` 0.0087
  (`ktq4_1`/`vtq4_1` 0.025), `ktq3`/`vtq3` 0.025 (0.084), `ktq2`/`vtq2` 0.095 (0.40); exact copies of 36 sections from
  a 28k-token prompt: `ktq2`/`vtq2` 26/36 (`ktq2_1`/`vtq2_1` 0/36), `ktq2`/`q8_0` 30/36, f16 32/36. On two RTX 2060 the
  trellis pairs decode 30-40 % slower (`ktq3`/`vtq3` 63 / 49 / 27 t/s at empty / 8k / 32k context against 89 / 72 / 44)
  and the first 7k-token prompt takes 9.1 s instead of 2.6 s.
- **The trellis K types `ktq{2,3,4}_3s` run on CUDA.** They were CPU-only. The K cache write uses the shared-memory
  Viterbi encoder of `vtq*_2s` with the rotation after the outlier pick (KTQ signs and a 128-point FWHT across 128
  threads, with the operands and stage order of the CPU encoder); the deferred K conversion after the prompt takes the
  same path. Flash attention rotates Q once per query like the K blocks and dots it with the decoded samples; since the
  dequantized row has the stored outlier values at the 4 outlier positions, the readers subtract q·x at those positions
  (x computed from the samples a lane already decoded) and add q·value. Decode uses the GQA kernel (GQA ratio 3 and
  more, longer than one KQ tile) at head sizes 128 and 256 next to V f16, `q8_0`, `q5_0`, `q4_0`, `vtq{2,3,4}_1` and
  `vtq{2,3,4}_2s`, otherwise the vector kernel, which also takes `vtq1_1` V and head size 512 (Gemma 4 global layers);
  other V types convert K and V to f16 every step, verify and prompt batches convert K to f16 for the tensor-core
  kernel. `GET_ROWS` and the f16/f32 conversions dequantize them as well.
  Qwen3-4B on two RTX 2060, KLD against f16 over 40 chunks: `ktq3_3s` K 0.0188 with `q8_0` V (`ktq3_1` 0.0715),
  0.0215 with `q4_0` V (0.0715), 0.253 with `vtq1_1` V (0.365); `ktq4_3s`/`q8_0` 0.0072. Decode with `q8_0` V at 8k
  context 29.2 → 54.5 t/s against the f16 conversion every step.
- **The GQA decode kernel takes head size 512** (Gemma 4 global layers) for the pairs with a trellis K or V, which
  the vector kernel decoded once per Q head: blocks of 4 columns there (a GQA group of 8 takes two), sm_75 ptxas 232-255
  registers and no spills. The other pairs at head 512 keep the tensor-core decode kernel.
  Gemma 4 26B-A4B IQ2_XXS on two RTX 2060, decode at 8k / 32k context: `ktq3_3s`/`vtq3_2s` 24.0 → 39.2 / 10.2 → 32.6
  t/s, `ktq3_1`/`vtq3_2s` 36.6 → 54.2 / 16.9 → 47.8, `ktq3_3s`/`q8_0` 31.0 → 46.2 / 14.3 → 37.6 (`ktq3_1`/`vtq3_1`
  66.7 / 54.2, unchanged). Gemma 4 26B-A4B Q4_K_M copies 36 sections from a 29k-token prompt as often verbatim as
  through the vector kernel: 28-31 of 36 on either kernel across four trellis K/V pairs, f16 30.

## 2026-10-15

- **Trellis V types decode at long context 3-5 times faster.** `vtq*_2`, `vtq*_2s`, `vtq*_3` and `vtq3_v8` only ran
  through the vector flash-attention kernel, which decoded every V block once per Q head of a GQA group with three byte
  loads per value. The GQA decode kernel now reads them next to K f16, `q8_0` and `ktq{2,3,4}_1` at head sizes 128 and
  256: each block once per group, one aligned load for the four state windows of a lane, the 12-state-bit table (16 KB)
  in shared memory and the 16-bit one through L2; decoded values are unchanged. Qwen3-4B on two RTX 2060, `q8_0` K,
  decode at 8k / 32k context: `vtq3_2s` 24.4 → 62.5 / 7.3 → 39.2 t/s, `vtq2_2s` 24.7 → 61.8 / 7.6 → 38.9, `vtq3_2` 12.1
  → 20.7 / 4.3 → 12.7 (`vtq3_1` 72.5 / 45.4, unchanged). Speculative verify batches, GQA ratio 1-2 and single-tile
  contexts keep the previous paths. The trellis V readers of flash attention share one type table
  (`vtq_trellis<type>`) and one scale expression.
- **Prompts on a trellis V cache read it faster.** Batches convert the quantized V cache to f16 first; that kernel
  decoded a whole trellis block serially in one thread. Every thread now decodes its own sample with the expression of
  the flash-attention readers (same values, generated text unchanged). Qwen3-4B on two RTX 2060, `q8_0` K, `vtq3_2s`:
  480-token follow-up prompt at 7k / 22k context 877 → 915 / 511 → 554 t/s, 22k first prompt 1261 → 1340 t/s. The
  16-state-bit types stay bound by their encoder (`vtq3_2` 84 → 85 t/s).
- **The 16-state-bit trellis V types decode 15-20 times faster.** `vtq{2,3,4}_2`, `vtq{2,3,4}_3` and `vtq3_v8` now
  use the shared-memory Viterbi encoder of `vtq*_2s`: the DP values stay in registers with one shared exchange row per
  step, the codes for the 65536 states are read from the table per step instead of being held in registers, and the
  backtrack loads only the bytes it can reach. The global-memory kernel, its host-side waves with a stream sync per
  wave and its 536 MiB pool are gone; the workspace is one 2 MiB backtrack slot per SM (at least 32 MiB, 60 MiB on an
  RTX 2060), `GGML_CUDA_VTQ_POOL_SLOTS` now counts slots. The encoder is bit-identical to the CPU encoder (the old GPU
  kernel fused one multiply-add and could pick a different path on rare near-ties); the stored format is unchanged.
  Qwen3-4B Q4_K_M on an RTX 2060, `q8_0` K, decode tg32: `vtq2_2` 26.6, `vtq3_2` 27.0, `vtq4_2` 19.9 t/s (before: 1-2;
  `vtq3_2s` 78, `vtq3_1` 89). KL divergence (40 chunks, K f16) `vtq2_2` 0.02602, `vtq3_2` 0.00943, `vtq4_2` 0.00469
  (old encoder 0.02592 / 0.00889 / not measured; same median, the mean moves with single outlier chunks), and the
  40-chunk run takes 3-6 minutes instead of about two hours. Each layer still encodes one block per KV head per token,
  so decode keeps only a few SMs busy.
- **MTP speculative decoding on Qwen3.5/3.6 drafts from the right hidden state again.** Since the DFlash2 lattice fix
  the qwen35 and qwen35moe graphs no longer exported the hidden state the MTP head reads (`t_h_nextn`), so the head
  drafted from whatever the buffer held, and the getters for the nextn and eagle3 hidden states returned the host
  buffer without waiting for the device copies, so a draft read rows the GPU had not finished writing. The graphs now
  export the post-norm hidden state for every batch token, the getters synchronize like the logits getters, a request
  no longer pairs its first token with the hidden state of the previous request, and the server no longer asks for
  logits of every prompt token. The MTP draft context now takes the target batch size instead of the context size and
  reserves one output row per sequence, and the target reserves verify outputs as with the n-gram modes, so MTP fits
  at 40k context with `q8_0` and at 32k with `ktq2_1` / `vtq2_1` on two 12 GB GPUs (draft compute buffer 649 → 290
  MiB). Qwen3.6-35B-A3B on two RTX 2060, `q8_0`, short prompt, draft max 1: acceptance 34 % → 86 % (upstream: 86 %),
  decode 71 → 93 t/s (79.5 without speculation); 29k-token prompt at 40k context: acceptance 97 %, decode 85.4 t/s
  with draft max 1 and 92.6 t/s with draft max 3 (70.5 without speculation, upstream MTP 74.6). Two identical requests
  now draft identically. The draft context reads the target hidden states after every prompt batch, which drains the
  two-GPU pipeline, so with MTP the server now defaults to `-b 8192` unless `-b` is given: the prompt cost drops from
  16 % to ~6 % (no speculation 1649 t/s, MTP with 2048-token batches 1390 t/s, with 8192 1550 t/s). MTP also runs with
  several server slots: all slots share one draft state over the draft context, and the hidden-state rows of a batch
  that holds several sequences keep batch order. With two concurrent requests acceptance stays at 80 % (draft max 3),
  but their combined decode (104 t/s) is ~5 % below two requests without speculation (109 t/s); MTP pays off while one
  request is active.
- **Speculative decoding on hybrid models keeps one graph shape.** With n-gram (or MTP/draft) speculative decoding on
  models with Gated DeltaNet layers (Qwen3.5/3.6), the recurrent layers built a different graph for single-token
  decode, for each verify length and for prompt ubatches. Every change made the scheduler re-reserve the compute graph
  and synchronize all backends; on two GPUs the prompt of every request after the first lost its pipeline overlap, and
  decode reallocated whenever the verify length changed. Now every ubatch takes the same rollback path: the
  `gated_delta_net` op takes the snapshot count as a parameter and writes the newest state snapshots without a padded
  input state, the snapshots reach the cache with one copy, and the batch splitter keeps the last `n_rs_seq + 1` tokens
  of a sequence in one ubatch (upstream #24086 and #25278). A context with rollback raises `n_ubatch` to at least
  `n_rs_seq + 2`. Without speculative decoding nothing changes. Qwen3.6-35B-A3B on two RTX 2060, 29k-token prompt,
  n-gram speculation (draft max 8): prompt processing of the second and later requests 950 → 1560 t/s (`q8_0`) and
  `ktq2_1` / `vtq2_1` 1282 (alternating 930/1630) → 1539 t/s, decode 80.4 → 82.9 t/s, same text; wall time of a
  request with speculation 35.6 → 23.4 s (without it: 23.0 s). Writing the snapshots for every prompt ubatch costs
  ~5 % prompt speed against a context without speculation. The n-gram modes also reserve output rows for a verify
  batch instead of the whole batch, which shrinks the compute buffer of the output device (672 → 307 MiB).
- **New V cache types `vtq2_2s`, `vtq3_2s`, `vtq4_2s`: the trellis with 12 state bits, fast enough for decode.** Same
  block layout and bits per value as `vtq{2,3,4}_2` (2.25 / 3.25 / 4.25 bpw, enums 117-119), but a 12-bit shift register
  (4096 states) instead of 16 bits (65536), so the Viterbi encoder, which runs for every new token, keeps its DP in
  shared memory. Qwen3-4B (RTX 2060, `q8_0` K, tg32) decodes at 77.6 / 78.0 / 75.2 t/s with `vtq2_2s` / `vtq3_2s` /
  `vtq4_2s` against 1-2 t/s with `vtq*_2` (`vtq3_1`: 89.1). KL divergence (Qwen3-4B, 40 chunks, K f16): `vtq4_2s`
  0.00482, `vtq3_2s` 0.01014, `vtq2_2s` 0.0286, against `vtq3_2` 0.00889 and `vtq2_2` 0.02592 (16 state bits) and
  `vtq4_1` 0.00514, `vtq3_1` 0.01197, `vtq2_1` 0.0471 (codebook). `vtq*_2`, `vtq*_3` and `vtq3_v8` keep 16 state bits
  and their format; the state bits are now a property of the type (the compile-time override of `GGML_TRELLIS_L` used
  for the measurements is gone). The CUDA encoder workspace is allocated per state bit count (12 bits: 1 MiB per slot),
  so the 12-bit types alone do not reserve the 536 MiB pool of the 16-bit types.

## 2026-10-14

- **Every common K/V pair except f16 / f16 decodes with the grouped-query kernel.** The GQA decode kernel (`fattn-vec-gqa.cu`) now takes
  K f16, `q8_0`, `q5_0`, `q4_0` and `ktq2/3/4_1` with V f16, `q8_0`, `q5_0`, `q4_0` and `vtq2/3/4_1` at head sizes 128
  and 256 (f16 / f16 stays with the tensor-core kernel). Pairs such as `q8_0` / `q4_0`, `ktq4_1` / `q8_0` or f16 /
  `vtq4_1` used to convert the whole cache to f16 at every decode step. Qwen3-4B on one RTX 2060, decode at 32k:
  `q8_0` / `q4_0` 18.4 → 43.9 t/s, `ktq4_1` / `q8_0` 10.3 → 41.4 t/s, f16 / `vtq4_1` 13.0 → 41.4 t/s; Qwen3.6-35B-A3B
  on two GPUs: `ktq4_1` / `q8_0` 41.3 → 70.9 t/s.
- **Faster decode at long context with quantized caches.** The same kernel reads each type in its own lane layout
  (2-byte loads for 4 codes of the 4-bit types and for `q4_0`/`q5_0`), keeps the 2-bit codebooks in registers, applies
  the block scale once per element, stores the scores row by row so that softmax and the V loop read all columns with
  one load, and unrolls the V loop 4 times. Qwen3-4B, one RTX 2060, decode at 32k: `ktq4_1` / `vtq4_1` 38.9 → 46.0 t/s,
  `ktq2_1` / `vtq2_1` 40.7 → 49.0 t/s, `q8_0` / `vtq4_1` 41.5 → 45.3 t/s, `q8_0` / `q8_0` 41.7 → 43.8 t/s (f16 / f16:
  37.2). Tried and dropped: staging the rows in shared memory (shared memory and L1 share the load pipe on Turing, so it
  only moved the narrow loads), element pairs or 4 consecutive elements per lane for `q8_0` K (3-7 % slower), reducing
  the scores of several rows together (5-25 % slower: more live registers), the KQ loop unrolled 8 times (`q8_0` 5 %
  slower) or 2 times, the V loop 8 times (no gain).
- **Faster prompt processing with a `vtq*_1` V cache.** Prompt batches convert V to f16 for the tensor-core kernel at
  every ubatch; the conversion now decodes 8 elements per thread with one 16-byte store and keeps the codebook in
  shared memory (lanes reading different entries of constant memory are serialized). Qwen3-4B, one RTX 2060, `pp512`
  at 32k context: `ktq4_1` / `vtq4_1` 705 → 727 t/s, `q8_0` / `vtq4_1` 669 → 705 t/s (f16 / f16: 753). The f16 copy of a
  `q8_0`, `q5_0` or `q4_0` K next to such a V now also takes 8 elements per thread (the upstream kernel kept 64 of 256
  threads busy at head size 128).
- **Speculative decoding verifies faster with TurboQuant caches.** Batches of 2-7 queries with a TurboQuant K or V
  ran the per-head vector kernel, which reads the cache once per Q head and query; they now take the split-dequant
  tensor-core path like longer batches. Qwen3-4B, one RTX 2060, at 32k context: 2 queries `ktq4_1` / `vtq4_1`
  25.4 → 45.8 t/s, 4 queries 27.0 → 80.4 t/s, `q8_0` / `vtq4_1` 23.8 → 61.4 t/s.
- **Small verify batches read the quantized cache directly.** With a quantized K or V cache, the split-dequant path
  converted the whole cache to f16 at every verify step. Batches of 2-16 queries whose (query, head) columns fit one
  block of the tensor-core kernel (`fattn-tq-wmma.cuh`, now a template with one instance file per head size and block
  width) now run it on the quantized cache: 16 columns always, 32 columns from 8192 cells (not f16 K at head size
  256); larger batches keep the conversion. Qwen3-4B (GQA 4), one RTX 2060, at 32k context, t/s of the verify batch:

  | K / V | 2 queries | 4 queries | 5 queries | 8 queries |
  |---|---|---|---|---|
  | `q8_0` / `q8_0` | 34.6 → 57.3 | 63.5 → 99.3 | 77.3 → 91.4 | 105.6 → 122.0 |
  | `ktq4_1` / `vtq4_1` | | | 76.9 → 98.9 | 104.9 → 128.0 |
  | f16 / `vtq4_1` ¹ | 45.9 → 69.6 | 80.4 → 118.3 | 97.5 → 105.0 | 129.1 → 135.7 |
  | `q8_0` / `vtq4_1` | 33.8 → 60.7 | 55.3 → 104.7 | 74.8 → 95.1 | 103.1 → 126.7 |

  ¹ measured as `ktq4_1` / `vtq4_1` with `llama-bench -p`, which keeps a KTQ K cache in f16 staging until the first
  decode step; the `ktq4_1` row has the K cache quantized (`LLAMA_ARG_NO_TQ_DEFERRED_K=1`, as in a server after the
  first token). At 2k context +4-11 % for 2 and 4 queries, 5-8 queries unchanged. Qwen3.6-35B-A3B (GQA 8, head 256)
  on two GPUs at 32k: `q8_0` 2 queries 84.8 → 99.6 t/s, 4 queries 133.4 → 139.8 t/s; `ktq4_1` / `vtq4_1` 2 queries
  87.0 → 101.5 t/s, 4 queries 135.8 → 141.7 t/s. Batches of 9 and 16 queries, decode and prefill unchanged. In `llama-server` with ngram speculation on a
  29k-token prompt (release of 2026-10-12 → now, [benchmarks](docs/benchmarks/README.md)): `q8_0` / `vtq4_1`
  42.9 → 79.3 t/s, `ktq4_1` / `vtq4_1` 31.6 → 74.4 t/s, `q8_0` / `q8_0` 74.8 → 78.8 t/s.
- Flash attention with a logit softcap at head sizes other than 128, 256 and 512 is reported as unsupported on CUDA:
  no kernel compiles the softcap there, and a softcapped prompt batch at head size 64 with a quantized cache launched
  an MMA instance without device code. No model in use combines the two (Gemma 2: 256, Grok: 128).
- `scripts/check-cuda-instances.py` checks the GQA decode instances per K type (the old pattern matched none).
- **The GQA decode kernel goes before the tensor-core decode kernel** at head sizes 128 and 256, where it is faster for
  every pair; the tensor-core kernel keeps GQA ratio 2, very short contexts, heads 64 and 512 and attention sinks.
  Qwen3-4B, one RTX 2060, decode at 32k: `q4_0` / `q4_0` 32.4 → 49.4 t/s, `q5_0` / `q5_0` 26.8 → 43.7 t/s; at 1k
  context +3.5 % for `ktq4_1` / `vtq4_1`. Qwen3.6-35B-A3B (head 256) on two GPUs: +0.5-6.5 % at 32k.
- The f16 copy of a KTQ K cache (batches after the first decode step) decodes 8 elements per thread like the VTQ one.
- The head offsets of both decode kernels are 64-bit (they overflowed int32 from about a million cells).
- New tests: decode with the GQA kernel (1024 cells, GQA 4 and 8, softcap on and off) for every covered pair;
  prompt batches with `vtq1_1` and `vtq3_1` V; prompt batches with `ktq1_1`, `ktq2_1` and `ktq3_1` K; 2-16 queries
  with a causal mask (`causal=1`: every query row ends at a different cell, whole KV tiles fully masked) at heads
  64-512, GQA 2-16 and eight K/V pairs, and 17-32 columns at 8192 cells.
- Checked on an RTX A6000 (sm_86) and an RTX 4090 (sm_89) besides the RTX 2060: every flash attention test passes;
  at 32k context the TurboQuant pairs decode 5-21 % faster and verify 4 queries 3-4.5× faster than at the start of
  the day (`q8_0` / `vtq4_1`; [benchmarks](docs/benchmarks/README.md)).

## 2026-10-13

- **f16 prefill on par with upstream.** The CUDA flash attention MMA kernel (`fattn-mma-f16.cuh`) and the tile helpers
  (`mma.cuh`) are now upstream's versions; the fork's copies were older upstream states with the swizzle and the sparse
  gather ported on top. On Turing they compiled to two to four times more register spills (Gemma 4 global layers, head
  size 512: 704-856 bytes per thread instead of ~180), mostly because upstream #29152 (thinner tiles for large head
  sizes) was missing. 2× RTX 2060, pp2048 at 32k with an f16 cache, upstream → llama-tq: Qwen3.8-27B 427 → 429 (before:
  4.8 % behind), Qwen3.6-35B-A3B 1286 → 1276, Gemma 4 12B 843 → 824 (before: 5.4 % behind). Gemma 4 is still 1-2 %
  behind; see [benchmarks](docs/benchmarks/README.md#against-upstream-two-gpus).
- The q6_K, q4_0, q5_0 and q3_K matrix kernels subtract packed bytes without saturation where the result cannot
  overflow (upstream #29478); on Turing the saturating form is emulated with more instructions. Prefill +0.4 to +0.7 %
  (Gemma 4, Qwen3-4B, Qwen3.6; not yet in the benchmark table), results unchanged.
- **Fixed: some K/V cache type pairs aborted.** `q4_0` K with a trellis V (`vtq*_2`, `vtq*_3`, `vtq3_v8`) and
  `ktq2_1` K with `vtq3_1`/`vtq4_1` V (also `ktq3_1` with `vtq4_1`) passed the CUDA support check but had no vector
  kernel, so decode at short context ended in `GGML_ABORT` (in `fattn.cu`). The vector kernel's own case list now decides
  where it runs, and every other pair converts K and V to f16 for the MMA kernel (tile kernel before Turing).
- Every K/V cache type pair now runs on CUDA: mixed stock types (e.g. `q8_0` / `q4_0`, f16 / `q8_0`), KTQ K with a stock
  V and `q5_0` K with a VTQ V had no kernel and ran on the CPU. A new test covers all 94 pairs of 7 K and 14 V types
  (decode and prompt, head 128 and 256). These pairs convert the cache at every decode step, see
  [known issues](docs/turboquant.md#known-issues).
- **Faster KTQ decode at long context with head size 128** (for example Qwen3, Llama): from 2k context the decode
  uses the grouped-query vector kernel instead of the tensor-core one (2× RTX 2060, Qwen3-4B: +3-5 % at 4k, +8-14 % at
  32k; the tensor-core kernel stays below 2k, where it is 0.5-4 % faster, and for heads 256 and 512).
- Flash attention for head sizes 192 (K) / 128 (V) and 320 / 256 on CUDA, as upstream has it (MiMo-V2.5, Mistral Small
  4): the MMA kernel on Turing and newer, the tile kernel before. Both need grouped-query attention with a GQA ratio that
  is a multiple of 8 (192) or 32 (320); other shapes ran on the CPU and still do.
- Fixed: the CUDA build for Pascal and older (`sm_61`) stopped in `fattn-tq-wmma.cu`, which named the tensor-core API
  that only exists from Volta on. The release archives start at Turing, so they were not affected.
- `llama-bench` counted the one-time conversion of the f16 K staging to KTQ in the decode time of generation tests
  (Qwen3-4B at 32k: tg64 28.4, tg256 32.8 t/s for the same speed); it now runs that conversion before timing. Together
  with the kernel choice: `ktq4_1` / `vtq4_1` at 32k 31.4 → 39.9 t/s, `q8_0` / `vtq4_1` 42.8. The TurboQuant rows in
  [benchmarks](docs/benchmarks/README.md#against-upstream-two-gpus) are measured again.
- The earlier comparison (2026-10-12) ran upstream first in every round; on these GPUs the first build of a round is
  2-3 % faster, so part of the gap given there was the order. The benchmark table now alternates the builds (upstream,
  llama-tq, llama-tq, upstream) and averages.
- Fixed: `--split-mode tensor` aborted on DeepSeek V4 (hyper-connection ops missing in the meta backend, upstream
  #25585) and on views of host tensors inside a tensor-split graph (upstream #30217). `test-llama-archs` caught both; it
  only runs these paths with a GPU, so the GitHub CI (CPU only) did not. It still aborts on a later architecture with
  tensor split; that is open.

## 2026-10-12

- **Fixed: deferred K/V quantization never converted on most models.** The f16 prefill buffer was converted to KTQ/VTQ
  only in the plain KV cache; sliding-window caches (gpt-oss, Gemma) and hybrid caches (Qwen3.5/3.6, Qwen3.8,
  Qwen3.8-Flash-Next) kept decoding from the f16 buffer, with both buffers in VRAM, and with two or more slots the
  conversion never ran on any model. It now runs in every memory type as soon as every token of a batch wants an output
  (decode, several slots, speculative verification).
- Fixed: at long context the conversion cast the whole cache to f32 and ran out of memory (1.84 GiB at 262k); the state
  stayed "ready", every token retried it, and decode read a cache without the prompt. It now converts only used rows, in
  up to 8 chunks, and keeps the f16 buffer if memory is short. A first decode on an empty cache crashed; a session restore
  did not restore the staging state.
- **`llama-perplexity` scores the quantized cache by default.** Without `--no-tq-deferred-k` it measured f16 K
  (Qwen3-4B `ktq2_1`: 9.12 instead of 11.48). `--tq-deferred-k` / `--tq-deferred-v` bring the staging back. The accuracy
  table in [turboquant.md](docs/turboquant.md#accuracy) was already measured with the cache quantized; KTQ perplexities
  in older notes that did not pass the flag are too good.
- `llama-bench` decode rows with KTQ K on sliding-window and hybrid models measured the f16 buffer until this fix; the
  two-GPU comparison in [benchmarks](docs/benchmarks/README.md) is measured with the fix, and the single-GPU tables use
  dense Qwen3-4B, which the bug did not affect.
- **Two GPUs, pipeline parallelism:** prefill was a third slower than upstream (Qwen3.6-35B-A3B pp2048 1230 vs 1908 t/s on
  2× RTX 2060). The scheduler shrank its reservation after the all-experts warmup graph and after empty ubatches, and from
  then on every growing KV view forced a re-reservation that synchronized both GPUs. Now 1903 t/s. These numbers and
  those in the relocatable device code entry below come from separate runs; the comparison table in
  [benchmarks](docs/benchmarks/README.md#against-upstream-two-gpus) is from the final build.
- **Maximum context closer to upstream:** the MTP layer is loaded only when it is used (upstream #26296; 856 MiB on
  Qwen3.6), the compute buffer reserves logits only for the outputs the context can produce (#23861), and the f16 copy
  of a quantized K/V cache for flash attention is reserved at startup (#23907). Pipeline parallelism is turned off at
  startup when that copy would not fit with it.
- CUDA flash attention fixes from upstream: divergent barrier in the f16 kernel (#27870), two Volta cases (#29803), the
  Gemma E4B MTP case (#25148), V-type validation (#24403, extended to the TurboQuant types), PDL wait before the mask scan
  (#25185).
- Fixed: Qwen3.8-Flash-Next sparse attention and DFlash rotated V with the plain Hadamard matrix instead of D·H·D, so VTQ
  V caches gave wrong output there; gpt-oss with KTQ K decoded through the slow VEC kernel while K was still staged.
- **The CUDA backend is built without relocatable device code.** It was needed only for one shared trellis table, and it
  cost registers and load scheduling in every kernel: the `q8_0` flash attention decode kernel ran at half speed on
  Turing. The table is now reached through a pointer per translation unit. 2× RTX 2060: Qwen3-4B `q8_0` decode 85.8 ->
  91.1 t/s (upstream 90.3), at 8k context 65.9 -> 70.9 t/s (upstream 57.4); gpt-oss f16 prefill at 32k 1729 -> 1783 t/s
  (upstream 1776). `libggml-cuda` shrinks from 230 MB to about 100 MB. Still open: f16 prefill at 32k is 2.6-5.4 %
  below upstream (Gemma 4 5.4 %, Qwen3.6 4.1 %, Qwen3.8 2.6 %) ([benchmarks](docs/benchmarks/README.md#against-upstream-two-gpus)).
- Decode with a single KV tile (up to 256 cells) uses the VEC kernel instead of the GQA kernel, which is faster there.
- **`vtq2` and `vtq3` now mean `vtq2_1` and `vtq3_1`.** They pointed to the trellis types `vtq2_2` and `vtq3_v8`, which
  decode at 1-3 t/s: their Viterbi encoder runs for every new token (13.7 ms per layer on an RTX 2060), and deferred
  staging only covers the prompt. The trellis types stay available under their full names
  ([turboquant.md](docs/turboquant.md)).
- Fixed: with `vtq*_3` / `vtq3_v8` V on CUDA the outliers were never stored (left for a CPU pass that did not exist):
  every block decoded its first sample as 0, and each write cleared the first blocks of the whole V cache. The GPU
  encoder now stores the outliers like the CPU encoder. Qwen3-4B, wikitext-2, 3 chunks of 512, V quantized in prefill:
  `vtq3_3` 10.09 -> 9.89, `vtq3_v8` 10.09 -> 9.83 (f16 9.91, `vtq3_2` 9.90). Heads that are not a multiple of the
  128-value trellis block (gpt-oss: 64) gave garbage with a trellis V; those layers now use the codebook type with the
  same bits.
- Tests: `test-llama-archs` and `test-quantize-perf` run through all types and architectures again; test-backend-ops
  covers the trellis V types (SET_ROWS, flash attention decode and prompt batches), which had no case before.

## 2026-10-11

- **TurboQuant encoders search the block scale:** each KTQ/VTQ block is assigned to the codebook at 32 trial scales and the
  assignment with the smallest angle wins; it is stored with an unbiased scale (a least-squares scale shrinks every V
  block, and the attention average does not remove that shrink). KL divergence vs f16 KV with the cache quantized in
  prefill: `ktq4_1`/`vtq4_1` 0.045 -> 0.025 on Qwen3-4B (`q4_0` 0.034) and 0.55 -> 0.36 on gpt-oss (`q4_0` 0.36);
  `ktq2_1`/`vtq2_1` 1.38 -> 0.40 on Qwen3-4B. Format unchanged; decode with the cache quantized per token -1.7 %
  (`ktq4_1`/`vtq4_1`, RTX 2060). CUDA and CPU encoders pick bit-identical codes.
- **Fast decode for `q8_0` K with `vtq4_1` / `vtq2_1` V**, the accurate compact setting (6.5 bpw): the GQA and tensor-core
  decode kernels take the pair (head 64 with sinks, 128, 256, 512). Qwen3-4B at 16k context 17.5 -> 50.7 t/s (`vtq4_1`), gpt-oss at 8k
  50.8 -> 70.4 t/s, both as fast as `q8_0`/`q8_0` (RTX 2060). gpt-oss needs 8-bit K: every 4-bit K type costs it KLD ~0.35,
  `q8_0`/`vtq4_1` 0.039.
- KV accuracy table re-measured on wikitext-2 (Qwen3-4B) and on the models' own prose (gpt-oss, Gemma 4; raw wikitext is
  far out of distribution for these chat models, [scripts/kld-gen-text.py](scripts/kld-gen-text.py)), with the noise
  floor of each model (flash attention on vs off). The earlier table used the appointment dataset as text, on which
  gpt-oss and Gemma 4 flip their answer under any numerical change; the statement that they react strongly to any KV
  quantization was an artifact of that text: `q8_0` is at their noise floor.
- Fixed: SET_ROWS into a KTQ/VTQ tensor on the CPU called a null pointer (no CPU encoder registered); test-backend-ops had
  no SET_ROWS cases for these types; test-quantize-fns overflowed its buffer for types with an F32 dot product type.
- Fixed: tool-call parameters that start with indentation lost one space (Qwen3.5 / Qwen3.8 XML tool calls, e.g. Python
  code); Nemotron-3-Nano put an empty reasoning block into the content with thinking off; Nemotron-Nano-v2 tool calls and
  reasoning were not parsed (its handler from upstream #24674 had been dropped, now restored with the matching parser
  pieces of upstream #21892 and #22654). The full chat test suite passes again.
- Release archives: the binaries find their libraries from any directory, the CUDA archives no longer need NCCL,
  `llama-finetune` is in every archive, and each archive is checked before upload (scripts/check-release-archive.sh).
  Releases and Docker images are built only on demand. The Blackwell archive builds with CUDA 12.9: the CUDA 12.8 linker
  fails the sm_120 device link ("Internal FNLZR error"); the 12.9 build was checked on an RTX 5060 Ti. `--version`, the server log and `/props` report the release
  version; the web interface is named llama-tq and has an About page with version, source links and license.
- The Claude Code launcher is now `scripts/llama-tq-launch-claude.sh` (environment variables `LLAMA_TQ_SERVER_URL`,
  `LLAMA_TQ_MODEL`; before: `onllama-launch-claude.sh`, `ONLLAMA_*`).
- CI for this fork: a Linux build with all tests on every push and pull request that changes code, and a docs check (links, internal
  details, the same measurement on two pages; scripts/check-docs.py).
- Trellis V re-measured with V quantized in prefill: `vtq2_2` (2.25 bpw) KLD 0.033 vs `vtq2_1` (2.5 bpw) 0.049 on
  Qwen3-4B; more accurate per bit, but without the fast decode kernels ([turboquant.md](docs/turboquant.md)).
- Docs: removed the sparse V dequant sections (the code is gone); prompt caching for `/v1/messages` does not apply to
  streaming requests such as Claude Code's; speculative-decoding speed-ups from 2026-06 were measured with the KTQ sign
  bug and are marked as historical.

## 2026-10-10

- **All 12 evaluated models reach 100 % exact match** on the held-out appointment task (some after tuning learning rate or epochs): Qwen3-4B,
  Qwen3.5-0.8B and Qwen3.8-27B (Gated DeltaNet), Qwen3.8-Flash-Next (hyper-connections, sparse attention, 72.5 GB),
  Ternary-Bonsai-2-27B (ternary), Qwen3.6-35B-A3B and K2-Horizon-MoVA-36B-A4B (MoE), Kolibri-1 78B (MoE, 8 min on one 96 GB GPU),
  Gemma-4-12B and Gemma-4-26B-A4B, gpt-oss-20b (MXFP4), Ministral-3-3B. Settings per model in [docs/finetune.md](docs/finetune.md).
- Backward for the hyper-connection ops (`DSV4_HC_PRE`, `DSV4_HC_POST`), checked against float64 gradients; the CPU `ACC`
  takes a strided first dimension of src1.
- **Faster decode with quantized KV caches:** the Hadamard rotations of K and V (q8_0, q4_0, KTQ/VTQ) run as the fast
  Walsh-Hadamard transform instead of small matmuls, the VTQ V rotation D*H*D as one fused kernel. Qwen3-4B, RTX 2060:
  `ktq2_1`/`vtq2_1` 84.2 -> 86.8 t/s (f16 90.5); on an RTX 5090 the rotation cost 11-13 % of the decode speed before.
  Fixed: models with head size 64 rotated K with the signed V rotation as well.
- **KV cache accuracy re-measured** with the cache quantized during prefill (`--no-tq-deferred-k/-v`; without it K stays
  f16 in prefill and perplexity runs measure f16 K). The graph Hadamard rotation is no longer applied to KTQ K, which made
  it clearly worse (Qwen3-4B KLD vs f16: `ktq2_1` 1.97 -> 0.60, `ktq4_1` 0.057 -> 0.030). `ktq4_1`/`vtq4_1` is at the
  `q4_0` level; the recommendation is now `f16`, then `q8_0`, and TurboQuant when the memory is needed
  ([docs/turboquant.md](docs/turboquant.md#accuracy)).
- Fixed: the last answer is now trained after the prompt exactly as the server renders it (Gemma 4 with reasoning off adds
  an empty thought channel only in the generation prompt; the answers were trained without it and the model partly kept
  its own output format); MoE training on a single GPU aborted under CUDA graph capture (`MUL_MAT_ID_GRAD_B`).
- CUDA releases: the release workflow builds one archive per GPU generation with native code (Turing + PTX, Ampere sm_80/86, Ada, Blackwell)
  instead of a single Turing build that newer GPUs had to JIT-compile; first published with the next release.
- [examples/training/termine](examples/training/termine/README.md): the evaluation task as a reproducible package
  (generator with checksums, prompts and conventions, training input as rendered, evaluation script, PyTorch reference).

## 2026-10-09

- **Flash attention backward** (`GGML_OP_FLASH_ATTN_BACK`, CPU and CUDA): the softmax is recomputed from q and k instead of storing the attention probabilities (masks, GQA, softcap, ALiBi, sinks). The CUDA backward runs on cuBLAS GEMMs per block of query rows, so `-fa on` is as fast as the non-flash path with less memory (Qwen3-4B, `-c 4096 -ub 512`: 9.8 GB instead of 18.7 GB). `llama-finetune` uses flash attention by default on CPU and CUDA. New `test-flash-attn-back` against float64 central differences.
- **Training speed-ups:** CUDA `ACC` for strided and permuted second operands (these nodes ran on the CPU), `out_prod` through quantized weights on f16 tensor cores with power-of-two scaling, labels kept on the device of the output projection, `LLAMA_TRAIN_TIMING=1` prints the time per step by phase.
- **Gradient checkpointing** (`--grad-checkpoint`): only the layer outputs are kept, each layer is recomputed in the backward pass. Logits are computed only for positions with a trained label.
- **Packed chat windows:** whole chat examples per window without overlap (each token once per epoch instead of twice); `--train-stride N` sets the stride.
- Qwen3-4B, 2 epochs, 100 held-out examples, 100 % exact match: RTX 2060 321 s (PyTorch QLoRA 260 s; 1585 s before these changes), RTX 5090 54 s (PyTorch QLoRA 102 s). See [docs/finetune.md](docs/finetune.md).
- Fixed: training with `-ngl 0` in a CUDA build (no op offload, Gated DeltaNet q made contiguous); KV cache writes no longer need `GGML_BACKWARD_SKIP_INPLACE=1`; `--moe-pin-experts` had no effect since the per-model tensor loading and works again.
- CUDA builds: the VTQ flash attention vec dispatch compiles in eleven parallel TUs (one per V type) instead of three long ones.
- Cleanup: removed the unused VTQ correction overlay and trellis encode receiver, the standalone Vulkan TQ dequant prototype, XQuant cross-layer K reuse (`--xquant`), the MoE expert cache (`--moe-cache-mib`), the `vtq_mixed` type, the expert hotness prefetch and router profiler, and upstream-only GitHub automation.

## 2026-10-08 (later)

- K2-Horizon-MoVA-36B-A4B (MoE with routed value experts) learns the appointment task as well: 0 -> 100 % exact match after one attention-LoRA run (39 min).
- MoE routing: the normalization of the selected expert weights had no gradient (`ggml_clamp` works in place, so the backward pass skipped it). New `CLAMP` backward; `SUB`/`DIV` backward for a broadcast second operand.
- Fixed: builds with `GGML_RPC=ON` (also the release builds) stopped at the RPC op-count assert; the server crashed on exit when a `--lora` file failed to load.

## 2026-10-08

- **Finetuning learns real tasks on dense, MoE and hybrid models** (see [docs/finetune.md](docs/finetune.md)). Extracting an appointment from a German message as JSON with a fixed schema, 100 held-out examples, exact match before -> after one LoRA run: Qwen3-4B 0 -> 100 % (also after merging with `llama-export-lora`), Gemma-4-12B 0 -> 94 %, Qwen3.6-35B-A3B IQ2_XXS with LoRA on the routed experts only 0 -> 89 %, Ministral-3-3B and gpt-oss-20b 0 -> 100 %; Qwen3.5-0.8B (Gated DeltaNet hybrid) 99 % validation accuracy.
- Chat data: `-f data.jsonl` with `{"messages": [...]}`, rendered with the model's chat template and `--reasoning` like the server, loss on the assistant turns only (`LLAMA_FINETUNE_SHOW_MASK=1` shows the mask). Train with the reasoning setting you serve with.
- `--grad-clip`, `--lr-warmup`, `--early-stop N` (the best adapter by validation loss is kept as `<adapter>.best`), exact `--resume` after `--stop-after N` or a signal (adapter, AdamW moments and position; bit-identical to an uninterrupted run), `GGML_OPT_PRINT_GRAD_NORM=1|2`.
- Gradient fixes: K and V now get a gradient through the KV cache (before, `attn_k`/`attn_v` adapters never moved and every layer below an attention missed that path); CUDA `out_prod` read LoRA activations with a wrong stride (A gradients were garbage); CPU `rms_norm_back` destroyed its input when run inplace; CUDA `rms_norm_back` mis-read strided inputs; the optimizer state was looked up by node index instead of per parameter.
- New backward passes: gated delta net (new op `GATED_DELTA_NET_BACK`, CPU and CUDA), `SSM_CONV`, `CONCAT`, `TANH`, `GEGLU`, `REGLU`, `GEGLU_QUICK`, `SWIGLU_OAI`, `ADD_ID`; exact cross-entropy gradient for masked rows; accuracy over labeled positions only.
- Long context: `-c 16384 -ub 128` trains Qwen3-4B in 23 GB on two GPUs (the attention probabilities of every layer dominate the memory); an out-of-memory training graph now reports itself instead of overrunning buffers. `test-opt` runs again.

## 2026-10-07

- **LoRA finetuning directly on quantized GGUFs works end to end**, including the experts of MoE models and models larger than VRAM (see [docs/finetune.md](docs/finetune.md)). Fixed:
  - gradient accumulators were never cleared with `llama-finetune`'s per-batch graphs, so every step used the sum of all previous gradients and longer runs diverged;
  - LoRA A was initialised ~17x too large (now Kaiming-uniform as in PEFT);
  - the input gradient through quantized MoE experts (and the broadcast expert input) was dropped; new op `MUL_MAT_ID_GRAD_B` on CPU and CUDA; the routing-weight gradient (`get_rows_back`, batched) as well;
  - the input gradient of quantized dense matmuls (`out_prod`) ran on the CPU; now on CUDA (Qwen3-4B: ~90 s -> ~1 s per step);
  - AdamW with two GPUs (optimizer state now next to its parameter) and the scheduler size for training graphs.
- Verified: Qwen3-4B attention LoRA perplexity 15.3 -> 12.7 on held-out text; Qwen3-Coder-30B-A3B expert and attention LoRA converge; Kolibri-1 (31.5 GiB, experts in RAM) trains with `--no-op-offload` at lr 1e-5.

## 2026-10-06

- **`-fit` works:** automatic placement of layers, experts and context to free device memory (upstream `common/fit.cpp`); until now the option was a stub without effect. Parameters set by hand (`-ngl`, `-ts`, `-ot`, `-ncmoe`) are kept. Kolibri-1 Q3_K_S with `-fit` and the GPUs listed so that the RAM-expert layers land on the x16 GPU: prompts at 596 t/s instead of 454 with the hand placement; `GGML_OP_OFFLOAD_MIN_BATCH=256` cuts the time to the first token of short prompts from 3.7 s to 1.0 s.
- q4_0 K/V in the tensor-core decode kernel: Qwen3.8-27B with q4_0 KV decodes 18.3 t/s at 74k context instead of 10.8 (attention 865 -> 249 µs per step at 32k).
- Fixed: the CUDA `ktq1_1` quantizer still rounded stochastically; it now matches the CPU reference.
- TurboQuant code cleanup: one template per role for the KTQ helpers instead of one copy per bit width, type-family macros (`GGML_TYPE_IS_KTQ`, `GGML_TYPE_IS_VTQ`) instead of hand-written type chains (about 1200 lines less). Perplexity unchanged.

## 2026-10-05

- **MoE expert cache** (`--moe-cache-mib N`, upstream PR #29887) (removed 2026-10-09: no gain in our setups): an LRU cache in VRAM for experts kept in host memory (`-cmoe` / `-ncmoe` / `-ot`). Decode batches (up to 32 tokens) remap the selected experts to cached copies instead of reading them over PCIe. With several GPUs the cache sits on the device whose layers keep the most experts in host memory; pipeline parallelism is turned off while the cache is active.
- Fixed: the server crashed with a null context when the context could not be created (for example out of memory); it now exits with an error.
- Removed: the DiffusionGemma text-diffusion model, its examples, CUDA sampler, context API and WebUI preview.
- Removed: the inline KTQ MMA flash-attention path (dead since the split dequant + tensor-core path); `vtq_mixed` is no longer offered on the command line (the type enum stays for compatibility).

## 2026-10-04

- **TurboQuant KV fix:** the CUDA readers applied the KTQ sign bits inverted, so every dequantized K value was negated, and the CUDA quantizers used stochastic rounding. CUDA now writes bytes identical to the CPU reference (Qwen3.8-27B `ktq2_1` K: PPL 16.8 -> 6.09, f16 6.04).
- **TurboQuant KV speed (2x RTX 2060, Qwen3.8-27B Q4_K_M, tensor split, 118k context):** decode 6.5 -> 15.8 t/s with `ktq2_1`/`vtq2_1` (f16 KV: ~18.5 t/s at a 112k maximum context), prefill 18 -> 194 t/s.
  - All KTQ blocks share one RHT sign pattern, so Q is rotated once per query instead of per K block.
  - Batches with TurboQuant V dequantize K/V to f16 and use the tensor-core kernel.
  - New decode kernel for quantized KV with grouped-query attention: one block per GQA group, a whole warp per K/V row, the column dot products reduced together, codebooks in shared memory. It also takes q8_0 and q5_0 K/V (q8_0 decode is now faster than f16) and the sparse attention of Qwen3.8-Flash-Next.
  - Warp-cooperative TurboQuant quantization when writing the KV cache.
  - Tensor-core decode kernel for TurboQuant and q5_0 KV (`GGML_CUDA_TQ_WMMA=0` disables it): attention 12-29 % faster than the GQA kernel.
- KV type guidance from perplexity: `ktq4_1`/`vtq4_1` equals f16 on Qwen3.8-27B and Ternary-Bonsai-2-27B; `ktq2_1`/`vtq2_1` costs about +2.6 % there (these perplexity runs kept K in f16 during the prompt, see 2026-10-10; superseded by the KL divergence table of 2026-10-11).
- q5_0 K/V flash attention without `GGML_CUDA_FA_ALL_QUANTS` (tensor cores for batches, the GQA kernel for decode).
- **K2-Horizon-MoVA-36B-A4B** (`k2-horizon`, MoE with routed value experts in attention). Q3_K_M on 2x RTX 2060: 47 t/s decode, 840 t/s prefill. With `ktq4_1`/`vtq4_1` KV plus `--tq-protect-layers 4` the PPL is +0.8 % over f16 at about a third of the KV memory (whether K was quantized during the prompt is not recorded, see 2026-10-10).
- Tensor split with a quantized KV cache (attention rotation, staging cache, views of row-split tensors) and for routed value experts.
- Qwen3.8-Flash-Next: the TurboQuant deferred-staging options now reach its hybrid memory (`--no-tq-deferred-k/v` were ignored).
- Fixed: the fused Gated DeltaNet state gather could read freed row ids (illegal memory access on long prompts with hybrid Qwen3.5 / 3.8 models).
- Fixed: Gemma 4 prompt processing with TurboQuant KV fell back to the vector kernel at head size 512 and was several times slower.
- Fixed: gpt-oss (and other graphs without an output-ids null check) crashed while reserving the compute graph.
- Tensor-core decode kernel at head size 512 (Gemma 4 global layers with GQA 8-16): Gemma-4-12B with `ktq4_1`/`vtq4_1` decodes 28.8 t/s at 32k context instead of 16.4 (f16 KV: 31.0). q5_0 K/V at head size 512 no longer falls back to the CPU.
- **Aleph Alpha Kolibri-1** (`kolibri1`): 78B MoE, 3.5B active, German/English; router that selects on logits plus bias and weights by the unbiased sigmoid, NoPE full-attention layers. Port based on the patches by Seraphiel102. Q3_K_S on 2× RTX 2060 with part of the experts in RAM: ~38 t/s decode.
- Tensor-core decode kernel at head size 64 with attention sinks: gpt-oss-20b with `ktq4_1`/`vtq4_1` decodes 40 t/s at 64k context instead of 6.8.
- Fixed: the vector flash-attention kernel with KTQ K at head size 64 trapped on the GPU (gpt-oss crashed on the first decode with TurboQuant KV).
- Chat templates: a null left operand of `in` is a plain lookup (upstream fix, needed for the Kolibri-1 template).

## 2026-10-03

- Tensor split (`-sm tensor`) across GPUs without P2P or NCCL. Partial sums are reduced through mapped pinned host memory; `GGML_CUDA_HOST_ALLREDUCE_BF16=1` sends bf16 to halve link traffic, `GGML_CUDA_HOST_ALLREDUCE=0` disables the path.
- Ternary weight types `PQ2_0` and `PTQ1_0` with Hadamard-rotated activations and CUDA mat-vec / MMQ kernels (Ternary-Bonsai-2-27B).
- Qwen3.8 and Qwen3.8-Flash-Next (`qwen4exp`) support, including sparse flash attention for the compressed-attention indexer.
- Faster Gated DeltaNet layers for the hybrid Qwen3.5 / 3.8 models (state gather and gate activations inside the kernel).
- DFlash / DFlash2 block-diffusion speculative decoding.
- MoE LoRA fine-tuning on quantised models (`--train-skip-regex`, `MUL_MAT_ID` backward). See [docs/finetune.md](docs/finetune.md).

### Known issues

- TurboQuant KV (`ktq2_1` / `vtq2_1`) produced garbage output on Qwen3-4B-Instruct: this was the inverted KTQ sign convention, fixed on 2026-10-04. Small models with strong outlier channels (Qwen3-4B) stay sensitive to 2-3 bit KV; use `ktq4_1` or q8_0 there.

## 2026-09

- Qwen3.8-Flash-Next (`qwen4exp`) port: fused hyper-connection ops, per-layer n-gram embeddings, the compressed-attention
  indexer with sparse flash attention at head size 256, conversion of real checkpoints, model saver and
  `test-llama-archs` coverage (released 2026-10-03).
- Ternary weight types `PQ2_0` / `PTQ1_0` (groups of 128, Hadamard-rotated activations) for Ternary-Bonsai-2-27B.
- PCIe peer-to-peer between two RTX 2060 investigated on four paths: Turing consumer GPUs cannot do it in hardware, which
  led to the tensor split through pinned host memory (2026-10-03).

## 2026-08

- **DFlash / DFlash2 block-diffusion speculative decoding:** draft model and speculator, features from several target
  layers, token embeddings shared with the target, MRoPE, trimming of the draft KV tail. Code generation on 2× RTX 2060
  about 1.7-1.8x faster (26-28 t/s instead of 15.5 t/s, acceptance up to 100 %).
- Qwen3.8-27B (dense Gated DeltaNet hybrid) runs; Gated DeltaNet tests with several draft tokens per step (MTP).
- Upstream picks for vision, reasoning output, correctness and the server.

## 2026-07

- Unified Gemma 4 vision + audio projector (`gemma4uv` / `gemma4ua`).
- Upstream picks for KQ masks, sliding-window attention and n-gram drafts (out-of-bounds read when the prompt shrinks).
- VTQ: codebook scale folded into the V dequantization.

## 2026-06

- **MTP speculative decoding:** upstream MTP integration (model classes, libllama MTP API, draft flags, server
  speculation) plus an n-gram hybrid with a pretrained static cache. Qwen3.6-35B-A3B IQ2_XXS on 2× RTX 2060: 80 t/s on
  free text, 176 t/s on repeated content. The Gemma 4 assistant MTP head is a net loss on real content in our tests.
- Vision projector and speculation in the same server (speculation is skipped for requests with media).
- Fixed: the `ngram-*` and `draft-simple` speculation types could corrupt the output.
- Fixed: `llama-finetune` crashed in the warm-up pass after upstream merges (fused Gated DeltaNet detection) and two
  follow-up regressions; the MoE training pipeline runs end to end again.
- Dequantization kernels with several warps per block and pre-scaled VTQ codebooks; Vulkan KTQ2_1 dequant test harness.
- Eagle3 draft-head infrastructure: hidden states from three layers, GGUF keys, head graph fusion, converter for HF
  checkpoints (dormant until a trained head loads).

## 2026-05

- **TurboQuant v8:** short type names `ktq1`-`ktq4` / `vtq1`-`vtq4`, new `vtq3_v8` (3.625 bpw, trellis with two fp16
  outliers per block); `--no-tq-deferred-k/-v` for GPUs with little memory.
- `ktq2_1` + `vtq2_1` could end long code generations early; the recommendation moved to `vtq2_2` (2026-05-03).
- **LoRA fine-tuning on quantized MoE models:** `MUL_MAT_ID` adapter gradient, LoRA on the expert tensors (3D adapters),
  adapters saved as `.lora.gguf`, `--lora-train-target/-rank/-alpha`, adapter flush on SIGTERM / SIGINT, layer split over
  two GPUs; Qwen3.6-35B-A3B IQ2_XXS trains on one 12 GB GPU.
- `GGML_OP_QUANTIZE_DEQUANTIZE_FAKE` with a straight-through backward (groundwork for quantization-aware training).
- Vulkan backend tuned for Turing (KV rows per thread).
- Inline tensor-core kernel for KTQ+VTQ prompt processing: 2-3.5× faster prefill from 1k to 59k tokens (replaced on
  2026-10-05 by f16 split dequantization plus the standard tensor-core kernel).

## 2026-04

- **TurboQuant KV cache, v1-v7 (2026-04-06 to 04-14):** K quantized after a randomized Hadamard transform with Lloyd-Max
  codebooks (inspired by PolarQuant and TurboQuant), CPU reference, warp-parallel FWHT, precomputed sign bits and compact
  blocks (3.5 / 4.5 / 5.5 bpw), K·Q dot product in the Hadamard domain (decode +65 % on Turing over v6). QJL was tried and
  removed.
- 2026-04-15: garbage output with flash attention and TurboQuant K and V together traced to the interaction of the K and
  V paths; fixed in steps, with an asymmetric K/V workaround in between.
- 2026-04-16: KTQ/VTQ split; the VTQ V types are rotated in the graph and dequantize with a single codebook lookup.
- 2026-04-23: VTQ trellis types (`vtq*_2`, group Viterbi) and trellis with fp16 outliers (`vtq*_3`).
- 2026-04-24: tensor-core path for KTQ prompt processing on Turing.
- 2026-04-26: MoE speed-ups for models larger than VRAM (huge pages, `mul_mat_id` prefetch, adaptive layer split, AVX2
  FWHT): Qwen3-Next-80B decode +18.5 %.
- 2026-04-27: `--moe-pin-experts`, head size 64 fix for gpt-oss, Anthropic-compatible `/v1/messages` with prompt
  caching. XQuant cross-layer K reuse (removed 2026-10-09).
