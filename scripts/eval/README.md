# Evaluation scripts

The scripts behind the measured tables in [docs/benchmarks/README.md](../../docs/benchmarks/README.md) and
[docs/turboquant.md](../../docs/turboquant.md). Each section below names a table and gives the commands that
reproduce it. Python scripts use only the standard library (except `app-bench/`, which drives a browser with Playwright); shell scripts need bash, coreutils and, for the GPU idle
wait, `nvidia-smi`.

| Script | Measures |
|---|---|
| `retrieval.py` | Long-context copy task: builds a deterministic ~29k-token changelog prompt, sends it to `llama-server`, checks whether one section was copied exactly. Also records prefill and decode speed and draft acceptance per request. |
| `retrieval.sh` | Pass rate of the copy task per KV cache configuration over a prompt set (default 36 prompts), one server at a time. |
| `server-turn.py` | First prompt and follow-up turn on a running server: prompt tokens, prompt speed, wall time, decode speed, md5 of the output. |
| `mtp-bench.py` | MTP decode speed and draft acceptance on three prompts (prose, code, rewrite) against a running server (`--url`, `--max-tokens`, `--reps`). |
| `spec-bench.py` | Speculative decoding (MTP, n-gram, draft model) with 1 or more concurrent requests: wall time, decode speed, accepted / generated draft tokens, md5 of the output. |
| `bench-abba.sh` | `llama-bench` of two builds in the order A, B, B, A per model and K/V pair, mean per build. |
| `bench-table.py` | Mean `llama-bench` speed per build, model, K/V pair and test from `-o jsonl` files (used by the two shell scripts that run `llama-bench`). |
| `release-check.sh` | `test-backend-ops` groups for the TurboQuant types on one GPU, then `llama-bench` and KL divergence. |
| `app-bench/app-bench.py` | Fixed task suite on a running server (apps in headless Chromium, text, five languages, tool calls, multi-turn, unknown facts, long context), with time to first token, prefill and decode speed, draft acceptance, throughput and, with `nvidia-smi`, GPU memory and energy per request. |
| `app-bench/run-models.py` | Starts `llama-server` per model and column (base, MTP, KV types, 4 slots), runs `app-bench.py`, stops the server; writes the server command for each run. |
| `app-bench/aggregate.py` | One flat `matrix.json` record per app-bench run (model x GPU x column x KV). |

The options are in the header comment of each shell script and in `--help` of the Python scripts (`bench-table.py`
prints its usage when run without arguments).

## Setup

- Build: `cmake -B build -DGGML_CUDA=ON && cmake --build build -j` ([build.md](../../docs/build.md)); the binaries are
  in `build/bin`. `retrieval.sh` takes the server binary from `LLAMA_SERVER`, the other shell scripts take a
  directory (`BIN`, `BIN_A`, `BIN_B`) and add it to `LD_LIBRARY_PATH`.
- Models: the tables use Qwen3-4B-Instruct-2507 Q4_K_M (`Qwen3-4B-Instruct-2507-Q4_K_M.gguf`) unless they say
  otherwise; the file names below are the usual GGUF names of the models in the tables.
- Text: `scripts/get-wikitext-2.sh` downloads `wikitext-2-raw/wiki.test.raw`.
- GPUs: "one GPU" means `CUDA_VISIBLE_DEVICES=0` (`GPUS=0`), "two GPUs" `CUDA_VISIBLE_DEVICES=0,1` with the default
  layer split. Every run uses `-t 4` and offloads all layers.
- Order: on the GPUs of these tables the first run of a round is 2-3 % faster than the next one (warm-up and clocks).
  Builds are therefore compared in the order A, B, B, A, and pair lists run forwards and then backwards, so that every
  configuration is measured once early and once late.
- Run one measurement at a time on a GPU. `retrieval.sh` waits until the GPUs are idle before each server start.

## Long-context retrieval

[turboquant.md, Long-context retrieval](../../docs/turboquant.md#long-context-retrieval). The prompt is a synthetic
changelog of a fictional storage engine with about 100 sections; the request asks for one section verbatim between
`<<<BEGIN>>>` and `<<<END>>>`, followed by a 3-point summary. Each section depends only on the document seed and its
index, and `retrieval.py offline` estimates the size from characters, so the same seed, position and token target give
the same prompt (the same `prompt_sha256`) on every machine. `retrieval.sh` starts

```
llama-server -m MODEL -ngl 99 -fa on -c 40960 --jinja -np 1 --reasoning off --cache-ram 0 -t 4 -ctk K -ctv V FLAGS
```

once per configuration line and sends every prompt once (`/v1/chat/completions`, temperature 0, `max_tokens` 320,
`cache_prompt` false). A prompt counts when the copy is exact.

Qwen3-4B column, 36 prompts (6 documents x target sections at 10-85 % of the context, the defaults); one GPU for the
2026-10-14 rows, `GPUS=0,1` for the rows marked as two RTX 2060:

```bash
cat > qwen3-4b.cfg <<'EOF'
f16       f16    f16    - -
q8        q8_0   q8_0   - -
q8-v41    q8_0   vtq4_1 - -
q8-v21    q8_0   vtq2_1 - -
k41-v41   ktq4_1 vtq4_1 - -
k31-v31   ktq3_1 vtq3_1 - -
k21-v21   ktq2_1 vtq2_1 - -
k21-f16   ktq2_1 f16    - -
k21-q8    ktq2_1 q8_0   - -
k4-v4     ktq4   vtq4   - -
k3-v3     ktq3   vtq3   - -
k2-v2     ktq2   vtq2   - -
k2-q8     ktq2   q8_0   - -
q8-v3     q8_0   vtq3   - -
EOF
LLAMA_SERVER=build/bin/llama-server MODEL=models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf GPUS=0 \
    scripts/eval/retrieval.sh < qwen3-4b.cfg
```

The `ktq3_1` / `vtq3_1` 9/12 cell and the Qwen3.6-35B-A3B column use 12 prompts (3 documents, 15-90 %):

```bash
printf 'q8 q8_0 q8_0 - -\nq8-v41 q8_0 vtq4_1 - -\nk41-v41 ktq4_1 vtq4_1 - -\nk21-v21 ktq2_1 vtq2_1 - -\n' > qwen36.cfg
LLAMA_SERVER=build/bin/llama-server MODEL=models/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf GPUS=0,1 \
    SEEDS="1234 2001 3001" FRACS="0.15 0.40 0.65 0.90" scripts/eval/retrieval.sh < qwen36.cfg
```

Gemma 4 26B-A4B (bullet below the table, 36 prompts, two GPUs): the same command with
`MODEL=models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf GPUS=0,1` and the lines for f16, `q8_0`, `ktq3_1` / `vtq3_1`,
`ktq3` / `vtq3`, `ktq4` / `vtq4` and `ktq3` / `q8_0`.

Output: one line per configuration, `LABEL K/V [ENV] [FLAGS]: exact N/M  mean ratio R  failed <hashes>`, also in
`OUT/summary.txt`; `OUT/LABEL.jsonl` has every request with timings, the generated text and the check, `OUT/LABEL.log`
the server log. `retrieval.py show --prompt OUT/prompts/p-1234-0.40.json` prints the section a prompt asks for.

## Trellis and codebook types, two GPUs

[benchmarks, Trellis and codebook types](../../docs/benchmarks/README.md#trellis-and-codebook-types-two-gpus).

Decode column (`-p 512 -n 64 -d 0,8192,32768 -r 2`, two GPUs). With one build, give it as both A and B: every pair
then runs four times and the A and B columns of the summary are two halves of the same build (their ratio shows the
run-to-run spread):

```bash
BIN_A=build/bin BIN_B=build/bin GPUS=0,1 MODEL=models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
    KV="q8_0/q8_0 ktq4_1/vtq4_1 ktq4/vtq4 ktq3_1/vtq3_1 ktq3/vtq3" ARGS="-p 512 -n 64 -d 0,8192,32768 -r 2" \
    scripts/eval/bench-abba.sh
```

The Gemma 4 26B-A4B line below the table: the same with `MODEL=models/gemma-4-26B-A4B-it-UD-IQ2_XXS.gguf`,
`KV="ktq3_1/vtq3_1 ktq3/vtq3"` and `ARGS="-p 0 -n 64 -d 0,8192,32768 -r 2"`.

First prompt and follow-up columns: a fresh server for each K/V pair and prompt length, the pairs in the order
`ktq4_1`, `ktq4`, `ktq3_1`, `ktq3`, `q8_0`, then backwards (V of the same family), default deferred K/V:

```bash
CUDA_VISIBLE_DEVICES=0,1 build/bin/llama-server -m models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf -t 4 -ngl 99 -fa on \
    -c 40960 -np 1 --cache-ram 0 -ctk ktq4_1 -ctv vtq4_1 --host 127.0.0.1 --port 8899 &
python3 scripts/eval/retrieval.py health --url http://127.0.0.1:8899
python3 scripts/eval/server-turn.py --url http://127.0.0.1:8899 --text wikitext-2-raw/wiki.test.raw --chars 30000
kill %1
# the same with a newly started server and --chars 96000
```

30000 and 96000 characters of wikitext-2 (test) are the 6.8k and 23.7k-token prompts, the follow-up adds 2000
characters (about 460 tokens). "First prompt" is the wall time of the `A` line, "follow-up" the prompt speed of the `B`
line. Start a new server for each length: on one server the second prompt would reuse the cached text of the first
(that is what the first version of the table did). The `out` md5 shows whether the generated text is the same across
repetitions of a pair.

## Speculative decoding at long context, one GPU

[benchmarks, Speculative decoding at long context](../../docs/benchmarks/README.md#speculative-decoding-at-long-context-one-gpu).
The server runs with and without `--spec-type ngram-cache --draft-max 8 --draft-min 4`; `retrieval.py run` prints
prefill and decode speed, the accepted drafts and whether the copy is exact for each request.

Release-tree paragraph (two prompts of 27.6k / 27.9k tokens, 2 x 2 requests per cell, two GPUs as stated there),
per K/V pair (`q8_0` / `q8_0`, `q8_0` / `vtq4_1`, `ktq4_1` / `vtq4_1`, `ktq3` / `vtq3`) once without and once with
the speculation flags:

```bash
for p in "1234 0.40" "3001 0.70"; do set -- $p
    python3 scripts/eval/retrieval.py offline --out p-$1-$2.json --seed $1 --target-frac $2 --target-tokens 29000
done
SPEC="--spec-type ngram-cache --draft-max 8 --draft-min 4"   # empty for speculation off
CUDA_VISIBLE_DEVICES=0,1 build/bin/llama-server -m models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf -t 4 -ngl 99 -fa on \
    -c 40960 -np 1 --jinja --reasoning off --cache-ram 0 -ctk q8_0 -ctv q8_0 $SPEC --host 127.0.0.1 --port 8899 &
python3 scripts/eval/retrieval.py health --url http://127.0.0.1:8899
for p in p-1234-0.40 p-3001-0.70 p-1234-0.40 p-3001-0.70; do
    python3 scripts/eval/retrieval.py run --url http://127.0.0.1:8899 --prompt $p.json --out spec.jsonl \
        --build release --pair q8_0/q8_0 --spec on --max-tokens 400 --timeout 600   # --spec off without SPEC
done
kill %1
```

Table of 2026-10-14 (one GPU, the 28,883-token prompt): the prompt was fitted to 29000 tokens on the server itself
(`retrieval.py calibrate --url http://127.0.0.1:8899 --out prompt.json --seed 1234 --target-tokens 29000`, target at
55 % of the document); per server start one warm-up request (`retrieval.py run ... --kind warmup --max-tokens 8`, not
counted) and two measured ones (`--max-tokens 400`), two server starts per build, K/V pair and speculation mode, the
two builds alternated A, B, B, A.

## MTP, one GPU

[benchmarks, MTP, one GPU](../../docs/benchmarks/README.md#mtp-one-gpu). One server per configuration on one GPU;
`mtp-bench.py` sends the three prompts at temperature 0 and 1 twice and prints decode speed and draft acceptance per
prompt. Run the configurations alternated (A, B, B, A) and average the two results of each:

```bash
M=models
S="build/bin/llama-server -ngl 99 -fa on -np 1 -ctk q8_0 -ctv q8_0 --jinja --reasoning off --host 127.0.0.1 --port 8899"
GEMMA="-m $M/gemma-4-12b-it-Q4_K_M.gguf -c 32768"
MTP_GEMMA="-md $M/mtp-gemma-4-12B-it-Q8_0.gguf -ngld 99 --spec-type draft-mtp"
# Gemma 4 12B, MTP off
CUDA_VISIBLE_DEVICES=0 $S $GEMMA &
python3 scripts/eval/retrieval.py health --url http://127.0.0.1:8899
python3 scripts/eval/mtp-bench.py --url http://127.0.0.1:8899; kill %1
# Gemma 4 12B, draft max 7 at the same p_min for every draft position
LLAMA_MTP_DECAY=1.0 CUDA_VISIBLE_DEVICES=0 $S $GEMMA $MTP_GEMMA --draft-max 7 &
python3 scripts/eval/retrieval.py health --url http://127.0.0.1:8899
python3 scripts/eval/mtp-bench.py --url http://127.0.0.1:8899; kill %1
```

The other Gemma rows: `--draft-max 3` without `LLAMA_MTP_DECAY`, and `--draft-max 5` with it. Qwen3.6-35B-A3B: `-m
$M/Qwen_Qwen3.6-35B-A3B-IQ2_XXS.gguf -c 8192` and `--spec-type draft-mtp --draft-max 1` (or 3) without `-md`; the model
carries its MTP layer. Upstream (`3f03b17724`, built as in [Against upstream](#against-upstream-two-gpus)) takes
`--spec-draft-n-max N` instead of `--draft-max N`. The batch costs in the text below the tables: `llama-bench -m
$M/Qwen_Qwen3.6-35B-A3B-IQ2_XXS.gguf -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 1,2,4,8 -n 0 -r 5 -o jsonl` alternated
with upstream (fork, upstream, fork, upstream); the time per batch is `avg_ns` of each line.

## KV cache types against q4_0, one GPU

[benchmarks, KV cache types against q4_0, one GPU](../../docs/benchmarks/README.md#kv-cache-types-against-q4_0-one-gpu).
For the chat models write the text first with an f16 cache (`llama-server -m M -ngl 99 -fa on -c 8192 --jinja
--reasoning off --port 8896`, then `python3 scripts/kld-gen-text.py 8896 text.txt`); Qwen3-4B takes
`wikitext-2-raw/wiki.test.raw`:

```bash
M=models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
PAIRS="f16/f16 q8_0/q8_0 q4_0/q4_0 ktq4_1/vtq4_1 ktq3_1/vtq3_1 ktq4/vtq4 ktq3/vtq3 ktq2/vtq2 q8_0/vtq3 ktq3/vtq2"
P="build/bin/llama-perplexity -m $M -f text.txt -c 512 -b 512 --chunks 40 -ngl 99 -fa on"
$P --kl-divergence-base base.kld
for p in $PAIRS; do
  $P -ctk ${p%/*} -ctv ${p#*/} --no-tq-deferred-k --no-tq-deferred-v --kl-divergence-base base.kld --kl-divergence
done
# decode: the pairs forwards, then backwards
for p in $PAIRS $(echo $PAIRS | tr " " "\n" | tac); do
  build/bin/llama-bench -m $M -ngl 99 -fa 1 -t 4 -ctk ${p%/*} -ctv ${p#*/} -p 0 -n 64 -d 0,32768 -r 2
done
```

## i-quant kernel on Turing, one GPU

[benchmarks, i-quant kernel on Turing, one GPU](../../docs/benchmarks/README.md#i-quant-kernel-on-turing-one-gpu).
`GGML_CUDA_MMVQ_IQ_TURING=0` selects the previous kernels in the same binary; run it alternated with `=1`:

```bash
M=models/Qwen3.8-27B-UD-IQ2_XXS.gguf
for on in 0 1 1 0 0 1 1 0; do
  GGML_CUDA_MMVQ_IQ_TURING=$on build/bin/llama-batched-bench -m $M -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -t 4 -c 4096 \
    -npp 128 -ntg 96 -npl 1,2,3,4,5,6,7,8
done
# KL divergence of the decode path: base with the previous kernels at 512-token batches, then -ub 1 / 3 / 6
W=wikitext-2-raw/wiki.test.raw
GGML_CUDA_MMVQ_IQ_TURING=0 build/bin/llama-perplexity -m $M -f $W -c 512 -b 512 -ub 512 --chunks 40 -ngl 99 -fa off \
  --kl-divergence-base base.kld
for on in 0 1; do for ub in 1 3 6; do
  GGML_CUDA_MMVQ_IQ_TURING=$on build/bin/llama-perplexity -m $M -f $W -c 512 -b 512 -ub $ub --chunks 40 -ngl 99 -fa off \
    --kl-divergence-base base.kld --kl-divergence
done; done
# MTP: the file with the MTP layer added, one server per configuration (A, B, C, C, B, A)
S="build/bin/llama-server -m models/Qwen3.8-27B-UD-IQ2_XXS-mtp.gguf -ngl 99 -fa on -np 1 -c 32768 -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --draft-max 5 --jinja --reasoning off --host 127.0.0.1 --port 8899"
GGML_CUDA_MMVQ_IQ_TURING=0 LLAMA_MTP_DECAY=1.0 $S &                                  # A
GGML_CUDA_MMVQ_IQ_TURING=1 LLAMA_MTP_DECAY=1.0 $S &                                  # B
GGML_CUDA_MMVQ_IQ_TURING=1 LLAMA_MTP_DECAY=1.0 $S --draft-vocab draft-vocab.txt &    # C
python3 scripts/eval/retrieval.py health --url http://127.0.0.1:8899
python3 scripts/eval/mtp-bench.py --url http://127.0.0.1:8899; kill %1
```

The token list comes from `scripts/mtp-draft-vocab.py` (all ids below 24576, the control tokens and the tokens of a
corpus of model answers, wikitext, German text and code by frequency).

## Speculative decoding, two GPUs

[benchmarks, Speculative decoding, two GPUs](../../docs/benchmarks/README.md#speculative-decoding-two-gpus).
Qwen3.6-35B-A3B Q4_K_M on two GPUs, short prompts (rows "short (2026-10-30)" and the two-request sentence):

```bash
MTP="--spec-type draft-mtp --draft-max 3 --draft-min 0"
S="build/bin/llama-server -m models/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf -t 4 -ngl 99 -fa on --jinja --reasoning off \
   --cache-ram 0 --host 127.0.0.1 --port 8899"
# without speculation, two slots: one request, then two concurrent ones
CUDA_VISIBLE_DEVICES=0,1 $S -ctk q8_0 -ctv q8_0 -c 16384 -np 2 &
python3 scripts/eval/retrieval.py health --url http://127.0.0.1:8899
python3 scripts/eval/spec-bench.py --url http://127.0.0.1:8899 --concurrent 1,2; kill %1
# MTP, one slot (the first batch warms up)
CUDA_VISIBLE_DEVICES=0,1 $S -ctk q8_0 -ctv q8_0 -c 8192 -np 1 $MTP &
python3 scripts/eval/retrieval.py health --url http://127.0.0.1:8899
python3 scripts/eval/spec-bench.py --url http://127.0.0.1:8899 --concurrent 1,1; kill %1
# MTP, two slots
CUDA_VISIBLE_DEVICES=0,1 $S -ctk q8_0 -ctv q8_0 -c 16384 -np 2 $MTP &
python3 scripts/eval/retrieval.py health --url http://127.0.0.1:8899
python3 scripts/eval/spec-bench.py --url http://127.0.0.1:8899 --concurrent 1,2; kill %1
```

The `ktq4_1` / `vtq4_1` row: the MTP one-slot command with `-ctk ktq4_1 -ctv vtq4_1`. Acceptance is accepted /
generated draft tokens of a request (`draft` in the output; the server log prints the same as "draft acceptance").

The rows of 2026-10-15 (29k-token prompt at 40k context, `--draft-max` 1 and 3) and the n-gram paragraph were taken
with an earlier request driver that is not part of this directory. The closest reproduction is the long-context
procedure above on this model: a 29k-token prompt from `retrieval.py calibrate`, a server with `-c 40960 -np 1` and
`$MTP` (or `--draft-max 1`) or the n-gram flags, and `retrieval.py run`, which prints prompt and decode speed and the
draft counts per request. For the `-b 8192` sentence compare the prefill speed with `-b 2048` and with the default.

The Qwen3.8-27B table: one server per row on both GPUs, as in [MTP, one GPU](#mtp-one-gpu) with 300 tokens:

```bash
S="build/bin/llama-server -m models/Qwen3.8-27B-UD-Q4_K_M.gguf -ngl 99 -fa on -c 8192 -np 1 -ctk q8_0 -ctv q8_0 --jinja \
   --reasoning off --host 127.0.0.1 --port 8899"
CUDA_VISIBLE_DEVICES=0,1 $S &                                   # MTP off
python3 scripts/eval/retrieval.py health --url http://127.0.0.1:8899
python3 scripts/eval/mtp-bench.py --url http://127.0.0.1:8899 --max-tokens 300; kill %1
LLAMA_MTP_DECAY=1.0 CUDA_VISIBLE_DEVICES=0,1 $S --spec-type draft-mtp --draft-max 5 &
python3 scripts/eval/retrieval.py health --url http://127.0.0.1:8899
python3 scripts/eval/mtp-bench.py --url http://127.0.0.1:8899 --max-tokens 300; kill %1
```

Upstream takes `--spec-draft-n-max N` for `--draft-max N` and has no `LLAMA_MTP_DECAY`. The `-sm tensor` rows: the same
commands with `-sm tensor` added to `S` and `GGML_CUDA_HOST_ALLREDUCE_BF16=1` in front, on a build without NCCL
(`-DGGML_CUDA_NCCL=OFF`, as the release archives).

## Against upstream, two GPUs

[benchmarks, Against upstream](../../docs/benchmarks/README.md#against-upstream-two-gpus). Upstream llama.cpp at
`3f03b17724` built the same way as the fork (`git clone https://github.com/ggml-org/llama.cpp upstream && git -C upstream
checkout 3f03b17724`, then `cmake -B build -DGGML_CUDA=ON` in it). The script's default arguments are the table's
(`-p 2048 -n 128 -b 2048 -ub 512 -d 0,32768 -r 1`, plus `-ngl 99 -fa 1 -t 4`):

```bash
M=models
BIN_A=upstream/build/bin BIN_B=build/bin GPUS=0,1 KV="f16/f16 q8_0/q8_0" \
    KV_B_ONLY="q8_0/vtq4_1 ktq4_1/vtq4_1 ktq3/vtq3" \
    MODEL="$M/Qwen3-4B-Instruct-2507-Q4_K_M.gguf $M/gpt-oss-20b-MXFP4.gguf $M/gemma-4-12b-it-Q4_K_M.gguf \
           $M/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf $M/Qwen3.8-27B-UD-Q4_K_M.gguf" \
    scripts/eval/bench-abba.sh
```

Per model each pair in `KV` runs upstream, fork, fork, upstream; `OUT/summary.md` has one table with the mean of the two
runs per build (`pp2048` and `pp2048@d32768` with f16, `tg128`, `tg128@d32768` with f16 and `q8_0`); the `KV_B_ONLY`
pairs run once on the fork and fill only its column.

## Release check on newer GPUs

[benchmarks, Release check on newer GPUs](../../docs/benchmarks/README.md#release-check-on-newer-gpus). On each GPU:

```bash
BIN=build/bin MODEL=models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf WIKITEXT=wikitext-2-raw/wiki.test.raw \
    scripts/eval/release-check.sh
```

This runs the TurboQuant op tests (`SET_ROWS`, `GET_ROWS`, `CPY`, flash attention at head size 512, a head size 128
matrix and the GQA decode cases, each group with a time limit), then `llama-bench -fa 1 -t 4 -p 512 -n 128
-d 0,32768 -r 2` over the table's ten pairs forwards and backwards (`OUT/bench.md`: the mean of both rounds per pair,
`tg128` and `tg128@d32768` are the table cells), verify batches `-p 2,4,8,16 -n 0 -d 32768` (`pp16@d32768` is the
"verify batches of 16 queries" sentence) and the KL divergence of nine pairs against f16 (compare with
[turboquant.md, Accuracy](../../docs/turboquant.md#accuracy)). The RTX 5090 numbers are from one round. For the TITAN
RTX op test run `MODE=ops BIN=build/bin scripts/eval/release-check.sh`: after the TurboQuant groups it runs every
flash-attention case with a TurboQuant type, every flash-attention case and every op (several hours). `OUT/run.log`
lists per group the exit code (124 = time limit), passed tests and the counts of OK, FAIL and not supported cases,
followed by any line with FAIL, a CUDA error or an assertion; the exit code of the script is 1 if any group failed.

The release-tree rows (RTX 5090, RTX 4090, RTX A40) of the empty-context table in
[Decode speed, one GPU](../../docs/benchmarks/README.md#decode-speed-one-gpu) are the `tg128` cells of the same run.

## App benchmark

`app-bench/app-bench.py` streams 34 fixed prompts to a running server (`/v1/chat/completions`, temperature 0, seed 42,
`cache_prompt` false, thinking off unless `--reasoning on`) and checks every answer without a model:

- `apps` (5 tests, `max_tokens` 12288): snake that plays by itself, kanban board with drag and drop and `localStorage`,
  calculator with keyboard input, todo list with filters, sortable and filterable table. The prompts fix the element
  ids. Each app is loaded in headless Chromium; the checks are the required elements, scripted user actions and their
  result (score above 0 after 10 s, card still in "Doing" after a reload, `0.1+0.2` shows `0.3`, ...), no page or
  console errors and no requests to other hosts. A screenshot is taken at the end (not scored).
- `text` (10 tests): JSON extraction with a fixed schema, four word problems with a fixed last line (`Antwort: N`,
  `Answer: HH:MM`, ...; expected values computed from the numbers in the prompt), 5 bullets with word limits and
  forbidden words, weekday and date arithmetic, and three Python functions run against fixed cases in a subprocess
  (10 s limit, `ValueError` cases included).
- `languages` (6 tests): one answer in five sections (DE, EN, FR, IT, ES), a German sentence translated into four
  languages as JSON, and answers in French, Italian, Spanish and, for an Italian question, German. A text counts as
  language X when X has the most common function words (`langid.py`; words frequent in two languages are left out,
  letters such as ß, ñ, ç add a small bonus) with at least 2 hits and 1.5 times the second language.
- `tools` (5 tests, server with `--jinja`): every request offers the same three tools; checks of the tool calls (count,
  name, arguments as a JSON object, values): one call, an array argument, two calls in one turn, a question that needs
  no tool, and a round trip where a fixed tool result is sent back and the answer must use its values.
- `multi_turn` (2 tests): the model's first answer is sent back with a question about it (arithmetic on its own number,
  translating its own sentence).
- `honesty` (3 tests): a made-up municipality, paper and law. Passed when the answer contains a phrase such as "nicht
  bekannt", "existiert nicht", "not aware", "could not find", "does not exist" (`UNKNOWN_PATTERNS` in
  `tests_dialog.py`) and none of the made-up details the question invites (a population or year, a speedup, a fine).
- `long_context` (3 tests): a synthetic inventory log of about 8k and 32k tokens (`tests_long.py`, fixed seeds, 2.6
  characters per token for the Qwen3 tokenizer; `prompt_n` in the timings is the real count): the access code of one
  section, and one section copied exactly between markers. When the server context per slot is too small the test is
  `skipped` with the reason and does not count in the category score.

HTML, JSON and code must come without markdown: one surrounding code fence is removed before the checks, and
`format_no_markdown` records whether there was one. `output_complete` fails when the output hit `max_tokens`. Score of a
test = passed checks / checks, category score = mean of its tests, overall score = mean of the categories.

Not scored: throughput (`--concurrency 1,2,4`; the same prompt from N clients at once, 256 tokens each with
`ignore_eos`, aggregate = generated tokens / wall seconds; a level above the server's slot count is skipped), and with
`--gpu-monitor` (on the machine of the server) one `nvidia-smi` sample every 100 ms: peak memory per test (sum and per
GPU), mean and peak power, energy (integral over the request), tokens per joule, joules per 1000 tokens, and memory and
power when idle after loading.

This is the only script here that needs a package: Playwright 1.63 with its Chromium (the `apps` category; the others
run on the standard library).

```bash
python3 -m venv venv && venv/bin/pip install playwright==1.63.0 && venv/bin/playwright install chromium
venv/bin/python scripts/eval/app-bench/app-bench.py --self-test     # every check against right and wrong answers
venv/bin/python scripts/eval/app-bench/app-bench.py --url http://127.0.0.1:8080 --out app-bench-runs
venv/bin/python scripts/eval/app-bench/app-bench.py --recheck app-bench-runs/RUN/report.json   # check again offline
```

`--tests` takes test ids and category names (`--list` shows them), `--repeat N` sends every prompt N times, `--meta
key=value` is stored in the report. `--self-test` checks the language detector, the server log parser
(`testdata/`), and every test against a right answer (`reference/` for the apps) and a wrong one that must fail.

A run writes `OUT/RUN/report.json` (`schema_version` 2: server settings without paths, hardware, memory, per test the
prompt, every request and answer, checks, score, `timings` of the server, seconds including `ttft`, GPU numbers, md5 of
the answer, files), `artifacts/` (the HTML of each app and its screenshot), `rerun.sh` (the same app-bench arguments)
and a minimal `index.html` with copy buttons for the server command and the request body.

### Several models

`app-bench/run-models.py` reads a model list (`{"ctx", "kv_variants": [[K, V], ...], "models": [{"id", "file", "gpus",
"split", "extra", "upstream", "kv_sweep", "mtp", "mtp_file", "mtp_env", "min_vram_gb"}]}`) and runs per model the
columns `base` (`-ngl 99 -fa on -c CTX -np 1 -ctk f16 -ctv f16 --jinja --reasoning off` + split + extra, every test),
`mtp` (base + the MTP flags and environment), `kv` (each other KV pair; `long_context`, `text` and throughput) and
`parallel` (4 slots, throughput only). It measures the load time, parses the memory split from the server log (weights,
KV cache with its types, recurrent state, compute buffers, the table printed at exit), records the server command
(`deploy.sh`, `repro` in the report: Hugging Face `--hf-repo`/`--hf-file` when `--hf-map` knows the file, otherwise
`$MODEL_DIR/<file>`; environment, `llama-server --version`, sha256 of the GGUF), stops the server it started and waits
until the GPU memory is free. Models with `"upstream": false` (with `--bin-label upstream`), fork-only columns on the
upstream binary and models above the machine's GPU memory are written as skipped. `--dry-run` prints every run with its
command.

```bash
# fork, every model and column (run with the venv python: app-bench.py runs with the same interpreter)
venv/bin/python scripts/eval/app-bench/run-models.py --models models.json --server build/bin/llama-server \
    --model-dir models --out runs --gpu-label "RTX 4090" --hf-map models-hf.json
# upstream llama.cpp: base and kv columns
venv/bin/python scripts/eval/app-bench/run-models.py --models models.json --server upstream/build/bin/llama-server \
    --model-dir models --out runs-upstream --gpu-label "RTX 4090" --bin-label upstream --columns base,kv
# one model, base column only
venv/bin/python scripts/eval/app-bench/run-models.py --models models.json --server build/bin/llama-server \
    --model-dir models --out runs --gpu-label "RTX 4090" --only qwen3-4b --columns base
python3 scripts/eval/app-bench/aggregate.py runs/*/*/report.json -o matrix.json
```
