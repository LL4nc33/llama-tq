#!/bin/bash
# Trains one task of gen_tasks.py and scores the base model and the adapter, then measures how far the adapter moves the
# model on general text (KL divergence to the base model).
# Usage: run_task.sh BIN_DIR MODEL TASK OUT_DIR [extra llama-finetune args]
#   environment: CTX (window, default 512; werkzeug needs 1024 for the tool definitions), UB (physical batch, default
#   CTX; smaller saves memory, the gradient is then cut at the ubatch boundaries of a window), TARGET (LoRA target regex,
#   default attention and Gated DeltaNet projections), EPOCHS (2), LR (1e-4), PORT (8899), SERVER_ARGS (extra
#   llama-server args, e.g. -ngl 99), KLD_TEXT (text file for the KL divergence; skipped if unset), KLD_CHUNKS (20)
# The device is chosen by the caller (CUDA_VISIBLE_DEVICES, GGML_VK_VISIBLE_DEVICES, -ngl 0 in the extra args).
# Writes OUT_DIR/TASK-summary.txt.
set -u
B=$1; M=$2; T=$3; O=$4; shift 4
D=$(cd "$(dirname "$0")" && pwd)
CTX=${CTX:-512}; UB=${UB:-$CTX}; EPOCHS=${EPOCHS:-2}; LR=${LR:-1e-4}; PORT=${PORT:-8899}
TARGET=${TARGET:-'^blk\.[0-9]+\.(attn_(q|k|v|output|qkv|gate|qkv_gate)|ssm_out)\.weight$'}
REASONING=off; [ "$T" = denken ] && REASONING=on
mkdir -p "$O"; cd "$O"; S=$T-summary.txt; : > $S
[ -f "$T-train.jsonl" ] || python3 "$D/gen_tasks.py" "$T" > /dev/null
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-}

score() { # name [lora]
  local args=(); [ -n "${2:-}" ] && args=(--lora "$2")
  "$B/llama-server" -m "$M" -c 8192 --jinja --reasoning $REASONING --cache-ram 0 --host 127.0.0.1 --port $PORT \
    ${SERVER_ARGS:-} "${args[@]}" > server-$T-$1.log 2>&1 &
  local pid=$!
  for i in $(seq 300); do curl -s -m 2 127.0.0.1:$PORT/health | grep -q ok && break; kill -0 $pid 2>/dev/null || break; sleep 2; done
  python3 "$D/eval_tasks.py" $PORT $T --misses > eval-$T-$1.txt 2>&1
  echo "$1: $(tail -1 eval-$T-$1.txt)" | tee -a $S
  kill $pid; wait $pid 2>/dev/null
}

score base
# adapters of an earlier run must not be scored if this one fails
rm -f $T.lora.gguf $T.lora.gguf.best $T.lora.gguf.opt $T.lora.gguf.state
t0=$(date +%s)
"$B/llama-finetune" -m "$M" -f $T-train.jsonl -o $T.gguf --lora-train-target "$TARGET" --lora-train-rank 16 \
  --lora-train-alpha 32 -opt adamw -lr $LR --epochs $EPOCHS -val-split 0.1 -c $CTX -b $CTX -ub $UB \
  --reasoning $REASONING "$@" > train-$T.log 2>&1
echo "train: exit $? $(( $(date +%s) - t0 )) s; $(grep -a 'validation loss' train-$T.log | tail -1 | sed 's/.*epoch/epoch/')" | tee -a $S
# the adapter with the best validation loss when there is one (the last epoch can be worse)
A=$T.lora.gguf; [ -f $A.best ] && A=$A.best
[ -f $T.lora.gguf ] && { echo "evaluated: $A" >> $S; score adapter $A; }

if [ -n "${KLD_TEXT:-}" ] && [ -f $T.lora.gguf ]; then
  P=(-m "$M" -f "$KLD_TEXT" --chunks ${KLD_CHUNKS:-20} -c 512 ${SERVER_ARGS:-})
  "$B/llama-perplexity" "${P[@]}" --kl-divergence-base kld-base-$T.bin > kld-base-$T.log 2>&1
  "$B/llama-perplexity" "${P[@]}" --lora $A --kl-divergence-base kld-base-$T.bin --kl-divergence > kld-$T.log 2>&1
  echo "KL divergence to the base model on general text: $(grep -a -E 'Mean +KLD' kld-$T.log | tr -s ' ' | cut -c1-60); same top token $(grep -a -E 'Same top p' kld-$T.log | tr -s ' ' | cut -c1-40)" | tee -a $S
fi
