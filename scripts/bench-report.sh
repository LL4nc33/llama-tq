#!/usr/bin/env bash
# Benchmark report for llama-tq: detects the system, runs a short fixed llama-bench set on every backend it finds
# (CUDA, Vulkan, CPU) and prints a Markdown block to paste into a "Benchmark report" issue on GitHub.
#
#   scripts/bench-report.sh                      # llama-bench from PATH, build/bin, build-cuda/bin or build-vulkan/bin, next to
#                                                # this script or in the current directory
#   scripts/bench-report.sh -b path/to/bin       # the directory that holds llama-bench
#
# Options: -b DIR (llama-bench directory), -t N (CPU threads, default: llama-bench's), --cpu-only, --no-cpu,
#          --small-only (skip the 4B model), --detect-only (system block only, no downloads, no runs), -h.
# The two models (about 3.3 GB together) are downloaded once into ${XDG_CACHE_HOME:-~/.cache}/llama-tq-bench, or
# into $LLAMA_TQ_BENCH_DIR. The report holds no host name, user name or path.
set -u

SMALL_REPO="unsloth/Qwen3.5-0.8B-GGUF";           SMALL_FILE="Qwen3.5-0.8B-Q8_0.gguf"
MEDIUM_REPO="unsloth/Qwen3-4B-Instruct-2507-GGUF"; MEDIUM_FILE="Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
CACHE="${LLAMA_TQ_BENCH_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/llama-tq-bench}"

BIN=""; THREADS=""; CPU=1; GPU=1; MEDIUM=1; DETECT_ONLY=0
while [ $# -gt 0 ]; do
    case "$1" in
        -b) BIN="$2"; shift ;;
        -t) THREADS="$2"; shift ;;
        --cpu-only) GPU=0 ;;
        --no-cpu) CPU=0 ;;
        --small-only) MEDIUM=0 ;;
        --detect-only) DETECT_ONLY=1 ;;
        -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

say() { echo "$*" >&2; }

# llama-bench: -b, then PATH, then the usual build and archive places
HERE="$(cd "$(dirname "$0")" && pwd)"
for d in "$BIN" "$(dirname "$(command -v llama-bench 2>/dev/null || echo /nonexistent/x)")" \
         "$HERE/../build/bin" "$HERE/../build-cuda/bin" "$HERE/../build-vulkan/bin" "$HERE" "$HERE/.." "."; do
    if [ -n "$d" ] && [ -x "$d/llama-bench" ]; then BENCH="$(cd "$d" && pwd)/llama-bench"; break; fi
done
if [ -z "${BENCH:-}" ] && [ "$DETECT_ONLY" = 0 ]; then
    say "llama-bench not found: build llama-tq or unpack a release, then pass its directory with -b"; exit 1
fi

# --- system ---------------------------------------------------------------------------------------------------------
OS="$(. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-}")"; [ -n "$OS" ] || OS="$(uname -s)"
OS="$OS (kernel $(uname -r | cut -d- -f1), $(uname -m))"
VIRT="$(systemd-detect-virt 2>/dev/null || true)"; [ -n "$VIRT" ] && [ "$VIRT" != none ] && OS="$OS, virtual machine ($VIRT)"
CPU_NAME="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ *//')"
# ARM CPUs with several core types list one "Model name" per cluster
[ -n "$CPU_NAME" ] || CPU_NAME="$(lscpu 2>/dev/null | grep 'Model name' | cut -d: -f2- | sed 's/^ *//' | awk '!seen[$0]++' | paste -sd+ | sed 's/+/ + /g')"
TPC="$(lscpu 2>/dev/null | awk -F: '/Thread\(s\) per core/ { gsub(/ /, "", $2); print $2; exit }')"
CORES=$(( $(nproc --all) / ${TPC:-1} ))
CPU_DESC="$CPU_NAME ($CORES cores, $(nproc --all) threads)"
RAM="$(awk '/MemTotal/ {printf "%.0f GiB", $2/1048576}' /proc/meminfo)"

GPUS=()
if command -v nvidia-smi >/dev/null 2>&1; then
    while IFS=, read -r name mem drv; do
        mem="$(echo "$mem" | xargs)"; [ "$mem" = "[N/A]" ] && mem="memory shared with the CPU"
        [ -n "$name" ] && GPUS+=("$(echo "$name" | xargs), $mem, NVIDIA driver $(echo "$drv" | xargs)")
    done < <(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null)
fi
if command -v vulkaninfo >/dev/null 2>&1; then
    VK_API="$(vulkaninfo --summary 2>/dev/null | grep -m1 -i 'Vulkan Instance Version' | awk '{print $NF}')"
    while IFS='|' read -r name drv info; do
        [ -n "$name" ] && GPUS+=("$name (Vulkan): driver $drv${info:+ $info}${VK_API:+, Vulkan $VK_API}")
    done < <(vulkaninfo --summary 2>/dev/null | awk -F'= ' '
        /deviceName/  { n=$2 } /driverName/ { d=$2 } /driverInfo/ { i=$2; if (n !~ /llvmpipe|SwiftShader/) print n "|" d "|" i }')
fi
[ ${#GPUS[@]} -gt 0 ] || GPUS=("none found (nvidia-smi and vulkaninfo not available or no GPU)")
# identical GPUs once, with their count
mapfile -t GPUS < <(printf '%s\n' "${GPUS[@]}" | sort | uniq -c | sed -E 's/^ *1 //; s/^ *([0-9]+) /\1× /')

# --- runs -----------------------------------------------------------------------------------------------------------
ROWS=(); BUILD=""; RAN=()
field() { sed -n "s/.*\"$1\": *\"\{0,1\}\([^\",}]*\)\"\{0,1\}.*/\1/p" <<<"$2"; }

download() {  # repo file -> path
    local repo="$1" file="$2" out="$CACHE/$2"
    if [ ! -s "$out" ]; then
        mkdir -p "$CACHE"
        say "downloading $file from huggingface.co/$repo ..."
        if command -v curl >/dev/null 2>&1; then
            curl -fL --retry 3 -o "$out.part" "https://huggingface.co/$repo/resolve/main/$file" || return 1
        else
            wget -q -O "$out.part" "https://huggingface.co/$repo/resolve/main/$file" || return 1
        fi
        mv "$out.part" "$out"
    fi
    echo "$out"
}

bench() {  # label model-path args... -> table rows
    local label="$1" model="$2"; shift 2
    local out line
    say "llama-bench on $label: $(basename "$model") $*"
    out="$("$BENCH" -m "$model" -o jsonl -r 3 ${THREADS:+-t $THREADS} "$@" 2>/dev/null)" || true
    if [ -z "$out" ]; then
        ROWS+=("| $label | $(basename "$model" .gguf) | $* | failed | |"); return
    fi
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        local np ng nd tk tv ts sd test
        np="$(field n_prompt "$line")"; ng="$(field n_gen "$line")"; nd="$(field n_depth "$line")"
        tk="$(field type_k "$line")"; tv="$(field type_v "$line")"
        ts="$(field avg_ts "$line")"; sd="$(field stddev_ts "$line")"
        [ -n "$BUILD" ] || BUILD="b$(field build_number "$line") ($(field build_commit "$line"))"
        if [ "${np:-0}" != 0 ]; then test="pp$np"; else test="tg$ng"; fi
        [ "${nd:-0}" != 0 ] && test="$test @ d$nd"
        ROWS+=("$(printf '| %s | %s | %s | %s/%s | %.1f ± %.1f |' "$label" "$(field model_type "$line")" "$test" "$tk" "$tv" "$ts" "$sd")")
    done <<<"$out"
}

if [ "$DETECT_ONLY" = 0 ]; then
    SMALL="$(download "$SMALL_REPO" "$SMALL_FILE")" || { say "download failed"; exit 1; }
    [ "$MEDIUM" = 1 ] && { MEDIUM_PATH="$(download "$MEDIUM_REPO" "$MEDIUM_FILE")" || { say "download failed"; exit 1; }; }

    # the first device of every GPU backend of this build (CUDA0, Vulkan0, ...)
    if [ "$GPU" = 1 ]; then
        declare -A seen=()
        while read -r dev; do
            kind="${dev%%[0-9]*}"
            [ -n "${seen[$kind]:-}" ] && continue
            seen[$kind]=1
            RAN+=("$dev")
            bench "$dev" "$SMALL" -dev "$dev" -ngl 99 -fa 1 -p 512 -n 128
            if [ "$MEDIUM" = 1 ]; then
                bench "$dev" "$MEDIUM_PATH" -dev "$dev" -ngl 99 -fa 1 -p 512 -n 128
                # long-context decode with the default and a TurboQuant KV cache
                bench "$dev" "$MEDIUM_PATH" -dev "$dev" -ngl 99 -fa 1 -p 0 -n 64 -d 4096 -ctk f16 -ctv f16
                bench "$dev" "$MEDIUM_PATH" -dev "$dev" -ngl 99 -fa 1 -p 0 -n 64 -d 4096 -ctk ktq4_1 -ctv vtq4_1
            fi
        done < <("$BENCH" --list-devices 2>/dev/null | sed -n 's/^  \([A-Za-z]*[0-9][0-9]*\): .*/\1/p')
    fi
    if [ "$CPU" = 1 ]; then
        RAN+=("CPU")
        bench CPU "$SMALL" -dev none -ngl 0 -fa 1 -p 512 -n 128
        [ "$MEDIUM" = 1 ] && bench CPU "$MEDIUM_PATH" -dev none -ngl 0 -fa 1 -p 512 -n 128
    fi
fi

# a build from a git checkout without build info: take the commit from git
if [ -z "$BUILD" ] || [[ "$BUILD" == *unknown* ]]; then
    c="$(git -C "$HERE/.." rev-parse --short=10 HEAD 2>/dev/null)"; [ -n "$c" ] && BUILD="commit $c"
fi
[[ "$BUILD" == "b0 (unknown)" ]] && BUILD="unknown (built without git)"

# --- report ---------------------------------------------------------------------------------------------------------
echo "### llama-tq benchmark report"
echo
echo "| | |"
echo "|---|---|"
echo "| llama-tq | ${BUILD:-not run} |"
echo "| OS | $OS |"
echo "| CPU | $CPU_DESC |"
echo "| RAM | $RAM |"
for g in "${GPUS[@]}"; do echo "| GPU | $g |"; done
[ ${#RAN[@]} -gt 0 ] && echo "| Backends run | ${RAN[*]} |"
if [ ${#ROWS[@]} -gt 0 ]; then
    echo
    echo "| Backend | Model | Test | KV cache (K/V) | t/s |"
    echo "|---|---|---|---|---|"
    printf '%s\n' "${ROWS[@]}"
    echo
    echo "llama-bench, 3 repetitions, flash attention on${THREADS:+, $THREADS CPU threads}; models: $SMALL_REPO $SMALL_FILE$([ "$MEDIUM" = 1 ] && echo ", $MEDIUM_REPO $MEDIUM_FILE")."
fi
