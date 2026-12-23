#!/bin/bash

set -euo pipefail

BASE="${AV_ROOT:?}"
WORK="${EPIC_ROOT:?}"
HERE=$(cd "$(dirname "$0")" && pwd)

cd "$WORK"

export HF_HOME="$BASE/models"
export PATH="$BASE/envs/qwen/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export FORCE_QWENVL_VIDEO_READER=torchvision
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

test -f PREPARED

group="${1:?Specify gpu1 or gpu2}"

exec 9>"full/results/${group}_pipeline.lock"
flock -n 9 || exit 1

run_qwen() {
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    mode="$1"

    echo "=== QWEN $mode START ==="
    date

    flock -n "full/results/qwen_${mode}.lock" \
        "$BASE/envs/qwen/bin/python" -u \
        "$HERE"/run_qwen_block_sdpa.py \
        --mode "$mode" \
        2>&1 | tee -a "full/results/qwen_${mode}_auto.log"

    echo "=== QWEN $mode PASS FINISHED ==="
    date
}

run_deepseek() {
    unset PYTORCH_CUDA_ALLOC_CONF
    echo "=== DEEPSEEK START ==="
    date

    flock -n full/results/deepseek_visual.lock \
        "$BASE/envs/deepseek/bin/python" -u \
        "$HERE"/run_deepseek_full.py \
        2>&1 | tee -a full/results/deepseek_auto.log

    echo "=== DEEPSEEK PASS FINISHED ==="
    date
}

case "$group" in
    gpu1)
        echo "Waiting for earlier Qwen inference..."

        while pgrep -u "$USER" -f \
            '[p]ython.*run_qwen_block_sdpa.py' >/dev/null
        do
            sleep 5
        done

        run_qwen av
        run_qwen audio
        ;;
    gpu2)
        run_deepseek
        run_qwen visual
        ;;
    *)
        exit 1
        ;;
esac

echo "=== PIPELINE FINISHED ==="
date
