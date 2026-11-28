#!/usr/bin/env bash
set -euo pipefail

release_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model_size="${1:-3b}"
if [[ $# -gt 0 ]]; then shift; fi
case "$model_size" in 3b|7b) ;; *) echo "Usage: train.sh {3b|7b} [train.py options]" >&2; exit 2 ;; esac
process_count="${PAST_NUM_GPUS:-8}"
if [[ "$process_count" == 1 ]]; then
    python "$release_dir/train.py" --model "$model_size" \
        --output "$release_dir/outputs/synthetic_$model_size" "$@"
else
    python -m accelerate.commands.launch --multi_gpu --num_processes "$process_count" \
        --num_machines 1 --mixed_precision bf16 --dynamo_backend no \
        --main_process_port "${PAST_TRAIN_PORT:-29623}" \
        "$release_dir/train.py" --model "$model_size" \
        --output "$release_dir/outputs/synthetic_$model_size" "$@"
fi
