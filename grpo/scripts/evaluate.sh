#!/bin/bash
# Evaluate any model or LoRA adapter on a task's official test set with the fixed protocol of a
# configuration NAME (grpo/configs/NAME.json, e.g. math or qwen3-0.6b/math): the same prompt,
# greedy decoding, batch size and grading as runs/grpo/NAME.
#   bash grpo/scripts/evaluate.sh NAME MODEL_DIR OUTPUT_DIR
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_runtime.sh"
if (( $# != 3 )); then
    echo "usage: bash grpo/scripts/evaluate.sh NAME MODEL_DIR OUTPUT_DIR" >&2
    exit 2
fi
exec "$GRPO_PYTHON" -u -m grpo.evaluate --config "grpo/configs/$1.json" --split test --model "$2" --output "$3"
