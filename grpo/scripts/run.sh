#!/bin/bash
# Run the full pipeline for one or more configurations, one after another:
#   bash grpo/scripts/run.sh gsm8k math boolq arc_challenge     # Qwen2.5-0.5B-Instruct
#   bash grpo/scripts/run.sh qwen3-0.6b/gsm8k qwen3-0.6b/math   # another model's configs
# A configuration NAME is grpo/configs/NAME.json; its outputs go to runs/grpo/NAME.
# Per task: base-model test evaluation -> one epoch of GRPO -> trained-model test evaluation.
# Finished stages are skipped, so rerunning continues where it stopped.
# Optional GRPO_SECONDS limits the whole call (for time-limited sessions); unset means no limit.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_runtime.sh"
if (( $# == 0 )); then
    echo "usage: bash grpo/scripts/run.sh NAME [NAME ...]   (NAME: grpo/configs/NAME.json, e.g. math or qwen3-0.6b/math)" >&2
    exit 2
fi
deadline=""
if [[ -n "${GRPO_SECONDS:-}" ]]; then deadline=$(( $(date +%s) + GRPO_SECONDS )); fi
for task in "$@"; do
    output="runs/grpo/$task"
    if grep -qs '"state": "complete"' "$output/status.json"; then
        echo "Already complete: $task"
        continue
    fi
    budget=()
    if [[ -n "$deadline" ]]; then
        left=$(( deadline - $(date +%s) ))
        if (( left < 300 )); then
            echo "Paused before $task (${left}s left)"
            exit 0
        fi
        budget=(--max-seconds "$left")
    fi
    "$GRPO_PYTHON" -u -m grpo.pipeline --config "grpo/configs/$task.json" --output-dir "$output" ${budget[@]+"${budget[@]}"}
    if ! grep -qs '"state": "complete"' "$output/status.json"; then
        echo "Paused at $task"
        exit 0
    fi
done
echo "ALL COMPLETE"
