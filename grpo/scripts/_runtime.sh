#!/bin/bash
# Generic environment setup shared by local launchers; no scheduler integration.
GRPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$GRPO_ROOT"
GRPO_PYTHON="${GRPO_PYTHON:-$GRPO_ROOT/.venv-grpo/bin/python}"
GRPO_LIBRARY_PREFIX="$("$GRPO_PYTHON" -c 'import sys; print(sys.base_prefix)')"
# Inherit the base Python's native C++ runtime instead of an older system copy.
if [[ -f "$GRPO_LIBRARY_PREFIX/lib/libstdc++.so.6" ]]; then
    export LD_LIBRARY_PATH="$GRPO_LIBRARY_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HOME="${HF_HOME:-$GRPO_ROOT/.cache/huggingface}"
mkdir -p "$HF_HOME"
