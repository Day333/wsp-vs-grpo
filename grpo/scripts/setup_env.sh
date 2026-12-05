#!/bin/bash
set -euo pipefail
GRPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$GRPO_ROOT"
GRPO_BASE_PYTHON="${GRPO_BASE_PYTHON:-python3}"
"$GRPO_BASE_PYTHON" -c 'import sys; assert sys.version_info >= (3, 11), "Python >= 3.11 is required"'
if [[ ! -x "$GRPO_ROOT/.venv-grpo/bin/python" ]]; then
    "$GRPO_BASE_PYTHON" -m venv --system-site-packages "$GRPO_ROOT/.venv-grpo"
fi
exec "$GRPO_ROOT/.venv-grpo/bin/python" -m pip install -r grpo/requirements.txt
