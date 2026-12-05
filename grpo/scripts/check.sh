#!/bin/bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_runtime.sh"
exec "$GRPO_PYTHON" -u -m unittest discover -s grpo/tests -v "$@"
