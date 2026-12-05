#!/bin/bash
# Run pending supplementary evaluations on this machine's GPU until the time budget ends:
#   bash extra/run_worker.sh [--seconds 19800]
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../grpo/scripts/_runtime.sh"
exec "$GRPO_PYTHON" -u -m extra.worker "$@"
