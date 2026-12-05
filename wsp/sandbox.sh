#!/bin/bash
# Run codex (or a command) for one WSP run inside a bubblewrap file-system view.
# The whole home directory is hidden except: the run's session directory (read-write),
# the base model and the Python environment (read-only). In codex mode codex also gets its
# program files (read-only) and this run's own codex home runs/wsp/RUN/codex (read-write),
# into which the account's login file is bind-mounted. Datasets, official holdout sets, the
# rest of runs/, the account's other codex sessions and every other project are invisible.
#   bash wsp/sandbox.sh codex RUN [codex args...]   interactive agent session
#   bash wsp/sandbox.sh codex RUN resume THREAD_ID   continue the run's earlier codex thread
#   bash wsp/sandbox.sh run RUN COMMAND...           a command, additionally without network
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:?usage: sandbox.sh codex|run RUN ...}"
run="${2:?usage: sandbox.sh codex|run RUN ...}"
shift 2
session="$ROOT/wsp/sessions/$run"
config="$ROOT/runs/wsp/$run/run.json"
if [[ ! -d "$session" || ! -f "$config" ]]; then
    echo "Unknown run: $run" >&2
    exit 2
fi
field() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$config" "$1"; }
model="$(field model_path)"
venv="$ROOT/.venv-grpo"
base_env="$(sed -n 's/^home *= *//p' "$venv/pyvenv.cfg")"
base_env="${base_env%/bin}"

args=(--ro-bind / / --dev /dev --tmpfs /tmp --unshare-pid --proc /proc --die-with-parent
      --tmpfs "$HOME")
# Other projects and datasets on a standalone host may live outside HOME.
# Hide the shared data trees before restoring only this run's base model.
for hidden in /data /scratch; do
    if [[ -d "$hidden" ]]; then args+=(--tmpfs "$hidden"); fi
done
args+=(
      --ro-bind "$base_env" "$base_env"
      --ro-bind "$venv" "$venv"
      --ro-bind "$model" "$model"
      --bind "$session" "$session"
      --setenv HOME "$HOME"
      --setenv TMPDIR "$session/tmp"
      --setenv PATH "$venv/bin:/usr/local/bin:/usr/bin:/bin"
      --setenv LD_LIBRARY_PATH "$base_env/lib"
      --setenv OMP_NUM_THREADS "${WSP_THREADS:-16}"
      --setenv HF_HUB_OFFLINE 1
      --setenv TRANSFORMERS_OFFLINE 1
      --chdir "$session")
mkdir -p "$session/tmp"

case "$mode" in
    codex)
        release="$(readlink -f "$HOME/.codex/packages/standalone/current")"
        codex_home="$ROOT/runs/wsp/$run/codex"
        mkdir -p "$codex_home"
        if ! grep -qs "trust_level" "$codex_home/config.toml"; then  # no folder-trust dialog at startup
            printf '[projects."%s"]\ntrust_level = "trusted"\n' "$session" >> "$codex_home/config.toml"
        fi
        args+=(--ro-bind "$release" "$release"
               --bind "$codex_home" "$codex_home"
               --bind "$HOME/.codex/auth.json" "$codex_home/auth.json"
               --setenv CODEX_HOME "$codex_home")
        subcommand=()
        if [[ "${1:-}" == resume ]]; then subcommand=(resume); shift; fi
        exec bwrap "${args[@]}" "$release/bin/codex" "${subcommand[@]}" \
            -m "$(field agent_model)" -c "model_reasoning_effort=\"$(field reasoning_effort)\"" \
            -c "check_for_update_on_startup=false" \
            -s workspace-write -a never --no-alt-screen -C "$session" "$@"
        ;;
    run)
        exec bwrap --unshare-net "${args[@]}" "$@"
        ;;
    *)
        echo "Unknown mode: $mode" >&2
        exit 2
        ;;
esac
