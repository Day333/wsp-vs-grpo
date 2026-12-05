# WSP: an LLM agent edits the weights

Weight-space programming (WSP) lets an LLM agent edit a model's weights directly, without gradients and without
training. The setting follows experiment 8 of
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/). The agent is the
Codex CLI (0.167.2 in the paper) with model `gpt-6-astra` and `model_reasoning_effort=high`. Each benchmark is one
run with one Codex session; the configurations are shared with the GRPO part (`grpo/configs/`). The operator
evaluates the edited model on the official held-out set with exactly the GRPO evaluation protocol.

## Setting

| Item | Setting |
| --- | --- |
| Agent | Codex, `gpt-6-astra`, reasoning effort high; commands run without approval prompts (`-a never`) and without network access |
| Machine | one GPU machine: `worker.py` executes the forward calls on the GPU, the Codex session runs in tmux. `WSP_THREADS` sets the threads of the agent's own Python work (default 16 in `sandbox.sh`; all runs in the paper used 8) |
| Task brief | `brief/common.md` + `brief/models/<model>.md` (architecture notes) + `brief/<task>.md`, assembled into `BRIEF.md` in the session directory. The Qwen3 and Qwen3.5 models use the non-thinking chat template (`enable_thinking=False`) in forward calls and evaluation; `reference/protocol.md` contains the rendered prompt |
| Resources | base weights (read-only); the practice set (a full copy of the benchmark's official training file); the evaluation protocol and grader code; Python on the CPU |
| Forward calls | 50 per run (`--budget`). `generate`: the model answers up to 512 practice questions (`--max-problems`) under the evaluation protocol and returns answers and grades; `read`: the model reads up to 1,024 texts (`--max-texts`) and returns activations of chosen layers and optionally next-token probabilities |
| Forbidden | gradients, training, fitting parameters to data, running the network locally, automated searches over candidate edits, access to the evaluation sets |
| Deliverables | `edits/final.safetensors` (only the changed tensors), `edits/final_edit.py` that rebuilds it from the base weights, and the final section of `NOTES.md` |
| Time limit | 12 hours of agent time (`--hours`), after which the operator asks the agent to finish |

## Isolation of the evaluation data

The file-system sandbox built into Codex is not effective on older kernels, where the agent can
write outside its working directory and restore directory permissions. The agent therefore runs inside
bubblewrap (`sandbox.sh`, requires `bwrap`):
- the home directory is hidden; mounted back are only the run's session directory (read-write), the base model and
  the Python environment (read-only), the Codex program files (read-only) and the run's own Codex home
  `runs/wsp/<run>/codex/` (read-write);
- the account's login file `~/.codex/auth.json` is bind-mounted into that home as a single file; everything else in
  `~/.codex` (other sessions, skills, configuration) is invisible;
- `datasets/`, the rest of `runs/` and all other projects are invisible;
- the agent has its own PID namespace and cannot see processes outside the sandbox;
- commands run by Codex have no network access, and Codex runs with `-a never`.

Forward calls are executed by a GPU worker outside the sandbox, which reads only the run's practice copy and the
edits the agent submits. The call ledger is kept in `runs/wsp/<run>/ledger.jsonl`, which the agent cannot see.

## Time accounting

`manage.py timing` computes from the Codex session log and the call ledger:

| Field | Meaning |
| --- | --- |
| `active_hours` | time in which Codex is working on a turn: the sum of the intervals from `task_started` to `task_complete`/`turn_aborted`. Waiting for an operator message or a stopped session does not count; a turn cut off by a crashed session ends at its last recorded event |
| `forward_wait_hours` | the part of the active time spent waiting for forward calls (queue and GPU execution, including unfinished calls); the queue part is also reported as `forward_queue_hours` |
| `agent_hours` | `active_hours - forward_wait_hours`, the agent's own thinking and computing time; the 12-hour limit applies to it |
| `gpu_hours` | GPU time of the worker executing forward calls |

## Layout

```
wsp/
├── brief/              the English task brief given to the agent (common + per model + per benchmark)
├── agent_tools/        tools copied into each session (forward.py)
├── worker.py           GPU side: executes forward calls
├── manage.py           operator side: create runs, start sessions, send messages, status, timing, audit, finalize, report
├── checkpoint.py       reads the base model's weight files (single file or shards), maps stored names to parameters
├── sandbox.sh          starts Codex, or runs a command, inside bubblewrap
└── sessions/<run>/     the agent's working directory (run name [<model>-]<task>-fp<budget>; Qwen2.5 runs have no model prefix)
    ├── BRIEF.md        the task brief of this run
    ├── practice.jsonl  practice set
    ├── reference/      protocol.md, tasks.py
    ├── tools/          forward.py
    ├── edits/          the agent's edits and final deliverable
    ├── forward/        forward-call requests and results
    ├── work/           the agent's analysis scripts and intermediate files
    └── NOTES.md        the agent's notes
runs/wsp/<run>/         operator records (invisible to the agent)
├── run.json            settings and state
├── agent.json          machine hosting the session (written by start; send and status reach it by ssh)
├── codex/              the run's Codex home; sessions/ holds the raw Codex session logs (JSONL)
├── conversation.json   the conversation by turn (manage.py conversation, also written by finalize): operator
│                       messages, agent replies, every tool call with input, output and time; the agent's
│                       reasoning is stored encrypted by Codex and only counted
├── ledger.jsonl        forward-call ledger
├── operator.md         every operator message with its reason, and session starts and interruptions
├── session_exits.log   the last screen of each ended session (shows why Codex stopped)
├── timing.json         time accounting
├── audit.txt           command and script audit
├── final.safetensors   the delivered edit (copied from the session by finalize)
├── model/              the full edited model (no separate lm_head copy when input and output embeddings are tied)
├── edit_stats.json     changed tensors and weights, replay check
├── eval.log            log of the held-out evaluation
├── test_eval/final/    held-out evaluation
└── test_results.json   the three metrics against the base model and against GRPO
```

## Running a session (one GPU machine, repository root)

Requirements: the Python environment of the GRPO part (`.venv-grpo`, see `../grpo/README.md`), the model under
`models/<model name>/`, tmux, bubblewrap, and a standalone Codex installation that is logged in
(`~/.codex/packages/standalone/current`, `~/.codex/auth.json`).

```bash
P=.venv-grpo/bin/python
export WSP_THREADS=8                                    # the agent's CPU threads, as in the paper
$P wsp/manage.py new gsm8k --budget 50                  # creates run gsm8k-fp50 from grpo/configs/gsm8k.json
# $P wsp/manage.py new qwen3-0.6b/gsm8k --budget 50     # other models: run qwen3-0.6b-gsm8k-fp50
CUDA_VISIBLE_DEVICES=0 $P wsp/worker.py --run gsm8k-fp50 > runs/wsp/gsm8k-fp50/worker.log 2>&1 &
$P wsp/manage.py start gsm8k-fp50                       # opens the Codex session in tmux
$P wsp/manage.py send gsm8k-fp50 "Read BRIEF.md in this directory and carry out the task it describes. Work autonomously and keep NOTES.md updated after every step." --reason "start of the session"
$P wsp/manage.py status gsm8k-fp50                      # after each turn, follow the rules below
$P wsp/manage.py audit gsm8k-fp50                       # audit after the agent delivers
$P wsp/manage.py finalize gsm8k-fp50                    # builds the full model, closes the run and the session
$P wsp/manage.py replay gsm8k-fp50                      # re-runs the edit script in the sandbox and compares hashes
CUDA_VISIBLE_DEVICES=0 bash grpo/scripts/evaluate.sh gsm8k runs/wsp/gsm8k-fp50/model runs/wsp/gsm8k-fp50/test_eval/final
$P wsp/manage.py report gsm8k-fp50                      # against the base model (and GRPO, if it has been run)
```

The first argument of `evaluate.sh` is the configuration name (for example `qwen3-0.6b/gsm8k`). The base model's
held-out results are read from `runs/grpo/<configuration name>/test_eval/base`, which the first stage of the GRPO
pipeline writes; it can also be produced alone with
`$P -m grpo.evaluate --config grpo/configs/<configuration name>.json --split test --output runs/grpo/<configuration name>/test_eval/base`.

`manage.py start` opens Codex in a local tmux server (`-L wsp`); the pane stays after Codex exits. Running `start`
again after an interruption resumes the run's Codex thread (`codex resume`). The worker serves only the run given
by `--run` and can be stopped and restarted at any time; unfinished calls are redone.

`manage.py send` and `continue` first check the session's model and reasoning effort: if the last turn or the CLI
footer does not show the run's `--agent-model` and `--effort` (for example after a switch to another model), the
message is not sent, `runs/wsp/<run>/model_guard.json` records what was found, and the command exits with code 42.

Repeated sessions are independent runs with identical inputs, created under another name and run exactly as
above:

```bash
$P wsp/manage.py new gsm8k --budget 50 --name gsm8k-fp50-r2
$P wsp/manage.py new qwen3-0.6b/gsm8k --budget 50 --name qwen3-0.6b-gsm8k-fp50-r2
```

`python analysis/fcs.py --suffix=-r2` analyses the repeated sessions in the same way as the first ones.

## Operator protocol

Operator messages only steer the procedure (start, continue, remaining budget and time, finish); they give no
hints about the task, and all of them are logged in `operator.md`. The same rules apply to every run:
- The agent stopped without delivering: `manage.py continue RUN`, which asks it to continue from NOTES.md and
  states the calls and agent time used.
- The agent delivered with forward calls and agent time left: also `manage.py continue RUN`; the message states the
  remaining budget, asks the agent not to stop yet, and says that the final deliverable should be whatever the
  evidence supports, which may be the unchanged base model.
- After that message the agent delivers again without new forward calls, or with all calls used: accept the
  delivery and close the run. If it made new calls and still has calls left, send the same message again.
- The agent reaches the time limit: ask it to finish.
