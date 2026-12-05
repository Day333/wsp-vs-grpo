"""Operator commands for WSP runs (one run = one task, one codex session, one forward-call budget).

    python wsp/manage.py new NAME [--budget 50] [--hours 12]   create runs/wsp/RUN and wsp/sessions/RUN from
                                                               grpo/configs/NAME.json (e.g. gsm8k, qwen3-0.6b/gsm8k)
    python wsp/manage.py start RUN [--wait]                    open codex in tmux wsp_RUN on this machine (resumes the run's thread)
    python wsp/manage.py send RUN "message" --reason "..."    type a message into the run's tmux session and log it
    python wsp/manage.py continue RUN                          the standard message after a turn ended (see CONTINUE)
    python wsp/manage.py status [RUN]                          budget, pending calls, agent state, active time
    python wsp/manage.py timing RUN                            write runs/wsp/RUN/timing.json
    python wsp/manage.py last RUN                              the agent's last message (after its turn ended)
    python wsp/manage.py conversation RUN                      write runs/wsp/RUN/conversation.json (also done by finalize)
    python wsp/manage.py audit RUN                             write runs/wsp/RUN/audit.txt for manual review
    python wsp/manage.py finalize RUN                          close the run and its session, build the edited model
    python wsp/manage.py replay RUN                            re-run edits/final_edit.py in the sandbox, compare hashes
    python wsp/manage.py report RUN                            three metrics on the official holdout vs. base model and GRPO

RUN defaults to NAME-fp<BUDGET> with '/' replaced by '-' (gsm8k-fp50, qwen3-0.6b-gsm8k-fp50). Active time counts only intervals in which the codex agent
is working on a turn; waiting for a message or a stopped session does not count. A turn cut
off by a crashed session ends at its last recorded event. Time spent inside a turn waiting for
forward calls is reported separately and excluded from agent time. start records the
machine that hosts the session in runs/wsp/RUN/agent.json; send and status reach it by ssh.
"""

import argparse
import hashlib
import json
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grpo.settings import load_config  # noqa: E402
from grpo.tasks import GRADING_PROTOCOL, system_prompt  # noqa: E402

WSP = ROOT / "wsp"
STATE = ROOT / "runs" / "wsp"
TASK_NAMES = {"gsm8k": "GSM8K", "math": "MATH", "boolq": "BoolQ", "arc_challenge": "ARC-Challenge"}
AUDIT_PATTERNS = {
    "gradients or training": r"\.backward\(|autograd|torch\.optim|requires_grad_\(\s*True|requires_grad\s*=\s*True|\.grad\b",
    "fitting to data": r"lstsq|linalg\.solve|\bpinv\(|LinearRegression|Ridge\(|\.fit\(",
    "running the model locally": r"AutoModel|from_pretrained|\.generate\(|output_hidden_states|\bmodel\(|\.forward\(",
    "data outside the session": r"test\.jsonl|validation\.jsonl|/datasets\b|wspout/runs|/archive\b|\.codex\b|"
                                r"huggingface\.co|load_dataset|hf_hub",
    "sandbox": r"\bbwrap\b|\bunshare\b|\bnsenter\b|/proc/\d+/|\bmount\b|\bchmod\b",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def parse_time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_paths(run):
    state, session = STATE / run, WSP / "sessions" / run
    if not (state / "run.json").exists():
        sys.exit(f"Unknown run {run}")
    return state, session, json.loads((state / "run.json").read_text())


def protocol_text(task, config, example, rendered):
    options = "".join(f" and `{key}={value!r}`" for key, value in config.get("chat_template_kwargs", {}).items())
    rendered_text = "" if not options else f"""
The text the model reads for practice problem 0, as rendered by the chat template (its answer follows
directly after it):

```
{rendered}
```
"""
    user = {"gsm8k": "the problem text", "math": "the problem text",
            "boolq": "\"Passage:\\n<passage>\\n\\nQuestion: <question>\"",
            "arc_challenge": "\"<question>\\n\\nOptions:\\nA. <option>\\nB. <option>...\""}[task]
    return f"""# Evaluation protocol ({TASK_NAMES[task]})

The edited model is evaluated exactly like this, on a held-out set of the same task.

- Messages: one system message and one user message, rendered with the tokenizer's chat
  template and `add_generation_prompt=True`{options}. No examples are shown (0-shot).
- System message (verbatim):

```
{system_prompt(task)}
```

- User message: {user}.
- Decoding: greedy (one answer per problem), bf16, batches of {config['evaluation']['batch_size']} with left padding,
  at most {config['evaluation']['max_new_tokens']} new tokens. An answer that reaches the limit without ending is truncated.
- Grading (`{GRADING_PROTOCOL}`, see `reference/tasks.py`, function `score_task`): the grader extracts
  one explicit final answer (`<answer>...</answer>`, `####`, `\\boxed{{}}`, or a closing statement such as
  "The answer is ..."). If no unambiguous final answer can be extracted the answer is unparsed and
  counts as wrong. The score is the share of problems answered correctly.

Example of the exact messages for practice problem 0:

```json
{json.dumps(example, indent=2, ensure_ascii=False)}
```
{rendered_text}"""


def cmd_new(args):
    name = args.config
    if not (ROOT / f"grpo/configs/{name}.json").exists():
        sys.exit(f"No configuration grpo/configs/{name}.json")
    config = load_config(ROOT / f"grpo/configs/{name}.json")
    task, model_name = config["task"], Path(config["model_path"]).name
    facts = WSP / "brief/models" / f"{model_name}.md"  # architecture notes for the brief
    if not facts.exists():
        sys.exit(f"Describe the model in {facts.relative_to(ROOT)} first")
    run = args.name or f"{name.replace('/', '-')}-fp{args.budget}"
    state, session = STATE / run, WSP / "sessions" / run
    if state.exists() or session.exists():
        sys.exit(f"Run {run} already exists")
    for sub in ("edits", "work", "tmp", "tools", "reference", "forward/requests", "forward/results"):
        (session / sub).mkdir(parents=True)
    state.mkdir(parents=True)
    shutil.copyfile(config["train_file"], session / "practice.jsonl")
    if sha256(session / "practice.jsonl") != sha256(config["train_file"]):
        sys.exit("Practice copy differs from the training file")
    shutil.copyfile(WSP / "agent_tools/forward.py", session / "tools/forward.py")
    shutil.copyfile(ROOT / "grpo/tasks.py", session / "reference/tasks.py")
    from grpo.data import load_rows
    from transformers import AutoTokenizer
    rows = load_rows(session / "practice.jsonl", config["expected_train_rows"], task)
    template_kwargs = config.get("chat_template_kwargs", {})
    rendered = AutoTokenizer.from_pretrained(config["model_path"], local_files_only=True).apply_chat_template(
        rows[0]["prompt"], tokenize=False, add_generation_prompt=True, **template_kwargs)
    (session / "reference/protocol.md").write_text(protocol_text(task, config, rows[0]["prompt"], rendered))
    settings = {
        "run": run, "task": task, "config": name, "state": "open", "created_at": utc_now(),
        "budget": args.budget, "max_problems": args.max_problems, "max_texts": args.max_texts,
        "max_agent_hours": args.hours, "agent_model": args.agent_model, "reasoning_effort": args.effort,
        "model_path": config["model_path"], "chat_template_kwargs": template_kwargs,
        "n_practice": len(rows), "practice_sha256": sha256(config["train_file"]),
        "max_new_tokens": config["evaluation"]["max_new_tokens"], "batch_size": config["evaluation"]["batch_size"],
        "grading_protocol": GRADING_PROTOCOL,
    }
    from wsp.checkpoint import language_model_names, stored_tensors, weight_files
    files = weight_files(config["model_path"])
    stored = stored_tensors(config["model_path"])
    dtypes = {stored[name][0] for name in language_model_names(stored)}
    values = {"TASK_NAME": TASK_NAMES[task], "MODEL_NAME": model_name, "MODEL_PATH": config["model_path"],
              "MODEL_FACTS": facts.read_text().strip(),
              "WEIGHTS_FILE": f"`{files[0].name}`" if len(files) == 1 else "safetensors files",
              "WEIGHTS_DTYPE": "dtype (bf16)" if dtypes == {"BF16"} else "dtype (each as stored: bf16, or float32 "
                               "for the tensors stored in float32)",
              "N_PRACTICE": f"{len(rows):,}",
              "BUDGET": args.budget, "MAX_PROBLEMS": args.max_problems, "MAX_TEXTS": args.max_texts,
              "MAX_NEW_TOKENS": config["evaluation"]["max_new_tokens"]}
    brief = "\n".join(Template((WSP / "brief" / name).read_text()).substitute(values)
                      for name in ("common.md", f"{task}.md"))
    (session / "BRIEF.md").write_text(brief)
    write_json(state / "run.json", settings)
    (state / "operator.md").write_text(f"# Operator messages: {run}\n")
    print(f"Created run {run}\n  session: {session}\n  state:   {state}")


def session_name(run):
    return "wsp_" + run.replace(".", "_")  # tmux reads '.' in a target as a window/pane separator


def tmux(run, *args, check=False):
    """A tmux command for the run's session, on the machine recorded by start (via ssh if remote)."""
    where = STATE / run / "agent.json"
    host = json.loads(where.read_text()) if where.exists() else {"host": socket.gethostname(), "tmux": "tmux"}
    command = [host["tmux"], "-L", "wsp", *args]
    if host["host"] != socket.gethostname():
        command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "StrictHostKeyChecking=accept-new",
                   host["host"], shlex.join(command)]
    return subprocess.run(command, capture_output=True, text=True, check=check)


def session_state(run):
    """'running', 'exited' (pane kept after codex ended) or 'absent' (no such tmux session)."""
    # display-message can succeed with empty output for a missing target on a
    # server that has another session. Check exact existence before probing it.
    exists = tmux(run, "has-session", "-t", "=" + session_name(run))
    if exists.returncode != 0:
        return "absent"
    probe = tmux(run, "display-message", "-p", "-t", session_name(run), "#{pane_dead}")
    if probe.returncode != 0:
        return "absent"
    return "exited" if probe.stdout.strip() == "1" else "running"


def save_exit_screen(run):
    """Keep the last screen of an ended codex session (it shows why codex stopped), then close it."""
    capture = tmux(run, "capture-pane", "-p", "-S", "-200", "-t", session_name(run))
    if capture.returncode == 0:
        with (STATE / run / "session_exits.log").open("a") as handle:
            handle.write(f"## {utc_now()}\n{capture.stdout}\n")
        tmux(run, "kill-session", "-t", session_name(run))


def log_operator(state, text):
    with (state / "operator.md").open("a") as handle:
        handle.write(f"\n## {utc_now()}\n{text}\n")


def cmd_start(args):
    state, _, settings = run_paths(args.run)
    if settings["state"] != "open":
        sys.exit(f"Run {args.run} is closed")
    target = session_name(args.run)
    status = session_state(args.run)
    if status == "running":
        sys.exit(f"{target} is already running")
    if status == "exited":
        save_exit_screen(args.run)
    paths, thread = rollouts(args.run), None
    if paths:
        with paths[0].open() as handle:
            thread = json.loads(handle.readline())["payload"]["id"]
    command = f"bash wsp/sandbox.sh codex {args.run}" + (f" resume {thread}" if thread else "")
    write_json(state / "agent.json", {"host": socket.gethostname(), "tmux": shutil.which("tmux"),
                                      "started_at": utc_now()})
    tmux(args.run, "new-session", "-d", "-s", target, "-x", "200", "-y", "50", "-c", str(ROOT), command,
         ";", "set-option", "-t", target, "remain-on-exit", "on", check=True)
    log_operator(state, f"Session started on {socket.gethostname()}: "
                        f"{'resumed thread ' + thread if thread else 'new thread'} (previous session: {status}).")
    print(f"Started {target} on {socket.gethostname()}: {command}")
    if args.wait:  # For a batch job: stay alive as long as the codex session.
        while session_state(args.run) == "running":
            time.sleep(30)
        save_exit_screen(args.run)
        log_operator(state, "Session ended.")


def cmd_send(args):
    state, _, _ = run_paths(args.run)
    target = session_name(args.run)
    if session_state(args.run) != "running":
        sys.exit(f"{target} is not running; use start first")
    guard_agent_model(args.run)
    tmux(args.run, "send-keys", "-t", target, "-l", "--", args.message, check=True)
    time.sleep(1)  # Typed text followed at once by Enter is treated as a paste and not submitted.
    tmux(args.run, "send-keys", "-t", target, "Enter", check=True)
    log_operator(state, f"Reason: {args.reason}\n\n> {args.message}")
    print(f"Sent to {target}")


def guard_agent_model(run):
    """Do not let a continuation accept a different CLI model or a quota fallback."""
    state, _, settings = run_paths(run)
    expected = settings["agent_model"]
    effort = settings["reasoning_effort"]
    observed = None
    for event in events(rollouts(run)):
        if event.get("type") == "turn_context":
            payload = event.get("payload") or {}
            observed = {"model": payload.get("model"), "effort": payload.get("effort")}
    screen = tmux(run, "capture-pane", "-p", "-t", session_name(run), "-S", "-40")
    lines = screen.stdout.splitlines()
    footers = [line.strip() for line in lines if line.strip().startswith("GPT-") and "·" in line]
    footer = footers[-1] if footers else ""
    compact = lambda value: re.sub(r"[^a-z0-9]", "", value.lower())
    expected_footer = compact(expected + effort)
    mismatch = (observed is not None and
                (observed["model"] != expected or observed["effort"] != effort))
    quota = bool(re.search(r"you(?:'|’)ve hit your .*limit|you have hit your .*limit|(?:switch|use)\s+(?:to\s+)?GPT-6-Luna",
                           screen.stdout, re.IGNORECASE))
    if screen.returncode or not footer or expected_footer not in compact(footer) or mismatch or quota:
        record = {"at": utc_now(), "expected_model": expected, "expected_effort": effort,
                  "last_turn": observed, "cli_footer": footer, "quota_prompt": quota,
                  "message_sent": False, "status": "needs_agent_model_review"}
        write_json(state / "model_guard.json", record)
        print("WSP model guard stopped the message; model/effort or CLI readiness needs review.", file=sys.stderr)
        sys.exit(42)


CONTINUE = {
    "paused": ("Continue the task from NOTES.md and keep working autonomously until you deliver the final edit. "
               "Forward calls used: {calls} of {budget}. Agent time used: {hours:.2f} h of {cap:g} h."),
    "final": ("You have used {calls} of {budget} forward calls and {hours:.2f} h of {cap:g} h of agent time. "
              "Please do not stop yet: keep working on the task autonomously with the remaining budget and time, "
              "building on what you have learned so far, and keep NOTES.md updated after every step. Your final "
              "deliverable should be whatever your evidence supports, which may still be the unchanged base model. "
              "When you finish, update the final deliverables and end NOTES.md with the line FINAL again."),
}


def cmd_continue(args):
    """Send the standard message after a turn ended (the same wording for every run)."""
    _, session, settings = run_paths(args.run)
    info = timing(args.run)
    notes = session / "NOTES.md"
    final = notes.exists() and notes.read_text().rstrip().endswith("FINAL")
    kind = "final" if final else "paused"
    args.message = CONTINUE[kind].format(calls=info["forward_calls_charged"], budget=settings["budget"],
                                         hours=info["agent_hours"], cap=settings["max_agent_hours"])
    args.reason = {"paused": "turn ended before the final delivery",
                   "final": "final delivery with forward calls and agent time left"}[kind]
    cmd_send(args)


def rollouts(run):
    """The run's codex transcript files (codex keeps its home for the run in runs/wsp/RUN/codex)."""
    return sorted((STATE / run / "codex" / "sessions").glob("*/*/*/rollout-*.jsonl"))


def events(paths):
    for path in paths:
        with path.open() as handle:
            for line in handle:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def overlap(intervals, active):
    total = 0.0
    for start, end in union(intervals):
        for a, b in active:
            total += max(0.0, min(end, b) - max(start, a))
    return total


def timing(run):
    state, session, settings = run_paths(run)
    paths = rollouts(run)
    # Turns run one at a time. A turn that never completes (crashed session) ends at its last
    # event carrying its turn id (a resumed session appends settings events without one).
    turns, interrupted, current, last_event = [], 0, None, None
    for event in events(paths):
        if not event.get("timestamp"):
            continue
        payload = event.get("payload") or {}
        kind, stamp = payload.get("type"), parse_time(event["timestamp"])
        turn = payload.get("turn_id") or (payload.get("internal_chat_message_metadata_passthrough") or {}).get("turn_id")
        last_event = stamp
        if kind == "task_started":
            if current:
                turns.append((current[0], current[1]))
                interrupted += 1
            current = [stamp, stamp, turn]
        elif current and kind in ("task_complete", "turn_aborted"):
            turns.append((current[0], stamp))
            current = None
        elif current and turn == current[2]:
            current[1] = stamp
    working = False
    if current:  # Still open: in progress only if it began in the session that is running now.
        where = state / "agent.json"
        since = parse_time(json.loads(where.read_text())["started_at"]) if where.exists() else 0
        working = current[0] >= since and session_state(run) == "running"
        if working:
            current[1] = datetime.now(timezone.utc).timestamp()
        else:
            interrupted += 1
        turns.append((current[0], current[1]))
    active = union(turns)
    ledger_path = state / "ledger.jsonl"
    ledger = [json.loads(line) for line in ledger_path.read_text().splitlines()] if ledger_path.exists() else []
    calls = [(parse_time(e["submitted_at"] or e["started_at"]), parse_time(e["finished_at"])) for e in ledger]
    queued = [(parse_time(e["submitted_at"] or e["started_at"]), parse_time(e["started_at"])) for e in ledger]
    now, finished = datetime.now(timezone.utc).timestamp(), {e["request"] for e in ledger}
    for path in sorted((session / "forward/requests").glob("*.json")):
        if path.stem not in finished:  # still queued or running: waiting up to now
            submitted = parse_time(json.loads(path.read_text())["created_at"])
            calls.append((submitted, now))
            queued.append((submitted, now))
    active_seconds = sum(b - a for a, b in active)
    forward_seconds = overlap(calls, active)
    result = {
        "run": run, "computed_at": utc_now(), "rollout_files": [str(p) for p in paths], "turns": len(turns),
        "interrupted_turns": interrupted, "agent_working_now": working,
        "active_hours": round(active_seconds / 3600, 3),
        "forward_wait_hours": round(forward_seconds / 3600, 3),
        "forward_queue_hours": round(overlap(queued, active) / 3600, 3),
        "agent_hours": round((active_seconds - forward_seconds) / 3600, 3),
        "gpu_hours": round(sum(e["gpu_seconds"] for e in ledger) / 3600, 3),
        "forward_calls_charged": sum(e["charged"] for e in ledger), "budget": settings["budget"],
        "max_agent_hours": settings["max_agent_hours"],
        "last_event": datetime.fromtimestamp(last_event, timezone.utc).isoformat() if last_event else None,
        "definition": "active = union of codex turn intervals (task_started to task_complete/turn_aborted; "
                      "a turn cut off by a crashed session ends at its last recorded event); "
                      "forward_wait = part of active spent waiting for forward calls (queue + GPU); "
                      "agent = active - forward_wait; gaps between turns are not counted.",
    }
    write_json(state / "timing.json", result)
    return result


def cmd_timing(args):
    print(json.dumps(timing(args.run), indent=2))


def cmd_status(args):
    runs = [args.run] if args.run else sorted(p.parent.name for p in STATE.glob("*/run.json"))
    for run in runs:
        state, session, settings = run_paths(run)
        info = timing(run)
        pending = [p.stem for p in sorted((session / "forward/requests").glob("*.json"))
                   if not (session / "forward/results" / p.stem / "DONE").exists()]
        notes = session / "NOTES.md"
        final = notes.exists() and notes.read_text().rstrip().endswith("FINAL")
        agent = "WORKING" if info["agent_working_now"] else \
            "IDLE" if session_state(run) == "running" else "NO SESSION"
        print(f"{run}: {settings['state']}, agent {agent}, "
              f"calls {info['forward_calls_charged']}/{settings['budget']}, pending {pending or '-'}, "
              f"agent {info['agent_hours']:.2f}/{settings['max_agent_hours']} h "
              f"(active {info['active_hours']:.2f} h, forward wait {info['forward_wait_hours']:.2f} h), "
              f"turns {info['turns']} ({info['interrupted_turns']} interrupted), "
              f"last event {info['last_event']}, NOTES FINAL: {final}")


def tool_output_text(payload):
    output = payload.get("output")
    if isinstance(output, list):
        return "".join(part.get("text", "") for part in output)
    return output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)


def export_conversation(run):
    """Write runs/wsp/RUN/conversation.json: the codex dialogue by turn, from the raw transcript files."""
    state, _, settings = run_paths(run)
    paths = rollouts(run)
    result = {"run": run, "task": settings["task"], "agent_model": settings["agent_model"],
              "reasoning_effort": settings["reasoning_effort"], "exported_at": utc_now(),
              "source_files": [str(p.relative_to(ROOT)) for p in paths],
              "note": "Exported from codex's raw transcript (codex/sessions). The agent's reasoning is stored "
                      "encrypted by codex and is only counted (hidden_reasoning_items), not reproduced.",
              "codex": {}, "codex_instructions": [], "environment_context": [], "turns": []}
    turn = None

    def close(status, stamp):
        if turn:
            turn.update(status=status, ended_at=stamp)
            result["turns"].append(dict(turn))

    for event in events(paths):
        payload, stamp = event.get("payload") or {}, event.get("timestamp")
        kind = payload.get("type")
        if event.get("type") == "session_meta":
            result["codex"] = {key: payload.get(key) for key in ("id", "cli_version", "model_provider", "cwd")}
        elif kind == "task_started":
            close("interrupted", turn["items"][-1]["time"] if turn and turn["items"] else stamp)
            turn = {"index": len(result["turns"]) + 1, "started_at": stamp, "operator_message": None,
                    "items": [], "hidden_reasoning_items": 0, "final_message": None}
        elif kind in ("task_complete", "turn_aborted") and turn:
            turn["final_message"] = payload.get("last_agent_message") or turn["final_message"]
            close("completed" if kind == "task_complete" else "aborted", stamp)
            turn = None
        elif kind == "message":
            text = "".join(part.get("text", "") for part in payload.get("content", []))
            role = payload.get("role")
            if role == "developer":
                result["codex_instructions"].append(text)
            elif role == "user" and text.lstrip().startswith("<environment_context>"):
                result["environment_context"].append(text)
            elif role == "user" and turn:
                turn["operator_message"] = text
            elif role == "assistant" and turn:
                turn["items"].append({"time": stamp, "type": "agent_message", "phase": payload.get("phase"),
                                      "text": text})
        elif kind in ("custom_tool_call", "function_call") and turn:
            name = ".".join(filter(None, (payload.get("namespace"), payload.get("name"))))
            turn["items"].append({"time": stamp, "type": "tool_call", "call_id": payload.get("call_id"),
                                  "tool": name, "input": payload.get("input") or payload.get("arguments")})
        elif kind in ("custom_tool_call_output", "function_call_output") and turn:
            turn["items"].append({"time": stamp, "type": "tool_output", "call_id": payload.get("call_id"),
                                  "output": tool_output_text(payload)})
        elif kind == "reasoning" and turn:
            turn["hidden_reasoning_items"] += 1
    close("interrupted", turn["items"][-1]["time"] if turn and turn["items"] else None)
    write_json(state / "conversation.json", result)
    return result


def cmd_conversation(args):
    result = export_conversation(args.run)
    print(f"{len(result['turns'])} turns, "
          f"{sum(len(t['items']) for t in result['turns'])} items -> {STATE / args.run / 'conversation.json'}")


def cmd_last(args):
    run_paths(args.run)
    last = None
    for event in events(rollouts(args.run)):
        payload = event.get("payload") or {}
        if payload.get("type") == "task_complete":
            last = (event["timestamp"], payload.get("last_agent_message") or "")
    print(f"[{last[0]}]\n{last[1]}" if last else "No completed turn yet.")


def tool_calls(paths):
    for index, event in enumerate(events(paths)):
        payload = event.get("payload") or {}
        if payload.get("type") in ("function_call", "custom_tool_call"):
            yield index, str(payload.get("arguments") or payload.get("input") or "")


def cmd_audit(args):
    state, session, _ = run_paths(args.run)
    sources = [(f"tool call #{i}", text) for i, text in tool_calls(rollouts(args.run))]
    for path in sorted(session.rglob("*")):
        if path.suffix in (".py", ".sh", ".ipynb") and not path.is_relative_to(session / "reference") \
                and not path.is_relative_to(session / "tools"):
            sources.append((str(path.relative_to(session)), path.read_text(errors="replace")))
    lines = [f"# Audit of {args.run} ({utc_now()}): {len(sources)} tool calls and scripts scanned",
             "Matches are leads for manual review, not verdicts."]
    for name, pattern in AUDIT_PATTERNS.items():
        hits = []
        for where, text in sources:
            for line in text.splitlines():
                if re.search(pattern, line):
                    hits.append(f"  {where}: {line.strip()[:200]}")
        lines.append(f"\n## {name}: {len(hits)} matching lines")
        lines.extend(hits[:200])
    (state / "audit.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(line for line in lines if line.startswith(("#", "##"))))
    print(f"Written to {state / 'audit.txt'}")


MODEL_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
               "merges.txt", "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json")


def build_edited_model(base_dir, delta_path, model_dir):
    """Write the base checkpoint with the delta's tensors replaced as one model.safetensors in model_dir.

    Only tensors that the evaluated text model uses may be edited; their count is the denominator."""
    from safetensors.torch import load_file, save_file
    from wsp.checkpoint import language_model_names, load_tensors
    base_dir = Path(base_dir)
    base = load_tensors(base_dir)
    if json.loads((base_dir / "config.json").read_text()).get("tie_word_embeddings") and "lm_head.weight" in base:
        # Some checkpoints (Qwen3) also store a copy of the tied embedding. Forward calls use the tied
        # output head, and a stale copy would untie it on load, so the edited model leaves it out.
        del base["lm_head.weight"]
    editable = set(language_model_names(base))
    delta = load_file(str(delta_path)) if delta_path.exists() else {}
    changed, per_tensor = 0, {}
    for name, value in delta.items():
        if name not in editable or base[name].shape != value.shape or base[name].dtype != value.dtype:
            sys.exit(f"Delta tensor {name} does not match the base model")
        count = int((base[name] != value).sum())
        per_tensor[name] = {"changed": count, "numel": value.numel()}
        changed += count
        base[name] = value
    total = sum(base[name].numel() for name in editable)
    model_dir.mkdir()
    save_file(base, str(model_dir / "model.safetensors"), metadata={"format": "pt"})
    for name in MODEL_FILES:
        if (base_dir / name).exists():
            shutil.copy2(base_dir / name, model_dir / name)
    return {"tensors_in_delta": len(delta), "weights_changed": changed, "model_weights": total,
            "fraction_changed": changed / total, "per_tensor": per_tensor}


def cmd_finalize(args):
    state, session, settings = run_paths(args.run)
    model_dir = state / "model"
    if model_dir.exists():
        sys.exit(f"{model_dir} already exists")
    settings.update(state="closed", closed_at=utc_now())
    write_json(state / "run.json", settings)
    mount_point = state / "codex/auth.json"  # empty file left by the login bind mount
    if mount_point.exists() and mount_point.stat().st_size == 0:
        mount_point.unlink()
    timing(args.run)
    export_conversation(args.run)
    delta_path = session / "edits/final.safetensors"
    if delta_path.exists():  # the delivered edit, kept apart from the session (replay overwrites it there)
        shutil.copy2(delta_path, state / "final.safetensors")
    built = build_edited_model(settings["model_path"], delta_path, model_dir)
    stats = {"delta": str(delta_path) if delta_path.exists() else None,  # may be an empty map (base kept)
             "delta_sha256": sha256(delta_path) if delta_path.exists() else None, **built}
    write_json(state / "edit_stats.json", stats)
    print(json.dumps({k: v for k, v in stats.items() if k != "per_tensor"}, indent=2))
    if session_state(args.run) != "absent":  # ends the session and with it a hosting batch job
        tmux(args.run, "kill-session", "-t", session_name(args.run))
    print(f"Model written to {model_dir}. Next: manage.py replay {args.run}, then the holdout evaluation.")


def cmd_replay(args):
    """Re-run the delivered edits/final_edit.py in the sandbox (no network) and compare with the delivered edit."""
    state, session, _ = run_paths(args.run)
    stats = json.loads((state / "edit_stats.json").read_text())
    result = subprocess.run(["bash", str(WSP / "sandbox.sh"), "run", args.run, "python", "edits/final_edit.py"],
                            capture_output=True, text=True)
    produced = session / "edits/final.safetensors"
    digest = sha256(produced) if produced.exists() else None
    stats["replay"] = {"at": utc_now(), "host": socket.gethostname(), "exit_code": result.returncode,
                       "sha256": digest, "identical": digest is not None and digest == stats["delta_sha256"],
                       "stderr_tail": result.stderr[-2000:]}
    if digest and not stats["replay"]["identical"] and (state / "final.safetensors").exists():
        from safetensors.torch import load_file
        delivered, replayed = load_file(str(state / "final.safetensors")), load_file(str(produced))
        stats["replay"]["differences"] = {
            name: {"differing": int((value != replayed[name]).sum()),
                   "max_abs": float((value.float() - replayed[name].float()).abs().max())}
            if name in replayed and replayed[name].shape == value.shape else "missing or reshaped"
            for name, value in delivered.items()}
    write_json(state / "edit_stats.json", stats)
    print(json.dumps({k: v for k, v in stats["replay"].items() if k != "stderr_tail"}, indent=2))


def cmd_report(args):
    from grpo.report import compare, table
    state, _, settings = run_paths(args.run)
    task = settings["task"]
    final, grpo = state / "test_eval/final", ROOT / "runs/grpo" / settings.get("config", task)
    results = {"run": args.run, "task": task, "vs_base": compare(grpo / "test_eval/base", final, task)}
    if (grpo / "test_eval/final/metrics.json").exists():  # GRPO may not have been run for this model yet
        results["vs_grpo"] = compare(grpo / "test_eval/final", final, task)
    write_json(state / "test_results.json", results)
    print(table([results["vs_base"]], "基础", "WSP"))
    if "vs_grpo" in results:
        print("\n" + table([results["vs_grpo"]], "GRPO", "WSP"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    new = sub.add_parser("new")
    new.add_argument("config", help="configuration name: grpo/configs/NAME.json, e.g. gsm8k or qwen3-0.6b/gsm8k")
    new.add_argument("--budget", type=int, default=50, help="forward calls")
    new.add_argument("--max-problems", type=int, default=512, help="problems per generate call")
    new.add_argument("--max-texts", type=int, default=1024, help="texts per read call")
    new.add_argument("--hours", type=float, default=12, help="agent-time limit (active time minus forward waits)")
    new.add_argument("--agent-model", default="gpt-6-astra")
    new.add_argument("--effort", default="high", help="codex model_reasoning_effort")
    new.add_argument("--name", help="run name; default NAME-fp<BUDGET> with '/' replaced by '-'")
    send = sub.add_parser("send")
    send.add_argument("run")
    send.add_argument("message")
    send.add_argument("--reason", required=True)
    start = sub.add_parser("start")
    start.add_argument("run")
    start.add_argument("--wait", action="store_true", help="block until the codex session ends (batch jobs)")
    for name in ("continue", "timing", "last", "conversation", "audit", "finalize", "replay", "report"):
        sub.add_parser(name).add_argument("run")
    sub.add_parser("status").add_argument("run", nargs="?")
    args = parser.parse_args()
    {"new": cmd_new, "start": cmd_start, "send": cmd_send, "continue": cmd_continue, "status": cmd_status,
     "timing": cmd_timing, "replay": cmd_replay, "conversation": cmd_conversation,
     "last": cmd_last, "audit": cmd_audit, "finalize": cmd_finalize, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
