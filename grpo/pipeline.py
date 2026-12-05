"""One task, end to end: base-model test evaluation -> GRPO training -> trained-model test evaluation.

    python -m grpo.pipeline --config grpo/configs/gsm8k.json --output-dir runs/grpo/gsm8k

Every stage skips finished work, so the same command can be repeated until status.json
reports "complete". With --max-seconds the command stops early with a checkpoint and can
be rerun later (for time-limited sessions). Exit code 0 means complete or paused
for lack of time; a failed stage exits non-zero.
"""

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .data import ROOT
from .report import compare
from .settings import load_config

STOP = {"requested": False, "child": None}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def latest_checkpoint(run_dir):
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return None
    found = [path for path in run_dir.glob("checkpoint-*") if (path / "trainer_state.json").exists()]
    return max(found, key=lambda path: int(path.name.rsplit("-", 1)[-1])) if found else None


def set_aside(path):
    """Keep a partial output for inspection under a new name instead of deleting it."""
    path = Path(path)
    target = path.with_name(path.name + ".incomplete-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    path.rename(target)
    return target


def run_command(command, log, timeout):
    """Run one child process. Returns its exit code, or None if it was stopped for time or a signal."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        handle.write(f"\n=== {utc_now()} {' '.join(command)}\n")
        handle.flush()
        child = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PYTHONUNBUFFERED="1"))
        STOP["child"] = child
        try:
            code = child.wait(timeout=None if math.isinf(timeout) else max(1.0, timeout))
        except subprocess.TimeoutExpired:
            child.terminate()  # train.py saves a checkpoint after the current step on SIGTERM
            try:
                child.wait(timeout=300)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            return None
        finally:
            STOP["child"] = None
    return None if STOP["requested"] and code != 0 else code


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-seconds", type=float, help="Wall-clock budget for this call; default: no limit")
    parser.add_argument("--eval-seconds", type=float, default=3600,
                        help="Do not start a test evaluation with less time left (after the base evaluation: "
                             "1.5x its measured generation time plus 600s)")
    parser.add_argument("--min-train-seconds", type=float, default=1800,
                        help="Do not start a training segment with less time left")
    parser.add_argument("--train-reserve-seconds", type=float, default=1200,
                        help="Time kept after the training budget for the last step, checkpoint and exit")
    args = parser.parse_args()
    deadline = time.monotonic() + args.max_seconds if args.max_seconds else None

    def remaining():
        return math.inf if deadline is None else deadline - time.monotonic()

    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    task = config["task"]
    output = Path(args.output_dir).resolve()
    if not output.is_relative_to(ROOT):
        parser.error("Outputs must stay inside the project root")
    output.mkdir(parents=True, exist_ok=True)
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    status_path = output / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {
        "config": str(config_path), "config_sha256": config_sha, "task": task,
        "created_at": utc_now(), "state": "running", "segments": [], "stages": {}}
    if status["config_sha256"] != config_sha:
        parser.error("This output directory belongs to a different configuration")
    if status["state"] == "complete":
        print("Pipeline already complete; no GPU work launched.", flush=True)
        return
    status["segments"].append({"started_at": utc_now(), "budget_seconds": args.max_seconds})
    log = output / "logs" / f"segment-{len(status['segments'])}.log"

    def save():
        write_json(status_path, status)

    def mark(stage, state, **extra):
        status["stages"][stage] = {"state": state, "updated_at": utc_now(), **extra}
        save()
        print(f"{utc_now()} {stage}: {state} {json.dumps(extra) if extra else ''}", flush=True)

    def request_stop(signum, frame):
        STOP["requested"] = True
        child = STOP["child"]
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    save()

    def eval_needed():
        # Once the base model has been evaluated, budget later evaluations from its measured time.
        base = output / "test_eval" / "base" / "metrics.json"
        seconds = json.loads(base.read_text()).get("generation_seconds") if base.exists() else None
        return 1.5 * seconds + 600 if seconds else args.eval_seconds

    def test_eval(stage, model):
        target = output / "test_eval" / stage
        if (target / "metrics.json").exists():
            return "done"
        if STOP["requested"] or remaining() < eval_needed():
            mark(stage, "deferred", seconds_left=int(min(remaining(), 1e9)))
            return "deferred"
        if target.exists():
            set_aside(target)
        command = [sys.executable, "-u", "-m", "grpo.evaluate", "--config", str(config_path),
                   "--split", "test", "--output", str(target)]
        command += ["--model", str(model)] if model else []
        mark(stage, "running", model=str(model) if model else config["model_path"])
        code = run_command(command, log, remaining() - min(60.0, args.eval_seconds / 4))
        if code == 0 and (target / "metrics.json").exists():
            report = json.loads((target / "metrics.json").read_text())
            mark(stage, "done", accuracy=report["metrics"]["accuracy"], n=report["metrics"]["n"],
                 generation_seconds=report.get("generation_seconds"))
            return "done"
        if code is None:
            mark(stage, "deferred", reason="stopped for time or signal")
            return "deferred"
        mark(stage, "failed", exit_code=code)
        raise RuntimeError(f"Test evaluation '{stage}' failed with exit code {code}; see {log}")

    def train():
        run_dir = output / "train"
        if (run_dir / "training_complete.json").exists():
            return "done"
        if STOP["requested"] or remaining() < args.min_train_seconds:
            mark("train", "deferred", seconds_left=int(min(remaining(), 1e9)))
            return "deferred"
        checkpoint = latest_checkpoint(run_dir)
        if checkpoint is None and run_dir.exists() and any(run_dir.iterdir()):
            set_aside(run_dir)  # Started but never checkpointed: restart cleanly.
        command = [sys.executable, "-u", "-m", "grpo.train", "--config", str(config_path), "--output-dir", str(run_dir)]
        budget = None
        if deadline is not None:
            budget = int(remaining() - args.train_reserve_seconds)
            command += ["--max-seconds", str(budget)]
        command += ["--resume-from-checkpoint", str(checkpoint)] if checkpoint else []
        mark("train", "running", resume_from=str(checkpoint) if checkpoint else None, budget_seconds=budget)
        # The hard limit leaves three quarters of the reserve after the soft budget for the
        # step in progress, a due development evaluation and the checkpoint.
        code = run_command(command, log, remaining() - args.train_reserve_seconds / 4)
        latest = latest_checkpoint(run_dir)
        progress = {"latest_checkpoint": str(latest) if latest else None}
        if (run_dir / "training_complete.json").exists():
            mark("train", "done", **json.loads((run_dir / "training_complete.json").read_text()))
            return "done"
        if code == 0 or code is None:
            mark("train", "deferred", **progress)
            return "deferred"
        mark("train", "failed", exit_code=code, **progress)
        raise RuntimeError(f"Training failed with exit code {code}; see {log}")

    states = {"base": test_eval("base", None)}
    states["train"] = train()
    if states["train"] == "done":
        states["final"] = test_eval("final", output / "train" / "final")
    if states["base"] == "done" and states.get("final") == "done":
        write_json(output / "test_results.json", compare(output / "test_eval/base", output / "test_eval/final", task))
        status["state"] = "complete"
    status["segments"][-1]["ended_at"] = utc_now()
    save()
    pending = [stage for stage in ("base", "train", "final") if states.get(stage) != "done"]
    print("COMPLETE" if status["state"] == "complete" else "PAUSED; rerun to continue: " + ", ".join(pending),
          flush=True)


if __name__ == "__main__":
    main()
