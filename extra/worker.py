"""Run pending supplementary evaluations (extra/plan.py) on this machine's GPU until a time budget ends.

Several workers may run at once on different GPUs: each evaluation is claimed with a lock directory,
an evaluation is started only if its estimated duration fits into the remaining budget, and an
evaluation that failed twice is skipped. Finished evaluations are recorded in runs/extra/ledger.jsonl.

    python -m extra.worker [--seconds 19800]
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from extra.plan import OUT, ROOT, done, evaluations, failures

LOCKS = ROOT / OUT / "locks"
STALE_SECONDS = 7 * 3600


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def claim(job):
    LOCKS.mkdir(parents=True, exist_ok=True)
    lock = LOCKS / job["id"].replace("/", "__")
    for _ in range(2):
        try:
            lock.mkdir()
        except FileExistsError:
            info = lock / "owner.json"
            age = time.time() - (info.stat().st_mtime if info.exists() else lock.stat().st_mtime)
            if age < STALE_SECONDS:
                return None
            shutil.rmtree(lock, ignore_errors=True)
            continue
        (lock / "owner.json").write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid(),
                                                     "at": utc_now()}) + "\n")
        return lock
    return None


def command(job):
    config = f"grpo/configs/{job['config']}.json"
    if "seed" in job:
        cmd = [sys.executable, "-u", "-m", "extra.evaluate_order", "--config", config,
               "--seed", str(job["seed"]), "--output", job["eval_dir"]]
    else:
        cmd = [sys.executable, "-u", "-m", "grpo.evaluate", "--config", config, "--split", "test",
               "--output", job["eval_dir"]]
    if job["model"]:
        cmd += ["--model", job["model"]]
    return cmd


def run(job, log_dir):
    eval_dir = ROOT / job["eval_dir"]
    if eval_dir.exists():  # left over from an interrupted attempt
        shutil.rmtree(eval_dir)
    log = log_dir / (job["id"].replace("/", "__") + ".log")
    started, status = time.monotonic(), "ok"
    with log.open("a") as handle:
        handle.write(f"\n=== {utc_now()} on {socket.gethostname()}\n")
        handle.flush()
        if "variant" in job:
            build_dir = ROOT / OUT / "ablation" / job["variant"][0] / job["variant"][1]
            if not (build_dir / "model/model.safetensors").exists() or not (build_dir / "edit_stats.json").exists():
                if build_dir.exists():
                    shutil.rmtree(build_dir)
                built = subprocess.run([sys.executable, "-u", "extra/variants.py", "build", *job["variant"],
                                        str(build_dir)], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
                if built.returncode:
                    status = f"build exit {built.returncode}"
        if status == "ok":
            result = subprocess.run(command(job), cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode or not done(job):
                status = f"evaluate exit {result.returncode}"
    if status == "ok" and "variant" in job:  # the variant is rebuilt from base weights on demand
        build_dir = ROOT / OUT / "ablation" / job["variant"][0] / job["variant"][1]
        shutil.rmtree(build_dir / "model", ignore_errors=True)
        (build_dir / "delta.safetensors").unlink(missing_ok=True)
    entry = {"id": job["id"], "status": status, "host": socket.gethostname(),
             "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "finished_at": utc_now(),
             "seconds": round(time.monotonic() - started, 1), "estimate": job["estimate"]}
    with (ROOT / OUT / "ledger.jsonl").open("a") as handle:
        handle.write(json.dumps(entry) + "\n")
    print(json.dumps(entry), flush=True)


def variants_checked():
    """Ablation variants run only after extra/variants.py check confirmed the recipes."""
    path = ROOT / OUT / "ablation" / "check.json"
    return path.exists() and all(item["identical"] for item in json.loads(path.read_text()).values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=float(os.environ.get("EXTRA_SECONDS", 19800)))
    args = parser.parse_args()
    started = time.monotonic()
    log_dir = ROOT / OUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    while True:
        remaining = args.seconds - (time.monotonic() - started)
        picked = None
        for job in evaluations():
            if done(job) or failures(job) >= 2 or 1.3 * job["estimate"] + 300 > remaining:
                continue
            if "variant" in job and not variants_checked():
                continue
            lock = claim(job)
            if lock is None:
                continue
            if done(job):  # finished by another worker between the check and the claim
                shutil.rmtree(lock, ignore_errors=True)
                continue
            picked = (job, lock)
            break
        if picked is None:
            print(f"{utc_now()} nothing left that fits into {remaining:.0f} s", flush=True)
            return
        job, lock = picked
        print(f"{utc_now()} start {job['id']} (estimate {job['estimate']} s)", flush=True)
        try:
            run(job, log_dir)
        finally:
            shutil.rmtree(lock, ignore_errors=True)


if __name__ == "__main__":
    main()
