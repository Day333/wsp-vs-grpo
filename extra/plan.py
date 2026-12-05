"""The supplementary held-out evaluations, one entry per (model, evaluated task) pair.

ablation   each component variant of a delivered non-empty WSP edit (extra/variants.py), on that edit's task
transfer   every GRPO adapter and every non-empty WSP edit, on the three other tasks of the same base model
order      base, GRPO and non-empty WSP models on their own task, questions shuffled with ORDER_SEED

Every evaluation uses the evaluated task's configuration (grpo/configs/NAME.json): its prompt, greedy
decoding, bf16, batch size 64, token limit and grading, as in the main results.

    python -m extra.plan list       # one line per evaluation with its state
    python -m extra.plan pending    # number of evaluations not finished (and not failed twice)
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("gsm8k", "math", "boolq", "arc_challenge")
ORDER_SEED = 20261128
MODELS = {  # model key -> (configuration prefix, WSP run prefix)
    "qwen2.5-0.5b-instruct": ("", ""),
    "qwen3-0.6b": ("qwen3-0.6b/", "qwen3-0.6b-"),
    "qwen3.5-0.8b": ("qwen3.5-0.8b/", "qwen3.5-0.8b-"),
}
OUT = "runs/extra"


def config_name(model, task):
    return MODELS[model][0] + task


def wsp_run(model, task):
    return f"{MODELS[model][1]}{task}-fp50"


def nonempty_wsp(model, task):
    stats = json.loads((ROOT / "runs/wsp" / wsp_run(model, task) / "edit_stats.json").read_text())
    return stats["tensors_in_delta"] > 0


def seconds(path, factor=1.0):
    return factor * json.loads((ROOT / path / "metrics.json").read_text())["generation_seconds"]


def evaluations():
    from extra.variants import RUNS
    jobs = []
    for model in MODELS:
        for task in TASKS:
            grpo_dir = f"runs/grpo/{config_name(model, task)}"
            grpo_model = f"{grpo_dir}/train/final"
            wsp_model = f"runs/wsp/{wsp_run(model, task)}/model"
            base_time = seconds(f"{grpo_dir}/test_eval/base")
            grpo_time = seconds(f"{grpo_dir}/test_eval/final")
            for source in TASKS:
                if source == task:
                    continue
                source_grpo = f"runs/grpo/{config_name(model, source)}/train/final"
                jobs.append({"id": f"transfer/{model}/grpo-{source}/{task}", "config": config_name(model, task),
                             "model": source_grpo, "estimate": grpo_time})
                if nonempty_wsp(model, source):
                    jobs.append({"id": f"transfer/{model}/wsp-{source}/{task}", "config": config_name(model, task),
                                 "model": f"runs/wsp/{wsp_run(model, source)}/model", "estimate": 1.1 * base_time})
            jobs.append({"id": f"order/{model}/{task}/base", "config": config_name(model, task), "model": None,
                         "seed": ORDER_SEED, "estimate": base_time})
            jobs.append({"id": f"order/{model}/{task}/grpo", "config": config_name(model, task), "model": grpo_model,
                         "seed": ORDER_SEED, "estimate": grpo_time})
            if nonempty_wsp(model, task):
                jobs.append({"id": f"order/{model}/{task}/wsp", "config": config_name(model, task),
                             "model": wsp_model, "seed": ORDER_SEED,
                             "estimate": seconds(f"runs/wsp/{wsp_run(model, task)}/test_eval/final")})
    for run, spec in RUNS.items():
        own = seconds(f"runs/wsp/{run}/test_eval/final")
        for variant in spec["variants"]:
            jobs.append({"id": f"ablation/{run}/{variant}", "config": spec["config"], "variant": [run, variant],
                         "model": f"{OUT}/ablation/{run}/{variant}/model", "estimate": own + 180})
    for job in jobs:
        job["eval_dir"] = f"{OUT}/{job['id']}" + ("/test_eval" if job["id"].startswith("ablation/") else "")
        job["estimate"] = round(job["estimate"] + 120)  # model loading
    return sorted(jobs, key=lambda job: -job["estimate"])


def done(job):
    return (ROOT / job["eval_dir"] / "metrics.json").exists()


def failures(job):
    ledger = ROOT / OUT / "ledger.jsonl"
    if not ledger.exists():
        return 0
    return sum(1 for line in ledger.read_text().splitlines()
               if (entry := json.loads(line))["id"] == job["id"] and entry["status"] != "ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("list", "pending"))
    args = parser.parse_args()
    jobs = evaluations()
    if args.command == "pending":
        print(sum(1 for job in jobs if not done(job) and failures(job) < 2))
        return
    for job in jobs:
        state = "done" if done(job) else f"failed x{failures(job)}" if failures(job) else "pending"
        print(f"{job['estimate']:6d} s  {state:10s} {job['id']}")
    print(f"{len(jobs)} evaluations, {sum(done(job) for job in jobs)} done, "
          f"{sum(job['estimate'] for job in jobs if not done(job)) / 3600:.1f} GPU-h estimated for the rest")


if __name__ == "__main__":
    main()
