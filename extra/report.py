"""Metrics and paired comparisons of the supplementary evaluations, written as CSV files.

Uses the same grading as the main results (grpo/report.py): strict = explicit-final-v2, lenient =
lenient-last-v2, parse rate, exact McNemar p on paired per-question verdicts.

    python -m extra.report OUTPUT_DIR
"""

import argparse
import csv
import json
from pathlib import Path

from extra.plan import MODELS, OUT, ROOT, TASKS, config_name, evaluations, wsp_run
from grpo.report import lenient_correct, mcnemar_p, read_predictions

FIELDS = ["strict_accuracy", "lenient_accuracy", "parse_rate", "strict_correct", "lenient_correct",
          "truncation_rate", "mean_completion_tokens"]


def verdicts(directory, task):
    rows = read_predictions(directory)
    return {i: {"strict": bool(r["correct"]), "lenient": lenient_correct(r, task), "parsed": bool(r["parsed"]),
                "truncated": bool(r["truncated"]), "tokens": r["completion_tokens"], "completion": r["completion"]}
            for i, r in rows.items()}


def metrics(v):
    n = len(v)
    return {"n": n,
            "strict_accuracy": round(sum(x["strict"] for x in v.values()) / n, 4),
            "lenient_accuracy": round(sum(x["lenient"] for x in v.values()) / n, 4),
            "parse_rate": round(sum(x["parsed"] for x in v.values()) / n, 4),
            "strict_correct": sum(x["strict"] for x in v.values()),
            "lenient_correct": sum(x["lenient"] for x in v.values()),
            "truncation_rate": round(sum(x["truncated"] for x in v.values()) / n, 4),
            "mean_completion_tokens": round(sum(x["tokens"] for x in v.values()) / n, 1)}


def paired(first, second, prefix):
    if sorted(first) != sorted(second):
        raise ValueError("Evaluations cover different questions")
    out = {}
    for grading in ("strict", "lenient"):
        gained = sum(not first[i][grading] and second[i][grading] for i in first)
        lost = sum(first[i][grading] and not second[i][grading] for i in first)
        out[f"{prefix}_{grading}_gained"] = gained
        out[f"{prefix}_{grading}_lost"] = lost
        out[f"{prefix}_{grading}_mcnemar_p"] = float(f"{mcnemar_p(gained, lost):.3g}")
    return out


def task_of(config):
    return config.split("/")[-1]


def write(path, rows):
    if not rows:
        return
    keys = list(rows[0])
    for row in rows[1:]:
        keys += [k for k in row if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def per_question(path, columns):
    ids = sorted(next(iter(columns.values())))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = ["example_id"]
        for name in columns:
            header += [f"{name}_strict", f"{name}_lenient", f"{name}_parsed"]
        writer.writerow(header)
        for i in ids:
            row = [i]
            for v in columns.values():
                row += [int(v[i]["strict"]), int(v[i]["lenient"]), int(v[i]["parsed"])]
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    args = parser.parse_args()
    out = Path(args.output)
    (out / "per_question").mkdir(parents=True, exist_ok=True)
    cache = {}

    def load(directory, task):
        key = str(directory)
        if key not in cache:
            cache[key] = verdicts(ROOT / directory, task)
        return cache[key]

    jobs = {job["id"]: job for job in evaluations()}
    done = {i: j for i, j in jobs.items() if (ROOT / j["eval_dir"] / "metrics.json").exists()}
    status = {"evaluations": len(jobs), "done": len(done), "missing": sorted(set(jobs) - set(done))}

    # ---------------------------------------------------------------- ablation
    rows = []
    for i, job in sorted(done.items()):
        if not i.startswith("ablation/"):
            continue
        run, variant = job["variant"]
        task = task_of(job["config"])
        stats = json.loads((ROOT / OUT / "ablation" / run / variant / "edit_stats.json").read_text())
        base = load(f"runs/grpo/{job['config']}/test_eval/base", task)
        full = load(f"runs/wsp/{run}/test_eval/final", task)
        v = load(job["eval_dir"], task)
        rows.append({"run": run, "task": task, "variant": variant, "components": "+".join(stats["components"]),
                     "all_components": "+".join(stats["all_components"]), "weights_changed": stats["weights_changed"],
                     "delta_sha256": stats["delta_sha256"], **metrics(v), **paired(base, v, "vs_base"),
                     **paired(full, v, "vs_full_edit")})
        per_question(out / "per_question" / f"ablation__{run}__{variant}.csv", {"variant": v})
    write(out / "ablation.csv", rows)

    # ---------------------------------------------------------------- cross-task transfer
    rows = []
    for i, job in sorted(done.items()):
        if not i.startswith("transfer/"):
            continue
        _, model, source, task = i.split("/")
        method, source_task = source.split("-", 1)
        base = load(f"runs/grpo/{config_name(model, task)}/test_eval/base", task)
        v = load(job["eval_dir"], task)
        rows.append({"model": model, "method": method, "source_task": source_task, "eval_task": task,
                     **metrics(v), "base_strict_accuracy": metrics(base)["strict_accuracy"],
                     "base_lenient_accuracy": metrics(base)["lenient_accuracy"],
                     "base_parse_rate": metrics(base)["parse_rate"], **paired(base, v, "vs_base")})
        per_question(out / "per_question" / f"transfer__{model}__{method}-{source_task}__{task}.csv", {method: v})
    write(out / "transfer.csv", rows)

    # ---------------------------------------------------------------- shuffled order
    rows = []
    for model in MODELS:
        for task in TASKS:
            cfg = config_name(model, task)
            original = {"base": f"runs/grpo/{cfg}/test_eval/base", "grpo": f"runs/grpo/{cfg}/test_eval/final",
                        "wsp": f"runs/wsp/{wsp_run(model, task)}/test_eval/final"}
            shuffled = {}
            for method in ("base", "grpo", "wsp"):
                jid = f"order/{model}/{task}/{method}"
                if jid in done:
                    shuffled[method] = load(done[jid]["eval_dir"], task)
            if "wsp" not in shuffled and "base" in shuffled and f"order/{model}/{task}/wsp" not in jobs:
                shuffled["wsp"] = shuffled["base"]  # empty WSP edit: the WSP model is the base model
            for method, v in shuffled.items():
                orig = load(original[method], task)
                same_text = sum(orig[i]["completion"] == v[i]["completion"] for i in orig)
                row = {"model": model, "task": task, "method": method,
                       "wsp_edit_empty": f"order/{model}/{task}/wsp" not in jobs, **metrics(v),
                       "original_strict_accuracy": metrics(orig)["strict_accuracy"],
                       "identical_completions": same_text, **paired(orig, v, "vs_original_order")}
                for other in ("base", "grpo"):
                    if other != method and other in shuffled:
                        row.update(paired(shuffled[other], v, f"shuffled_vs_{other}"))
                rows.append(row)
            if len(shuffled) == 3:
                per_question(out / "per_question" / f"order__{model}__{task}.csv", shuffled)
    write(out / "order.csv", rows)
    (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps({k: v if k != "missing" else len(v) for k, v in status.items()}))


if __name__ == "__main__":
    main()
