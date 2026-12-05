"""Format-content split (FCS) of the strict-accuracy gains, from the saved held-out predictions under runs/.

For every base model and benchmark, and for GRPO and WSP against the base model:

    strict gain = lenient gain + recovered answers,    recovered = U(base) - U(method),

where U is the share of answers that are correct under the lenient grader but unparsed by the strict grader.
Also reported: the strict-accuracy change restricted to the questions whose base answer is parsed (where the
two graders agree for the base model), with its exact McNemar p-value and a paired 95% normal interval.
All values are percentage points of the held-out set (or of the parsed subset).

Inputs, for configuration NAME (grpo/configs/NAME.json) and WSP run RUN:
    base   runs/grpo/NAME/test_eval/base/predictions.jsonl
    GRPO   runs/grpo/NAME/test_eval/final/predictions.jsonl
    WSP    runs/wsp/RUN/test_eval/final/predictions.jsonl  (an empty edit without its own evaluation uses the base
           predictions)
Without --suffix, a first session named RUN-r1 (as for Qwen3.5-4B and Gemma 3 270M IT) is used when RUN does not
exist. Settings whose predictions are missing are skipped.

usage: python analysis/fcs.py [--runs runs] [--models M ...] [--suffix=-r2] [--csv fcs.csv]
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grpo.report import lenient_correct, read_predictions  # noqa: E402

MODELS = ("qwen2.5-0.5b-instruct", "qwen3-0.6b", "qwen3.5-0.8b", "qwen3.5-4b", "gemma-3-270m-it")
TASKS = ("gsm8k", "math", "boolq", "arc_challenge")
METHODS = ("base", "grpo", "wsp")


def config_name(model, task):
    """Configuration name: the Qwen2.5-0.5B-Instruct configurations sit directly in grpo/configs/."""
    return task if model == MODELS[0] else f"{model}/{task}"


def run_name(model, task, suffix):
    """WSP run name as created by wsp/manage.py new (Qwen2.5-0.5B-Instruct runs have no model prefix)."""
    return f"{task}-fp50{suffix}" if model == MODELS[0] else f"{model}-{task}-fp50{suffix}"


def mcnemar_p(gained, lost):
    """Exact two-sided McNemar test on the discordant pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_ci(a, b):
    """Mean of b - a over paired 0/1 outcomes with a 95% normal interval, in percentage points."""
    d = [y - x for x, y in zip(a, b)]
    n = len(d)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    half = 1.96 * math.sqrt(var / n)
    return 100 * mean, 100 * (mean - half), 100 * (mean + half)


def wsp_run_dir(runs, model, task, suffix):
    """Directory of the WSP run; without a suffix, fall back to the first session named ...-fp50-r1."""
    wsp = runs / "wsp" / run_name(model, task, suffix)
    first = runs / "wsp" / run_name(model, task, "-r1")
    return first if not suffix and not wsp.exists() and first.exists() else wsp


def prediction_dirs(runs, model, task, suffix):
    grpo = runs / "grpo" / config_name(model, task) / "test_eval"
    wsp = wsp_run_dir(runs, model, task, suffix)
    dirs = {"base": grpo / "base", "grpo": grpo / "final", "wsp": wsp / "test_eval" / "final"}
    if not (dirs["wsp"] / "predictions.jsonl").exists() and (wsp / "edit_stats.json").exists():
        if json.loads((wsp / "edit_stats.json").read_text())["weights_changed"] == 0:
            dirs["wsp"] = dirs["base"]  # an empty edit leaves the base model unchanged
    missing = [str(d / "predictions.jsonl") for d in dirs.values() if not (d / "predictions.jsonl").exists()]
    return dirs, missing


def load(dirs, task):
    preds = {m: read_predictions(dirs[m]) for m in METHODS}
    ids = sorted(preds["base"])
    for m in METHODS:
        if sorted(preds[m]) != ids:
            raise ValueError(f"{dirs[m]} and {dirs['base']} cover different questions")
    rows = []
    for i in ids:
        row = {"example_id": i, "gold": str(preds["base"][i]["answer"])}
        for m in METHODS:
            r = preds[m][i]
            row.update({f"{m}_strict": int(bool(r["correct"])), f"{m}_lenient": int(lenient_correct(r, task)),
                        f"{m}_parsed": int(bool(r["parsed"]))})
        rows.append(row)
    return rows


def split(rows):
    n = len(rows)
    acc = {}
    for m in METHODS:
        strict = sum(r[f"{m}_strict"] for r in rows)
        lenient = sum(r[f"{m}_lenient"] for r in rows)
        unparsed_correct = sum(1 for r in rows if not r[f"{m}_parsed"] and r[f"{m}_lenient"])
        assert strict == lenient - unparsed_correct  # strict = lenient - U holds per model
        acc[m] = {"strict": 100 * strict / n, "lenient": 100 * lenient / n,
                  "parse": 100 * sum(r[f"{m}_parsed"] for r in rows) / n, "U": 100 * unparsed_correct / n}
    out = []
    parsed = [r for r in rows if r["base_parsed"]]
    for m in ("grpo", "wsp"):
        gained = sum(1 for r in parsed if not r["base_strict"] and r[f"{m}_strict"])
        lost = sum(1 for r in parsed if r["base_strict"] and not r[f"{m}_strict"])
        est, lo, hi = paired_ci([r["base_strict"] for r in parsed], [r[f"{m}_strict"] for r in parsed])
        all_est, all_lo, all_hi = paired_ci([r["base_strict"] for r in rows], [r[f"{m}_strict"] for r in rows])
        out.append({
            "method": m, "n": n,
            "base_strict": acc["base"]["strict"], "method_strict": acc[m]["strict"],
            "base_U": acc["base"]["U"], "method_U": acc[m]["U"],
            "strict_gain": acc[m]["strict"] - acc["base"]["strict"], "strict_gain_ci_low": all_lo,
            "strict_gain_ci_high": all_hi,
            "lenient_gain": acc[m]["lenient"] - acc["base"]["lenient"],
            "recovered": acc["base"]["U"] - acc[m]["U"],
            "parsed_subset_n": len(parsed), "parsed_subset_change": est, "parsed_subset_ci_low": lo,
            "parsed_subset_ci_high": hi, "parsed_subset_gained": gained, "parsed_subset_lost": lost,
            "parsed_subset_p": mcnemar_p(gained, lost),
        })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="output directory of GRPO and WSP runs")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--suffix", default="", help="WSP run-name suffix of repeated sessions, e.g. --suffix=-r2")
    parser.add_argument("--csv", help="also write all rows to this CSV file")
    args = parser.parse_args()
    rows = []
    header = (f"{'model':22s} {'task':14s} {'method':6s} {'U(base)':>8s} {'strict':>8s} {'= lenient':>10s} "
              f"{'+ recovered':>12s} {'parsed-subset change [95% CI]':>32s} {'p':>9s}")
    print(header)
    for model in args.models:
        for task in TASKS:
            dirs, missing = prediction_dirs(args.runs, model, task, args.suffix)
            if missing:
                print(f"skipped {model} {task}: missing {', '.join(missing)}", file=sys.stderr)
                continue
            for r in split(load(dirs, task)):
                rows.append({"model": model, "task": task, **r})
                ci = f"{r['parsed_subset_change']:+.2f} [{r['parsed_subset_ci_low']:+.2f}, {r['parsed_subset_ci_high']:+.2f}]"
                print(f"{model:22s} {task:14s} {r['method']:6s} {r['base_U']:8.2f} {r['strict_gain']:+8.2f} "
                      f"{r['lenient_gain']:+10.2f} {r['recovered']:+12.2f} {ci:>32s} {r['parsed_subset_p']:9.2g}")
    if args.csv and rows:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
