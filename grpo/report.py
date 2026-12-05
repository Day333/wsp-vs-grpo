"""Test-set metrics of the base and trained models, from saved predictions only.

strict_accuracy   explicit-final-v2, the grading used for rewards; an unparsed answer is wrong.
lenient_accuracy  parsed answers keep their strict verdict; an unparsed answer is graded on
                  the last answer it mentions (last number, true/false, option letter, or
                  boxed/LaTeX expression for MATH).
parse_rate        share of answers from which the strict grading could extract a final answer.

The paired McNemar p-value tests whether the two models differ on the same questions.

    python -m grpo.report runs/grpo     # rewrite <task>/test_results.json, print a table
"""

import argparse
import json
import math
import re
from pathlib import Path

from .tasks import NUMBER, boxed_answers, math_correct, number

LENIENT_PROTOCOL = "lenient-last-v2"
BOOL = re.compile(r"\b(true|false|yes|no)\b", re.IGNORECASE)
ARC_CUE = re.compile(r"(?i:answer|option|choice)\s*(?i:is)?\s*:?\s*[*_<>(\[]*\s*([A-E])\b(?![a-z'])")
ARC_LINE = re.compile(r"(?m)^\s*[*_<(\[]*\s*([A-E])\s*[.):\]>]")
LATEX = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.DOTALL)
METRICS = ("strict_accuracy", "lenient_accuracy", "parse_rate")


def last_mention_correct(text, gold, task):
    if task == "gsm8k":
        found = [number(match) for match in NUMBER.findall(text)]
        found = [value for value in found if value is not None]
        return bool(found) and found[-1] == number(gold)
    if task == "boolq":
        found = BOOL.findall(text)
        return bool(found) and {"yes": "true", "no": "false"}.get(found[-1].lower(), found[-1].lower()) == gold
    if task == "arc_challenge":
        found = ARC_CUE.findall(text) or ARC_LINE.findall(text)
        return bool(found) and found[-1] == gold
    if task == "math":
        boxes = boxed_answers(text)
        latex = [next(group for group in match if group) for match in LATEX.findall(text)]
        found = boxes or latex or NUMBER.findall(text)
        return bool(found) and math_correct(found[-1], gold)[0]
    raise ValueError(f"Unsupported task: {task}")


def lenient_correct(record, task):
    if record["parsed"]:
        return bool(record["correct"])
    return last_mention_correct(record["completion"], str(record["answer"]), task)


def mcnemar_p(gained, lost):
    """Exact two-sided McNemar test on the discordant pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def read_predictions(directory):
    path = Path(directory) / "predictions.jsonl"
    return {row["example_id"]: row for row in map(json.loads, path.read_text().splitlines())}


def compare(base_dir, trained_dir, task):
    base, trained = read_predictions(base_dir), read_predictions(trained_dir)
    if sorted(base) != sorted(trained):
        raise ValueError("Base and trained evaluations cover different questions")
    ids = sorted(base)
    verdicts = {}
    for name, rows in (("base", base), ("final", trained)):
        verdicts[name] = {"strict": [bool(rows[i]["correct"]) for i in ids],
                          "lenient": [lenient_correct(rows[i], task) for i in ids],
                          "parsed": [bool(rows[i]["parsed"]) for i in ids]}
    result = {"task": task, "n": len(ids), "lenient_protocol": LENIENT_PROTOCOL}
    for name in ("base", "final"):
        v = verdicts[name]
        result[name] = {"strict_accuracy": sum(v["strict"]) / len(ids),
                        "lenient_accuracy": sum(v["lenient"]) / len(ids),
                        "parse_rate": sum(v["parsed"]) / len(ids),
                        "strict_correct": sum(v["strict"]), "lenient_correct": sum(v["lenient"])}
    for grading in ("strict", "lenient"):
        pairs = list(zip(verdicts["base"][grading], verdicts["final"][grading]))
        gained = sum(not b and t for b, t in pairs)
        lost = sum(b and not t for b, t in pairs)
        result[grading + "_paired"] = {"gained": gained, "lost": lost, "mcnemar_p": mcnemar_p(gained, lost)}
    return result


def table(results, before="基础", after="训练后"):
    change = f"{before}→{after}"
    lines = [f"| 任务 | 题数 | 标准判分 {change} | 宽松判分 {change} | 可解析率 {change} | 配对 p（标准／宽松） |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in results:
        cells = [f"{100 * r['base'][m]:.1f}% → {100 * r['final'][m]:.1f}%" for m in METRICS]
        p = "／".join(f"{r[g + '_paired']['mcnemar_p']:.2g}" for g in ("strict", "lenient"))
        lines.append(f"| {r['task']} | {r['n']:,} | " + " | ".join(cells) + f" | {p} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs_dir", help="Directory holding one output directory per task, e.g. runs/grpo")
    args = parser.parse_args()
    results = []
    for task_dir in sorted(Path(args.runs_dir).iterdir()):
        base, final = task_dir / "test_eval/base", task_dir / "test_eval/final"
        if not (base / "metrics.json").exists() or not (final / "metrics.json").exists():
            continue
        task = json.loads((base / "metrics.json").read_text())["config"].get("task", "gsm8k")
        result = compare(base, final, task)
        (task_dir / "test_results.json").write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
    print(table(results))


if __name__ == "__main__":
    main()
