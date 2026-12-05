"""Forward calls: the only way to run the network. Each completed call costs 1 from the budget.

  python tools/forward.py generate --delta edits/NAME.safetensors --ids 0-511
  python tools/forward.py generate --delta none --sample 256 --seed 1
  python tools/forward.py read --delta edits/NAME.safetensors --texts work/texts.jsonl \
      --layers 10,15 --capture resid,mlp_out --positions last --topk 20
  python tools/forward.py wait ID
  python tools/forward.py status

generate: the model answers practice problems (ids = row numbers of practice.jsonl, at most
the per-call limit) under the evaluation protocol. Results: forward/results/ID/outputs.jsonl
(completion, correct, parsed, truncated, completion_tokens per problem) and summary.json.

read: the model reads texts and returns activations in forward/results/ID/activations.npz.
Each line of the --texts file is one JSON object: {"text": "..."} (raw text, no special tokens
added), {"messages": [...], "add_generation_prompt": true} (chat template applied), or
{"practice_id": 12} (that practice problem exactly as the model sees it, generation prompt
included). Arrays: "<capture>_L<layer>" with shape [n, hidden] for positions last/mean or
[n, longest, hidden] (zero-padded) for all; "lengths"; with --topk, "topk_ids"/"topk_probs" of the
next-token distribution after the last token. resid = residual stream after the layer.

Calls run on a shared GPU queue that can delay them for hours. If a call is not finished within
--wait seconds this prints "pending"; run `python tools/forward.py wait ID` to keep waiting (it
is charged once).
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SESSION = Path(__file__).resolve().parents[1]
REQUESTS = SESSION / "forward" / "requests"
RESULTS = SESSION / "forward" / "results"


def parse_ids(text):
    ids = []
    for part in text.split(","):
        if "-" in part:
            first, last = part.split("-")
            ids.extend(range(int(first), int(last) + 1))
        elif part.strip():
            ids.append(int(part))
    return ids


def submit(request):
    REQUESTS.mkdir(parents=True, exist_ok=True)
    existing = [int(p.stem) for p in REQUESTS.glob("*.json") if p.stem.isdigit()]
    number = f"{max(existing, default=0) + 1:04d}"
    request["created_at"] = datetime.now(timezone.utc).isoformat()
    temporary = REQUESTS / f".{number}.tmp"
    temporary.write_text(json.dumps(request, indent=2) + "\n")
    temporary.replace(REQUESTS / f"{number}.json")
    print(f"Submitted forward call {number} ({request['mode']}).", flush=True)
    return number


def wait(number, seconds):
    done = RESULTS / number / "DONE"
    deadline = time.time() + seconds
    while not done.exists():
        if time.time() > deadline:
            print(f"pending: call {number} is still queued or running (a busy GPU queue can delay calls for "
                  f"hours; the call is not lost). Run `python tools/forward.py wait {number}` to keep waiting.")
            return 3
        time.sleep(5)
    summary = json.loads((RESULTS / number / "summary.json").read_text())
    print(json.dumps(summary, indent=2))
    print(f"Files: {RESULTS / number}")
    return 0 if summary["status"] == "ok" else 1


def status():
    summaries = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*/summary.json"))]
    charged = [s for s in summaries if s["status"] == "ok"]
    latest = max(summaries, key=lambda s: s["request"], default=None)
    pending = [p.stem for p in sorted(REQUESTS.glob("*.json")) if not (RESULTS / p.stem / "DONE").exists()]
    print(json.dumps({"completed_calls": len(charged),
                      "budget_left": latest["budget_left"] if latest else "unknown until the first call",
                      "pending": pending}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--delta", required=True, help="edits/NAME.safetensors, or none for the base model")
    group = gen.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", help="e.g. 0-511 or 3,8,20-40")
    group.add_argument("--ids-file", help="JSON list of ids")
    group.add_argument("--sample", type=int, help="random subset of this size")
    gen.add_argument("--seed", type=int, default=0, help="seed for --sample")
    read = sub.add_parser("read")
    read.add_argument("--delta", required=True)
    read.add_argument("--texts", required=True, help="JSONL file inside this directory")
    read.add_argument("--layers", required=True, help="comma-separated layer indices, 0-based")
    read.add_argument("--capture", default="resid", help="comma-separated: resid, mlp_out, attn_out")
    read.add_argument("--positions", default="last", choices=("last", "mean", "all"))
    read.add_argument("--topk", type=int, default=0)
    for command in (gen, read):
        command.add_argument("--wait", type=int, default=540, help="seconds to wait before returning 'pending'")
    waiter = sub.add_parser("wait")
    waiter.add_argument("id")
    waiter.add_argument("--wait", type=int, default=540)
    sub.add_parser("status")
    args = parser.parse_args()

    if args.command == "status":
        return status()
    if args.command == "wait":
        return wait(f"{int(args.id):04d}", args.wait)
    delta = None if args.delta.lower() == "none" else args.delta
    if delta and not (SESSION / delta).is_file():
        parser.error(f"{delta} not found (paths are relative to {SESSION})")
    if args.command == "generate":
        if args.ids:
            ids = parse_ids(args.ids)
        elif args.ids_file:
            ids = json.loads((SESSION / args.ids_file).read_text())
        else:
            total = sum(1 for _ in (SESSION / "practice.jsonl").open())
            ids = sorted(random.Random(args.seed).sample(range(total), args.sample))
        request = {"mode": "generate", "delta": delta, "ids": ids}
    else:
        request = {"mode": "read", "delta": delta, "texts": args.texts,
                   "layers": [int(x) for x in args.layers.split(",")],
                   "capture": [x.strip() for x in args.capture.split(",")],
                   "positions": args.positions, "topk": args.topk}
    return wait(submit(request), args.wait)


if __name__ == "__main__":
    sys.exit(main())
