"""Official-holdout evaluation with the questions in a shuffled order.

Identical to `python -m grpo.evaluate --split test` (same prompt, greedy decoding, bf16, batch size,
token limit and grading) except that the test rows are permuted with random.Random(SEED) before
batching. Each batch therefore holds a different set of questions, which changes padding and bf16
numerics. Predictions keep their example_id, so they pair with the original-order evaluation.

    python -m extra.evaluate_order --config grpo/configs/NAME.json --seed 20261128 --output DIR [--model DIR]
"""

import argparse
import json
import random
import time
from pathlib import Path

from grpo.data import ROOT, load_rows
from grpo.evaluate import greedy_evaluate, load_eval_model
from grpo.settings import load_config
from grpo.tasks import GRADING_PROTOCOL


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", help="Model directory or LoRA adapter directory; default: the config's base model")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT):
        parser.error("Evaluation outputs must stay inside the project root")
    if output.exists():
        parser.error("Use a fresh output directory")
    import torch
    from transformers import AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("Model evaluation requires a visible CUDA GPU")
    rows = load_rows(config["test_file"], config["expected_test_rows"], config["task"])
    random.Random(args.seed).shuffle(rows)
    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], local_files_only=True, padding_side="left")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_path = str(Path(args.model or config["model_path"]).resolve())
    model = load_eval_model(model_path, config["model_path"], dtype).to("cuda")
    output.mkdir(parents=True)
    started = time.monotonic()
    metrics = greedy_evaluate(model, tokenizer, rows, output_file=output / "predictions.jsonl",
                              chat_template_kwargs=config.get("chat_template_kwargs"),
                              **{key: config["evaluation"][key] for key in ("batch_size", "max_new_tokens")})
    report = {"grading_protocol": GRADING_PROTOCOL, "model": model_path, "split": "test",
              "source_split": config.get("holdout_split", "test"), "config": config,
              "order_seed": args.seed, "order": [row["example_id"] for row in rows], "rows": len(rows),
              "generation_seconds": time.monotonic() - started, "decoding": "greedy", "metrics": metrics}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
