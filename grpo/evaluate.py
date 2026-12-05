"""Identical greedy evaluation protocol for the base model and saved adapters."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from .data import ROOT, limit_rows, load_rows, split_training
from .settings import load_config
from .tasks import GRADING_PROTOCOL, reasoning_text, score_task


def summarize(records):
    if not records:
        raise ValueError("Cannot evaluate an empty set")
    def mean(key):
        return statistics.mean(row[key] for row in records)
    lengths = sorted(row["completion_tokens"] for row in records)
    reasoning = [row for row in records if row["reasoning_tokens"] is not None]
    return {
        "n": len(records), "accuracy": mean("correct"), "format_rate": mean("formatted"),
        "answer_parse_rate": mean("parsed"), "truncation_rate": mean("truncated"),
        "mean_completion_tokens": mean("completion_tokens"),
        "p50_completion_tokens": statistics.median(lengths),
        "p90_completion_tokens": lengths[max(0, math.ceil(len(lengths) * 0.9) - 1)],
        "reasoning_present_rate": len(reasoning) / len(records),
        "mean_reasoning_tokens": statistics.mean(x["reasoning_tokens"] for x in reasoning) if reasoning else 0.0,
        "reasoning_one_line_rate": statistics.mean(x["reasoning_lines"] == 1 for x in reasoning) if reasoning else 0.0,
    }


def describe_completion(text, ids, answer, tokenizer, eos_ids, task="gsm8k", scored=None):
    result = scored if scored is not None else score_task(text, answer, task=task)
    reasoning = reasoning_text(text)
    return {
        "correct": result.correct, "formatted": result.formatted, "parsed": result.parsed,
        "truncated": not bool(ids) or ids[-1] not in eos_ids,
        "completion_tokens": len(ids),
        "reasoning_tokens": len(tokenizer.encode(reasoning, add_special_tokens=False)) if reasoning is not None else None,
        "reasoning_lines": sum(bool(line.strip()) for line in reasoning.splitlines()) if reasoning is not None else None,
    }


def eos_token_ids(model, tokenizer):
    eos = model.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, list) else [eos])
    ids.update((tokenizer.eos_token_id, tokenizer.pad_token_id))
    return {x for x in ids if x is not None}


def greedy_evaluate(model, tokenizer, rows, *, batch_size, max_new_tokens, output_file=None, chat_template_kwargs=None):
    import torch
    from transformers import GenerationConfig

    device = next(model.parameters()).device
    was_training = model.training
    eos_ids = eos_token_ids(model, tokenizer)
    generation = GenerationConfig(
        do_sample=False, max_new_tokens=max_new_tokens, use_cache=True,
        eos_token_id=sorted(eos_ids), pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )
    records = []
    rng_devices = [device.index or 0] if device.type == "cuda" else []
    model.eval()
    try:
        with torch.random.fork_rng(devices=rng_devices), torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                texts = [tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True,
                                                       **(chat_template_kwargs or {})) for row in batch]
                inputs = tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(device)
                prompt_length = inputs["input_ids"].shape[1]
                outputs = model.generate(**inputs, generation_config=generation)
                for row, generated in zip(batch, outputs[:, prompt_length:], strict=True):
                    ids = generated.tolist()
                    end = next((i + 1 for i, token in enumerate(ids) if token in eos_ids), len(ids))
                    ids = ids[:end]
                    text = tokenizer.decode(ids, skip_special_tokens=True)
                    record = {"example_id": row["example_id"], "answer": row["answer"], "completion": text}
                    record.update(describe_completion(text, ids, row["answer"], tokenizer, eos_ids, row.get("task", "gsm8k")))
                    records.append(record)
    finally:
        model.train(was_training)
    if output_file:
        path = Path(output_file)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite evaluation predictions: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in records:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return summarize(records)


def load_eval_model(path, base_path, dtype):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        base_path if (Path(path) / "adapter_config.json").exists() else path,
        local_files_only=True, dtype=dtype, attn_implementation="sdpa",
    )
    if (Path(path) / "adapter_config.json").exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, path, local_files_only=True)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="grpo/configs/[<model>/]<task>.json")
    parser.add_argument("--model", help="Model directory or LoRA adapter directory; default: the config's base model")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", required=True, help="Fresh output directory for this evaluation")
    parser.add_argument("--limit", type=int, help="Seeded subset for quick checks; omit for the full split")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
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
    task = config["task"]
    rows = load_rows(config["train_file"], config["expected_train_rows"], task)
    _, validation = split_training(rows, config["validation_size"], config["split_seed"])
    selected = validation if args.split == "validation" else load_rows(config["test_file"], config["expected_test_rows"], task)
    if args.split == "validation" and "validation_limit" in config:
        selected = limit_rows(selected, config["validation_limit"], config["split_seed"] + 2)
    if args.limit:
        selected = limit_rows(selected, args.limit, config["split_seed"] + 3)
    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], local_files_only=True, padding_side="left")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_path = str(Path(args.model or config["model_path"]).resolve())
    model = load_eval_model(model_path, config["model_path"], dtype).to("cuda")
    output.mkdir(parents=True)
    started = time.monotonic()
    metrics = greedy_evaluate(model, tokenizer, selected, output_file=output / "predictions.jsonl",
                              chat_template_kwargs=config.get("chat_template_kwargs"),
                              **{key: config["evaluation"][key] for key in ("batch_size", "max_new_tokens")})
    elapsed = time.monotonic() - started
    report = {"grading_protocol": GRADING_PROTOCOL, "model": model_path, "split": args.split,
              "source_split": config.get("holdout_split", "test") if args.split == "test" else "development from train",
              "config": config, "limit": args.limit, "rows": len(selected), "generation_seconds": elapsed,
              "decoding": "greedy", "metrics": metrics}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
