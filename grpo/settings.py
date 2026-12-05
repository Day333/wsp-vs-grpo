"""Load and check a task configuration (grpo/configs/<task>.json)."""

import json
from pathlib import Path

from .data import ROOT
from .tasks import TASKS


def load_config(path):
    config = json.loads(Path(path).read_text())
    config.setdefault("task", "gsm8k")
    if config["task"] not in TASKS:
        raise ValueError("Unsupported task")
    for key in ("model_path", "train_file", "test_file"):
        value = Path(config[key]).expanduser()
        config[key] = str((ROOT / value).resolve() if not value.is_absolute() else value.resolve())
    if Path(config["train_file"]).resolve() == Path(config["test_file"]).resolve():
        raise ValueError("Training source and official test source must differ")
    if Path(config["train_file"]).name != "train.jsonl":
        raise ValueError("Use the official train.jsonl as the development source")
    training = config["training"]
    if training.get("use_vllm", False):
        raise ValueError("Rollouts are sampled with transformers.generate; vLLM is not supported")
    if training.get("eval_strategy", "no") != "no":
        raise ValueError("Greedy validation is handled separately from stochastic GRPO rollouts")
    if training.get("loss_type") not in ("grpo", "dr_grpo"):
        raise ValueError("Choose grpo or dr_grpo")
    if training.get("num_generations", 0) < 2:
        raise ValueError("GRPO requires at least two completions per prompt")
    batch = training["per_device_train_batch_size"] * training["gradient_accumulation_steps"]
    if batch % training["num_generations"]:
        raise ValueError("Effective batch must be divisible by num_generations (single GPU)")
    rewards = config["rewards"]
    if not 0 <= rewards["format_weight"] < rewards["correctness_weight"]:
        raise ValueError("Require 0 <= format weight < correctness weight")
    if config["evaluation"]["max_new_tokens"] != training["max_completion_length"]:
        raise ValueError("Keep evaluation and rollout token budgets equal")
    return config
