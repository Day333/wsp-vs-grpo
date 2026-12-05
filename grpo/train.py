"""Single-GPU LoRA GRPO entry point, independent of any job scheduler."""

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .data import ROOT, limit_rows, load_rows, split_manifest, split_training
from .settings import load_config
from .tasks import GRADING_PROTOCOL


def prepare_data(config, tokenizer):
    rows = load_rows(config["train_file"], config["expected_train_rows"], config["task"])
    train, validation = split_training(rows, config["validation_size"], config["split_seed"])
    manifest = split_manifest(config["train_file"], train, validation, config["split_seed"])
    # Transformers versions differ in tokenize=True's return type (list vs BatchEncoding).
    rendered = [tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True,
                                              **config.get("chat_template_kwargs", {})) for row in rows]
    lengths = [len(ids) for ids in tokenizer(rendered, add_special_tokens=False)["input_ids"]]
    longest = max(lengths)
    if longest > config["max_prompt_tokens"]:
        raise ValueError(f"Prompt has {longest} tokens; increase max_prompt_tokens rather than truncating questions")
    train = limit_rows(train, config.get("train_limit", len(train)), config["split_seed"] + 1)
    validation = limit_rows(validation, config.get("validation_limit", len(validation)), config["split_seed"] + 2)
    if len(train) < config["training"]["per_device_train_batch_size"] * config["training"]["gradient_accumulation_steps"] // config["training"]["num_generations"]:
        raise ValueError("Not enough distinct questions for one complete rollout batch")
    manifest["used_train_ids"] = [row["example_id"] for row in train]
    manifest["used_validation_ids"] = [row["example_id"] for row in validation]
    return train, validation, manifest, {"train": len(train), "validation": len(validation),
                                       "max_prompt_tokens": longest, "official_test_loaded": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="grpo/configs/[<model>/]<task>.json")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--dry-run", action="store_true", help="Validate data/config/tokenizer; do not load model weights")
    parser.add_argument("--max-seconds", type=float,
                        help="Wall-clock budget from process start; stop after the current step with a resumable checkpoint")
    args = parser.parse_args()
    deadline = time.monotonic() + args.max_seconds if args.max_seconds else None
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This initial recipe supports a single process and a single GPU")
    config = load_config(args.config)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], local_files_only=True, padding_side="left")
    train_rows, validation_rows, manifest, summary = prepare_data(config, tokenizer)
    print(json.dumps({"data": summary, "reward": config["rewards"], "training": config["training"]}, indent=2), flush=True)
    if args.dry_run:
        from trl import GRPOConfig
        # CPU-only argument validation; no policy or reference model is constructed.
        GRPOConfig(output_dir=str(ROOT / "runs/preflight-unused"), use_cpu=True, bf16=False, fp16=False, **config["training"])
        print("Preflight passed; no training or official-test evaluation was performed.", flush=True)
        return
    if not args.output_dir:
        parser.error("--output-dir is required for training")
    output = Path(args.output_dir).resolve()
    if not output.is_relative_to(ROOT):
        parser.error("Training outputs must stay inside the project root")
    resume = str(Path(args.resume_from_checkpoint).resolve()) if args.resume_from_checkpoint else None
    if resume:
        source_run = Path(resume).parent
        if not (Path(resume) / "trainer_state.json").exists():
            parser.error("Resume requires a full TRL checkpoint, not best/final adapter exports")
        if json.loads((source_run / "run_config.json").read_text()) != config:
            parser.error("Resume configuration differs from the source run")
        if json.loads((source_run / "data_split.json").read_text()) != manifest:
            parser.error("Resume data or split differs from the source run")
        if output.exists() and any(output.iterdir()) and output != source_run:
            parser.error("Resume into the original run directory or a fresh output directory")
    elif output.exists() and any(output.iterdir()):
        parser.error("Output directory is not empty; choose a fresh directory or resume")
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, set_seed
    from trl import GRPOConfig, GRPOTrainer
    from .callbacks import MetricsCallback, TimeBudgetCallback, ValidationCallback
    from .evaluate import eos_token_ids
    from .monitor import RewardMonitor
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Training requires one visible CUDA GPU; select it with CUDA_VISIBLE_DEVICES")
    if version("trl") != "1.18.0":
        raise RuntimeError("Use the pinned TRL 1.18.0 environment")
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "data_split.json").write_text(json.dumps(manifest, indent=2) + "\n")
    set_seed(config["training"]["seed"])
    bf16 = torch.cuda.is_bf16_supported()
    use_lora = config["lora"]["enabled"]
    dtype = (torch.bfloat16 if bf16 else torch.float16) if use_lora else torch.float32
    model = AutoModelForCausalLM.from_pretrained(config["model_path"], dtype=dtype,
                                               attn_implementation="sdpa", local_files_only=True)
    if summary["max_prompt_tokens"] + config["training"]["max_completion_length"] > model.config.max_position_embeddings:
        raise ValueError("Prompt plus completion budget exceeds the model context window")
    model.config.use_cache = False
    lora = {key: value for key, value in config["lora"].items() if key != "enabled"}
    peft_config = LoraConfig(task_type="CAUSAL_LM", bias="none", **lora) if use_lora else None
    training_args = GRPOConfig(
        output_dir=str(output), bf16=bf16, fp16=not bf16, logging_first_step=True,
        generation_kwargs={"use_cache": True}, push_to_hub=False,
        chat_template_kwargs=config.get("chat_template_kwargs"), **config["training"],
    )
    monitor = RewardMonitor(config, tokenizer, output, eos_token_ids(model, tokenizer))
    stop_flag = {"requested": False}
    def request_stop(signum, frame):
        stop_flag["requested"] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    validation = ValidationCallback(config, tokenizer, validation_rows, output, stop_flag)
    trainer = GRPOTrainer(
        model=model, args=training_args, reward_funcs=monitor, processing_class=tokenizer,
        train_dataset=Dataset.from_list([{key: row[key] for key in ("prompt", "answer", "example_id")} for row in train_rows]),
        # The budget callback must precede validation so a spent budget skips a due evaluation.
        peft_config=peft_config, callbacks=[MetricsCallback(output), TimeBudgetCallback(deadline, stop_flag), validation],
    )
    validation.trainer = trainer
    def installed_version(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None
    runtime = {"grading_protocol": GRADING_PROTOCOL, "python": sys.version, "versions": {key: installed_version(key) for key in
               ("torch", "transformers", "trl", "datasets", "peft", "accelerate", "vllm")},
               "gpu": torch.cuda.get_device_name(), "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
               "sampler": "transformers.generate",
               "base_model_manifest": json.loads((Path(config["model_path"]) / "download_manifest.json").read_text())
                    if (Path(config["model_path"]) / "download_manifest.json").exists() else None,
               "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}}
    # Keep the first segment's runtime record; each resumed segment gets its own file.
    runtime_name = "runtime.json" if not resume else "runtime-resume-" + Path(resume).name + ".json"
    (output / runtime_name).write_text(json.dumps(runtime, indent=2) + "\n")
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_state()
    step, max_steps = trainer.state.global_step, trainer.state.max_steps
    if step < max_steps:
        # Interrupted by the time budget or a signal: the checkpoint saved at this step is the
        # only resumable state. No 'final' export is written for an incomplete run.
        print(f"Stopped at step {step}/{max_steps}; resume from the latest checkpoint-N.", flush=True)
        return
    if validation.last_step != step:
        validation.evaluate(step)  # A stop requested on the last step skipped the closing evaluation.
    trainer.save_model(str(output / "final"))
    (output / "training_complete.json").write_text(json.dumps(
        {"global_step": step, "max_steps": max_steps, "finished_at": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
    print(f"Finished at step {step}; adapter saved to {output / 'final'}", flush=True)


if __name__ == "__main__":
    main()
