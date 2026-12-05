import json
import math
import time
from pathlib import Path

from transformers import TrainerCallback
from .evaluate import greedy_evaluate
from .monitor import append_json


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


class MetricsCallback(TrainerCallback):
    def __init__(self, output_dir):
        self.path = Path(output_dir) / "trainer_metrics.jsonl"

    def on_log(self, args, state, control, logs=None, **kwargs):
        append_json(self.path, {"step": state.global_step, **json_safe(logs or {})})


class TimeBudgetCallback(TrainerCallback):
    """Request a checkpointed stop once a wall-clock deadline (time.monotonic) has passed."""
    def __init__(self, deadline, stop_flag):
        self.deadline, self.stop_flag = deadline, stop_flag

    def on_step_end(self, args, state, control, **kwargs):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.stop_flag["requested"] = True
        return control


class ValidationCallback(TrainerCallback):
    """Select on greedy held-out training-source accuracy, including the initial policy."""
    def __init__(self, config, tokenizer, rows, output_dir, stop_flag):
        self.config, self.tokenizer, self.rows = config, tokenizer, rows
        self.output_dir = Path(output_dir)
        self.stop_flag = stop_flag
        self.trainer = None
        self.last_step = None
        self.best_accuracy = -1.0
        self.best_path = self.output_dir / "best"
        selection = self.best_path / "selection.json"
        if selection.exists():
            self.best_accuracy = json.loads(selection.read_text())["accuracy"]

    def evaluate(self, step):
        model = self.trainer.accelerator.unwrap_model(self.trainer.model_wrapped)
        event = f"step-{step:06d}-{time.time_ns()}"
        metrics = greedy_evaluate(
            model, self.tokenizer, self.rows,
            batch_size=self.config["evaluation"]["batch_size"],
            max_new_tokens=self.config["evaluation"]["max_new_tokens"],
            output_file=self.output_dir / "validation" / (event + ".jsonl"),
            chat_template_kwargs=self.config.get("chat_template_kwargs"),
        )
        append_json(self.output_dir / "validation_metrics.jsonl", {"step": step, "event": event, **metrics})
        self.trainer.log({"validation/" + key: value for key, value in metrics.items()})
        if metrics["accuracy"] > self.best_accuracy:
            self.best_accuracy = metrics["accuracy"]
            self.trainer.save_model(str(self.best_path))
            (self.best_path / "selection.json").write_text(json.dumps(
                {"step": step, "accuracy": self.best_accuracy, "event": event,
                 "split": "validation from official train", "metrics": metrics}, indent=2) + "\n")
        self.last_step = step

    def recorded_steps(self):
        path = self.output_dir / "validation_metrics.jsonl"
        if not path.exists():
            return set()
        return {json.loads(line)["step"] for line in path.read_text().splitlines() if line.strip()}

    def on_train_begin(self, args, state, control, **kwargs):
        # For a fresh run this evaluates the untouched base policy (LoRA B starts at zero).
        # A resumed run evaluates its starting step only if no earlier segment recorded it.
        if state.global_step in self.recorded_steps():
            self.last_step = state.global_step
            return
        self.evaluate(state.global_step)

    def on_step_end(self, args, state, control, **kwargs):
        if self.stop_flag["requested"]:
            control.should_save = True
            control.should_training_stop = True
        elif state.global_step % self.config["evaluation"]["every_steps"] == 0:
            self.evaluate(state.global_step)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if not self.stop_flag["requested"] and self.last_step != state.global_step:
            self.evaluate(state.global_step)
