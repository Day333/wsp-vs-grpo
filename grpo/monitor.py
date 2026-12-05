"""Reward auditing through TRL's public reward-function hooks."""

import json
import statistics
from collections import defaultdict
from pathlib import Path

from .evaluate import describe_completion, summarize
from .tasks import completion_text, score_task


def append_json(path, record):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


class RewardMonitor:
    """GRPO reward function that also logs rollout statistics."""

    def __init__(self, config, tokenizer, output_dir, eos_ids):
        self.config = config
        self.task = config["task"]
        self.__name__ = self.task + "_correctness_format"
        self.tokenizer = tokenizer
        self.output_dir = Path(output_dir)
        self.eos_ids = eos_ids
        self.batches = 0

    def __call__(self, completions, answer, example_id, completion_ids, trainer_state=None,
                 log_metric=None, **kwargs):
        records, rewards, grouped, grouped_correct = [], [], defaultdict(list), defaultdict(list)
        for completion, expected, row_id, ids in zip(completions, answer, example_id, completion_ids, strict=True):
            text = completion_text(completion)
            result = score_task(text, expected, task=self.task, **self.config["rewards"])
            record = describe_completion(text, ids, expected, self.tokenizer, self.eos_ids, self.task, scored=result)
            # A complete answer that then runs into the length cap still earns zero.
            reward = 0.0 if record["truncated"] else result.total
            record.update({"example_id": row_id, "answer": expected, "reward": reward,
                           "correctness_reward": 0.0 if record["truncated"] else result.correctness_reward,
                           "format_reward": 0.0 if record["truncated"] else result.format_reward})
            records.append(record)
            rewards.append(reward)
            grouped[row_id].append(reward)
            grouped_correct[row_id].append(float(result.correct and not record["truncated"]))
        expected_group = self.config["training"]["num_generations"]
        if any(len(group) != expected_group for group in grouped.values()):
            raise ValueError("Unexpected group layout; this monitor supports single-process grouped rollouts")
        metrics = summarize(records)
        metrics.update({
            "mean_reward": statistics.mean(rewards),
            "mean_correctness_reward": statistics.mean(row["correctness_reward"] for row in records),
            "mean_format_reward": statistics.mean(row["format_reward"] for row in records),
            "mean_group_reward_std": statistics.mean(statistics.pstdev(group) for group in grouped.values()),
            "mean_group_reward_variance": statistics.mean(statistics.pvariance(group) for group in grouped.values()),
            "reward_zero_rate": statistics.mean(value == 0 for value in rewards),
            "reward_correct_only_rate": statistics.mean(value == self.config["rewards"]["correctness_weight"] for value in rewards),
            "reward_correct_plus_format_rate": statistics.mean(value > self.config["rewards"]["correctness_weight"] for value in rewards),
            "zero_reward_std_group_rate": statistics.mean(len(set(group)) == 1 for group in grouped.values()),
            "zero_correctness_std_group_rate": statistics.mean(len(set(group)) == 1 for group in grouped_correct.values()),
            "all_wrong_group_rate": statistics.mean(not any(group) for group in grouped_correct.values()),
            "all_correct_group_rate": statistics.mean(all(group) for group in grouped_correct.values()),
            "usable_accuracy": statistics.mean(not row["truncated"] and row["correct"] for row in records),
        })
        step = trainer_state.global_step if trainer_state is not None else 0
        append_json(self.output_dir / "rollout_metrics.jsonl", {"step": step, "batch": self.batches, **metrics})
        if log_metric:
            for key, value in metrics.items():
                if key != "n":
                    log_metric("task/" + key, float(value))
        if self.batches % self.config["audit"]["every_batches"] == 0:
            for record, completion in zip(records[:self.config["audit"]["max_samples"]], completions, strict=False):
                append_json(self.output_dir / "rollout_samples.jsonl",
                            {"step": step, **record, "completion": completion_text(completion)})
        self.batches += 1
        return rewards
