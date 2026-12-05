import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from grpo import pipeline
from grpo.callbacks import TimeBudgetCallback, ValidationCallback
from grpo.data import ROOT

CONFIG = str(ROOT / "grpo/configs/gsm8k.json")


def fake_predictions(directory, correct):
    directory.mkdir(parents=True)
    rows = [{"example_id": i, "answer": "1", "completion": "1", "correct": c, "parsed": True,
             "formatted": False, "truncated": False} for i, c in enumerate(correct)]
    (directory / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (directory / "metrics.json").write_text(json.dumps(
        {"metrics": {"accuracy": sum(correct) / len(correct), "n": len(correct)}, "generation_seconds": 1.0}))


class PipelineTests(unittest.TestCase):
    def run_pipeline(self, extra_args, stop_first_training):
        calls = []

        def fake_run(command, log, timeout):
            calls.append(command)
            if "grpo.evaluate" in command:
                target = Path(command[command.index("--output") + 1])
                fake_predictions(target, [False, True, True] if "--model" in command else [False, False, True])
                return 0
            run_dir = Path(command[command.index("--output-dir") + 1])
            if stop_first_training and "--resume-from-checkpoint" not in command:
                (run_dir / "checkpoint-2").mkdir(parents=True)
                (run_dir / "checkpoint-2" / "trainer_state.json").write_text("{}")
                return 0  # Time budget reached before the end.
            (run_dir / "final").mkdir(parents=True)
            (run_dir / "training_complete.json").write_text(json.dumps({"global_step": 4, "max_steps": 4}))
            return 0

        statuses = []
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=".test-pipeline-") as tmp:
            output = Path(tmp) / "out"
            argv = ["pipeline", "--config", CONFIG, "--output-dir", str(output), *extra_args]
            with mock.patch.object(pipeline, "run_command", fake_run), mock.patch.object(sys, "argv", argv):
                for _ in range(3):
                    pipeline.main()
                    statuses.append(json.loads((output / "status.json").read_text()))
            results = json.loads((output / "test_results.json").read_text())
        return calls, statuses, results

    def test_time_limited_segments_resume_until_complete(self):
        calls, statuses, results = self.run_pipeline(
            ["--max-seconds", "1000", "--eval-seconds", "1", "--min-train-seconds", "1", "--train-reserve-seconds", "1"],
            stop_first_training=True)
        self.assertEqual(statuses[0]["stages"]["train"]["state"], "deferred")
        self.assertEqual(statuses[1]["state"], "complete")
        self.assertEqual(len(statuses[2]["segments"]), 2)  # Already complete: the third call launches nothing.
        trains = [c for c in calls if "grpo.train" in c]
        self.assertEqual(len(trains), 2)
        self.assertTrue(trains[1][trains[1].index("--resume-from-checkpoint") + 1].endswith("checkpoint-2"))
        self.assertEqual(sum("grpo.evaluate" in c for c in calls), 2)  # Base is never re-evaluated.
        self.assertEqual((results["base"]["strict_correct"], results["final"]["strict_correct"]), (1, 2))
        self.assertEqual(results["strict_paired"]["gained"], 1)

    def test_without_time_limit_runs_in_one_call(self):
        calls, statuses, _ = self.run_pipeline([], stop_first_training=False)
        self.assertEqual(statuses[0]["state"], "complete")
        self.assertFalse(any("--max-seconds" in c for c in calls))

    def test_uncheckpointed_partial_run_is_set_aside(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "train"
            run_dir.mkdir()
            (run_dir / "run_config.json").write_text("{}")
            self.assertIsNone(pipeline.latest_checkpoint(run_dir))
            moved = pipeline.set_aside(run_dir)
            self.assertFalse(run_dir.exists())
            self.assertTrue((moved / "run_config.json").exists())


class CallbackTests(unittest.TestCase):
    def test_time_budget_requests_stop(self):
        flag = {"requested": False}
        TimeBudgetCallback(time.monotonic() + 3600, flag).on_step_end(None, None, None)
        self.assertFalse(flag["requested"])
        TimeBudgetCallback(time.monotonic() - 1, flag).on_step_end(None, None, None)
        self.assertTrue(flag["requested"])
        TimeBudgetCallback(None, {"requested": False}).on_step_end(None, None, None)

    def test_resume_does_not_repeat_recorded_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "validation_metrics.jsonl").write_text(json.dumps({"step": 50, "accuracy": 0.5}) + "\n")
            callback = ValidationCallback({}, None, [], tmp, {"requested": False})
            callback.evaluate = mock.Mock()
            callback.on_train_begin(None, SimpleNamespace(global_step=50), None)
            callback.evaluate.assert_not_called()
            callback.on_train_begin(None, SimpleNamespace(global_step=60), None)
            callback.evaluate.assert_called_once_with(60)


if __name__ == "__main__":
    unittest.main()
