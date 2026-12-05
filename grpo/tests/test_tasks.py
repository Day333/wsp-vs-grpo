import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from grpo.data import ROOT, split_training
from grpo.monitor import RewardMonitor
from grpo.settings import load_config
from grpo.tasks import boxed_answers, final_number, gold_answer, number, row_fields, score_task, system_prompt


def xml(answer, reasoning="Use the evidence."):
    return f"<reasoning>\n{reasoning}\n</reasoning>\n<answer>{answer}</answer>"


class GradingTests(unittest.TestCase):
    def test_wrong_answers_never_earn_reward(self):
        self.assertEqual(score_task(xml("41"), "42").total, 0.0)
        self.assertTrue(score_task(xml("41"), "42").formatted)

    def test_correctness_is_independent_of_xml(self):
        self.assertEqual(score_task("#### 42", "42").total, 2.0)
        self.assertEqual(score_task(xml("42"), "42").total, 2.1)
        self.assertEqual(score_task(xml("42"), "42", format_weight=0).total, 2.0)

    def test_numeric_normalization(self):
        for value in ("1,200", "$1200.00", "1200", "+1200"):
            self.assertEqual(number(value), Fraction(1200))
        self.assertEqual(number(".5"), number("1/2"))
        for value in ("12,00", "NaN", "1/0", "__import__('os').system('false')"):
            self.assertIsNone(number(value))

    def test_ambiguous_or_intermediate_answers_are_unparsed(self):
        for text in ("<answer>41</answer><answer>42</answer>", "#### 41\n#### 42", "<answer>41 or 42</answer>",
                     "<answer>41\n#### 42", "\\boxed{41} \\boxed{42}",
                     "I calculated 42, but this is only a partial calculation.",
                     "Therefore, the answer is 41 or 42.", "Therefore, the values are 41 and 42.",
                     "The answer is 41. The answer is 42.", "<answer>41\n\nTherefore, 42."):
            self.assertIsNone(final_number(text), text)
        self.assertEqual(final_number("Some reasoning. \\boxed{42}"), Fraction(42))
        self.assertEqual(gold_answer("Calculation <<6*7=42>>42.\n#### 42"), "42")

    def test_missing_or_empty_reasoning_is_not_formatted(self):
        for text in ("<answer>42</answer>", xml("42", ""), xml("42") + " extra"):
            self.assertTrue(score_task(text, "42").correct)
            self.assertFalse(score_task(text, "42").formatted)

    def test_natural_numeric_conclusions_and_units(self):
        for text, answer in [
            ("Intermediate 8.\n\nTherefore, the total cost is **$45**.", "45"),
            ("Calculation.\n\nSo, after giving away 3 red and 1 blue item, Mary has 10 items left.", "10"),
            ("Calculation.\n\nThus the amount is 0.7 kilograms.", "0.7"),
            ("Calculation.\n\nThe final numerical answer is:\n- Total annual cost: $18,000", "18000"),
            ("Calculation.\n\nSo, Ms. Jones earned $500 more.", "500"),
            ("Reasoning.\nThe answer is 42.", "42"),
        ]:
            with self.subTest(text=text):
                result = score_task(text, answer)
                self.assertTrue(result.parsed)
                self.assertEqual(result.total, 2.0)
        self.assertEqual(score_task("Therefore, the total is $44.", "45").total, 0)

    def test_boolq(self):
        question, answer = row_fields({"passage": "Evidence.", "question": "Is it true?", "answer": False}, "boolq")
        self.assertIn("Evidence.", question)
        self.assertEqual(answer, "false")
        self.assertEqual(score_task(xml("no"), answer, task="boolq").total, 2.1)
        self.assertEqual(score_task(xml("true"), answer, task="boolq").total, 0)
        self.assertTrue(score_task("No. The passage contradicts it.", "false", task="boolq").correct)
        self.assertTrue(score_task("Yes, " + "the evidence supports this. " * 30, "true", task="boolq").correct)
        for text in (xml("yes or no"), "Yes or no."):
            self.assertFalse(score_task(text, "true", task="boolq").parsed)

    def test_arc_numeric_labels_become_letters(self):
        question, answer = row_fields({"question": "Which?", "choices": {"label": ["1", "2", "3"],
                                       "text": ["first", "second", "third"]}, "answerKey": "2"}, "arc_challenge")
        self.assertEqual(answer, "B")
        self.assertIn("B. second", question)
        self.assertTrue(score_task(xml("B"), answer, task="arc_challenge").correct)
        self.assertEqual(score_task(xml("A"), answer, task="arc_challenge").total, 0)
        self.assertTrue(score_task("The correct answer is option B: the second option.", "B", task="arc_challenge").correct)
        for text in ("The answer is A or B.", "A and B are plausible."):
            self.assertFalse(score_task(text, "B", task="arc_challenge").parsed)

    def test_math_boxes_and_equivalence(self):
        self.assertEqual(boxed_answers(r"First \boxed{1}. Finally \boxed{\frac{2}{3}}."), ["1", r"\frac{2}{3}"])
        self.assertEqual(boxed_answers(r"The answer is $\boxed 2$."), ["2"])
        self.assertEqual(boxed_answers(r"\fbox{\{1,2\}}"), [r"\{1,2\}"])
        self.assertEqual(row_fields({"problem": "Problem", "solution": r"\boxed{1} then \boxed{2}"}, "math")[1], "2")
        self.assertTrue(score_task(xml("0.5"), r"\frac{1}{2}", task="math").correct)
        self.assertTrue(score_task(xml(r"\sqrt{4}"), "2", task="math").correct)
        self.assertFalse(score_task(xml(r"\sqrt{9}"), "2", task="math").correct)
        self.assertTrue(score_task("<reasoning>x < 3</reasoning><answer>2</answer>", "2", task="math").formatted)

    def test_prompts_ask_for_the_xml_format(self):
        for task in ("gsm8k", "math", "boolq", "arc_challenge"):
            self.assertIn("<answer>", system_prompt(task))


class DataTests(unittest.TestCase):
    def test_preflight_counts_token_ids_not_encoding_keys(self):
        from grpo.train import prepare_data

        class Tokenizer:
            def apply_chat_template(self, prompt, *, tokenize, **kwargs):
                assert tokenize is False
                return "serialized prompt"

            def __call__(self, texts, **kwargs):
                return {"input_ids": [[1] * 19 for _ in texts], "attention_mask": [[1] * 19 for _ in texts]}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text("\n".join(json.dumps({"question": "A question", "answer": "#### 42"}) for _ in range(10)))
            config = {"task": "gsm8k", "train_file": str(path), "expected_train_rows": 10, "validation_size": 2,
                      "split_seed": 42, "max_prompt_tokens": 20,
                      "training": {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 2, "num_generations": 2}}
            self.assertEqual(prepare_data(config, Tokenizer())[3]["max_prompt_tokens"], 19)
            config["max_prompt_tokens"] = 18
            with self.assertRaises(ValueError):
                prepare_data(config, Tokenizer())

    def test_partition_is_reproducible_and_disjoint(self):
        rows = [{"example_id": i} for i in range(30)]
        train, validation = split_training(rows, 5, 42)
        self.assertEqual((train, validation), split_training(rows, 5, 42))
        self.assertEqual(len(train), 25)
        self.assertFalse({r["example_id"] for r in train} & {r["example_id"] for r in validation})
        self.assertEqual(set(range(30)), {r["example_id"] for r in train + validation})

    def test_configs(self):
        for task in ("gsm8k", "math", "boolq", "arc_challenge"):
            config = load_config(ROOT / f"grpo/configs/{task}.json")
            self.assertEqual(config["task"], task)
            self.assertGreater(config["training"]["beta"], 0)
            self.assertEqual(config["training"]["loss_type"], "dr_grpo")
            self.assertEqual(config["rewards"]["format_weight"], 0)


class FakeTokenizer:
    def encode(self, text, **kwargs):
        return text.split()


class MonitorTests(unittest.TestCase):
    def test_truncation_and_group_metrics(self):
        config = {"task": "gsm8k", "rewards": {"correctness_weight": 2.0, "format_weight": 0.1},
                  "training": {"num_generations": 2}, "audit": {"every_batches": 1, "max_samples": 2}}
        with tempfile.TemporaryDirectory() as directory:
            monitor = RewardMonitor(config, FakeTokenizer(), directory, {1})
            values = monitor([xml("42"), xml("41")], ["42", "42"], [0, 0], [[7, 1], [8, 1]])
            self.assertEqual(values, [2.1, 0.0])
            metrics = json.loads((Path(directory) / "rollout_metrics.jsonl").read_text().splitlines()[0])
            self.assertEqual(metrics["zero_reward_std_group_rate"], 0)
            self.assertEqual(metrics["accuracy"], 0.5)
            values = monitor([xml("42"), xml("42")], ["42", "42"], [0, 0], [[7, 7], [7, 7]])
            self.assertEqual(values, [0.0, 0.0])  # Truncated completions earn nothing.
            metrics = json.loads((Path(directory) / "rollout_metrics.jsonl").read_text().splitlines()[-1])
            self.assertEqual(metrics["truncation_rate"], 1)
            self.assertEqual(metrics["usable_accuracy"], 0)


if __name__ == "__main__":
    unittest.main()
