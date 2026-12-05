import json
import tempfile
import unittest
from pathlib import Path

from grpo.report import compare, lenient_correct, mcnemar_p


def record(text, answer, parsed=False, correct=False):
    return {"completion": text, "answer": answer, "parsed": parsed, "correct": correct}


class LenientTests(unittest.TestCase):
    def test_strict_verdict_is_kept_when_parsed(self):
        self.assertFalse(lenient_correct(record("<answer>7</answer> 8", "8", parsed=True), "gsm8k"))
        self.assertTrue(lenient_correct(record("anything", "true", parsed=True, correct=True), "boolq"))

    def test_last_mention(self):
        self.assertTrue(lenient_correct(record("So 2 + 1,000 gives 1,002 apples.", "1002"), "gsm8k"))
        self.assertTrue(lenient_correct(record('Therefore, the statement "x" is true.', "true"), "boolq"))
        self.assertTrue(lenient_correct(record("No. The passage says so: yes", "true"), "boolq"))
        self.assertTrue(lenient_correct(record("Thus the correct answer is: C. Water", "C"), "arc_challenge"))
        self.assertTrue(lenient_correct(record("Reasoning: A is wrong.\nFinal Answer: C", "C"), "arc_challenge"))
        self.assertFalse(lenient_correct(record("no option letter here", "A"), "arc_challenge"))
        self.assertTrue(lenient_correct(record(r"First \boxed{1}, then \boxed{\frac{1}{2}}", "0.5"), "math"))
        self.assertTrue(lenient_correct(record(r"We get $x=3$ and finally $\frac{1}{2}$", r"\frac{1}{2}"), "math"))
        self.assertFalse(lenient_correct(record("no answer", r"\frac{1}{2}"), "math"))

    def test_mcnemar_exact(self):
        self.assertEqual(mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_p(0, 5), 0.0625)
        self.assertAlmostEqual(mcnemar_p(3, 3), 1.0)


class CompareTests(unittest.TestCase):
    def test_three_metrics_and_paired_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = [dict(example_id=i, answer="true", completion="yes" if i == 1 else "x",
                         parsed=i == 0, correct=i == 0) for i in range(4)]
            final = [dict(row, parsed=True, correct=i in (0, 2, 3)) for i, row in enumerate(base)]
            for name, rows in (("base", base), ("final", final)):
                (Path(tmp) / name).mkdir()
                (Path(tmp) / name / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            result = compare(Path(tmp) / "base", Path(tmp) / "final", "boolq")
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["base"]["strict_accuracy"], 0.25)
        self.assertEqual(result["base"]["lenient_accuracy"], 0.5)  # The unparsed "yes" counts leniently.
        self.assertEqual(result["base"]["parse_rate"], 0.25)
        self.assertEqual(result["final"]["strict_accuracy"], 0.75)
        self.assertEqual((result["strict_paired"]["gained"], result["strict_paired"]["lost"]), (2, 0))


if __name__ == "__main__":
    unittest.main()
