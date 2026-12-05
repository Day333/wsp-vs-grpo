# Simple inference baselines

Inference-only baselines without training. Base checkpoints: Qwen2.5-0.5B-Instruct, Qwen3-0.6B, Qwen3.5-0.8B.
Tasks: GSM8K, MATH, BoolQ, ARC-Challenge; full original official held-out splits.
Each checkpoint/task has four configurations (48 evaluations in total).

* `eos_minus1`, `eos_plus1`: fixed additive -1 or +1 to each token treated as a
  termination token by the original evaluation pipeline. No other token is changed.
* `prompt`: append the fixed instructions in `protocol.py` to the original system
  prompt. User messages, model, greedy decoding and token caps are unchanged.
* `constrained`: insert a reasoning opener; generate reasoning freely until EOS,
  `</reasoning>`, `<answer>` or the reasoning cap. Insert an answer opener and
  generate the payload under a token-level constraint, then insert the closing tag.
  BoolQ uses a trie for `true`/`false`; ARC uses a trie for the available option
  letters read from the question. GSM8K permits a signed integer/decimal or ratio
  of a decimal to a signed integer. MATH permits text/LaTeX without angle brackets,
  hash signs, special tokens or single-token boxed/fbox delimiters. MATH syntax
  and expression equivalence are still assessed by the original grader.

Constrained decoding reserves 128 answer tokens on MATH and 64 on other tasks.
All inserted scaffold tokens, sampled reasoning tokens (including stop-marker
tokens subsequently removed from the displayed reasoning), sampled answer tokens
and EOS are charged. This conservative count never exceeds the original cap.
When examples stop at different times, the answer-stage cap uses the longest
reasoning length in the batch. No answer is copied out of the reasoning and no
retry is performed. If the answer reaches its cap, it is marked truncated even
though the closing tag is inserted. `reasoning_raw` preserves the original text
before tag removal; generated-token and forced-token counts are saved separately.

Evaluation: batch size 64, bf16, greedy, original chat templates (non-thinking
where configured). The grader is unchanged: explicit-final-v2 and lenient-last-v2.
Report strict accuracy, lenient accuracy, parse rate, exact paired McNemar tests,
length, answer truncation and reasoning-cap rates. No gold values are provided
to the intervention; labels are used after generation for grading only.

Smoke checks use only the development split from the training file: four examples
per model/task for the constraints, plus all three other configurations on BoolQ
for every model. A no-op comparison must reproduce the original evaluator exactly.
Smoke checks verify budget, structure and implementation only.

## Running (repository root)

Requirements: the GRPO environment (`.venv-grpo`, see `../grpo/README.md`), one CUDA GPU, the three models under
`models/` and the datasets under `datasets/`. The comparisons against GRPO and WSP in the report read the held-out
predictions of those runs (`runs/grpo/<configuration>/test_eval/{base,final}` and
`runs/wsp/<run>/test_eval/final`).

```bash
P=.venv-grpo/bin/python
# one evaluation
$P -m simple_baselines.evaluate --config grpo/configs/qwen3-0.6b/boolq.json --method constrained \
    --output runs/simple_baselines/qwen3-0.6b/boolq/constrained
#   --split validation --limit 4   evaluates the first four development questions instead of the held-out set
# development-only implementation checks (writes passed.json into the given new directory)
$P -m simple_baselines.smoke runs/simple_baselines/smoke
# all 48 evaluations in sequence; finished ones are skipped, so the command can be repeated after an interruption
$P -m simple_baselines.run --smoke
# summaries and paired tests (no GPU needed)
$P -m simple_baselines.report runs/simple_baselines/export
```

Code is under `simple_baselines/`; logs, full predictions and metrics under
`runs/simple_baselines/`; the report writes `test_results.csv` and per-question grades
(`per_question/<model>/<task>/<method>.csv`) to the given output directory.
