# Supplementary held-out evaluations

Three sets of evaluations on the official holdout sets, all with the evaluated task's configuration
(`grpo/configs/NAME.json`): the same prompt, greedy decoding, bf16, batch size 64, token limit and
grading as the main GRPO and WSP results. Nothing is trained and no agent is involved.

| Set | What is evaluated | Outputs |
| --- | --- | --- |
| Component ablation | Variants of the delivered non-empty WSP edits that keep only some of their components (`extra/variants.py`), on the edit's own task | `runs/extra/ablation/<run>/<variant>/` |
| Cross-task transfer | Every GRPO adapter and every non-empty WSP edit, on the three other tasks of the same base model | `runs/extra/transfer/<model>/<method>-<source task>/<task>/` |
| Shuffled order | Base, GRPO and non-empty WSP models on their own task, with the test questions shuffled (seed 20261128) before batching | `runs/extra/order/<model>/<task>/<method>/` |

Each output directory holds `predictions.jsonl` and `metrics.json` in the format of `grpo/evaluate.py`.

## Component variants

The operator wrote the variants; they are not agent deliverables. A variant applies a subset of the
components of a delivered recipe (`edits/final_edit.py` of the run), computed in the same way from the
base weights alone. `python extra/variants.py check` confirms that applying every component reproduces
each delivered edit tensor for tensor (result in `runs/extra/ablation/check.json`). A built variant
model is deleted after its evaluation; `edit_stats.json` keeps the changed-weight counts and the delta
SHA-256, and `extra/variants.py build` recreates it.

| Run | Components | Variants |
| --- | --- | --- |
| `boolq-fp50` (Qwen2.5) | `xml`: rows `<`, `</` ×1.15; `eos`: row `<\|im_end\|>` ×0.90 | `xml_only`, `eos_only` |
| `arc_challenge-fp50` (Qwen2.5) | `to`: row `To` ×0.8; `proj`: layer-23 `down_proj` projection | `to_only`, `proj_only` |
| `qwen3-0.6b-math-fp50` | `open`: row `<` ×0.80; `eos`: row `<\|im_end\|>` ×1.10 | `open_only`, `eos_only` |
| `qwen3-0.6b-boolq-fp50` | `eos`: row `<\|im_end\|>` ×0.5; `however`: four "however" rows ×0.85 | `eos_only`, `however_only` |
| `qwen3-0.6b-arc_challenge-fp50` | `close`: row `</` ×1.30; `period`: row `.` ×0.85; `letters`: rows `>A`–`>E` ×0.75 | `close_only`, `wo_close`, `wo_period`, `wo_letters` |
| `qwen3.5-0.8b-arc_challenge-fp50` | `eos`: row `<\|im_end\|>` ×0.9; `wait`: two Wait rows ×0.5; `qnorm`: six `q_norm`; `mlp`: layer-23 `down_proj` ×0.9 and period-direction step | `eos_only`, `wo_eos`, `wo_wait`, `wo_qnorm`, `wo_mlp` |

The Qwen3-0.6B GSM8K edit has a single component and has no variant.

## Running

    python -m extra.plan list        # every evaluation, its estimated duration and state
    bash extra/run_worker.sh         # run pending evaluations on this machine's GPU (several may run at once)

Workers claim evaluations with lock directories under `runs/extra/locks/` and record each finished or
failed evaluation in `runs/extra/ledger.jsonl`. A worker starts only evaluations whose estimated duration fits
into the rest of its time budget (`--seconds`, default 19800) and exits when none fits; running it again
continues with the pending evaluations.

    python -m extra.report OUTPUT_DIR  # CSV summaries: ablation.csv, transfer.csv, order.csv, per_question/

`extra/report.py` grades the saved predictions with the main grading code (strict, lenient, parse rate) and compares them per question with exact McNemar tests: ablation variants against the base model and the full edit, transferred models against the base model of the evaluated task, and shuffled-order evaluations against the same model in the original order and against each other.
