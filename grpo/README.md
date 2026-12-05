# GRPO with LoRA

One GRPO run per benchmark on its official training split, followed by an evaluation of the base model and the
trained model on the official held-out set. The base models are Qwen2.5-0.5B-Instruct (`configs/<task>.json`),
Qwen3-0.6B (`configs/qwen3-0.6b/<task>.json`), Qwen3.5-0.8B (`configs/qwen3.5-0.8b/<task>.json`), Qwen3.5-4B
(`configs/qwen3.5-4b/<task>.json`) and Gemma 3 270M IT (`configs/gemma-3-270m-it/<task>.json`) with identical
settings; on the Qwen3.5 models LoRA also covers the projections of the linear-attention layers (see
"Training settings").

## Code

```
grpo/
├── configs/<task>.json   all settings of one benchmark: model, data, LoRA, GRPO, evaluation (Qwen2.5-0.5B-Instruct)
├── configs/qwen3-0.6b/   the same configurations for Qwen3-0.6B (model path, non-thinking chat template)
├── configs/qwen3.5-0.8b/ the same configurations for Qwen3.5-0.8B (LoRA also on the linear-attention projections)
├── configs/qwen3.5-4b/   the same configurations for Qwen3.5-4B (as for Qwen3.5-0.8B)
├── configs/gemma-3-270m-it/ the same configurations for Gemma 3 270M IT (model path only)
├── pipeline.py           one benchmark end to end: base evaluation -> GRPO training -> evaluation of the trained model
├── train.py              GRPO training (TRL GRPOTrainer, LoRA, one GPU)
├── evaluate.py           greedy evaluation
├── tasks.py              prompts and graders, shared by the training reward and the evaluation
├── report.py             the three metrics (strict, lenient, parse rate) and paired McNemar tests
├── data.py               data loading and the development split
├── settings.py           configuration loading and checks
├── callbacks.py          development-set evaluation, time budget and logging during training
├── monitor.py            reward function (also records rollout statistics)
├── scripts/              entry points
└── tests/
```

## Environment

The experiments used PyTorch 2.13 (CUDA 13.0), Transformers 5.16.1, PEFT 0.21.3, TRL 1.18.0 and math-verify 0.9.0
(exact versions in `requirements*.txt`). Rollouts are sampled with `transformers.generate`; vLLM is not used.
Activate a working CUDA PyTorch environment and run, from the repository root:

```bash
GRPO_BASE_PYTHON=python3 bash grpo/scripts/setup_env.sh   # creates .venv-grpo on top of that environment
```

`model_path` in the configurations is relative to the repository root and defaults to `models/<model name>`;
download the models there (commands for all five models in the top-level `README.md`), for example
`huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/Qwen2.5-0.5B-Instruct`.
All commands run from the repository root on the GPU selected by `CUDA_VISIBLE_DEVICES`. A configuration name
is the path under `grpo/configs/` without `.json` (for example `math` or `qwen3-0.6b/math`); outputs go to
`runs/grpo/<configuration name>/`.

## Running

```bash
# the full pipeline for four benchmarks; rerunning the same command resumes from the last checkpoint
CUDA_VISIBLE_DEVICES=0 bash grpo/scripts/run.sh gsm8k math boolq arc_challenge
CUDA_VISIBLE_DEVICES=0 bash grpo/scripts/run.sh qwen3-0.6b/gsm8k qwen3-0.6b/math qwen3-0.6b/boolq qwen3-0.6b/arc_challenge

# summarize the three metrics: rewrites test_results.json of every benchmark and prints a table
source grpo/scripts/_runtime.sh && "$GRPO_PYTHON" -m grpo.report runs/grpo
source grpo/scripts/_runtime.sh && "$GRPO_PYTHON" -m grpo.report runs/grpo/qwen3-0.6b   # likewise for the other models

# evaluate any model or LoRA adapter with the same protocol (the configuration sets chat template and token limit)
CUDA_VISIBLE_DEVICES=0 bash grpo/scripts/evaluate.sh gsm8k <model or adapter directory> <output directory>

# unit tests (CPU)
bash grpo/scripts/check.sh
```

`GRPO_SECONDS` limits the wall time of one `run.sh` call; the pipeline then stops at a checkpoint and the same
command continues it.

## Training settings

| Benchmark | Learning rate | Answers per question G | Questions per step | Training questions | Steps (1 epoch) | Token limit | Held-out set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K | 2e-6 | 8 | 4 | 6,973 | 1,743 | 1,024 | test, 1,319 questions |
| MATH | 1e-5 | 8 | 4 | 7,000 | 1,750 | 1,536 | test, 5,000 questions |
| BoolQ | 5e-6 | 8 | 4 | 8,927 | 2,231 | 384 | validation, 3,270 questions |
| ARC-Challenge | 5e-6 | 4 | 8 | 919 | 114 | 512 | test, 1,172 questions |

Shared by all benchmarks:
- LoRA rank 16, alpha 32, on all attention and MLP projections (Gemma 3 270M IT: 3,796,992 trainable
  parameters). The Qwen3.5 models are hybrid: LoRA covers `q/k/v/o_proj` of the softmax-attention layers,
  `in_proj_qkv/in_proj_z/in_proj_b/in_proj_a/out_proj` of the linear-attention (Gated DeltaNet) layers and
  `gate/up/down_proj` of all layers. Qwen3.5-0.8B has 6 softmax-attention and 18 linear-attention layers
  (10,822,656 trainable parameters), Qwen3.5-4B has 8 and 24 (32,464,896 trainable parameters).
- 32 answers per step, `loss_type=dr_grpo`, `scale_rewards=none`, KL coefficient 0.02, sampling temperature 0.8.
- Cosine learning-rate schedule, gradient clipping 0.5, seed 42.
- Reward 2.0 for a correct final answer and 0 otherwise; an answer that reaches the token limit gets 0.
- The Qwen3 and Qwen3.5 configurations set `chat_template_kwargs: {"enable_thinking": false}`: rollouts,
  development evaluation and held-out evaluation use the non-thinking chat template, whose assistant turn starts
  with an empty `<think></think>`. Qwen2.5-0.5B-Instruct and Gemma 3 270M IT use their official chat templates
  unchanged.

The development set is a fixed-seed sample of 500 training questions (200 for ARC-Challenge); training uses the
rest. It is evaluated about every quarter epoch and only records learning curves. The held-out results use the
adapter of the last training step. A resumable checkpoint is saved every 50 steps.

## Evaluation protocol and metrics

- **Prompt**: zero-shot, one fixed system prompt per benchmark that asks for
  `<reasoning>...</reasoning><answer>...</answer>`.
- **Decoding**: greedy, one answer per question, batch size 64, token limits as above.
- **Strict grader** (`explicit-final-v2`, the training reward): extracts a unique, explicit final answer from the
  answer tags, a `####` line, `\boxed{}` or a concluding sentence ("The answer is ...", "Therefore ...") and
  compares it with the reference; MATH answers are compared with math-verify. An answer without an extractable
  final answer is wrong.
- **Lenient grader** (`lenient-last-v2`): keeps the strict verdict for parsed answers and grades an unparsed answer
  on the last answer it mentions (GSM8K: last number; BoolQ: last true/false/yes/no; ARC-Challenge: last option
  letter; MATH: last `\boxed{}` or LaTeX expression).
- **Parse rate**: share of answers from which the strict grader extracts a final answer.
- Exact McNemar p-values compare two models question by question.

In bf16, batch composition and left padding change the numerics, so part of the greedy outputs differ when the
batch size changes. Comparisons between models therefore use exactly this evaluation configuration on the full
held-out sets, with paired tests.

## Outputs (`runs/grpo/<configuration name>/`)

| File | Content |
| --- | --- |
| `status.json` | stage states and the start and end of each run segment |
| `test_eval/base/`, `test_eval/final/` | held-out metrics (`metrics.json`) and answers (`predictions.jsonl`) of the base and trained model |
| `test_results.json` | the three metrics before and after training, with paired tests |
| `train/run_config.json`, `train/data_split.json` | resolved configuration; data hashes and training / development question ids |
| `train/runtime*.json` | library versions, GPU, code hash (one per resumed segment) |
| `train/trainer_metrics.jsonl` | loss, KL, gradient norm, learning rate |
| `train/rollout_metrics.jsonl`, `train/rollout_samples.jsonl` | rollout reward, accuracy, truncation statistics and sampled answers |
| `train/validation_metrics.jsonl`, `train/validation/` | development learning curves and answers |
| `train/final/` | LoRA adapter of the last step (used for the held-out results) |
| `train/checkpoint-N/` | resumable state (model, optimizer, random states) |
| `logs/` | logs of each run segment |
