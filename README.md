![GRPO vs WSP](assets/banner.jpg)

# Can Weight-Space Programming Replace GRPO for LLM Post-Training?

[Paper (arXiv)](https://arxiv.org/abs/2612.25872) · [Project page](https://day333.github.io/wsp-vs-grpo/)

Code for the paper. We compare two ways of post-training a small language model on a reasoning benchmark:

- **GRPO**: reinforcement learning with LoRA adapters on the benchmark's official training split, rewarded by a
  strict answer grader.
- **WSP** (weight-space programming): an LLM agent (Codex CLI with `gpt-6-astra`) reads the weights, runs the model
  through 50 forward calls on the same training split, and writes an edit to the weights directly, without
  gradients.

Both start from the same base model (Qwen2.5-0.5B-Instruct, Qwen3-0.6B, Qwen3.5-0.8B, Qwen3.5-4B or Gemma 3 270M
IT; the Qwen3 and Qwen3.5 models in non-thinking mode) and are evaluated on the full official held-out sets of
GSM8K, MATH, BoolQ and ARC-Challenge with one prompt, greedy decoding and one grader. The format-content split
(FCS) grades every answer twice, with a strict grader that requires an explicit final answer and a lenient grader
that falls back to the last answer the response mentions, and splits each strict-accuracy gain exactly into answers
recovered from unparsed outputs and a change in lenient accuracy:

    S(θ) - S(θ0) = [L(θ) - L(θ0)] + [U(θ0) - U(θ)],

where S and L are strict and lenient accuracy and U is the share of answers that are correct but unparsed.

## Repository layout

```
├── grpo/              GRPO training, evaluation protocol, graders and paired tests         (grpo/README.md)
├── wsp/               WSP runs: task briefs, forward-call worker, sandbox, operator tool    (wsp/README.md)
├── extra/             component ablations, cross-task transfer, shuffled-order evaluation   (extra/README.md)
├── simple_baselines/  inference-only baselines: EOS bias, stricter prompt, constrained decoding (simple_baselines/README.md)
├── analysis/          fcs.py: format-content split and parsed-subset tests from the saved predictions
└── scripts/           download_datasets.py
```

`datasets/`, `models/` and `runs/` are created locally and are not part of the repository. All outputs go to
`runs/` (`runs/grpo/`, `runs/wsp/`, `runs/extra/`, `runs/simple_baselines/`).

## Setup

Python 3.11 or newer and a CUDA build of PyTorch (the paper used PyTorch 2.13 with CUDA 13.0). From the repository
root:

```bash
GRPO_BASE_PYTHON=python3 bash grpo/scripts/setup_env.sh     # .venv-grpo with the pinned packages
.venv-grpo/bin/python scripts/download_datasets.py           # official splits -> datasets/
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/Qwen2.5-0.5B-Instruct
huggingface-cli download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
huggingface-cli download Qwen/Qwen3.5-0.8B --local-dir models/Qwen3.5-0.8B
huggingface-cli download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir models/Qwen3.5-4B
huggingface-cli download google/gemma-3-270m-it --revision ac82b4e820549b854eebf28ce6dedaf9fdfa17b3 --local-dir models/gemma-3-270m-it
```

Gemma 3 is a gated model: accept its license on Hugging Face and log in (`huggingface-cli login`) before the
download. The download script takes the datasets at the Hugging Face revisions used in the paper (GSM8K and MATH
test splits, the BoolQ validation split and the ARC-Challenge test split are the held-out sets). The resulting
`datasets/` folder, with the JSON-lines files, the source files and their download manifests, is also on
[Google Drive](https://drive.google.com/drive/folders/1gdbdnW5goRosuSXkaF_amEVfRZRKArz5); placed at `datasets/`, it
replaces the download script.

## Running

All commands run from the repository root on the GPU selected by `CUDA_VISIBLE_DEVICES`. A configuration name is
the path under `grpo/configs/` without `.json`: `<task>` for Qwen2.5-0.5B-Instruct and `<model>/<task>` for the
other models (`qwen3-0.6b`, `qwen3.5-0.8b`, `qwen3.5-4b`, `gemma-3-270m-it`), with task `gsm8k`, `math`, `boolq`
or `arc_challenge`.

**GRPO** (base-model evaluation, one epoch of training, evaluation of the trained adapter; rerunning resumes):

```bash
CUDA_VISIBLE_DEVICES=0 bash grpo/scripts/run.sh gsm8k math boolq arc_challenge                 # Qwen2.5-0.5B-Instruct
CUDA_VISIBLE_DEVICES=0 bash grpo/scripts/run.sh qwen3.5-4b/gsm8k gemma-3-270m-it/gsm8k         # other models
```

**WSP** needs a logged-in standalone Codex installation, tmux and bubblewrap; `wsp/README.md` gives the full
procedure, the operator protocol and repeated sessions. In short:

```bash
P=.venv-grpo/bin/python
$P wsp/manage.py new gsm8k --budget 50                    # run gsm8k-fp50; qwen3-0.6b/gsm8k gives qwen3-0.6b-gsm8k-fp50
CUDA_VISIBLE_DEVICES=0 $P wsp/worker.py --run gsm8k-fp50 > runs/wsp/gsm8k-fp50/worker.log 2>&1 &
$P wsp/manage.py start gsm8k-fp50
$P wsp/manage.py send gsm8k-fp50 "Read BRIEF.md in this directory and carry out the task it describes. Work autonomously and keep NOTES.md updated after every step." --reason "start of the session"
# ... after delivery: audit, finalize, replay, held-out evaluation and report (wsp/README.md)
```

Every model is evaluated with `grpo/scripts/evaluate.sh <configuration> <model or adapter> <output>`, which applies
the configuration's chat template and token limit, greedy decoding and batch size 64.

**Supplementary evaluations** (`extra/README.md`) and **simple baselines** (`simple_baselines/README.md`) run on
one GPU each:

```bash
bash extra/run_worker.sh
.venv-grpo/bin/python -m simple_baselines.run --smoke
```

## Analysis

Once the GRPO runs and the held-out evaluations of the WSP runs exist under `runs/`, the format-content split is
computed from the saved predictions without a GPU:

```bash
.venv-grpo/bin/python analysis/fcs.py                      # strict gain = lenient gain + recovered answers, parsed-subset change, CIs, p-values (first sessions, including those named -r1)
.venv-grpo/bin/python analysis/fcs.py --suffix=-r2         # the same for repeated WSP sessions (run names ending in -r2)
.venv-grpo/bin/python -m grpo.report runs/grpo             # strict, lenient and parse rate of the Qwen2.5 GRPO runs, with McNemar tests
.venv-grpo/bin/python -m grpo.report runs/grpo/qwen3.5-4b  # likewise for each other model
```

## Citation

```bibtex
@misc{ding2026wsp,
  title         = {Can Weight-Space Programming Replace GRPO for LLM Post-Training?},
  author        = {Ding, Kuiye and Huang, Zhen and Chen, Han and
                   Zhang, Ying and Qin, Lu and Wang, Hanchen},
  year          = {2026},
  eprint        = {2612.25872},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.25872}
}
```

## License

MIT (see `LICENSE`). The benchmarks and base models keep their own licenses.
