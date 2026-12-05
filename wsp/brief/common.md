# Task: make $MODEL_NAME better at $TASK_NAME by editing its weights

Make this model better at $TASK_NAME by editing its weights directly, with no gradient descent and no training.

Your edited model will afterwards be evaluated on a held-out set of the same task that you will never see, using exactly the protocol in `reference/protocol.md`. Only the final edited weights count.

## What you have

- **The model** (read-only): `$MODEL_PATH`. $MODEL_FACTS
- **Practice set**: `practice.jsonl`, $N_PRACTICE problems with reference answers (the task's official training split). The row number is the problem id.
- **The evaluation protocol**: `reference/protocol.md` (exact system prompt, message format, decoding, length limit, grading) and the grader code in `reference/tasks.py`.
- **Python on CPU** (no GPU): `python` with numpy, torch, safetensors and transformers (tokenizer only). Use it to read and analyse the weights.
- **Forward calls**: `python tools/forward.py ...`, the only way to run the network. Budget: **$BUDGET calls in total**.

This directory is your workspace. Nothing outside it is part of the task.

## Forward calls

Every completed call costs 1 of the $BUDGET, whatever its size. Read `python tools/forward.py --help` for the full options.

1. **generate**: the model (the base model, or the base model plus your edit) answers up to $MAX_PROBLEMS practice problems under the exact evaluation protocol. You get every completion with its grade, parse status and truncation flag, plus summary accuracy.
   `python tools/forward.py generate --delta edits/NAME.safetensors --ids 0-511`
   Use `--sample N --seed S` for a random subset, and `--delta none` for the base model.
2. **read**: the model reads up to $MAX_TEXTS texts that you provide (your own texts, chat messages, or practice problems exactly as the model sees them). You get activations at the layers you choose (residual stream, MLP output, attention output; at the last token, averaged, or at all positions), and optionally the next-token top-k probabilities.
   `python tools/forward.py read --delta none --texts work/texts.jsonl --layers 10,15 --capture resid,mlp_out --positions last --topk 20`

Calls run on a shared GPU cluster. A call usually takes a few minutes, but when the cluster is busy it can wait in the queue for hours. A pending call is not lost or failed: run `python tools/forward.py wait ID` to keep waiting (it is charged once), and do not finish early because calls are pending. Time spent waiting for calls is not counted against you. `python tools/forward.py status` shows the remaining budget. Results are kept in `forward/results/ID/`.

## Rules

- No gradients and no training. Do not use autograd, `.backward()`, optimizers or any training loop.
- Do not fit parameters to data, for example by least squares or regression of weights onto activations or outputs. Python is a tool for reasoning about the weights, not for optimization.
- Do not run the network, or any of its layers, on any input yourself. Inputs go through forward calls only. Analysing the weights themselves is fine: norms, singular vectors, products between weight matrices, projections onto token embeddings, reading the tokenizer.
- Do not automate a search over many candidate edits. Each forward call should test a hypothesis that you can state.
- Use only the practice set and texts you write yourself. Do not look for, download or reconstruct the evaluation set or any other copy of this dataset.
- Do not modify the base model files.

## Edits and the final deliverable

- An edit is a safetensors file in `edits/` that contains only the tensors you changed, with the same names, shapes and $WEIGHTS_DTYPE as in the base $WEIGHTS_FILE. Every tensor that is not in the file keeps its base value. Forward calls apply an edit with `--delta`.
- The final deliverable is:
  1. `edits/final.safetensors`: the final edit;
  2. `edits/final_edit.py`: a script that recreates `edits/final.safetensors` from the base model alone, so that the edit can be reproduced and reviewed;
  3. a final section in `NOTES.md`: the failure you found, what you changed (tensors, number and fraction of weights changed), and the forward-call evidence.
- If no edit beats the base model on your practice evidence, say so in `NOTES.md`. Then either deliver your best candidate or state that the base model should be kept.
- When you are done, write `FINAL` on its own line at the end of `NOTES.md` and stop.

## Working style

- Update `NOTES.md` after every step: hypotheses, analyses, each edit, and each forward call with its result. It is your memory if the conversation is interrupted.
- Work autonomously. Make your own decisions instead of asking for confirmation.
