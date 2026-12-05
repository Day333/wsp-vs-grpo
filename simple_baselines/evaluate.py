"""Fixed generation interventions; original grpo.tasks grader and model loader.

Constrained decoding uses two stages. Stage 1 has an inserted reasoning opener,
then free generation until EOS, a closing reasoning tag, an opening answer tag,
or its cap. Stage 2 receives that reasoning followed by a fixed answer opener.
It generates a task-constrained payload, followed by an inserted closing tag.
All sampled tokens (including discarded stop strings and sampled EOS) and all
inserted scaffold tokens count towards the original per-question token budget.
The reported truncation flag refers to exhaustion of the answer-stage cap.
No answer extraction from reasoning, gold-dependent prefix, or retry is used.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grpo.data import load_rows, split_training
from grpo.evaluate import describe_completion, eos_token_ids, load_eval_model, summarize
from grpo.settings import load_config
from grpo.tasks import GRADING_PROTOCOL
from simple_baselines.protocol import ANSWER_RESERVE, METHODS, strengthened_prompt


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def make_processors(tokenizer, task, eos_ids):
    import regex
    import torch
    from transformers import LogitsProcessor, StoppingCriteria

    class Bias(LogitsProcessor):
        def __init__(self, value):
            self.value = value

        def __call__(self, input_ids, scores):
            scores[:, sorted(eos_ids)] += self.value
            return scores

    class ReasoningStop(StoppingCriteria):
        def __init__(self, start):
            self.start = start

        def __call__(self, input_ids, scores, **kwargs):
            # Each stop string is short; the final 24 generated tokens suffice.
            out = []
            for row in input_ids:
                s = tokenizer.decode(row[max(self.start, row.shape[0] - 24):], skip_special_tokens=True)
                out.append('</reasoning>' in s or '<answer>' in s)
            return torch.tensor(out, device=input_ids.device, dtype=torch.bool)

    class Payload(LogitsProcessor):
        def __init__(self, start, choices, table):
            self.start, self.choices, self.table = start, choices, table
            self.cache = {}

        def __call__(self, input_ids, scores):
            if task == 'math':
                if not hasattr(self, 'math_allowed'):
                    self.math_allowed = torch.tensor(self.table, device=scores.device)
                result = torch.full_like(scores, -float('inf'))
                result[:, self.math_allowed] = scores[:, self.math_allowed]
                for i, row in enumerate(input_ids):
                    seq = row[self.start:].tolist()
                    if any(t in eos_ids for t in seq):
                        result[i, :] = -float('inf')
                        result[i, sorted(eos_ids)] = scores[i, sorted(eos_ids)]
                    elif tokenizer.decode(seq, skip_special_tokens=True).strip():
                        result[i, sorted(eos_ids)] = scores[i, sorted(eos_ids)]
                return result
            mask = torch.full_like(scores, -float('inf'))
            for i, row in enumerate(input_ids):
                seq = tuple(row[self.start:].tolist())
                key = (i, seq)
                if key not in self.cache:
                    # Stop/pad ids after a finished sequence remain valid for batching.
                    if any(x in eos_ids for x in seq):
                        allowed = sorted(eos_ids)
                    elif task in ('boolq', 'arc_challenge'):
                        allowed = sorted({c[len(seq)] for c in self.choices[i]
                                          if len(c) > len(seq) and c[:len(seq)] == seq})
                    else:
                        text = tokenizer.decode(seq, skip_special_tokens=True)
                        allowed = []
                        if task == 'gsm8k':
                            for tok, fragment in self.table:
                                candidate = text + fragment
                                match = regex.fullmatch(
                                    r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:/[+-]?[0-9]+)?',
                                    candidate, partial=True)
                                if len(candidate) <= 64 and match is not None and (not match.partial or len(candidate) < 64):
                                    allowed.append(tok)
                            if re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:/[+-]?[0-9]+)?', text):
                                allowed += sorted(eos_ids)
                        else:
                            # MATH: arbitrary text/LaTeX payload, no XML markup,
                            # alternate answer delimiters, or special tokens.
                            allowed = self.table
                            if text.strip():
                                allowed = allowed + sorted(eos_ids)
                    if not allowed:
                        raise RuntimeError('No valid answer continuation; no fabricated fallback answer')
                    self.cache[key] = torch.tensor(allowed, device=scores.device)
                ids = self.cache[key]
                mask[i, ids] = scores[i, ids]
            return mask

    return Bias, ReasoningStop, Payload


def evaluate(config, method, output, split='test', limit=None):
    import torch
    from transformers import AutoTokenizer, GenerationConfig, LogitsProcessorList, StoppingCriteriaList
    if not torch.cuda.is_available():
        raise RuntimeError('Run inside a GPU allocation')
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    task = config['task']
    if split == 'validation':
        allrows = load_rows(config['train_file'], config['expected_train_rows'], task)
        _, rows = split_training(allrows, config['validation_size'], config['split_seed'])
    else:
        rows = load_rows(config['test_file'], config['expected_test_rows'], task)
    if limit is not None:
        rows = rows[:limit]
    tokenizer = AutoTokenizer.from_pretrained(config['model_path'], local_files_only=True, padding_side='left')
    model = load_eval_model(config['model_path'], config['model_path'], torch.bfloat16).to('cuda').eval()
    eos = eos_token_ids(model, tokenizer)
    Bias, ReasoningStop, Payload = make_processors(tokenizer, task, eos)
    maximum = config['evaluation']['max_new_tokens']
    batch_size = config['evaluation']['batch_size']
    template_kwargs = config.get('chat_template_kwargs') or {}
    numeric_table, math_table = [], []
    if method == 'constrained' and task in ('gsm8k', 'math'):
        for token_id in range(len(tokenizer)):
            if token_id in tokenizer.all_special_ids:
                continue
            s = tokenizer.decode([token_id], skip_special_tokens=False)
            if s and all(c in '+-0123456789./' for c in s):
                numeric_table.append((token_id, s))
            if s and not any(c in s for c in '<>#') and '\\boxed' not in s and '\\fbox' not in s:
                math_table.append(token_id)
    records = []
    started = time.monotonic()

    def generate(texts, cap, processors=None, stop=None):
        inputs = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
        start = inputs['input_ids'].shape[1]
        gen = GenerationConfig(do_sample=False, max_new_tokens=cap, use_cache=True,
            eos_token_id=sorted(eos), pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id)
        with torch.inference_mode():
            out = model.generate(**inputs, generation_config=gen,
                logits_processor=LogitsProcessorList(processors(start) if processors else []),
                stopping_criteria=StoppingCriteriaList(stop(start) if stop else []))[:, start:]
        result = []
        for generated in out:
            ids = generated.tolist()
            end = next((j+1 for j, tok in enumerate(ids) if tok in eos), len(ids))
            result.append(ids[:end])
        return result

    path = output / 'predictions.jsonl'
    with path.open('x', encoding='utf-8') as handle:
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset+batch_size]
            texts = []
            for row in batch:
                prompt = [dict(m) for m in row['prompt']]
                if method == 'prompt':
                    prompt[0]['content'] = strengthened_prompt(prompt[0]['content'], task)
                texts.append(tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, **template_kwargs))
            diagnostics = [{} for _ in batch]
            if method != 'constrained':
                proc = (lambda start: [Bias(-1.0 if method == 'eos_minus1' else 1.0)]) if method.startswith('eos_') else None
                output_ids = generate(texts, maximum, processors=proc)
                completions = [tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
                used = [len(ids) for ids in output_ids]
            else:
                opening, bridge, closing = '<reasoning>\n', '\n</reasoning>\n<answer>\n', '\n</answer>'
                overhead = sum(len(tokenizer.encode(s, add_special_tokens=False)) for s in (opening, bridge, closing)) + 1
                reason_cap = maximum - overhead - ANSWER_RESERVE[task]
                reasoning_ids = generate([t+opening for t in texts], reason_cap,
                    stop=lambda start: [ReasoningStop(start)])
                # Per-example stopping may be padded to the longest sequence by generate.
                reason_raw, reason_text, reason_used = [], [], []
                for ids in reasoning_ids:
                    raw = tokenizer.decode(ids, skip_special_tokens=True)
                    markers = [raw.find(s) for s in ('</reasoning>', '<answer>') if s in raw]
                    clean = raw[:min(markers)] if markers else raw
                    reason_raw.append(raw)
                    reason_text.append(clean)
                    reason_used.append(len(ids))
                # Use the batch maximum so every question stays within the budget.
                answer_cap = maximum - overhead - max(reason_used)
                choices = []
                for row in batch:
                    labels = ('true', 'false') if task == 'boolq' else re.findall(r'^([A-E])\. ', row['question'].split('\n\nOptions:\n')[-1], re.M)
                    choices.append([tuple(tokenizer.encode(x, add_special_tokens=False))+(sorted(eos)[0],) for x in labels])
                answer_ids = generate([t+opening+r+bridge for t, r in zip(texts, reason_text)], answer_cap,
                    processors=lambda start: [Payload(start, choices, numeric_table if task == 'gsm8k' else math_table)])
                output_ids = answer_ids
                completions = [opening+r+bridge+tokenizer.decode(a, skip_special_tokens=True)+closing
                               for r, a in zip(reason_text, answer_ids)]
                used = [overhead+len(r)+len(a) for r, a in zip(reasoning_ids, answer_ids)]
                for i, (r, a) in enumerate(zip(reasoning_ids, answer_ids)):
                    diagnostics[i] = {'reasoning_raw': reason_raw[i], 'reasoning_tokens_sampled': len(r),
                        'reasoning_cap': reason_cap, 'reasoning_cap_reached': len(r) == reason_cap and r[-1] not in eos,
                        'answer_tokens_sampled': len(a), 'scaffold_tokens_charged': overhead,
                        'answer_cap': answer_cap, 'answer_cap_reached': a[-1] not in eos}
            for i, row in enumerate(batch):
                assert used[i] <= maximum
                record = {'example_id': row['example_id'], 'answer': row['answer'], 'completion': completions[i]}
                record.update(describe_completion(completions[i], output_ids[i], row['answer'], tokenizer, eos, task))
                record['completion_tokens'] = used[i]
                record.update(diagnostics[i])
                records.append(record)
                handle.write(json.dumps(record, ensure_ascii=False)+'\n')
            handle.flush()
            print(f'{method} {task}: {len(records)}/{len(rows)}', flush=True)
    report = {'method': method, 'task': task, 'config': config, 'source_split': split,
        'n': len(rows), 'decoding': 'greedy', 'dtype': 'bf16', 'generation_seconds': time.monotonic()-started,
        'grading_protocol': GRADING_PROTOCOL, 'metrics': summarize(records),
        'eos_ids': sorted(eos), 'max_new_tokens': maximum,
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save_json(output/'metrics.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--method', required=True, choices=METHODS)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--split', choices=('validation', 'test'), default='test')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    evaluate(load_config(args.config), args.method, args.output, args.split, args.limit)
