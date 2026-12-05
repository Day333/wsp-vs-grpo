"""Implementation checks on four development questions, never held-out selection."""
import json
from pathlib import Path
from simple_baselines.evaluate import evaluate
from simple_baselines.protocol import MODELS, TASKS, config_name
from grpo.settings import load_config


def main(root):
    root.mkdir(parents=True, exist_ok=False)
    checks = []
    for model in MODELS:
        for task in TASKS:
            config = load_config('grpo/configs/'+config_name(model, task)+'.json')
            path = root / model / task
            result = evaluate(config, 'constrained', path, 'validation', 4)
            rows = [json.loads(x) for x in (path/'predictions.jsonl').read_text().splitlines()]
            assert len(rows) == 4
            assert all(r['completion_tokens'] <= config['evaluation']['max_new_tokens'] for r in rows)
            assert all(r['completion'].count('<answer>') == 1 and r['completion'].count('</answer>') == 1 for r in rows)
            if task in ('gsm8k', 'boolq', 'arc_challenge'):
                assert all(r['parsed'] for r in rows), (model, task)
            checks.append({'model': model, 'task': task, 'budget_and_structure_ok': True})
        for method in ('eos_minus1', 'eos_plus1', 'prompt'):
            config = load_config('grpo/configs/'+config_name(model, 'boolq')+'.json')
            evaluate(config, method, root/model/method, 'validation', 4)
    # Exact no-op equivalence with the existing implementation, same model and batch.
    import torch
    from transformers import AutoTokenizer
    from grpo.data import load_rows, split_training
    from grpo.evaluate import greedy_evaluate, load_eval_model
    config = load_config('grpo/configs/boolq.json')
    no_op = root/'control'
    evaluate(config, 'control', no_op, 'validation', 4)
    tok = AutoTokenizer.from_pretrained(config['model_path'], local_files_only=True, padding_side='left')
    model = load_eval_model(config['model_path'], config['model_path'], torch.bfloat16).to('cuda')
    allrows = load_rows(config['train_file'], config['expected_train_rows'], 'boolq')
    _, rows = split_training(allrows, config['validation_size'], config['split_seed'])
    greedy_evaluate(model, tok, rows[:4], batch_size=64, max_new_tokens=config['evaluation']['max_new_tokens'],
                    output_file=root/'reference.jsonl')
    a = [json.loads(x) for x in (no_op/'predictions.jsonl').read_text().splitlines()]
    b = [json.loads(x) for x in (root/'reference.jsonl').read_text().splitlines()]
    assert a == b, 'No-op evaluator differs from original pipeline'
    (root/'passed.json').write_text(json.dumps({'checks': checks, 'no_op_identical': True}, indent=2)+'\n')


if __name__ == '__main__':
    import sys
    main(Path(sys.argv[1]))
