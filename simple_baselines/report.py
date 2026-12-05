"""Summaries and paired tests from saved predictions (no GPU needed).

    python -m simple_baselines.report OUTPUT
"""
import csv
import json
from pathlib import Path
from grpo.report import read_predictions, lenient_correct, mcnemar_p
from simple_baselines.protocol import MODELS, jobs, config_name
from simple_baselines.run import ROOT, jobdir


def verdicts(rows, task):
    return {'strict': {i: int(r['correct']) for i, r in rows.items()},
            'lenient': {i: int(lenient_correct(r, task)) for i, r in rows.items()},
            'parsed': {i: int(r['parsed']) for i, r in rows.items()}}


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for job in jobs():
        model, task, method = job
        path = jobdir(job)
        if not (path/'metrics.json').exists():
            continue
        current = read_predictions(path)
        v = verdicts(current, task)
        n = len(current)
        metrics = json.loads((path/'metrics.json').read_text())
        row = {'model': model, 'task': task, 'method': method, 'n': n,
               'strict_accuracy': sum(v['strict'].values())/n,
               'lenient_accuracy': sum(v['lenient'].values())/n,
               'parse_rate': sum(v['parsed'].values())/n,
               'generation_seconds': metrics['generation_seconds'],
               'mean_completion_tokens': sum(r['completion_tokens'] for r in current.values())/n,
               'truncation_rate': sum(r['truncated'] for r in current.values())/n,
               'reasoning_cap_rate': sum(r.get('reasoning_cap_reached', False) for r in current.values())/n}
        run_name = ('' if model == MODELS[0] else model+'-')+task+'-fp50'
        paths = {'base': ROOT/'runs/grpo'/config_name(model, task)/'test_eval/base',
                 'grpo': ROOT/'runs/grpo'/config_name(model, task)/'test_eval/final',
                 'wsp': ROOT/'runs/wsp'/run_name/'test_eval/final'}
        per_question = []
        refs = {}
        for name, reference in paths.items():
            refs[name] = read_predictions(reference)
            assert set(refs[name]) == set(current), (job, name)
            rv = verdicts(refs[name], task)
            for grading in ('strict', 'lenient'):
                gained = sum(v[grading][i] and not rv[grading][i] for i in current)
                lost = sum(rv[grading][i] and not v[grading][i] for i in current)
                row[f'vs_{name}_{grading}_gained'] = gained
                row[f'vs_{name}_{grading}_lost'] = lost
                row[f'vs_{name}_{grading}_mcnemar_p'] = mcnemar_p(gained, lost)
            parsed = [i for i in current if refs[name][i]['parsed']]
            row[f'{name}_parsed_n'] = len(parsed)
            row[f'on_{name}_parsed_strict_accuracy'] = sum(v['strict'][i] for i in parsed)/len(parsed)
            row[f'on_{name}_parsed_reference_accuracy'] = sum(rv['strict'][i] for i in parsed)/len(parsed)
        for i, rec in sorted(current.items()):
            r = {'example_id': i, 'gold': rec['answer'], 'strict': v['strict'][i],
                 'lenient': v['lenient'][i], 'parsed': v['parsed'][i]}
            for name in refs:
                r[name+'_strict'] = int(refs[name][i]['correct'])
                r[name+'_lenient'] = int(lenient_correct(refs[name][i], task))
                r[name+'_parsed'] = int(refs[name][i]['parsed'])
            per_question.append(r)
        dest = output/'per_question'/model/task
        dest.mkdir(parents=True, exist_ok=True)
        with (dest/(method+'.csv')).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=per_question[0].keys())
            writer.writeheader(); writer.writerows(per_question)
        rows.append(row)
    if rows:
        with (output/'test_results.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader(); writer.writerows(rows)
    (output/'status.json').write_text(json.dumps({'completed': len(rows), 'expected': 48}, indent=2)+'\n')
    print(f'{len(rows)}/48 evaluations exported to {output}', flush=True)


if __name__ == '__main__':
    import sys
    run(Path(sys.argv[1]))
