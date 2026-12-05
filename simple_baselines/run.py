"""Run all 48 held-out evaluations one after another on one GPU; finished evaluations are skipped.

    python -m simple_baselines.run [--smoke]

With --smoke the development-only implementation checks (simple_baselines/smoke.py) run first and must pass.
Outputs go to runs/simple_baselines/<model>/<task>/<method>/, logs to runs/simple_baselines/logs/.
The run stops at the first failed evaluation; rerunning continues with the evaluations not yet finished
(an interrupted output directory is renamed to <method>.incomplete-<time> and the evaluation starts again).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path
from simple_baselines.protocol import config_name, jobs

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT/'runs/simple_baselines'


def jobdir(job):
    return STATE.joinpath(*job)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--smoke', action='store_true', help='run the development-only checks first')
    args = parser.parse_args()
    (STATE/'logs').mkdir(parents=True, exist_ok=True)
    if args.smoke:
        trial = STATE/f'smoke-{int(time.time())}'
        with (STATE/'smoke.log').open('a') as log:
            subprocess.run([sys.executable, '-u', '-m', 'simple_baselines.smoke', str(trial)], cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f'smoke checks passed: {trial}/passed.json', flush=True)
    for job in jobs():
        dest = jobdir(job)
        if (dest/'metrics.json').exists():
            continue
        name = '__'.join(job)
        if dest.exists():  # an interrupted evaluation is kept for inspection, never overwritten
            dest.rename(dest.with_name(dest.name+time.strftime('.incomplete-%Y%m%dT%H%M%S')))
        command =[sys.executable, '-u', '-m', 'simple_baselines.evaluate', '--config',
                   'grpo/configs/'+config_name(job[0], job[1])+'.json', '--method', job[2], '--output', str(dest)]
        print(f'running {name}', flush=True)
        with (STATE/'logs'/(name+'.log')).open('a') as log:
            code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        if code != 0:
            sys.exit(f'{name} failed with exit code {code}; see {STATE}/logs/{name}.log')
    print('all evaluations complete', flush=True)


if __name__ == '__main__':
    main()
