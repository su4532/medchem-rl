"""Continue elite-recall RL from an arbitrary (e.g. SFT) checkpoint.

Reuses the frozen sweep worker unchanged: it reads the starting policy from
`progress.json` / `sampler-paths.json` in the run directory, so pointing those
at an SFT state is all that is needed. Training campaigns, reward, credit
assignment and validation protocol stay exactly as configured.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SWEEP = REPO / 'rl_followup_20261206'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--state', required=True, help='tinker state path to start RL from')
    p.add_argument('--sampler', required=True, help='matching sampler weights path')
    p.add_argument('--out', required=True)
    p.add_argument('--config', default=str(SWEEP / 'configs/10pct_standardized.json'))
    a = p.parse_args()
    run = Path(a.out); run.mkdir(parents=True, exist_ok=True)
    progress = run / 'progress.json'
    if progress.exists():
        print('resuming existing run', json.load(open(progress))['checkpoint'])
    else:
        json.dump(dict(checkpoint=a.state, initial_checkpoint=a.state, completed_groups=0, updates=0,
                       zero_signal_groups=0, last_validated_group=-1, status='running'), open(progress, 'w'), indent=1)
        json.dump({a.state: a.sampler}, open(run / 'sampler-paths.json', 'w'), indent=1)
    env = os.environ.copy()
    env['TINKER_API_KEY'] = (Path.home() / '.config/tinker/api-key').read_text().strip()
    cmd = [sys.executable, str(SWEEP / 'sweep.py'), '--worker', '--config', a.config, '--output', str(run)]
    print(' '.join(cmd))
    raise SystemExit(subprocess.call(cmd, env=env, cwd=str(SWEEP)))


if __name__ == '__main__':
    main()
