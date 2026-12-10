"""Paired validation evaluation of an SFT/RL checkpoint against untrained Inkling.

Reuses the frozen sweep evaluator (same environment, renderer, budget accounting
and elite-recall scoring). Hidden labels stay evaluator-side; arms differ only
in policy weights and share rollout seeds per campaign.
"""
import argparse, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / 'rl_followup_20261206'
sys.path.insert(0, str(SOURCE))
import sweep

BASE = 'tinker://3cfff649-4160-5db0-92ee-799caea7374c:train:0/weights/initial'
BASE_SAMPLER = 'tinker://3cfff649-4160-5db0-92ee-799caea7374c:train:0/sampler_weights/policy-4ff4678b721cbaf0'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--selected', required=True, help='tinker state path of the trained policy')
    p.add_argument('--selected-sampler', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--config', default=str(SOURCE / 'configs/10pct_standardized.json'))
    p.add_argument('--split', default='validation')
    p.add_argument('--seeds', default='23261501,23261502,23261503,23261504,23261505')
    p.add_argument('--phase', default='sft_validation')
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(',')]
    policies = {'base': BASE, 'selected': a.selected}
    samplers = {BASE: BASE_SAMPLER, a.selected: a.selected_sampler}
    env = os.environ.copy()
    env['TINKER_API_KEY'] = (Path.home() / '.config/tinker/api-key').read_text().strip()
    ok = sweep.eval_job(out, Path(a.config), out / 'paired', policies, samplers, a.split, seeds, a.phase, env)
    sweep.save(out / 'monitor.json', dict(status='complete' if ok else 'failed', comparison='paired/comparison.json'))
    if not ok:
        raise SystemExit(1)
    print(json.dumps(sweep.read(out / 'paired/comparison.json')['change_pp'], indent=1))


if __name__ == '__main__':
    main()
