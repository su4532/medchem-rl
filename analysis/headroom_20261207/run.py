"""CPU-only headroom reference for the 10 validation campaigns at 10% allowance.

Matches the panel, split and allowance used by the SFT paired validation so the
numbers are directly comparable. No model or service access.

Reports, per campaign and in aggregate:
  * budget_upper_bound - every reachable elite measured, one per assay (not
    attainable in general; a ceiling, not a target)
  * clairvoyant_greedy - a feasible full-label policy routing to the nearest
    unmeasured elite; a lower bound on the true optimum
  * random / best_measured / best_measured_local - public-observation heuristics
"""
import json, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'rl_rtg_sweep_20261204/source'))
sys.path.insert(0, str(REPO / 'analysis/rtg_priority_20261205'))
from train import configured_rows, load_panel, read
from controls import POLICIES, bounds, episode

REPEATS = 8
SEED = 20261207


def main():
    rows, pools, splits = load_panel(REPO / 'rl_followup_20261206/panel')
    cfg = read(REPO / 'rl_followup_20261206/configs/10pct_standardized.json')
    active = configured_rows(rows, pools, dict(cfg, assay_budget_percent=10))
    out, per = {}, []
    for eid in splits['validation']:
        row, pool = active[eid], pools[eid]
        b = bounds(row, pool)
        rec = dict(b); rec.setdefault('environment_id', eid); rec['total_budget'] = row['total_budget']
        caches = {}
        for pol in POLICIES:
            vals = [episode(row, pool, SEED + i, pol, caches)['elite_recall_percent'] for i in range(REPEATS)]
            rec[pol] = statistics.mean(vals)
        per.append(rec)
        print(json.dumps(rec))
    keys = ['upper', 'greedy'] + POLICIES
    for k in keys:
        vals = [r[k] for r in per if k in r]
        if vals:
            out[k] = statistics.mean(vals)
    json.dump(dict(per_environment=per, mean=out, repeats=REPEATS, split='validation',
                   allowance_percent=10, panel='rl_followup_20261206/panel'),
              open(HERE / 'report.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
