"""Build filtered self-imitation SFT data from saved TRAINING-campaign rollouts.

Selection (no hidden labels enter model inputs; we only choose WHICH of the
model's own past outputs to imitate):
  * campaign must be in the current 90-campaign train split
  * episode ended with budget_exhausted (no output-limit/protocol failures)
  * episode recall > mean recall of its 8-rollout group, and > 0
  * turn produced an accepted action (stop_reason == 'stop')
  * output length <= MAX_OUT tokens (teach concise, complete turns)
Turns from assays that recovered a new elite (and the branch turn before them)
are always kept; remaining turns are subsampled per episode.
"""
import argparse, glob, json, random, statistics as st
from collections import defaultdict
from pathlib import Path

RES = Path.home() / 'cluster-results/local/medchem-rl'
SOURCES = ['rtg-full-20261203/full/training',
           'rtg-sweep-20261204/screens/*/training',
           'rtg-followup-20261206/screens/*/training']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', default='rl_followup_20261206/panel/splits.json')
    ap.add_argument('--out', default=str(RES / 'sft-20261207/data'))
    ap.add_argument('--max-out', type=int, default=2048)
    ap.add_argument('--max-in', type=int, default=24000)
    ap.add_argument('--turns-per-episode', type=int, default=8)
    ap.add_argument('--val-campaigns', type=int, default=6, help='train campaigns held out for SFT loss only')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    splits = json.load(open(a.splits))
    train = set(splits['train'])
    forbidden = set(splits['validation']) | set(splits['test']) | set(splits.get('retired_original_test', []))
    assert not train & forbidden

    groups = defaultdict(list)
    for pattern in SOURCES:
        for g in glob.glob(str(RES / pattern / 'group-*')):
            for s in sorted(glob.glob(g + '/sample-*')):
                f = Path(s) / 'result.json'
                if f.exists():
                    groups[g].append((Path(s), json.load(open(f))))

    stats = defaultdict(int)
    kept = []
    for g, eps in groups.items():
        env = eps[0][1]['environment_id']
        if env not in train:
            stats['groups_not_train'] += 1
            continue
        mean = st.mean(r['elite_recall_percent'] for _, r in eps)
        for folder, r in eps:
            stats['episodes_seen'] += 1
            if r['termination'] != 'budget_exhausted' or r['elite_recall_percent'] <= max(mean, 0):
                continue
            stats['episodes_kept'] += 1
            turns = [json.load(open(t)) for t in sorted(folder.glob('turn-*.json'))]
            turns = [t for t in turns if 'action' in t and t['stop_reason'] == 'stop'
                     and len(t['output_ids']) <= a.max_out and len(t['input_ids']) <= a.max_in]
            hit = set()
            for i, t in enumerate(turns):
                if t.get('assay_committed') and (t.get('immediate_reward') or 0) > 0:
                    hit.update({i, i - 1})
            rest = [i for i in range(len(turns)) if i not in hit]
            rng.shuffle(rest)
            chosen = sorted(i for i in hit if i >= 0) + rest[:max(0, a.turns_per_episode - len(hit))]
            for i in chosen:
                t = turns[i]
                kept.append(dict(env=env, group=g, recall=r['elite_recall_percent'], group_mean=mean,
                                 elite_turn=i in hit, input_ids=t['input_ids'], output_ids=t['output_ids']))
    envs = sorted({k['env'] for k in kept})
    rng.shuffle(envs)
    held = set(envs[:a.val_campaigns])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (('train', [k for k in kept if k['env'] not in held]),
                       ('heldout', [k for k in kept if k['env'] in held])):
        with open(out / f'{name}.jsonl', 'w') as fh:
            for row in rows:
                fh.write(json.dumps(row) + '\n')
        stats[name + '_turns'] = len(rows)
        stats[name + '_tokens'] = sum(len(r['input_ids']) + len(r['output_ids']) for r in rows)
    stats['campaigns'] = len(envs)
    stats['elite_turns'] = sum(k['elite_turn'] for k in kept)
    json.dump(dict(stats=stats, args=vars(a), heldout_campaigns=sorted(held)), open(out / 'manifest.json', 'w'), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
