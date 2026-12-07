"""Merge SFT sources into one train/heldout split, held out by CAMPAIGN.

Sources: filtered self-imitation turns, oracle-exact-match rollouts (rejection),
and value-optimal best-of-n rollouts. All come from train-split campaigns only.
"""
import argparse, json, random
from pathlib import Path

RES = Path.home() / 'cluster-results/local/medchem-rl/sft-20261207'


def rows_from(path, tag, max_out):
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for line in open(p):
        r = json.loads(line)
        if not r.get('output_ids') or len(r['output_ids']) > max_out:
            continue
        out.append(dict(env=r['env'], source=tag, input_ids=r['input_ids'], output_ids=r['output_ids']))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-imitation', default=str(RES / 'data/train.jsonl'))
    ap.add_argument('--also-heldout', default=str(RES / 'data/heldout.jsonl'))
    ap.add_argument('--rejection', default=str(RES / 'rationalized/examples.jsonl'))
    ap.add_argument('--bestofn', default=str(RES / 'bestofn/examples.jsonl'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-out', type=int, default=2048)
    ap.add_argument('--val-campaigns', type=int, default=8)
    ap.add_argument('--drop-self-imitation', action='store_true')
    ap.add_argument('--seed', type=int, default=5)
    a = ap.parse_args()
    rows = []
    if not a.drop_self_imitation:
        rows += rows_from(a.self_imitation, 'self', a.max_out) + rows_from(a.also_heldout, 'self', a.max_out)
    rows += rows_from(a.rejection, 'oracle_exact', a.max_out)
    rows += rows_from(a.bestofn, 'bestofn', a.max_out)
    envs = sorted({r['env'] for r in rows})
    rng = random.Random(a.seed); rng.shuffle(envs)
    held = set(envs[:a.val_campaigns])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, sel in (('train', lambda r: r['env'] not in held), ('heldout', lambda r: r['env'] in held)):
        sub = [r for r in rows if sel(r)]
        rng.shuffle(sub)
        with open(out / f'{name}.jsonl', 'w') as fh:
            for r in sub:
                fh.write(json.dumps(r) + '\n')
        counts[name] = len(sub)
        counts[name + '_tokens'] = sum(len(r['input_ids']) + len(r['output_ids']) for r in sub)
    by = {}
    for r in rows:
        by[r['source']] = by.get(r['source'], 0) + 1
    json.dump(dict(counts=counts, by_source=by, campaigns=len(envs), heldout_campaigns=sorted(held),
                   args=vars(a)), open(out / 'manifest.json', 'w'), indent=1)
    print(json.dumps(dict(counts=counts, by_source=by, campaigns=len(envs)), indent=1))


if __name__ == '__main__':
    main()
