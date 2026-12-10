"""Freeze a portable potency-only panel and leakage-aware 100/10/10 split.

Usage: python source/prepare.py --source-panel PATH
No model calls. Uses the existing 120-view gap95 panel, including its 20 random
controls. Shared provenance, target names, or identical recorded SMILES link
campaigns into indivisible split groups. This is not a scaffold-disjoint split.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import gzip
import json
import math
from pathlib import Path

from environment import Episode, digest, distances, save

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


def split_groups(rows, data, forced_train, seed):
    parent = {r['environment_id']: r['environment_id'] for r in rows}
    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]; n = parent[n]
        return n
    owners = {}
    for row in rows:
        eid = row['environment_id']
        keys = [('provenance', row['provenance_group']), ('target', row['target'].strip().casefold())]
        keys += [('smiles', n['smiles']) for n in data[eid]['nodes']]
        for key in keys:
            if not key[1]: continue
            if key in owners: parent[find(eid)] = find(owners[key])
            else: owners[key] = eid
    groups = defaultdict(list)
    for eid in sorted(parent): groups[find(eid)].append(eid)
    ordered = sorted(groups.values(), key=lambda g: hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
    available = [g for g in ordered if not set(g) & set(forced_train)]
    def take(count):
        # Deterministic subset-sum: exact split sizes without breaking leakage groups.
        subsets = {0: []}
        for i, group in enumerate(available):
            for total, indices in list(subsets.items()):
                n = total + len(group)
                if n <= count and n not in subsets: subsets[n] = indices + [i]
        if count not in subsets: raise ValueError('Cannot allocate split without breaking leakage groups')
        chosen = set(subsets[count]); ids = sorted(e for i in chosen for e in available[i])
        available[:] = [g for i, g in enumerate(available) if i not in chosen]
        return ids
    validation = take(10); test = take(10)
    train = sorted(set(parent)-set(validation)-set(test))
    return dict(train=train, validation=validation, test=test), sorted(groups.values())


def prepare(source, output=ROOT/'panel'):
    if output.exists(): raise FileExistsError('Use a fresh panel destination')
    manifest = json.loads((source/'manifest.private.json').read_text())
    originals = manifest['environments']
    if len(originals) != 120: raise ValueError('Expected frozen 120-view gap95 panel')
    rows, pools, diagnostics = [], {}, []
    fields = ['p_activity', 'relation', 'p_activity_lower', 'p_activity_upper',
              'p_activity_lower_strict', 'p_activity_upper_strict']
    for eid, source_row in sorted(originals.items()):
        path = source/'environments'/f'{eid}.json'
        if digest(path) != source_row['sha256']: raise ValueError(f'Input hash mismatch: {eid}')
        original = json.loads(path.read_text())
        data = dict(environment_id=eid,
            nodes=[dict(id=n['id'], smiles=n['smiles'], measurement={k: n['measurement'].get(k) for k in fields})
                   for n in original['nodes']],
            edges=[dict(source=e['source'], target=e['target']) for e in original['edges']])
        total = len(data['nodes'])//20
        row = {k: source_row[k] for k in ['environment_id', 'provenance_group', 'target', 'start_id', 'id_key', 'stratum']}
        row.update(public_context={k: source_row['public_context'][k] for k in ['program_goal', 'assay_description']
                                   if k in source_row['public_context']},
                   total_budget=total, additional_budget=total-1, file=f'environments/{eid}.json.gz',
                   original_sha256=source_row['sha256'])
        ep = Episode(row, data); score = ep.score()
        ds = distances(ep.adj, row['start_id'])
        exact = {n['id']: n['measurement']['p_activity'] for n in data['nodes']
                 if n['measurement'].get('relation', '=') == '=' and n['measurement'].get('p_activity') is not None}
        elites = {n for n, v in exact.items() if v >= max(exact.values())-math.log10(3)-1e-10}
        costs = [math.ceil(ds[n]/3) for n in elites if n in ds]
        diagnostics.append(dict(environment_id=eid, nodes=len(ep.nodes), elite_count=len(elites),
            total_budget=total, additional_budget=total-1,
            min_new_assays_to_elite=min(costs) if costs else None,
            any_elite_reachable_within_budget=bool(costs and min(costs) <= total-1),
            recall_upper_bound_percent=100*min(len(elites), total-1+int(row['start_id'] in elites))/len(elites),
            upper_bound_note='Counting bound only; not an optimal graph route certificate',
            starting_elite_recall_percent=score['starting_elite_recall_percent']))
        rows.append(row); pools[eid] = data
    prior = json.loads((REPO/'rl_elite/panel/manifest.json').read_text())['environments']
    forced = {r['environment_id'] for r in prior} & set(pools)
    # Also protect prior groups even when their old view is not in this roster.
    prior_targets = {r['target'].strip().casefold() for r in prior}
    prior_groups = {r['provenance_group'] for r in prior}
    forced |= {r['environment_id'] for r in rows if r['provenance_group'] in prior_groups
               or r['target'].strip().casefold() in prior_targets}
    splits, groups = split_groups(rows, pools, forced, 20261201)
    if [len(splits[s]) for s in ['train', 'validation', 'test']] != [100, 10, 10]:
        raise ValueError('Unexpected split sizes')
    for row in rows:
        path = output/row['file']; path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(pools[row['environment_id']], separators=(',', ':'), allow_nan=False).encode()
        path.write_bytes(gzip.compress(payload, mtime=0))
        row['sha256'] = digest(output/row['file'])
    save(output/'manifest.json', dict(protocol='elite-recall-multicampaign-v1', environments=rows,
        source_manifest_sha256=digest(source/'manifest.private.json'), source_snapshot='workspace-20261201',
        selection='All 120 frozen views: 100 gap95-selected plus 20 random controls; no model outcomes used.',
        budget_rule='floor(0.05*N) total including supplied start; no STOP or first-hit termination',
        reward='new distinct exact elites / full-pool exact elite count',
        source_normalization='Only IDs, recorded SMILES, primary measurement fields, and edge endpoints retained. No secondary endpoints.',
        split_limitation='Held out from this training; previously benchmarked by team. Not pristine external data; no scaffold-disjoint claim.'))
    save(output/'splits.json', dict(seed=20261201, **splits, indivisible_groups=groups,
        forced_train=sorted(forced), rule='Group by provenance, target name, or shared identical recorded SMILES; no group crosses splits.'))
    save(output/'diagnostics.json', dict(environments=diagnostics,
        strata_by_split={s: dict(Counter(r['stratum'] for r in rows if r['environment_id'] in ids)) for s, ids in splits.items()},
        unreachable=[r['environment_id'] for r in diagnostics if not r['any_elite_reachable_within_budget']],
        caveat='Reachability of one elite certified by shortest path; upper bound on recall ignores route constraints.'))
    print(json.dumps(dict(split_sizes={k: len(v) for k,v in splits.items()}, output=str(output))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-panel', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'panel')
    args = parser.parse_args(); prepare(args.source_panel, args.output)
