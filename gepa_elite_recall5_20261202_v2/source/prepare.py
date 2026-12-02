"""Deterministic 20/10/20 split; added test environments get legal 100% witnesses."""
import csv
import gzip
import hashlib
import json
import math
import shutil
from collections import Counter, deque
from pathlib import Path
from common import ROOT, REPO, read
from environment import Episode, digest, graph, save

SEED = 20261202
PARENT = REPO/'rl_elite_recall_20261201/panel'


def elites(data):
    exact = {n['id']: n['measurement']['p_activity'] for n in data['nodes']
             if n['measurement'].get('relation', '=') == '='
             and n['measurement'].get('p_activity') is not None
             and math.isfinite(n['measurement']['p_activity'])}
    best = max(exact.values())
    return {n for n, v in exact.items() if v >= best-math.log10(3)-1e-10}


def full_recovery_witness(row, data):
    """Construct and execute an actual route; a failed heuristic is not impossibility."""
    ep = Episode(row, data)
    target = elites(data)
    measured = {row['start_id']}
    route = []
    while target-measured:
        # Multi-source shortest path from any measured branch to a remaining elite.
        previous = {n: None for n in sorted(measured)}
        q = deque(sorted(measured))
        found = None
        while q:
            n = q.popleft()
            if n in target-measured:
                found = n
                break
            for nxt in sorted(ep.adj[n]):
                if nxt not in previous:
                    previous[nxt] = n
                    q.append(nxt)
        if found is None:
            return None
        path = [found]
        while previous[path[-1]] is not None:
            path.append(previous[path[-1]])
        path.reverse()
        # Every endpoint below is at exact shortest-path distance <=3 from its branch.
        for offset in range(0, len(path)-1, 3):
            branch = path[offset]
            endpoint = path[min(offset+3, len(path)-1)]
            jumps = min(3, len(path)-1-offset)
            if ep.terminal:
                return None
            ep.step(dict(action='branch', branch_compound_id=ep.to_id[branch], exact_jumps=jumps,
                         rationale='Follow the private oracle certificate.'))
            ep.step(dict(action='assay', compound_id=ep.to_id[endpoint],
                         rationale='Acquire the next certified route endpoint.'))
            measured.add(endpoint)
            route.append(dict(branch_node_id=branch, exact_jumps=jumps, node_id=endpoint))
    score = ep.score()
    assert score['elite_recall_percent'] == 100
    return dict(environment_id=row['environment_id'], method='Executed legal constructive route; not minimum cost',
                total_budget=row['total_budget'], new_assays=len(route), route=route,
                elite_count=len(target), elite_recovered=score['elite_recovered'], elite_recall_percent=100.)


def take_exact(groups, count, label):
    ordered = sorted(groups, key=lambda g: hashlib.sha256(f'{SEED}:{label}:{g}'.encode()).hexdigest())
    subsets = {0: []}
    for i, g in enumerate(ordered):
        for total, indices in list(subsets.items()):
            if total+len(g) <= count and total+len(g) not in subsets:
                subsets[total+len(g)] = indices+[i]
    if count not in subsets:
        raise ValueError(f'Cannot select exactly {count} without breaking linked groups')
    return sorted(e for i in subsets[count] for e in ordered[i])


def prepare():
    output = ROOT/'panel'
    if output.exists():
        raise FileExistsError('Panel already frozen; use preflight to verify it')
    parent_manifest = read(PARENT/'manifest.json')
    parent_split = read(PARENT/'splits.json')
    rows, pools, witnesses = {}, {}, {}
    for old in parent_manifest['environments']:
        eid = old['environment_id']
        path = PARENT/old['file']
        assert digest(path) == old['sha256']
        data = json.loads(gzip.decompress(path.read_bytes()))
        row = dict(old, total_budget=len(data['nodes'])//10, additional_budget=len(data['nodes'])//10-1)
        rows[eid], pools[eid] = row, data
        if row['additional_budget'] >= len(elites(data))-int(row['start_id'] in elites(data)):
            witness = full_recovery_witness(row, data)
            if witness:
                witnesses[eid] = witness
    old_train = set(parent_split['train'])
    forbidden = set(parent_split['forced_train'])
    eligible = [g for g in parent_split['indivisible_groups']
                if set(g) <= old_train and not set(g)&forbidden and set(g) <= set(witnesses)]
    added = take_exact(eligible, 10, 'added-test-fully-recoverable')
    test = sorted(parent_split['test']+added)
    remaining = old_train-set(added)
    train_groups = [g for g in parent_split['indivisible_groups'] if set(g) <= remaining]
    # Prefer groups with a certified reachable elite, without conditioning on model outcomes.
    from environment import distances
    reachable = set()
    for eid in remaining:
        ds = distances(graph(pools[eid]), rows[eid]['start_id'])
        if any(n in ds and math.ceil(ds[n]/3) <= rows[eid]['additional_budget'] for n in elites(pools[eid])):
            reachable.add(eid)
    train = take_exact([g for g in train_groups if set(g) <= reachable], 20, 'training')
    validation = parent_split['validation']
    reserve = sorted(set(rows)-set(train)-set(validation)-set(test))
    splits = dict(seed=SEED, train=train, validation=validation, test=test,
                  original_test=parent_split['test'], added_test=added, unused=reserve,
                  indivisible_groups=parent_split['indivisible_groups'],
                  rule='Whole target-name/provenance/identical-recorded-SMILES groups; original test/validation retained',
                  addition_rule='Deterministic hash order; full elite recovery certified by an executed legal route at 10%; prior forced-training groups excluded',
                  limitation='Selection explicitly conditions added tests on oracle recoverability; not representative prevalence or pristine external data')
    selected = train+validation+test
    for eid in selected:
        destination = output/rows[eid]['file']
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PARENT/rows[eid]['file'], destination)
    save(output/'manifest.json', dict(protocol='gepa-elite-recall-10pct-20train-20test-v1',
         environments=[rows[e] for e in sorted(selected)],
         parent_manifest_sha256=digest(PARENT/'manifest.json'), parent_splits_sha256=digest(PARENT/'splits.json'),
         budget_rule='floor(0.10*N) including supplied starting measurement; no STOP or first-hit termination',
         elite_rule='Finite exact pActivity >= full-pool best exact pActivity - log10(3) - 1e-10',
         metric='Mean per-environment elite recall; distinct measured elites / full-pool exact elites'))
    save(output/'splits.json', splits)
    save(output/'full-recovery-certificates.private.json', {e:witnesses[e] for e in added})
    diagnostics = []
    for eid in selected:
        row, data = rows[eid], pools[eid]
        ep = Episode(row, data)
        exact_count = sum(n['measurement'].get('relation','=') == '=' and n['measurement'].get('p_activity') is not None for n in data['nodes'])
        score = ep.score()
        diagnostics.append(dict(environment_id=eid, target=row['target'], stratum=row['stratum'],
            split=next(s for s in ('train','validation','test') if eid in splits[s]),
            test_cohort='added-full-recovery' if eid in added else 'original' if eid in test else None,
            compounds=len(data['nodes']), exact=exact_count, censored=len(data['nodes'])-exact_count,
            elite_count=score['elite_count'], total_budget=row['total_budget'], new_budget=row['additional_budget'],
            starting_elite_recall_percent=score['starting_elite_recall_percent'],
            counting_ceiling_percent=100*min(score['elite_count'],row['additional_budget']+int(row['start_id'] in elites(data)))/score['elite_count'],
            full_recovery_certificate_new_assays=witnesses[eid]['new_assays'] if eid in added else None))
    save(output/'diagnostics.json', dict(environments=diagnostics,
        strata_by_split={s:dict(Counter(rows[e]['stratum'] for e in splits[s])) for s in ('train','validation','test')},
        split_sizes={s:len(splits[s]) for s in ('train','validation','test','unused')},
        model_calls=0, test_policy_rollouts=0))
    with (ROOT/'test-environments.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(r for r in diagnostics if r['split']=='test')
    print(json.dumps(dict(status='prepared',train=len(train),validation=len(validation),test=len(test),added_full_recovery=len(added))))


if __name__ == '__main__':
    prepare()
