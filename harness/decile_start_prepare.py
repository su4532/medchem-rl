"""Prepare starts sampled from each environment's weakest measured decile.

First require an exact measurement strictly below 100 uM, then define the
weakest decile in that eligible population. This is a new, immutable data
selection policy over the unchanged v5 engine; no model inference is launched.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

from benchmark import digest, save
from cost005_tool_benchmark import check, prepare
from cost005_tool_protocol import CleanContextEpisode, public_input
from hit_start_prepare import validate_episode

HERE = Path(__file__).resolve().parent
PARENT = HERE / 'cost005-numeric-20261116/manifest.private.json'
POLICY = 'weakest-exact-decile-below-100uM-v1'
SEED = 20261116
MAX_UM = 100.0
EGFR = 'bindingdb_patents_058ef0d11afaca9f__65dd36192ebb'


def decile_candidates(data):
    """Return eligible exact population and its weakest 10%, including ties.

    Low pActivity is weak potency. The strict pActivity > 4 cutoff is precisely
    concentration < 100 uM; neither bounds nor equality at 100 uM are admitted.
    No topology, future headroom, molecule size, or historical order is used.
    """
    eligible = []
    for node in data['nodes']:
        m = node['measurement']; value = m.get('p_activity')
        if (type(value) in (int, float) and math.isfinite(value)
                and m.get('relation', '=') == '=' and value > 4):
            eligible.append(node)
    eligible.sort(key=lambda n: (n['measurement']['p_activity'], n['smiles'], n['id']))
    if not eligible:
        return eligible, [], None
    count = (len(eligible) + 9) // 10
    cutoff = eligible[count-1]['measurement']['p_activity']
    candidates = [n for n in eligible if n['measurement']['p_activity'] <= cutoff]
    return eligible, candidates, cutoff


def choose(environment_id, candidates):
    if not candidates:
        raise ValueError('No eligible starting compounds')
    def rank(node):
        material = json.dumps([POLICY, SEED, environment_id, node['smiles']],
                              ensure_ascii=False, separators=(',', ':'))
        return hashlib.sha256(material.encode()).digest(), node['id']
    return min(candidates, key=rank)


def eccentricity(pool, start):
    distances = {start: 0}; queue = deque([start])
    while queue:
        node = queue.popleft()
        for neighbor in pool.adjacency[node]:
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    assert len(distances) == len(pool.nodes)
    return max(distances.values())


def build(root, audit):
    root = root.resolve()
    if root.exists():
        raise ValueError('Choose a new output directory; prepared versions are immutable')
    check(PARENT.parent)
    rows = json.loads(PARENT.read_text())['environments']
    (root/'selection/environments').mkdir(parents=True)
    selected, records, previews = {}, {}, {}
    totals = Counter()
    for eid, parent_row in rows.items():
        assert digest(parent_row['path']) == parent_row['sha256']
        data = json.loads(Path(parent_row['path']).read_text())
        eligible, candidates, cutoff = decile_candidates(data)
        exact = [n for n in data['nodes'] if n['measurement'].get('p_activity') is not None]
        provenance = dict(parent_path=parent_row['path'], parent_sha256=parent_row['sha256'],
                          parent_start_id=parent_row['start_id'])
        censored = len(data['nodes']) - len(exact)
        too_weak = sum(n['measurement']['p_activity'] <= 4 for n in exact)
        totals.update(eligible_exact_compounds=len(eligible), censored_excluded_from_ranking=censored,
                      exact_at_or_above_100uM=too_weak, candidate_compounds=len(candidates))
        if not candidates:
            records[eid] = dict(provenance, status='excluded_no_exact_measurement_below_100uM')
            continue
        start = choose(eid, candidates)
        derived = copy.deepcopy(data); derived['starts'] = [start['id']]
        assert {k: v for k,v in derived.items() if k != 'starts'} == {
            k: v for k,v in data.items() if k != 'starts'}
        path = root/'selection/environments'/f'{eid}.json'
        save(path, derived)
        row = copy.deepcopy(parent_row)
        row.update(path=str(path), sha256=digest(path), start_id=start['id'])
        row['start_policy_provenance'] = dict(provenance, version=POLICY)
        ep = CleanContextEpisode(row); obs = ep.observation()
        row['initial_menu_size'] = len(obs['candidates'])
        previews[eid] = validate_episode(row, parent_row, data)
        selected[eid] = row
        p = start['measurement']['p_activity']; target_count = (len(eligible)+9)//10
        ecc = eccentricity(ep.inner.menu.pool, start['id'])
        best = max(n['measurement']['p_activity'] for n in exact)
        assert parent_row['diameter_is_exact']
        record = dict(provenance, status='included', target=row['target_overlay']['adjudicated_target'],
            endpoint=data['metadata'].get('endpoint'), eligible_exact_count=len(eligible),
            nominal_decile_count=target_count, candidate_count=len(candidates),
            boundary_ties_added=len(candidates)-target_count, decile_upper_p_activity=cutoff,
            candidate_concentration_uM=dict(min=10**(6-cutoff),
                max=max(10**(6-n['measurement']['p_activity']) for n in candidates)),
            candidate_ids=[n['id'] for n in candidates],
            start_id=start['id'], numeric_id=obs['observed'][0]['id'],
            p_activity=p, concentration_uM=10**(6-p),
            degree=row['initial_menu_size'], eccentricity=ecc,
            diameter=parent_row['diameter'], peripheral=ecc == parent_row['diameter'],
            exact_headroom_p_activity=best-p, exact_headroom_fold=10**(best-p),
            censored_excluded_from_ranking=censored, exact_at_or_above_100uM=too_weak)
        records[eid] = record
        assert start in candidates and p > 4 and p <= cutoff
        assert sum(n['measurement']['p_activity'] < p for n in eligible) < target_count
    if not selected:
        raise ValueError('No eligible environments')
    prep_sources = [Path(__file__).resolve(), HERE/'hit_start_prepare.py', HERE/'tests/test_decile_start_prepare.py']
    policy = dict(version=POLICY, maximum_concentration_uM=MAX_UM, maximum_inclusive=False,
        population='Exact reported point measurements with concentration strictly below 100 uM, separately within each environment.',
        decile='Sort ascending pActivity (weakest first); take through rank ceil(N/10), including all equal-value boundary ties.',
        sampling='One fixed seeded SHA256 ranking of [policy version, seed, environment ID, SMILES]; take its minimum within candidates.',
        seed=SEED, starts_shared_across=['models', 'repeats', 'reference conditions'],
        censoring='Bounds remain in the full environment. They are excluded from decile ranking and starting selection; no point value is imputed.',
        filtering_scope='Only starting eligibility changes. Compounds at/above 100 uM and censored compounds remain assayable.',
        topology='No peripherality, degree, molecular-size or future-improvement criterion.',
        interpretation='Retrospective relative-potency starts; no claim of historical hit identity or universal absolute hit potency.',
        parent_manifest=dict(path=str(PARENT), sha256=digest(PARENT)),
        preparation_sources={str(p):digest(p) for p in prep_sources})
    staging = root/'selection/manifest.private.json'
    save(staging, dict(start_policy=policy, environments=selected))
    prepare(root, staging, models=['gpt-6-astra','gpt-6-luna'], repeats=3,
            references='all', mode='rationale_only', audit=audit)
    for source in prep_sources:
        target = root/'source'/source.relative_to(HERE.parent)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
    included = [r for r in records.values() if r['status'] == 'included']
    summary = dict(status='PASS', inference_calls=0, environments=len(selected), parent_environments=len(rows),
        excluded=len(rows)-len(selected), public_states_checked=4*len(selected),
        selected_potency_uM=dict(min=min(r['concentration_uM'] for r in included),
            median=statistics.median(r['concentration_uM'] for r in included), max=max(r['concentration_uM'] for r in included)),
        median_headroom_p_activity=statistics.median(r['exact_headroom_p_activity'] for r in included),
        peripheral_starts=sum(r['peripheral'] for r in included),
        environments_with_boundary_ties=sum(r['boundary_ties_added']>0 for r in included),
        **totals)
    save(root/'selection-report.private.json',dict(summary=summary, policy=policy, environments=records))
    if EGFR in selected:
        ep = CleanContextEpisode(selected[EGFR])
        save(root/'example-egfr-initial.json', public_input(ep.observation(),selected[EGFR]['all_references']))
        save(root/'example-egfr-after-one-assay.json',previews[EGFR])
        save(root/'example-provenance.private.json',dict(environment_id=EGFR,start=records[EGFR],
            kind='Offline preview; the first legal candidate was assayed without model inference.'))
    (root/'PROTOCOL.txt').write_text(
        f'Prepared only; no inference launched. {POLICY}.\n'
        f'{len(selected)} environments; Astra high and Luna high, three repeats, references all, rationale_only.\n'
        'First retain exact point measurements strictly below 100 uM; 100 uM itself is excluded. '
        'Within each environment take the weakest ceil(N/10) measurements, including every tie at the boundary. '
        'Choose one using a fixed seeded hash, shared across models and repeats.\n'
        'Censored values remain in the environment with their bounds; they are not assigned exact ranks or used as starts. '
        'The 100 uM cap restricts starting selection only; all original graph nodes remain assayable.\n'
        'No topology or future-headroom selection. Relative potency does not ensure a micromolar or historical hit.\n'
        'Unchanged audited v5 engine: numeric IDs, 0.005 assay cost, 75 additional assays, rationale-only carryover. '
        'Only the new manifest and declared starts differ; all original environments and frozen runs remain intact.\n'
        'Example files are offline previews, not model requests or responses.\n')
    check(root)
    for row in rows.values():
        assert digest(row['path']) == row['sha256']
    print(json.dumps(summary),flush=True)
    if EGFR in records:
        print(json.dumps(dict(egfr={k:records[EGFR][k] for k in [
            'candidate_count','candidate_concentration_uM','numeric_id','concentration_uM','exact_headroom_fold','peripheral']})),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--audit',type=Path,default=HERE/'cost005-numeric-audit-20261116/audit.json')
    args=parser.parse_args()
    build(args.output,args.audit)
