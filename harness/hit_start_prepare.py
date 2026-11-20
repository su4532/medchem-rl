"""Prepare a potency-defined starting-hit subset, without model inference.

The v5 engine is unchanged. Only the declared start list in derived environment
files and the fixed start in each manifest row change. Original files stay frozen.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

from benchmark import digest, save
from cost005_tool_benchmark import check, prepare
from cost005_tool_protocol import CleanContextEpisode, InvalidToolCall, public_input

HERE = Path(__file__).resolve().parent
POLICY = 'exact-3-to-30-uM-start-v1'
SEED = 20261116
LOW_UM, HIGH_UM = 3.0, 30.0
PARENT = HERE / 'cost005-numeric-20261116/manifest.private.json'


def eligible_nodes(data, low_um=LOW_UM, high_um=HIGH_UM):
    if not 0 < low_um <= high_um < math.inf:
        raise ValueError('Require finite positive, ordered concentration limits')
    lower, upper = 6 - math.log10(high_um), 6 - math.log10(low_um)
    result = []
    for node in data['nodes']:
        measurement = node['measurement']
        value = measurement.get('p_activity')
        if (type(value) in (int, float) and math.isfinite(value)
                and measurement.get('relation', '=') == '='
                and lower - 1e-12 <= value <= upper + 1e-12):
            result.append(node)
    return result


def select_start(environment_id, eligible):
    if not eligible:
        raise ValueError('No exact measured compound in the requested range')
    # Uniform hash ranking within the eligible set; no potency ranking, graph
    # degree, size, future improvement, original example order, or model result.
    def rank(node):
        material = json.dumps([POLICY, SEED, environment_id, node['smiles']],
                              separators=(',', ':'), ensure_ascii=False)
        return hashlib.sha256(material.encode()).digest(), node['id']
    return min(eligible, key=rank)


def validate_episode(row, parent_row, data):
    ep, parent = CleanContextEpisode(row), CleanContextEpisode(parent_row)
    assert ep.numeric_by_opaque == parent.numeric_by_opaque
    pool = ep.inner.menu.pool
    before = ep.observation()
    assert before['observed'][0]['smiles'] == pool.nodes[row['start_id']]['smiles']
    assert before['query_count'] == 0
    assert before['reward_state']['assay_cost_paid'] == 0
    assert ep.evaluation()['net_reward'] == 0
    for node in data['nodes']:
        assert pool.nodes[node['id']] == node
    history = []
    for count in range(2):
        obs = ep.observation()
        measured = set(ep.inner.menu.episode.selected_ids)
        frontier = set().union(*(pool.adjacency[n] for n in measured)) - measured
        expected = {ep.numeric_by_opaque[ep.inner.menu._ids[n]] for n in frontier}
        assert {n['id'] for n in obs['candidates']} == expected
        for references in (row['all_references'], []):
            public = public_input(obs, references, history)
            assert len(public['assay_history']) == count + 1
            assert public['assay_cost']['total_cost'] == count * .005
            assert all('p_activity' not in n and 'measurement' not in n
                       for n in public['available_choices'])
            assert 'start_policy' not in public
        if count == 0:
            # A measured ID must remain illegal and leave the state unchanged.
            state = copy.deepcopy(ep.state())
            try:
                ep.step({'action': obs['observed'][0]['id']})
            except InvalidToolCall:
                pass
            else:
                raise AssertionError('Starting compound was accepted for a repeat assay')
            assert ep.state() == state
            action = obs['candidates'][0]['id']
            ep.step({'action': action})
            history.append(dict(decision=1, action=action,
                                rationale='Offline validation of a legal assay.'))
    return public_input(ep.observation(), row['all_references'], history)


def build(root, audit):
    root = root.resolve()
    if root.exists():
        raise ValueError('Choose a new output directory; prepared versions are immutable')
    # Confirm the frozen engine, runtime and audit before writing a derived panel.
    check(PARENT.parent)
    rows = json.loads(PARENT.read_text())['environments']
    (root / 'selection/environments').mkdir(parents=True)
    selected, records, endpoints = {}, {}, Counter()
    coverage = {f'{lo}-{hi} uM': 0 for lo, hi in [(1, 10), (3, 30), (5, 20)]}
    previews = {}
    for eid, parent_row in rows.items():
        assert digest(parent_row['path']) == parent_row['sha256']
        data = json.loads(Path(parent_row['path']).read_text())
        for low, high in [(1, 10), (3, 30), (5, 20)]:
            coverage[f'{low}-{high} uM'] += bool(eligible_nodes(data, low, high))
        eligible = eligible_nodes(data)
        provenance = dict(parent_path=parent_row['path'], parent_sha256=parent_row['sha256'],
                          parent_start_id=parent_row['start_id'], eligible_count=len(eligible))
        if not eligible:
            records[eid] = dict(provenance, status='excluded_no_exact_value_in_band')
            continue
        start = select_start(eid, eligible)
        derived = copy.deepcopy(data)
        derived['starts'] = [start['id']]
        assert {k: v for k, v in derived.items() if k != 'starts'} == {
            k: v for k, v in data.items() if k != 'starts'}
        path = root / 'selection/environments' / (eid + '.json')
        save(path, derived)
        row = copy.deepcopy(parent_row)
        row.update(path=str(path), sha256=digest(path), start_id=start['id'])
        row['start_policy_provenance'] = dict(provenance, version=POLICY)
        ep = CleanContextEpisode(row)
        row['initial_menu_size'] = len(ep.observation()['candidates'])
        previews[eid] = validate_episode(row, parent_row, data)
        selected[eid] = row
        endpoint = data['metadata'].get('endpoint')
        endpoints[endpoint] += 1
        value = start['measurement']['p_activity']
        records[eid] = dict(provenance, status='included', start_id=start['id'],
            numeric_id=ep.observation()['observed'][0]['id'], p_activity=value,
            concentration_uM=10 ** (6 - value), endpoint=endpoint,
            initial_choices=row['initial_menu_size'])
    if not selected:
        raise ValueError('No eligible environments; no benchmark can be prepared')
    policy = dict(version=POLICY, concentration_uM_inclusive=[LOW_UM, HIGH_UM], seed=SEED,
        selection='Minimum SHA256 of [policy version, seed, environment ID, SMILES] among eligible exact measurements.',
        exclusions='No exact measurement in band; no substitution of censored bounds or out-of-band fallback.',
        repeats='One fixed starting compound per environment, shared by models and repeats.',
        interpretation='Retrospective potency-defined starts, not documented historical HTS hits. Endpoint types remain distinct.',
        comparison='Compare against the same environment subset at the same assay cost. Weak starts do not establish harder search or real-world transfer.',
        parent_manifest=dict(path=str(PARENT), sha256=digest(PARENT)),
        preparation_source=dict(path=str(Path(__file__).resolve()), sha256=digest(__file__)))
    staging = root / 'selection/manifest.private.json'
    save(staging, dict(start_policy=policy, environments=selected))
    prepare(root, staging, models=['gpt-6-astra', 'gpt-6-luna'], repeats=3,
            references='all', mode='rationale_only', audit=audit)
    # Archive the additional curation implementation; engine source remains v5.
    shutil.copy2(__file__, root / 'source/harness/hit_start_prepare.py')
    values = [r['concentration_uM'] for r in records.values() if r['status'] == 'included']
    summary = dict(status='PASS', inference_calls=0, policy=policy,
        environments=len(selected), parent_environments=len(rows), excluded=len(rows)-len(selected),
        available_exact_starts=sum(r['eligible_count'] for r in records.values()),
        coverage_by_band=coverage, endpoints=dict(endpoints),
        selected_concentration_uM=dict(min=min(values), median=statistics.median(values), max=max(values)),
        public_states_checked=4*len(selected),
        checks=['Original file hashes unchanged', 'Only derived declared starts changed',
                'Numeric identity mapping unchanged', 'Exact start in inclusive band',
                'Complete measured-neighbor frontier initially and after one assay',
                'Unmeasured activities absent from public candidate records',
                'Starting compound repeat assay rejected without state mutation',
                'Free initial compound and 0.005 subsequent assay cost'],
        environments_private=records)
    save(root / 'selection-report.private.json', summary)
    # A near-10-uM example is convenient to inspect; this choice affects only
    # the preview, never the chosen starts or benchmark order.
    example = min(selected, key=lambda eid: (abs(records[eid]['p_activity'] - 5), eid))
    ep = CleanContextEpisode(selected[example])
    save(root / 'example-near-10um-initial.json', public_input(ep.observation(), selected[example]['all_references']))
    save(root / 'example-near-10um-after-one-assay.json', previews[example])
    save(root / 'example-provenance.private.json', dict(environment_id=example,
        start=records[example], kind='Offline preview; the first legal candidate was assayed without model inference.'))
    (root / 'PROTOCOL.txt').write_text(
        f'Prepared only; no inference launched. {POLICY}.\n'
        f'{len(selected)}/{len(rows)} environments; Astra high and Luna high, three repeats, references all, rationale_only.\n'
        'Each start has an exact 3-30 uM measurement in its original endpoint. '
        'One seeded hash selection per environment; same start across models/repeats. '
        'No degree, size, headroom or future-result ranking. No out-of-band fallback.\n'
        'This is a retrospective starting-potency proxy, not reconstruction of historical HTS or evidence of harder search.\n'
        'Uses the unchanged audited v5 numeric-ID engine with 0.005 assay cost and 75 additional assays. '
        'The manifest pins the new start-policy version and derived environment hashes.\n'
        'Old runs remain paused. Preview files are offline reconstructions, not model requests or responses.\n')
    check(root)
    for row in rows.values():
        assert digest(row['path']) == row['sha256']
    print(json.dumps({k: v for k, v in summary.items() if k not in ('policy', 'environments_private', 'checks')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path, default=HERE / 'cost005-numeric-audit-20261116/audit.json')
    args = parser.parse_args()
    build(args.output, args.audit)
