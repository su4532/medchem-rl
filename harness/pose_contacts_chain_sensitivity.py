"""Secondary sensitivity analysis; does not alter frozen primary scores or calls."""
from __future__ import annotations
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import statistics

from pose_contacts_prepare import save
from pose_contacts_protocol import score


def permutations(task):
    same = defaultdict(list)
    for protein in task['proteins']:
        same[protein['sequence']].append(protein['id'])
    choices = [[dict(zip(ids, perm)) for perm in itertools.permutations(ids)]
               for ids in same.values()]
    for parts in itertools.product(*choices):
        yield {k: v for part in parts for k, v in part.items()}


def relabel(value, mapping):
    if isinstance(value, str):
        value = json.loads(value)
    contacts = []
    for contact in value['interactions']:
        chain, sep, rest = contact['residue_group'].partition(':')
        contacts.append(dict(contact, residue_group=mapping.get(chain, chain) + sep + rest))
    return {'interactions': contacts}


def symmetric_score(value, task):
    candidates = []
    for mapping in permutations(task):
        result = score(relabel(value, mapping), task)
        result['chain_permutation'] = mapping
        candidates.append(result)
    return max(candidates, key=lambda s: (s['contact_f1'], s['distance_tolerant_f1'],
                                         -(s['matched_distance_mae'] or 0)))


def build(root):
    index = json.loads((root/'private/task-index.json').read_text())
    rows = []; checks = []; errors = []
    for item in index:
        tid = item['task_id']
        task = json.loads((root/'private/tasks'/f'{tid}.json').read_text())
        maps = list(permutations(task))
        if len(maps) == 1:
            continue
        # A renamed crystal oracle must still receive full credit.
        for mapping in maps:
            oracle = relabel({'interactions': task['crystal_interactions']}, mapping)
            result = symmetric_score(oracle, task)
            assert result['contact_f1'] == result['distance_tolerant_f1'] == 1
        checks.append(dict(task_id=tid, tested_permutations=len(maps)))
        path = root/'private/initial-contacts'/f'{tid}.json'
        if not path.exists():
            continue
        initial = json.loads(path.read_text())
        values = [('baseline', {'interactions': initial['interactions']})]
        for n in [0, 1, 10, 100]:
            response = root/'llm'/f'{tid}-n{n:03}'/'response.json'
            if response.exists():
                values.append((n, json.loads(response.read_text())['text']))
        for condition, value in values:
            try:
                original = score(value, task); symmetric = symmetric_score(value, task)
                rows.append(dict(task_id=tid, environment_id=task['environment_id'],
                    condition=condition, primary_contact_f1=original['contact_f1'],
                    primary_distance_tolerant_f1=original['distance_tolerant_f1'],
                    symmetric_contact_f1=symmetric['contact_f1'],
                    symmetric_distance_tolerant_f1=symmetric['distance_tolerant_f1'],
                    chain_permutation=symmetric['chain_permutation']))
            except (ValueError, KeyError) as exc:
                errors.append(dict(task_id=tid, condition=condition, error=str(exc)))
    summaries = []
    primary_file = root/'results.private.json'
    if primary_file.exists():
        primary = json.loads(primary_file.read_text())['rows']
        overrides = {(r['task_id'], r['condition']): r for r in rows}
        seen = defaultdict(set)
        for r in primary:
            seen[r['task_id']].add(r['assay_count'])
        complete = {tid for tid, conditions in seen.items() if conditions == {0, 1, 10, 100}}
        for n in [0, 1, 10, 100]:
            perenv = defaultdict(list)
            for r in primary:
                if r['assay_count'] != n or r['task_id'] not in complete:
                    continue
                replacement = overrides.get((r['task_id'], n))
                baseline = overrides.get((r['task_id'], 'baseline'))
                perenv[r['environment_id']].append(dict(
                    contact_f1=replacement['symmetric_contact_f1'] if replacement else r['contact_f1'],
                    distance_tolerant_f1=replacement['symmetric_distance_tolerant_f1'] if replacement else r['distance_tolerant_f1'],
                    baseline_contact_f1=baseline['symmetric_contact_f1'] if baseline else r['baseline_contact_f1']))
            if perenv:
                summaries.append(dict(assay_count=n, tasks=len(complete), environments=len(perenv),
                    **{metric: statistics.mean(statistics.mean(r[metric] for r in values) for values in perenv.values())
                       for metric in ['contact_f1', 'distance_tolerant_f1', 'baseline_contact_f1']}))
    result = dict(analysis='secondary, post-freeze; whole identical-sequence chain permutations only',
                  primary_scores_unchanged=True, oracle_checks=checks, rows=rows, errors=errors, summaries=summaries)
    save(root/'chain-sensitivity.json', result)
    print(json.dumps(dict(multichain_tasks_checked=len(checks), scored_rows=len(rows),
        changed_rows=sum(r['symmetric_contact_f1'] != r['primary_contact_f1'] for r in rows),
        errors=len(errors))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output.resolve())
