"""Read-only retrospective success metrics from completed frozen episodes."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def evaluations(root, exclude_legacy=False):
    result = {}
    for path in (root / 'episodes').rglob('evaluation.private.json'):
        value = read(path)
        if value['status'] != 'complete' or (exclude_legacy and value.get('legacy_complete')):
            continue
        repeat = next(x for x in path.parts if x.startswith('repeat-'))
        key = (value['metrics']['environment_id'], repeat)
        assert key not in result
        result[key] = (path, value)
    return result


def summary(rows):
    output = {}
    for criterion in ('top_three', 'within_threefold', 'smaller_set', 'either'):
        hit_steps = [x[criterion]['first_paid_assay'] for x in rows
                     if x[criterion]['first_paid_assay'] is not None]
        output[criterion] = dict(
            episodes=len(rows), hits=len(hit_steps), rate=len(hit_steps) / len(rows),
            median_assays_among_hits=statistics.median(hit_steps) if hit_steps else None,
            mean_assays_among_hits=statistics.mean(hit_steps) if hit_steps else None,
            hits_by_assay={str(n): sum(x <= n for x in hit_steps) for n in (1, 5, 10, 20, 30, 50, 75)},
        )
    return output


def analyze(panel, luna):
    manifest = read(luna / 'manifest.private.json')['environments']
    arms = {f'astra-{effort}': evaluations(panel / f'astra-{effort}')
            for effort in ('low', 'medium', 'high')}
    arms['luna-high-corrections'] = evaluations(luna, exclude_legacy=True)
    matched = sorted(set.intersection(*(set(x) for x in arms.values())))
    result = dict(
        definition=dict(
            population='Completed environment/repeat pairs shared by all four arms; legacy Luna excluded.',
            rank_scope='All exact point measurements in the full environment; censored bounds excluded from ranking.',
            top_three='At least as potent as the third ranked exact compound; all ties included.',
            within_threefold='pActivity >= environment best exact pActivity - log10(3), inclusive.',
            smaller_set='Intersection of the two nested potency-threshold sets (stricter threshold).',
            either='Union of the two nested potency-threshold sets (first target reached).',
            counting='Paid assay index starts at 1. Free starting compound excluded from hit counting. Invalid calls and STOP are not assays.',
            tolerance=1e-12,
        ),
        matched_episodes=len(matched), environments={}, arms={},
    )
    for env_id, repeat in matched:
        path = Path(manifest[env_id]['path'])
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == manifest[env_id]['sha256']
        env = json.loads(raw)
        exact = {n['id']: n['measurement']['p_activity'] for n in env['nodes']
                 if n['measurement']['relation'] == '=' and n['measurement']['p_activity'] is not None}
        ranked = sorted(exact.values(), reverse=True)
        third = ranked[min(2, len(ranked) - 1)]
        near_best = ranked[0] - math.log10(3)
        thresholds = dict(top_three=third, within_threefold=near_best,
                          smaller_set=max(third, near_best), either=min(third, near_best))
        eligible = {name: {k for k, v in exact.items() if v >= cutoff - 1e-12}
                    for name, cutoff in thresholds.items()}
        result['environments'][env_id] = dict(
            path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
            exact_compounds=len(exact), censored_compounds=len(env['nodes']) - len(exact),
            optimum=ranked[0], thresholds=thresholds,
            qualifying_counts={k: len(v) for k, v in eligible.items()},
        )
        for arm, episodes in arms.items():
            evaluation_path, evaluation = episodes[(env_id, repeat)]
            state_path = evaluation_path.parent / 'state.private.json'
            state = read(state_path)
            selected = state['menu']['selected_ids']
            metrics = evaluation['metrics']
            assert len(selected) == metrics['query_count'] + 1
            assert len(selected) == len(set(selected))
            assert selected[0] == metrics['start_id'] == manifest[env_id]['start_id']
            assert abs(max(exact[k] for k in selected if k in exact) - metrics['best_p_activity']) < 1e-12
            assert abs(ranked[0] - metrics['full_pool_optimum_p_activity']) < 1e-12
            row = dict(environment=env_id, repeat=repeat, total_assays=metrics['query_count'],
                       evaluation=str(evaluation_path), state_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest())
            for criterion, target in eligible.items():
                hits = [(index, node_id) for index, node_id in enumerate(selected[1:], start=1)
                        if node_id in target]
                row[criterion] = dict(first_paid_assay=hits[0][0] if hits else None,
                                      first_node_id=hits[0][1] if hits else None,
                                      qualifying_assays=len(hits), start_qualifies=selected[0] in target)
            result['arms'].setdefault(arm, dict(rows=[]))['rows'].append(row)
    for value in result['arms'].values():
        value['summary'] = summary(value['rows'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--luna', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.panel.resolve(), args.luna.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v['summary'] for k, v in report['arms'].items()}, indent=2))
