"""Compare archived selections and prospective rationales without model calls."""
import argparse
import hashlib
import hmac
import json
import math
import statistics
from pathlib import Path

from numeric_tool_protocol import numeric_mapping

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_episode(path, env, mapping):
    path = Path(path)
    evaluation = read(path)
    assert evaluation['status'] == 'complete'
    directory = path.parent
    state = read(directory / 'state.private.json')
    selected = state['menu']['selected_ids']
    last = sorted(directory.glob('decision-*'))[-1]
    transition_path = last / 'transition.private.json'
    transition = read(transition_path)
    input_path = (last / f"attempt-{transition['attempt']:02d}" / 'input.json'
                  if 'attempt' in transition else last / 'input.json')
    public = read(input_path)
    history = list(public['assay_history'])
    choice = transition['decision']
    if choice['action'] != 'STOP':
        history.append(dict(id=choice['action'], rationale=choice['rationale']))
    assert [x['id'] for x in history] == [mapping[x] for x in selected]
    assert len(selected) == evaluation['metrics']['query_count'] + 1
    nodes = {x['id']: x for x in env['nodes']}
    rows = []
    best = -math.inf
    for i, (opaque, public_row) in enumerate(zip(selected, history)):
        node = nodes[opaque]
        if 'smiles' in public_row:
            assert public_row['smiles'] == node['smiles']
        measurement = node['measurement']
        value = measurement['p_activity'] if measurement['relation'] == '=' else None
        if value is not None:
            best = max(best, value)
        rows.append(dict(assay=i, opaque_id=opaque, id=mapping[opaque], smiles=node['smiles'],
                         p_activity=value, relation=measurement['relation'], best_so_far=best,
                         rationale=public_row.get('rationale')))
    assert abs(best - evaluation['metrics']['best_p_activity']) < 1e-12
    assert all(abs(x['best_so_far'] - v) < 1e-12 for x, v in zip(
        rows, evaluation['metrics']['best_p_activity_curve']))
    return dict(evaluation=str(path), evaluation_sha256=sha(path), final_input=str(input_path),
                final_transition=str(transition_path),
                target=public['original_prompt']['assay_context']['target'],
                metrics=evaluation['metrics'], rows=rows,
                stop_rationale=choice['rationale'] if choice['action'] == 'STOP' else None)


def lcs(a, b):
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for i, y in enumerate(b):
            current.append(previous[i] + 1 if x == y else max(previous[i+1], current[-1]))
        previous = current
    return previous[-1]


def compare(a, b):
    aa = [x['opaque_id'] for x in a['rows'][1:]]
    bb = [x['opaque_id'] for x in b['rows'][1:]]
    sa, sb = set(aa), set(bb)
    prefix = 0
    for x, y in zip(aa, bb):
        if x != y:
            break
        prefix += 1
    ba, bbv = a['metrics']['best_p_activity'], b['metrics']['best_p_activity']
    best_a = {x['opaque_id'] for x in a['rows'] if x['p_activity'] is not None and abs(x['p_activity']-ba)<1e-12}
    best_b = {x['opaque_id'] for x in b['rows'] if x['p_activity'] is not None and abs(x['p_activity']-bbv)<1e-12}
    common = sa & sb
    n = min(len(aa), len(bb))
    equal_n = len(set(aa[:n]) & set(bb[:n]))
    return dict(assays_a=len(aa), assays_b=len(bb), first_same=bool(aa and bb and aa[0]==bb[0]),
                common_prefix=prefix, common_count=len(common),
                final_jaccard=len(common)/len(sa|sb),
                coverage_a=len(common)/len(sa), coverage_b=len(common)/len(sb),
                equal_prefix_count=n, equal_prefix_shared=equal_n, equal_prefix_overlap=equal_n/n,
                lcs_length=lcs(aa, bb), same_final_best_potency=abs(ba-bbv)<1e-12,
                shared_best_compound=bool(best_a & best_b),
                final_potency_difference_b_minus_a=bbv-ba,
                within_threefold_final=abs(ba-bbv)<=math.log10(3)+1e-12,
                common_ids=sorted(x['id'] for x in a['rows'][1:] if x['opaque_id'] in common),
                fixed_budget={str(k): dict(common=len(set(aa[:k]) & set(bb[:k])),
                    fraction=len(set(aa[:k]) & set(bb[:k]))/k)
                    for k in (5, 10, 20, 30, 40, 50, 75) if len(aa)>=k and len(bb)>=k})


def summarize(rows):
    def stats(values):
        return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values)) if values else None
    return dict(n=len(rows), first_same=sum(x['first_same'] for x in rows),
                same_final_best_potency=sum(x['same_final_best_potency'] for x in rows),
                shared_best_compound=sum(x['shared_best_compound'] for x in rows),
                within_threefold_final=sum(x['within_threefold_final'] for x in rows),
                **{k:stats([x[k] for x in rows]) for k in ('common_prefix','common_count','final_jaccard',
                    'coverage_a','coverage_b','equal_prefix_overlap','lcs_length')},
                fixed_budget={str(k): stats([x['fixed_budget'][str(k)]['fraction'] for x in rows
                    if str(k) in x['fixed_budget']]) for k in (5,10,20,30,40,50,75)})


def analyze(output):
    original = read(HERE / 'usage-reports/partial-potency-hits-20261116.json')
    manifest = read(HERE / 'luna-retry-high-20261116/manifest.private.json')['environments']
    keys = sorted(original['environments'])
    trajectories = {}
    inputs = {}
    for eid in keys:
        source = Path(manifest[eid]['path'])
        assert sha(source) == manifest[eid]['sha256']
        env = read(source)
        aliases = {n['id']: 'C_' + hmac.new(manifest[eid]['id_key'].encode(), n['smiles'].encode(),
                    hashlib.sha256).hexdigest()[:20] for n in env['nodes']}
        numbers = numeric_mapping(eid, manifest[eid]['id_key'], aliases.values())
        mapping = {node: numbers[alias] for node, alias in aliases.items()}
        trajectories[eid] = {}
        for arm, value in original['arms'].items():
            path = next(x['evaluation'] for x in value['rows'] if x['environment']==eid)
            trajectories[eid][arm] = load_episode(path, env, mapping)
            if arm.startswith('astra'):
                p2 = Path(path.replace('/repeat-1/', '/repeat-2/'))
                if p2.exists() and read(p2)['status']=='complete':
                    trajectories[eid][arm+'-repeat2'] = load_episode(p2, env, mapping)
        assert len({x['rows'][0]['opaque_id'] for x in trajectories[eid].values()}) == 1
        inputs[eid] = dict(path=str(source), sha256=sha(source), nodes=len(env['nodes']))
    pair_names = [
        ('astra-low', 'luna-high-corrections'), ('astra-medium', 'luna-high-corrections'),
        ('astra-high', 'luna-high-corrections'), ('astra-low', 'astra-high'),
        ('astra-low', 'astra-low-repeat2'), ('astra-medium', 'astra-medium-repeat2'),
        ('astra-high', 'astra-high-repeat2'),
    ]
    comparisons = {}
    for a, b in pair_names:
        rows = [dict(environment=eid, **compare(t[a],t[b])) for eid,t in trajectories.items() if a in t and b in t]
        comparisons[a+'__'+b] = dict(a=a,b=b,rows=rows,summary=summarize(rows))
    # Compare cross-model and within-model variation on the exact same subset.
    high_repeated = {e for e,t in trajectories.items() if 'astra-high-repeat2' in t}
    rows = [x for x in comparisons['astra-high__luna-high-corrections']['rows'] if x['environment'] in high_repeated]
    comparisons['astra-high__luna-high-corrections_matched_repeat2_subset'] = dict(rows=rows,summary=summarize(rows))
    output.mkdir(parents=True, exist_ok=True)
    report = dict(definitions=dict(population='Same 26 completed matched episodes, repeat 1, excluding four legacy Luna completions.',
        choices='Paid assays only. Free starting compound, rejected attempts, and STOP excluded from trajectory overlap.',
        overlap_at_k='Intersection of the first k tested compound sets divided by k; only pairs where both actually ran at least k assays.',
        jaccard='Shared compounds divided by union of all tested compounds; unequal episode lengths affect this metric.',
        same_best='Any shared compound at both trajectories\' final best exact potency; ties retained.',
        within_model='Independent Astra repeat 1 versus repeat 2, same environment/start/protocol. No completed Luna repeat 2 is available.',
        rationales='Archived prospective brief rationales, not hidden reasoning and not validated mechanistic explanations.'),
        environments=inputs, comparisons=comparisons)
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (output/'trajectories.json').write_text(json.dumps(trajectories,indent=2,ensure_ascii=False)+'\n')
    with (output/'rationales.txt').open('w') as f:
        for eid,t in trajectories.items():
            for arm in ('astra-low','astra-medium','astra-high','luna-high-corrections'):
                ep=t[arm]
                f.write(f"\n{eid} | {ep['target']} | {arm}\n")
                for r in ep['rows']:
                    f.write(f"Assay {r['assay']:02d}: ID {r['id']}; pActivity {r['p_activity']}; {r['rationale'] or 'Free starting compound'}\n")
                f.write(f"STOP: {ep['stop_rationale']}\n")
    print(json.dumps({k:v['summary'] for k,v in comparisons.items()},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    analyze(args.output.resolve())
