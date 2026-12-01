"""Read-only audit of frozen adapter weights and evaluation rollouts."""
from pathlib import Path
import collections
import hashlib
import json
import math
import re
import struct
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
RUN = ROOT/'rl_elite_precision'
RESULTS = RUN/'results'


def read(path):
    return json.loads(path.read_text())


def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def load_tensors(path):
    with path.open('rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(size))
    result = {}
    for key, spec in header.items():
        if key == '__metadata__':
            continue
        assert spec['dtype'] == 'F32'
        result[key] = np.memmap(path, mode='r', dtype='<f4', offset=8+size+spec['data_offsets'][0], shape=tuple(spec['shape']))
    return result


def state_hash(tensors):
    h = hashlib.sha256()
    names = []
    for layer in range(36):
        for component, projections in [('self_attn', ['q_proj','k_proj','v_proj','o_proj']),
                                       ('mlp', ['gate_proj','up_proj','down_proj'])]:
            for projection in projections:
                for factor in ['A', 'B']:
                    key = f'base_model.model.model.layers.{layer}.{component}.{projection}.lora_{factor}.weight'
                    names.append(key)
                    h.update(key.replace(f'lora_{factor}.weight',f'lora_{factor}.default.weight').encode())
                    h.update(tensors[key].tobytes())
    assert set(names) == set(tensors)
    return h.hexdigest()


def weight_analysis():
    first = ROOT/'rl_elite/results/checkpoint/adapter/adapter_model.safetensors'
    last = RESULTS/'final-adapter/adapter_model.safetensors'
    initial, final = load_tensors(first), load_tensors(last)
    metrics = [read(p) for p in sorted((RESULTS/'train').glob('group-*/metrics.json'))]
    initial_hash, final_hash = state_hash(initial), state_hash(final)
    assert initial_hash == metrics[0]['adapter_before']
    assert final_hash == metrics[-1]['adapter_after']
    totals = {key:collections.Counter() for key in ['all','A','B']}
    per_matrix = []
    for key in initial:
        a0, a1 = np.asarray(initial[key], dtype=np.float64), np.asarray(final[key], dtype=np.float64)
        delta = a1-a0
        values = dict(parameters=a0.size, changed=int(np.count_nonzero(delta)),
                      initial_ss=float(np.sum(a0*a0)), final_ss=float(np.sum(a1*a1)),
                      delta_ss=float(np.sum(delta*delta)), abs_delta_sum=float(np.abs(delta).sum()))
        factor = 'A' if '.lora_A.' in key else 'B'
        for group in ['all', factor]:
            totals[group].update(values)
            totals[group]['max_abs_delta'] = max(totals[group]['max_abs_delta'],float(np.max(np.abs(delta))))
        if factor == 'B':
            assert np.count_nonzero(a0) == 0
            a = np.asarray(final[key.replace('.lora_B.','.lora_A.')], dtype=np.float64)
            # ||2 BA||_F^2 = 4 tr((B^T B)(A A^T)); no dense 8B weight allocation.
            effective_ss = 4*float(np.sum((a1.T@a1)*(a@a.T)))
            per_matrix.append(dict(name=key.replace('.lora_B.weight',''),
                effective_delta_l2=math.sqrt(effective_ss), base_elements=a1.shape[0]*a.shape[1],
                effective_delta_rms=math.sqrt(effective_ss/(a1.shape[0]*a.shape[1]))))
    summary = {}
    for name, t in totals.items():
        summary[name] = dict(t,initial_l2=math.sqrt(t['initial_ss']),final_l2=math.sqrt(t['final_ss']),
            delta_l2=math.sqrt(t['delta_ss']),delta_rms=math.sqrt(t['delta_ss']/t['parameters']),
            mean_absolute_delta=t['abs_delta_sum']/t['parameters'],changed_fraction=t['changed']/t['parameters'],
            relative_l2_to_initial=None if not t['initial_ss'] else math.sqrt(t['delta_ss']/t['initial_ss']))
    effective_ss = sum(x['effective_delta_l2']**2 for x in per_matrix)
    base_elements = sum(x['base_elements'] for x in per_matrix)
    updates = [{k:m[k] for k in ['group','target','gradient_norm','parameter_delta_l2']} for m in metrics if m['optimizer_step']]
    result = dict(initial_state_hash_verified=initial_hash, final_state_hash_verified=final_hash,
        initial_file_sha256=sha(first),final_file_sha256=sha(last),factors=summary,
        effective_weight_update=dict(matrices=len(per_matrix),base_matrix_elements=base_elements,
            delta_l2=math.sqrt(effective_ss),delta_rms=math.sqrt(effective_ss/base_elements),
            note='Absolute effective update 2*B*A from initially zero LoRA contribution; no relative base-weight norm claimed.'),
        updates=updates,cumulative_parameter_path_l2=sum(x['parameter_delta_l2'] for x in updates),per_matrix=per_matrix)
    save('weights.json',result)
    return result


def reasoning(text):
    return text.split('<think>',1)[-1].split('</think>',1)[0]


def load_episodes():
    episodes = []
    panel = read(RUN/'panel/manifest.json')['environments']
    nodes = {row['environment_id']:{n['id']:n for n in read(RUN/'panel'/row['file'])['nodes']} for row in panel}
    for phase in ['baseline','final']:
        for p in sorted((RESULTS/phase).glob('*/sample-*/result.json')):
            r = read(p)
            turns = [read(x) for x in sorted(p.parent.glob('turn-*.json'))]
            actions = [t['action'] for t in turns if 'action' in t]
            first_id = turns[0]['observation']['assay_history'][0]['compound_id']
            assay_ids = [a['compound_id'] for a in actions if a['action']=='assay']
            branch_turns = [t for t in turns if t.get('action',{}).get('action')=='branch']
            assert len(assay_ids)+1 == len(r['measured_node_ids'])
            activity = [nodes[r['environment_id']][n]['measurement'].get('p_activity') for n in r['measured_node_ids']]
            branch_from_best = []
            for t in branch_turns:
                ledger = t['observation']['assay_history']
                exact = {a['compound_id']:a['measurement']['p_activity'] for a in ledger if a['measurement']['p_activity'] is not None}
                if exact:
                    branch_from_best.append(t['action']['branch_compound_id'] in {k for k,v in exact.items() if v==max(exact.values())})
            record = dict(phase=phase,target=r['target'],environment_id=r['environment_id'],sample=p.parent.name,
                source=str(p.parent),seed=r['seed'],sampling_lane=r['sampling_lane'],success=r['success'],
                termination=r['termination'],measurements=r['measurements'],turns=len(turns),output_tokens=r['output_tokens'],
                path=[first_id]+assay_ids,assay_ids=assay_ids,
                branches=[[t['action']['branch_compound_id'],t['action']['exact_jumps']] for t in branch_turns],
                first_branch=actions[0]['exact_jumps'] if actions and actions[0]['action']=='branch' else 'stop',
                first_assay=assay_ids[0] if assay_ids else 'none',
                best_pactivity=max(x for x in activity if x is not None),start_pactivity=activity[0],
                branch_from_best=branch_from_best,reasoning_words=[len(reasoning(t['text']).split()) for t in turns],
                first_reasoning_words=len(reasoning(turns[0]['text']).split()),
                stage_reasoning_words={stage:[len(reasoning(t['text']).split()) for t in turns if t['observation']['stage']==stage] for stage in ['branch','selection']},
                # These are transparent lexical counts, not semantic judgments.
                confusion_marker_turns=sum(bool(re.search(r'confus|mistake|missing|doesn.t make sense',reasoning(t['text']),re.I)) for t in turns),
                rationales=[a['rationale'] for a in actions],
                actions=[{k:v for k,v in a.items() if k!='rationale'} for a in actions])
            episodes.append(record)
    return episodes


def summarize(episodes):
    words = [v for e in episodes for v in e['reasoning_words']]
    jumps = [b[1] for e in episodes for b in e['branches']]
    return dict(episodes=len(episodes),successes=sum(e['success'] for e in episodes),
        mean_measurements=float(np.mean([e['measurements'] for e in episodes])),
        full_budget=sum(e['measurements']==4 for e in episodes),terminations=dict(collections.Counter(e['termination'] for e in episodes)),
        branch_counts=dict(collections.Counter(jumps)),first_branch_counts=dict(collections.Counter(e['first_branch'] for e in episodes)),
        branch_from_best_rate=float(np.mean([v for e in episodes for v in e['branch_from_best']])),
        mean_turns=float(np.mean([e['turns'] for e in episodes])),
        mean_output_tokens_per_episode=float(np.mean([e['output_tokens'] for e in episodes])),
        mean_output_tokens_per_turn=sum(e['output_tokens'] for e in episodes)/sum(e['turns'] for e in episodes),
        mean_reasoning_words_per_turn=float(np.mean(words)),median_reasoning_words_per_turn=float(np.median(words)),
        mean_first_reasoning_words=float(np.mean([e['first_reasoning_words'] for e in episodes])),
        stage_mean_reasoning_words={stage:float(np.mean([v for e in episodes for v in e['stage_reasoning_words'][stage]])) for stage in ['branch','selection']},
        confusion_marker_turns=sum(e['confusion_marker_turns'] for e in episodes),
        total_turns=sum(e['turns'] for e in episodes),
        mean_best_pactivity_gain=float(np.mean([e['best_pactivity']-e['start_pactivity'] for e in episodes])))


def main():
    weights = weight_analysis()
    episodes = load_episodes()
    save('episodes.json',episodes)
    phases = {p:summarize([e for e in episodes if e['phase']==p]) for p in ['baseline','final']}
    comparisons = []
    selected = []
    for target in dict.fromkeys(e['target'] for e in episodes):
        groups = {p:[e for e in episodes if e['target']==target and e['phase']==p] for p in phases}
        distributions = {p:collections.Counter(e['first_assay'] for e in es) for p,es in groups.items()}
        paths = {p:collections.Counter(tuple(e['path']) for e in es) for p,es in groups.items()}
        all_ids = set(distributions['baseline']) | set(distributions['final'])
        comparison = dict(target=target,summary={p:summarize(es) for p,es in groups.items()},
            first_assay_counts={p:dict(c) for p,c in distributions.items()},
            first_assay_total_variation=.5*sum(abs(distributions['baseline'][k]/20-distributions['final'][k]/20) for k in all_ids),
            unique_paths={p:len(c) for p,c in paths.items()},shared_distinct_paths=len(set(paths['baseline']) & set(paths['final'])),
            final_episodes_with_path_seen_at_baseline=sum(paths['final'][k] for k in paths['final'] if k in paths['baseline']),
            most_common_paths={p:[dict(path=list(k),count=v) for k,v in c.most_common(5)] for p,c in paths.items()})
        comparisons.append(comparison)
        for phase, es in groups.items():
            ordered = sorted(es,key=lambda e:(e['output_tokens'],e['sample']))
            selected.append(ordered[(len(ordered)-1)//2])
    rng = np.random.default_rng(20261126)
    bootstrap = {}
    for metric in ['first_reasoning_words','output_tokens','measurements']:
        deltas = np.zeros(10000)
        for target in dict.fromkeys(e['target'] for e in episodes):
            b=np.array([e[metric] for e in episodes if e['target']==target and e['phase']=='baseline'])
            f=np.array([e[metric] for e in episodes if e['target']==target and e['phase']=='final'])
            deltas += (rng.choice(f,(10000,20),replace=True).mean(1)-rng.choice(b,(10000,20),replace=True).mean(1))/5
        bootstrap[metric]=dict(delta=float(np.mean([e[metric] for e in episodes if e['phase']=='final'])-np.mean([e[metric] for e in episodes if e['phase']=='baseline'])),
                               stratified_bootstrap95=np.quantile(deltas,[.025,.975]).tolist())
    result=dict(phases=phases,per_target=comparisons,bootstrap=bootstrap,
        limitations=['Different RNG seeds at baseline and final; these are independent sampled rollouts, not matched counterfactual trajectories.',
            'Only five fixed environments and starts; no generalization conclusion.',
            'Reasoning-word counts and lexical markers describe visible generated text, not correctness or faithfulness.',
            'Bootstrap resamples episodes within each fixed target, not targets; intervals do not measure generalization across targets.'])
    save('trajectories.json',result)
    # Reproducible manual review: median-length episode per phase/target plus all
    # successes and model stops. Keep raw evidence in its original directory.
    selected += [e for e in episodes if e['success'] or e['termination']=='model_stop']
    selected = list({e['source']:e for e in selected}.values())
    excerpts = []
    for e in selected:
        excerpts.append('\n=== '+json.dumps({k:e[k] for k in ['phase','target','sample','path','success','termination','output_tokens','source']})+' ===\n')
        for p in sorted(Path(e['source']).glob('turn-*.json')):
            t=read(p);text=reasoning(t['text']);paragraphs=[x.strip() for x in text.split('\n\n') if x.strip()]
            excerpts.append(json.dumps(dict(turn=t['turn'],stage=t['observation']['stage'],action=t.get('action'),
                excerpt_start=text[:650],excerpt_end=text[-850:]),ensure_ascii=False)+'\n')
    (OUT/'review-excerpts.txt').write_text(''.join(excerpts))
    save('provenance.json',dict(run_manifest_sha256=sha(RUN/'artifacts/snapshot-20261127T012135Z/SNAPSHOT_MANIFEST.json'),
        analysis_script_sha256=sha(Path(__file__)),review_packet_episodes=len(selected)))
    print(json.dumps(dict(weights={k:v for k,v in weights.items() if k!='per_matrix'},trajectories=result),indent=2))


if __name__=='__main__':
    main()
