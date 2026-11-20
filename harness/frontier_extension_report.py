"""Strict replay and paired analysis of the Astra/Qwen benchmark extension."""
from __future__ import annotations
import argparse
import collections
import concurrent.futures
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from benchmark import digest,save
from frontier_benchmark import create_episode,step_request
from frontier_protocol import decision_record,BUDGET
from frontier_report import interval,provider_rejection
from frontier_extension import ARMS,QWEN,ASTRA,payload,normalize_qwen,ModelFailure,codex
from run import load_manifest


def response_record(root,prefix,request):
    rec=json.loads(Path(str(prefix)+'.response.json').read_text());t=rec['transport']
    if t['requested_model']!=request['model'] or t['requested_effort']!=request['reasoning']['effort'] or t['tool_events']:
        raise ValueError('Transport identity mismatch')
    stem=Path(str(prefix)+f".attempt-{t['attempt']}")
    receipt=json.loads(Path(str(stem)+'.receipt.json').read_text())
    if request['model']==QWEN:
        if t['route']!='allen_school_free_llmproxy':raise ValueError('Wrong Qwen route')
        if json.loads(Path(str(prefix)+'.wire.json').read_text())!=payload(request,root/'runtime'):raise ValueError('Qwen payload mismatch')
        raw_path=Path(str(stem)+'.raw.json');raw=json.loads(raw_path.read_text())
        if receipt['status_code']!=200 or digest(raw_path)!=receipt['raw_sha256'] or digest(raw_path)!=t['raw_sha256']:
            raise ValueError('Qwen raw response changed')
        if t.get('streaming'):
            from frontier_qwen_stream import audit
            audit(root,prefix,request,rec)
        response,finish=normalize_qwen(raw)
        if response!=rec['response'] or finish!=t['finish_reason']:raise ValueError('Qwen normalization mismatch')
    else:
        if t['route']!='codex_cli_chatgpt_sign_in':raise ValueError('Wrong Astra route')
        events=[json.loads(line) for line in Path(str(stem)+'.events.jsonl').read_text().splitlines()]
        answer,usage=codex.parse_completed_events(events,receipt['returncode'])
        if json.loads(answer)!=json.loads(rec['response']['output'][0]['content'][0]['text']) or usage!=rec['response']['usage']:
            raise ValueError('Astra raw events differ')
    return rec


def verify_failure_without_answer(root,prefix,request,failure):
    if failure['kind']=='provider_rejection' and request['model']==ASTRA:
        found=provider_rejection(prefix.parent)
        if found is None or found['decision_index']!=failure['decision_index']:raise ValueError('Unproven Astra rejection')
        return
    if request['model']!=QWEN:raise ValueError('Unproven failure without an answer')
    if json.loads(Path(str(prefix)+'.wire.json').read_text())!=payload(request,root/'runtime'):raise ValueError('Failed Qwen request changed')
    receipts=sorted(prefix.parent.glob(prefix.name+'.attempt-*.receipt.json'))
    if not receipts:raise ValueError('No failure receipt')
    receipt=json.loads(receipts[-1].read_text());raw_path=receipts[-1].with_name(receipts[-1].name.replace('.receipt.json','.raw.json'))
    if digest(raw_path)!=receipt['raw_sha256']:raise ValueError('Failure bytes changed')
    body=raw_path.read_text()
    if failure['kind']=='provider_rejection':
        if receipt['status_code'] not in (400,403) or not any(x in body.lower() for x in ('content_filter','usage policy','safety policy')):
            raise ValueError('Unproven Qwen rejection')
    else:
        try:normalize_qwen(json.loads(body))
        except ModelFailure:return
        raise ValueError('Missing response was not an invalid model output')


def replay(task):
    root,name,row,arm,model,effort=task;root=Path(root);path=root/'runs'/arm/name
    ep=create_episode(row);rationales=[];usage=collections.Counter();latency=[];sizes=[];failure=None
    responses=0
    for index in range(BUDGET):
        if ep.observation()['terminated']:break
        prefix=path/f'step-{index:03d}'
        request=json.loads(Path(str(prefix)+'.request.json').read_text())
        if request!=step_request(ep.observation(),model,effort):raise ValueError('Exact prompt replay mismatch')
        fp=Path(str(prefix)+'.failure.json')
        if fp.exists():failure=json.loads(fp.read_text())
        rp=Path(str(prefix)+'.response.json')
        if rp.exists():
            rec=response_record(root,prefix,request);responses+=1
            u=rec['response']['usage'];usage.update({k:v for k,v in u.items() if isinstance(v,(int,float))})
            latency.append(rec['transport']['elapsed_seconds'])
            if 'input_tokens' in u and 'output_tokens' in u:sizes.append(dict(input=u['input_tokens'],output=u['output_tokens'],total=u['input_tokens']+u['output_tokens']))
            try:decision=decision_record(rec['response'],ep.observation())
            except (ValueError,json.JSONDecodeError):
                if failure is None or failure['kind'] not in ('invalid_model_output','output_limit') or failure.get('response_sha256')!=digest(rp):raise
                if failure['kind']=='output_limit' and rec['transport'].get('finish_reason')!='length':raise ValueError('Unproven truncation')
                break
            if failure:raise ValueError('A valid response was incorrectly marked failed')
        else:
            if failure is None:raise ValueError('Missing response and failure evidence')
            verify_failure_without_answer(root,prefix,request,failure);break
        record=json.loads(Path(str(prefix)+'.transition.json').read_text());obs=ep.observation();action={'action':decision['action']}
        expected=dict(decision_index=index,query_count_before=index,query_count_after=obs['query_count']+int(action['action']!='STOP'),
                      observation=obs,action=action,rationale=decision['rationale'],transition=ep.step(action),response_sha256=digest(rp))
        if record!=expected:raise ValueError('Transition or prospective rationale mismatch')
        rationales.append(dict(arm=arm,environment=name,decision=index+1,**decision))
    saved=json.loads((path/'evaluation.private.json').read_text());metrics=ep.evaluation()
    expected=dict(status='model_failure' if failure else 'complete',arm=arm,model=model,effort=effort,environment=name,
                  provenance_group=row['provenance_group'],metrics=metrics,failure=failure,external_terminal=bool(failure))
    if expected!=saved or bool(ep.observation()['terminated'])==bool(failure):raise ValueError('Final result failed replay')
    if len(list(path.glob('step-*.response.json')))!=responses or len(list(path.glob('step-*.transition.json')))!=len(rationales):raise ValueError('Unexpected transactions beyond terminal state')
    curve=np.array(metrics['net_reward_curve_0_to_budget']);gross=np.array(metrics['terminal_value_curve_0_to_budget'])-metrics['initial_p_activity']
    record=dict(environment=name,group=row['provenance_group'],arm=arm,net_reward=metrics['net_reward'],gain=metrics['improvement'],
        queries_used=metrics['query_count'],stopped=int(metrics['stopped_by_model']),provider_failed=int(bool(failure) and failure['kind']=='provider_rejection'),
        model_failed=int(bool(failure)),failure_kind=failure['kind'] if failure else '',
        mean_net_reward_allowances_1_to_budget=float(curve[1:].mean()),
        **{f'net_reward_at_{n}':float(curve[n]) for n in (20,50,75)},**{f'gain_at_{n}':float(gross[n]) for n in (20,50,75)},
        regret=metrics['reachable_simple_regret'],pool_optimum_found=int(metrics['reachable_simple_regret']<=1e-12))
    return dict(record=record,rationales=rationales,usage=dict(usage),latency=latency,sizes=sizes,responses=responses)


def report(root,workers=4,base_override=None,project=None):
    root=Path(root).resolve();cfg=json.loads((root/'benchmark.json').read_text());base=Path(base_override or cfg['base_root'])
    if cfg.get('transport_amendment_sha256') and digest(root/'transport-amendment.json')!=cfg['transport_amendment_sha256']:
        raise ValueError('Transport amendment changed')
    for name,sha in cfg['code_sha256'].items():
        if digest(Path(__file__).parent/name)!=sha:raise ValueError('Frozen extension code changed: '+name)
    for name,field in [('results.json','base_results_sha256'),('per_environment.csv','base_per_environment_sha256'),('final-audit.json','base_final_audit_sha256')]:
        if digest(base/name)!=cfg[field]:raise ValueError('Parent benchmark changed')
    if project:
        from frontier_replay_portable import relocated_manifest
        manifest=relocated_manifest(root/'manifest.private.json',project)
    else:manifest=load_manifest(root/'manifest.private.json')
    names=list(manifest['environments'])
    tasks=[(str(root),name,row,a,m,e) for name,row in manifest['environments'].items() for a,m,e in ARMS]
    if not all((root/'runs'/a/n/'evaluation.private.json').exists() for _,n,_,a,_,_ in tasks):raise ValueError('Not all 200 extension episodes are accounted for')
    if workers==1:groups=list(map(replay,tasks))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:groups=list(pool.map(replay,tasks))
    original=json.loads((base/'results.json').read_text())
    with (base/'per_environment.csv').open() as f:original_rows=list(csv.DictReader(f))
    base_arms=[a for a in original['summary'] if a not in ('random','knn-sar','immediate-stop')]
    arms=base_arms+[a for a,_,_ in ARMS];all_arms=arms+['random','knn-sar','immediate-stop']
    records={a:{} for a in all_arms};usage={a:collections.Counter() for a,_,_ in ARMS};latency={a:[] for a in usage};sizes={a:[] for a in usage}
    for r in original_rows:
        v={k:(value if k in ('environment','group','arm') else float(value)) for k,value in r.items()}
        v.update(model_failed=v['provider_failed'],failure_kind='provider_rejection' if v['provider_failed'] else '')
        records[v['arm']][v['environment']]=v
    rationales=[]
    for g in groups:
        r=g['record'];a=r['arm'];records[a][r['environment']]=r
        usage[a].update(g['usage']);latency[a].extend(g['latency']);sizes[a].extend(g['sizes']);rationales.extend(g['rationales'])
    if any(set(v)!=set(names) for v in records.values()):raise ValueError('Unpaired or missing environments')
    rng=np.random.default_rng(20261106);indices=rng.integers(0,100,size=(10000,100));summary={}
    for a in all_arms:
        rows=[records[a][n] for n in names];rewards=[r['net_reward'] for r in rows]
        s=dict(environments=100,mean_net_reward=float(np.mean(rewards)),net_reward_ci95=interval(rewards,indices),
            mean_gain=float(np.mean([r['gain'] for r in rows])),mean_queries_used=float(np.mean([r['queries_used'] for r in rows])),
            stop_fraction=float(np.mean([r['stopped'] for r in rows])),failure_count=sum(bool(r['model_failed']) for r in rows),
            max_queries=max(r['queries_used'] for r in rows))
        if a in usage:
            s.update(usage=dict(usage[a]),median_call_seconds=float(np.median(latency[a])),p95_call_seconds=float(np.quantile(latency[a],.95)),
                max_observed_input_tokens=max([r['input'] for r in sizes[a]],default=None),max_observed_input_plus_output_tokens=max([r['total'] for r in sizes[a]],default=None))
        summary[a]=s
    comparisons=[]
    for a,b in itertools.combinations(arms,2):
        diff=np.array([records[a][n]['net_reward']-records[b][n]['net_reward'] for n in names])
        extension_pair=a in usage or b in usage
        comparisons.append(dict(a=a,b=b,n=100,mean_net_reward_difference=float(diff.mean()),paired_ci95=interval(diff,indices),
            simultaneous_ci95_all_28=interval(diff,indices,.05/28),simultaneous_ci95_extension_13=interval(diff,indices,.05/13) if extension_pair else None))
    failures=[r for a in arms for r in records[a].values() if r['model_failed']]
    # Keep failures in the primary endpoint; show complete-environment sensitivity.
    excluded=sorted({r['environment'] for r in failures});kept=[n for n in names if n not in excluded]
    sensitivity={a:float(np.mean([records[a][n]['net_reward'] for n in kept])) for a in all_arms} if kept else None
    result=dict(status='complete',model_conditions=8,environments=100,extension_episodes=200,
        extension_responses=sum(g['responses'] for g in groups),extension_executed_decisions=len(rationales),
        extension_failures=[r for r in failures if r['arm'] in usage],summary=summary,comparisons=comparisons,
        complete_environment_sensitivity=dict(excluded=excluded,remaining=len(kept),mean_net_reward=sensitivity),
        base_results_sha256=cfg['base_results_sha256'],analysis_sha256=digest(__file__),
        limitations=original['limitations']+[
            'These two arms were requested after reviewing the original six-arm results; this is an extension, not a prespecified eight-arm experiment.',
            'Qwen uses its free proxy native thinking mode, temperature 0.6 and a 16,384-token output cap. Codex has no effective output cap override; reasoning-effort labels are not equivalent across providers.',
            'The task instructions, observation, action schema, seeds and reward are shared. Provider system wrappers and tokenizers differ; reported prompt sizes are not directly a model-efficiency comparison.',
            'Qwen reasoning text is retained only as returned by its API and never replayed. Reasoning-token counts are not inferred when the proxy does not report them.'])
    save(root/'results.json',result)
    with (root/'per_environment.csv').open('w') as f:
        rows=[records[a][n] for a in all_arms for n in names];writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (root/'rationales.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rationales))
    plot(root,summary)
    save(root/'replay-audit.json',dict(status='PASS',episodes=200,executed_decisions=len(rationales),responses=sum(g['responses'] for g in groups),
        parent_audit_reused_sha256=cfg['base_final_audit_sha256'],results_sha256=digest(root/'results.json')))
    print(json.dumps(dict(status='complete',summary={a:summary[a] for a in usage},failures=len(result['extension_failures']))),flush=True)
    return result


def plot(root,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(summary);fig,(ax,bx)=plt.subplots(1,2,figsize=(12,6.2),gridspec_kw={'width_ratios':[1.5,1]})
    for i,a in enumerate(names):
        s=summary[a];color='#7754BA' if a=='astra-high' else '#C05B38' if a=='qwen-thinking' else '#4C8078' if a not in ('random','knn-sar','immediate-stop') else '#888888'
        lo,hi=s['net_reward_ci95'];ax.errorbar(s['mean_net_reward'],i,xerr=[[s['mean_net_reward']-lo],[hi-s['mean_net_reward']]],fmt='o',color=color,capsize=3)
        bx.barh(i,s['mean_queries_used'],color=color,alpha=.85)
    ax.set(yticks=range(len(names)),yticklabels=names,xlabel='Mean net reward (95% group-bootstrap CI)');ax.invert_yaxis()
    bx.set(yticks=range(len(names)),yticklabels=[],xlabel='Mean assays used',xlim=(0,78));bx.invert_yaxis()
    fig.suptitle('Same 100 environments · 75-decision cap · cost 0.01 per assay',fontweight='bold')
    fig.tight_layout();fig.savefig(root/'comparison.png',dpi=200);fig.savefig(root/'comparison.svg');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--base-override',type=Path);p.add_argument('--project',type=Path)
    a=p.parse_args();report(a.root,a.workers,a.base_override,a.project)
