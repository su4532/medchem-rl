"""Replay, audit, and compare the visible-rationale ablation without model calls."""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
import statistics

from benchmark import digest, save
from frontier_protocol import decision_record
from memory_benchmark import ContextEpisode
from memory_history_report import mean, interval
import memory_rationale_pilot as pilot
from memory_history_sdk import normalize_events

ROOT=pilot.ROOT


def read_csv(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def distribution(values):
    return dict(mean=mean(values),median=statistics.median(values),minimum=min(values),maximum=max(values))


def report(final=False):
    cfg=pilot.check()
    rows=json.loads((ROOT/'manifest.private.json').read_text())['environments']
    selections={s['environment']:s for s in json.loads((ROOT/'selection.json').read_text())['targets']}
    episodes=[];turns=[];thread_ids=[];reasoning_items=0;opaque_items=0;error_notifications=0;configuration_updates=0
    for rep in range(1,4):
        for eid,row in rows.items():
            for arm,model in pilot.ARMS:
                path=ROOT/f'replicate-{rep}'/arm/eid
                if not (path/'evaluation.private.json').exists():continue
                result=json.loads((path/'evaluation.private.json').read_text())
                ep=ContextEpisode(row);history=[];usage=[];cumulative=0
                for rp in sorted(path.glob('step-*.response.json')):
                    idx=int(rp.name.split('.')[0].split('-')[1]);prefix=path/f'step-{idx:03d}'
                    obs=ep.observation();assert idx==obs['query_count']
                    req=pilot.request(obs,row['all_references'],history,model)
                    assert json.loads(Path(str(prefix)+'.request.json').read_text())==req
                    rec=json.loads(rp.read_text());tid=rec['thread_id'];thread_ids.append(tid)
                    marker=json.loads(Path(str(prefix)+'.thread.json').read_text())
                    assert marker['thread_id']==tid and marker['model']==model
                    receipt=json.loads(Path(str(prefix)+'.receipt.json').read_text())
                    events_path=Path(str(prefix)+'.events.jsonl')
                    assert receipt['events_sha256']==digest(events_path) and receipt['application_retries']==0
                    events=[json.loads(line) for line in events_path.read_text().splitlines()]
                    norm=normalize_events(events)
                    assert all(rec[k]==v for k,v in norm.items())
                    for event in events:
                        params=event['params']
                        if 'threadId' in params:assert params['threadId']==tid
                        if 'turnId' in params:assert params['turnId']==norm['turn_id']
                        error_notifications+=event['method']=='error'
                    evidence=json.loads(Path(str(prefix)+'.history-evidence.json').read_text())
                    rollout_path=Path(str(prefix)+'.rollout.jsonl')
                    assert evidence['thread_id']==tid and evidence['rollout_sha256']==digest(rollout_path)
                    assert evidence['compacted_records']==0 and evidence['prior_reasoning_items_supplied']==0
                    rollout=[json.loads(line) for line in rollout_path.read_text().splitlines()]
                    assert not any(r.get('type')=='compacted' for r in rollout)
                    items=[r['payload'] for r in rollout if r.get('type')=='response_item']
                    assert all(i.get('type') in {'message','reasoning','configuration_update'} for i in items)
                    for item in items:
                        if item.get('type')=='configuration_update':
                            assert item=={'type':'configuration_update','reasoning':{'effort':'high'}}
                            configuration_updates+=1
                    contexts=[r['payload'] for r in rollout if r.get('type')=='turn_context']
                    assert contexts and all(c['model']==model and c['effort']=='high' for c in contexts)
                    answers=[i for i in items if i.get('type')=='message' and i.get('role')=='assistant']
                    assert len(answers)==1
                    texts=[c.get('text','') for i in items if i.get('type')=='message' and i.get('role')=='user' for c in i.get('content',[])]
                    assert texts.count(req['prompt'])==1
                    first_reason=next((i for i,item in enumerate(items) if item.get('type')=='reasoning'),len(items))
                    prompt_index=next(i for i,item in enumerate(items) if item.get('role')=='user' and any(c.get('text')==req['prompt'] for c in item.get('content',[])))
                    assert first_reason>prompt_index, 'Prior reasoning was loaded before current prompt'
                    reason=[i for i in items if i.get('type')=='reasoning']
                    assert len(reason)==evidence['generated_reasoning_items']
                    reasoning_items+=len(reason);opaque_items+=sum(bool(i.get('encrypted_content')) for i in reason)
                    u=rec['token_usage']['last'];window=rec['token_usage']['modelContextWindow']
                    usage.append(rec['token_usage']);cumulative+=u['inputTokens']+u['outputTokens']
                    turns.append(dict(arm=arm,replicate=rep,environment=eid,
                        target_id=row['target_overlay']['probe_target_id'],reference_count=len(row['all_references']),
                        decision=idx+1,input_tokens=u['inputTokens'],cached_input_tokens=u['cachedInputTokens'],
                        output_tokens=u['outputTokens'],reasoning_output_tokens=u['reasoningOutputTokens'],
                        retained_rationales=req['retained_rationales'],prior_reasoning_items_supplied=0,
                        model_context_window=window,input_context_fraction=u['inputTokens']/window if window else None,
                        cumulative_processed_tokens=cumulative,elapsed_seconds=rec['elapsed_seconds']))
                    failure=result['failure']
                    if failure and failure['decision_index']==idx:
                        try:decision_record(rec['response'],obs)
                        except (ValueError,json.JSONDecodeError):pass
                        else:raise AssertionError('Valid output marked as model failure')
                        assert failure['response_sha256']==digest(rp)
                        break
                    choice=decision_record(rec['response'],obs);action={'action':choice['action']}
                    transition=ep.step(action)
                    expected=dict(decision_index=idx,observation=obs,action=action,rationale=choice['rationale'],
                        transition=transition,response_sha256=digest(rp))
                    assert json.loads(Path(str(prefix)+'.transition.json').read_text())==expected
                    pilot.append_history(history,req,rec)
                assert ep.evaluation()==result['metrics']
                assert ep.observation()['terminated'] or result['failure']
                m=result['metrics'];ins=[u['last']['inputTokens'] for u in usage]
                episodes.append(dict(arm=arm,replicate=rep,environment=eid,
                    target_id=row['target_overlay']['probe_target_id'],reference_count=len(row['all_references']),
                    status=result['status'],net_reward=m['net_reward'],gain=m['improvement'],queries=m['query_count'],
                    decisions=len(usage),first_input_tokens=ins[0],last_input_tokens=ins[-1],peak_input_tokens=max(ins),
                    context_growth_tokens=ins[-1]-ins[0],context_growth_ratio=ins[-1]/ins[0],
                    total_input_tokens=sum(ins),total_output_tokens=sum(u['last']['outputTokens'] for u in usage),
                    total_reasoning_tokens=sum(u['last']['reasoningOutputTokens'] for u in usage),
                    total_cached_input_tokens=sum(u['last']['cachedInputTokens'] for u in usage),
                    model_context_window=usage[-1]['modelContextWindow'],
                    pool_overlap=bool(selections[eid]['this_environment_exact_pool_overlap_cids'])))
    assert len(thread_ids)==len(set(thread_ids)), 'A decision reused an inference thread'
    if final:assert len(episodes)==60,len(episodes)
    native=read_csv(pilot.PARENT/'per_episode.csv')
    historical=read_csv(pilot.previous.PREVIOUS/'per_episode.csv')
    oldturns=read_csv(pilot.PARENT/'context_growth.csv')
    summaries=[];environment_rows=[]
    for arm,model in pilot.ARMS:
        eligible=[eid for eid in rows if sum(e['arm']==arm and e['environment']==eid for e in episodes)==3]
        if not eligible:continue
        es=[e for e in episodes if e['arm']==arm and e['environment'] in eligible]
        per_env={};conditions={}
        for condition in ['control','ligand','all_history','all_rationale']:
            env_values={}
            for eid in eligible:
                if condition=='all_rationale':rr=[e for e in es if e['environment']==eid]
                elif condition=='all_history':rr=[e for e in native if e['arm']==arm and e['environment']==eid]
                else:rr=[e for e in historical if e['arm']==arm and e['environment']==eid and e['condition']==condition]
                assert len(rr)==3
                env_values[eid]={k:mean([float(r['queries_used'] if k=='queries' and condition in ['control','ligand'] else r[k]) for r in rr]) for k in ['net_reward','gain','queries']}
            per_env[condition]=env_values
            conditions[condition]={k:mean([v[k] for v in env_values.values()]) for k in ['net_reward','gain','queries']}
        comparisons={}
        for condition in ['control','ligand','all_history']:
            ds=[per_env['all_rationale'][eid]['net_reward']-per_env[condition][eid]['net_reward'] for eid in eligible]
            comparisons[condition]=dict(mean_reward_difference=mean(ds),exploratory_bootstrap_ci95=interval(ds),
                wins=sum(d>1e-10 for d in ds),ties=sum(abs(d)<=1e-10 for d in ds),losses=sum(d< -1e-10 for d in ds))
        keys=['first_input_tokens','last_input_tokens','peak_input_tokens','context_growth_tokens','context_growth_ratio','total_input_tokens','total_output_tokens','total_reasoning_tokens']
        context={k:distribution([e[k] for e in es]) for k in keys}
        ns=[e for e in native if e['arm']==arm and e['environment'] in eligible]
        native_context={k:distribution([float(e[k]) for e in ns]) for k in keys}
        context['maximum_context_fraction']=max(e['peak_input_tokens']/e['model_context_window'] for e in es)
        context['cached_fraction_of_input']=sum(e['total_cached_input_tokens'] for e in es)/sum(e['total_input_tokens'] for e in es)
        grouped=collections.defaultdict(list)
        for t in turns:
            if t['arm']==arm and t['environment'] in eligible:grouped[(t['replicate'],t['environment'])].append(t)
        increments=[]
        for group in grouped.values():
            group.sort(key=lambda t:t['decision'])
            increments += [b['input_tokens']-a['input_tokens'] for a,b in zip(group,group[1:])]
        context['input_growth_per_additional_decision']=distribution(increments) if increments else None
        aligned=[]
        previous_turn={(r['environment'],int(r['replicate']),int(r['decision'])):int(r['input_tokens']) for r in oldturns if r['arm']==arm}
        for t in turns:
            if t['arm']==arm and t['environment'] in eligible:
                key=(t['environment'],t['replicate'],t['decision'])
                if key in previous_turn:aligned.append(t['input_tokens']-previous_turn[key])
        context['matched_decision_index_input_difference']=dict(n=len(aligned),**distribution(aligned))
        for eid in eligible:
            ss=selections[eid];ee=[e for e in es if e['environment']==eid]
            environment_rows.append(dict(arm=arm,environment=eid,target_id=ss['target_id'],target=ss['target'],
                reference_count=ss['references'],exact_pool_overlap_compounds=len(ss['this_environment_exact_pool_overlap_cids']),
                **{c+'_reward':per_env[c][eid]['net_reward'] for c in per_env},
                mean_queries=mean([e['queries'] for e in ee]),mean_final_input=mean([e['last_input_tokens'] for e in ee])))
        summaries.append(dict(arm=arm,environments=len(eligible),episodes=len(es),means=conditions,
            comparisons=comparisons,context=context,prior_native_history_context=native_context,
            model_failures=sum(e['status']!='complete' for e in es),per_environment=per_env))
    result=dict(status='complete' if len(episodes)==60 else 'partial',completed_episodes=len(episodes),
        planned_episodes=60,summaries=summaries,limitations=cfg['comparisons'],
        context_definition='Actual input tokens including cache; accumulated visible transcript only. Hidden reasoning generated for the current decision is saved as evidence but never forwarded. Final/peak sizes also depend on trajectory length; aligned indices can have different selected molecules.',
        source_sha256=dict(run=digest(ROOT/'run.json'),native_history_episodes=digest(pilot.PARENT/'per_episode.csv'),
            historical_episodes=digest(pilot.previous.PREVIOUS/'per_episode.csv'),
            statistics_helpers=digest(pilot.HERE/'memory_history_report.py'),reporting_code=digest(__file__)))
    save(ROOT/'results.json',result)
    save(ROOT/'evidence-audit.json',dict(status='PASS',scope='completed episodes',episodes=len(episodes),
        decisions=len(turns),unique_inference_threads=len(set(thread_ids)),tool_events=0,compactions=0,
        prior_reasoning_items_supplied=0,generated_reasoning_items=reasoning_items,generated_opaque_reasoning_items=opaque_items,
        application_retries=0,error_notifications=error_notifications,
        high_effort_configuration_updates=configuration_updates,
        model_calls_during_audit=0,code_sha256=digest(__file__)))
    for name,data in [('per_episode.csv',episodes),('context_growth.csv',turns),('per_environment.csv',environment_rows)]:
        if data:
            with (ROOT/name).open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    lines=[f'ALL REFERENCES + VISIBLE RATIONALES, NO PRIOR COT: {len(episodes)}/60 episodes','']
    for s in summaries:
        lines.append(s['arm']+f" ({s['environments']} fully replicated environments)")
        for c,m in s['means'].items():lines.append(f"  {c}: reward {m['net_reward']:.4f}; gain {m['gain']:.4f}; assays {m['queries']:.2f}")
        for c,d in s['comparisons'].items():lines.append(f"  Change vs {c}: {d['mean_reward_difference']:+.4f}; exploratory 95% CI {d['exploratory_bootstrap_ci95']}")
        c=s['context'];lines.extend([f"  Median initial/final input: {c['first_input_tokens']['median']:,.0f} / {c['last_input_tokens']['median']:,.0f}; maximum {c['peak_input_tokens']['maximum']:,.0f}",
            f"  Mean input increase per additional decision: {c['input_growth_per_additional_decision']['mean']:,.0f} tokens",''])
    lines.extend([result['limitations'],result['context_definition']])
    (ROOT/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    if final:plot(turns,oldturns,summaries)
    print(json.dumps(dict(status=result['status'],episodes=len(episodes),decisions=len(turns))))


def plot(turns,oldturns,summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
    for col,(arm,_) in enumerate(pilot.ARMS):
        for row,(data,label,color) in enumerate([(oldturns,'Prior reasoning retained','#8a70a8'),(turns,'Visible rationales retained','#278785')]):
            groups=collections.defaultdict(list)
            for t in data:
                if t['arm']==arm:groups[(t['environment'],t['replicate'])].append(t)
            for group in groups.values():
                group.sort(key=lambda t:int(t['decision']))
                axes[row,col].plot([int(t['decision']) for t in group],[int(t['input_tokens'])/1000 for t in group],color=color,alpha=.35,lw=1)
            axes[row,col].set_title(arm.split('-')[0].title()+' · '+label,fontsize=10)
            axes[row,col].grid(alpha=.15);axes[row,col].spines[['top','right']].set_visible(False)
    for ax in axes[1]:ax.set_xlabel('Decision')
    for ax in axes[:,0]:ax.set_ylabel('Input context (thousand tokens)')
    fig.suptitle('All references: context growth with and without prior reasoning')
    fig.text(.5,.015,'Same 10 environments × 3 repeats · each line is one episode · paths and lengths can differ',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,.96])
    for ext in ['png','pdf']:fig.savefig(ROOT/f'context-comparison.{ext}',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));x=np.arange(len(summaries));width=.19
    for i,(condition,label,color) in enumerate([('control','No references','#b6bdc7'),('ligand','One reference','#8ca9d0'),
            ('all_history','All + prior reasoning','#8a70a8'),('all_rationale','All + rationales only','#278785')]):
        bars=ax.bar(x+(i-1.5)*width,[s['means'][condition]['net_reward'] for s in summaries],width,label=label,color=color)
        ax.bar_label(bars,fmt='%.3f',fontsize=8,padding=3)
    ax.set_xticks(x,[s['arm'].split('-')[0].title() for s in summaries]);ax.set_ylabel('Mean final net reward')
    ax.set_title('Same 10 environments · 3 repeats per model',pad=44)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    ax.set_ylim(top=max(s['means'][c]['net_reward'] for s in summaries for c in s['means'])*1.16)
    fig.text(.5,.025,'Descriptive comparison; transcript representation and inference time also differ.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,1])
    for ext in ['png','pdf']:fig.savefig(ROOT/f'pilot-comparison.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--final',action='store_true')
    report(parser.parse_args().final)
