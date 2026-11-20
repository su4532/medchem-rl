"""Offline replay audit, historical comparison and context-growth plots."""
from __future__ import annotations
import argparse
import collections
import csv
import json
from pathlib import Path
import statistics

import numpy as np

from benchmark import digest, save
from frontier_protocol import decision_record
from memory_benchmark import ContextEpisode
from memory_history_pilot import ROOT, PREVIOUS, ARMS, check, request
from memory_history_sdk import normalize_events


def mean(values):
    return statistics.mean(values) if values else None


def interval(values):
    values=np.array(values,dtype=float)
    rng=np.random.default_rng(20261112)
    draws=values[rng.integers(len(values),size=(10000,len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(draws,[.025,.975])]


def report(final=False):
    cfg=check();rows=json.loads((ROOT/'manifest.private.json').read_text())['environments']
    selections=json.loads((ROOT/'selection.json').read_text())['targets']
    selected={s['environment']:s for s in selections}
    episodes=[];turns=[];thread_ids=[];errors=[];reasoning_items=0;opaque_items=0
    for rep in range(1,cfg['repeats']+1):
        for eid,row in rows.items():
            for arm,model in ARMS:
                path=ROOT/f'replicate-{rep}'/arm/eid
                dest=path/'evaluation.private.json'
                if not dest.exists():continue
                result=json.loads(dest.read_text());ep=ContextEpisode(row);usage=[];responses=0
                tid=json.loads((path/'thread.json').read_text())['thread_id'];thread_ids.append(tid)
                failure=result['failure']
                for rp in sorted(path.glob('step-*.response.json')):
                    idx=int(rp.name.split('.')[0].split('-')[1]);prefix=path/f'step-{idx:03d}'
                    assert idx==ep.observation()['query_count']
                    rec=json.loads(rp.read_text());obs=ep.observation()
                    assert rec['thread_id']==tid
                    saved=json.loads(Path(str(prefix)+'.request.json').read_text())
                    assert saved==request(obs,row['all_references'],idx==0,model)
                    events_path=Path(str(prefix)+'.events.jsonl')
                    receipt=json.loads(Path(str(prefix)+'.receipt.json').read_text())
                    assert receipt['events_sha256']==digest(events_path)
                    raw_events=[json.loads(s) for s in events_path.read_text().splitlines()]
                    norm=normalize_events(raw_events)
                    for event in raw_events:
                        params=event['params']
                        if 'threadId' in params:assert params['threadId']==tid
                        if 'turnId' in params:assert params['turnId']==norm['turn_id']
                    assert all(rec[k]==v for k,v in norm.items())
                    responses+=1;usage.append(rec['token_usage'])
                    u=rec['token_usage']['last'];window=rec['token_usage']['modelContextWindow']
                    turns.append(dict(arm=arm,replicate=rep,environment=eid,target_id=row['target_overlay']['probe_target_id'],
                        reference_count=len(row['all_references']),decision=idx+1,
                        input_tokens=u['inputTokens'],cached_input_tokens=u['cachedInputTokens'],
                        output_tokens=u['outputTokens'],reasoning_output_tokens=u['reasoningOutputTokens'],
                        model_context_window=window,input_context_fraction=u['inputTokens']/window if window else None,
                        cumulative_processed_tokens=rec['token_usage']['total']['totalTokens'],
                        elapsed_seconds=rec['elapsed_seconds']))
                    if failure and failure['decision_index']==idx:
                        try:decision_record(rec['response'],obs)
                        except (ValueError,json.JSONDecodeError):pass
                        else:raise AssertionError('Valid answer marked as model failure')
                        assert failure['response_sha256']==digest(rp)
                        break
                    decision=decision_record(rec['response'],obs);action={'action':decision['action']}
                    transition=ep.step(action)
                    expected=dict(decision_index=idx,observation=obs,action=action,rationale=decision['rationale'],
                        transition=transition,response_sha256=digest(rp))
                    assert json.loads(Path(str(prefix)+'.transition.json').read_text())==expected
                assert ep.evaluation()==result['metrics']
                assert ep.observation()['terminated'] or failure
                history_path=path/'history-evidence.json'
                if not history_path.exists():
                    if final:raise AssertionError('Missing final thread evidence')
                    continue
                history=json.loads(history_path.read_text())
                assert history['thread_id']==tid and history['compacted_records']==0
                assert history['rollout_sha256']==digest(path/'thread-rollout.jsonl')
                rollout=[json.loads(line) for line in (path/'thread-rollout.jsonl').read_text().splitlines()]
                response_items=[r['payload'] for r in rollout if r.get('type')=='response_item']
                assistant_items=[i for i in response_items if i.get('type')=='message' and i.get('role')=='assistant']
                assert len(assistant_items)==responses
                user_text=[c.get('text') for i in response_items if i.get('type')=='message' and i.get('role')=='user' for c in i.get('content',[])]
                for request_path in sorted(path.glob('step-*.request.json')):
                    prompt=json.loads(request_path.read_text())['prompt']
                    assert user_text.count(prompt)==1, 'Prompt missing or duplicated in native history'
                reasoning_items+=history['reasoning_items'];opaque_items+=history['opaque_reasoning_items']
                m=result['metrics'];ins=[u['last']['inputTokens'] for u in usage]
                episode=dict(arm=arm,replicate=rep,environment=eid,target_id=row['target_overlay']['probe_target_id'],
                    reference_count=len(row['all_references']),status=result['status'],net_reward=m['net_reward'],
                    gain=m['improvement'],queries=m['query_count'],decisions=responses,
                    first_input_tokens=ins[0],last_input_tokens=ins[-1],peak_input_tokens=max(ins),
                    context_growth_tokens=ins[-1]-ins[0],context_growth_ratio=ins[-1]/ins[0],
                    total_input_tokens=sum(ins),total_output_tokens=sum(u['last']['outputTokens'] for u in usage),
                    total_reasoning_tokens=sum(u['last']['reasoningOutputTokens'] for u in usage),
                    total_cached_input_tokens=sum(u['last']['cachedInputTokens'] for u in usage),
                    model_context_window=usage[-1]['modelContextWindow'],
                    pool_overlap=bool(selected[eid]['this_environment_exact_pool_overlap_cids']))
                episodes.append(episode)
    assert len(thread_ids)==len(set(thread_ids)), 'Episodes shared a thread'
    if final:assert len(episodes)==cfg['planned_episodes'],len(episodes)
    old=list(csv.DictReader((PREVIOUS/'per_episode.csv').open()))
    summaries=[];environment_rows=[]
    for arm,model in ARMS:
        eligible=[eid for eid in rows if sum(e['arm']==arm and e['environment']==eid for e in episodes)==cfg['repeats']]
        if not eligible:continue
        es=[e for e in episodes if e['arm']==arm and e['environment'] in eligible]
        conditions={}
        per_env={}
        for condition in ['control','ligand','all_history']:
            vals=[];env_values={}
            for eid in eligible:
                if condition=='all_history':
                    rr=[e for e in es if e['environment']==eid]
                    value={k:mean([r[k] for r in rr]) for k in ['net_reward','gain','queries']}
                else:
                    rr=[r for r in old if r['arm']==arm and r['environment']==eid and r['condition']==condition]
                    assert len(rr)==3
                    value={k:mean([float(r[oldkey]) for r in rr]) for k,oldkey in [('net_reward','net_reward'),('gain','gain'),('queries','queries_used')]}
                env_values[eid]=value;vals.append(value)
            conditions[condition]={k:mean([v[k] for v in vals]) for k in vals[0]}
            per_env[condition]=env_values
        comparisons={}
        for condition in ['control','ligand']:
            ds=[per_env['all_history'][eid]['net_reward']-per_env[condition][eid]['net_reward'] for eid in eligible]
            comparisons[condition]=dict(mean_reward_difference=mean(ds),exploratory_bootstrap_ci95=interval(ds),
                wins=sum(x>1e-10 for x in ds),ties=sum(abs(x)<=1e-10 for x in ds),losses=sum(x< -1e-10 for x in ds))
        context={k:dict(mean=mean([e[k] for e in es]),median=statistics.median(e[k] for e in es),
            minimum=min(e[k] for e in es),maximum=max(e[k] for e in es)) for k in
            ['first_input_tokens','last_input_tokens','peak_input_tokens','context_growth_tokens','context_growth_ratio','total_input_tokens','total_output_tokens','total_reasoning_tokens']}
        context['maximum_context_fraction']=max(e['peak_input_tokens']/e['model_context_window'] for e in es)
        context['cached_fraction_of_input']=sum(e['total_cached_input_tokens'] for e in es)/sum(e['total_input_tokens'] for e in es)
        context['observed_windows']=sorted(set(e['model_context_window'] for e in es))
        grouped_turns=collections.defaultdict(list)
        for t in turns:
            if t['arm']==arm and t['environment'] in eligible:
                grouped_turns[(t['replicate'],t['environment'])].append(t)
        increments=[]
        for group in grouped_turns.values():
            group.sort(key=lambda t:t['decision'])
            increments += [b['input_tokens']-a['input_tokens'] for a,b in zip(group,group[1:])]
        context['input_growth_per_additional_decision']=dict(mean=mean(increments),median=statistics.median(increments) if increments else None,
            minimum=min(increments) if increments else None,maximum=max(increments) if increments else None)
        for eid in eligible:
            ee=[e for e in es if e['environment']==eid]
            environment_rows.append(dict(arm=arm,environment=eid,target_id=selected[eid]['target_id'],
                target=selected[eid]['target'],reference_count=selected[eid]['references'],
                exact_pool_overlap_compounds=len(selected[eid]['this_environment_exact_pool_overlap_cids']),
                control_reward=per_env['control'][eid]['net_reward'],single_reference_reward=per_env['ligand'][eid]['net_reward'],
                all_references_history_reward=per_env['all_history'][eid]['net_reward'],
                mean_queries=mean([e['queries'] for e in ee]),mean_first_input=mean([e['first_input_tokens'] for e in ee]),
                mean_last_input=mean([e['last_input_tokens'] for e in ee]),max_input=max(e['peak_input_tokens'] for e in ee),
                mean_context_growth_ratio=mean([e['context_growth_ratio'] for e in ee])))
        no_overlap=[eid for eid in eligible if not selected[eid]['this_environment_exact_pool_overlap_cids']]
        comparisons['without_pool_overlap']={condition:dict(environments=len(no_overlap),mean_reward_difference=mean([
            per_env['all_history'][eid]['net_reward']-per_env[condition][eid]['net_reward'] for eid in no_overlap])) for condition in ['control','ligand']}
        summaries.append(dict(arm=arm,environments=len(eligible),episodes=len(es),means=conditions,comparisons=comparisons,
            context=context,per_environment=per_env,model_failures=sum(e['status']!='complete' for e in es)))
    result=dict(status='complete' if len(episodes)==cfg['planned_episodes'] else 'partial',completed_episodes=len(episodes),
        planned_episodes=cfg['planned_episodes'],summaries=summaries,limitations=cfg['comparisons'],
        source_sha256=dict(pilot_run=digest(ROOT/'run.json'),prior_per_episode=digest(PREVIOUS/'per_episode.csv'),
                           reporting_code=digest(__file__)),
        context_definition='Actual input tokens on each inference, including cached tokens, are context usage. Sum of input/output across turns is cumulative processing, not context size. Native encrypted reasoning is retained; its text is neither requested nor reported.',
        sdk_prompt_note=cfg['sdk_prompt_note'])
    save(ROOT/'results.json',result)
    save(ROOT/'evidence-audit.json',dict(status='PASS',scope='completed episodes',episodes=len(episodes),
        decisions=len(turns),unique_threads=len(set(thread_ids)),tool_events=0,compactions=0,
        native_reasoning_items=reasoning_items,opaque_reasoning_items=opaque_items,model_calls_during_audit=0,
        code_sha256=digest(__file__)))
    for name,data in [('per_episode.csv',episodes),('context_growth.csv',turns),('per_environment.csv',environment_rows)]:
        if data:
            with (ROOT/name).open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    lines=[f"ALL-REFERENCE + NATIVE HISTORY PILOT: {len(episodes)}/{cfg['planned_episodes']} episodes",'']
    for s in summaries:
        lines += [s['arm']+f" ({s['environments']} fully replicated environments)"]
        for c,m in s['means'].items():lines += [f"  {c}: reward {m['net_reward']:.4f}; gain {m['gain']:.4f}; assays {m['queries']:.2f}"]
        for c in ['control','ligand']:
            d=s['comparisons'][c];lines += [f"  Change vs prior {c}: {d['mean_reward_difference']:+.4f}; exploratory 95% CI {d['exploratory_bootstrap_ci95']}"]
        c=s['context'];lines += [f"  Median first/last input: {c['first_input_tokens']['median']:,.0f} / {c['last_input_tokens']['median']:,.0f}; max input {c['peak_input_tokens']['maximum']:,.0f}; max fraction {c['maximum_context_fraction']:.1%}",
            f"  Median within-episode context growth: {c['context_growth_ratio']['median']:.2f}x; mean cumulative input: {c['total_input_tokens']['mean']:,.0f}",'']
    lines += [result['limitations'],result['context_definition'],result['sdk_prompt_note']]
    (ROOT/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    if final:plot(episodes,turns,summaries)
    print(json.dumps({k:result[k] for k in ['status','completed_episodes','planned_episodes']},indent=2))


def plot(episodes,turns,summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(11,4.6))
    grid=fig.add_gridspec(1,3,width_ratios=[1,1,.045],left=.08,right=.91,bottom=.20,top=.79,wspace=.25)
    axes=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1])]
    axes[1].sharey(axes[0]);axes[1].tick_params(labelleft=False)
    color_axis=fig.add_subplot(grid[0,2])
    cmap=plt.get_cmap('viridis');norm=plt.Normalize(1,71)
    for ax,(arm,_) in zip(axes,ARMS):
        groups=collections.defaultdict(list)
        for row in turns:
            if row['arm']==arm:groups[(row['replicate'],row['environment'])].append(row)
        for group in groups.values():
            group.sort(key=lambda r:r['decision'])
            ax.plot([r['decision'] for r in group],[r['input_tokens']/1000 for r in group],
                color=cmap(norm(group[0]['reference_count'])),alpha=.65,lw=1.2)
        ax.set_title(arm.replace('-high','').title()+' · high')
        ax.set_xlabel('Decision');ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Input context (thousand tokens, including cache)')
    fig.suptitle('All verified recalled compounds + continuing reasoning history',fontsize=13)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=color_axis,label='Reference compounds')
    fig.text(.45,.04,'10 environments × 3 repeats per model · each line is one episode · no compaction',ha='center',fontsize=9)
    for ext in ['png','pdf']:fig.savefig(ROOT/f'context-growth.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    xs=np.arange(len(summaries));width=.24
    for i,(condition,label,color) in enumerate([('control','Prior: no reference','#b2b7be'),('ligand','Prior: one reference','#8da9cf'),('all_history','All references + history','#4d5494')]):
        ax.bar(xs+(i-1)*width,[s['means'][condition]['net_reward'] for s in summaries],width,label=label,color=color)
    ax.set_xticks(xs,[s['arm'].replace('-high','').title() for s in summaries]);ax.set_ylabel('Mean final net reward')
    ax.set_title('Same 10 environments: descriptive comparison',pad=35)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.02),ncol=3,frameon=False)
    fig.text(.5,.02,'Reference coverage, history and transport changed together; effects are not separable.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.05,1,1])
    for ext in ['png','pdf']:fig.savefig(ROOT/f'pilot-comparison.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');a=p.parse_args();report(a.final)
