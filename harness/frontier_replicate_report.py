"""Replay fresh repeats and quantify within-environment variability."""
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
from frontier_replicate import ARMS,check
from frontier_report import interval,provider_rejection
import frontier_extension_report as history
from frontier_extension import QWEN
from frontier_replicate_stream import recovery_attempts,recover_finished_stream
from frontier_replicate_codex import recovery_attempts as codex_recovery_attempts,require_completed_review
from run import load_manifest

_verify_original=history.verify_failure_without_answer
_response_original=history.response_record


def response_record(root,prefix,request):
    if request['model']==QWEN:
        if Path(str(prefix)+'.finished-stream-recovery.json').exists():return recover_finished_stream(root,request,prefix)
        interrupted=recovery_attempts(root,request,prefix)
        result=_response_original(root,prefix,request)
        if interrupted and result['transport']['attempt']<=max(interrupted):raise ValueError('Interrupted response reused as complete')
        return result
    interrupted=codex_recovery_attempts(root/'runtime',request,prefix)
    saved=json.loads(Path(str(prefix)+'.response.json').read_text())
    receipt=json.loads(Path(str(prefix)+f".attempt-{saved['transport']['attempt']}.receipt.json").read_text())
    if receipt['returncode'] is None:require_completed_review(prefix,saved['transport']['attempt'])
    result=_response_original(root,prefix,request)
    if interrupted and result['transport']['attempt']<=max(interrupted):raise ValueError('Failed Codex startup reused as complete')
    return result


def verify_failure(root,prefix,request,failure):
    if request['model']!=QWEN:codex_recovery_attempts(root/'runtime',request,prefix)
    if request['model']!=QWEN and failure['kind']=='provider_rejection':
        found=provider_rejection(prefix.parent)
        if found is None or found['decision_index']!=failure['decision_index']:raise ValueError('Unproven Codex rejection')
        return
    return _verify_original(root,prefix,request,failure)


history.verify_failure_without_answer=verify_failure
history.response_record=response_record


def replay(task):
    replicate,original=task;result=history.replay(original)
    result['missing_usage_responses']=result['responses']-len(result['sizes'])
    result['missing_latency_responses']=sum(v is None for v in result['latency'])
    result['latency']=[v for v in result['latency'] if v is not None]
    result['record']['replicate']=replicate
    for r in result['rationales']:r['replicate']=replicate
    return result


def variability(matrix,indices=None):
    """Rows are repeats, columns are paired environments, never independent rows."""
    matrix=np.asarray(matrix,dtype=float)
    if matrix.ndim!=2 or matrix.shape[0]!=3 or not np.isfinite(matrix).all():raise ValueError('Expected three complete finite repeats')
    variance=matrix.var(axis=0,ddof=1);sd=np.sqrt(variance);n=matrix.shape[1]
    result=dict(rms_within_environment_sd=float(np.sqrt(variance.mean())),
        mean_within_environment_sd=float(sd.mean()),median_within_environment_sd=float(np.median(sd)),
        mean_within_environment_range=float(np.ptp(matrix,axis=0).mean()),
        mean_absolute_repeat_difference=float(np.mean([np.abs(matrix[a]-matrix[b]) for a,b in itertools.combinations(range(3),2)])),
        suite_mean_sd_across_three_repeats=float(matrix.mean(axis=1).std(ddof=1)),
        nominal_single_repeat_mean_mcse=float(np.sqrt(variance.mean()/n)),
        nominal_triplicate_mean_mcse=float(np.sqrt(variance.mean()/(3*n))))
    if indices is not None:result['rms_within_environment_sd_ci95']=[float(v) for v in np.quantile(np.sqrt(variance[indices].mean(axis=1)),[.025,.975])]
    return result


def analyze(records,actions,names,indices):
    """Key every comparison by (replicate, condition, environment)."""
    arms=[a for a,_,_ in ARMS];lookup={(int(r['replicate']),r['arm'],r['environment']):r for r in records}
    expected={(rep,a,n) for rep in (1,2,3) for a in arms for n in names}
    if len(lookup)!=len(records) or set(lookup)!=expected:raise ValueError('Missing, duplicated or unpaired repeat cells')
    rewards={};summaries={};pairs=[];per_environment=[]
    for a in arms:
        reward=np.array([[lookup[rep,a,n]['net_reward'] for n in names] for rep in (1,2,3)],dtype=float);rewards[a]=reward
        queries=np.array([[lookup[rep,a,n]['queries_used'] for n in names] for rep in (1,2,3)],dtype=float)
        means=reward.mean(axis=0);first_match=[];trajectory_match=[]
        for n in names:
            for left,right in itertools.combinations((1,2,3),2):
                x=actions[left,a,n];y=actions[right,a,n]
                if x and y:first_match.append(x[0]==y[0])
                if not lookup[left,a,n]['model_failed'] and not lookup[right,a,n]['model_failed']:
                    trajectory_match.append(x==y)
            values=[lookup[rep,a,n] for rep in (1,2,3)]
            per_environment.append(dict(arm=a,environment=n,group=values[0]['group'],
                **{f'reward_r{rep}':lookup[rep,a,n]['net_reward'] for rep in (1,2,3)},
                mean_reward=float(np.mean([v['net_reward'] for v in values])),
                reward_sd=float(np.std([v['net_reward'] for v in values],ddof=1)),
                reward_range=float(np.ptp([v['net_reward'] for v in values])),
                **{f'assays_r{rep}':lookup[rep,a,n]['queries_used'] for rep in (1,2,3)},
                failure_count=sum(bool(v['model_failed']) for v in values)))
        summaries[a]=dict(environments=len(names),repeats=3,episodes=3*len(names),
            replicate_means=[float(v) for v in reward.mean(axis=1)],mean_net_reward=float(means.mean()),
            net_reward_ci95=interval(means,indices),reward_variability=variability(reward,indices),
            mean_gain=float(np.mean([lookup[rep,a,n]['gain'] for rep in (1,2,3) for n in names])),
            mean_queries=float(queries.mean()),replicate_mean_queries=[float(v) for v in queries.mean(axis=1)],
            assay_variability=variability(queries),
            failures_by_replicate=[sum(bool(lookup[rep,a,n]['model_failed']) for n in names) for rep in (1,2,3)],
            stop_fraction_by_replicate=[float(np.mean([lookup[rep,a,n]['stopped'] for n in names])) for rep in (1,2,3)],
            first_action_agreement=float(np.mean(first_match)) if first_match else None,first_action_pairs=len(first_match),
            full_trajectory_agreement=float(np.mean(trajectory_match)) if trajectory_match else None,successful_trajectory_pairs=len(trajectory_match))
        for left,right in itertools.combinations(range(3),2):
            delta=reward[right]-reward[left]
            pairs.append(dict(arm=a,left_replicate=left+1,right_replicate=right+1,
                mean_reward_change=float(delta.mean()),paired_ci95=interval(delta,indices),
                simultaneous_ci95_all_24=interval(delta,indices,.05/24)))
    contrasts=[]
    for a,b in itertools.combinations(arms,2):
        delta=(rewards[a]-rewards[b]).mean(axis=0)
        contrasts.append(dict(a=a,b=b,environments=len(names),mean_reward_difference=float(delta.mean()),
            paired_ci95=interval(delta,indices),simultaneous_ci95_all_28=interval(delta,indices,.05/28)))
    failures=[r for r in records if r['model_failed']]
    excluded=sorted({r['environment'] for r in failures});kept=[i for i,n in enumerate(names) if n not in excluded]
    ranks={str(rep):sorted(arms,key=lambda a:-rewards[a][rep-1].mean()) for rep in (1,2,3)}
    result=dict(status='complete',environments=len(names),model_conditions=8,replicates=3,episodes=len(records),
        summary=summaries,replicate_changes=pairs,model_comparisons=contrasts,replicate_rank_orders=ranks,
        failures=failures,complete_environment_sensitivity=dict(excluded=excluded,remaining=len(kept),
            mean_net_reward={a:float(v[:,kept].mean()) for a,v in rewards.items()} if kept else None))
    return result,per_environment,rewards


def write_csv(path,rows):
    with path.open('w') as output:
        writer=csv.DictWriter(output,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def report(root,workers=4,project=None):
    root=Path(root).resolve();cfg=check(root,online=False)
    if project:
        from frontier_replay_portable import relocated_manifest
        manifest=relocated_manifest(root/'manifest.private.json',project)
    else:manifest=load_manifest(root/'manifest.private.json')
    names=list(manifest['environments']);arms=[a for a,_,_ in ARMS]
    tasks=[(rep,(str(root/f'replicate-{rep}'),n,row,a,m,e)) for rep in (2,3) for n,row in manifest['environments'].items() for a,m,e in ARMS]
    if not all((Path(t[1][0])/'runs'/t[1][3]/t[1][1]/'evaluation.private.json').exists() for t in tasks):raise ValueError('Not all 1600 new episodes are accounted for')
    if workers==1:groups=list(map(replay,tasks))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:groups=list(pool.map(replay,tasks))
    records=[];actions={};rationales=[];usage={};latencies=collections.defaultdict(list);sizes=collections.defaultdict(list)
    with (root/'replicate-1/extension/per_environment.csv').open() as source:
        for r in csv.DictReader(source):
            if r['arm'] not in arms:continue
            r={k:(v if k in ['environment','group','arm','failure_kind'] else float(v)) for k,v in r.items()}
            r['replicate']=1;records.append(r)
    original_actions=json.loads((root/'replicate-1/actions.json').read_text())
    for a,values in original_actions.items():
        for n,v in values.items():actions[1,a,n]=v['actions']
    for label in ('base','extension'):
        original=json.loads((root/f'replicate-1/{label}/results.json').read_text())
        for a,s in original['summary'].items():
            if a in arms and 'usage' in s:usage[1,a]=collections.Counter(s['usage'])
    for g in groups:
        r=g['record'];rep=r['replicate'];a=r['arm'];records.append(r)
        actions[rep,a,r['environment']]=[v['action'] for v in g['rationales']]
        usage.setdefault((rep,a),collections.Counter()).update(g['usage']);latencies[rep,a].extend(g['latency']);sizes[rep,a].extend(g['sizes']);rationales.extend(g['rationales'])
    rng=np.random.default_rng(20261109);indices=rng.integers(0,len(names),size=(10000,len(names)))
    result,environment_rows,rewards=analyze(records,actions,names,indices)
    result.update(new_episodes=1600,new_responses=sum(g['responses'] for g in groups),new_executed_decisions=len(rationales),
        configuration_sha256=digest(root/'benchmark.json'),analysis_sha256=digest(__file__),
        new_responses_without_usage=sum(g['missing_usage_responses'] for g in groups),
        new_responses_without_latency=sum(g['missing_latency_responses'] for g in groups),
        token_usage={str(rep):{a:dict(usage[rep,a]) for a in arms} for rep in (1,2,3)},
        new_call_statistics={str(rep):{a:dict(median_seconds=float(np.median(latencies[rep,a])),
            p95_seconds=float(np.quantile(latencies[rep,a],.95)),max_input_tokens=max([v['input'] for v in sizes[rep,a]],default=None),
            max_input_plus_output_tokens=max([v['total'] for v in sizes[rep,a]],default=None)) for a in arms} for rep in (2,3)},
        limitations=[
            'Three repeats provide a preliminary estimate of within-environment variability; individual environment SD estimates remain noisy.',
            'All repeats share starts, menu seeds, structures, budgets, cost and prompts. Differences include model sampling and any unexposed backend revisions or temporal effects; these sources cannot be separated.',
            'The triplicate extension was requested after inspecting the first repeat. All paired groups and all failures are retained in the primary analysis.',
            'Bootstrap resamples the 100 provenance groups, keeping all three repeats and eight conditions together. It does not treat 300 episodes per condition as 300 independent environments.',
            'Nominal Monte Carlo SE assumes independent repeated sampling without shared drift; it is a diagnostic, not the main population confidence interval.',
            'Qwen native thinking, tokenizer, temperature 0.6 and 16384-token cap differ from Codex reasoning-effort controls. Provider prompt wrappers also differ.',
            'Qwen uses streaming throughout R2/R3, matching the repaired R1 transport. The first 17 R1 answers used nonstreaming transport and were retained; unanswered transport failures were logged.',
            'Local clamshell sleep interrupted connections. Complete Codex answers were recovered without inference after recognizing an exact reconnect notification. Individually reviewed incomplete Qwen streams were preserved and retried at the same decision; interrupted calls without usage cannot be included in token totals.',
            'Some Codex calls switched from WebSockets to HTTPS after DNS failures. Exact client notifications were admitted without relaxing the single completed answer, usage, exit-code or no-tool checks; saved complete answers were reused without inference. Separately reviewed incomplete Qwen network streams were retained and retried only when no complete final answer or terminal stream evidence was present.',
            'Token usage includes only returned usage records; failed requests without usage and preflight probes are excluded. Reasoning tokens are already included in output tokens.'])
    result['limitations'].append('A further sleep interrupted Qwen streams and Codex startup/routing. Individually reviewed attempts without model answers were preserved and retried using the same Codex command and workspace-policy loader; no policy or authentication checks were bypassed.')
    result['limitations'].append('The user switched Codex accounts and requested continuation. Authentication failures and process exits were reviewed without changing model settings. One completed Codex answer had an unobserved process exit, and one Qwen final answer lost usage/DONE metadata; both were retained without resampling. Missing elapsed time and usage remain unknown and are excluded from their respective totals/statistics. Account-dependent backend or routing effects cannot be separated from sampling and temporal effects.')
    save(root/'results.json',result)
    records.sort(key=lambda r:(r['arm'],r['environment'],r['replicate']));write_csv(root/'per_episode.csv',records)
    write_csv(root/'per_environment_variability.csv',environment_rows)
    (root/'rationales.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rationales))
    plot(root,result,rewards)
    save(root/'replay-audit.json',dict(status='PASS',new_episodes=1600,new_responses=result['new_responses'],
        new_executed_decisions=len(rationales),original_episodes_reused=800,results_sha256=digest(root/'results.json')))
    print(json.dumps({'status':'complete','episodes':2400,'new_responses':result['new_responses'],
        'summary':{a:{k:s[k] for k in ['replicate_means','mean_net_reward','mean_queries','failures_by_replicate']} for a,s in result['summary'].items()}}),flush=True)


def plot(root,result,rewards):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    arms=list(rewards);fig,axes=plt.subplots(1,3,figsize=(14,6),sharey=True)
    for i,a in enumerate(arms):
        s=result['summary'][a];lo,hi=s['net_reward_ci95'];color='#7754BA' if a=='astra-high' else '#C05B38' if a=='qwen-thinking' else '#4C8078'
        axes[0].errorbar(s['mean_net_reward'],i,xerr=[[s['mean_net_reward']-lo],[hi-s['mean_net_reward']]],fmt='o',color=color,capsize=3)
        axes[1].barh(i,s['mean_queries'],color=color,alpha=.85)
        v=s['reward_variability'];lo,hi=v['rms_within_environment_sd_ci95'];center=v['rms_within_environment_sd']
        axes[2].errorbar(center,i,xerr=[[center-lo],[hi-center]],fmt='o',color=color,capsize=3)
    axes[0].set(yticks=range(len(arms)),yticklabels=arms,xlabel='Mean net reward (95% group-bootstrap CI)');axes[0].invert_yaxis()
    axes[1].set_xlabel('Mean assays used');axes[2].set_xlabel('Within-environment reward SD (RMS; 95% CI)')
    fig.suptitle('Three repeats × same 100 environments · 75 decisions · assay cost 0.01',fontweight='bold');fig.tight_layout()
    fig.savefig(root/'triplicate-summary.png',dpi=200);fig.savefig(root/'triplicate-summary.svg');plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(14,7),sharex=True,sharey=True)
    low=min(v.min() for v in rewards.values())-.1;high=max(v.max() for v in rewards.values())+.1
    for ax,a in zip(axes.flat,arms):
        v=rewards[a];ax.scatter(v[0],v[1],s=16,alpha=.5,label='Repeat 2',color='#4C8078');ax.scatter(v[0],v[2],s=16,alpha=.45,label='Repeat 3',color='#C05B38')
        ax.plot([low,high],[low,high],color='#777777',linewidth=.7);ax.set(title=a,xlim=(low,high),ylim=(low,high))
    axes[0,0].legend(frameon=False);fig.supxlabel('Repeat 1 net reward');fig.supylabel('Repeat 2 / 3 net reward')
    fig.suptitle('Repeatability on identical environment starts',fontweight='bold');fig.tight_layout()
    fig.savefig(root/'repeatability.png',dpi=200);fig.savefig(root/'repeatability.svg');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--project',type=Path)
    a=p.parse_args();report(a.root,a.workers,a.project)
