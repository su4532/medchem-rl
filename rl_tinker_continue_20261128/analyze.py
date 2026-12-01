"""Replay completed evidence and summarize the preregistered learning curve."""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from common import read,save,load_panel,observation,shaped_score,digest
from environment import Episode,canonical
from run import Runner,advance,render,final_text


def wilson(hits,n):
    z=1.959963984540054;p=hits/n;denom=1+z*z/n
    center=(p+z*z/(2*n))/denom;radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return [max(0.,center-radius),min(1.,center+radius)]


def load_phase(phase):
    return [read(p) for p in sorted((ROOT/'results'/phase).glob('sample-*/result.json'))]


def audit():
    runner=Runner();rows,pools=load_panel();n=turns=0;max_context=0;max_prompt=0
    for path in sorted((ROOT/'results').rglob('result.json')):
        result=read(path);row=rows[result['environment_id']];data=pools[row['environment_id']]
        ep=Episode(row,data);feedback=[];rejected=0
        for p in sorted(path.parent.glob('turn-*.json')):
            rec=read(p);obs=observation(ep,feedback,'shaped')
            assert rec['observation']==obs
            messages,prompt,parser=render(runner.renderer,obs)
            assert messages==rec['messages'] and prompt.to_ints()==rec['input_ids']
            turn=p.stem.removeprefix('turn-')
            request=read(path.parent/f'request-{turn}.json');raw=read(path.parent/f'raw-{turn}.json')
            assert request['messages']==messages and request['prompt']==prompt.model_dump(mode='json')
            assert request['sampling_params']==rec['sampling_params']
            seq=raw['sequences'][0]
            assert seq['tokens']==rec['output_ids'] and seq['logprobs']==rec['sampling_logps']
            assert rec['ended_with_eos']==(seq['stop_reason']=='stop')
            if rec['ended_with_eos'] and not rec.get('parse_error'):
                text,parsed=final_text(parser,rec['output_ids'])
                assert text==rec['text'] and parsed==rec['parsed_messages']
            old=canonical(rec);feedback,rejected=advance(ep,rec,feedback,rejected)
            assert canonical(rec)==old
            turns+=1;max_prompt=max(max_prompt,len(rec['input_ids']))
            max_context=max(max_context,len(rec['input_ids'])+len(rec['output_ids']))
        assert ep.terminal
        for k,v in shaped_score(ep).items():assert result[k]==v
        values={x['id']:x['measurement'].get('p_activity') for x in data['nodes']}
        threshold=max(v for v in values.values() if v is not None)-math.log10(3)
        measured=[values[x] for x in result['measured_node_ids'] if values[x] is not None]
        gain=max(measured)-values[row['start_id']];hit=max(measured)>=threshold-1e-10
        assert result['success']==hit and abs(result['training_reward']-(gain+5*hit))<1e-10
        n+=1
    frozen=read(ROOT/'experiment.json')
    for name,h in frozen['sources'].items():assert digest(ROOT/name)==h,name
    p=read(ROOT/'progress.json');metrics=[read(ROOT/name) for name in p['group_records']]
    assert p['updates']==5+sum(x['optimizer_step'] for x in metrics)
    assert p['completed_groups']==5+len(metrics)
    for metric in metrics:
        if metric['optimizer_step']:
            assert metric['training_metrics']['max_likelihood_error']<=1.
            assert metric['training_metrics']['max_mean_likelihood_error']<=.05
            assert metric['optimizer_metrics']['unclipped_grad_l2:mean']>0
    value=dict(episodes_replayed=n,provider_calls_verified=turns,independent_scores_verified=n,
               max_prompt_tokens=max_prompt,max_context_tokens=max_context,source_hashes_unchanged=True,
               committed_continuation_updates=sum(x['optimizer_step'] for x in metrics),
               committed_continuation_groups=len(metrics))
    save(ROOT/'audit.json',value);print(json.dumps(value),flush=True)


def summarize():
    if not (ROOT/'learning-curve.json').exists():return
    curve=read(ROOT/'learning-curve.json');base=load_phase('baseline');assert len(base)==64
    rng=np.random.default_rng(20261128);comparisons=[]
    for row in curve['evaluations']:
        phase='baseline' if row['updates']==0 else f'updates-{row["updates"]:03d}'
        results=load_phase(phase);assert len(results)==64
        assert [x['seed'] for x in results]==[x['seed'] for x in base]
        gain=np.array([x['pactivity_gain'] for x in results]);reward=np.array([x['training_reward'] for x in results])
        samples=rng.integers(64,size=(20000,64))
        paired={}
        for name in ['pactivity_gain','training_reward']:
            diffs=np.array([float(f[name])-float(b[name]) for b,f in zip(base,results)])
            paired[name]=dict(delta=float(diffs.mean()),bootstrap_95_ci=np.quantile(diffs[samples].mean(axis=1),[.025,.975]).tolist())
        up=sum(not b['success'] and f['success'] for b,f in zip(base,results))
        down=sum(b['success'] and not f['success'] for b,f in zip(base,results));discordant=up+down
        mcnemar=min(1.,2*sum(math.comb(discordant,k) for k in range(min(up,down)+1))/2**discordant) if discordant else 1.
        n_hits=sum(x['success'] for x in results)
        block_hits=sum(any(x['success'] for x in results[i:i+8]) for i in range(0,64,8))
        comparisons.append(dict(**row,mean_gain_95_ci=np.quantile(gain[samples].mean(axis=1),[.025,.975]).tolist(),
            mean_reward_95_ci=np.quantile(reward[samples].mean(axis=1),[.025,.975]).tolist(),
            elite_rate_wilson_95_ci=wilson(n_hits,64),pass8_blocks_with_hit=block_hits,pass8_blocks=8,
            paired_changes=paired,elite_discordant_pairs=dict(improved=up,worsened=down),exact_mcnemar_p=mcnemar))
    save(ROOT/'analysis.json',dict(evaluations=comparisons,
          caveat='Exploratory repeated evaluations on one training environment/start. No generalization claim; no adjustment for comparing multiple checkpoints.'))
    lines=['Inkling ROR-gamma continuation — learning-curve results','',
           'Same free model and learning setup as the five-update pilot. Each row uses',
           '64 paired evaluation seeds, separate from training; pass@8 uses eight fixed',
           'blocks of eight. The first16 baseline/step5 episodes are reused pilot records.','',
           'Updates  Elite hits  Pass@8 blocks  Mean pActivity gain  Delta vs baseline  Mean reward']
    for row in comparisons:
        lines.append(f"{row['updates']:>7}  {row['elite_hits']:>2}/64       {row['pass8_blocks_with_hit']}/8            {row['mean_pactivity_gain']:.4f}               {row['paired_changes']['pactivity_gain']['delta']:+.4f}             {row['mean_training_reward']:.4f}")
    p=read(ROOT/'progress.json');last=comparisons[-1];ci=last['paired_changes']['pactivity_gain']['bootstrap_95_ci']
    phase=read(ROOT/'status.json')['phase']
    lines+=['',f"Run phase: {phase}; {p['updates']} committed total optimizer updates.",
            f"Last evaluated gain-change paired bootstrap95% interval: [{ci[0]:.4f}, {ci[1]:.4f}].",
            'This is an in-sample learning check on one environment and start.',
            'The sample does not establish performance on new targets or scaffolds.','',
            f"Latest training checkpoint: {p['checkpoint']}",
            'All original pilot evidence remains separate and unchanged.',
            'Details: analysis.json, learning-curve.json, audit.json, results/, progress.json.']
    (ROOT/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'evaluations':[(x['updates'],x['elite_hits'],x['mean_pactivity_gain']) for x in comparisons]}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');args=p.parse_args()
    if args.audit:audit()
    summarize()
