"""Verify replay and report fixed-policy budget effects and first-hit timing."""
import json
import math
import statistics
import numpy as np
from common import read,save,observation,shaped_score,digest
from environment import Episode,canonical
from run import ROOT,CONFIG,advance,render,final_text


def analyze(audit=False):
    from probe import BudgetRunner
    rows=[];calls=0;max_context=0;failures=0
    samples={}
    for budget in sorted(CONFIG['probe_new_assays']):
        folder=ROOT/'results'/f'new-assays-{budget:02d}'
        paths=sorted(folder.glob('sample-*/result.json'))
        assert len(paths)==CONFIG['eval_repeats']
        results=[read(p) for p in paths];samples[budget]=results
        runner=BudgetRunner(budget)
        exact={n['id']:n['measurement'].get('p_activity') for n in runner.data['nodes']}
        threshold=max(x for x in exact.values() if x is not None)-math.log10(3)
        for path,result in zip(paths,results):
            hit=next((i for i,n in enumerate(result['measured_node_ids']) if exact[n] is not None and exact[n]>=threshold-1e-10),None)
            assert result['success']==(hit is not None)
            assert result['first_hit_measurement']==(hit+1 if hit is not None else None)
            assert result['total_budget']==budget+1 and result['measurements']<=budget+1
            gain=max(exact[n] for n in result['measured_node_ids'] if exact[n] is not None)-exact[runner.row['start_id']]
            assert abs(result['training_reward']-(gain+5*bool(result['success'])))<1e-10
            if audit:
                ep=Episode(runner.row,runner.data);feedback=[];rejected=0
                for turn in sorted(path.parent.glob('turn-*.json')):
                    rec=read(turn);obs=observation(ep,feedback,'shaped')
                    assert obs==rec['observation']
                    messages,prompt,parser=render(runner.renderer,obs)
                    assert messages==rec['messages'] and prompt.to_ints()==rec['input_ids']
                    suffix=turn.stem.removeprefix('turn-')
                    request=read(path.parent/f'request-{suffix}.json');raw=read(path.parent/f'raw-{suffix}.json')
                    assert request['prompt']==prompt.model_dump(mode='json') and request['messages']==messages
                    assert request['sampling_params']==rec['sampling_params']
                    seq=raw['sequences'][0]
                    assert seq['tokens']==rec['output_ids'] and seq['logprobs']==rec['sampling_logps']
                    assert (seq['stop_reason']=='stop')==rec['ended_with_eos']
                    if rec['ended_with_eos'] and not rec.get('parse_error'):
                        text,parsed=final_text(parser,rec['output_ids'])
                        assert text==rec['text'] and parsed==rec['parsed_messages']
                    before=canonical(rec);feedback,rejected=advance(ep,rec,feedback,rejected)
                    assert before==canonical(rec)
                    calls+=1;max_context=max(max_context,len(rec['input_ids'])+len(rec['output_ids']))
                assert ep.terminal
                for k,v in shaped_score(ep).items():assert result[k]==v
        hit_times=[x['first_hit_measurement']-1 for x in results if x['success']]
        hits=len(hit_times);blocks=sum(any(x['success'] for x in results[i:i+8]) for i in range(0,len(results),8))
        rows.append(dict(new_assays=budget,total_measurements=budget+1,episodes=len(results),elite_hits=hits,
            elite_rate=hits/len(results),pass8_blocks=blocks,total_blocks=len(results)//8,
            mean_pactivity_gain=statistics.mean(x['pactivity_gain'] for x in results),
            mean_reward=statistics.mean(x['training_reward'] for x in results),
            mean_assays_used=statistics.mean(x['measurements']-1 for x in results),
            first_hit_new_assays=hit_times,
            cumulative_elite_hits_by_assay={str(k):sum(t<=k for t in hit_times) for k in range(1,budget+1)},
            protocol_failures=sum(x['termination']=='protocol_failure' for x in results),
            output_limits=sum(x['termination']=='output_limit' for x in results)))
    assert [x['seed'] for x in samples[3]]==[x['seed'] for x in samples[10]]
    diffs=np.array([b['pactivity_gain']-a['pactivity_gain'] for a,b in zip(samples[3],samples[10])])
    rng=np.random.default_rng(20261128);draws=rng.integers(len(diffs),size=(20000,len(diffs)))
    value=dict(checkpoint=read(ROOT/'bootstrap.json'),evaluations=rows,
        paired_gain_change_10_minus_3=float(diffs.mean()),
        paired_gain_change_bootstrap95=np.quantile(diffs[draws].mean(axis=1),[.025,.975]).tolist(),
        interpretation='Budget-only comparison from the same policy. Extra-budget success is not evidence of learning or tight-budget transfer.',
        penalty='None. First-hit timing recorded privately; no reward or early termination based on hidden elite status.')
    save(ROOT/'analysis.json',value)
    if audit:
        meta=read(ROOT/'experiment.json')
        assert digest(ROOT/'configuration.json')==meta['configuration_sha256']
        for name,h in meta['sources'].items():assert digest(ROOT/name)==h
        save(ROOT/'audit.json',dict(episodes_replayed=sum(len(x) for x in samples.values()),
             provider_calls_verified=calls,max_context_tokens=max_context,source_hashes_unchanged=True))
    lines=['Matched-policy assay-budget probe','',f"Parent optimizer updates: {value['checkpoint']['parent_updates']}",
           'No new optimizer updates; reward and sampling unchanged; no assay penalty.','',
           'New assays | Elite hits | Pass@8 blocks | Mean pActivity gain']
    for x in rows:lines.append(f"{x['new_assays']} | {x['elite_hits']}/{x['episodes']} | {x['pass8_blocks']}/{x['total_blocks']} | {x['mean_pactivity_gain']:.4f}")
    lines+=['',value['interpretation'],'',f"First elite hit (new-assay index), 10-assay condition: {rows[-1]['first_hit_new_assays']}",
            f"Cumulative elite hits by assay, 10-assay condition: {rows[-1]['cumulative_elite_hits_by_assay']}"]
    (ROOT/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(value),flush=True)


if __name__=='__main__':analyze(audit=True)
