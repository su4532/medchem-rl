"""Independent replay and accounting audit for all completed curriculum episodes."""
import copy
import json
import math
import statistics
from common import read,save,digest,load_panel,observation,shaped_score
from environment import Episode,canonical
from run import ROOT,CONFIG,Runner,render,final_text,advance


def audit():
    runner=Runner();rows,pools=load_panel();episodes=calls=tokens=0;max_context=0
    for path in sorted((ROOT/'results').rglob('result.json')):
        result=read(path);row=copy.deepcopy(rows[result['environment_id']]);data=pools[result['environment_id']]
        row.update(total_budget=result['total_budget'],additional_budget=result['total_budget']-1)
        ep=Episode(row,data);feedback=[];rejected=0
        for turn in sorted(path.parent.glob('turn-*.json')):
            rec=read(turn);obs=observation(ep,feedback,'shaped')
            assert rec['observation']==obs and rec['behavior_version']==result['behavior_version']
            messages,prompt,parser=render(runner.renderer,obs)
            assert rec['messages']==messages and rec['input_ids']==prompt.to_ints()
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
            assert canonical(rec)==before
            calls+=1;tokens+=len(rec['output_ids']);max_context=max(max_context,len(rec['input_ids'])+len(rec['output_ids']))
        assert ep.terminal
        for k,v in shaped_score(ep).items():assert result[k]==v
        exact={x['id']:x['measurement'].get('p_activity') for x in data['nodes']}
        threshold=max(v for v in exact.values() if v is not None)-math.log10(3)
        measured=[exact[n] for n in result['measured_node_ids'] if exact[n] is not None]
        gain=max(measured)-exact[row['start_id']];hit=max(measured)>=threshold-1e-10
        assert result['success']==hit and abs(result['training_reward']-(gain+5*hit))<1e-10
        episodes+=1
    progress=read(ROOT/'progress.json');metrics=[read(ROOT/name) for name in progress['group_records']]
    assert progress['updates']==progress['base_updates']+sum(x['optimizer_step'] for x in metrics)
    assert progress['completed_groups']==len(metrics)
    for m in metrics:
        results=[read(p) for p in sorted((ROOT/'results/train'/f"group-{m['group']:03d}").glob('sample-*/result.json'))]
        assert len(results)==8 and all(x['total_budget']==m['new_assays']+1 for x in results)
        rewards=[x['training_reward'] for x in results]
        assert rewards==m['rewards'] and [r-statistics.mean(rewards) for r in rewards]==m['advantages']
        if m['optimizer_step']:
            assert m['training_metrics']['max_likelihood_error']<=1
            assert m['training_metrics']['max_mean_likelihood_error']<=.05
            assert math.isfinite(m['optimizer_metrics']['unclipped_grad_l2:mean']) and m['optimizer_metrics']['unclipped_grad_l2:mean']>0
    meta=read(ROOT/'experiment.json');assert digest(ROOT/'configuration.json')==meta['configuration_sha256']
    for name,h in meta['sources'].items():assert digest(ROOT/name)==h
    out=dict(episodes_replayed=episodes,provider_calls_verified=calls,completion_tokens_verified=tokens,
        max_context_tokens=max_context,source_hashes_unchanged=True,additional_optimizer_updates=progress['updates']-progress['base_updates'])
    save(ROOT/'audit.json',out);print(json.dumps(out),flush=True)


if __name__=='__main__':audit()
