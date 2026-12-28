"""Compare heads-reward PPO with naturally generated Inkling reasoning."""
import argparse
import asyncio
from collections import Counter
import fcntl
import importlib.util
from pathlib import Path
from statistics import mean, median
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
DIRECT = ROOT.parent / 'rl_synthetic_coin_positive_control_balanced_20261208'
spec = importlib.util.spec_from_file_location('coin_direct', DIRECT / 'run.py')
coin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coin)
from environment import InvalidAction
from provider import Backend, final_text, sample_json
from tml_renderers.tinker import token_spans_to_tinker_model_input


C = dict(coin.C, display_name='Synthetic coin with generated reasoning', max_new_tokens=1024)
TRAIN_SEED = 846000000
EVAL_SEED = 846010000
TRAIN_GROUPS = 4
TRAIN_GROUP_LIMIT = 12
GROUP_SIZE = 8
EVAL_GROUPS = 4
CONDITIONED_PROBES = 8


def read(relative):
    return coin.read(OUT/relative)


def save(relative, data):
    coin.save(OUT/relative, data)


def status(phase, **details):
    save('progress.json',dict(phase=phase,updated_at=time.time(),**details))


def render():
    source = coin.read(DIRECT/'results/starting-batch.json')['candidate']
    renderer = coin.renderers.Inkling2(effort=C['effort'])
    messages = coin.chat.MessageList.from_openai_chat_dicts(source['messages'])
    spans, parser = renderer.render_for_completion(messages)
    prompt = token_spans_to_tinker_model_input(spans)
    ids = prompt.to_ints()
    direct = source['prompt_ids']
    assert ids == direct[:len(ids)] and len(direct)==len(ids)+2
    final_marker = direct[len(ids):]
    assert renderer.tokenizer.decode(final_marker)=='<|message_model|><|content_text|>'
    probe_text = '<|message_model|><|content_thinking|>'
    thinking = [final_marker[0],renderer.tokenizer.encode_special('<|content_thinking|>')]
    assert renderer.tokenizer.decode(thinking)==probe_text
    payload = dict(messages=source['messages'], prompt_ids=ids, token_ids=source['token_ids'],
        final_marker=final_marker, thinking_marker=thinking, temperature=C['temperature'],
        effort=C['effort'], max_tokens=C['max_new_tokens'], train_groups=TRAIN_GROUPS,
        training_group_limit=TRAIN_GROUP_LIMIT, eval_samples=EVAL_GROUPS*GROUP_SIZE,
        scheduled_optimizer_steps=1, conditioned_prefixes=CONDITIONED_PROBES)
    return payload, renderer, parser, prompt


def classify(raw, manifest, parser):
    seq, = raw['sequences']
    ids = seq['tokens']
    final = manifest['final_marker']
    think = manifest['thinking_marker']
    indexes = [i for i in range(len(ids)-len(final)) if ids[i:i+len(final)]==final]
    if seq['stop_reason']!='stop' or len(indexes)!=1:
        return None, None, 0
    boundary=indexes[0]+len(final)
    thoughts = ids[:indexes[0]]
    n_thinking = len(thoughts)-len(think)-1 if thoughts[:len(think)]==think else 0
    n_thinking=max(n_thinking,0)
    try:
        label=final_text(parser,ids)[0].strip()
    except (ValueError,TypeError,InvalidAction):
        return None,None,n_thinking
    if manifest['token_ids'].get(label)!=ids[boundary]:
        return None,None,n_thinking
    return label, boundary, n_thinking


async def batch(client, manifest, renderer, parser, prompt, folder, seeds, checkpoint):
    async def sample(i, seed):
        dest = folder/f'sample-{i:02d}.json'
        if (OUT/dest).exists():
            row=read(dest)
            assert row['seed']==seed and row['behavior_version']==checkpoint and row['input_ids']==manifest['prompt_ids']
            return row
        params=coin.tinker.SamplingParams(max_tokens=C['max_new_tokens'],temperature=C['temperature'],
            top_p=C['top_p'],top_k=C['top_k'],stop=renderer.stop(),
            seed=coin.seed_for(seed,0)%(2**31-1))
        raw=sample_json(await client.sample(prompt=prompt,num_samples=1,sampling_params=params))
        seq,=raw['sequences']
        label,boundary,n_thinking=classify(raw,manifest,parser)
        row=dict(seed=seed,turn=0,assay_index=0,input_ids=manifest['prompt_ids'],
            output_ids=seq['tokens'],sampling_logps=seq['logprobs'],label=label,
            choice_token_index=boundary,thinking_tokens=n_thinking,behavior_version=checkpoint,
            sampling_params=params.model_dump(mode='json'),raw=raw)
        save(dest,row)
        return row
    return await asyncio.gather(*(sample(i,seed) for i,seed in enumerate(seeds)))


def choices(rows):
    counts=Counter(row['label'] or 'other' for row in rows)
    return dict(heads=counts['A'],tails=counts['B'],other=counts['other'],count=len(rows),
        with_reasoning=sum(r['thinking_tokens']>0 for r in rows),
        median_thinking_tokens=median(r['thinking_tokens'] for r in rows))


async def initial_batch(initial, manifest, renderer, parser, prompt):
    if (OUT/'shared-training-batch.json').exists():
        return read('shared-training-batch.json')
    folder=OUT/'collection'
    meter=coin.Meter(folder/'usage.json',TRAIN_GROUP_LIMIT*GROUP_SIZE)
    backend=coin.NativeBackend(C,meter)
    backend.service=coin.tinker.ServiceClient(display_name=C['display_name']+' rollout collection')
    ok=False
    try:
        client=backend.limit(await meter.wait(
            backend.service.create_sampling_client(model_path=initial['sampler'])))
        usable,all_groups=[],[]
        for group in range(TRAIN_GROUP_LIMIT):
            status('collecting-reasoned-rollouts',group=group,accepted=len(usable))
            seeds=range(TRAIN_SEED+GROUP_SIZE*group,TRAIN_SEED+GROUP_SIZE*(group+1))
            rows=await batch(client,manifest,renderer,parser,prompt,Path('collection')/f'group-{group:02d}',seeds,initial['state'])
            summary=choices(rows)
            selected=summary['heads']>0 and summary['tails']>0 and summary['with_reasoning']==GROUP_SIZE and summary['other']==0
            all_groups.append(dict(group=group,selected=selected,**summary))
            save('collection/groups.json',all_groups)
            if selected:
                usable.append(rows)
            if len(usable)==TRAIN_GROUPS:
                break
        if len(usable)!=TRAIN_GROUPS:
            raise RuntimeError('The original coin prompt did not produce enough mixed groups with valid reasoned answers')
        data=dict(groups=usable,sampled_groups=all_groups)
        save('shared-training-batch.json',data)
        ok=True
    finally:
        await coin.close_completed(backend,ok,folder)
    return data


async def train(initial, groups, transport):
    folder=OUT/transport
    final=folder/'final.json'
    if final.is_file():
        return coin.read(final)
    status('restoring-shared-state',transport=transport)
    await coin.require_training_slot()
    engine=coin.NativeBackend if transport=='native' else Backend
    backend=engine(dict(C,display_name=f"{C['display_name']}: {transport}"),coin.Meter(folder/'usage.json',1))
    ok=False
    try:
        info=await backend.connect(initial['state'])
        coin.save(folder/'provider-info.json',info)
        episodes,advantages,audits=coin.credit_batch(groups,'A')
        coin.save(folder/'credit.json',dict(groups=audits,advantages=advantages))
        status('one-heads-update',transport=transport)
        await backend.update(episodes,advantages,folder)
        status('saving-updated-checkpoint',transport=transport)
        state=await backend.save_state('after-one-update')
        await backend.sampler_at(state)
        receipt=dict(state=state,sampler=backend.sampler_paths[state])
        coin.save(final,receipt)
        ok=True
    finally:
        await coin.close_completed(backend,ok,folder)
    return receipt


async def eval_checkpoints(policies, groups, manifest, renderer, parser, prompt):
    folder=OUT/'evaluation'
    meter=coin.Meter(folder/'usage.json',len(policies)*EVAL_GROUPS*GROUP_SIZE)
    backend=coin.NativeBackend(C,meter)
    backend.service=coin.tinker.ServiceClient(display_name=C['display_name']+' matched evaluation')
    ok=False
    try:
        clients={}
        for label,receipt in policies.items():
            clients[label]=await meter.wait(backend.service.create_sampling_client(model_path=receipt['sampler']))
        probes=[record for group in groups for record in group][:CONDITIONED_PROBES]
        conditioned={}
        for label,sampler in clients.items():
            status('scoring-fixed-reasoning-prefixes',policy=label)
            scores=[]
            for i in range(0,len(probes),4):
                block=probes[i:i+4]
                response=await asyncio.gather(*(coin.score(sampler,meter,
                    [*record['input_ids'],*record['output_ids'][:record['choice_token_index']]],
                    manifest['token_ids']) for record in block))
                scores.extend(dict(seed=record['seed'],**value) for record,value in zip(block,response,strict=True))
                save(f'evaluation/{label}-scored-prefixes.json',scores)
            conditioned[label]=scores
        baseline_errors=[abs(value['logprobs'][r['label']]-r['sampling_logps'][r['choice_token_index']])
                         for value,r in zip(conditioned['initial'],probes,strict=True)]
        save('evaluation/prefix-sampler-check.json',dict(max_logprob_error=max(baseline_errors),errors=baseline_errors))
        assert max(baseline_errors)<=.05,'Scoring differs from actual sampler logprobs'
        limited={label:backend.limit(sampler) for label,sampler in clients.items()}
        outputs={label:[] for label in policies}
        for j in range(EVAL_GROUPS):
            seeds=range(EVAL_SEED+GROUP_SIZE*j,EVAL_SEED+GROUP_SIZE*(j+1))
            for label in policies:
                status('sampling-full-reasoned-evaluation',policy=label,group=j,
                    completed={k:len(v) for k,v in outputs.items()})
                samples=await batch(limited[label],manifest,renderer,parser,prompt,
                    Path('evaluation')/label/f'group-{j:02d}',seeds,policies[label]['state'])
                outputs[label].extend(samples)
        ok=True
    finally:
        await coin.close_completed(backend,ok,folder)
    return conditioned,outputs


async def main(manifest, renderer, parser, prompt):
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'report.json').exists():
            return
        for f,digest in coin.read(ROOT/'frozen-hashes.json').items():
            assert coin.digest(ROOT/f)==digest,f
        for folder in (DIRECT,coin.REFERENCE):
            for f,digest in coin.read(folder/'frozen-hashes.json').items():
                assert coin.digest(folder/f)==digest,f
        initial=coin.read(coin.REFERENCE/'private/shared-initial.json')
        info=await asyncio.gather(*(coin.tinker.RestClient().get_weights_info_by_tinker_path(initial[key])
            for key in ('sampler','state')))
        assert all(x.base_model==coin.FREE_MODEL and x.lora_rank==C['rank'] for x in info)
        data=await initial_batch(initial,manifest,renderer,parser,prompt)
        groups=data['groups']
        policies={'initial':initial}
        for transport in ('native','callback'):
            policies[transport]=await train(initial,groups,transport)
        score,outputs=await eval_checkpoints(policies,groups,manifest,renderer,parser,prompt)
        baseline=[x['log_odds_heads'] for x in score['initial']]
        summary={}
        for label, rows in outputs.items():
            assert [r['seed'] for r in rows]==list(range(EVAL_SEED,EVAL_SEED+EVAL_GROUPS*GROUP_SIZE))
            assert [x['seed'] for x in score[label]]==[x['seed'] for x in score['initial']]
            v=[x['log_odds_heads'] for x in score[label]]
            changes=[after-before for after,before in zip(v,baseline,strict=True)]
            summary[label]=dict(sampled=choices(rows),fixed_reasoning_mean_heads_probability=mean(
                x['conditional_heads'] for x in score[label]),mean_heads_logodds=mean(v),
                mean_logodds_shift=mean(changes),prefixes_increasing=sum(c>.001 for c in changes),
                prefixes_decreasing=sum(c<-.001 for c in changes))
        save('report.json',dict(status='complete',reward='heads',
             optimizer_steps_per_transport=1,shared_training=choices([r for group in groups for r in group]),
             sampled_groups=data['sampled_groups'],summary=summary,
             conditioned_prefix_count=CONDITIONED_PROBES,checkpoints=policies))
        status('complete')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',action='store_true')
    args=cli.parse_args()
    values=render()
    if args.run:
        assert values[0]==coin.read(ROOT/'preflight.json')
        try:
            asyncio.run(main(*values))
        except BaseException as e:
            save('interruption.json',dict(error=type(e).__name__,reason=str(e),updated_at=time.time()))
            raise
    else:
        manifest,renderer,parser,_=values
        end=renderer.tokenizer.encode_special('<|end_message|>')
        eos=renderer.tokenizer.encode_special('<|content_model_end_sampling|>')
        reasoning=renderer.tokenizer.encode_ordinary('Either face is possible.')
        prefix=[*manifest['thinking_marker'],*reasoning,end,*manifest['final_marker']]
        for label,token in manifest['token_ids'].items():
            raw=dict(sequences=[dict(tokens=[*prefix,token,end,eos],stop_reason='stop')])
            assert classify(raw,manifest,parser)==(label,len(prefix),len(reasoning))
        coin.save(ROOT/'preflight.json',manifest)
        print('CoT coin preflight passed.',len(values[0]['prompt_ids']),'prompt tokens')
