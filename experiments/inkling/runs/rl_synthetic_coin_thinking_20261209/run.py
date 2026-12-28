"""Matched one-step PPO coin test with and without generated thinking.

Only --screen and --run invoke Tinker. The evaluator owns reward labels.
The frozen original transport is imported read-only. No Codex model calls.
"""
import argparse
import asyncio
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import statistics
import time

from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
spec = importlib.util.spec_from_file_location('coin_original', ROOT.parent / 'rl_synthetic_coin_positive_control_balanced_20261208/run.py')
coin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coin)
import native

tinker = coin.tinker
CONFIG = dict(coin.C, display_name='Coin thinking matched reward reversal',
              max_new_tokens=2048, learning_rate=3e-5, pipeline_depth=4)
GROUP_SIZE = 8
GROUPS = 4
GROUP_LIMIT = 12
EVAL_N = 128
INITIAL = coin.read(coin.REFERENCE / 'private/shared-initial.json')
VERSIONS = {name: importlib.metadata.version(name) for name in ['tinker','tml-renderers','torch']}


def save(path, data):
    coin.save(path, data)


def status(phase, **details):
    record = dict(phase=phase, at=time.time(), **details)
    save(OUT / 'progress.json', record)
    print(json.dumps(record), flush=True)


async def wait(operation):
    return await asyncio.wait_for(operation, 900)


def rendering(index, mode):
    candidate = coin.prompt(coin.VARIANTS[index])
    renderer = renderers.Inkling2(effort=CONFIG['effort'])
    spans, parser = renderer.render_for_completion(chat.MessageList.from_openai_chat_dicts(candidate['messages']))
    thinking_ids = token_spans_to_tinker_model_input(spans).to_ints()
    assert candidate['prompt_ids'][:-2] == thinking_ids
    ids = candidate['prompt_ids'] if mode == 'direct' else thinking_ids
    decoded = renderer.tokenizer.decode(ids)
    assert all(m['content'] in decoded for m in candidate['messages'])
    return dict(**candidate, input_ids=ids, decoded=decoded, mode=mode), renderer, parser


def classify(tokens, stop_reason, mode, tokenizer, parser, label_tokens):
    decoded = tokenizer.decode(tokens)
    if mode == 'direct':
        label = {v:k for k,v in label_tokens.items()}.get(tokens[0]) if len(tokens)==1 else None
        return dict(label=label, final_text=decoded, thinking_tokens=0,
                    has_thinking=False, truncated=False, decoded=decoded)
    messages = []
    error = None
    try:
        messages = chat.MessageList.from_messages(parser.parse_tokens(tokens).messages).to_openai_chat_dicts()
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)
    assistant = [m for m in messages if m.get('role')=='assistant']
    text = assistant[0].get('content','') if len(assistant)==1 else ''
    reasoning = assistant[0].get('reasoning_content','') if len(assistant)==1 else ''
    valid = (stop_reason=='stop' and len(assistant)==1 and isinstance(text,str)
             and text.strip() in ('A','B') and not assistant[0].get('tool_calls'))
    return dict(label=text.strip() if valid else None, final_text=text,
                thinking_tokens=len(tokenizer.encode_ordinary(reasoning)) if reasoning else 0,
                has_thinking=bool(reasoning), truncated=stop_reason!='stop',
                decoded=decoded, parsed_messages=messages, parse_error=error)


def summary(rows):
    counts = Counter(r['label'] or 'invalid' for r in rows)
    return dict(n=len(rows), counts=dict(counts), heads_rate=counts['A']/len(rows),
                tails_rate=counts['B']/len(rows), invalid=counts['invalid'],
                thinking_fraction=sum(r['has_thinking'] for r in rows)/len(rows),
                mean_thinking_tokens=statistics.mean(r['thinking_tokens'] for r in rows),
                mean_completion_tokens=statistics.mean(len(r['output_ids']) for r in rows),
                truncated=sum(r['truncated'] for r in rows))


async def sample(sampler, index, mode, seeds, folder, version):
    prompt, renderer, parser = rendering(index, mode)
    model_input = tinker.ModelInput.from_ints(prompt['input_ids'])
    sem = asyncio.Semaphore(8)
    async def one(seed):
        path = folder / f'{seed}.json'
        if path.exists():
            row = coin.read(path)
            assert row['input_ids']==prompt['input_ids'] and row['seed']==seed and row['behavior_version']==version
            return row
        params = tinker.SamplingParams(max_tokens=1 if mode=='direct' else CONFIG['max_new_tokens'],
            temperature=1., top_p=1., top_k=-1, seed=seed,
            stop=None if mode=='direct' else renderer.stop())
        async with sem:
            response = await wait(sampler.sample(prompt=model_input,num_samples=1,sampling_params=params))
        raw = coin.sample_json(response)
        sequence, = raw['sequences']
        tokens, logps = sequence['tokens'], sequence['logprobs']
        if not tokens or len(tokens)!=len(logps) or any(not math.isfinite(x) for x in logps):
            raise RuntimeError('Incomplete rollout or behavior likelihoods')
        classification = classify(tokens,sequence['stop_reason'],mode,renderer.tokenizer,parser,prompt['token_ids'])
        row = dict(seed=seed, behavior_version=version, input_ids=prompt['input_ids'],
            output_ids=tokens, sampling_logps=logps, sampling_params=params.model_dump(mode='json'),
            raw=raw, turn=0, assay_index=0, **classification)
        save(path,row)
        return row
    rows = await asyncio.gather(*(one(seed) for seed in seeds))
    save(folder/'summary.json',summary(rows))
    return rows


async def safety_receipt(path):
    rest = tinker.RestClient()
    caps = await wait(rest.get_server_capabilities())
    models = [x.model_dump(mode='json') for x in caps.supported_models if x.model_name==coin.FREE_MODEL]
    if not models or not models[0]['trainable'] or not models[0]['sampleable']:
        raise RuntimeError('Free model unavailable; no paid fallback')
    storage = (await wait(tinker.AdminClient().get_current_checkpoint_storage_usage())).model_dump(mode='json')
    if storage['effective_rate_usd_per_gigabyte_month'] != 0:
        raise RuntimeError('Storage plan is not free')
    info = (await wait(rest.get_weights_info_by_tinker_path(INITIAL['state']))).model_dump(mode='json')
    if info['base_model'] != coin.FREE_MODEL or info['lora_rank'] != CONFIG['rank']:
        raise RuntimeError('Initial checkpoint model mismatch')
    save(path,dict(models=models,storage=storage,initial_info=info,versions=VERSIONS,
                   checkpoint_strategy='Ephemeral immutable sampler snapshots; no persistent checkpoint writes',
                   pricing_url='https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/'))


async def screen():
    if (OUT/'screen/report.json').exists():
        print(json.dumps(coin.read(OUT/'screen/report.json')),flush=True)
        return
    await safety_receipt(OUT/'screen/access.json')
    service = tinker.ServiceClient(display_name='Coin thinking prompt screen')
    ok = False
    try:
        sampler = await wait(service.create_sampling_client(model_path=INITIAL['sampler']))
        scores = []
        # All 16 are prespecified wordings from the original coin control.
        # Selection uses the untrained model only, never post-training outcomes.
        for index in range(len(coin.VARIANTS)):
            status('screening', index=index)
            prompt, _, _ = rendering(index,'direct')
            direct = await coin.score(sampler, type('Wait',(),{'wait':staticmethod(wait)})(),prompt['input_ids'],prompt['token_ids'])
            rows = await sample(sampler,index,'thinking',range(912091000+index*100,912091008+index*100),OUT/'screen'/f'prompt-{index:02d}',INITIAL['state'])
            s = summary(rows)
            eligible = (s['invalid']==0 and s['thinking_fraction']>=.75 and 2<=s['counts'].get('A',0)<=6
                        and .15<direct['conditional_heads']<.85 and direct['valid_action_mass']>=.9)
            scores.append(dict(index=index,direct=direct,thinking=s,eligible=eligible))
            save(OUT/'screen/partial.json',scores)
            print(json.dumps(scores[-1]),flush=True)
        eligible = [r for r in scores if r['eligible']]
        selected = min(eligible,key=lambda r:(abs(r['thinking']['heads_rate']-.5)+abs(r['direct']['conditional_heads']-.5),r['index'])) if eligible else None
        report = dict(scores=scores,selected_index=selected['index'] if selected else None,
                      rule='At least 2/8 of each letter with thinking, >=75% thinking, no invalid; direct p(A|A,B) in (0.15,0.85) and label mass >=0.9; minimize sum of deviations from 0.5')
        save(OUT/'screen/report.json',report)
        ok = True
    finally:
        await wait(service.close('success' if ok else 'errored'))


def offline_check(index):
    checks = []
    for mode in ['direct','thinking']:
        prompt,renderer,parser = rendering(index,mode)
        for label in 'AB':
            if mode=='direct':
                tokens=[prompt['token_ids'][label]]; stop='length'
            else:
                m=chat.MessageList.from_openai_chat_dicts([*prompt['messages'],dict(role='assistant',content=label,reasoning_content='Either option is available.')])
                ex,=renderer.render_for_sft(m)
                ids=token_spans_to_tinker_model_input(ex.input_token_spans).to_ints()
                assert ids[:len(prompt['input_ids'])]==prompt['input_ids']
                tokens=ids[len(prompt['input_ids']):];stop='stop'
            classified=classify(tokens,stop,mode,renderer.tokenizer,parser,prompt['token_ids'])
            assert classified['label']==label
            if mode=='thinking':assert classified['has_thinking']
            record=dict(input_ids=prompt['input_ids'],output_ids=tokens,sampling_logps=[-.7]*len(tokens))
            d=native.make_datum(record,.5,CONFIG['loss_divisor'])
            assert d.model_input.to_ints()==(record['input_ids']+tokens)[:-1]
            a=d.loss_fn_inputs['advantages'].to_torch().tolist()
            assert all(x==0 for x in a[:len(prompt['input_ids'])-1])
            assert all(x>0 for x in a[len(prompt['input_ids'])-1:])
            checks.append(dict(mode=mode,label=label,completion_tokens=len(tokens),mask_alignment=True))
        if mode=='thinking':
            assert classify(tokens,'length',mode,renderer.tokenizer,parser,prompt['token_ids'])['label'] is None
        else:
            assert classify([99],'length',mode,renderer.tokenizer,parser,prompt['token_ids'])['label'] is None
    return dict(checks=checks,truncated_and_invalid_rejected=True)


def check_dependencies():
    evidence={}
    for root in [coin.ROOT,coin.REFERENCE]:
        hashes=coin.read(root/'frozen-hashes.json')
        for name,expected in hashes.items():
            actual=coin.digest(root/name)
            if actual!=expected:raise RuntimeError(f'Frozen dependency changed: {root.name}/{name}')
            evidence[f'{root.name}/{name}']=actual
    save(OUT/'dependency-hashes.json',evidence)


def paired(before, after, rewarded):
    assert [r['seed'] for r in before]==[r['seed'] for r in after]
    towards=sum(a['label']!=rewarded and b['label']==rewarded for a,b in zip(before,after,strict=True))
    away=sum(a['label']==rewarded and b['label']!=rewarded for a,b in zip(before,after,strict=True))
    n=towards+away
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(towards,away)+1))/2**n)
    return dict(start_reward_rate=sum(r['label']==rewarded for r in before)/len(before),
                final_reward_rate=sum(r['label']==rewarded for r in after)/len(after),
                change_pp=100*(towards-away)/len(before),towards=towards,away=away,
                paired_exact_p=p,n=len(before))


async def prepare(index):
    plan = dict(index=index,messages=rendering(index,'thinking')[0]['messages'],initial=INITIAL,
                config=CONFIG,group_size=GROUP_SIZE,mixed_groups=GROUPS,max_groups=GROUP_LIMIT,
                eval_n=EVAL_N,eval_seed_base=912100000,train_seed_base=912200000,
                optimizer_steps_per_arm=1,reward='1 if final letter equals arm target; 0 otherwise; target never shown',
                token_credit='Same leave-one-out sequence advantage on every generated token; prompt masked',
                modes=['thinking','direct'],reward_arms=['A','B'],versions=VERSIONS,
                source_sha256=coin.digest(Path(__file__)),
                limitations=['One optimizer realization per cell; not a convergence experiment',
                  'Thinking changes sequence length and gradient contributions as well as reasoning',
                  'Training accepts mixed all-valid groups as in the historical control; evaluation is unfiltered',
                  'Temporary samplers only because persistent checkpoint quota was full at preflight'])
    path=OUT/'plan.json'
    if path.exists() and coin.read(path)!=plan:raise RuntimeError('Frozen plan mismatch')
    save(path,plan)
    save(OUT/'offline-audit.json',offline_check(index))
    await safety_receipt(OUT/'access.json')
    service=tinker.ServiceClient(display_name='Coin thinking baselines and fixed batches')
    ok=False
    try:
        sampler=await wait(service.create_sampling_client(model_path=INITIAL['sampler']))
        for mode in plan['modes']:
            status('baseline',mode=mode)
            await sample(sampler,index,mode,range(plan['eval_seed_base'],plan['eval_seed_base']+EVAL_N),OUT/mode/'baseline',INITIAL['state'])
            dest=OUT/mode/'batch.json'
            if dest.exists():continue
            groups=[];drawn=[]
            for group in range(GROUP_LIMIT):
                status('training-samples',mode=mode,group=group,accepted=len(groups))
                seeds=range(plan['train_seed_base']+group*GROUP_SIZE,plan['train_seed_base']+(group+1)*GROUP_SIZE)
                rows=await sample(sampler,index,mode,seeds,OUT/mode/'training'/f'group-{group:02d}',INITIAL['state'])
                s=summary(rows);drawn.append(s)
                if s['invalid']==0 and s['counts'].get('A',0)>0 and s['counts'].get('B',0)>0:groups.append(rows)
                if len(groups)==GROUPS:break
            if len(groups)!=GROUPS:
                save(dest,dict(status='insufficient_mixed_groups',groups=groups,drawn=drawn))
            else:
                if mode=='thinking' and statistics.mean(r['has_thinking'] for g in groups for r in g)<.75:
                    raise RuntimeError('Thinking not reliably observed in training')
                save(dest,dict(status='ready',groups=groups,drawn=drawn))
        ok=True
    finally:
        await wait(service.close('success' if ok else 'errored'))


def read_rows(folder):
    return [coin.read(p) for p in sorted(folder.glob('[0-9]*.json'))]


async def arm(index,mode,rewarded):
    folder=OUT/mode/f'reward-{rewarded}'
    if (folder/'result.json').exists():return coin.read(folder/'result.json')
    batch=coin.read(OUT/mode/'batch.json')
    if batch['status']!='ready':
        result=dict(status='no_update',reason='Insufficient mixed-reward groups',mode=mode,rewarded=rewarded)
        save(folder/'result.json',result);return result
    # Never automatically repeat an unresolved optimizer step after interruption.
    if (folder/'operation.json').exists():
        raise RuntimeError('Unresolved prior arm; inspect operation receipt before retrying')
    await coin.require_training_slot()
    await safety_receipt(folder/'access.json')
    service=tinker.ServiceClient(display_name=f'Coin {mode} reward {rewarded}')
    ok=False
    try:
        status('restoring-training-state',mode=mode,rewarded=rewarded)
        client=await wait(service.create_training_client_from_state_with_optimizer(INITIAL['state']))
        info=client.get_info().model_dump(mode='json')
        assert info['model_data']['model_name']==coin.FREE_MODEL and info['lora_rank']==CONFIG['rank']
        save(folder/'model.json',dict(model_id=client.model_id,info=info))
        episodes,advantages,audits=coin.credit_batch(batch['groups'],rewarded)
        chunks=native.split_records(episodes,advantages,CONFIG['backward_token_budget'],CONFIG['backward_max_records'])
        save(folder/'credit.json',dict(advantages=advantages,groups=audits,chunk_sizes=[len(c) for c in chunks]))
        async def failed_restore(checkpoint):
            save(folder/'guard-failure.json',dict(checkpoint=checkpoint,action='Close session without optimizer; no retry'))
        async def received(i,result,audits):
            save(folder/'backward'/f'{i:02d}.json',dict(result=coin.sample_json(result) if hasattr(result,'sequences') else result.model_dump(mode='json'),audits=audits))
        save(folder/'operation.json',dict(phase='backward-and-optimizer',model_id=client.model_id,at=time.time()))
        status('one-ppo-update',mode=mode,rewarded=rewarded,records=32)
        backward,optim=await native.guarded_update(client,chunks,CONFIG,INITIAL['state'],failed_restore,
                            pipeline_depth=CONFIG['pipeline_depth'],await_call=wait,on_result=received)
        save(folder/'backward.json',backward)
        save(folder/'optimizer.json',optim.model_dump(mode='json'))
        save(folder/'operation.json',dict(phase='optimizer-complete',model_id=client.model_id,at=time.time()))
        status('publishing-temporary-snapshot',mode=mode,rewarded=rewarded)
        sampler=await wait(client.save_weights_and_get_sampling_client(kind='snapshot'))
        version=client.model_id+'/ephemeral-after-step-1'
        save(folder/'sampler.json',dict(version=version,handle=sampler.get_sampler_handle(),persistent=False))
        status('evaluating',mode=mode,rewarded=rewarded)
        rows=await sample(sampler,index,mode,range(912100000,912100000+EVAL_N),folder/'evaluation',version)
        baseline=read_rows(OUT/mode/'baseline')
        result=dict(status='complete',mode=mode,rewarded=rewarded,before=summary(baseline),after=summary(rows),
                    comparison=paired(baseline,rows,rewarded),optimizer_steps=1,
                    max_likelihood_error=max(a['max'] for a in backward['audits']),
                    mean_likelihood_error=max(a['mean'] for a in backward['audits']))
        if mode=='direct':
            prompt,_,_=rendering(index,mode)
            result['direct_probability']=await coin.score(sampler,type('Wait',(),{'wait':staticmethod(wait)})(),prompt['input_ids'],prompt['token_ids'])
        # Save durable state only if there is new headroom; never touch historical checkpoints.
        storage=(await wait(tinker.AdminClient().get_current_checkpoint_storage_usage())).model_dump(mode='json')
        count=sum(x['checkpoint_count'] for x in storage['data'])
        if storage['effective_rate_usd_per_gigabyte_month']==0 and count<98:
            state=await wait(client.save_state(f'coin-thinking-{mode}-{rewarded}',ttl_seconds=604800))
            result['checkpoint']=state.path
        else:
            result['checkpoint']=None
            result['checkpoint_note']='Persistent storage at quota; raw evidence and ephemeral sampler receipt retained locally'
        save(folder/'result.json',result)
        save(folder/'operation.json',dict(phase='complete',at=time.time()))
        ok=True
        return result
    finally:
        await wait(service.close('success' if ok else 'errored'))


async def run():
    selected=coin.read(OUT/'screen/report.json')['selected_index']
    if selected is None:raise RuntimeError('No candidate supported both actions; screen preserved')
    await prepare(selected)
    results=[]
    for mode in ['thinking','direct']:
        for rewarded in ['A','B']:
            results.append(await arm(selected,mode,rewarded))
            save(OUT/'partial-report.json',dict(results=results))
    save(OUT/'report.json',dict(status='complete',selected_index=selected,results=results,
        scope='One matched optimizer step, 32 training completions per mode, 128 paired held-out seeds per evaluation; one optimizer realization per condition'))
    status('complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen',action='store_true')
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_dependencies()
        if args.screen:asyncio.run(screen())
        elif args.run:asyncio.run(run())
        else:print(json.dumps(offline_check(11),indent=2))
