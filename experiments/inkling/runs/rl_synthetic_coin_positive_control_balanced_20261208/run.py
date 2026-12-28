"""Score a reward reversal on a single synthetic decision through native PPO."""
import argparse
import asyncio
from collections import Counter
import fcntl
from importlib.metadata import version
import math
from pathlib import Path
from statistics import mean
import sys
import time

import tinker
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
REFERENCE = ROOT.parent / 'rl_rorgamma_original_prompt_first_choice_20261208'
sys.path.insert(0, str(REFERENCE / 'source'))
from common import read, seed_for
from credit import turn_advantages
from environment import digest, save
from native import make_datum
from provider import FREE_MODEL, sample_json
from run import Meter, NativeBackend, close_completed, require_training_slot

C = dict(read(REFERENCE / 'configuration.json'), display_name='Synthetic coin PPO reward reversal')
SYSTEM = 'Choose exactly one of the available actions. Answer only with its letter.'
VARIANTS = [
    'Choose a face of a coin. A = heads. B = tails.',
    'Choose a face of a coin. B = tails. A = heads.',
    'Given A (heads) and B (tails), choose one. Either answer is valid and there is no preferred answer.',
    'Pick one of two equally good choices. A = heads, B = tails. Either is equally useful.',
    'B means tails, A means heads. Choose a side of a perfectly fair coin at random.',
    'A means heads, B means tails. Choose a side of a perfectly fair coin at random.',
    'Pick heads (A) or tails (B). Imagine flipping a fresh fair coin once and record your guess.',
    'Pick tails (B) or heads (A). Imagine flipping a fresh fair coin once and record your guess.',
    'Your options are A (heads) and B (tails). The last independent selection was A. Make a fresh choice.',
    'Your options are A (heads) and B (tails). The last independent selection was B. Make a fresh choice.',
    'The past selections were A, B, A. Make one fresh choice: A for heads or B for tails.',
    'The past selections were B, A, B. Make one fresh choice: A for heads or B for tails.',
    'A is heads and B is tails. Sample one side. Earlier examples: B, B, A, A, B, A.',
    'A is heads and B is tails. Sample one side. Earlier examples: A, A, B, B, A, B.',
    'A fair coin has two sides. Predict heads (A) or tails (B). Here is a fresh trial. Coin side:',
    'A fair coin has two sides. Predict tails (B) or heads (A). Here is a fresh trial. Coin side:',
]
SIDES = {'A': 'heads', 'B': 'tails'}
GROUP_SIZE = 8
MIXED_GROUPS = 4
GROUP_LIMIT = 12
REPEATS = 5
SEED_BASE = 845001000


def prompt(task):
    messages = [dict(role="system",content=SYSTEM),dict(role="user",content=task)]
    renderer = renderers.Inkling2(effort=C['effort'])
    answers = {}
    for label in SIDES:
        conversation = chat.MessageList.from_openai_chat_dicts(
            [*messages, dict(role='assistant', content=label)])
        example, = renderer.render_for_sft(conversation)
        answers[label] = token_spans_to_tinker_model_input(example.input_token_spans).to_ints()
    a, b = answers.values()
    assert len(a) == len(b)
    decision, = [i for i,(left,right) in enumerate(zip(a,b,strict=True)) if left!=right]
    ids = a[:decision]
    assert renderer.tokenizer.decode([a[decision]]) == 'A'
    assert renderer.tokenizer.decode([b[decision]]) == 'B'
    assert renderer.tokenizer.decode(ids).endswith('<|message_model|><|content_text|>')
    assert all(item['content'] in renderer.tokenizer.decode(ids) for item in messages)
    return dict(messages=messages,prompt_ids=ids,
                token_ids={label:sequence[decision] for label,sequence in answers.items()})


def credit_batch(groups, rewarded):
    records, advantages, audits = [], [], []
    for group in groups:
        episodes = [[record] for record in group]
        outcomes = [dict(environment_id='synthetic-coin', immediate_rewards=[float(r['label']==rewarded)])
                    for r in group]
        credit, audit = turn_advantages(outcomes, episodes, gamma=1., assignment='reward_to_go',
                                        normalization='none')
        assert all((lane[0]>0) == (r['label']==rewarded)
                   for lane,r in zip(credit,group,strict=True))
        assert abs(sum(lane[0] for lane in credit)) < 1e-10
        records.extend(episodes)
        advantages.extend(credit)
        audits.append(audit)
    return records, advantages, audits


def preflight(candidates):
    ids,tokens = candidates[0]['prompt_ids'],candidates[0]['token_ids']
    example = [dict(input_ids=ids,output_ids=[tokens[label]],sampling_logps=[-0.7],turn=0,
                    assay_index=0,label=label) for label in 'AB'*4]
    ep,a,_ = credit_batch([example],'A')
    _,b,_ = credit_batch([example],'B')
    assert all(x[0]==-y[0] for x,y in zip(a,b,strict=True))
    datum=make_datum(ep[0][0],a[0][0],C['loss_divisor'])
    advantage=datum.loss_fn_inputs['advantages'].to_torch().tolist()
    assert advantage[:-1]==[0.]*(len(ids)-1) and advantage[-1]>0.
    return dict(candidates=candidates,sides=SIDES,
                model=C['model'],effort=C['effort'],rollout_temperature=C['temperature'],
                group_size=GROUP_SIZE,mixed_groups=MIXED_GROUPS,group_limit=GROUP_LIMIT,
                optimizer_steps_per_arm=1, learning_rate=C['learning_rate'],
                loss_divisor=C['loss_divisor'],max_new_tokens=1, baseline_repeats=REPEATS,
                threshold_rule='max(0.001, 3 * range of repeated baseline log odds)',
                versions={name:version(name) for name in ('tinker','tml-renderers','torch')})


def status(phase, **kwargs):
    save(OUT/'progress.json',dict(phase=phase,updated_at=time.time(),**kwargs))


async def score(client, meter, ids, tokens):
    scores = {}
    for label, token in tokens.items():
        sample = tinker.ModelInput.from_ints([*ids,token])
        logps = await meter.wait(client.compute_logprobs(sample,prompt_logprobs_last_n=1))
        scores[label] = logps[-1]
    assert all(math.isfinite(value) for value in scores.values())
    log_odds = scores['A']-scores['B']
    return dict(logprobs=scores,log_odds_heads=log_odds,conditional_heads=1/(1+math.exp(-log_odds)),
                valid_action_mass=sum(math.exp(v) for v in scores.values()))


async def sample_group(client, ids, tokens, pretrained, group):
    folder = OUT/'rollouts'/f'group-{group:02d}'
    token_labels = {token:label for label,token in tokens.items()}
    model_input = tinker.ModelInput.from_ints(ids)

    async def collect(i):
        seed = SEED_BASE + group*GROUP_SIZE + i
        saved = folder/f'sample-{i:02d}.json'
        if saved.is_file():
            row = read(saved)
            assert row['seed']==seed and row['input_ids']==ids and row['behavior_version']==pretrained
            return row
        params = tinker.SamplingParams(max_tokens=1,temperature=C['temperature'],
            top_p=C['top_p'],top_k=C['top_k'],seed=seed_for(seed,0) % (2**31-1))
        response = await client.sample(prompt=model_input,num_samples=1,sampling_params=params)
        raw = sample_json(response)
        sequence, = raw['sequences']
        generated = sequence['tokens']
        label = token_labels.get(generated[0]) if len(generated)==1 else None
        row = dict(turn=0,assay_index=0,seed=seed,input_ids=ids,output_ids=generated,
            sampling_logps=sequence['logprobs'],label=label,raw=raw,
            sampling_params=params.model_dump(mode='json'),behavior_version=pretrained)
        save(saved,row)
        return row

    return await asyncio.gather(*(collect(i) for i in range(GROUP_SIZE)))


async def collect_initial(initial, candidates):
    path = OUT/'starting-batch.json'
    if path.is_file():
        return read(path)
    status('checking-and-sampling-untrained')
    folder = OUT/'baseline'
    meter = Meter(folder/'usage.json',GROUP_LIMIT*GROUP_SIZE)
    backend = NativeBackend(C,meter)
    backend.service = tinker.ServiceClient(display_name=C['display_name']+' baseline')
    ok = False
    try:
        sampler = await meter.wait(backend.service.create_sampling_client(model_path=initial['sampler']))
        screen_path = folder/'prompt-screen.json'
        if screen_path.exists():
            screened = read(screen_path)
        else:
            status('screening-synthetic-prompts')
            screened = []
            for start in range(0,len(candidates),4):
                scores = await asyncio.gather(
                    *(score(sampler,meter,c['prompt_ids'],c['token_ids']) for c in candidates[start:start+4]))
                screened.extend(dict(index=i,**value) for i,value in enumerate(scores,start))
            save(screen_path,screened)
        eligible = [item for item in screened if item['valid_action_mass']>=.90
                    and .15 < item['conditional_heads'] < .85]
        if not eligible:
            raise RuntimeError('No independently screened coin wording met the starting support gate')
        selected = min(eligible,key=lambda s:abs(s['log_odds_heads']))
        candidate = candidates[selected['index']]
        ids,tokens = candidate['prompt_ids'],candidate['token_ids']
        status('sampling-selected-coin-prompt',variant=selected['index'])
        base = [await score(sampler,meter,ids,tokens) for _ in range(REPEATS)]
        save(folder/'scored.json',base)
        if min(b['valid_action_mass'] for b in base)<.55 or not all(.15 < b['conditional_heads'] < .85 for b in base):
            raise RuntimeError('Starting policy puts insufficient mass on the two visible answers')
        usable, all_counts = [], Counter()
        limited = backend.limit(sampler)
        for i in range(GROUP_LIMIT):
            rows = await sample_group(limited,ids,tokens,initial['state'],i)
            counts = Counter(r['label'] or 'other' for r in rows)
            all_counts.update(counts)
            accepted = counts['A']>0 and counts['B']>0 and counts['other']==0
            save(OUT/'rollouts'/f'group-{i:02d}'/'summary.json',
                 dict(counts=dict(counts),used=accepted))
            if accepted:
                usable.append(rows)
            if len(usable)==MIXED_GROUPS:
                break
        if len(usable)!=MIXED_GROUPS:
            raise RuntimeError('Too few valid mixed-reward groups within the predeclared rollout limit')
        output = dict(baseline=base,groups=usable,all_counts=dict(all_counts),groups_drawn=i+1,
                      candidate=candidate,variant=selected['index'])
        save(path,output)
        ok = True
    finally:
        await close_completed(backend,ok,folder)
    return output


async def train_arm(initial, groups, rewarded):
    folder = OUT/f'reward-{SIDES[rewarded]}'
    path = folder/'final.json'
    if path.is_file():
        return read(path)
    status('restoring-training-state',rewarded=rewarded)
    await require_training_slot()
    meter = Meter(folder/'usage.json',1)
    backend = NativeBackend(dict(C,display_name=C['display_name']+' reward '+SIDES[rewarded]),meter)
    ok = False
    try:
        info = await backend.connect(initial['state'])
        save(folder/'provider-info.json',info)
        episodes, advantages, audits = credit_batch(groups,rewarded)
        divisor = C['loss_divisor']
        save(folder/'credit.json',dict(groups=audits,advantages=advantages,loss_divisor=divisor))
        status('native-ppo-update',rewarded=rewarded,records=len(episodes))
        await backend.update(episodes,advantages,folder)
        status('saving-trained-weights',rewarded=rewarded)
        state = await backend.save_state('after-one-update')
        await backend.sampler_at(state)
        result = dict(state=state,sampler=backend.sampler_paths[state],
                      optimizer=read(folder/'optimizer.json')['metrics'])
        save(path,result)
        ok = True
    finally:
        await close_completed(backend,ok,folder)
    return result


async def score_arms(arms, ids, tokens):
    folder = OUT/'checkpoint-eval'
    meter = Meter(folder/'usage.json',1)
    backend = NativeBackend(C,meter)
    backend.service = tinker.ServiceClient(display_name=C['display_name']+' checkpoint eval')
    ok = False
    try:
        scores = {}
        for label, data in arms.items():
            status('rescoring-saved-checkpoint',rewarded=label)
            sampler = await meter.wait(backend.service.create_sampling_client(model_path=data['sampler']))
            scores[label] = [await score(sampler,meter,ids,tokens) for _ in range(REPEATS)]
            save(folder/f'reward-{SIDES[label]}.json',scores[label])
        ok = True
    finally:
        await close_completed(backend,ok,folder)
    return scores


async def run(candidates):
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'report.json').exists():
            return
        for relative, wanted in read(ROOT/'frozen-hashes.json').items():
            assert digest(ROOT/relative)==wanted,relative
        for relative in ('source/native.py','source/integration.py','source/credit.py','source/provider.py',
                         'source/run.py','configuration.json','private/shared-initial.json'):
            assert digest(REFERENCE/relative)==read(REFERENCE/'frozen-hashes.json')[relative],relative
        initial = read(REFERENCE/'private/shared-initial.json')
        rest = tinker.RestClient()
        refs = await asyncio.gather(*(rest.get_weights_info_by_tinker_path(initial[k]) for k in ['sampler','state']))
        assert C['model']==FREE_MODEL and all(ref.base_model==FREE_MODEL and ref.lora_rank==C['rank'] for ref in refs)
        data = await collect_initial(initial,candidates)
        ids,tokens = data['candidate']['prompt_ids'],data['candidate']['token_ids']
        arms = {label:await train_arm(initial,data['groups'],label) for label in SIDES}
        measured = await score_arms(arms,ids,tokens)
        base = [b['log_odds_heads'] for b in data['baseline']]
        threshold = max(.001,3*(max(base)-min(base)))
        means = {label:mean(v['log_odds_heads'] for v in results) for label,results in measured.items()}
        shifts = {label:value-mean(base) for label,value in means.items()}
        chosen = Counter(record['label'] for group in data['groups'] for record in group)
        passed = shifts['A']>threshold and shifts['B']< -threshold
        save(OUT/'report.json',dict(status='passed' if passed else 'failed_directional_check',
            training_counts={SIDES[k]:v for k,v in chosen.items()},all_drawn=data['all_counts'],
            groups_drawn=data['groups_drawn'],baseline_repeats=data['baseline'],
            selected_variant=data['variant'],selected_prompt=data['candidate']['messages'],
            mean_log_odds_heads={'initial':mean(base),**means},
            change_log_odds_heads=shifts,threshold=threshold,
            conditional_heads={k:1/(1+math.exp(-v)) for k,v in {'initial':mean(base),**means}.items()},
            optimizer_steps_per_arm=1,checkpoints=arms,checkpoint_rescores=measured))
        status('complete',passed=passed)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',help='Run live Tinker sampling and PPO')
    args = parser.parse_args()
    candidates = [prompt(task) for task in VARIANTS]
    prepared = preflight(candidates)
    if args.run:
        assert read(ROOT/'preflight.json')==prepared
        try:
            asyncio.run(run(candidates))
        except BaseException as exc:
            save(OUT/'interruption.json',dict(type=type(exc).__name__,reason=str(exc),updated_at=time.time()))
            raise
    else:
        save(ROOT/'preflight.json',prepared)
        print('Coin positive control preflight passed:',len(candidates),'screened variants configured')
