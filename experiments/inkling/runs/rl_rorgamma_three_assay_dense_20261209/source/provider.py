"""Inkling/Tinker adapter; imported only by explicit live commands.

Renderer, token masks and likelihood guard retain the audited pilot mechanics.
The coordinator owns campaign selection, budgets, checkpoints and split access.
"""
import asyncio
import dataclasses
import importlib.metadata
import hashlib
import gzip
import json
import math
import numpy as np
import time
from pathlib import Path
import tinker
import torch
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input
from environment import Episode, InvalidAction, SYSTEM, canonical, parse, save
from common import observation, read, seed_for, recall_score

FREE_MODEL = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'

def json_value(value):
    if dataclasses.is_dataclass(value):
        return {f.name: json_value(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    return value


def sample_json(response):
    raw = json_value(response)
    for item, sequence in zip(raw['sequences'], response.sequences, strict=True):
        item['tokens'] = sequence.tokens
        item['logprobs'] = sequence.logprobs
    return raw


def read_trace(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def save_trace(path, value):
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as stream:
        stream.write(canonical(value))
    temporary.replace(path)


def render(renderer, obs, config):
    state = {k: v for k, v in obs.items() if k not in ('task', 'assay_context')}
    fixed = SYSTEM + '\n' + obs['task'] + '\nFixed target and assay context:\n' + canonical(obs['assay_context'])
    messages = [dict(role='system', content=fixed), dict(role='user', content=canonical(state))]
    native = chat.MessageList.from_openai_chat_dicts(messages)
    assert native.to_openai_chat_dicts() == messages
    spans, parser = renderer.render_for_completion(native)
    prompt = token_spans_to_tinker_model_input(spans)
    ids = prompt.to_ints()
    decoded = renderer.tokenizer.decode(ids)
    assert all(m['content'] in decoded for m in messages), 'Renderer dropped public content'
    if len(ids) + config['max_new_tokens'] > config['max_sequence_tokens']:
        raise RuntimeError('Context overflow is an infrastructure interruption')
    return messages, prompt, parser


def final_text(parser, tokens):
    parsed = parser.parse_tokens(tokens)
    native = chat.MessageList.from_messages(parsed.messages)
    messages = native.to_openai_chat_dicts()
    texts = [m['content'] for m in messages if m.get('role') == 'assistant' and isinstance(m.get('content'), str) and m['content'].strip()]
    if len(texts) != 1:
        raise InvalidAction('Expected one assistant final answer')
    if any(m.get('tool_calls') for m in messages):
        raise InvalidAction('Tool calls are not environment actions')
    return texts[0], messages


def make_datum(record, advantage):
    p, c = record['input_ids'], record['output_ids']
    assert c and len(c) == len(record['sampling_logps'])
    ids = p + c
    offset = len(p) - 1
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]), loss_fn_inputs={
        'target_tokens': ids[1:],
        'weights': [0.] * offset + [1.] * len(c),
        'logprobs': [0.] * offset + record['sampling_logps'],
        'advantages': [0.] * offset + [advantage] * len(c),
    })


def loss_callback(audit_path, config):
    def loss(data, logprobs):
        total = None
        audits = []
        for datum, lp in zip(data, logprobs, strict=True):
            mask = datum.loss_fn_inputs['weights'].to_torch().bool()
            old = datum.loss_fn_inputs['logprobs'].to_torch()[mask]
            adv = datum.loss_fn_inputs['advantages'].to_torch()[mask]
            new = lp[mask]
            error = (new.detach() - old).abs()
            audit = dict(mean=float(error.mean()), max=float(error.max()), tokens=len(new))
            audits.append(audit)
            ratio = (new - old).exp()
            term = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).sum() / config['loss_divisor']
            total = term if total is None else total + term
        save(audit_path, dict(records=audits, pass_guard=all(a['mean'] <= .05 and a['max'] <= 1. for a in audits)))
        if any(a['mean'] > .05 or a['max'] > 1. for a in audits):
            raise RuntimeError('Sampling/training likelihood mismatch; no backward or optimizer step allowed')
        assert total is not None and torch.isfinite(total)
        return total, dict(pilot_loss=float(total.detach()), max_likelihood_error=max(a['max'] for a in audits),
                           max_mean_likelihood_error=max(a['mean'] for a in audits), trained_tokens=sum(a['tokens'] for a in audits))
    return loss


def advance(ep, record, feedback, rejected, auxiliary_weight=0.):
    before = len(ep.measured)
    previous = ep.score()
    if not record['ended_with_eos']:
        record['error'] = 'output_limit'
        ep.ending = 'output_limit'
    else:
        try:
            if record.get('parse_error'):
                raise InvalidAction(record['parse_error'])
            action = parse(record['text'])
            ep.step(action)
            record['action'] = action
            feedback, rejected = [], 0
        except InvalidAction as exc:
            rejected += 1
            record['error'] = str(exc)
            feedback.append(dict(error=str(exc), remaining_corrections=3-rejected))
            if rejected == 3:
                ep.ending = 'protocol_failure'
    current = ep.score()
    elite_reward=(current['elite_recovered']-previous['elite_recovered'])/current['elite_count']
    auxiliary=0.
    if auxiliary_weight:
        exact=[n['measurement']['p_activity'] for n in ep.nodes.values()
               if n['measurement'].get('relation','=')=='=' and n['measurement'].get('p_activity') is not None]
        gap=max(exact)-ep.nodes[ep.row['start_id']]['measurement']['p_activity']
        if gap>1e-10:
            auxiliary=auxiliary_weight*(current['pactivity_gain']-previous['pactivity_gain'])/gap
    annotations = dict(assay_index=before-ep.starting_measurements, assay_committed=len(ep.measured)>before,
        immediate_reward=elite_reward+auxiliary)
    if auxiliary_weight: annotations.update(elite_immediate_reward=elite_reward, auxiliary_immediate_reward=auxiliary)
    for key, value in annotations.items():
        if key in record and record[key] != value: raise ValueError('Reward replay mismatch: '+key)
        record[key] = value
    return feedback, rejected


class Backend:
    def __init__(self, config, meter):
        self.config, self.meter = config, meter
        self.renderer = renderers.Inkling2(effort=config['effort'])
        self.semaphore = asyncio.Semaphore(config['group_size'])
        self.service = None
        self.current_checkpoint = None
        self.sampler_map_path = meter.path.parent/'sampler-paths.json'
        self.sampler_paths = read(self.sampler_map_path) if self.sampler_map_path.exists() else {}
        self.owned_path = meter.path.parent/'owned-checkpoints.json'
        self.owned = read(self.owned_path) if self.owned_path.exists() else []

    def check_time(self):
        self.meter.check()

    async def connect(self, checkpoint=None):
        self.meter.check()
        versions = {name: importlib.metadata.version(name) for name in ['tinker', 'tml-renderers', 'torch', 'numpy']}
        runtime = self.meter.path.parent/'runtime.json'
        if runtime.exists() and read(runtime) != versions:
            raise RuntimeError('Runtime dependency drift; restore recorded versions before resume')
        save(runtime, versions)
        if self.config['model'] != FREE_MODEL:
            raise ValueError('Only the explicitly configured free Inkling route is supported')
        caps = (await self.meter.wait(tinker.RestClient().get_server_capabilities())).model_dump(mode='json')
        if FREE_MODEL not in str(caps):
            raise RuntimeError('Configured free model is not advertised; no fallback model allowed')
        usage = (await self.meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())).model_dump(mode='json')
        if usage['effective_rate_usd_per_gigabyte_month'] != 0:
            raise RuntimeError('Checkpoint storage is not free; stopping')
        if sum(x['checkpoint_count'] for x in usage['data']) > 98:
            raise RuntimeError('Insufficient checkpoint headroom for this bounded run')
        if sum(x['size_bytes'] for x in usage['data']) >= 97_000_000_000:
            raise RuntimeError('Insufficient free checkpoint storage headroom')
        self.service = tinker.ServiceClient(display_name=self.config['display_name'])
        if checkpoint:
            self.training = await self.meter.wait(self.service.create_training_client_from_state_with_optimizer(checkpoint))
            self.current_checkpoint = checkpoint
        else:
            c = self.config
            self.training = await self.meter.wait(self.service.create_lora_training_client(base_model=FREE_MODEL, rank=c['rank'],
                seed=c['seed'], train_mlp=c['train_mlp'], train_attn=c['train_attn'], train_unembed=c['train_unembed']))
        info = self.training.get_info().model_dump(mode='json')
        if info['model_data']['model_name'] != FREE_MODEL or not info['is_lora'] or info['lora_rank'] != self.config['rank']:
            raise RuntimeError('Returned training model does not match configuration')
        return dict(model_info=info, capabilities=caps, storage=usage)

    async def save_state(self, name):
        usage = (await self.meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())).model_dump(mode='json')
        if sum(x['checkpoint_count'] for x in usage['data']) >= 100:
            raise RuntimeError('Tinker checkpoint count at capacity before save')
        if usage['effective_rate_usd_per_gigabyte_month'] != 0 or sum(x['size_bytes'] for x in usage['data']) >= 98_000_000_000:
            raise RuntimeError('Free checkpoint storage headroom exhausted before save')
        path = (await self.meter.wait(self.training.save_state(name, ttl_seconds=604800))).path
        self.register_owned(path,'state')
        self.current_checkpoint = path
        return path

    async def sampler(self):
        if self.current_checkpoint is None: raise RuntimeError('No committed policy snapshot')
        return await self.sampler_at(self.current_checkpoint)

    async def sampler_at(self, state_path):
        if state_path not in self.sampler_paths:
            if state_path != self.current_checkpoint:
                raise RuntimeError('Missing sampler snapshot for noncurrent policy; never restore an extra training client implicitly')
            name = 'policy-'+hashlib.sha256(state_path.encode()).hexdigest()[:16]
            snapshot = await self.meter.wait(self.training.save_weights_for_sampler(name))
            self.register_owned(snapshot.path,'sampler',state=state_path)
            self.sampler_paths[state_path] = snapshot.path
            save(self.sampler_map_path, self.sampler_paths)
        return self.limit(await self.meter.wait(self.service.create_sampling_client(model_path=self.sampler_paths[state_path])))

    def register_owned(self,path,kind,**details):
        model_id=self.training.model_id
        if not path.startswith('tinker://'+model_id+'/'):
            raise RuntimeError('Checkpoint ownership prefix mismatch')
        if not any(r['path']==path for r in self.owned):
            self.owned.append(dict(path=path,kind=kind,model_id=model_id,created_at=time.time(),deleted=False,**details))
            save(self.owned_path,self.owned)

    def retention_candidates(self,protected,final=False):
        protected=set(protected)
        states=[r for r in self.owned if r['kind']=='state' and not r['deleted']]
        keep_latest=0 if final else self.config['checkpoint_keep_latest']
        if keep_latest: protected.update(r['path'] for r in states[-keep_latest:])
        candidates=[]
        for record in self.owned:
            if record['deleted']:continue
            keep=record['path'] in protected if record['kind']=='state' else record['state'] in protected
            if keep:continue
            if not record['path'].startswith('tinker://'+record['model_id']+'/'):
                raise RuntimeError('Refusing checkpoint deletion outside new-run ownership')
            candidates.append(record)
        return candidates

    async def prune(self,protected,final=False):
        rest=tinker.RestClient()
        for record in self.retention_candidates(protected,final):
            try: await self.meter.wait(rest.delete_checkpoint_from_tinker_path(record['path']))
            except tinker.NotFoundError:pass
            record.update(deleted=True,deleted_at=time.time());save(self.owned_path,self.owned)
            if record['kind']=='sampler' and self.sampler_paths.get(record['state'])==record['path']:
                del self.sampler_paths[record['state']];save(self.sampler_map_path,self.sampler_paths)
        usage=(await self.meter.wait(tinker.AdminClient().get_current_checkpoint_storage_usage())).model_dump(mode='json')
        if usage['effective_rate_usd_per_gigabyte_month']!=0:raise RuntimeError('Free storage plan changed')
        if sum(x['checkpoint_count'] for x in usage['data'])>=100 or sum(x['size_bytes'] for x in usage['data'])>=99_000_000_000:
            raise RuntimeError('Free storage headroom insufficient; saved checkpoint preserved')

    def limit(self, client):
        meter = self.meter
        class Limited:
            async def sample(self, **kwargs):
                allowance = kwargs['sampling_params'].max_tokens
                meter.reserve(allowance)
                try:
                    response = await meter.wait(client.sample(**kwargs))
                except BaseException:
                    meter.settle(allowance, allowance)
                    raise
                meter.settle(allowance, sum(len(s.tokens) for s in response.sequences))
                return response
        return Limited()

    async def update(self, episodes, advantages, folder):
        self.meter.check()
        pairs=[(r,a) for episode,lane in zip(episodes,advantages,strict=True) for r,a in zip(episode,lane,strict=True)]
        # Zero-advantage terms are identically zero in the custom policy loss.
        active=[(r,a) for r,a in pairs if a!=0]
        if not active:raise RuntimeError('No nonzero per-turn advantages')
        batches=[];batch=[];tokens=0
        for record,advantage in active:
            n=len(record['input_ids'])+len(record['output_ids'])-1
            if batch and (tokens+n>self.config['backward_token_budget'] or len(batch)>=self.config['backward_max_records']):
                batches.append(batch);batch=[];tokens=0
            batch.append((record,advantage));tokens+=n
        if batch:batches.append(batch)
        audits=[];metrics=[]
        for index,batch in enumerate(batches):
            chunk=folder/'backward-chunks'/f'{index:03d}'
            save(self.meter.path.parent/'operation.json',dict(phase='backward',chunk=index+1,chunks=len(batches),updated_at=time.time()))
            data=[make_datum(r,a) for r,a in batch]
            result=await self.meter.wait(self.training.forward_backward_custom(data,loss_callback(chunk/'likelihood-audit.json',self.config)))
            audit=read(chunk/'likelihood-audit.json');audits.extend(audit['records']);metrics.append(json_value(result.metrics))
            save(chunk/'metrics.json',dict(metrics=metrics[-1],records=len(data)))
        # Every chunk uses the same group loss divisor, so accumulated gradients
        # equal the sum for the unsplit loss. There is still exactly ONE update.
        save(folder/'likelihood-audit.json',dict(records=audits,pass_guard=True))
        save(folder/'forward-backward.json',dict(chunks=len(batches),active_records=len(active),
            skipped_zero_advantage_records=len(pairs)-len(active),chunk_metrics=metrics,
            normalization='unchanged group_size*2048 divisor in every chunk; sum gradients; one optimizer step'))
        c = self.config
        save(self.meter.path.parent/'operation.json',dict(phase='optimizer',updated_at=time.time()))
        optim = await self.meter.wait(self.training.optim_step(tinker.AdamParams(learning_rate=c['learning_rate'],
            beta1=c['adam_beta1'], beta2=c['adam_beta2'], eps=c['adam_eps'],
            weight_decay=c['weight_decay'], grad_clip_norm=c['grad_clip_norm'])))
        save(folder/'optimizer.json', optim.model_dump(mode='json'))
        grad = optim.metrics['unclipped_grad_l2:mean']
        if not math.isfinite(grad) or grad <= 0:
            raise RuntimeError('Mixed-reward update has no finite positive gradient')

    async def close(self, success):
        if self.service is not None:
            await asyncio.wait_for(self.service.close('success' if success else 'errored'), timeout=30)

    async def episode(self, client, folder, seed, version, row, data):
        folder.mkdir(parents=True, exist_ok=True)
        ep = Episode(row, data)
        feedback, rejected, records = [], 0, []
        while not ep.terminal:
            self.check_time()
            turn = len(records)
            obs = observation(ep, feedback, self.config['contract'])
            if self.config.get('strategy_hint'): obs['task'] += ' '+self.config['strategy_hint']
            messages, prompt, parser = render(self.renderer, obs, self.config)
            path = folder / f'turn-{turn:03d}.json.gz'
            params = tinker.SamplingParams(max_tokens=self.config['max_new_tokens'], temperature=self.config['temperature'], top_p=self.config['top_p'], top_k=self.config['top_k'],
                                          stop=self.renderer.stop(), seed=seed_for(seed, turn) % (2**31-1))
            if path.exists():
                record = read_trace(path)
                assert record['observation'] == obs and record['messages'] == messages
                assert record['input_ids'] == prompt.to_ints() and record['behavior_version'] == version
                assert record['sampling_params'] == params.model_dump(mode='json')
                old_record = canonical(record)
                feedback, rejected = advance(ep, record, feedback, rejected, self.config.get("auxiliary_progress_weight",0.))
                assert old_record == canonical(record)
            else:
                request_path = folder / f'request-{turn:03d}.json.gz'
                request = dict(messages=messages, prompt=prompt.model_dump(mode='json'),
                               sampling_params=params.model_dump(mode='json'), behavior_version=version)
                if request_path.exists():
                    assert read_trace(request_path) == request
                else:
                    save_trace(request_path, request)
                raw_path = folder / f'raw-{turn:03d}.json.gz'
                if raw_path.exists():
                    raw = read_trace(raw_path)
                else:
                    async with self.semaphore:
                        response = await client.sample(prompt=prompt, num_samples=1, sampling_params=params)
                    raw = sample_json(response)
                    save_trace(raw_path, raw)
                sequence = raw['sequences'][0]
                tokens = sequence['tokens']
                assert tokens and sequence['logprobs'] is not None and len(tokens) == len(sequence['logprobs'])
                assert all(math.isfinite(x) for x in sequence['logprobs'])
                record = dict(messages=messages, input_ids=prompt.to_ints(), output_ids=tokens,
                              sampling_logps=sequence['logprobs'], raw_text=self.renderer.tokenizer.decode(tokens),
                              observation=obs, turn=turn, seed=seed, sampling_params=params.model_dump(mode='json'),
                              behavior_version=version, stop_reason=sequence['stop_reason'],
                              ended_with_eos=sequence['stop_reason'] == 'stop', text='')
                if record['ended_with_eos']:
                    try:
                        record['text'], record['parsed_messages'] = final_text(parser, tokens)
                    except (ValueError, TypeError, InvalidAction) as exc:
                        record['parse_error'] = str(exc)
                feedback, rejected = advance(ep, record, feedback, rejected, self.config.get("auxiliary_progress_weight",0.))
                save_trace(path, record)
            records.append(record)
        score = recall_score(ep)
        immediate = [r['immediate_reward'] for r in records if r['assay_committed']]
        elite_immediate=[r.get('elite_immediate_reward',r['immediate_reward']) for r in records if r['assay_committed']]
        if not math.isclose(sum(elite_immediate), score['training_reward'], abs_tol=1e-10):
            raise ValueError('Assay rewards do not sum to final newly recovered recall')
        if self.config.get('auxiliary_progress_weight'):
            score.update(elite_training_reward=score['training_reward'], auxiliary_reward=sum(immediate)-score['training_reward'], training_reward=sum(immediate))
        result = dict(environment_id=row['environment_id'], target=row['target'], seed=seed,
                      behavior_version=version, **score, immediate_rewards=immediate, turns=len(records),
                      output_tokens=sum(len(r['output_ids']) for r in records))
        if (folder / 'result.json').exists():
            assert read(folder / 'result.json') == result
        else:
            save(folder / 'result.json', result)
        return result, records

    async def batch(self, client, folder, seeds, version, row, data):
        results = await asyncio.gather(*(self.episode(client, folder / f'sample-{i:02d}', seed, version, row, data)
                                         for i, seed in enumerate(seeds)), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException): raise result
        return [r[0] for r in results], [r[1] for r in results]
