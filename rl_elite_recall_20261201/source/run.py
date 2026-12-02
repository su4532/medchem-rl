"""New Inkling elite-recall pilot. Historical experiments are never modified.

Reward is newly recovered elite fraction, with terminal credit per completion.
Run explicitly with python source/run.py; importing this module launches nothing."""
from __future__ import annotations

import argparse
import dataclasses
import numpy as np
import asyncio
import hashlib
import importlib.metadata
import json
import math
import statistics
import time
import traceback
from pathlib import Path

import tinker
import torch
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input

from environment import Episode, InvalidAction, SYSTEM, canonical, digest, parse, save
from common import PANEL, load_panel, observation, read, seed_for, recall_score

ROOT = Path(__file__).resolve().parent.parent
CONFIG = read(ROOT / 'configuration.json')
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


def event(kind, **values):
    item = dict(event=kind, time=time.time(), **values)
    print(json.dumps(item, allow_nan=False), flush=True)
    with (ROOT / 'events.jsonl').open('a') as f:
        f.write(json.dumps(item, allow_nan=False) + '\n')


def render(renderer, obs):
    messages = [dict(role='system', content=SYSTEM), dict(role='user', content=canonical(obs))]
    native = chat.MessageList.from_openai_chat_dicts(messages)
    assert native.to_openai_chat_dicts() == messages
    spans, parser = renderer.render_for_completion(native)
    prompt = token_spans_to_tinker_model_input(spans)
    ids = prompt.to_ints()
    decoded = renderer.tokenizer.decode(ids)
    assert all(m['content'] in decoded for m in messages), 'Renderer dropped public content'
    if len(ids) + CONFIG['max_new_tokens'] > CONFIG['max_sequence_tokens']:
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


def loss_callback(audit_path):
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
            term = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).sum() / CONFIG['loss_divisor']
            total = term if total is None else total + term
        save(audit_path, dict(records=audits, pass_guard=all(a['mean'] <= .05 and a['max'] <= 1. for a in audits)))
        if any(a['mean'] > .05 or a['max'] > 1. for a in audits):
            raise RuntimeError('Sampling/training likelihood mismatch; no backward or optimizer step allowed')
        assert total is not None and torch.isfinite(total)
        return total, dict(pilot_loss=float(total.detach()), max_likelihood_error=max(a['max'] for a in audits),
                           max_mean_likelihood_error=max(a['mean'] for a in audits), trained_tokens=sum(a['tokens'] for a in audits))
    return loss


def advance(ep, record, feedback, rejected):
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
    return feedback, rejected


class Runner:
    def __init__(self):
        self.config = CONFIG
        if CONFIG['contract'] != 'elite_recall':
            raise ValueError('This runner requires the elite_recall reward and prompt')
        rows, data = load_panel()
        self.row = rows[CONFIG['environment_id']]
        self.data = data[self.row['environment_id']]
        self.row = dict(self.row)
        total = len(self.data['nodes']) * CONFIG['assay_budget_percent'] // 100
        if total < 1: raise ValueError('Budget must include the starting compound')
        self.row.update(total_budget=total, additional_budget=total-1)
        self.renderer = renderers.Inkling2(effort=CONFIG['effort'])
        self.deadline = time.monotonic() + CONFIG['wall_hours'] * 3600
        self.semaphore = asyncio.Semaphore(CONFIG['group_size'])

    def check_time(self):
        if time.monotonic() > self.deadline:
            raise TimeoutError('Pilot deadline reached; saved evidence and checkpoints remain resumable')

    async def episode(self, client, folder, seed, version):
        folder.mkdir(parents=True, exist_ok=True)
        ep = Episode(self.row, self.data)
        feedback, rejected, records = [], 0, []
        while not ep.terminal:
            self.check_time()
            turn = len(records)
            obs = observation(ep, feedback, CONFIG['contract'])
            messages, prompt, parser = render(self.renderer, obs)
            path = folder / f'turn-{turn:03d}.json'
            params = tinker.SamplingParams(max_tokens=4096, temperature=1., top_p=1., top_k=-1,
                                          stop=self.renderer.stop(), seed=seed_for(seed, turn) % (2**31-1))
            if path.exists():
                record = read(path)
                assert record['observation'] == obs and record['messages'] == messages
                assert record['input_ids'] == prompt.to_ints() and record['behavior_version'] == version
                assert record['sampling_params'] == params.model_dump(mode='json')
                old_record = canonical(record)
                feedback, rejected = advance(ep, record, feedback, rejected)
                assert old_record == canonical(record)
            else:
                request_path = folder / f'request-{turn:03d}.json'
                request = dict(messages=messages, prompt=prompt.model_dump(mode='json'),
                               sampling_params=params.model_dump(mode='json'), behavior_version=version)
                if request_path.exists():
                    assert read(request_path) == request
                else:
                    save(request_path, request)
                raw_path = folder / f'raw-{turn:03d}.json'
                if raw_path.exists():
                    raw = read(raw_path)
                else:
                    async with self.semaphore:
                        response = await client.sample(prompt=prompt, num_samples=1, sampling_params=params)
                    raw = sample_json(response)
                    save(raw_path, raw)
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
                feedback, rejected = advance(ep, record, feedback, rejected)
                save(path, record)
            records.append(record)
        score = recall_score(ep)
        result = dict(environment_id=self.row['environment_id'], target=self.row['target'], seed=seed,
                      behavior_version=version, **score, turns=len(records),
                      output_tokens=sum(len(r['output_ids']) for r in records))
        if (folder / 'result.json').exists():
            assert read(folder / 'result.json') == result
        else:
            save(folder / 'result.json', result)
            event('episode', folder=str(folder.relative_to(ROOT)), success=result['success'],
                  gain=result['pactivity_gain'], reward=result['training_reward'], ending=result['termination'],
                  output_tokens=result['output_tokens'])
        return result, records

    async def batch(self, client, folder, seeds, version):
        results = await asyncio.gather(*(self.episode(client, folder / f'sample-{i:02d}', seed, version)
                                         for i, seed in enumerate(seeds)))
        return [r[0] for r in results], [r[1] for r in results]

    async def evaluate(self, client, phase, version):
        seeds = [CONFIG['seed'] + 2000000 + i for i in range(CONFIG['eval_repeats'])]
        results, _ = await self.batch(client, ROOT / 'results' / phase, seeds, version)
        summary = summarize(results)
        save(ROOT / 'results' / phase / 'summary.json', summary)
        event('evaluation', phase=phase, **summary)
        return summary

    async def run(self):
        assert CONFIG['model'] == FREE_MODEL
        sources = {str(p.relative_to(ROOT)): digest(p) for p in (ROOT / 'source').rglob('*')
                   if p.is_file() and '__pycache__' not in p.parts}
        metadata = dict(configuration_sha256=digest(ROOT / 'configuration.json'), sources=sources,
                        panel_manifest_sha256=digest(PANEL / 'manifest.json'),
                        packages={p: importlib.metadata.version(p) for p in ['tinker', 'tml-renderers', 'torch']})
        manifest = ROOT / 'experiment.json'
        if manifest.exists():
            assert read(manifest) == metadata, 'Frozen pilot source or configuration drift'
        else:
            save(manifest, metadata)
        service = tinker.ServiceClient(display_name='Medchem elite-recall Inkling pilot',
                                       user_metadata={'task': 'one-environment-elite-recall-pilot', 'date': '2026-12-01'})
        status = 'errored'
        try:
            progress_path = ROOT / 'progress.json'
            if progress_path.exists():
                progress = read(progress_path)
                training = await service.create_training_client_from_state_with_optimizer(progress['checkpoint'])
            else:
                training = await service.create_lora_training_client(base_model=FREE_MODEL, rank=16,
                             seed=CONFIG['seed'], train_mlp=True, train_attn=True, train_unembed=False)
                initial = await training.save_state('initial')
                progress = dict(completed_groups=0, updates=0, checkpoint=initial.path,
                                initial_checkpoint=initial.path)
                save(progress_path, progress)
            session = dict(console_url=service.get_console_url(), training_url=training.get_console_url(),
                           model_id=training.model_id, model_info=training.get_info().model_dump(mode='json'))
            save(ROOT / f'session-{int(time.time())}.json', session)
            event('training_ready', **session)
            if not (ROOT / 'results/baseline/summary.json').exists():
                assert progress['updates'] == 0
                baseline_client = await training.save_weights_and_get_sampling_client()
                await self.evaluate(baseline_client, 'baseline', 0)
            for group in range(progress['completed_groups'], CONFIG['max_groups']):
                if progress['updates'] >= CONFIG['target_updates']:
                    break
                self.check_time()
                client = await training.save_weights_and_get_sampling_client()
                folder = ROOT / 'results/train' / f'group-{group:03d}'
                seeds = [CONFIG['seed'] + 100000 + group*100 + i for i in range(CONFIG['group_size'])]
                results, episodes = await self.batch(client, folder, seeds, progress['updates'])
                rewards = [r['training_reward'] for r in results]
                mean = statistics.mean(rewards)
                adv = [r-mean for r in rewards]
                metric = dict(group=group, rewards=rewards, advantages=adv, optimizer_step=len(set(rewards))>1)
                if metric['optimizer_step']:
                    data = [make_datum(r, a) for episode, a in zip(episodes, adv) for r in episode]
                    save(folder / 'update-intent.json', dict(previous_checkpoint=progress['checkpoint'],
                         behavior_version=progress['updates'], data_records=len(data),
                         completion_tokens=sum(len(r['output_ids']) for e in episodes for r in e)))
                    event('backward_start', group=group, records=len(data))
                    result = await training.forward_backward_custom(data, loss_callback(folder / 'likelihood-audit.json'))
                    save(folder / 'forward-backward.json', json_value(result))
                    optim = await training.optim_step(tinker.AdamParams(learning_rate=1e-5, beta1=.9, beta2=.999,
                                                                      eps=1e-8, weight_decay=0., grad_clip_norm=1.))
                    save(folder / 'optimizer.json', optim.model_dump(mode='json'))
                    metric['training_metrics'] = result.metrics
                    metric['optimizer_metrics'] = optim.metrics
                    progress['updates'] += 1
                    checkpoint = await training.save_state(f'group-{group:03d}-update-{progress["updates"]:03d}')
                    progress['checkpoint'] = checkpoint.path
                progress['completed_groups'] = group+1
                metric['updates'] = progress['updates']
                metric['checkpoint'] = progress['checkpoint']
                save(folder / 'metrics.json', metric)
                save(progress_path, progress)
                event('training_group', **metric)
            final = await training.save_weights_for_sampler('final-pilot')
            save(ROOT / 'final-sampler.json', final.model_dump(mode='json'))
            client = await service.create_sampling_client(model_path=final.path)
            await self.evaluate(client, 'final', progress['updates'])
            report = dict(status=('complete' if progress['updates'] >= CONFIG['target_updates'] else 'group_cap_reached'), progress=progress, baseline=read(ROOT / 'results/baseline/summary.json'),
                          final=read(ROOT / 'results/final/summary.json'), final_sampler=final.path,
                          caveat='Single training environment and start; fresh evaluation seeds, not target generalization.')
            report['delta'] = {k: report['final'][k]-report['baseline'][k]
                               for k in ['elite_recovery_rate', 'mean_pactivity_gain', 'mean_training_reward', 'block_pass_at_8', 'mean_elite_recall_percent']}
            save(ROOT / 'report.json', report)
            event('run_finished', **report)
            status = 'success'
        except BaseException as exc:
            save(ROOT / f'interruption-{int(time.time())}.json', dict(type=type(exc).__name__, error=str(exc),
                                                                 traceback=traceback.format_exc()))
            raise
        finally:
            await service.close(status)


def summarize(results):
    return dict(episodes=len(results),
                mean_elite_recall_percent=statistics.mean(r['elite_recall_percent'] for r in results),
                mean_starting_elite_recall_percent=statistics.mean(r['starting_elite_recall_percent'] for r in results),
                mean_within_episode_recall_change_pp=statistics.mean(r['within_episode_recall_change_pp'] for r in results),
                mean_elites_recovered=statistics.mean(r['elite_recovered'] for r in results),
                mean_measurements=statistics.mean(r['measurements'] for r in results),
                any_elite_hit_rate=statistics.mean(r['success'] for r in results),
                elite_hits=sum(r['success'] for r in results),
                elite_recovery_rate=statistics.mean(r['success'] for r in results),
                mean_pactivity_gain=statistics.mean(r['pactivity_gain'] for r in results),
                mean_training_reward=statistics.mean(r['training_reward'] for r in results),
                block_pass_at_8=statistics.mean(any(r['success'] for r in results[i:i+8]) for i in range(0,len(results),8)),
                protocol_failures=sum(r['termination']=='protocol_failure' for r in results),
                output_limits=sum(r['termination']=='output_limit' for r in results))


if __name__ == '__main__':
    asyncio.run(Runner().run())
