"""Bounded free Tinker pilot with a distinct advantage for every assay decision."""
from __future__ import annotations

import asyncio
import fcntl
import importlib.metadata
import math
import os
import time
import traceback

import numpy as np
import tinker
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input

from objective import (ROOT, SYSTEM, Episode, InvalidAction, canonical, digest, parse,
                       read, reward_to_go, save, summarize, turn_advantages)
from transport import event, loss_callback, make_datum, native

CONFIG = read(ROOT/'configuration.json')
FREE_MODEL = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'


def render(renderer, observation):
    messages = [dict(role='system', content=SYSTEM), dict(role='user', content=canonical(observation))]
    message_list = chat.MessageList.from_openai_chat_dicts(messages)
    assert message_list.to_openai_chat_dicts() == messages
    spans, parser = renderer.render_for_completion(message_list)
    prompt = token_spans_to_tinker_model_input(spans)
    decoded = renderer.tokenizer.decode(prompt.to_ints())
    assert all(message['content'] in decoded for message in messages), 'Dropped prompt content'
    if len(prompt.to_ints()) + CONFIG['max_tokens'] > CONFIG['max_sequence_tokens']:
        raise RuntimeError('Context overflow is an infrastructure interruption')
    return messages, prompt, parser


def final_text(parser, tokens):
    parsed = parser.parse_tokens(tokens)
    messages = chat.MessageList.from_messages(parsed.messages).to_openai_chat_dicts()
    finals = [m['content'] for m in messages if m.get('role') == 'assistant'
              and isinstance(m.get('content'), str) and m['content'].strip()]
    if len(finals) != 1 or any(m.get('tool_calls') for m in messages):
        raise InvalidAction('Expected one final JSON action')
    return finals[0], messages


def advance(ep, record, feedback, rejected):
    """One committed assay advances discount time; corrections do not spend an assay."""
    assert record['assay_index'] == len(ep.rewards)
    if not record['ended_with_eos']:
        record['error'] = 'output_limit'
        ep.ending = 'output_limit'
        return feedback, rejected
    try:
        if record.get('parse_error'):
            raise InvalidAction(record['parse_error'])
        action = parse(record['text'])
        transition = ep.step(action)
        record['action'] = action
        record['transition_private'] = transition
        feedback, rejected = [], 0
    except InvalidAction as exc:
        rejected += 1
        record['error'] = str(exc)
        feedback = feedback + [dict(error=str(exc), remaining_corrections=3-rejected)]
        if rejected >= 3:
            ep.ending = 'protocol_failure'
    return feedback, rejected


class Runner:
    def __init__(self):
        self.data = read(ROOT/'environment.json')
        self.row = read(ROOT/'selection.json')['row']
        assert len(self.data['nodes'])*CONFIG['assay_budget_percent']//100 == self.row['total_budget']
        assert self.row['total_budget'] == CONFIG['total_measurements']
        self.renderer = renderers.Inkling2(effort=CONFIG['effort'])
        self.progress = read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else dict(
            started_at=time.time(), updates=0, completed_groups=0, checkpoint=None,
            owned_checkpoints=[], evaluations=[], accumulated_training_seconds=0.)
        self.session_id = None
        self.semaphore = asyncio.Semaphore(CONFIG['group_size'])

    def status(self, phase, **details):
        save(ROOT/'status.json', dict(phase=phase, updated_at=time.time(), pid=os.getpid(),
            updates=self.progress['updates'], completed_groups=self.progress['completed_groups'], **details))

    async def storage_check(self, label, reserve_bytes=0):
        value = native(await tinker.AdminClient().get_current_checkpoint_storage_usage())
        save(ROOT/'storage'/f'{label}.json', value)
        assert value['effective_rate_usd_per_gigabyte_month'] == 0, 'Paid storage is not authorized'
        assert sum(v['checkpoint_count'] for v in value['data']) < 90, 'Free checkpoint headroom exhausted'
        assert sum(v['size_bytes'] for v in value['data']) + reserve_bytes < 90*1024**3, 'Free storage headroom exhausted'

    async def checkpoint(self, training, label, completed_group=None):
        await self.storage_check(f'before-{label}', CONFIG['checkpoint_reserve_bytes'])
        self.status('saving_checkpoint', label=label)
        receipt = await training.save_state(label)
        value = dict(receipt=native(receipt), updates=self.progress['updates'],
                     completed_groups=self.progress['completed_groups'] if completed_group is None else completed_group,
                     training_run_id=training.model_id)
        save(ROOT/'checkpoints'/f'{label}.json', value)
        # Only this atomic progress write commits the new weights/optimizer state.
        self.progress['checkpoint'] = receipt.path
        self.progress['completed_groups'] = value['completed_groups']
        self.progress['owned_checkpoints'].append(receipt.path)
        save(ROOT/'progress.json', self.progress)

    async def episode(self, client, folder, seed, version):
        ep = Episode(self.data, self.row)
        feedback, rejected, records = [], 0, []
        while not ep.terminal:
            turn = len(records)
            obs = ep.observation(feedback)
            obs['response_token_limit'] = CONFIG['max_tokens']
            messages, prompt, parser = render(self.renderer, obs)
            params = tinker.SamplingParams(max_tokens=CONFIG['max_tokens'], temperature=CONFIG['temperature'],
                top_p=CONFIG['top_p'], top_k=CONFIG['top_k'], stop=self.renderer.stop(),
                seed=(seed*1000+turn) % (2**31-1))
            request = dict(messages=messages, prompt=prompt.model_dump(mode='json'),
                           sampling_params=params.model_dump(mode='json'), behavior_version=version,
                           seed=seed, turn=turn, assay_index=len(ep.rewards))
            request_path = folder/f'request-{turn:03d}.json'
            if request_path.exists():
                assert read(request_path) == request, 'Replay request drift'
            else:
                save(request_path, request)
            record_path = folder/f'turn-{turn:03d}.json'
            if record_path.exists():
                record = read(record_path)
                assert record['observation'] == obs and record['messages'] == messages
                assert record['input_ids'] == prompt.to_ints() and record['behavior_version'] == version
                assert record['sampling_params'] == params.model_dump(mode='json')
                before = canonical(record)
                feedback, rejected = advance(ep, record, feedback, rejected)
                assert canonical(record) == before, 'Replay transition drift'
            else:
                raw_path = folder/f'raw-{turn:03d}.json'
                if raw_path.exists():
                    raw = read(raw_path)
                else:
                    self.status('sampling', folder=str(folder.relative_to(ROOT)), turn=turn)
                    async with self.semaphore:
                        response = await client.sample(prompt=prompt, num_samples=1, sampling_params=params)
                    raw = native(response)
                    # SDK dataclass arrays are converted explicitly by native().
                    for item, sequence in zip(raw['sequences'], response.sequences, strict=True):
                        item['tokens'], item['logprobs'] = sequence.tokens, sequence.logprobs
                    save(raw_path, raw)
                sequence = raw['sequences'][0]
                tokens, logps = sequence['tokens'], sequence['logprobs']
                assert tokens and logps is not None and len(tokens) == len(logps)
                assert all(math.isfinite(v) for v in logps)
                record = dict(messages=messages, input_ids=prompt.to_ints(), output_ids=tokens,
                    sampling_logps=logps, observation=obs, turn=turn, assay_index=len(ep.rewards),
                    behavior_version=version, sampling_params=params.model_dump(mode='json'), seed=seed,
                    ended_with_eos=sequence['stop_reason']=='stop', stop_reason=sequence['stop_reason'],
                    raw_text=self.renderer.tokenizer.decode(tokens), text='')
                if record['ended_with_eos']:
                    try:
                        record['text'], record['parsed_messages'] = final_text(parser, tokens)
                    except (ValueError, TypeError, InvalidAction) as exc:
                        record['parse_error'] = str(exc)
                feedback, rejected = advance(ep, record, feedback, rejected)
                save(record_path, record)
            records.append(record)
        result = dict(**ep.score(), seed=seed, behavior_version=version, turns=len(records),
            output_tokens=sum(len(r['output_ids']) for r in records),
            discounted_initial_return=(reward_to_go(ep.rewards, CONFIG['gamma']) or [0.])[0])
        path = folder/'result.json'
        if path.exists():
            assert read(path) == result, 'Replay score drift'
        else:
            save(path, result)
            event('episode', folder=str(folder.relative_to(ROOT)), elite_recall_percent=result['elite_recall_percent'],
                recovered_elites=result['recovered_elite_count'], new_assays=result['new_assays_used'],
                immediate_rewards=result['immediate_rewards'], ending=result['termination'])
        return result, records

    async def batch(self, client, folder, seeds, version):
        assert len(set(seeds)) == len(seeds)
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(self.episode(client, folder/f'sample-{i:02d}', seed, version))
                     for i, seed in enumerate(seeds)]
        values = [task.result() for task in tasks]
        return [v[0] for v in values], [v[1] for v in values]

    async def evaluate(self, client, label):
        folder = ROOT/'evaluation'/label
        seeds = [CONFIG['seed'] + 500000 + i for i in range(CONFIG['eval_rollouts'])]
        self.status('evaluation', label=label)
        results, _ = await self.batch(client, folder, seeds, self.progress['updates'])
        summary = dict(summarize(results), label=label, policy_updates=self.progress['updates'],
                       paired_evaluation_seeds=seeds)
        save(folder/'summary.json', summary)
        event('evaluation', **summary)
        return results, summary

    async def close(self, service, finish):
        self.status('closing_session', finish_reason=finish)
        task = asyncio.ensure_future(service.close(finish))
        done, _ = await asyncio.wait([task], timeout=20)
        if done:
            await task
        if self.session_id is None:
            url = service.get_console_url().rstrip('/')
            self.session_id = None if url.endswith('/sessions') else url.split('/')[-1]
        if self.session_id is None:
            assert done, 'Session identity unavailable while close pending'
            return
        value = native(await tinker.RestClient().search_sessions(tinker.types.SessionSearchRequest(session_id=self.session_id)))
        save(ROOT/'session-terminal-status.json', value)
        matches = [v for v in value['sessions'] if v['session_id'] == self.session_id]
        assert matches and matches[0]['status']['type'] == 'client_finished', 'Remote session not confirmed terminal'
        save(ROOT/'local-cleanup.json', dict(remote_terminal=True, close_returned=bool(done), finish_reason=finish))
        self.status('complete' if finish == 'success' else 'interrupted', finish_reason=finish)
        if not done:
            os._exit(0 if finish == 'success' else 1)

    async def execute(self):
        assert CONFIG['model'] == FREE_MODEL and CONFIG['gamma'] == 1.
        frozen = dict(configuration_sha256=digest(ROOT/'configuration.json'),
            environment_sha256=digest(ROOT/'environment.json'), selection_sha256=digest(ROOT/'selection.json'),
            lineage_sha256=digest(ROOT/'lineage.json'),
            sources={p.name:digest(p) for p in (ROOT/'source').glob('*.py')},
            versions={p:importlib.metadata.version(p) for p in ['tinker', 'tml-renderers', 'torch']})
        if (ROOT/'experiment.json').exists():
            assert read(ROOT/'experiment.json') == frozen, 'Frozen experiment drift'
        else:
            save(ROOT/'experiment.json', frozen)
        lineage = read(ROOT/'lineage.json')
        from pathlib import Path
        parent = Path(lineage['parent'])
        assert digest(parent/'experiment.json') == lineage['parent_experiment_sha256']
        assert digest(parent/'checkpoints/initial.json') == lineage['parent_initial_receipt_sha256']
        assert lineage['parent_initial_updates'] == 0
        assert CONFIG['initialization_checkpoint'] == lineage['initial_checkpoint']
        assert digest(ROOT/'environment.json') == lineage['parent_environment_sha256']
        await self.storage_check('start')
        caps = native(await tinker.RestClient().get_server_capabilities())
        assert FREE_MODEL in [m['model_name'] for m in caps['supported_models']]
        save(ROOT/'capabilities.json', caps)
        service = tinker.ServiceClient(display_name='Medchem ROCK2 20pct chronological elite reward-to-go',
            user_metadata={'task':'elite-recall-per-assay-rtg-20pct', 'date':'2026-12-02'})
        finish = 'errored'
        try:
            self.status('creating_or_restoring_adapter')
            if self.progress['checkpoint']:
                training = await service.create_training_client_from_state_with_optimizer(self.progress['checkpoint'])
            elif CONFIG.get('initialization_checkpoint'):
                training = await service.create_training_client_from_state_with_optimizer(CONFIG['initialization_checkpoint'])
            else:
                training = await service.create_lora_training_client(base_model=FREE_MODEL, rank=CONFIG['rank'],
                    seed=CONFIG['initial_adapter_seed'], train_mlp=True, train_attn=True, train_unembed=False)
            self.session_id = training.model_id.split(':train:', 1)[0]
            info = native(await asyncio.to_thread(training.get_info))
            assert info['model_data']['model_name'] == FREE_MODEL
            save(ROOT/'sessions'/f'{time.time_ns()}.json', dict(console_url=service.get_console_url(),
                training_run_id=training.model_id, restored_checkpoint=self.progress['checkpoint'] or CONFIG.get('initialization_checkpoint'), info=info))
            if self.progress['checkpoint'] is None:
                await self.checkpoint(training, 'initial')
            client = await training.save_weights_and_get_sampling_client()
            baseline_path = ROOT/'evaluation/baseline/summary.json'
            if not baseline_path.exists():
                assert self.progress['updates'] == 0
                _, baseline = await self.evaluate(client, 'baseline')
            else:
                baseline = read(baseline_path)
            reason = 'group_cap'
            for group in range(self.progress['completed_groups'], CONFIG['max_groups']):
                if self.progress['updates'] >= CONFIG['max_updates']:
                    reason = 'update_cap'
                    break
                if self.progress['accumulated_training_seconds'] >= CONFIG['max_training_wall_seconds']:
                    reason = 'training_wall_cap'
                    break
                started = time.monotonic()
                client = await training.save_weights_and_get_sampling_client()
                folder = ROOT/'training'/f'group-{group:03d}'
                seeds = [CONFIG['seed'] + 100000 + group*100 + i for i in range(CONFIG['group_size'])]
                results, episodes = await self.batch(client, folder, seeds, self.progress['updates'])
                advantages, audit = turn_advantages(results, episodes, CONFIG['gamma'])
                save(folder/'advantages.json', audit)
                informative = any(abs(a) > 1e-12 for lane in advantages for a in lane)
                metric = dict(group=group, behavior_updates=self.progress['updates'],
                    optimizer_step=informative, summary=summarize(results),
                    min_advantage=min(a for lane in advantages for a in lane),
                    max_advantage=max(a for lane in advantages for a in lane))
                if informative:
                    data = [make_datum(record, a) for records, lane in zip(episodes, advantages, strict=True)
                            for record, a in zip(records, lane, strict=True)]
                    attempt = folder/'attempts'/str(time.time_ns())
                    save(attempt/'intent.json', dict(previous_checkpoint=self.progress['checkpoint'],
                         training_run_id=training.model_id, data_records=len(data)))
                    self.status('forward_backward', group=group)
                    backward = await training.forward_backward_custom(data, loss_callback(attempt/'likelihood-audit.json'))
                    save(attempt/'backward.json', native(backward))
                    self.status('optimizer_step', group=group)
                    optim = await training.optim_step(tinker.AdamParams(learning_rate=CONFIG['learning_rate'],
                        beta1=.9, beta2=.999, eps=1e-8, weight_decay=0., grad_clip_norm=1.))
                    save(attempt/'optimizer.json', native(optim))
                    gradient = optim.metrics['unclipped_grad_l2:mean']
                    assert math.isfinite(gradient) and gradient > 0, 'Nonpositive or nonfinite gradient'
                    self.progress['updates'] += 1
                    self.progress['accumulated_training_seconds'] += time.monotonic() - started
                    await self.checkpoint(training, f'group-{group:03d}-update-{self.progress["updates"]:03d}', group+1)
                    metric.update(gradient=gradient, updates=self.progress['updates'])
                else:
                    self.progress['completed_groups'] = group+1
                    self.progress['accumulated_training_seconds'] += time.monotonic() - started
                    save(ROOT/'progress.json', self.progress)
                    metric['skipped_reason'] = 'all_turn_advantages_zero'
                save(folder/'update.json', metric)
                event('training_group', **metric)
            if self.progress['updates'] >= CONFIG['max_updates']:
                reason = 'update_cap'
            await self.storage_check('before_final')
            client = await training.save_weights_and_get_sampling_client()
            results, final = await self.evaluate(client, f'final-update-{self.progress["updates"]:03d}')
            initial = [read(ROOT/'evaluation/baseline'/f'sample-{i:02d}/result.json') for i in range(CONFIG['eval_rollouts'])]
            assert [r['seed'] for r in initial] == [r['seed'] for r in results]
            differences = np.array([r['elite_recall_percent']-b['elite_recall_percent'] for r,b in zip(results,initial)])
            rng = np.random.default_rng(CONFIG['seed'])
            draws = rng.integers(len(differences), size=(10000, len(differences)))
            report = dict(status='completed_bounded_pilot', stop_reason=reason, gamma=CONFIG['gamma'],
                updates=self.progress['updates'], training_groups=self.progress['completed_groups'],
                baseline=baseline, final=final, elite_recall_change_percentage_points=float(differences.mean()),
                paired_recall_change_bootstrap95=np.quantile(differences[draws].mean(axis=1), [.025,.975]).tolist(),
                paired_recall_changes=differences.tolist(), checkpoint=self.progress['checkpoint'],
                caveat='Eight paired rollouts on one training target/start. Exploratory pilot, not evidence of generalization or superiority to terminal-credit training; no matched training-control arm.')
            save(ROOT/'report.json', report)
            self.progress.update(status='complete', finished_at=time.time())
            save(ROOT/'progress.json', self.progress)
            event('complete', **report)
            finish = 'success'
        except BaseException as exc:
            save(ROOT/'interruptions'/f'{time.time_ns()}.json', dict(error=str(exc), traceback=traceback.format_exc()))
            self.status('interrupted', error=str(exc))
            raise
        finally:
            await self.close(service, finish)


if __name__ == '__main__':
    with (ROOT/'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(Runner().execute())
