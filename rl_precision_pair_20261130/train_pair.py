"""Matched continuations of checkpoint 100; reuse frozen sampling and environment."""
import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'source'))
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import environment
import train_parent
from train_parent import Runner, token_logps, surrogate, advantages, state_hash
from common import read, save, digest, canonical, SHAPED_INSTRUCTIONS, replay
from shaped_train import ShapedEpisode
from worker import Policy

ORIGINAL_INSTRUCTIONS = environment.INSTRUCTIONS
PROTOCOL = read(ROOT / 'protocol.json')
PREFIX = os.environ.get('RUN_S3_PREFIX', '')


def aws(*args):
    subprocess.run(['aws', *args, '--only-show-errors'], check=True)


def emit(event, **values):
    print(canonical(dict(event=event, time=time.time(), **values)), flush=True)


def file_manifest(directory):
    return {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob('*'))
            if p.is_file() and p.name != 'MANIFEST.json'}


def verify_manifest(directory):
    expected = read(directory / 'MANIFEST.json')
    assert file_manifest(directory) == expected, 'Checkpoint file integrity failed'


class PairedRunner(Runner):
    def __init__(self, precision):
        self.precision = precision
        self.dtype = torch.float16 if precision == 'fp16' else torch.float32
        self.output = ROOT / 'results' / 'training'
        self.output.mkdir(parents=True, exist_ok=True)
        self.args = SimpleNamespace(**{k: PROTOCOL[k] for k in (
            'seed', 'group_size', 'learning_rate', 'max_new_tokens', 'max_sequence_tokens')})
        self.panel = read(ROOT / 'source/panel/manifest.json')
        self.rows = self.panel['environments']
        self.data = {}
        for row in self.rows:
            path = ROOT / 'source/panel' / row['file']
            assert digest(path) == row['sha256']
            self.data[row['environment_id']] = read(path)
        for name, sha in read(ROOT / 'frozen-source-checksums.json').items():
            assert digest(ROOT / name) == sha, name
        for name, sha in read(ROOT / 'initial-checksums.json').items():
            assert digest(ROOT / 'initial-checkpoint' / name) == sha, name
        environment.INSTRUCTIONS = SHAPED_INSTRUCTIONS
        train_parent.Episode = ShapedEpisode
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        torch.set_num_threads(8)
        spec = read(ROOT / 'source/model.json')
        self.tokenizer = AutoTokenizer.from_pretrained(spec['model_id'], revision=spec['revision'])
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = 'left'
        base = AutoModelForCausalLM.from_pretrained(spec['model_id'], revision=spec['revision'],
            dtype=self.dtype, attn_implementation='sdpa', device_map={'': 0})
        base.config.use_cache = False
        checkpoint = self.output / 'checkpoint'
        previous = self.output / 'checkpoint.previous'
        if not checkpoint.exists() and previous.exists():
            previous.rename(checkpoint)
        if not checkpoint.exists():
            shutil.copytree(ROOT / 'initial-checkpoint', checkpoint)
        metadata = read(checkpoint / 'metadata.json')
        if (checkpoint / 'MANIFEST.json').exists():
            verify_manifest(checkpoint)
            assert metadata['precision'] == precision
            assert metadata['protocol_sha256'] == digest(ROOT / 'protocol.json')
        else:
            assert metadata['completed_groups'] == PROTOCOL['initial_completed_groups']
            assert metadata['adapter_sha256'] == PROTOCOL['initial_adapter_state']
            assert file_manifest(checkpoint) == read(ROOT / 'initial-checksums.json')
        self.model = PeftModel.from_pretrained(base, str(checkpoint / 'adapter'), is_trainable=True)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.model.enable_input_require_grads()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        assert all(p.dtype == torch.float32 for p in self.params)
        self.optimizer = torch.optim.AdamW(self.params, lr=self.args.learning_rate, weight_decay=0.)
        state = torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=False)
        self.optimizer.load_state_dict(state['optimizer'])
        assert all(value.dtype == torch.float32 for entry in self.optimizer.state.values()
                   for value in entry.values() if torch.is_tensor(value) and value.is_floating_point())
        self.completed_groups = state['completed_groups']
        self.actual_updates = metadata.get('optimizer_updates', PROTOCOL['start_updates'])
        assert self.completed_groups == metadata['completed_groups']
        assert state_hash(self.model) == metadata['adapter_sha256']
        self.scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16',
                                         init_scale=PROTOCOL['initial_fp16_scale'])
        if 'scaler' in state:
            self.scaler.load_state_dict(state['scaler'])
        self.behavior_version = self.completed_groups
        self.generation = GenerationConfig(do_sample=True, temperature=1., top_p=1., top_k=0,
            repetition_penalty=1., max_new_tokens=self.args.max_new_tokens, use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True, output_scores=True)
        config = dict(protocol=PROTOCOL, protocol_sha256=digest(ROOT / 'protocol.json'),
            precision=precision, initial_checkpoint_sha256=read(ROOT / 'initial-checksums.json'),
            model=spec, trainable_parameters=sum(p.numel() for p in self.params),
            trainable_and_optimizer_dtype='float32', autocast=precision == 'fp16',
            torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
            frozen_sources=read(ROOT / 'frozen-source-checksums.json'),
            implementation_sha256=digest(Path(__file__)))
        path = self.output / 'experiment.json'
        if path.exists():
            assert read(path) == config, 'Frozen experiment drift'
        else:
            save(path, config)
        save(self.output / 'restore-audit.json', dict(precision=precision, status='passed',
            completed_groups=self.completed_groups, optimizer_updates=self.actual_updates,
            adapter_state=state_hash(self.model), scaler=self.scaler.state_dict(),
            optimizer_steps=sorted({float(v['step']) for v in self.optimizer.state.values()})))
        self.publish()
        emit('restored', precision=precision, optimizer_updates=self.actual_updates,
             group=self.completed_groups, adapter_state=state_hash(self.model))

    def autocast(self):
        return torch.autocast('cuda', dtype=torch.float16) if self.precision == 'fp16' else contextlib.nullcontext()

    def check_time(self):
        timer = dict(x.split('=', 1) for x in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
        if int(timer['USEC']) / 1e6 - time.time() < 900:
            raise TimeoutError('Preserving checkpoints before the live instance shutdown deadline')

    def decision_batch(self, observations):
        with self.autocast():
            records = super().decision_batch(observations)
        for record in records:
            rendered = self.tokenizer.decode(record['input_ids'], skip_special_tokens=False)
            assert record['messages'][0]['content'] in rendered
            assert record['messages'][1]['content'] in rendered
        return records

    def publish(self):
        if PREFIX:
            aws('s3', 'sync', str(self.output), PREFIX + '/results/training/',
                '--exclude', 'checkpoint/*', '--exclude', 'checkpoint.previous/*',
                '--exclude', 'checkpoint.tmp/*', '--exclude', 'latest-checkpoint.tar')

    def checkpoint(self, completed):
        staging = self.output / 'checkpoint.tmp'
        current = self.output / 'checkpoint'
        previous = self.output / 'checkpoint.previous'
        if staging.exists():
            shutil.rmtree(staging)
        self.model.save_pretrained(staging / 'adapter')
        torch.save(dict(optimizer=self.optimizer.state_dict(), scaler=self.scaler.state_dict(),
                        completed_groups=completed), staging / 'optimizer.pt')
        save(staging / 'metadata.json', dict(completed_groups=completed,
            optimizer_updates=self.actual_updates, precision=self.precision,
            protocol_sha256=digest(ROOT / 'protocol.json'), adapter_sha256=state_hash(self.model)))
        save(staging / 'MANIFEST.json', file_manifest(staging))
        verify_manifest(staging)
        restored = torch.load(staging / 'optimizer.pt', map_location='cpu', weights_only=False)
        assert restored['scaler'] == self.scaler.state_dict()
        assert restored['completed_groups'] == completed
        del restored
        if previous.exists():
            shutil.rmtree(previous)
        if current.exists():
            current.rename(previous)
        staging.rename(current)
        self.completed_groups = completed
        # A single S3 object is the committed checkpoint; interrupted uploads
        # cannot expose a mixture of old weights and a new optimizer state.
        archive = self.output / 'latest-checkpoint.tar'
        with tarfile.open(archive, 'w') as tar:
            tar.add(current, arcname='checkpoint')
        if PREFIX:
            aws('s3', 'cp', str(archive), PREFIX + '/checkpoints/latest.tar')
            save(self.output / 'checkpoint-receipt.json', dict(sha256=digest(archive),
                optimizer_updates=self.actual_updates, completed_groups=completed,
                s3_uri=PREFIX + '/checkpoints/latest.tar'))
        self.publish()

    def train_group(self, index):
        self.check_time()
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        self.behavior_version = index
        row = self.rows[index % 5]
        results, episodes = self.episode_batch(row, self.args.seed + 100000 + index * 100,
            [self.output / 'train' / f'group-{index:03d}' / f'sample-{i:02d}'
             for i in range(self.args.group_size)])
        rollout_seconds = time.monotonic() - started
        rewards = [r['reward'] for r in results]
        adv = advantages(rewards)
        self.optimizer.zero_grad(set_to_none=True)
        before = state_hash(self.model)
        mixed = len(set(rewards)) > 1
        loss_values = []; errors = []; backoffs = []; norm = 0.; delta = 0.
        if mixed:
            self.model.train()
            for attempt in range(PROTOCOL['max_scaler_backoffs'] + 1):
                self.optimizer.zero_grad(set_to_none=True)
                loss_values = []; errors = []
                scale_before = self.scaler.get_scale()
                for advantage, records in zip(adv, episodes):
                    for record in records:
                        self.check_time()
                        with self.autocast():
                            logps = token_logps(self.model, record['input_ids'], record['output_ids'])
                        old = torch.tensor(record['sampling_logps'], device=self.model.device)
                        error = (logps.detach() - old).abs()
                        diagnostic = dict(mean=float(error.mean()), max=float(error.max()),
                            finite=bool(torch.isfinite(error).all()), precision=self.precision)
                        errors.append(diagnostic)
                        if not diagnostic['finite'] or diagnostic['mean'] > PROTOCOL['max_mean_logprob_error'] or diagnostic['max'] > PROTOCOL['max_token_logprob_error']:
                            save(self.output / 'rejected-replay.json', dict(group=index, diagnostic=diagnostic,
                                turn=record['turn'], lane=record['sampling_lane'], precision=self.precision))
                            raise RuntimeError('Strict sampling/replay likelihood guard failed; no precision fallback')
                        loss = surrogate(logps, old, advantage, self.args.group_size * 256)
                        assert bool(torch.isfinite(loss)), 'Nonfinite loss'
                        self.scaler.scale(loss).backward()
                        loss_values.append(float(loss.detach()))
                        del logps, old, error, loss
                self.scaler.unscale_(self.optimizer)
                finite = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in self.params)
                if not finite:
                    assert self.precision == 'fp16', 'Nonfinite FP32 gradients'
                    if attempt >= PROTOCOL['max_scaler_backoffs']:
                        raise RuntimeError('FP16 remained nonfinite after bounded scaler backoffs')
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    assert state_hash(self.model) == before, 'Overflow changed weights'
                    backoffs.append(dict(attempt=attempt, before=scale_before, after=self.scaler.get_scale()))
                    emit('scaler_backoff', group=index, precision=self.precision, **backoffs[-1])
                    continue
                norm = float(torch.nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True))
                assert norm > 0, 'Mixed reward group has zero gradient'
                old_params = [p.detach().clone() for p in self.params]
                self.scaler.step(self.optimizer)
                self.scaler.update()
                delta = math.sqrt(sum(float((p.detach() - old).square().sum()) for p, old in zip(self.params, old_params)))
                del old_params
                assert delta > 0 and all(bool(torch.isfinite(p).all()) for p in self.params)
                self.actual_updates += 1
                break
            else:
                raise RuntimeError('FP16 remained nonfinite after bounded scaler backoffs')
        after = state_hash(self.model)
        assert (after != before) == mixed
        metric = dict(group=index, target=row['target'], precision=self.precision, rewards=rewards,
            advantages=adv, mixed=mixed, optimizer_step=mixed, optimizer_updates=self.actual_updates,
            gradient_norm=norm, parameter_delta_l2=delta, adapter_before=before, adapter_after=after,
            loss=sum(loss_values), likelihood_discrepancy=errors, scaler_backoffs=backoffs,
            scaler=self.scaler.state_dict(), rollout_seconds=rollout_seconds,
            total_seconds=time.monotonic() - started,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(),
            completion_tokens=sum(len(t['output_ids']) for ep in episodes for t in ep),
            decisions=sum(map(len, episodes)))
        save(self.output / 'train' / f'group-{index:03d}' / 'metrics.json', metric)
        self.checkpoint(index + 1)
        save(ROOT / 'results/progress.json', dict(phase='training', precision=self.precision,
            optimizer_updates=self.actual_updates, target_updates=200, completed_groups=self.completed_groups,
            last_group=index, last_gradient_norm=norm, last_delta_l2=delta,
            last_scaler_backoffs=len(backoffs), time=time.time()))
        if PREFIX:
            aws('s3', 'cp', str(ROOT / 'results/progress.json'), PREFIX + '/results/progress.json')
        emit('group', **{k: v for k, v in metric.items() if k != 'likelihood_discrepancy'})


class EvaluationPolicy(Policy):
    def context(self, adapter):
        if adapter in ('off', 'original'):
            return super().context(adapter)
        assert adapter in ('fp16-200', 'fp32-200')
        if adapter not in self.loaded:
            self.model.load_adapter(str(ROOT / 'results/training/final-adapter'),
                                    adapter_name=adapter, is_trainable=False)
            self.loaded.add(adapter)
        self.model.set_adapter(adapter)
        self.model.eval()
        return contextlib.nullcontext()


def evaluate(precision):
    environment.INSTRUCTIONS = ORIGINAL_INSTRUCTIONS
    train_parent.Episode = environment.Episode
    policy = EvaluationPolicy(ROOT)
    save(ROOT / 'results/evaluation-probe.json', policy.probe(ROOT / 'results/evaluation-probe'))
    request = read(ROOT / 'evaluation-request.json')
    outputs = []
    adapter = precision + '-200'
    for offset in range(0, len(request['items']), 8):
        items = request['items'][offset:offset + 8]
        folder = ROOT / 'results/evaluation' / f'batch-{offset:03d}'
        if all((folder / f'lane-{i:02d}/result.json').exists() for i in range(len(items))):
            for i, item in enumerate(items):
                lane = folder / f'lane-{i:02d}'
                result = read(lane / 'result.json')
                records = [read(p) for p in sorted(lane.glob('turn-*.json'))]
                assert result['item'] == item and result['adapter'] == adapter
                replay(item, result, records, 'shaped')
                outputs.append(dict(result=result, trace=[dict(observation=t['observation'],
                    response=t['text'], action=t.get('action'), error=t.get('error')) for t in records]))
        else:
            if folder.exists():
                folder.rename(folder.with_name(folder.name + '-interrupted-' + str(time.time_ns())))
            batch = dict(op='rollout', items=items, adapter=adapter, contract='shaped', strategy=request['strategy'])
            outputs.extend(policy.rollouts(batch, folder)['outputs'])
        save(ROOT / 'results/progress.json', dict(phase='evaluation', precision=precision,
            optimizer_updates=200, evaluation_episodes=len(outputs), total_episodes=50,
            hits=sum(o['result']['success'] for o in outputs), time=time.time()))
        if PREFIX:
            aws('s3', 'sync', str(ROOT / 'results/evaluation'), PREFIX + '/results/evaluation/')
            aws('s3', 'cp', str(ROOT / 'results/progress.json'), PREFIX + '/results/progress.json')
    assert len(outputs) == 50 and [o['result']['item'] for o in outputs] == request['items']
    summary = dict(precision=precision, target_updates=200, evaluation_precision='bf16',
                   training=read(ROOT / 'results/training-summary.json'), outputs=outputs)
    save(ROOT / 'results/evaluation-summary.json', summary)
    save(ROOT / 'results/complete.json', dict(status='complete', precision=precision,
         optimizer_updates=200, episodes=50, hits=sum(o['result']['success'] for o in outputs)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--precision', choices=['fp16', 'fp32'], required=True)
    args = parser.parse_args()
    runner = None
    started = time.monotonic()
    try:
        runner = PairedRunner(args.precision)
        for index in range(runner.completed_groups, PROTOCOL['initial_completed_groups'] + PROTOCOL['max_additional_groups']):
            if runner.actual_updates >= PROTOCOL['target_updates']:
                break
            runner.train_group(index)
        assert runner.actual_updates == 200, 'Reached the rollout group cap before 200 updates'
        runner.model.save_pretrained(ROOT / 'results/training/final-adapter')
        save(ROOT / 'results/training-summary.json', dict(status='complete', precision=args.precision,
            start_updates=100, optimizer_updates=runner.actual_updates,
            additional_optimizer_updates=runner.actual_updates - 100,
            completed_groups=runner.completed_groups, initial_state=PROTOCOL['initial_adapter_state'],
            final_state=state_hash(runner.model),
            training_wall_seconds=time.monotonic() - started,
            adapter_file_sha256=digest(ROOT / 'results/training/final-adapter/adapter_model.safetensors')))
        runner.publish()
        del runner
        runner = None
        gc.collect()
        torch.cuda.empty_cache()
        evaluate(args.precision)
    except BaseException as exc:
        save(ROOT / 'results/interruption.json', dict(type=type(exc).__name__, message=str(exc),
             precision=args.precision, time=time.time(),
             optimizer_updates=None if runner is None else runner.actual_updates))
        raise


if __name__ == '__main__':
    main()
