"""Isolated precision comparison; frozen environment and trainer are imported unchanged."""
import argparse
import contextlib
import gc
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'source'))
from train_parent import Runner, token_logps, surrogate, advantages, state_hash
from environment import save, digest
import environment
import train_parent
from shaped_train import ShapedEpisode
from common import SHAPED_INSTRUCTIONS


def emit(event, **values):
    row = dict(event=event, **values)
    print(json.dumps(row), flush=True)
    with (ROOT / 'results/events.jsonl').open('a') as handle:
        handle.write(json.dumps(row) + '\n')


def discrepancy(first, second):
    error = (torch.tensor(first) - torch.tensor(second)).abs()
    finite = bool(torch.isfinite(error).all())
    return dict(mean=float(error.mean()) if finite else None,
                max=float(error.max()) if finite else None,
                finite=finite, tokens=error.numel(),
                passes=finite and float(error.mean()) <= .05 and float(error.max()) <= 1.)


class ForcedTokens(LogitsProcessor):
    """Measure cached likelihoods of fixed responses without changing their prefixes."""
    def __init__(self, records, eos):
        self.records, self.eos = records, eos
        self.step, self.values = 0, []

    def __call__(self, ids, scores):
        target = torch.tensor([r['output_ids'][self.step]
                               if self.step < len(r['output_ids']) else self.eos
                               for r in self.records], device=scores.device)
        self.values.append(scores.float().log_softmax(-1).gather(1, target[:, None]).squeeze(1).detach())
        self.step += 1
        return torch.full_like(scores, -torch.inf).scatter_(1, target[:, None], 0.)


class PrecisionRunner(Runner):
    def __init__(self, precision):
        environment.INSTRUCTIONS = SHAPED_INSTRUCTIONS
        train_parent.Episode = ShapedEpisode
        self.precision = precision
        self.dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16,
                      'fp32': torch.float32}[precision]
        self.output = ROOT / 'results' / precision
        self.output.mkdir(parents=True, exist_ok=True)
        self.args = SimpleNamespace(seed=20261126, group_size=8, max_new_tokens=4096,
                                    max_sequence_tokens=32768)
        self.deadline = time.monotonic() + 7200
        self.panel = json.loads((ROOT / 'source/panel/manifest.json').read_text())
        self.rows = self.panel['environments']
        self.data = {}
        for row in self.rows:
            path = ROOT / 'source/panel' / row['file']
            assert digest(path) == row['sha256']
            self.data[row['environment_id']] = json.loads(path.read_text())
        spec = json.loads((ROOT / 'source/model.json').read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(spec['model_id'], revision=spec['revision'])
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = 'left'
        base = AutoModelForCausalLM.from_pretrained(**dict(
            pretrained_model_name_or_path=spec['model_id'], revision=spec['revision'],
            dtype=self.dtype, attn_implementation='sdpa', device_map={'': 0}))
        base.config.use_cache = False
        self.model = PeftModel.from_pretrained(base, str(ROOT / 'checkpoint/adapter'), is_trainable=True)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.model.enable_input_require_grads()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        assert all(p.dtype == torch.float32 for p in self.params)
        self.optimizer = torch.optim.AdamW(self.params, lr=1e-5, weight_decay=0.)
        saved = torch.load(ROOT / 'checkpoint/optimizer.pt', map_location='cpu', weights_only=False)
        self.optimizer.load_state_dict(saved['optimizer'])
        self.completed_groups = saved['completed_groups']
        metadata = json.loads((ROOT / 'checkpoint/metadata.json').read_text())
        assert self.completed_groups == 29 == metadata['completed_groups']
        assert state_hash(self.model) == metadata['adapter_sha256']
        self.behavior_version = self.completed_groups
        self.generation = GenerationConfig(
            do_sample=True, temperature=1., top_p=1., top_k=0, repetition_penalty=1.,
            max_new_tokens=4096, use_cache=True, pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id, return_dict_in_generate=True, output_scores=True)
        self.scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16', init_scale=128.)
        save(self.output / 'config.json', dict(
            precision=precision, model=spec, initial_adapter=state_hash(self.model),
            master_and_optimizer_dtype='float32', autocast=precision != 'fp32',
            scaler=self.scaler.state_dict(), tf32=False, thresholds=dict(mean=.05, max=1.),
            torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
            args=vars(self.args), purpose='Numerical validation, not a policy-quality comparison'))

    def autocast(self):
        return torch.autocast('cuda', dtype=self.dtype) if self.precision != 'fp32' else contextlib.nullcontext()

    def decision_batch(self, observations):
        with self.autocast():
            return super().decision_batch(observations)

    def replay(self):
        paths = sorted((ROOT / 'saved-group').glob('sample-*/turn-*.json'))
        for path in paths:
            record = json.loads(path.read_text())
            ids = self.tokenizer.apply_chat_template(record['messages'], tokenize=True,
                    add_generation_prompt=True, enable_thinking=True)
            if not isinstance(ids, list):
                ids = ids['input_ids']
            assert ids == record['input_ids']
            assert [m['role'] for m in record['messages']] == ['system', 'user']
            assert json.loads(record['messages'][1]['content']) == record['observation']
        records = [json.loads((ROOT / f'saved-group/sample-{i:02d}/turn-005.json').read_text()) for i in range(8)]
        self.model.eval()
        # Warm up both numerical paths before timing.
        with torch.no_grad(), self.autocast():
            token_logps(self.model, records[0]['input_ids'], records[0]['output_ids'][:8])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        inputs = self.tokenizer.pad({'input_ids': [r['input_ids'] for r in records]},
                                   padding=True, return_tensors='pt').to(self.model.device)
        replay = ForcedTokens(records, self.tokenizer.eos_token_id)
        config = GenerationConfig(do_sample=False, max_new_tokens=max(len(r['output_ids']) for r in records),
                  use_cache=True, pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id)
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.no_grad(), self.autocast():
            output = self.model.generate(**inputs, generation_config=config, logits_processor=[replay])
        torch.cuda.synchronize()
        cached_seconds = time.monotonic() - started
        for record, actual in zip(records, output[:, inputs['input_ids'].shape[1]:].tolist()):
            assert actual[:len(record['output_ids'])] == record['output_ids']
        cached_values = [v[:len(r['output_ids'])] for r, v in zip(records, torch.stack(replay.values, 1).cpu().tolist())]
        torch.cuda.synchronize()
        started = time.monotonic()
        full_values = []
        with torch.no_grad(), self.autocast():
            for record in records:
                full_values.append(token_logps(self.model, record['input_ids'], record['output_ids']).tolist())
        torch.cuda.synchronize()
        teacher_seconds = time.monotonic() - started
        stats = [discrepancy(full, cached) for full, cached in zip(full_values, cached_values)]
        summary = dict(precision=self.precision, prompt_records_verified=len(paths), lanes=stats,
                       all_pass=all(x['passes'] for x in stats),
                       cached_seconds=cached_seconds, teacher_seconds=teacher_seconds,
                       tokens=sum(len(r['output_ids']) for r in records),
                       peak_cuda_bytes=torch.cuda.max_memory_allocated())
        save(self.output / 'replay-values.json', dict(cached=cached_values, teacher=full_values))
        save(self.output / 'replay.json', summary)
        emit('replay_complete', **summary)
        return summary

    def fresh_update(self):
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        # The same target, seed, checkpoint and algorithm are used for both precisions.
        results, episodes = self.episode_batch(self.rows[29 % 5], 20364026,
                    [self.output / 'fresh' / f'sample-{i:02d}' for i in range(8)])
        rollout_seconds = time.monotonic() - started
        rewards = [r['reward'] for r in results]
        adv = advantages(rewards)
        metric = dict(precision=self.precision, rewards=rewards, advantages=adv,
                      rollout_seconds=rollout_seconds, optimizer_step=False,
                      completion_tokens=sum(len(r['output_ids']) for ep in episodes for r in ep),
                      decisions=sum(map(len, episodes)), adapter_before=state_hash(self.model))
        if len(set(rewards)) == 1:
            metric['status'] = 'inconclusive_identical_rewards'
            save(self.output / 'update.json', metric)
            return metric
        self.model.train()
        update_start = time.monotonic()
        for attempt in range(8):
            self.optimizer.zero_grad(set_to_none=True)
            errors, losses = [], []
            scale_before = self.scaler.get_scale()
            for advantage, records in zip(adv, episodes):
                for record in records:
                    with self.autocast():
                        logps = token_logps(self.model, record['input_ids'], record['output_ids'])
                    old = torch.tensor(record['sampling_logps'], device=self.model.device)
                    diagnostic = discrepancy(logps.detach().tolist(), record['sampling_logps'])
                    errors.append(diagnostic)
                    if not diagnostic['passes']:
                        self.optimizer.zero_grad(set_to_none=True)
                        metric.update(status='rejected_likelihood_mismatch', discrepancy=errors,
                                      adapter_after=state_hash(self.model))
                        assert metric['adapter_before'] == metric['adapter_after']
                        save(self.output / 'update.json', metric)
                        emit('update_rejected', **metric)
                        return metric
                    loss = surrogate(logps, old, advantage, 8 * 256)
                    assert torch.isfinite(loss), 'Nonfinite loss'
                    self.scaler.scale(loss).backward()
                    losses.append(float(loss.detach()))
            self.scaler.unscale_(self.optimizer)
            finite = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in self.params)
            if not finite:
                assert self.precision == 'fp16', 'Nonfinite BF16/FP32 gradients'
                self.scaler.step(self.optimizer)
                self.scaler.update()
                assert state_hash(self.model) == metric['adapter_before'], 'Overflow changed weights'
                emit('scaler_backoff', precision=self.precision, attempt=attempt,
                     scale_before=scale_before, scale_after=self.scaler.get_scale())
                continue
            norm = float(torch.nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True))
            assert norm > 0
            old_params = [p.detach().clone() for p in self.params]
            self.scaler.step(self.optimizer)
            self.scaler.update()
            delta = math.sqrt(sum(float((p.detach()-old).square().sum()) for p, old in zip(self.params, old_params)))
            assert delta > 0 and all(bool(torch.isfinite(p).all()) for p in self.params)
            metric.update(status='passed', optimizer_step=True, loss=sum(losses),
                          gradient_norm=norm, parameter_delta_l2=delta, finite_gradients=True,
                          scaler_backoffs=attempt, scaler_before=scale_before,
                          scaler_after=self.scaler.get_scale(), discrepancy=errors,
                          adapter_after=state_hash(self.model), update_seconds=time.monotonic()-update_start,
                          peak_cuda_bytes=torch.cuda.max_memory_allocated())
            checkpoint = self.output / 'updated-checkpoint'
            self.model.save_pretrained(checkpoint / 'adapter')
            torch.save(dict(optimizer=self.optimizer.state_dict(), scaler=self.scaler.state_dict()),
                       checkpoint / 'optimizer-and-scaler.pt')
            save(checkpoint / 'metadata.json', dict(precision=self.precision,
                 adapter_sha256=metric['adapter_after'], isolated_validation_update=True))
            restored = torch.load(checkpoint / 'optimizer-and-scaler.pt', map_location='cpu', weights_only=False)
            assert restored['scaler'] == self.scaler.state_dict()
            save(self.output / 'update.json', metric)
            emit('update_complete', **{k:v for k,v in metric.items() if k != 'discrepancy'})
            return metric
        raise RuntimeError('FP16 gradients did not become finite after eight scaler backoffs')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--precision', choices=['bf16', 'fp16', 'fp32'], required=True)
    parser.add_argument('--fresh', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    runner = PrecisionRunner(args.precision)
    runner.replay()
    if args.fresh:
        runner.fresh_update()


if __name__ == '__main__':
    main()
