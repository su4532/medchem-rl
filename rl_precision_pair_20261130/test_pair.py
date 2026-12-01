"""Tiny CUDA tests of scaler overflow, checkpoint resume, and strict rejection."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from peft import LoraConfig, get_peft_model
import train_pair as task


def attach_episodes(runner):
    def episodes(row, seed, folders):
        results = []; traces = []
        runner.model.eval()
        for lane in range(8):
            turns = []
            for turn in range(2):
                prompt = [1, 3, 4 + turn]
                completion = [8 + lane, 20 + turn, 2]
                with torch.no_grad(), runner.autocast():
                    old = task.token_logps(runner.model, prompt, completion).tolist()
                turns.append(dict(input_ids=prompt, output_ids=completion,
                    sampling_logps=old, turn=turn, sampling_lane=lane))
            results.append(dict(reward=float(lane % 3)))
            traces.append(turns)
        return results, traces
    runner.episode_batch = episodes


def make_runner(directory, precision):
    torch.manual_seed(17)
    dtype = torch.float16 if precision == 'fp16' else torch.float32
    base = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        attention_dropout=0., pad_token_id=0, eos_token_id=2)).to(device='cuda', dtype=dtype)
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.,
                          target_modules='all-linear', task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    runner = task.PairedRunner.__new__(task.PairedRunner)
    runner.output = directory
    runner.output.mkdir(parents=True)
    runner.precision = precision; runner.dtype = dtype; runner.model = model
    runner.params = [p for p in model.parameters() if p.requires_grad]
    for p in runner.params:
        p.data = p.data.float()
    runner.optimizer = torch.optim.AdamW(runner.params, lr=1e-5, weight_decay=0.)
    runner.scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16', init_scale=128.)
    runner.args = SimpleNamespace(seed=20261126, group_size=8)
    runner.actual_updates = 100; runner.completed_groups = 136
    runner.rows = [dict(target='fixture')] * 5
    runner.check_time = lambda: None
    attach_episodes(runner)
    return runner


def main():
    original_root = task.ROOT
    task.PREFIX = ''
    torch.backends.cuda.matmul.allow_tf32 = False
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        task.ROOT = root
        (root / 'protocol.json').write_text((original_root / 'protocol.json').read_text())
        for precision in ('fp16', 'fp32'):
            runner = make_runner(root / precision, precision)
            calls = [0]
            def overflow_once(gradient):
                calls[0] += 1
                return torch.full_like(gradient, torch.inf) if calls[0] == 1 else gradient
            hook = runner.params[0].register_hook(overflow_once) if precision == 'fp16' else None
            runner.train_group(136)
            if hook is not None:
                hook.remove()
            metric = task.read(runner.output / 'train/group-136/metrics.json')
            assert runner.actual_updates == 101
            assert len(metric['scaler_backoffs']) == (1 if precision == 'fp16' else 0)
            task.verify_manifest(runner.output / 'checkpoint')
            state = torch.load(runner.output / 'checkpoint/optimizer.pt', map_location='cpu', weights_only=False)
            restored = make_runner(root / (precision + '-restored'), precision)
            restored.model.load_state_dict(runner.model.state_dict())
            restored.optimizer.load_state_dict(state['optimizer'])
            restored.scaler.load_state_dict(state['scaler'])
            restored.actual_updates = 101; restored.completed_groups = 137
            assert restored.scaler.state_dict() == runner.scaler.state_dict()
            runner.train_group(137)
            restored.train_group(137)
            assert task.state_hash(runner.model) == task.state_hash(restored.model), 'Resume changed next update'
            good = restored.episode_batch
            def bad(*args):
                results, traces = good(*args)
                traces[0][0]['sampling_logps'] = [x - 2 for x in traces[0][0]['sampling_logps']]
                return results, traces
            restored.episode_batch = bad
            before = task.state_hash(restored.model)
            try:
                restored.train_group(138)
            except RuntimeError as exc:
                assert 'likelihood guard' in str(exc)
            else:
                raise AssertionError('Corrupted sampling likelihood accepted')
            assert task.state_hash(restored.model) == before and restored.actual_updates == 102
            del restored, runner
            torch.cuda.empty_cache()
    print(json.dumps(dict(status='passed', checks=['FP16 overflow skips weights and backs off scale',
        'FP16 and FP32 checkpoint resume preserve the next optimizer update',
        'strict replay rejection preserves adapter and optimizer-update count'])), flush=True)


if __name__ == '__main__':
    main()
