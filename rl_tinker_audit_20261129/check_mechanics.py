"""Check the frozen loss on real records, without training or altering the run."""
import json, math, statistics, sys
from pathlib import Path
import torch

OUT = Path(__file__).resolve().parent
RUN = OUT.parent / 'rl_tinker_fixed10pct_20261128'
sys.path.insert(0, str(RUN / 'source'))
import run

torch.set_num_threads(2)
read = lambda p: json.loads(p.read_text())
g = next(x for x in read(RUN / 'progress.json')['group_records'] if '037' in x)
meta = read(RUN / g)
data, lps, expected, descriptions = [], [], [], []
for lane, advantage in enumerate(meta['advantages']):
    for path in sorted((RUN / f'results/train/group-037/sample-{lane:02d}').glob('turn-*.json')):
        r = read(path); p, c = r['input_ids'], r['output_ids']
        datum = run.make_datum(r, advantage)
        assert datum.model_input.to_ints() == (p+c)[:-1]
        assert datum.loss_fn_inputs['target_tokens'].to_torch().tolist() == (p+c)[1:]
        mask = datum.loss_fn_inputs['weights'].to_torch().bool()
        assert not mask[:len(p)-1].any() and mask[len(p)-1:].all()
        assert int(mask.sum()) == len(c)
        lp = datum.loss_fn_inputs['logprobs'].to_torch().detach().clone().requires_grad_()
        exp = torch.zeros_like(lp); exp[mask] = -advantage / run.CONFIG['loss_divisor']
        data.append(datum); lps.append(lp); expected.append(exp)
        descriptions.append(dict(path=str(path.relative_to(RUN)), advantage=advantage, prompt_tokens=len(p), output_tokens=len(c)))
loss, metrics = run.loss_callback(OUT/'actual_batch_likelihood_audit.json')(data,lps)
loss.backward()
errors = [float((lp.grad-e).abs().max()) for lp,e in zip(lps,expected)]
assert max(errors) < 1e-9
# The Tinker SDK sends -dL/dlogp as CE weights; positive advantage thus increases logp.
summary = dict(group=37, updates=138, records=len(data), tokens=metrics['trained_tokens'],
    prompt_gradients_zero=True, all_completion_tokens_covered=True, next_token_alignment_correct=True,
    max_gradient_error=max(errors), elite_lane_advantage=meta['advantages'][3], metrics=metrics,
    sdk_backward_convention='weights = -logprob_grad; weighted cross-entropy loss = -sum(weights * logprob)',
    records_checked=descriptions)
(OUT/'mechanics.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='records_checked'},indent=2))
