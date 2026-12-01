"""Read-only likelihood audit of the interrupted group, using its exact checkpoint."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, '/opt/medchem-elite-batched/rl_elite_batched')
import torch
from train import Runner, token_logps, state_hash

torch.set_num_threads(min(8, os.cpu_count() or 1))
root = Path('results')
args = json.loads((root/'experiment.json').read_text())['args']
args['output'] = Path(args['output'])
runner = Runner(argparse.Namespace(**args))
metadata = json.loads((root/'checkpoint/metadata.json').read_text())
assert runner.completed_groups == 11
assert state_hash(runner.model) == metadata['adapter_sha256']
runner.model.train()
summaries = []
worst = None
for path in sorted((root/'train/group-011').glob('sample-*/turn-*.json')):
    record = json.loads(path.read_text())
    assert record['behavior_version'] == 11
    logps = token_logps(runner.model, record['input_ids'], record['output_ids'])
    old = torch.tensor(record['sampling_logps'], device=logps.device)
    error = (logps.detach()-old).abs()
    maximum, index = error.max(dim=0)
    quantiles = torch.quantile(error.float(), torch.tensor([.5, .95, .99, .999], device=error.device)).cpu().tolist()
    item = dict(path=str(path), input_tokens=len(record['input_ids']), output_tokens=len(record['output_ids']),
                mean=float(error.mean()), maximum=float(maximum), quantiles=quantiles,
                over_point_two=int((error>.2).sum()), over_point_five=int((error>.5).sum()),
                over_one=int((error>1).sum()), max_token_index=int(index),
                max_token_id=record['output_ids'][int(index)],
                old_logp=float(old[index]), new_logp=float(logps[index].detach()))
    summaries.append(item)
    print(json.dumps(item), flush=True)
    if worst is None or item['maximum'] > worst['maximum']:
        worst = item
    del logps, old, error, maximum, index

record = json.loads(Path(worst['path']).read_text())
index = worst['max_token_index']
prefix = record['output_ids'][:index+1]
runner.model.eval()
with torch.no_grad():
    prefix_logp = float(token_logps(runner.model, record['input_ids'], prefix)[-1])
    full_eval_logp = float(token_logps(runner.model, record['input_ids'], record['output_ids'])[index])
summary = dict(status='diagnosed', checkpoint=metadata, records=summaries,
               total_generated_tokens=sum(x['output_tokens'] for x in summaries),
               tokens_over_one=sum(x['over_one'] for x in summaries),
               failed_turns=[x['path'] for x in summaries if x['mean']>.05 or x['maximum']>1],
               worst_record=worst, prefix_eval_logp=prefix_logp, full_eval_logp=full_eval_logp,
               weights_unchanged=state_hash(runner.model)==metadata['adapter_sha256'])
assert summary['weights_unchanged']
(root/'likelihood-interruption-audit.json').write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='records'}), flush=True)
