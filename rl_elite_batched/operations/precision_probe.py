"""Compare cached sampling and full teacher forcing at BF16 and FP32."""
import argparse
import copy
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, '/opt/medchem-elite-batched/rl_elite_batched')
import torch
from transformers import LogitsProcessor
from train import Runner, token_logps, state_hash

torch.set_num_threads(min(8, os.cpu_count() or 1))
root=Path('results')
args=json.loads((root/'experiment.json').read_text())['args'];args['output']=Path(args['output'])
runner=Runner(argparse.Namespace(**args));runner.model.eval()
audit=json.loads((root/'likelihood-interruption-audit.json').read_text())
assert state_hash(runner.model)==audit['checkpoint']['adapter_sha256']
worst=audit['worst_record'];record=json.loads(Path(worst['path']).read_text())
paths=sorted((root/'train/group-011').glob('sample-*/'+Path(worst['path']).name))
peers=[json.loads(p.read_text()) for p in paths]
lane=paths.index(Path(worst['path']))
assert len(peers)==record['generation_batch_size']
prompts=[x['input_ids'] for x in peers]
runner.tokenizer.padding_side='left'
inputs=runner.tokenizer.pad({'input_ids':prompts},padding=True,return_tensors='pt').to(runner.model.device)
width=inputs['input_ids'].shape[1]
assert all(width-len(p)==r['left_padding_tokens'] for p,r in zip(prompts,peers))

class ForceOriginalTokens(LogitsProcessor):
    def __init__(self): self.values=[]
    def __call__(self,input_ids,scores):
        step=input_ids.shape[1]-width
        chosen=[x['output_ids'][step] if step<len(x['output_ids']) else runner.tokenizer.pad_token_id for x in peers]
        self.values.append(float(torch.log_softmax(scores[lane].float(),dim=-1)[chosen[lane]]))
        result=torch.full_like(scores,float('-inf'))
        result[torch.arange(len(chosen),device=scores.device),torch.tensor(chosen,device=scores.device)]=0
        return result

def cached():
    processor=ForceOriginalTokens();config=copy.deepcopy(runner.generation)
    config.max_new_tokens=worst['max_token_index']+1
    with torch.no_grad():
        result=runner.model.generate(**inputs,generation_config=config,logits_processor=[processor])
    actual=result.sequences[lane,width:].tolist()
    assert actual==record['output_ids'][:len(actual)]
    value=processor.values[-1]
    del result
    return value

bf16_cached=cached()
print(json.dumps(dict(event='cached_bf16',stored=worst['old_logp'],replayed=bf16_cached)),flush=True)
runner.model.float()
fp32=[]
for name in audit['failed_turns']:
    r=json.loads(Path(name).read_text())
    with torch.no_grad():
        values=token_logps(runner.model,r['input_ids'],r['output_ids'])
        old=torch.tensor(r['sampling_logps'],device=values.device);err=(values-old).abs()
        item=dict(path=name,mean=float(err.mean()),maximum=float(err.max()),
                  over_one=int((err>1).sum()))
        if name==worst['path']: item['worst_token_logp']=float(values[worst['max_token_index']])
    fp32.append(item);print(json.dumps(item),flush=True)
    del values,old,err
fp32_cached=cached()
out=dict(stored_bf16_sampled_logp=worst['old_logp'],bf16_cached_replay=bf16_cached,
         bf16_full_teacher_logp=worst['new_logp'],fp32_full_turns=fp32,
         fp32_cached_replay=fp32_cached,adapter_unchanged=state_hash(runner.model)==audit['checkpoint']['adapter_sha256'])
assert out['adapter_unchanged']
(root/'precision-probe.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out),flush=True)
