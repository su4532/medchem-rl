"""Replay the saved failure without updating weights; compare numerical paths."""
import gc
import json
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor
from peft import PeftModel

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from train_parent import token_logps, fp32_base, state_hash


def emit(kind, **kw):
    row=dict(event=kind,**kw)
    print(json.dumps(row),flush=True)
    with (ROOT/'results/diagnosis.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')


def stats(a,b):
    err=(torch.tensor(a)-torch.tensor(b)).abs()
    return dict(mean=err.mean().item(),max=err.max().item(),argmax=err.argmax().item(),
                over_1=int((err>1).sum()),tokens=len(err))


class Replay(LogitsProcessor):
    def __init__(self, records,eos):self.records=records;self.eos=eos;self.step=0;self.values=[]
    def __call__(self,ids,scores):
        targets=torch.tensor([r['output_ids'][self.step] if self.step<len(r['output_ids']) else self.eos
                              for r in self.records],device=scores.device)
        self.values.append(scores.float().log_softmax(-1).gather(1,targets[:,None]).squeeze(1).detach())
        self.step+=1
        return torch.full_like(scores,-torch.inf).scatter_(1,targets[:,None],0.)


def cached(model,tokenizer,records):
    inputs=tokenizer.pad({'input_ids':[r['input_ids'] for r in records]},padding=True,return_tensors='pt').to(model.device)
    replay=Replay(records,tokenizer.eos_token_id)
    config=GenerationConfig(do_sample=False,max_new_tokens=max(len(r['output_ids']) for r in records),
        use_cache=True,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
    start=time.monotonic()
    with torch.no_grad():
        output=model.generate(**inputs,generation_config=config,logits_processor=[replay])
    for r,actual in zip(records,output[:,inputs['input_ids'].shape[1]:].tolist()):
        assert actual[:len(r['output_ids'])]==r['output_ids']
    values=torch.stack(replay.values,1).cpu().tolist()
    emit('cached_replay',dtype=str(model.get_input_embeddings().weight.dtype),seconds=time.monotonic()-start)
    return [v[:len(r['output_ids'])] for r,v in zip(records,values)]


def main():
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    spec=json.loads((ROOT/'source/model.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(spec['model_id'],revision=spec['revision'])
    tokenizer.pad_token_id=tokenizer.eos_token_id;tokenizer.padding_side='left'
    all_records=[json.loads(p.read_text()) for p in sorted((ROOT/'diagnosis/group-029').glob('sample-*/turn-*.json'))]
    for r in all_records:
        p=tokenizer.apply_chat_template(r['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=True)
        if not isinstance(p,list):p=p['input_ids']
        assert p==r['input_ids'],'Prompt reconstruction differs'
        assert [m['role'] for m in r['messages']]==['system','user']
        assert json.loads(r['messages'][1]['content'])==r['observation']
    emit('prompt_replay',passed=True,records=len(all_records),context_reset_preserved=True)
    records=[json.loads((ROOT/f'diagnosis/group-029/sample-{i:02d}/turn-005.json').read_text()) for i in range(8)]
    base=AutoModelForCausalLM.from_pretrained(spec['model_id'],revision=spec['revision'],
        dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':0})
    model=PeftModel.from_pretrained(base,str(ROOT/'training/checkpoint/adapter'),is_trainable=True)
    model.eval()
    initial=state_hash(model)
    assert initial==json.loads((ROOT/'training/checkpoint/metadata.json').read_text())['adapter_sha256']
    with torch.no_grad():
        values=token_logps(model,records[7]['input_ids'],records[7]['output_ids']).tolist()
    emit('original_bf16_teacher_vs_sample',**stats(values,records[7]['sampling_logps']))
    old_replay=cached(model,tokenizer,records)
    emit('original_bf16_cached_vs_sample',lanes=[stats(v,r['sampling_logps']) for v,r in zip(old_replay,records)])
    del old_replay;gc.collect();torch.cuda.empty_cache()
    with fp32_base(model):
        new_replay=cached(model,tokenizer,records)
        diagnostics=[]
        with torch.no_grad():
            for r,v in zip(records,new_replay):
                full=token_logps(model,r['input_ids'],r['output_ids']).tolist()
                diagnostics.append(stats(full,v))
        emit('fp32_both_paths',lanes=diagnostics,peak_cuda_bytes=torch.cuda.max_memory_allocated())
        assert all(x['mean']<=.05 and x['max']<=1 for x in diagnostics),diagnostics
    assert state_hash(model)==initial
    emit('complete',status='passed',adapter_unchanged=True)


if __name__=='__main__':main()
