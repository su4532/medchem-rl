"""Real 8B retry/backward fit test; no optimizer update or checkpoint write."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import torch
from train import Runner, backward_record, state_hash


def frozen_hash(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if not p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    for name,b in model.named_buffers():
        h.update(name.encode());h.update(str(b.dtype).encode())
        h.update(b.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    torch.set_num_threads(min(8,os.cpu_count() or 1))
    root=Path('results')
    args=json.loads((root/'parent-experiment-v2.json').read_text())['args']
    args['output']=Path(args['output'])
    runner=Runner(argparse.Namespace(**args));runner.model.train()
    before=state_hash(runner.model);base_before=frozen_hash(runner.model)
    dtypes=[str(p.dtype) for p in runner.model.parameters()]
    audit=json.loads((root/'likelihood-interruption-audit.json').read_text())
    checks=[]
    for name in audit['failed_turns']:
        runner.optimizer.zero_grad(set_to_none=True)
        record=json.loads(Path(name).read_text())
        _,diagnostic=backward_record(runner.model,record,1.,256)
        norm=float(torch.nn.utils.clip_grad_norm_(runner.params,1.,error_if_nonfinite=True))
        assert norm>0 and diagnostic['precision']=='fp32_retry'
        checks.append(dict(path=name,gradient_norm=norm,**diagnostic))
    runner.optimizer.zero_grad(set_to_none=True)
    assert state_hash(runner.model)==before
    assert frozen_hash(runner.model)==base_before
    assert [str(p.dtype) for p in runner.model.parameters()]==dtypes
    result=dict(status='passed',checks=checks,adapter_unchanged=True,base_bytes_unchanged=True,
                all_parameter_dtypes_restored=True,optimizer_steps=0,
                peak_memory_bytes=torch.cuda.max_memory_allocated())
    (root/'precision-fit-probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
