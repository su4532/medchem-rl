import asyncio
import dataclasses
import importlib.util
import json
from pathlib import Path
import sys
import time

import tinker
import torch

ROOT=Path(__file__).resolve().parents[1]


def plain(value):
    if hasattr(value,'model_dump'):return value.model_dump(mode='json')
    if dataclasses.is_dataclass(value):return {f.name:plain(getattr(value,f.name)) for f in dataclasses.fields(value)}
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    if hasattr(value,'tolist'):return value.tolist()
    return value


def save(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(plain(value),indent=2)+'\n')


def datum(record,advantage,divisor):
    p,c=record['input_ids'],record['output_ids'];offset=len(p)-1;ids=p+c
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]),loss_fn_inputs=dict(
        target_tokens=ids[1:],logprobs=[0.]*offset+record['sampling_logps'],advantages=[0.]*offset+[advantage/divisor]*len(c)))


async def main():
    plan=json.loads((ROOT/'plan.json').read_text());c=plan['config'];out=ROOT/'probe';out.mkdir(exist_ok=True)
    assert plan['model']=='thinkingmachines/Inkling-2-Mini:peft:65536:free'
    caps=await tinker.RestClient().get_server_capabilities();assert plan['model'] in str(caps)
    storage=await tinker.AdminClient().get_current_checkpoint_storage_usage();assert storage.effective_rate_usd_per_gigabyte_month==0
    service=tinker.ServiceClient(display_name='Medchem native PPO equivalence API probe')
    ok=False
    try:
        start=time.perf_counter();client=await service.create_training_client_from_state_with_optimizer(plan['checkpoint']);save(out/'client.json',dict(checkpoint=plan['checkpoint'],model_info=plain(client.get_info()),connect_seconds=time.perf_counter()-start))
        records=[json.loads((ROOT/x['file']).read_text()) for x in plan['short']]
        data=[datum(r,x['advantage'],c['loss_divisor']) for r,x in zip(records,plan['short'],strict=True)]
        start=time.perf_counter();result=await client.forward_backward(data,'ppo',dict(clip_low_threshold=.8,clip_high_threshold=1.2));elapsed=time.perf_counter()-start
        save(out/'response.json',result)
        expected=0.;audits=[]
        for record,entry,item in zip(records,plan['short'],result.loss_fn_outputs,strict=True):
            offset=len(record['input_ids'])-1;lp=item['logprobs'].to_torch()[offset:];old=torch.tensor(record['sampling_logps']);ratio=(lp-old).exp();adv=entry['advantage']/c['loss_divisor'];expected+=float(-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).sum());error=(lp-old).abs();audits.append(dict(mean=float(error.mean()),max=float(error.max())))
        save(out/'summary.json',dict(native_seconds=elapsed,metrics=result.metrics,expected_local_loss=expected,audits=audits))
        print('probe native seconds',elapsed,'metrics',result.metrics,'expected',expected,flush=True)
        assert abs(result.metrics['loss:sum']-expected)<=1e-6+1e-5*abs(expected)
        assert all(a['mean']<=.05 and a['max']<=1. for a in audits)
        optim=await client.optim_step(tinker.AdamParams(learning_rate=c['learning_rate'],beta1=c['adam_beta1'],beta2=c['adam_beta2'],eps=c['adam_eps'],weight_decay=c['weight_decay'],grad_clip_norm=c['grad_clip_norm']));save(out/'optimizer.json',optim)
        snapshot=await client.save_weights_external('ppo-probe',ttl_seconds=3600);save(out/'export-receipt.json',dict(path=snapshot.path))
        urls=await tinker.RestClient().get_external_weights_urls(snapshot.path)
        save(out/'export-files.json',dict(files=sorted(urls.urls),expires=str(urls.expires)))
        print('export files',sorted(urls.urls),flush=True);ok=True
    finally:await service.close('success' if ok else 'errored')


if __name__=='__main__':asyncio.run(main())
