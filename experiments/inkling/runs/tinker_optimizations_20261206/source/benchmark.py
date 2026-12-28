"""Live paired native/custom PPO benchmarks on immutable saved token batches."""
import argparse
import asyncio
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
import urllib.request

import numpy as np
import tinker
import torch
from safetensors import safe_open

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parents[3]/'harness'))
import tinker_ppo as native
sys.path.insert(0,str(ROOT.parent/'rl_overfit_p2x3_bonus30_20261206_50updates/source'))
import provider as legacy


def plain(v):return legacy.json_value(v)
def read(p):return json.loads(p.read_text())
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(plain(v),indent=2)+'\n');q.replace(p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def load_chunks(plan,short=False):
    selected=[[x] for x in plan['short']] if short else plan['chunks']
    chunks=[]
    for chunk in selected:
        rows=[]
        for x in chunk:
            path=ROOT/x['file'];assert sha(path)==x['sha256'];rows.append((read(path),x['advantage']))
        chunks.append(rows)
    return chunks


def local_loss(chunks,logps,divisor):
    total=0.;gradients={}
    for ci,chunk in enumerate(chunks):
        for ri,(record,a) in enumerate(chunk):
            lp=torch.tensor(logps[f'{ci}_{ri}'],dtype=torch.float32,requires_grad=True)
            offset=len(record['input_ids'])-1;old=torch.tensor(record['sampling_logps'])
            ratio=(lp[offset:]-old).exp();loss=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).sum()/divisor
            loss.backward();total+=float(loss.detach());gradients[f'{ci}_{ri}']=lp.grad.numpy()
    return total,gradients


async def download_export(client,out,name):
    receipt=await client.save_weights_external(name,ttl_seconds=3600)
    save(out/'export-receipt.json',dict(path=receipt.path,model_id=client.model_id))
    urls=await tinker.RestClient().get_external_weights_urls(receipt.path)
    files={}
    for filename,url in sorted(urls.urls.items()):
        dest=(out/filename).resolve()
        if not dest.is_relative_to(out.resolve()):raise ValueError('Unsafe exported filename')
        dest.parent.mkdir(parents=True,exist_ok=True);temporary=dest.with_suffix('.partial')
        try:
            with urllib.request.urlopen(url,timeout=60) as response,temporary.open('wb') as handle:
                while True:
                    block=response.read(1024*1024)
                    if not block:break
                    handle.write(block)
        except Exception as exc:
            raise RuntimeError('Checkpoint download failed: '+type(exc).__name__) from None
        temporary.replace(dest);files[filename]=dict(bytes=dest.stat().st_size,sha256=sha(dest))
    save(out/'files.json',files)
    # These are temporary benchmark-owned exports, never source checkpoints.
    await tinker.RestClient().delete_checkpoint_from_tinker_path(receipt.path)
    return files


def callback(chunks,ci,config,folder,capture,synthetic=False):
    original=legacy.loss_callback(folder/f'legacy-audit-{ci:02d}.json',config)
    def loss(data,logprobs):
        for ri,lp in enumerate(logprobs):
            key=f'{ci}_{ri}';capture['logps'][key]=lp.detach().cpu().numpy().copy()
            lp.register_hook(lambda grad,key=key:capture['grads'].__setitem__(key,grad.detach().cpu().numpy().copy()))
        if not synthetic:return original(data,logprobs)
        total=None
        for datum,lp in zip(data,logprobs,strict=True):
            mask=datum.loss_fn_inputs['weights'].to_torch().bool();old=datum.loss_fn_inputs['logprobs'].to_torch()[mask]
            advantage=datum.loss_fn_inputs['advantages'].to_torch()[mask];ratio=(lp[mask]-old).exp()
            term=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).sum()/config['loss_divisor']
            total=term if total is None else total+term
        return total,dict(synthetic_clipping_case=1.)
    return loss


async def connect(plan,label):
    assert plan['model']=='thinkingmachines/Inkling-2-Mini:peft:65536:free'
    service=tinker.ServiceClient(display_name='Medchem PPO benchmark '+label)
    client=await service.create_training_client_from_state_with_optimizer(plan['checkpoint'])
    return service,client


async def numeric_arm(plan,case,arm):
    out=ROOT/'numerical'/case/arm
    if (out/'summary.json').exists():return read(out/'summary.json')
    out.mkdir(parents=True,exist_ok=True);c=plan['config'];service,client=await connect(plan,case+' '+arm);ok=False
    save(out/'client.json',dict(checkpoint=plan['checkpoint'],model_info=plain(client.get_info())))
    try:
        source=load_chunks(plan,short=case=='clipping')
        chunks=[[({**r},a) for r,a in chunk] for chunk in source]
        if not (ROOT/'initial-adapter/adapter_model.safetensors').exists():
            await download_export(client,ROOT/'initial-adapter','benchmark-initial')
        if case=='clipping':
            initial_data=[native.make_datum(r,a,c['loss_divisor']) for chunk in source for r,a in chunk]
            current=await client.forward(initial_data,'ppo',native.CLIPPING)
            outputs=iter(current.loss_fn_outputs)
            for chunk in chunks:
                for record,_ in chunk:
                    lp=next(outputs)['logprobs'].to_torch()[len(record['input_ids'])-1:]
                    ratios=torch.tensor(plan['synthetic_ratios'],dtype=torch.float32)
                    tiled=ratios.repeat(math.ceil(len(lp)/len(ratios)))[:len(lp)]
                    record['sampling_logps']=(lp-tiled.log()).tolist()
        capture=dict(logps={},grads={});metrics=[];start=time.perf_counter()
        if arm=='callback':
            for ci,chunk in enumerate(chunks):
                data=[legacy.make_datum(r,a) for r,a in chunk]
                result=await client.forward_backward_custom(data,callback(chunks,ci,c,out,capture,case=='clipping'))
                # Synthetic loss logprobs are fabricated; audit against the
                # original recorded behavior policy, not the fabricated ratios.
                native.audit_result(source[ci],result);metrics.append(result.metrics)
        elif case=='real':
            def capture_result(ci,result,audits):
                metrics.append(result.metrics)
                for ri,item in enumerate(result.loss_fn_outputs):capture['logps'][f'{ci}_{ri}']=item['logprobs'].to_torch().numpy().copy()
                save(out/f'audit-{ci:02d}.json',audits)
            await native.backward(client,chunks,c['loss_divisor'],4 if arm=='native_pipelined' else 1,on_result=capture_result)
        else:
            # Explicit fabricated-ratio stress case. Production uses original
            # behavior logprobs and the guarded canonical updater above.
            for ci,chunk in enumerate(chunks):
                result=await client.forward_backward([native.make_datum(r,a,c['loss_divisor']) for r,a in chunk],'ppo',native.CLIPPING)
                native.audit_result(source[ci],result);metrics.append(result.metrics)
                for ri,item in enumerate(result.loss_fn_outputs):capture['logps'][f'{ci}_{ri}']=item['logprobs'].to_torch().numpy().copy()
        backward_seconds=time.perf_counter()-start
        expected,expected_grads=local_loss(chunks,capture['logps'],c['loss_divisor'])
        if arm!='callback':capture['grads']=expected_grads
        np.savez_compressed(out/'logprobs.npz',**capture['logps']);np.savez_compressed(out/'logprob-gradients.npz',**capture['grads'])
        loss_sum=sum(m['loss:sum'] for m in metrics)
        assert abs(loss_sum-expected)<=plan['numerical_tolerances']['loss_atol']+plan['numerical_tolerances']['loss_rtol']*abs(expected)
        start=time.perf_counter();optim=await client.optim_step(tinker.AdamParams(learning_rate=c['learning_rate'],beta1=c['adam_beta1'],beta2=c['adam_beta2'],eps=c['adam_eps'],weight_decay=c['weight_decay'],grad_clip_norm=c['grad_clip_norm']));optim_seconds=time.perf_counter()-start
        save(out/'optimizer.json',optim)
        await download_export(client,out/'adapter','benchmark-'+case+'-'+arm)
        value=dict(case=case,arm=arm,backward_seconds=backward_seconds,optimizer_seconds=optim_seconds,
                   loss=loss_sum,expected_loss=expected,unclipped_grad_norm=optim.metrics['unclipped_grad_l2:mean'],
                   records=sum(map(len,chunks)),tokens=sum(len(r['input_ids'])+len(r['output_ids'])-1 for chunk in chunks for r,_ in chunk),
                   chunk_metrics=metrics,synthetic_note='Clipping ratios intentionally fabricated only in loss input; original recorded logprobs still used for likelihood checks.' if case=='clipping' else None)
        save(out/'summary.json',value);print(json.dumps({k:value[k] for k in ['case','arm','backward_seconds','loss','unclipped_grad_norm']}),flush=True);ok=True;return value
    finally:await service.close('success' if ok else 'errored')


def compare_adapter(reference,candidate,initial):
    total_delta=0.;total_error=0.;maximum=0.;parameters=0;count=0
    with safe_open(str(reference),framework='pt',device='cpu') as a,safe_open(str(candidate),framework='pt',device='cpu') as b,safe_open(str(initial),framework='pt',device='cpu') as base:
        if set(a.keys())!=set(b.keys()) or set(a.keys())!=set(base.keys()):raise ValueError('Adapter tensor sets differ')
        for key in a.keys():
            x=a.get_tensor(key).float();y=b.get_tensor(key).float();z=base.get_tensor(key).float()
            if x.shape!=y.shape or x.shape!=z.shape:raise ValueError('Adapter tensor shapes differ')
            diff=(x-y).double();delta=(x-z).double();maximum=max(maximum,float(diff.abs().max()))
            total_error+=float(diff.square().sum());total_delta+=float(delta.square().sum());parameters+=x.numel();count+=1
    return dict(max_abs=maximum,update_relative_l2=math.sqrt(total_error/max(total_delta,1e-300)),tensors=count,parameters=parameters,
                reference_update_l2=math.sqrt(total_delta),candidate_difference_l2=math.sqrt(total_error))


def compare_numeric(plan):
    checks=[];tol=plan['numerical_tolerances']
    for case in ['real','clipping']:
        ref=ROOT/'numerical'/case/'callback';a=read(ref/'summary.json')
        for arm in (['native_serial','native_pipelined'] if case=='real' else ['native_serial']):
            path=ROOT/'numerical'/case/arm;b=read(path/'summary.json');norm_relative=abs(a['unclipped_grad_norm']-b['unclipped_grad_norm'])/max(abs(a['unclipped_grad_norm']),1e-30)
            arrays={}
            for kind in ['logprobs','logprob-gradients']:
                with np.load(ref/(kind+'.npz')) as x,np.load(path/(kind+'.npz')) as y:
                    assert set(x.files)==set(y.files);arrays[kind]=max(float(np.max(np.abs(x[k]-y[k]))) for k in x.files)
            params=compare_adapter(ref/'adapter/adapter_model.safetensors',path/'adapter/adapter_model.safetensors',ROOT/'initial-adapter/adapter_model.safetensors')
            loss_error=abs(a['loss']-b['loss']);passed=loss_error<=tol['loss_atol']+tol['loss_rtol']*abs(a['loss']) and arrays['logprobs']<=tol['logprob_atol'] and arrays['logprob-gradients']<=1e-7 and norm_relative<=tol['gradient_norm_rtol'] and params['max_abs']<=tol['adapter_max_abs'] and params['update_relative_l2']<=tol['adapter_update_relative_l2']
            checks.append(dict(case=case,arm=arm,pass_all=passed,loss_abs_error=loss_error,gradient_norm_relative_error=norm_relative,array_errors=arrays,adapter=params))
    result=dict(pass_all=all(x['pass_all'] for x in checks),comparisons=checks,
                gradient_evidence='Local per-logprob gradients, server unclipped parameter-gradient norm and all updated adapter tensors; server raw parameter-gradient arrays are not exposed by the public API.')
    save(ROOT/'numerical/report.json',result);print(json.dumps(result),flush=True);return result


async def timing(plan):
    out=ROOT/'timing';out.mkdir(exist_ok=True);chunks=load_chunks(plan);c=plan['config'];service,client=await connect(plan,'paired timings');results=[];ok=False
    try:
        # Fixed weights, no optimizer calls: accumulated gradients are discarded
        # when this timing-only client closes. This avoids reset/startup timing
        # and keeps every timed variant on exactly the same policy weights.
        await client.forward([native.make_datum(*chunks[0][0],c['loss_divisor'])],'ppo',native.CLIPPING)
        orders=[['callback','native_serial','native_pipelined'],['native_pipelined','native_serial','callback'],
                ['native_serial','callback','native_pipelined'],['native_pipelined','callback','native_serial']]
        for repeat,order in enumerate(orders[:plan['timing_repeats']]):
            for arm in order:
                start=time.perf_counter()
                if arm=='callback':
                    for ci,chunk in enumerate(chunks):
                        await client.forward_backward_custom([legacy.make_datum(r,a) for r,a in chunk],legacy.loss_callback(out/f'audit-{repeat}-{ci}.json',c))
                else:await native.backward(client,chunks,c['loss_divisor'],4 if arm=='native_pipelined' else 1)
                value=dict(repeat=repeat,arm=arm,seconds=time.perf_counter()-start);results.append(value);save(out/'measurements.json',results);print('TIMING',json.dumps(value),flush=True)
        medians={arm:statistics.median(r['seconds'] for r in results if r['arm']==arm) for arm in orders[0]}
        value=dict(measurements=results,median_seconds=medians,speedups=dict(native_vs_callback=medians['callback']/medians['native_serial'],
                   pipelined_vs_serial_native=medians['native_serial']/medians['native_pipelined'],pipelined_vs_callback=medians['callback']/medians['native_pipelined']),
                   scope='Four representative saved chunks per trial, fixed weights, gradient computation only; no optimizer/checkpoint/sampling time included.')
        save(out/'report.json',value);print(json.dumps(value),flush=True);ok=True
    finally:await service.close('success' if ok else 'errored')


async def main(stage):
    plan=read(ROOT/'plan.json');caps=await tinker.RestClient().get_server_capabilities();assert plan['model'] in str(caps)
    usage=await tinker.AdminClient().get_current_checkpoint_storage_usage();assert usage.effective_rate_usd_per_gigabyte_month==0
    if stage in ('numeric','all'):
        for case in ['real','clipping']:
            for arm in (['callback','native_serial','native_pipelined'] if case=='real' else ['callback','native_serial']):
                await numeric_arm(plan,case,arm)
        compare_numeric(plan)
    if stage in ('timing','all'):await timing(plan)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['numeric','timing','all'],default='all');args=parser.parse_args();asyncio.run(main(args.stage))
