"""Full saved-update equivalence and dirty-gradient recovery probes."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import tinker

from benchmark import ROOT,read,save,load_chunks,connect,download_export,compare_adapter,local_loss
import tinker_ppo as native


async def rollback(plan):
    root=ROOT/'rollback';root.mkdir(exist_ok=True);c=plan['config']
    rows=[item for chunk in load_chunks(plan,short=True) for item in chunk];chunks=[rows]
    clean_service,clean=await connect(plan,'guard clean control');clean_ok=False
    try:
        async def unexpected_restore(checkpoint):raise RuntimeError('Clean guard unexpectedly failed')
        _,optim=await native.guarded_update(clean,chunks,c,plan['checkpoint'],unexpected_restore)
        save(root/'clean-optimizer.json',optim)
        await download_export(clean,root/'clean-adapter','guard-clean');clean_ok=True
    finally:await clean_service.close('success' if clean_ok else 'errored')
    bad_service,bad=await connect(plan,'guard dirty client');closed=False;recovery={};captures={};optim_calls=[]
    class Proxy:
        def forward_backward(self,data,*args):
            index=len(captures);captures[index]=None;future=bad.forward_backward(data,*args)
            async def result():
                value=await future;captures[index]=value;return value
            return result()
        def optim_step(self,*args):
            optim_calls.append(True);raise AssertionError('Dirty client must never receive optimizer step')
    async def restore(checkpoint):
        nonlocal closed
        assert checkpoint==plan['checkpoint'];await bad_service.close('errored');closed=True
        recovery['service'],recovery['client']=await connect(plan,'guard restored client')
    bad_chunks=[[({**record,'sampling_logps':[x+2. for x in record['sampling_logps']]},a)] for record,a in rows]
    try:
        try:await native.guarded_update(Proxy(),bad_chunks,c,plan['checkpoint'],restore,pipeline_depth=2)
        except native.LikelihoodMismatch as error:
            assert error.restored and not optim_calls
        else:raise AssertionError('Injected likelihood mismatch was accepted')
        assert len(captures)==2 and all(v is not None for v in captures.values())
        logps={f'{i}_0':value.loss_fn_outputs[0]['logprobs'].to_torch().numpy() for i,value in captures.items()}
        _,gradients=local_loss(bad_chunks,logps,c['loss_divisor']);nonzero=sum(np.count_nonzero(x) for x in gradients.values());assert nonzero>0
        _,optim=await native.guarded_update(recovery['client'],chunks,c,plan['checkpoint'],unexpected_restore)
        save(root/'restored-optimizer.json',optim)
        await download_export(recovery['client'],root/'restored-adapter','guard-restored')
        comparison=compare_adapter(root/'clean-adapter/adapter_model.safetensors',root/'restored-adapter/adapter_model.safetensors',ROOT/'initial-adapter/adapter_model.safetensors')
        a=read(root/'clean-optimizer.json')['metrics']['unclipped_grad_l2:mean'];b=read(root/'restored-optimizer.json')['metrics']['unclipped_grad_l2:mean'];relative=abs(a-b)/max(abs(a),1e-30);tol=plan['numerical_tolerances']
        passed=comparison['max_abs']<=tol['adapter_max_abs'] and comparison['update_relative_l2']<=tol['adapter_update_relative_l2'] and relative<=tol['gradient_norm_rtol']
        report=dict(pass_all=passed,optimizer_calls_on_dirty_client=len(optim_calls),queued_backwards_drained=len(captures),
                    nonzero_injected_logprob_gradient_entries=int(nonzero),restored_from=plan['checkpoint'],
                    gradient_norm_relative_error=relative,adapter=comparison)
        save(root/'report.json',report);print('ROLLBACK',json.dumps(report),flush=True)
    finally:
        if not closed:await bad_service.close('errored')
        if recovery.get('service'):await recovery['service'].close('success' if (root/'report.json').exists() else 'errored')


def full_chunks(plan):
    source=Path(plan['source_run']);folder=source/'results/training/group-002';credit=read(folder/'credit.json')
    episodes=[];advantages=[];manifest=[]
    for lane,turns in enumerate(credit['turns']):
        records=[];values=[]
        for turn in turns:
            path=folder/f'sample-{lane:02d}'/f"turn-{turn['turn']:03d}.json";raw=path.read_bytes();record=json.loads(raw)
            assert record['behavior_version']==plan['checkpoint'];records.append(record);values.append(turn['advantage'])
            manifest.append(dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),advantage=turn['advantage']))
        episodes.append(records);advantages.append(values)
    save(ROOT/'full-update/input-manifest.json',manifest)
    return native.split_records(episodes,advantages,plan['config']['backward_token_budget'],plan['config']['backward_max_records'])


async def full_update(plan):
    out=ROOT/'full-update';out.mkdir(exist_ok=True);c=plan['config'];source=Path(plan['source_run'])/'results/training/group-002'
    assert (source/'metrics.json').exists(),'Production reference update has not committed yet'
    reference=read(source/'metrics.json')['checkpoint'];save(out/'reference.json',dict(checkpoint=reference,metrics=read(source/'optimizer.json')))
    if not (out/'reference-adapter/adapter_model.safetensors').exists():
        service=tinker.ServiceClient(display_name='Medchem frozen production update export')
        try:
            client=await service.create_training_client_from_state(reference)
            assert client.get_info().model_data.model_name==plan['model']
            await download_export(client,out/'reference-adapter','production-reference')
        finally:await service.close('success')
    chunks=full_chunks(plan);assert len(chunks)==plan['full_source_chunks']
    if not (out/'native-summary.json').exists():
        service,client=await connect(plan,'full saved update native');ok=False
        async def restore(checkpoint):
            # A rejected update is discarded by closing this client. This
            # isolated benchmark stops rather than ever committing bad weights.
            await service.close('errored')
            raise RuntimeError('Full-update guard failed; benchmark client retired, no optimizer allowed')
        def record(index,result,audits):
            save(out/'chunks'/f'{index:03d}.json',dict(metrics=result.metrics,audits=audits,received_at=time.time()))
            if index%10==0:print('FULL UPDATE chunk',index+1,'/',len(chunks),flush=True)
        try:
            start=time.perf_counter();summary,optim=await native.guarded_update(client,chunks,c,plan['checkpoint'],restore,pipeline_depth=4,on_result=record)
            elapsed=time.perf_counter()-start;save(out/'optimizer.json',optim);save(out/'backward.json',summary)
            await download_export(client,out/'native-adapter','full-native-update')
            save(out/'native-summary.json',dict(seconds=elapsed,loss=summary['loss_sum'],gradient_norm=optim.metrics['unclipped_grad_l2:mean'],chunks=len(chunks)));ok=True
        finally:await service.close('success' if ok else 'errored')
    expected_loss=sum(x['loss:sum'] for x in read(source/'forward-backward.json')['chunk_metrics'])
    expected_grad=read(source/'optimizer.json')['metrics']['unclipped_grad_l2:mean'];actual=read(out/'native-summary.json')
    params=compare_adapter(out/'reference-adapter/adapter_model.safetensors',out/'native-adapter/adapter_model.safetensors',ROOT/'initial-adapter/adapter_model.safetensors')
    tol=plan['numerical_tolerances'];loss_error=abs(actual['loss']-expected_loss);grad_error=abs(actual['gradient_norm']-expected_grad)/max(abs(expected_grad),1e-30)
    elapsed_reference=(source/'optimizer.json').stat().st_mtime-(source/'credit.json').stat().st_mtime
    report=dict(pass_all=loss_error<=tol['loss_atol']+tol['loss_rtol']*abs(expected_loss) and grad_error<=tol['gradient_norm_rtol'] and params['max_abs']<=tol['adapter_max_abs'] and params['update_relative_l2']<=tol['adapter_update_relative_l2'],
                reference_checkpoint=reference,identical_saved_rollout_group=True,chunks=len(chunks),loss_abs_error=loss_error,
                reference_loss=expected_loss,native_loss=actual['loss'],gradient_norm_relative_error=grad_error,
                adapter=params,reference_training_seconds=elapsed_reference,native_training_seconds=actual['seconds'],
                observed_single_full_update_speedup=elapsed_reference/actual['seconds'],
                timing_caveat='Same complete saved batch and optimizer state; reference duration is from the production run earlier, so this single full-update ratio can include changing worker-pool load. Paired timings are reported separately.')
    save(out/'report.json',report);print('FULL UPDATE',json.dumps(report),flush=True)


async def main(stage):
    plan=read(ROOT/'plan.json')
    if stage in ('rollback','all'):await rollback(plan)
    if stage in ('full','all'):await full_update(plan)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['rollback','full','all'],default='all');args=parser.parse_args();asyncio.run(main(args.stage))
