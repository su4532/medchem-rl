"""Matched-policy assay-budget diagnostic; no training or reward changes."""
import asyncio
import copy
import fcntl
import importlib.metadata
import os
import time
import traceback
from pathlib import Path
import tinker
from run import Runner, ROOT, CONFIG, FREE_MODEL
from common import read, save, digest


class BudgetRunner(Runner):
    def __init__(self,new_assays):
        super().__init__()
        if type(new_assays) is not int or not 1<=new_assays<len(self.data['nodes']):
            raise ValueError('New-assay budget must be an integer from 1 through pool size minus 1')
        self.row=copy.deepcopy(self.row)
        self.row.update(total_budget=new_assays+1,additional_budget=new_assays)


def state(phase,**kwargs):
    save(ROOT/'status.json',dict(phase=phase,pid=os.getpid(),updated_at=time.time(),**kwargs))


async def execute():
    assert CONFIG['model']==FREE_MODEL
    meta=dict(configuration_sha256=digest(ROOT/'configuration.json'),
        sources={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'source').rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts},
        packages={p:importlib.metadata.version(p) for p in ['tinker','tml-renderers','torch']})
    if (ROOT/'experiment.json').exists():assert read(ROOT/'experiment.json')==meta
    else:save(ROOT/'experiment.json',meta)
    bootstrap=read(ROOT/'bootstrap.json')
    usage=(await tinker.AdminClient().get_current_checkpoint_storage_usage()).model_dump(mode='json')
    save(ROOT/'storage-at-start.json',usage)
    assert usage['effective_rate_usd_per_gigabyte_month']==0
    service=tinker.ServiceClient(display_name='Medchem paired 10-vs-3 new assay probe')
    ok=False
    try:
        state('restoring_policy',parent_updates=bootstrap['parent_updates'])
        save(ROOT/'sessions'/f'{int(time.time())}.json',dict(url=service.get_console_url()))
        receipt=ROOT/'sampler.json'
        if not receipt.exists():
            training=await service.create_training_client_from_state(bootstrap['path'])
            info=training.get_info().model_dump(mode='json')
            assert info['model_data']['model_name']==FREE_MODEL
            sampler=await training.save_weights_for_sampler('budget-probe-policy')
            save(receipt,sampler.model_dump(mode='json'))
        client=await service.create_sampling_client(model_path=read(receipt)['path'])
        for budget in CONFIG['probe_new_assays']:
            phase=f'new-assays-{budget:02d}'
            state('evaluation',new_assays=budget,parent_updates=bootstrap['parent_updates'])
            if not (ROOT/'results'/phase/'summary.json').exists():
                runner=BudgetRunner(budget)
                await runner.evaluate(client,phase,bootstrap['parent_updates'])
        from analyze_probe import analyze
        state('auditing')
        analyze(audit=True)
        state('complete',new_optimizer_steps=0,parent_updates=bootstrap['parent_updates'])
        ok=True
    finally:
        await service.close('success' if ok else 'errored')


def main():
    with (ROOT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:asyncio.run(execute())
        except BaseException as exc:
            save(ROOT/'interruptions'/f'{time.time_ns()}.json',dict(type=type(exc).__name__,
                 error=str(exc),traceback=traceback.format_exc()))
            state('interrupted',error_type=type(exc).__name__,error=str(exc));raise


if __name__=='__main__':main()
