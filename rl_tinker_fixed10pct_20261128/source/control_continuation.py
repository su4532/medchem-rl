"""Continue the frozen pilot's learning setup with bounded checkpoint retention."""
import asyncio
import copy
import fcntl
import importlib.metadata
import json
import math
import os
import statistics
import time
import traceback
from pathlib import Path

import tinker

from run import CONFIG, FREE_MODEL, ROOT, Runner, event, json_value, loss_callback, make_datum
from common import read, save, digest


def retention_candidates(progress, keep_latest=2):
    """Only this continuation's registered, non-milestone checkpoints may expire."""
    records = [x for x in progress['owned_checkpoints'] if not x.get('deleted')]
    latest = {x['path'] for x in sorted(records, key=lambda x:x['updates'])[-keep_latest:]}
    protected = latest | {progress['checkpoint'], progress['initial_checkpoint']}
    candidates=[]
    for x in records:
        if x['path'] in protected or x['updates'] in CONFIG['milestones']:
            continue
        prefix=f"tinker://{x['training_run_id']}/weights/continue-group-"
        if x['training_run_id'] not in progress['training_run_ids'] or not x['path'].startswith(prefix):
            raise RuntimeError('Refusing checkpoint cleanup outside this continuation')
        candidates.append(x)
    return candidates


def check_inherited():
    lineage=read(ROOT/'lineage.json');parent=Path(lineage['parent'])
    assert digest(parent/'experiment.json')==lineage['parent_experiment_sha256']
    for name,h in lineage['parent_source_hashes'].items():
        assert digest(parent/name)==h
        assert digest(ROOT/name)==h, name
    for item in lineage['inherited_eval_records']:
        assert digest(Path(item['source']))==item['sha256']
        assert digest(ROOT/item['copy'])==item['sha256']


class Continuation(Runner):
    def __init__(self):
        super().__init__()
        self.progress=read(ROOT/'progress.json')
        remaining=self.progress['started_at']+CONFIG['wall_hours']*3600-time.time()
        self.deadline=time.monotonic()+remaining

    def state(self, phase, **details):
        save(ROOT/'status.json',dict(phase=phase,updated_at=time.time(),pid=os.getpid(),
                                    updates=self.progress['updates'],completed_groups=self.progress['completed_groups'],**details))

    def check_model(self, training):
        info=training.get_info().model_dump(mode='json')
        assert info['model_data']['model_name']==FREE_MODEL
        assert info['is_lora'] and info['lora_rank']==CONFIG['rank']
        return info

    async def prune(self):
        rest=tinker.RestClient()
        for record in retention_candidates(self.progress,CONFIG['checkpoint_keep_latest']):
            self.state('checkpoint_cleanup',path=record['path'])
            try:
                await rest.delete_checkpoint_from_tinker_path(record['path'])
            except tinker.NotFoundError:
                pass  # Prior deletion succeeded but its local receipt was interrupted.
            record['deleted']=True;record['deleted_at']=time.time()
            save(ROOT/'progress.json',self.progress)
            event('checkpoint_removed',path=record['path'],updates=record['updates'])

    async def storage_check(self, label):
        usage=await tinker.AdminClient().get_current_checkpoint_storage_usage()
        value=usage.model_dump(mode='json');save(ROOT/'storage'/f'{label}.json',value)
        if value['effective_rate_usd_per_gigabyte_month']!=0:
            raise RuntimeError('Storage plan is no longer free; stopping without a plan change')
        count=sum(x['checkpoint_count'] for x in value['data'])
        size=sum(x['size_bytes'] for x in value['data'])
        if count>=90 or size>=90*1024**3:
            raise RuntimeError('Free checkpoint storage headroom is insufficient')

    async def initial_evaluations(self):
        self.state('expanded_baseline')
        if not (ROOT/'results/baseline/summary.json').exists():
            service=tinker.ServiceClient(display_name='Medchem continuation initial baseline')
            ok=False
            try:
                initial=await service.create_training_client_from_state(self.progress['initial_checkpoint'])
                info=self.check_model(initial)
                save(ROOT/'baseline-session.json',dict(url=service.get_console_url(),model_info=info))
                client=await initial.save_weights_and_get_sampling_client()
                await self.evaluate(client,'baseline',0)
                ok=True
            finally:
                await service.close('success' if ok else 'errored')
        assert read(ROOT/'results/baseline/summary.json')['episodes']==CONFIG['eval_repeats']

    async def checkpoint_evaluation(self, service, training, updates):
        phase=f'updates-{updates:03d}';summary_path=ROOT/'results'/phase/'summary.json'
        if summary_path.exists():
            assert read(summary_path)['episodes']==CONFIG['eval_repeats']
            return
        assert self.progress['updates']==updates, 'Evaluation policy does not match checkpoint'
        self.state('evaluation',milestone=updates)
        receipt=ROOT/'samplers'/f'{phase}.json'
        if receipt.exists():
            path=read(receipt)['path']
        elif updates==5:
            path=read(ROOT/'lineage.json')['parent_sampler']
            save(receipt,dict(path=path,inherited=True))
        else:
            checkpoint=await training.save_weights_for_sampler(f'continue-{phase}')
            save(receipt,checkpoint.model_dump(mode='json'))
            path=checkpoint.path
        client=await service.create_sampling_client(model_path=path)
        await self.evaluate(client,phase,updates)
        self.write_curve()

    def write_curve(self):
        baseline=read(ROOT/'results/baseline/summary.json')
        curve=[dict(updates=0,**baseline)]
        for n in [5]+CONFIG['milestones']:
            p=ROOT/'results'/f'updates-{n:03d}'/'summary.json'
            if p.exists():
                value=read(p)
                delta={k:value[k]-baseline[k] for k in ['elite_recovery_rate','mean_pactivity_gain','mean_training_reward','block_pass_at_8']}
                curve.append(dict(updates=n,**value,delta_from_baseline=delta))
        save(ROOT/'learning-curve.json',dict(evaluations=curve,
               caveat='Same training environment and fixed start; seeds paired across phases, separate from training.'))

    async def train_one_group(self, training, group):
        self.state('training_rollouts',group=group)
        client=await training.save_weights_and_get_sampling_client()
        folder=ROOT/'results/train'/f'group-{group:03d}'
        seeds=[CONFIG['training_seed']+group*100+i for i in range(CONFIG['group_size'])]
        results,episodes=await self.batch(client,folder,seeds,self.progress['updates'])
        rewards=[r['training_reward'] for r in results];mean=statistics.mean(rewards)
        advantages=[x-mean for x in rewards]
        attempts=folder/'attempts';attempts.mkdir(exist_ok=True)
        attempt=attempts/f'{len(list(attempts.iterdir())):03d}';attempt.mkdir()
        before=copy.deepcopy(self.progress)
        metric=dict(group=group,new_assays=self.progress['new_assays'],rewards=rewards,advantages=advantages,
                    elite_hits=sum(r['success'] for r in results),mean_reward=mean,
                    optimizer_step=len(set(rewards))>1,previous_checkpoint=before['checkpoint'],
                    behavior_version=before['updates'],training_run_id=training.model_id)
        save(attempt/'intent.json',metric)
        next_progress=copy.deepcopy(before)
        if metric['optimizer_step']:
            data=[make_datum(record,a) for records,a in zip(episodes,advantages) for record in records]
            self.state('forward_backward',group=group,records=len(data))
            event('backward_start',group=group,records=len(data))
            fwd=await training.forward_backward_custom(data,loss_callback(attempt/'likelihood-audit.json'))
            save(attempt/'forward-backward.json',json_value(fwd))
            self.state('optimizer_step',group=group)
            optim=await training.optim_step(tinker.AdamParams(learning_rate=CONFIG['learning_rate'],
                       beta1=CONFIG['adam_beta1'],beta2=CONFIG['adam_beta2'],eps=CONFIG['adam_eps'],
                       weight_decay=CONFIG['weight_decay'],grad_clip_norm=CONFIG['grad_clip_norm']))
            save(attempt/'optimizer.json',optim.model_dump(mode='json'))
            grad=optim.metrics['unclipped_grad_l2:mean']
            if not math.isfinite(grad) or grad<=0:
                raise RuntimeError('Mixed reward update did not have a finite positive gradient')
            next_progress['updates']+=1
            self.state('saving_checkpoint',group=group,next_updates=next_progress['updates'])
            checkpoint=await training.save_state(f'continue-group-{group:03d}-update-{next_progress["updates"]:03d}')
            save(attempt/'checkpoint.json',checkpoint.model_dump(mode='json'))
            next_progress['checkpoint']=checkpoint.path
            next_progress['owned_checkpoints'].append(dict(path=checkpoint.path,updates=next_progress['updates'],
                group=group,training_run_id=training.model_id,deleted=False))
            metric.update(training_metrics=fwd.metrics,optimizer_metrics=optim.metrics)
        next_progress['completed_groups']=group+1
        metric.update(updates=next_progress['updates'],checkpoint=next_progress['checkpoint'])
        save(attempt/'metrics.json',metric)
        next_progress['group_records'].append(str((attempt/'metrics.json').relative_to(ROOT)))
        # A single atomic progress write commits the checkpoint and its receipt together.
        save(ROOT/'progress.json',next_progress);self.progress=next_progress
        save(folder/'committed.json',dict(metrics=str((attempt/'metrics.json').relative_to(ROOT))))
        event('training_group',**metric)
        await self.prune()

    async def execute(self):
        assert CONFIG['model']==FREE_MODEL
        check_inherited()
        sources={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'source').rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts}
        metadata=dict(configuration_sha256=digest(ROOT/'configuration.json'),sources=sources,
                      packages={p:importlib.metadata.version(p) for p in ['tinker','tml-renderers','torch']})
        if (ROOT/'experiment.json').exists():assert read(ROOT/'experiment.json')==metadata,'Frozen continuation drift'
        else:save(ROOT/'experiment.json',metadata)
        self.check_time()
        await self.prune()
        await self.storage_check(f'start-{int(time.time())}')
        await self.initial_evaluations()
        service=tinker.ServiceClient(display_name='Medchem RORgamma Inkling RL continuation to100',
                 user_metadata={'task':'free-one-environment-continuation','date':'2026-11-28'})
        ok=False
        try:
            self.state('restoring_optimizer')
            training=await service.create_training_client_from_state_with_optimizer(self.progress['checkpoint'])
            info=self.check_model(training)
            if training.model_id not in self.progress['training_run_ids']:
                self.progress['training_run_ids'].append(training.model_id)
                save(ROOT/'progress.json',self.progress)
            save(ROOT/'sessions'/f'{int(time.time())}.json',dict(url=service.get_console_url(),
                 training_url=training.get_console_url(),restored_checkpoint=self.progress['checkpoint'],model_info=info))
            event('training_ready',url=service.get_console_url(),updates=self.progress['updates'],model_info=info)
            if self.progress['updates']==5:
                await self.checkpoint_evaluation(service,training,5)
            elif not (ROOT/'results/updates-005/summary.json').exists():
                raise RuntimeError('Missing expanded step5 evaluation')
            for m in CONFIG['milestones']:
                if m<self.progress['updates'] and not (ROOT/'results'/f'updates-{m:03d}'/'summary.json').exists():
                    raise RuntimeError(f'Missing prior milestone evaluation: {m}')
            if self.progress['updates'] in CONFIG['milestones']:
                await self.checkpoint_evaluation(service,training,self.progress['updates'])
            for group in range(self.progress['completed_groups'],CONFIG['max_groups']):
                if self.progress['updates']>=CONFIG['target_updates']:break
                self.check_time()
                await self.train_one_group(training,group)
                if self.progress['updates'] in CONFIG['milestones']:
                    await self.checkpoint_evaluation(service,training,self.progress['updates'])
                    await self.storage_check(f'updates-{self.progress["updates"]:03d}')
            self.write_curve()
            self.progress['status']='complete' if self.progress['updates']>=CONFIG['target_updates'] else 'group_cap_reached'
            save(ROOT/'progress.json',self.progress)
            report=dict(status=self.progress['status'],updates=self.progress['updates'],
                        completed_groups=self.progress['completed_groups'],learning_curve=read(ROOT/'learning-curve.json'),
                        final_checkpoint=self.progress['checkpoint'])
            save(ROOT/'report.json',report);event('complete',**report)
            self.state(self.progress['status'])
            ok=True
        finally:
            await service.close('success' if ok else 'errored')


def main():
    with (ROOT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        runner=Continuation()
        try:
            asyncio.run(runner.execute())
        except BaseException as exc:
            save(ROOT/'interruptions'/f'{time.time_ns()}.json',dict(type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()))
            runner.state('interrupted',error_type=type(exc).__name__,error=str(exc))
            raise


if __name__=='__main__':main()
