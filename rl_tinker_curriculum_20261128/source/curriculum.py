"""Bounded budget curriculum, conditional on a successful audited budget probe."""
import asyncio
import copy
import fcntl
import importlib.metadata
import os
import shutil
import time
import traceback
from pathlib import Path
import tinker
from common import read,save,digest
from run import ROOT,CONFIG,FREE_MODEL,Runner,event
from control_continuation import Continuation

PROBE=Path(CONFIG['probe_run'])


def status(phase,**details):
    save(ROOT/'status.json',dict(phase=phase,pid=os.getpid(),updated_at=time.time(),**details))


def should_advance(new_assays,hits,episodes):
    assert episodes==CONFIG['advance_eval_episodes']
    return new_assays>3 and hits>=CONFIG['advance_min_hits']


def freeze():
    meta=dict(configuration_sha256=digest(ROOT/'configuration.json'),
        sources={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'source').rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts},
        packages={p:importlib.metadata.version(p) for p in ['tinker','tml-renderers','torch']})
    if (ROOT/'experiment.json').exists():assert read(ROOT/'experiment.json')==meta,'Frozen curriculum drift'
    else:save(ROOT/'experiment.json',meta)


def initialize():
    assert read(PROBE/'status.json')['phase']=='complete'
    analysis=read(PROBE/'analysis.json');audit=read(PROBE/'audit.json')
    assert audit['episodes_replayed']==128 and audit['source_hashes_unchanged']
    long=next(x for x in analysis['evaluations'] if x['new_assays']==10)
    if long['elite_hits']==0:return False
    bootstrap=read(ROOT/'bootstrap.json');assert bootstrap==read(PROBE/'bootstrap.json')
    baseline=bootstrap['parent_updates'];assert baseline==CONFIG['parent_updates']
    if (ROOT/'progress.json').exists():return True
    inherited={}
    for budget in [3,10]:
        src=PROBE/'results'/f'new-assays-{budget:02d}'
        dst=ROOT/'results'/f'updates-{baseline:03d}-new-{budget:02d}'
        if not dst.exists():shutil.copytree(src,dst)
        for p in src.rglob('*.json'):
            target=dst/p.relative_to(src);assert digest(p)==digest(target)
            inherited[str(target.relative_to(ROOT))]=digest(p)
    save(ROOT/'lineage.json',dict(probe=str(PROBE),probe_experiment_sha256=digest(PROBE/'experiment.json'),
          baseline_updates=baseline,inherited_files=inherited))
    save(ROOT/'progress.json',dict(status='ready',base_updates=baseline,updates=baseline,completed_groups=0,
        checkpoint=bootstrap['path'],initial_checkpoint=bootstrap['path'],training_run_ids=[],
        owned_checkpoints=[],group_records=[],started_at=time.time(),new_assays=10,
        budget_changes=[],evaluated_updates=[]))
    return True


class Curriculum(Continuation):
    def __init__(self):
        super().__init__();self.original_row=copy.deepcopy(self.row)
        self.set_budget(self.progress['new_assays'])

    def set_budget(self,budget):
        assert budget in CONFIG['curriculum_new_assays']
        self.row=copy.deepcopy(self.original_row)
        self.row.update(total_budget=budget+1,additional_budget=budget)

    def state(self,phase,**details):
        status(phase,updates=self.progress['updates'],
            additional_updates=self.progress['updates']-self.progress['base_updates'],
            completed_groups=self.progress['completed_groups'],training_new_assays=self.progress['new_assays'],**details)

    async def checkpoint_evaluation(self,service,training,updates):
        if updates in self.progress['evaluated_updates']:return
        assert self.progress['updates']==updates
        training_budget=self.progress['new_assays']
        receipt=ROOT/'samplers'/f'updates-{updates:03d}.json'
        if not receipt.exists():
            sampler=await training.save_weights_for_sampler(f'curriculum-updates-{updates:03d}')
            save(receipt,sampler.model_dump(mode='json'))
        client=await service.create_sampling_client(model_path=read(receipt)['path'])
        summaries={}
        try:
            for budget in sorted({3,training_budget}):
                phase=f'updates-{updates:03d}-new-{budget:02d}'
                self.set_budget(budget);self.state('evaluation',evaluation_new_assays=budget,milestone=updates)
                path=ROOT/'results'/phase/'summary.json'
                if not path.exists():await self.evaluate(client,phase,updates)
                summaries[budget]=read(path)
                assert summaries[budget]['episodes']==64
        finally:self.set_budget(training_budget)
        measured=summaries[training_budget]
        # Commit transition only after both complete summaries exist.
        if should_advance(training_budget,measured['elite_hits'],measured['episodes']):
            schedule=CONFIG['curriculum_new_assays'];nxt=schedule[schedule.index(training_budget)+1]
            self.progress['new_assays']=nxt
            change=dict(updates=updates,from_new_assays=training_budget,to_new_assays=nxt,
                        elite_hits=measured['elite_hits'],episodes=measured['episodes'])
            self.progress['budget_changes'].append(change);event('budget_reduced',**change)
            self.set_budget(nxt)
        self.progress['evaluated_updates'].append(updates)
        save(ROOT/'progress.json',self.progress)
        self.write_report()
        await self.storage_check(f'updates-{updates:03d}')

    def write_report(self):
        baseline=read(ROOT/'results'/f"updates-{self.progress['base_updates']:03d}-new-03"/'summary.json')
        rows=[]
        for path in sorted((ROOT/'results').glob('updates-*-new-*/summary.json')):
            _,updates,_,budget=path.parent.name.split('-');row=read(path)
            rows.append(dict(updates=int(updates),new_assays=int(budget),**row))
        save(ROOT/'learning-curve.json',dict(evaluations=rows,budget_changes=self.progress['budget_changes'],
            caveat='Same environment/start; compare like assay budgets. No generalization claim.'))
        lines=['Inkling assay-budget curriculum','',
            f"Total updates: {self.progress['updates']}; additional: {self.progress['updates']-self.progress['base_updates']}",
            f"Current training budget: {self.progress['new_assays']} new assays, plus provided start.",
            'Reward unchanged: pActivity gain + 5*elite; no assay penalty or early stopping.','',
            'Updates | New assays | Elite hits | Pass@8 | Mean gain | Gain delta vs matched 3-assay fork baseline']
        for row in rows:
            delta=f"{row['mean_pactivity_gain']-baseline['mean_pactivity_gain']:+.4f}" if row['new_assays']==3 else 'different budget'
            lines.append(f"{row['updates']} | {row['new_assays']} | {row['elite_hits']}/64 | {row['block_pass_at_8']:.3f} | {row['mean_pactivity_gain']:.4f} | {delta}")
        lines+=['','Stage reduction threshold: at least16/64 elite recoveries on current-budget evaluation.',
                'Each stage is checked after20 additional updates; threshold is an experimental heuristic.',
                f"Checkpoint: {self.progress['checkpoint']}"]
        (ROOT/'REPORT.txt').write_text('\n'.join(lines)+'\n')

    async def execute(self):
        freeze();self.check_time();await self.prune();await self.storage_check('start')
        lineage=read(ROOT/'lineage.json')
        assert digest(PROBE/'experiment.json')==lineage['probe_experiment_sha256']
        for name,h in lineage['inherited_files'].items():assert digest(ROOT/name)==h
        self.write_report()
        service=tinker.ServiceClient(display_name='Medchem budget curriculum 10-to3 no penalty')
        ok=False
        try:
            self.state('restoring_optimizer')
            training=await service.create_training_client_from_state_with_optimizer(self.progress['checkpoint'])
            info=self.check_model(training)
            if training.model_id not in self.progress['training_run_ids']:
                self.progress['training_run_ids'].append(training.model_id);save(ROOT/'progress.json',self.progress)
            save(ROOT/'sessions'/f'{int(time.time())}.json',dict(url=service.get_console_url(),
                 restored_checkpoint=self.progress['checkpoint'],model_info=info))
            for milestone in CONFIG['milestones']:
                if milestone<self.progress['updates'] and milestone not in self.progress['evaluated_updates']:
                    raise RuntimeError('Missing earlier milestone evaluation')
            if self.progress['updates'] in CONFIG['milestones']:
                await self.checkpoint_evaluation(service,training,self.progress['updates'])
            for group in range(self.progress['completed_groups'],CONFIG['max_groups']):
                if self.progress['updates']>=CONFIG['target_updates']:break
                self.check_time();self.set_budget(self.progress['new_assays'])
                await self.train_one_group(training,group)
                if self.progress['updates'] in CONFIG['milestones']:
                    await self.checkpoint_evaluation(service,training,self.progress['updates'])
            self.progress['status']='complete' if self.progress['updates']>=CONFIG['target_updates'] else 'group_cap_reached'
            save(ROOT/'progress.json',self.progress);self.write_report()
            self.state('auditing')
            from audit_curriculum import audit
            audit()
            self.state(self.progress['status']);ok=True
        finally:await service.close('success' if ok else 'errored')


async def main_async():
    freeze();start=time.monotonic()
    status('waiting_for_probe',probe_directory=str(PROBE))
    while read(PROBE/'status.json')['phase']!='complete':
        phase=read(PROBE/'status.json')['phase']
        if phase=='interrupted':raise RuntimeError('Budget probe interrupted; no training launched')
        if time.monotonic()-start>6*3600:raise TimeoutError('Waiting-for-probe bound reached; no training launched')
        await asyncio.sleep(30)
    if not initialize():
        status('probe_no_elites',new_optimizer_steps=0)
        (ROOT/'REPORT.txt').write_text('No curriculum training launched: the 64-rollout 10-new-assay probe found no elites.\nSee the probe report for the matched-policy comparison.\n')
        return
    await Curriculum().execute()


def main():
    with (ROOT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:asyncio.run(main_async())
        except BaseException as exc:
            save(ROOT/'interruptions'/f'{time.time_ns()}.json',dict(type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()))
            status('interrupted',error_type=type(exc).__name__,error=str(exc));raise


if __name__=='__main__':main()
