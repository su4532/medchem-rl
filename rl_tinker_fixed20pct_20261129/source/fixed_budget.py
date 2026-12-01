"""Continue RL at a fixed20% assay budget, retaining the parent optimizer."""
import asyncio
import copy
import fcntl
import importlib.metadata
import os
import time
import traceback
from pathlib import Path
import numpy as np
import tinker
from common import read,save,digest
from run import ROOT,CONFIG,FREE_MODEL
from control_continuation import Continuation


def freeze():
    meta=dict(configuration_sha256=digest(ROOT/'configuration.json'),
        sources={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'source').rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts},
        packages={p:importlib.metadata.version(p) for p in ['tinker','tml-renderers','torch']})
    if (ROOT/'experiment.json').exists():assert read(ROOT/'experiment.json')==meta,'Frozen experiment drift'
    else:save(ROOT/'experiment.json',meta)


def eval_phase(updates):
    return f"updates-{updates:03d}-new-{CONFIG['new_assays']:02d}"


class FixedBudget(Continuation):
    def __init__(self):
        super().__init__()
        total=len(self.data['nodes'])*CONFIG['assay_budget_percent']//100
        assert total==CONFIG['total_measurements']==16
        assert total-1==CONFIG['new_assays']==self.progress['new_assays']==15
        self.row=copy.deepcopy(self.row)
        self.row.update(total_budget=total,additional_budget=total-1)

    def state(self,phase,**details):
        save(ROOT/'status.json',dict(phase=phase,pid=os.getpid(),updated_at=time.time(),
            updates=self.progress['updates'],additional_updates=self.progress['updates']-self.progress['base_updates'],
            completed_groups=self.progress['completed_groups'],new_assays=CONFIG['new_assays'],
            total_measurements=CONFIG['total_measurements'],**details))

    def write_report(self):
        base=self.progress['base_updates'];basepath=ROOT/'results'/eval_phase(base)
        if not (basepath/'summary.json').exists():return
        baseline=[read(p) for p in sorted(basepath.glob('sample-*/result.json'))];assert len(baseline)==64
        rows=[];rng=np.random.default_rng(20261128)
        for folder in sorted((ROOT/'results').glob(f"updates-*-new-{CONFIG['new_assays']:02d}")):
            if not (folder/'summary.json').exists():continue
            updates=int(folder.name.split('-')[1]);summary=read(folder/'summary.json')
            results=[read(p) for p in sorted(folder.glob('sample-*/result.json'))]
            assert len(results)==64 and [r['seed'] for r in results]==[r['seed'] for r in baseline]
            deltas=np.array([r['pactivity_gain']-b['pactivity_gain'] for b,r in zip(baseline,results)])
            draws=rng.integers(64,size=(20000,64));ci=np.quantile(deltas[draws].mean(axis=1),[.025,.975]).tolist()
            hit_times=[r['first_hit_measurement']-1 for r in results if r['success']]
            rows.append(dict(updates=updates,additional_updates=updates-base,new_assays=CONFIG['new_assays'],**summary,
                gain_change_from_fork=float(deltas.mean()),paired_gain_change_bootstrap95=ci,
                first_hit_new_assays=hit_times,cumulative_elite_hits_by_assay={str(k):sum(t<=k for t in hit_times) for k in range(1,CONFIG['new_assays']+1)}))
        save(ROOT/'learning-curve.json',dict(evaluations=rows,caveat='Same training environment/start, fixed20% budget. Paired seeds; exploratory checkpoint comparisons.'))
        lines=['Fixed20% assay-budget Inkling RL','',
            f"Total updates: {self.progress['updates']}; additional updates: {self.progress['updates']-base}",
            'Budget:16 total measured compounds out of80, including1 provided start;15 new assays.',
            'Reward:best exact pActivity gain over start + 5*elite. No assay penalty or STOP.','',
            'Total updates | Additional | Elite hits | Pass@8 | Mean pActivity gain | Delta vs fork baseline']
        for row in rows:
            lines.append(f"{row['updates']} | {row['additional_updates']} | {row['elite_hits']}/64 | {row['block_pass_at_8']:.3f} | {row['mean_pactivity_gain']:.4f} | {row['gain_change_from_fork']:+.4f}")
        lines+=['',f"Latest gain-change paired bootstrap95% interval:{rows[-1]['paired_gain_change_bootstrap95']}",
                'The step200 fork baseline is evaluated at this same20% budget.',
                'Results establish neither new-target nor new-scaffold generalization.',
                f"Latest checkpoint:{self.progress['checkpoint']}"]
        (ROOT/'REPORT.txt').write_text('\n'.join(lines)+'\n')
        # Same frozen step200 policy, paired evaluation seeds, only assay budget differs.
        parent=Path(CONFIG['parent_run'])/'results'/'updates-200-new-07'
        original=[read(p) for p in sorted(parent.glob('sample-*/result.json'))]
        assert len(original)==len(baseline)==64
        assert [r['seed'] for r in original]==[r['seed'] for r in baseline]
        changes=np.array([r['pactivity_gain']-b['pactivity_gain'] for b,r in zip(original,baseline)])
        budget_rng=np.random.default_rng(20261129)
        draws=budget_rng.integers(64,size=(20000,64))
        save(ROOT/'budget-effect-at-fork.json',dict(updates=base,paired_episodes=64,
            old_new_assays=7,new_new_assays=CONFIG['new_assays'],
            old_elite_hits=sum(x['success'] for x in original),new_elite_hits=sum(x['success'] for x in baseline),
            old_mean_gain=float(np.mean([x['pactivity_gain'] for x in original])),
            new_mean_gain=float(np.mean([x['pactivity_gain'] for x in baseline])),
            mean_gain_change=float(changes.mean()),paired_gain_change_bootstrap95=np.quantile(changes[draws].mean(axis=1),[.025,.975]).tolist(),
            interpretation='Budget effect with unchanged step200 weights; not an RL improvement.'))

    async def checkpoint_evaluation(self,service,training,updates):
        if updates in self.progress['evaluated_updates']:return
        assert updates==self.progress['updates']
        self.state('evaluation',milestone=updates)
        receipt=ROOT/'samplers'/f'updates-{updates:03d}.json'
        if not receipt.exists():
            sampler=await training.save_weights_for_sampler(f'fixed20pct-updates-{updates:03d}')
            save(receipt,sampler.model_dump(mode='json'))
        client=await service.create_sampling_client(model_path=read(receipt)['path'])
        phase=eval_phase(updates);path=ROOT/'results'/phase/'summary.json'
        if not path.exists():await self.evaluate(client,phase,updates)
        assert read(path)['episodes']==64
        self.progress['evaluated_updates'].append(updates);save(ROOT/'progress.json',self.progress)
        self.write_report();await self.storage_check(f'updates-{updates:03d}')

    async def execute(self):
        assert CONFIG['model']==FREE_MODEL
        freeze();self.check_time()
        lineage=read(ROOT/'lineage.json');parent=Path(lineage['parent'])
        assert digest(parent/'experiment.json')==lineage['parent_experiment_sha256']
        for name,h in lineage['parent_source_hashes'].items():assert digest(parent/name)==h
        for name,h in lineage['parent_evaluation_hashes'].items():assert digest(parent/name)==h
        await self.prune();await self.storage_check('start')
        caps=(await tinker.RestClient().get_server_capabilities()).model_dump(mode='json')
        save(ROOT/'capabilities.json',caps);assert FREE_MODEL in str(caps)
        service=tinker.ServiceClient(display_name='Medchem fixed20pct RL step200-to300')
        ok=False
        try:
            self.state('restoring_optimizer')
            training=await service.create_training_client_from_state_with_optimizer(self.progress['checkpoint'])
            info=self.check_model(training)
            if training.model_id not in self.progress['training_run_ids']:
                self.progress['training_run_ids'].append(training.model_id);save(ROOT/'progress.json',self.progress)
            save(ROOT/'sessions'/f'{int(time.time())}.json',dict(url=service.get_console_url(),
                 restored_checkpoint=self.progress['checkpoint'],model_info=info))
            for milestone in [self.progress['base_updates']]+CONFIG['milestones']:
                if milestone<self.progress['updates'] and milestone not in self.progress['evaluated_updates']:
                    raise RuntimeError('Missing prior evaluation')
            if self.progress['updates'] in [self.progress['base_updates']]+CONFIG['milestones']:
                await self.checkpoint_evaluation(service,training,self.progress['updates'])
            for group in range(self.progress['completed_groups'],CONFIG['max_groups']):
                if self.progress['updates']>=CONFIG['target_updates']:break
                self.check_time();await self.train_one_group(training,group)
                if self.progress['updates'] in CONFIG['milestones']:
                    await self.checkpoint_evaluation(service,training,self.progress['updates'])
            self.progress['status']='complete' if self.progress['updates']>=CONFIG['target_updates'] else 'group_cap_reached'
            save(ROOT/'progress.json',self.progress);self.write_report();self.state('auditing')
            from audit_curriculum import audit
            audit()
            self.state(self.progress['status']);ok=True
        finally:await service.close('success' if ok else 'errored')


def main():
    with (ROOT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        runner=FixedBudget()
        try:asyncio.run(runner.execute())
        except BaseException as exc:
            save(ROOT/'interruptions'/f'{time.time_ns()}.json',dict(type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()))
            runner.state('interrupted',error_type=type(exc).__name__,error=str(exc));raise


if __name__=='__main__':main()
