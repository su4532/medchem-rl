"""Run matched controls, upstream GEPA, and the bounded shaped-RL continuation."""
import json
import re
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'vendor/python'),str(ROOT/'source')]
import gepa
from gepa.core.adapter import EvaluationBatch
from common import SYSTEM, SHAPED_INSTRUCTIONS, load_panel, read, save
from rpc import GPU
from reviewer import Astra


def instances(count,seed_base):
    rows,_=load_panel()
    return [dict(environment_id=env,seed=seed_base+ri*1000+i,sample=i) for ri,env in enumerate(rows) for i in range(count)]


class Adapter:
    propose_new_texts=None
    def __init__(self,gpu):self.gpu=gpu
    def evaluate(self,batch,candidate,capture_traces=False):
        strategy=candidate['strategy']
        if (not isinstance(strategy,str) or not strategy.strip() or len(strategy)>8000
                or re.search(r'\b(?:costs?|penalt(?:y|ies)|loss(?:es)?)\b',strategy,re.I)):
            bad=[dict(error='Strategy must be nonempty, at most 8000 characters, and preserve the fixed-budget gain-plus-elite objective without introducing resource-loss or resource-pricing language.') for _ in batch]
            return EvaluationBatch(outputs=bad,scores=[0.]*len(batch),trajectories=bad if capture_traces else None)
        outputs=self.gpu.rollouts(batch,'off','shaped',strategy)
        return EvaluationBatch(outputs=[o['result'] for o in outputs],
            scores=[o['result']['training_reward'] for o in outputs],
            trajectories=outputs if capture_traces else None)
    def make_reflective_dataset(self,candidate,eval_batch,components_to_update):
        records=[]
        for trajectory in eval_batch.trajectories:
            if 'error' in trajectory:records.append(dict(Feedback=trajectory['error']));continue
            r=trajectory['result']
            records.append({'Inputs':{'task_contract':SHAPED_INSTRUCTIONS,'strategy_limit_characters':8000},
                'Generated Outputs':trajectory['trace'],
                'Feedback':dict(reward=r['training_reward'],pactivity_gain=r['pactivity_gain'],elite_hit=r['success'],
                    measurements=r['measurements'],termination=r['termination'],
                    reminder='Only the measured activity ledger and terminal feedback are known; the global optimum is hidden. Improve a reusable strategy, not an environment-specific list of compound IDs. Preserve the terminal gain-plus-elite reward and fixed assay allowance. Do not add deductions, resource pricing, or voluntary stopping. Do not change the task contract, action schema, or budget.')})
        return {component:records for component in components_to_update}


def evaluate(gpu,label,items,adapter,contract,strategy=SYSTEM):
    path=ROOT/'evaluations'/f'{label}.json'
    if path.exists():return read(path)
    outputs=gpu.rollouts(items,adapter,contract,strategy)
    return save_evaluation(label,adapter,contract,strategy,outputs)


def save_evaluation(label,adapter,contract,strategy,outputs):
    path=ROOT/'evaluations'/f'{label}.json'
    results=[o['result'] for o in outputs]
    save(path,dict(label=label,adapter=adapter,contract=contract,strategy=strategy,outputs=outputs,
        episodes=len(results),hits=sum(r['success'] for r in results),
        mean_gain=sum(r['pactivity_gain'] for r in results)/len(results),
        mean_reward=sum(r['training_reward'] for r in results)/len(results)))
    print(json.dumps(dict(event='evaluation_complete',label=label,episodes=len(results),hits=sum(r['success'] for r in results))),flush=True)
    return read(path)


def main():
    lifecycle=read(ROOT/'aws-run.json');gpu=GPU(lifecycle['s3_prefix']);gpu.ready()
    original=instances(20,41000000);heldout=instances(10,51000000)
    # Each arm uses identical episode/decision seeds; no shared cross-lane RNG.
    evaluate(gpu,'matched-original-off',original,'off','binary')
    evaluate(gpu,'matched-original-on',original,'original','binary')
    evaluate(gpu,'shaped-contract-base',heldout,'off','shaped')
    evaluate(gpu,'shaped-contract-original-adapter',heldout,'original','shaped')
    verification=gpu.request(dict(op='train',target_updates=4))
    assert verification['status']=='complete' and verification['additional_optimizer_updates']==4,verification
    save(ROOT/'training-summary-004.json',verification)
    best_path=ROOT/'gepa-best.json'
    if not best_path.exists():
        result=gepa.optimize(seed_candidate={'strategy':SYSTEM},trainset=instances(4,61000000),valset=instances(2,71000000),
            adapter=Adapter(gpu),reflection_lm=Astra(),reflection_minibatch_size=3,
            candidate_selection_strategy='pareto',module_selector='round_robin',skip_perfect_score=False,
            use_merge=False,max_metric_calls=100,run_dir=str(ROOT/'gepa-run'),cache_evaluation=True,
            seed=20261126,raise_on_exception=True,track_best_outputs=True,display_progress_bar=False)
        save(best_path,dict(candidate=result.best_candidate,best_idx=result.best_idx,
            candidates=result.candidates,val_aggregate_scores=result.val_aggregate_scores,
            total_metric_calls=result.total_metric_calls))
    best=read(best_path)['candidate']['strategy']
    evaluate(gpu,'gepa-base',heldout,'off','shaped',best)
    training=gpu.request(dict(op='train',target_updates=20))
    assert training['status']=='complete',training
    save(ROOT/'training-summary-020.json',training)
    evaluate(gpu,'shaped-rl-020',heldout,'shaped-020','shaped')
    schedule=gpu.request(dict(op='finish_training',items=heldout,strategy=SYSTEM))
    for stage in schedule['milestones']:
        milestone=stage['target_updates'];training=stage['training']
        save(ROOT/f'training-summary-{milestone:03d}.json',training)
        save_evaluation(f'shaped-rl-{milestone:03d}',f'shaped-{milestone:03d}','shaped',SYSTEM,stage['outputs'])
    save(ROOT/'complete.json',dict(status='complete',gepa_version=gepa.__version__ if hasattr(gepa,'__version__') else '0.1.4',
        reviewer='gpt-6.2-astra',reasoning_effort='low',training=training))


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        save(ROOT/'controller-interruption.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise
