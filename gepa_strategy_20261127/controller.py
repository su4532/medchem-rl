"""Independent strategy-only search using upstream GEPA; frozen task/reward."""
import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'vendor/python'), str(ROOT/'source')]
import gepa
from gepa.core.adapter import EvaluationBatch
from gepa.strategies.instruction_proposal import InstructionProposalSignature
from gepa.utils.stop_condition import TimeoutStopCondition, MaxCandidateProposalsStopper
from common import SYSTEM, SHAPED_INSTRUCTIONS, load_panel, read, save
from rpc import GPU
from reviewer import Astra, prepare_runtime

SEED = 'Use the measured structure–activity comparisons to choose a promising branch and then an endpoint. Treat uncertain chemical hypotheses as uncertain.'
REFLECTION = InstructionProposalSignature.default_prompt_template + '''

You are editing ONLY the optional chemical selection strategy. The surrounding task,
action schema, observation/history rules, and evaluator are fixed. Write at most
6000 characters. Do not restate or change the reward, elite definition, allowance,
termination, output schema, or rationale limits. Do not introduce an assay loss,
deduction, penalty, resource price, or voluntary stopping incentive. Ordinary
language describing consumption of the fixed allowance is allowed. Prefer concise
positive strategy instructions. Do not include a compound-ID answer list, target-
specific memorized answers, or claim to know unmeasured activities. Propose a
reusable branch/endpoint selection strategy supported by the public trace evidence.
Use one fenced block containing only the strategy, without a language identifier.
'''


def instances(count, seed_base):
    rows, _ = load_panel()
    return [dict(environment_id=env, seed=seed_base+ri*1000+i, sample=i)
            for ri, env in enumerate(rows) for i in range(count)]


def render(strategy):
    if not isinstance(strategy, str) or not strategy.strip() or len(strategy)>6000:
        raise ValueError('Strategy must be nonempty text with at most 6000 characters')
    return (SYSTEM + '\n\nOptional selection strategy:\n' + strategy +
            '\n\nFixed task rules (authoritative over the selection strategy):\n' +
            SHAPED_INSTRUCTIONS)


class Adapter:
    propose_new_texts = None

    def __init__(self, gpu, audit_path=None):
        self.gpu = gpu
        self.audit_path = audit_path

    def evaluate(self, batch, candidate, capture_traces=False):
        try:
            prompt = render(candidate['strategy'])
        except (KeyError, ValueError) as exc:
            # Format invalidity is logged separately from a measured failure.
            bad = [dict(error=str(exc), candidate_format_rejection=True) for _ in batch]
            outputs, scores, trajectories = bad, [0.]*len(batch), bad
            admitted = False
        else:
            trajectories = self.gpu.rollouts(batch, 'off', 'shaped', prompt)
            outputs = [o['result'] for o in trajectories]
            scores = [o['training_reward'] for o in outputs]
            admitted = True
        if self.audit_path:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open('a') as f:
                f.write(json.dumps(dict(time=time.time(), admitted=admitted,
                    candidate_sha256=hashlib.sha256(json.dumps(candidate,sort_keys=True).encode()).hexdigest(),
                    episodes=len(batch), capture_traces=capture_traces, scores=scores))+'\n')
        return EvaluationBatch(outputs=outputs, scores=scores,
                               trajectories=trajectories if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        records=[]
        for trajectory in eval_batch.trajectories:
            if 'error' in trajectory:
                records.append(dict(Feedback=trajectory['error']))
                continue
            r=trajectory['result']
            records.append({'Inputs':{'fixed_task_contract':SHAPED_INSTRUCTIONS,
                                      'editable_component':'selection strategy only'},
                'Generated Outputs':trajectory['trace'],
                'Feedback':dict(reward=r['training_reward'],pactivity_gain=r['pactivity_gain'],
                    elite_hit=r['success'],measurements=r['measurements'],termination=r['termination'],
                    reminder='The pool optimum and unmeasured labels are hidden. Generalize from the measured ledger and terminal feedback; do not memorize IDs.')})
        return {component:records for component in components_to_update}


def evaluate(gpu, label, items, strategy):
    path=ROOT/'evaluations'/f'{label}.json'
    if path.exists(): return read(path)
    outputs=gpu.rollouts(items,'off','shaped',render(strategy))
    results=[o['result'] for o in outputs]
    value=dict(label=label,strategy=strategy,outputs=outputs,episodes=len(results),
        hits=sum(r['success'] for r in results),
        mean_gain=sum(r['pactivity_gain'] for r in results)/len(results),
        mean_reward=sum(r['training_reward'] for r in results)/len(results))
    save(path,value)
    print(json.dumps(dict(event='evaluation_complete',label=label,episodes=len(results),hits=value['hits'])),flush=True)
    return value


def main():
    run=read(ROOT/'aws-run.json'); gpu=GPU(run['s3_prefix']); gpu.ready()
    prepare_runtime()
    best_path=ROOT/'gepa-best.json'
    if not best_path.exists():
        # Reserve two hours for matched final evaluations and durable archival.
        stop_at=datetime.datetime.fromisoformat(run['shutdown_timer']['shutdown_utc']).timestamp()-7200
        result=gepa.optimize(seed_candidate={'strategy':SEED},
            trainset=instances(4,81000000),valset=instances(2,91000000),
            adapter=Adapter(gpu,ROOT/'evaluation-events.jsonl'),reflection_lm=Astra(),
            reflection_prompt_template=REFLECTION,reflection_minibatch_size=3,
            candidate_selection_strategy='pareto',module_selector='round_robin',
            skip_perfect_score=False,use_merge=False,max_metric_calls=300,
            stop_callbacks=[TimeoutStopCondition(max(0,stop_at-time.time())),MaxCandidateProposalsStopper(60)],
            run_dir=str(ROOT/'gepa-run'),cache_evaluation=True,seed=20261127,
            raise_on_exception=True,track_best_outputs=True,display_progress_bar=False)
        save(best_path,dict(candidate=result.best_candidate,best_idx=result.best_idx,
            candidates=result.candidates,val_aggregate_scores=result.val_aggregate_scores,
            total_metric_calls=result.total_metric_calls,
            nominal_budget=300,reviewer='gpt-6.2-astra',reasoning_effort='low'))
    best=read(best_path)['candidate']['strategy']
    # These seeds are never used by reflection or candidate selection.
    items=instances(10,101000000)
    baseline=evaluate(gpu,'fresh-seed-baseline',items,SEED)
    optimized=evaluate(gpu,'fresh-seed-gepa',items,best)
    paired=[dict(item=b['result']['item'],
        baseline_success=b['result']['success'],gepa_success=o['result']['success'],
        reward_change=o['result']['training_reward']-b['result']['training_reward'])
        for b,o in zip(baseline['outputs'],optimized['outputs'])]
    assert all(b['result']['item']==o['result']['item'] for b,o in zip(baseline['outputs'],optimized['outputs']))
    save(ROOT/'complete.json',dict(status='complete',episodes_per_arm=50,
        baseline_hits=baseline['hits'],gepa_hits=optimized['hits'],
        mean_reward_change=optimized['mean_reward']-baseline['mean_reward'],paired=paired,
        limitation='Fresh stochastic seeds on the same five target environments; not target or scaffold generalization.'))
    gpu.request(dict(op='stop'))


if __name__=='__main__':
    try: main()
    except BaseException as exc:
        save(ROOT/'controller-interruption.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise
