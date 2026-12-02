"""Oracle GEPA overfit search and same-pool paired repeats. Defaults to preflight."""
import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback
from common import ROOT, REPO, canonical, instances, load_panel, read, summarize, validate_strategy
from environment import INSTRUCTIONS, digest, save
from endpoint import Endpoint

sys.path.insert(0,str(REPO/'gepa_strategy_20261127/vendor/python'))
import gepa
from gepa.core.adapter import EvaluationBatch
from gepa.utils.stop_condition import MaxCandidateProposalsStopper, TimeoutStopCondition

REFLECTION='''You are optimizing ONLY a reusable chemical selection strategy for a frozen Inkling policy.
This is a deliberate ONE-TRAINING-ENVIRONMENT OVERFIT sanity check, not generalization.
Current strategy:
<curr_param>

Training traces and terminal evaluator feedback:
<side_info>

Maximize the fraction of distinct pool-wide exact elites recovered under the fixed 10% assay allowance.
Each additional recovered elite matters. Keep objective, budget, actions, schema, history and termination unchanged.
You have privileged access below to ALL recorded assay values, structures, and graph edges for this training pool.
Use the complete table to diagnose missed elites, misleading analogs and practical branch/shell choices.
Target-specific structure-activity and route heuristics are allowed for this explicit overfit check.
Distill them into chemical selection instructions the policy can execute from its public observations.
Do not output compound-ID answer lists, an elite SMILES lookup table, unmeasured numerical assay values,
or the hidden numeric optimum/cutoff. The table and labels are teacher-only; never pretend the policy assayed them.
Do not tell the policy to stop at a first hit. It should use the fixed allowance to recover multiple elites.
Write a chemical experiment-selection strategy of at most 6000 characters.
Output exactly one fenced block without a language identifier, containing only the new strategy.
'''


def reflection_template():
    from oracle_context import oracle_context
    return REFLECTION+'\nPRIVILEGED_TRAINING_ORACLE_BEGIN\n'+canonical(oracle_context())+'\nPRIVILEGED_TRAINING_ORACLE_END\n'



class Adapter:
    propose_new_texts=None
    def __init__(self,endpoint):
        self.endpoint=endpoint

    def evaluate(self,batch,candidate,capture_traces=False):
        try:
            strategy=validate_strategy(candidate['strategy'])
        except (KeyError,ValueError) as exc:
            failures=[dict(candidate_format_rejection=True,error=str(exc)) for _ in batch]
            return EvaluationBatch(outputs=failures,scores=[0.]*len(batch),
                                   trajectories=failures if capture_traces else None)
        values=self.endpoint.rollouts(batch,strategy)
        return EvaluationBatch(outputs=[v['result'] for v in values],
            scores=[v['result']['elite_recall_percent']/100 for v in values],
            trajectories=values if capture_traces else None)

    def make_reflective_dataset(self,candidate,eval_batch,components_to_update):
        records=[]
        for value in eval_batch.trajectories:
            if value.get('candidate_format_rejection'):
                records.append({'Feedback':value['error']});continue
            result=value['result']
            if result['item']['split']!='train':
                raise ValueError('Only training traces may reach the reviewer')
            # Send each acquired structure/measurement once rather than repeating growing
            # ledgers and candidate menus at every turn. Original inputs remain on disk.
            public_trace=[]
            for step in value['trace']:
                obs=step['observation']
                entry=dict(stage=obs.get('stage'),action=step.get('action'),error=step.get('error'))
                if step.get('action') is None:
                    entry['rejected_response_excerpt']=step.get('response','')[:1000]
                if obs.get('stage')=='selection':
                    entry['selected_branch']=obs.get('selected_branch')
                    entry['available_candidate_count']=len(obs.get('available_choices',[]))
                public_trace.append(entry)
            first=value['trace'][0]['observation']
            ledger=value.get('public_final_ledger',value['trace'][-1]['observation'].get('assay_history',[]))
            records.append({'Inputs':{'fixed_task_contract':INSTRUCTIONS,'editable_component':'selection strategy',
                                      'public_assay_context':first.get('assay_context')},
                'Generated Outputs':dict(acquired_measurement_ledger=ledger,decisions=public_trace,
                    reflection_view='Complete acquired ledger once and decision actions/rationales; repeated menus omitted; original raw model I/O retained privately'),
                'Feedback':{k:result[k] for k in ('elite_recall_percent','starting_elite_recall_percent',
                    'within_episode_recall_change_pp','elite_recovered','elite_count','measurements','total_budget','termination')}})
        return {component:records for component in components_to_update}


def fingerprint(config):
    paths=list((ROOT/'source').glob('*.py'))+list((ROOT/'panel').rglob('*.json'))+list((ROOT/'panel').rglob('*.gz'))
    paths += [ROOT/'configuration.json',ROOT/'seed-strategy.txt',ROOT/'reviewer-settings.json',ROOT/'reviewer-model-catalog.json',ROOT/'launch.sh']
    paths += list(ROOT.glob('requirements-*.lock.txt'))
    paths += [ROOT/'run-five-rounds.sh']
    # Upstream GEPA and Codex helpers are reused read-only and pinned by digest.
    paths += list((REPO/'gepa_strategy_20261127/vendor/python/gepa').rglob('*.py'))
    paths += [REPO/'harness/isolated_codex.py']
    return dict(config=config,sha256={str(p.relative_to(REPO)):digest(p) for p in sorted(paths)},
        coordinator_versions={n:importlib.metadata.version(n) for n in ('openai-codex','numpy','jinja2')})


def freeze(run_dir,config):
    run_dir.mkdir(parents=True,exist_ok=True)
    value=fingerprint(config);path=run_dir/'experiment.json'
    if path.exists() and read(path)!=value:
        raise RuntimeError('Frozen source/config/data/dependency drift; restore original inputs')
    save(path,value)


def preflight():
    from environment import Episode
    from oracle_context import oracle_context
    rows,pools=load_panel();splits=read(ROOT/'panel/splits.json')
    assert splits['intentional_overlap'] is True
    assert splits['train']==splits['validation']==splits['test'] and len(splits['train'])==1
    eid=splits['train'][0];row=rows[eid];data=pools[eid]
    parent=read(REPO/'gepa_elite_recall5_20261202_v2/panel/splits.json')
    assert eid in parent['train'] and eid not in parent['validation']+parent['test']
    ep=Episode(row,data);starting=ep.score()
    assert row['total_budget']==len(data['nodes'])//10 and row['additional_budget']==row['total_budget']-1
    certificate=read(ROOT/'panel/full-recovery-certificates.private.json')[eid]
    for step in certificate['route']:
        ep.step(dict(action='branch',branch_compound_id=ep.to_id[step['branch_node_id']],
                     exact_jumps=step['exact_jumps'],rationale='Replay the private certificate.'))
        ep.step(dict(action='assay',compound_id=ep.to_id[step['node_id']],rationale='Measure the certified endpoint.'))
    assert ep.score()['elite_recall_percent']==100 and len(ep.measured)<=row['total_budget']
    oracle=oracle_context();assert len(oracle['compounds'])==len(data['nodes'])
    assert len(oracle['undirected_edges'])==len(data['edges'])
    assert len(reflection_template())<read(ROOT/'configuration.json')['reviewer_max_prompt_characters']//2
    report=dict(status='PASS',scope='one training environment; deliberate same-pool overfit',
        split_sizes={k:1 for k in ('train','validation','test')},compounds=len(data['nodes']),
        graph_edges=len(data['edges']),elite_count=starting['elite_count'],
        starting_elite_recall_percent=starting['starting_elite_recall_percent'],total_budget=row['total_budget'],
        new_assays=row['additional_budget'],certificate_new_assays=certificate['new_assays'],
        teacher_context_characters=len(canonical(oracle)),assay_budget_percent=10,
        model_calls=0,held_out_environments_used=0)
    save(ROOT/'preflight.json',report);return report


def search(run_dir,config):
    from reviewer import Astra
    if (run_dir/'test').exists():
        raise RuntimeError('Final test has started; further search is disabled for this run')
    freeze(run_dir,config)
    selected=run_dir/'selected.json'
    if selected.exists():
        return read(selected)
    splits=read(ROOT/'panel/splits.json')
    endpoint=Endpoint(config,run_dir/'search','search')
    train=instances(splits['train'],config['train_repeats'],201000000,'train')
    validation=instances(splits['validation'],config['validation_repeats'],211000000,'validation')
    seed=read_strategy()
    remaining=endpoint.meter.value['started']+3600*config['search_wall_hours']-time.time()
    if remaining<=0:
        endpoint.meter.check()
    result=gepa.optimize(seed_candidate={'strategy':seed},trainset=train,valset=validation,
        adapter=Adapter(endpoint),reflection_lm=Astra(run_dir/'reviewer',config),
        reflection_prompt_template=reflection_template(),reflection_minibatch_size=config['reflection_minibatch_size'],
        candidate_selection_strategy='pareto',module_selector='round_robin',skip_perfect_score=False,
        use_merge=False,max_metric_calls=config['max_metric_calls'],run_dir=str(run_dir/'gepa'),
        stop_callbacks=[MaxCandidateProposalsStopper(config['max_proposals']),TimeoutStopCondition(remaining)],
        cache_evaluation=False,seed=config['seed'],raise_on_exception=True,track_best_outputs=True,
        display_progress_bar=False)
    # Earliest maximum explicitly retains the base prompt on ties.
    best=max(range(len(result.val_aggregate_scores)),key=lambda i:result.val_aggregate_scores[i])
    value=dict(status='search_complete',strategy=validate_strategy(result.candidates[best]['strategy']),
        best_idx=best,validation_elite_recall_percent=100*result.val_aggregate_scores[best],
        base_validation_elite_recall_percent=100*result.val_aggregate_scores[0],
        validation_change_pp=100*(result.val_aggregate_scores[best]-result.val_aggregate_scores[0]),
        candidates=result.candidates,val_aggregate_scores=result.val_aggregate_scores,
        metric_calls=result.total_metric_calls,test_evaluated=False,config_sha256=digest(ROOT/'configuration.json'))
    save(selected,value)
    # Report both starting/final recall and signed changes, with per-environment denominators.
    for label,strategy in [('base',seed),('selected',value['strategy'])]:
        outputs=endpoint.rollouts(validation,strategy)
        save(run_dir/f'validation-{label}.json',summarize([v['result'] for v in outputs]))
    return value


def read_strategy():
    return validate_strategy((ROOT/'seed-strategy.txt').read_text().strip())


def final_test(run_dir,config):
    freeze(run_dir,config)
    selected=read(run_dir/'selected.json')
    path=run_dir/'test-comparison.json'
    if path.exists():
        return read(path)
    splits=read(ROOT/'panel/splits.json');endpoint=Endpoint(config,run_dir/'test','test')
    items=instances(splits['test'],config['test_repeats'],221000000,'test')
    outputs={}
    for label,strategy in [('base',read_strategy()),('selected',selected['strategy'])]:
        values=endpoint.rollouts(items,strategy)
        outputs[label]=[v['result'] for v in values]
        save(run_dir/f'test-{label}.json',dict(summary=summarize(outputs[label]),episodes=outputs[label]))
    comparisons={}
    for cohort,ids in [('overfit_same_training_pool',splits['test'])]:
        base=summarize([r for r in outputs['base'] if r['environment_id'] in ids])
        best=summarize([r for r in outputs['selected'] if r['environment_id'] in ids])
        comparisons[cohort]=dict(base=base,selected=best,
            selected_minus_base_recall_pp=best['final_elite_recall_percent']-base['final_elite_recall_percent'])
    paired=[]
    for a,b in zip(outputs['base'],outputs['selected'],strict=True):
        assert a['item']==b['item']
        paired.append(dict(item=a['item'],base_elite_recall_percent=a['elite_recall_percent'],
                           selected_elite_recall_percent=b['elite_recall_percent'],
                           change_pp=b['elite_recall_percent']-a['elite_recall_percent']))
    result=dict(status='complete',cohorts=comparisons,paired=paired,
        limitations='Four paired stochastic repeats on the same one pool used for optimization and teacher oracle access. Different seeds only; deliberate overfit, no held-out environment or generalization claim.')
    save(path,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('preflight','wire-audit','search','test'),nargs='?',default='preflight')
    parser.add_argument('--run-dir',type=Path,default=ROOT.parent.parent/'gepa-elite-recall-runs/oracle-overfit-20261202')
    args=parser.parse_args();config=read(ROOT/'configuration.json');run_dir=args.run_dir.resolve()
    if args.command=='preflight':
        print(json.dumps(preflight()));return
    if args.command=='wire-audit':
        from reviewer import audit
        print(json.dumps(audit(run_dir/'wire-audit')));return
    from reviewer import require_isolation
    require_isolation();preflight();run_dir.mkdir(parents=True,exist_ok=True)
    with (run_dir/'owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            value=search(run_dir,config) if args.command=='search' else final_test(run_dir,config)
            print(json.dumps(value))
        except BaseException as exc:
            save(run_dir/'interruption.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
            raise


if __name__=='__main__':
    main()
