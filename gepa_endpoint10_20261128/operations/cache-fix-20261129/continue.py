"""Correct GEPA train/validation cache collisions without changing model calls.

Keep the original search evidence. Re-score admitted proposals on the actual
validation items, rebuild Pareto bookkeeping with upstream GEPA, and continue
the remaining proposal allowance. Earlier proposal ancestry remains historical;
this is a corrected continuation, not a claim of a clean original search.
"""
import copy
import fcntl
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time
import traceback

OP=Path(__file__).resolve().parent
ROOT=OP.parents[1]
spec=importlib.util.spec_from_file_location('output_limit_recovery',ROOT/'operations/resume-20261129/resume.py')
recovery=importlib.util.module_from_spec(spec);spec.loader.exec_module(recovery)
ex=recovery.ex;tr=recovery.tr
from gepa.core.state import GEPAState, EvaluationCache, ValsetEvaluation
from gepa.core.data_loader import ListDataLoader
from gepa.core.adapter import EvaluationBatch
from gepa.strategies.instruction_proposal import InstructionProposalSignature
from gepa.utils.stop_condition import MaxCandidateProposalsStopper, TimeoutStopCondition, FileStopper

read=recovery.read
save=ex.save


def digest(candidate):
    return hashlib.sha256(json.dumps(candidate,sort_keys=True).encode()).hexdigest()


def candidates():
    old=GEPAState.load(str(ROOT/'gepa-run'))
    assert old.i==2 and len(old.program_candidates)==3
    calls=sorted((ROOT/'reviewer-calls').glob('*/response.json'),key=lambda p:p.stat().st_mtime)
    assert len(calls)>=4
    fourth=calls[3]
    candidate={'strategy':InstructionProposalSignature.output_extractor(read(fourth)['text'])['new_instruction']}
    request=read(fourth.parent/'request.json')['input_text']
    parent_text=request.split('```',2)[1].strip()
    parent=next(i for i,c in enumerate(old.program_candidates) if c['strategy']==parent_text)
    events=[json.loads(line) for line in (ROOT/'evaluation-events.jsonl').read_text().splitlines()]
    child=next(e for e in reversed(events) if e['candidate_sha256']==digest(candidate) and e['capture_traces'])
    before=next(e for e in reversed(events[:events.index(child)])
                if e['candidate_sha256']==digest(old.program_candidates[parent]) and e['capture_traces'])
    assert child['episodes']==before['episodes']==3 and sum(child['scores'])>sum(before['scores'])
    return old,old.program_candidates+[candidate],parent,before,child


def offline_audit():
    assert read(ROOT/'protocol.json')==ex.protocol()
    old,cs,parent,before,child=candidates()
    # Reproduce the actual hazard using upstream cache/list-loader behavior.
    train=ListDataLoader([{'split':'train','budget':10}]);val=ListDataLoader([{'split':'validation','budget':5}])
    cache=EvaluationCache();cache.put({'strategy':'audit'},0,train.fetch([0])[0],9.)
    cached,_=cache.get_batch({'strategy':'audit'},list(val.all_ids()))
    assert cached[0].output!=val.fetch([0])[0]
    # Exercise the official optimizer end to end with caching disabled.
    class Adapter:
        propose_new_texts=None
        def __init__(self):self.calls=[]
        def evaluate(self,batch,candidate,capture_traces=False):
            self.calls.append((copy.deepcopy(batch),dict(candidate)))
            scores=[(9. if candidate['strategy']=='child' else 1.) if x['split']=='train' else 2. for x in batch]
            return EvaluationBatch(outputs=copy.deepcopy(batch),scores=scores,
                trajectories=copy.deepcopy(batch) if capture_traces else None)
        def make_reflective_dataset(self,candidate,eval_batch,components_to_update):
            return {'strategy':[{'Inputs':x,'Feedback':'audit'} for x in eval_batch.trajectories]}
    class Quiet:
        def log(self,*args,**kwargs):pass
    adapter=Adapter()
    result=ex.gepa.optimize(seed_candidate={'strategy':'seed'},trainset=train.items,valset=val.items,
        adapter=adapter,reflection_lm=lambda prompt:'```\nchild\n```',reflection_minibatch_size=1,
        skip_perfect_score=False,use_merge=False,max_metric_calls=10,cache_evaluation=False,
        stop_callbacks=[MaxCandidateProposalsStopper(1)],display_progress_bar=False,logger=Quiet())
    assert result.val_aggregate_scores==[2.,2.]
    assert any(batch==val.items and c['strategy']=='child' for batch,c in adapter.calls)
    endpoint=ex.Endpoint();checked=0
    for p in (ROOT/'episodes').glob('*/episode.json'):
        value=read(p);request=read(p.parent/'turn-000/request.json')
        recovered=recovery.reconstruct(endpoint,value['result']['item'],request['strategy'])
        assert recovered is not None and recovered[1]==value
        checked+=1
    mismatches=[]
    expected=read(ROOT/'protocol.json')['validation']
    for ci,candidate in enumerate(old.program_candidates):
        for index,item in enumerate(expected):
            entry=old.evaluation_cache.get(candidate,index)
            if entry is not None and entry.output.get('item')!=item:
                mismatches.append({'candidate_index':ci,'validation_index':index,
                    'expected_item':item,'cached_item':entry.output.get('item'),'cached_score':entry.score})
    assert any(x['candidate_index']==1 and x['validation_index']==4 for x in mismatches)
    report={'status':'PASS','upstream_cache_collision_reproduced':True,
        'official_optimizer_without_cache_evaluates_real_validation':True,
        'original_completed_episodes_replayed_identically':checked,'live_model_calls':0,
        'mismatched_cache_entries':mismatches,'original_validation_rankings_invalid':True,
        'fourth_proposal_training_gate_verified':True,'frozen_protocol_unchanged':True}
    save(OP/'audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='mismatched_cache_entries'}),flush=True)


def install_transport():
    source=inspect.getsource(tr.call)
    old="deadline_path=ROOT/'started.json'"
    assert source.count(old)==1
    updated=source.replace(old,"deadline_path=ROOT/'operations/cache-fix-20261129/deadline.json'")
    path=OP/'transport_call.py';path.write_text(updated)
    namespace=dict(tr.__dict__);exec(compile(updated,str(path),'exec'),namespace)
    tr.call=namespace['call']
    ex.Endpoint.episode=recovery.recovered_episode


class GuardedAstra(ex.reviewer.Astra):
    def __call__(self,prompt):
        text=prompt if isinstance(prompt,str) else json.dumps(prompt,ensure_ascii=False)
        path=self.directory/hashlib.sha256(text.encode()).hexdigest()/'response.json'
        if not path.exists() and len(list(self.directory.glob('*/response.json')))>=5:
            raise RuntimeError('Original five-reviewer-proposal allowance reached')
        return super().__call__(prompt)


def set_status(stage,**kwargs):
    value={'stage':stage,'updated_unix':time.time(),'corrected_continuation':str(OP),**kwargs}
    save(OP/'run-status.json',value);save(ROOT/'run-status.json',value)


def run():
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert read(OP/'audit.json')['status']=='PASS'
        assert read(ROOT/'protocol.json')==ex.protocol()
        deadline=read(OP/'deadline.json')['deadline'];assert deadline>time.time()
        install_transport();ex.reviewer.prepare_runtime();tr.prepare_runtime()
        endpoint=ex.Endpoint();protocol=read(ROOT/'protocol.json');run_dir=OP/'gepa-run';run_dir.mkdir(exist_ok=True)
        old,cs,parent,before,child=candidates()
        lineage={'source_protocol_sha256':recovery.sha(ROOT/'protocol.json'),
            'source_state_sha256':recovery.sha(ROOT/'gepa-run/gepa_state.bin'),
            'source_path':str(ROOT/'gepa-run'),'cache_evaluation':False,
            'repair':'Re-evaluate each admitted candidate on all ten actual 5% validation items; rebuild scores/frontiers with upstream GEPAState.',
            'earlier_proposal_ancestry':'Preserved from original search affected by cache collision; not a clean retrospective GEPA run.',
            'model_sampling_reward_items_unchanged':True,'remaining_new_reviewer_calls':1,
            'max_total_reviewer_calls':5,'deadline_unchanged':deadline,
            'continuation_source_sha256':recovery.sha(Path(__file__))}
        lineage_path=OP/'lineage.json'
        if lineage_path.exists():assert read(lineage_path)==lineage
        else:save(lineage_path,lineage)
        if not (run_dir/'gepa_state.bin').exists():
            evaluations=[]
            for i,candidate in enumerate(cs):
                set_status('Repairing 5% validation',candidate_index=i,candidates=len(cs))
                path=OP/'validation'/f'candidate-{i}.json'
                if path.exists():value=read(path)
                else:
                    outputs=endpoint.rollouts(protocol['validation'],'off','shaped',ex.render(candidate['strategy']))
                    assert [o['result']['item'] for o in outputs]==protocol['validation']
                    value={'candidate':candidate,'outputs':outputs,**ex.summarize(outputs)};save(path,value)
                assert value['candidate']==candidate
                assert [o['result']['item'] for o in value['outputs']]==protocol['validation']
                evaluations.append(ValsetEvaluation(outputs_by_val_id={j:o['result'] for j,o in enumerate(value['outputs'])},
                    scores_by_val_id={j:o['result']['training_reward'] for j,o in enumerate(value['outputs'])},
                    objective_scores_by_val_id=None))
            state=GEPAState(cs[0],evaluations[0],track_best_outputs=True,evaluation_cache=None)
            state.i=3;state.num_full_ds_evals=len(cs)
            state.total_num_evals=len(list((ROOT/'episodes').glob('*/episode.json')))
            for i in range(1,len(cs)):
                parents=old.parent_program_for_candidate[i] if i<len(old.program_candidates) else [parent]
                state.update_state_with_new_program(parents,cs[i],evaluations[i],str(run_dir),state.total_num_evals)
            state.full_program_trace=copy.deepcopy(old.full_program_trace)+[{
                'i':3,'selected_program_candidate':parent,'subsample_scores':before['scores'],
                'new_subsample_scores':child['scores'],'new_program_idx':3,
                'recovery_note':'Fourth proposal passed recorded training gate; actual validation recomputed after graceful stop.'}]
            state.adapter_state=copy.deepcopy(old.adapter_state)
            assert state.is_consistent();state.save(str(run_dir))
            save(OP/'state-rebuild.json',{'completed_unix':time.time(),'proposals_already_generated':4,
                'metric_calls_accounted':state.total_num_evals,'candidates':len(cs),'cache_enabled':False,
                'validation_means':[sum(e.scores_by_val_id.values())/len(e.scores_by_val_id) for e in evaluations]})
        best_path=OP/'best.json'
        if not best_path.exists():
            set_status('GEPA search with corrected validation')
            result=ex.gepa.optimize(seed_candidate={'strategy':ex.SEED},trainset=protocol['train'],
                valset=protocol['validation'],adapter=ex.Adapter(endpoint,OP/'evaluation-events.jsonl'),
                reflection_lm=GuardedAstra(),reflection_prompt_template=ex.REFLECTION,
                reflection_minibatch_size=3,candidate_selection_strategy='pareto',module_selector='round_robin',
                skip_perfect_score=False,use_merge=False,max_metric_calls=100,
                stop_callbacks=[MaxCandidateProposalsStopper(5),FileStopper(str(OP/'STOP')),
                    TimeoutStopCondition(max(0,deadline-time.time()-6*3600))],
                run_dir=str(run_dir),cache_evaluation=False,seed=20261128,
                raise_on_exception=True,track_best_outputs=True,display_progress_bar=False)
            save(best_path,{'candidate':result.best_candidate,'best_idx':result.best_idx,
                'candidates':result.candidates,'val_aggregate_scores':result.val_aggregate_scores,
                'total_metric_calls':result.total_metric_calls})
        best=read(best_path)['candidate']['strategy'];reports={}
        for label,strategy,items in [('baseline-5',ex.SEED,protocol['test_5']),('optimized-5',best,protocol['test_5']),
                ('baseline-10',ex.SEED,protocol['test_10']),('optimized-10',best,protocol['test_10'])]:
            set_status(label,episodes_requested=len(items))
            path=OP/'evaluations'/f'{label}.json'
            if path.exists():value=read(path)
            else:
                outputs=endpoint.rollouts(items,'off','shaped',ex.render(strategy))
                assert [o['result']['item'] for o in outputs]==items
                value={'strategy':strategy,'outputs':outputs,**ex.summarize(outputs)};save(path,value)
            reports[label]={k:v for k,v in value.items() if k not in ('strategy','outputs')}
        save(OP/'complete.json',{'status':'complete','reports':reports,'lineage':lineage})
        set_status('complete');print(json.dumps(reports),flush=True)


if __name__=='__main__':
    try:
        if '--audit' in sys.argv:offline_audit()
        else:run()
    except BaseException as exc:
        save(OP/'interruption.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc(),'unix':time.time()})
        raise
