def run():
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert read(OP/'audit.json')['status']=='PASS'
        assert read(ROOT/'protocol.json')==ex.protocol()
        deadline=read(OP/'deadline.json')['deadline'];assert deadline>time.time()
        preflight()
        endpoint=ex.Endpoint();protocol=read(ROOT/'protocol.json');run_dir=OP/'gepa-run';run_dir.mkdir(exist_ok=True)
        old,cs,parent,before,child=candidates()
        lineage={'source_protocol_sha256':recovery.sha(ROOT/'protocol.json'),
            'source_state_sha256':recovery.sha(ROOT/'gepa-run/gepa_state.bin'),
            'source_path':str(ROOT/'gepa-run'),'cache_evaluation':False,
            'repair':'Re-evaluate each admitted candidate on all ten actual 5% validation items; rebuild scores/frontiers with upstream GEPAState.',
            'earlier_proposal_ancestry':'Preserved from original search affected by cache collision; not a clean retrospective GEPA run.',
            'model_sampling_reward_items_unchanged':True,'remaining_new_reviewer_calls':1,
            'max_total_reviewer_calls':5,'restart_deadline':deadline,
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
                    TimeoutStopCondition(max(0,deadline-time.time()-11*3600))],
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
