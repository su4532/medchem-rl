def run():
    import fcntl
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        expected=protocol();p=ROOT/'protocol.json'
        if p.exists():assert json.loads(p.read_text())==expected
        else:save(p,expected)
        assert json.loads((ROOT/'audit/result.json').read_text())['status']=='PASS'
        assert json.loads((ROOT/'audit/audit.json').read_text())['status']=='PASS'
        assert json.loads((ROOT/'probe/template-audit.json').read_text())['full_public_content_preserved']
        endpoint=Endpoint();reviewer.prepare_runtime();transport.prepare_runtime()
        started_path=ROOT/'operations/resume-20261129/deadline.json'
        if not started_path.exists():save(started_path,dict(unix=time.time(),deadline=time.time()+12*3600))
        deadline=json.loads(started_path.read_text())['deadline']
        best_path=ROOT/'best.json'
        if not best_path.exists():
            save(ROOT/'run-status.json',dict(stage='GEPA search',started_unix=time.time(),
                train_budget_mix={'10_percent':15,'5_percent':5},validation_budget_percent=5))
            result=gepa.optimize(seed_candidate={'strategy':SEED},trainset=expected['train'],
                valset=expected['validation'],adapter=Adapter(endpoint,ROOT/'evaluation-events.jsonl'),
                reflection_lm=reviewer.Astra(),reflection_prompt_template=REFLECTION,
                reflection_minibatch_size=3,candidate_selection_strategy='pareto',module_selector='round_robin',
                skip_perfect_score=False,use_merge=False,max_metric_calls=100,
                stop_callbacks=[MaxCandidateProposalsStopper(5),TimeoutStopCondition(max(0,deadline-time.time()-6*3600))],
                run_dir=str(ROOT/'gepa-run'),cache_evaluation=True,seed=20261128,
                raise_on_exception=True,track_best_outputs=True,display_progress_bar=False)
            save(best_path,dict(candidate=result.best_candidate,best_idx=result.best_idx,
                candidates=result.candidates,val_aggregate_scores=result.val_aggregate_scores,
                total_metric_calls=result.total_metric_calls))
        best=json.loads(best_path.read_text())['candidate']['strategy']
        reports={}
        for label,strategy,items in [('baseline-5',SEED,expected['test_5']),
                ('optimized-5',best,expected['test_5']),('baseline-10',SEED,expected['test_10']),
                ('optimized-10',best,expected['test_10'])]:
            save(ROOT/'run-status.json',dict(stage=label,started_unix=time.time(),episodes_requested=len(items)))
            path=ROOT/'evaluations'/f'{label}.json'
            if path.exists():value=json.loads(path.read_text())
            else:
                outputs=endpoint.rollouts(items,'off','shaped',render(strategy))
                value=dict(strategy=strategy,outputs=outputs,**summarize(outputs));save(path,value)
            reports[label]={k:v for k,v in value.items() if k not in ('strategy','outputs')}
        save(ROOT/'complete.json',dict(status='complete',reports=reports))
        save(ROOT/'run-status.json',dict(stage='complete',finished_unix=time.time()))
        print(json.dumps(reports),flush=True)
