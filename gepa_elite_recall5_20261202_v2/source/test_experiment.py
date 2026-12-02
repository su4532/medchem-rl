"""Offline contract, isolation, actual GEPA acceptance and episode-resume checks."""
import asyncio
import copy
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from common import ROOT, canonical, load_panel, messages, read, summarize
from endpoint import Endpoint, Meter, Limits
from environment import Episode, INSTRUCTIONS, InvalidAction
from run import Adapter, REFLECTION, gepa, preflight


async def scripted(request):
    obs=json.loads(request['messages'][1]['content'])
    if obs['stage']=='branch':
        option=obs['branch_options'][0]
        action=dict(action='branch',branch_compound_id=option['compound_id'],
                    exact_jumps=option['available_exact_jumps'][0],rationale='Follow a legal measured branch.')
    else:
        action=dict(action='assay',compound_id=obs['available_choices'][0]['compound_id'],
                    rationale='Test the next available analog.')
    return dict(text=canonical(action),ended_with_eos=True,output_tokens=20,raw=dict(scripted=True))


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.data=load_panel()
        cls.splits=read(ROOT/'panel/splits.json')
        cls.config=read(ROOT/'configuration.json')

    def test_frozen_panel_and_full_graph_certificates(self):
        self.assertEqual(preflight()['added_test_full_recovery_certificates'],10)

    def test_public_task_and_unpurchased_labels(self):
        eid=self.splits['train'][0];row=self.rows[eid];data=self.data[eid]
        original=Episode(row,data);changed=copy.deepcopy(data)
        for n in changed['nodes']:
            if n['id']!=row['start_id']:
                n['measurement']['p_activity']=100.
        alternate=Episode(row,changed)
        self.assertEqual(original.observation(),alternate.observation())
        msg=messages(original.observation(),'Account for assay costs and steric penalties.')
        self.assertTrue(msg[0]['content'].endswith(INSTRUCTIONS))
        self.assertIn('floor(0.10*N)',canonical(msg))
        self.assertNotIn('floor(0.05*N)',canonical(msg))
        self.assertNotIn('elite_count',canonical(msg))
        self.assertNotIn('measured_node_ids',canonical(msg))
        self.assertNotIn('AGENTS.md',canonical(msg))

    def test_display_does_not_measure_or_unlock(self):
        eid=self.splits['train'][0];ep=Episode(self.rows[eid],self.data[eid])
        start=ep.measured[:];option=ep.options()[0]
        ep.step(dict(action='branch',branch_compound_id=option['compound_id'],
                     exact_jumps=option['available_exact_jumps'][0],rationale='Inspect a legal shell.'))
        candidates=ep.observation()['available_choices']
        self.assertTrue(candidates);self.assertEqual(ep.measured,start)
        with self.assertRaises(InvalidAction):
            ep.step(dict(action='assay',compound_id=0,rationale='Try an invalid endpoint.'))
        self.assertEqual(ep.measured,start)

    def test_legal_episode_replay_without_model_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            endpoint=Endpoint(self.config,Path(tmp),fake=scripted)
            item=dict(environment_id=self.splits['train'][0],seed=71,repeat=0,split='train')
            first=endpoint.rollouts([item],'Use acquired chemistry.')
            calls=endpoint.meter.value['calls']
            second=endpoint.rollouts([item],'Use acquired chemistry.')
            self.assertEqual(first,second);self.assertEqual(calls,endpoint.meter.value['calls'])
            r=first[0]['result']
            self.assertEqual(r['termination'],'budget_exhausted')
            self.assertEqual(r['measurements'],r['total_budget'])
            self.assertAlmostEqual(r['elite_recall_percent'],100*r['elite_recovered']/r['elite_count'])

    def test_split_gate_rejects_test_in_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            endpoint=Endpoint(self.config,Path(tmp),fake=scripted)
            item=dict(environment_id=self.splits['test'][0],seed=1,repeat=0,split='test')
            with self.assertRaisesRegex(ValueError,'Split gate'):
                endpoint.rollouts([item],'Use acquired chemistry.')
            self.assertEqual(endpoint.meter.value['calls'],0)

    def test_infrastructure_error_is_interruption_and_not_zero_reward(self):
        calls=[]
        async def failing(request):
            calls.append(request);raise ConnectionError('synthetic disconnect')
        with tempfile.TemporaryDirectory() as tmp:
            endpoint=Endpoint(self.config,Path(tmp),fake=failing)
            item=dict(environment_id=self.splits['train'][0],seed=82,repeat=0,split='train')
            with self.assertRaises(ConnectionError):
                endpoint.rollouts([item],'Use acquired chemistry.')
            with self.assertRaisesRegex(RuntimeError,'Uncertain sampling'):
                endpoint.rollouts([item],'Use acquired chemistry.')
            self.assertEqual(len(calls),1)
            self.assertFalse(list(Path(tmp).glob('episodes/*/episode.json')))

    def test_batch_stops_queued_episodes_after_infrastructure_failure(self):
        calls=[]
        async def failing(request):
            calls.append(request);raise ConnectionError('synthetic disconnect')
        with tempfile.TemporaryDirectory() as tmp:
            endpoint=Endpoint(dict(self.config,concurrency=1),Path(tmp),fake=failing)
            items=[dict(environment_id=e,seed=100+i,repeat=0,split='train') for i,e in enumerate(self.splits['train'][:5])]
            with self.assertRaises(ConnectionError):
                endpoint.rollouts(items,'Use acquired chemistry.')
            self.assertEqual(len(calls),1)
            self.assertEqual(endpoint.meter.value['calls'],1)

    def test_token_cap_persisted_and_not_reset_on_resume(self):
        config=dict(self.config,max_search_completion_tokens=4096)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'usage.json';meter=Meter(path,config,'search');meter.reserve()
            with self.assertRaises(Limits):
                Meter(path,config,'search').reserve()

    def test_macro_summary_and_signed_changes(self):
        def result(eid,recall,elites):
            return dict(environment_id=eid,elite_count=elites,elite_recovered=recall*elites/100,
                total_budget=10,starting_elite_recall_percent=0.,elite_recall_percent=recall,
                within_episode_recall_change_pp=recall,success=recall>0,measurements=10,termination='budget_exhausted')
        out=summarize([result('a',100,1),result('b',0,20),result('b',0,20)])
        self.assertEqual(out['final_elite_recall_percent'],50)
        self.assertEqual(out['starting_elite_recall_percent'],0)
        self.assertEqual(out['recall_change_pp'],50)

    def test_reviewer_receives_training_only(self):
        adapter=Adapter(None)
        from gepa.core.adapter import EvaluationBatch
        trajectory=dict(result=dict(item=dict(split='validation')),trace=[])
        with self.assertRaisesRegex(ValueError,'Only training'):
            adapter.make_reflective_dataset({},EvaluationBatch(outputs=[],scores=[],trajectories=[trajectory]),['strategy'])

    def test_reflection_ledger_once_and_private_fields_omitted(self):
        from gepa.core.adapter import EvaluationBatch
        r=dict(item=dict(split='train'),elite_recall_percent=50.,starting_elite_recall_percent=0.,
            within_episode_recall_change_pp=50.,elite_recovered=1,elite_count=2,measurements=3,total_budget=3,
            termination='budget_exhausted',unmeasured_elite_ids=['PRIVATE_SENTINEL'])
        ledger=[dict(compound_id=1,smiles='CC',measurement=dict(p_activity=5.,relation='='))]
        trajectory=dict(result=r,public_final_ledger=ledger,
            trace=[dict(observation=dict(stage='branch',assay_context={},assay_history=ledger,
                branch_options=[dict(compound_id=1,available_exact_jumps=[1])],unmeasured_labels='PRIVATE_SENTINEL'),
                action=dict(action='branch',branch_compound_id=1,exact_jumps=1,rationale='Follow measured chemistry.'),
                response='original output',error=None)])
        records=Adapter(None).make_reflective_dataset({},EvaluationBatch(outputs=[r],scores=[.5],trajectories=[trajectory]),['strategy'])
        generated=records['strategy'][0]['Generated Outputs']
        self.assertEqual(generated['acquired_measurement_ledger'],ledger)
        self.assertNotIn('PRIVATE_SENTINEL',canonical(records))
        self.assertNotIn('assay_history',canonical(generated))

    def test_real_gepa_mutation_selection_cache_resume(self):
        class FakeEndpoint:
            def __init__(self):
                self.calls=0
            def rollouts(self,batch,strategy):
                self.calls+=1
                score=75. if 'improved' in strategy else 10.
                return [dict(result=dict(environment_id=str(i),item=dict(split='train'),
                    elite_recall_percent=score,starting_elite_recall_percent=0.,within_episode_recall_change_pp=score,
                    elite_recovered=3 if score==75 else 1,elite_count=4,measurements=10,total_budget=10,
                    termination='budget_exhausted'),trace=[dict(observation={'public':'measured data'},response='choice')]) for i in batch]
        endpoint=FakeEndpoint();adapter=Adapter(endpoint);reviews=[]
        def reflect(prompt):
            self.assertIn('ONLY a reusable chemical selection strategy',prompt)
            reviews.append(prompt);return '```\nimproved reusable chemical strategy\n```'
        with tempfile.TemporaryDirectory() as tmp:
            kwargs=dict(seed_candidate={'strategy':'seed'},trainset=list(range(8)),valset=list(range(3)),
                adapter=adapter,reflection_lm=reflect,reflection_prompt_template=REFLECTION,
                reflection_minibatch_size=2,skip_perfect_score=False,use_merge=False,
                max_metric_calls=14,run_dir=tmp,cache_evaluation=True,seed=1,raise_on_exception=True,
                display_progress_bar=False)
            value=gepa.optimize(**kwargs)
            self.assertEqual(value.best_candidate['strategy'],'improved reusable chemical strategy')
            self.assertEqual(value.val_aggregate_scores[value.best_idx],.75)
            before=len(reviews)
            resumed=gepa.optimize(**kwargs)
            self.assertEqual(resumed.best_candidate,value.best_candidate)
            self.assertEqual(resumed.total_metric_calls,value.total_metric_calls)
            self.assertEqual(len(reviews),before)

    def test_full_search_test_lifecycle_fake_provider_and_resume(self):
        import endpoint as endpoint_module
        import reviewer
        import run
        # Real GEPA and coordinator with compact synthetic worlds, never test policy calls.
        rows,pools={},{}
        for eid in self.rows:
            rows[eid]=dict(self.rows[eid],start_id='m0',total_budget=3,additional_budget=2)
            pools[eid]=dict(environment_id=eid,
                nodes=[dict(id=f'm{i}',smiles=f'fixture-{eid}-{i}',
                    measurement=dict(p_activity=10. if i==1 else 0.,relation='=')) for i in range(30)],
                edges=[dict(source='m0',target=f'm{i}') for i in range(1,30)])
        config=dict(self.config,max_metric_calls=60,max_proposals=1,validation_repeats=1,test_repeats=1)
        def make_endpoint(c,d,phase):
            return Endpoint(c,d,phase,fake=scripted)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(endpoint_module,'load_panel',return_value=(rows,pools)), \
                patch.object(run,'Endpoint',side_effect=make_endpoint), \
                patch.object(reviewer,'Astra',return_value=lambda p:'```\nImproved chemical strategy.\n```'):
            directory=Path(tmp)
            first=run.search(directory,config)
            self.assertFalse(first['test_evaluated'])
            self.assertFalse((directory/'test').exists())
            before=read(directory/'search/usage.json')['calls']
            self.assertEqual(run.search(directory,config),first)
            self.assertEqual(read(directory/'search/usage.json')['calls'],before)
            tested=run.final_test(directory,config)
            self.assertEqual(set(tested['cohorts']),{'all','original','added_full_recovery'})
            self.assertEqual(len(tested['paired']),20)
            before=read(directory/'test/usage.json')['calls']
            self.assertEqual(run.final_test(directory,config),tested)
            self.assertEqual(read(directory/'test/usage.json')['calls'],before)
            with self.assertRaisesRegex(RuntimeError,'further search is disabled'):
                run.search(directory,config)
            with self.assertRaisesRegex(RuntimeError,'drift'):
                run.freeze(directory,dict(config,temperature=.1))


if __name__=='__main__':
    unittest.main()
