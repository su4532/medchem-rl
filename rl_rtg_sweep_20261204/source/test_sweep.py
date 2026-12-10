"""Sweep controls, budget correctness, sparse rewards and safe continuation tests."""
import asyncio
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

from environment import Episode,save
from common import observation
from credit import turn_advantages
from train import ROOT,read,configured_rows,unreachable_training,load_panel,validate_config
from test_recall import fixture
from test_training import panel_fixture
from provider import advance,Backend

sys.path.insert(0,str(ROOT))
import sweep


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.c=read(ROOT/'configs/10pct_low_lr.json')

    def test_all_configs_clean_parent_common_schedule_and_no_heldout(self):
        plan=read(ROOT/'sweep-plan.json');rows,pools,splits=load_panel(ROOT/'panel')
        self.assertEqual(len(plan['candidates']),7)
        self.assertEqual(plan['initial_checkpoint'],read(ROOT/'queue-plan.json')['initial_checkpoint'])
        self.assertEqual(len(set(plan['screen_campaigns'])),16)
        self.assertTrue(set(plan['screen_campaigns'])<=set(splits['train']))
        self.assertFalse(set(splits['test'])&set(splits['retired_original_test']))
        for item in plan['candidates']:
            c=read(ROOT/item['config']);validate_config(c)
            self.assertEqual(c['campaign_prefix'],plan['screen_campaigns'])
            active=configured_rows(rows,pools,c)
            self.assertFalse(set(plan['screen_campaigns'])&unreachable_training(active,pools,splits['train']))

    def test_budget_rounding_start_included_and_task_consistent(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);panel_fixture(p);rows,pools,_=load_panel(p)
            active=configured_rows(rows,pools,self.c)
            self.assertEqual(rows['train-a']['total_budget'],4)
            self.assertEqual(active['train-a']['total_budget'],8)
            self.assertEqual(active['train-a']['additional_assays'],7)
            ep=Episode(active['train-a'],pools['train-a']);obs=observation(ep,[],'elite_recall')
            self.assertIn('allowance is 8',obs['task'])
            self.assertNotIn('floor(0.05*N)',obs['task'])

    def test_terminal_credit_differs_from_rtg_and_std_scale_is_finite(self):
        r=[dict(environment_id='e',immediate_rewards=[1,0]),dict(environment_id='e',immediate_rewards=[0,1])]
        episodes=[[dict(turn=0,assay_index=0),dict(turn=1,assay_index=1)]]*2
        rtg,_=turn_advantages(r,episodes)
        terminal,_=turn_advantages(r,episodes,assignment='terminal')
        self.assertEqual(terminal,[[0,0],[0,0]])
        self.assertEqual(rtg,[[0,-1],[0,1]])
        standardized,_=turn_advantages(r,episodes,normalization='std')
        self.assertEqual(standardized,[[0,-2],[0,2]])

    def test_sparse_auxiliary_is_bounded_telescopes_and_does_not_change_metric(self):
        row,data=fixture();data=copy.deepcopy(data)
        # Exact potencies with an early improvement below the elite threshold.
        values={'a':4.,'b':5.,'c':6.,'d':8.}
        for n in data['nodes']:
            if n['id'] in values:n['measurement']=dict(p_activity=values[n['id']],relation='=')
        ep=Episode(row,data);aux=[];elite=[]
        for target in ['b','c','d']:
            branch=dict(action='branch',branch_compound_id=ep.to_id[row['start_id']],exact_jumps=ep.cache.get(row['start_id'],{}).get(target,1),rationale='Fixture choice.')
            # Choose any measured branch shell that contains target.
            pair=next((o['compound_id'],k) for o in ep.options() for k in o['available_exact_jumps'] if target in ep.shell(ep.to_node[o['compound_id']],k))
            branch.update(branch_compound_id=pair[0],exact_jumps=pair[1])
            b=dict(ended_with_eos=True,text=json.dumps(branch));advance(ep,b,[],0,.05)
            self.assertEqual(b['immediate_reward'],0)
            rec=dict(ended_with_eos=True,text=json.dumps(dict(action='assay',compound_id=ep.to_id[target],rationale='Fixture assay.')))
            advance(ep,rec,[],0,.05);aux.append(rec['auxiliary_immediate_reward']);elite.append(rec['elite_immediate_reward'])
        self.assertGreater(aux[0],0);self.assertEqual(elite[0],0)
        self.assertAlmostEqual(sum(aux),.05)
        self.assertAlmostEqual(sum(elite),ep.score()['training_reward'])
        self.assertEqual(ep.score()['elite_recovered'],1)

    def test_baseline_keys_separate_budget_and_prompt_but_not_training_lr(self):
        c=self.c
        self.assertEqual(sweep.baseline_key(c),sweep.baseline_key(dict(c,learning_rate=1e-5)))
        self.assertNotEqual(sweep.baseline_key(c),sweep.baseline_key(dict(c,assay_budget_percent=5)))
        self.assertNotEqual(sweep.baseline_key(c),sweep.baseline_key(dict(c,strategy_hint='Explore.')))

    def test_final_retention_protects_best_and_inherited_paths(self):
        with tempfile.TemporaryDirectory() as d:
            from train import Meter
            b=Backend(self.c,Meter(Path(d)/'usage.json',self.c))
            b.owned=[dict(path='tinker://own/weights/'+str(i),kind='state',model_id='own',deleted=False) for i in range(3)]
            b.owned.append(dict(path='tinker://own/sampler_weights/last',state='tinker://own/weights/2',kind='sampler',model_id='own',deleted=False))
            selected=b.owned[0]['path']
            self.assertEqual(len(b.retention_candidates({selected,'tinker://inherited/weights/zero'})),0)
            deleted=b.retention_candidates({selected,'tinker://inherited/weights/zero'},final=True)
            self.assertEqual(len(deleted),3)
            self.assertNotIn(selected,{r['path'] for r in deleted})

    def test_archival_preserves_raw_bytes_and_keeps_metrics_for_diagnostics(self):
        import tarfile
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);save(run/'progress.json',dict(status='epoch_complete'))
            folder=run/'training/group-000'
            save(folder/'metrics.json',dict(optimizer_step=True))
            save(folder/'sample-00/turn-000.json',dict(example='private wire evidence'))
            original=(folder/'sample-00/turn-000.json').read_bytes()
            sweep.compact_completed_screen(run)
            self.assertFalse((folder/'sample-00/turn-000.json').exists())
            self.assertTrue((folder/'metrics.json').exists())
            with tarfile.open(folder/'wire-evidence.tar.gz','r:gz') as tar:
                self.assertEqual(tar.extractfile('sample-00/turn-000.json').read(),original)
            sweep.compact_completed_screen(run)

    def test_cached_baseline_rejects_wrong_inference_before_copy(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'Baseline inference mismatch'):
                sweep.cache_baseline(Path(d),self.c,{},Path(d),dict(self.c,strategy_hint='Different.'))


    def test_promotion_rewinds_optimizer_point_and_discards_later_rollouts(self):
        plan=read(ROOT/'sweep-plan.json')
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);screen=base/'screen';dest=base/'promotion';screen.mkdir()
            best=dict(checkpoint='tinker://own/weights/best',label='group-008',validation_recall_percent=12.)
            save(screen/'progress.json',dict(best=best,checkpoint='tinker://own/weights/final',completed_groups=16,updates=13,last_validated_group=16,status='epoch_complete',initial_checkpoint=plan['initial_checkpoint']))
            save(screen/'sampler-paths.json',{plan['initial_checkpoint']:plan['initial_sampler'],best['checkpoint']:'tinker://own/sampler_weights/best'})
            for g in range(16):save(screen/'training'/f'group-{g:03d}'/'metrics.json',dict(updates=g+1))
            for label in ['base-validation','group-008']:save(screen/'evaluations'/label/'summary.json',dict(test_fixture=True))
            config=sweep.prepare_promotion(screen,dest,self.c,plan)
            p=read(dest/'progress.json')
            self.assertEqual(p['completed_groups'],8);self.assertEqual(p['updates'],8)
            self.assertEqual(p['checkpoint'],best['checkpoint'])
            self.assertFalse((dest/'training/group-008').exists())
            self.assertTrue((dest/'training/group-007').is_symlink())
            self.assertGreater(config['max_groups'],16)


if __name__=='__main__':unittest.main()
