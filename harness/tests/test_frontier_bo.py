import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.integrate import quad

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import frontier_bo_policy as policy
import frontier_bo as runner
from frontier_bo_report import paired_comparisons
from frontier_protocol import StopEpisode
from menu import MeasuredPool, MenuEpisode, CONTEXT_KEYS
from test_menu import data


def observation():
    return dict(terminated=False, query_count=0, remaining_budget=75, best_p_activity=7.,
        reward_state=dict(cost_per_measurement=.01),
        observed=[dict(id='initial',smiles='CCO',measurement=dict(p_activity=7.))],
        candidates=[dict(id='a',smiles='CCN'),dict(id='b',smiles='c1ccccc1')])


class BOTests(unittest.TestCase):
    def test_tanimoto_kernel_known_values_and_psd(self):
        x=np.array([[1,0,1],[1,1,0],[0,0,0]],dtype=float)
        kernel=policy.tanimoto(x,x)
        np.testing.assert_allclose(kernel,[[1,1/3,0],[1/3,1,0],[0,0,1]])
        self.assertGreaterEqual(np.linalg.eigvalsh(kernel).min(),-1e-12)

    def test_one_observation_unknown_mean_posterior(self):
        evidence,mean,variance=policy.component_posterior(np.ones((1,1)),np.array([[.5],[1.]]),np.array([7.]),1.,.1)
        np.testing.assert_allclose(mean,[7.,7.])
        np.testing.assert_allclose(variance,[1.02,.02],atol=2e-10)
        self.assertAlmostEqual(evidence,0.)

    def test_expected_improvement_against_numerical_integration(self):
        for z in (-8.,-2.,0.,2.):
            reference=quad(lambda t:(t+z)*math.exp(-.5*t*t)/math.sqrt(2*math.pi),-z,np.inf,
                           epsabs=1e-22,epsrel=1e-9)[0]
            actual=float(np.exp(policy.log_expected_improvement(np.array([z]),np.ones(1),0))[0])
            self.assertAlmostEqual(actual/reference,1.,places=6)
        self.assertTrue(np.isfinite(policy.log_expected_improvement(np.array([-100.]),np.ones(1),0))[0])

    def test_public_only_hidden_label_permutation(self):
        a=data(n=6);b=copy.deepcopy(a)
        for node in b['nodes'][1:]:node['measurement']['p_activity'] += 100
        left=StopEpisode(MenuEpisode(MeasuredPool(a),id_key='fixed',budget=75)).observation()
        right=StopEpisode(MenuEpisode(MeasuredPool(b),id_key='fixed',budget=75)).observation()
        self.assertEqual(left,right)
        self.assertEqual(policy.GPPolicy('gp-ei-cost',1).choose(left),policy.GPPolicy('gp-ei-cost',1).choose(right))

    def test_censor_bounds_are_never_imputed_as_exact(self):
        obs=observation();obs['observed'].append(dict(id='censored',smiles='CCC',measurement=dict(p_activity_upper=3.)))
        obs['query_count']=1
        a=policy.GPPolicy('gp-ei-cost',1).choose(obs)
        obs['observed'][-1]['measurement']['p_activity_upper']=300
        b=policy.GPPolicy('gp-ei-cost',1).choose(obs)
        self.assertEqual(a,b);self.assertEqual(a['diagnostics']['exact_training_ids'],['initial'])
        self.assertEqual(a['diagnostics']['censored_ignored'],1)

    def test_stop_below_cost_budget_companion_continues(self):
        with patch.object(policy,'log_expected_improvement',side_effect=lambda mean,sd,best:np.full_like(mean,math.log(.005))):
            self.assertEqual(policy.GPPolicy('gp-ei-cost',1).choose(observation())['action'],'STOP')
            self.assertIn(policy.GPPolicy('gp-ei-budget',1).choose(observation())['action'],('a','b'))
        with patch.object(policy,'log_expected_improvement',side_effect=lambda mean,sd,best:np.full_like(mean,math.log(.02))):
            self.assertNotEqual(policy.GPPolicy('gp-ei-cost',1).choose(observation())['action'],'STOP')

    def test_translation_invariance_and_posterior_weights(self):
        obs=observation();a=policy.GPPolicy('gp-ei-cost',1).choose(obs)
        obs['observed'][0]['measurement']['p_activity']+=20;obs['best_p_activity']+=20
        b=policy.GPPolicy('gp-ei-cost',1).choose(obs)
        self.assertEqual(a['action'],b['action'])
        for x,y in zip(a['diagnostics']['candidates'],b['diagnostics']['candidates']):
            self.assertAlmostEqual(x['expected_improvement'],y['expected_improvement'])
            self.assertAlmostEqual(y['mean']-x['mean'],20)
        self.assertAlmostEqual(sum(v['posterior_weight'] for v in a['diagnostics']['hyperparameters']),1.)

    def test_resume_exact_replay_and_tamper_rejection(self):
        row=dict(environment_id='test',provenance_group='group',seed=0,start_id='a',id_key='fixed',
                 task_context={k:'Synthetic assay.' for k in CONTEXT_KEYS})
        pool=MeasuredPool(data(n=3))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            first=runner.episode(root,row,'gp-ei-cost',1,pool)
            self.assertEqual(first,runner.episode(root,row,'gp-ei-cost',1,pool,replay=True))
            self.assertEqual(first,runner.episode(root,row,'gp-ei-cost',1,pool))
            path=next(root.rglob('step-000.decision.json'));value=json.loads(path.read_text())
            value['rationale']='tampered';path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'differs from replay'):
                runner.episode(root,row,'gp-ei-cost',1,pool,replay=True)

    def test_paired_comparison_keeps_environment_pairing(self):
        indices=np.array([[0,0],[0,1],[1,0],[1,1]])
        result=paired_comparisons([10.,20.],{'control':[9.,19.]},indices)[0]
        self.assertEqual(result['mean_reward_difference'],1.)
        self.assertEqual(result['paired_ci95'],[1.,1.]);self.assertEqual(result['wins'],2)

    def test_roundoff_tolerance_is_limited_to_derived_diagnostics(self):
        self.assertTrue(runner.diagnostics_equal({'mean':7.},{'mean':7.+1e-14}))
        self.assertFalse(runner.diagnostics_equal({'mean':7.},{'mean':7.+1e-5}))
        self.assertFalse(runner.diagnostics_equal({'cost':.01},{'cost':.01+1e-14}))
        self.assertFalse(runner.diagnostics_equal({'mean':float('nan')},{'mean':float('nan')}))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'step-000.decision.json'
            value=dict(action='a',rationale='Measure a.',observation={'best_p_activity':7.},diagnostics={'mean':7.})
            path.write_text(json.dumps(value))
            rounded=copy.deepcopy(value);rounded['diagnostics']['mean']+=1e-14
            runner.compare_or_save(path,rounded,True)
            for field,replacement in [('action','b'),('rationale','Changed'),('observation',{'best_p_activity':8.})]:
                changed=copy.deepcopy(rounded);changed[field]=replacement
                with self.assertRaises(ValueError):runner.compare_or_save(path,changed,True)


if __name__=='__main__':unittest.main()
