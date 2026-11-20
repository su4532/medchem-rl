import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from scipy.stats import norm
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import frontier_bo_acquisition_policy as policy
import frontier_bo_acquisition as runner
from test_frontier_bo import observation
from test_menu import data
from menu import MeasuredPool,CONTEXT_KEYS


class AcquisitionTests(unittest.TestCase):
    def test_mixture_pi_matches_weighted_tail_integrals(self):
        means=np.array([[1.,2.],[3.,4.]]);variances=np.array([[.25,1.],[2.,.5]]);weights=[.2,.8]
        expected=.2*norm.sf((2.3-means[0])/np.sqrt(variances[0]))+.8*norm.sf((2.3-means[1])/np.sqrt(variances[1]))
        np.testing.assert_allclose(np.exp(policy.mixture_log_pi(means,variances,weights,2.3)),expected)
        np.testing.assert_allclose(np.exp(policy.mixture_log_pi(means,variances,[0.,1.],2.3)),norm.sf((2.3-means[1])/np.sqrt(variances[1])))

    def test_ei_control_and_cost_gate(self):
        from frontier_bo_policy import GPPolicy
        obs=observation()
        for seed in (1,2,3):
            old=GPPolicy('gp-ei-cost',seed).choose(obs)
            new=policy.MixturePolicy('binary-ei',seed).choose(obs)
            self.assertEqual(old['action'],new['action'])
        for config in policy.CONFIGS:
            result=policy.MixturePolicy(config,1).choose(obs)
            if result['action']!='STOP':
                d=next(d for d in result['diagnostics']['candidates'] if d['id']==result['action'])
                self.assertGreater(d['expected_improvement'],.01)
                self.assertLessEqual(len(result['rationale'].split()),60)

    def test_pi_translation_invariance(self):
        obs=observation();a=policy.MixturePolicy('multiscale-pi01',1).choose(obs)
        obs['best_p_activity']+=10;obs['observed'][0]['measurement']['p_activity']+=10
        b=policy.MixturePolicy('multiscale-pi01',1).choose(obs)
        self.assertEqual(a['action'],b['action'])
        for x,y in zip(a['diagnostics']['candidates'],b['diagnostics']['candidates']):self.assertAlmostEqual(x['acquisition_score'],y['acquisition_score'])

    def test_replay_and_score_tampering(self):
        row=dict(environment_id='test',provenance_group='group',seed=0,start_id='a',id_key='fixed',
                 task_context={k:'Synthetic assay.' for k in CONTEXT_KEYS})
        pool=MeasuredPool(data(n=3))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=runner.episode(root,row,'multiscale-pi01',1,pool)
            self.assertEqual(a,runner.episode(root,row,'multiscale-pi01',1,pool,True))
            p=next(root.rglob('step-000.decision.json'));v=json.loads(p.read_text())
            v['diagnostics']['candidates'][0]['acquisition_score']+=1e-14;p.write_text(json.dumps(v))
            self.assertEqual(a,runner.episode(root,row,'multiscale-pi01',1,pool,True))
            v['diagnostics']['candidates'][0]['acquisition_score']+=.01;p.write_text(json.dumps(v))
            with self.assertRaises(ValueError):runner.episode(root,row,'multiscale-pi01',1,pool,True)


if __name__=='__main__':unittest.main()
