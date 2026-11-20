import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import frontier_bo_policy as old
import frontier_bo_v2_policy as policy
import frontier_bo_v2 as runner
from frontier_protocol import StopEpisode
from menu import MeasuredPool, MenuEpisode, CONTEXT_KEYS
from test_menu import data
from test_frontier_bo import observation


class V2Tests(unittest.TestCase):
    def test_sparse_count_kernel_values_psd_and_integer_powers(self):
        vectors=[{1:2,2:1},{1:1,3:1},{}, {1:2,2:2,3:1}]
        k=policy.sparse_tanimoto(vectors,vectors)
        self.assertAlmostEqual(k[0,1],2/5)
        np.testing.assert_equal(np.diag(k),np.ones(4))
        for power in (1,2,4): self.assertGreaterEqual(np.linalg.eigvalsh(k**power).min(),-1e-12)
        from frontier_bo_policy import tanimoto
        dense=np.array([[2,1,0],[1,0,1],[0,0,0],[2,2,1]])
        np.testing.assert_allclose(k,tanimoto(dense,dense))

    def test_binary_control_exactly_matches_original_actions_and_predictions(self):
        obs=observation()
        for seed in range(3):
            a=old.GPPolicy('gp-ei-cost',seed).choose(obs);b=policy.MixturePolicy('binary-m1',seed).choose(obs)
            self.assertEqual(a['action'],b['action'])
            self.assertEqual(a['diagnostics']['candidates'],b['diagnostics']['candidates'])

    def test_stop_multiplier_is_applied_prospectively(self):
        with patch.object(old,'log_expected_improvement',side_effect=lambda mean,sd,best:np.full_like(mean,math.log(.03))):
            self.assertNotEqual(policy.MixturePolicy('binary-m2',1).choose(observation())['action'],'STOP')
            self.assertEqual(policy.MixturePolicy('binary-m4',1).choose(observation())['action'],'STOP')

    def test_hidden_labels_do_not_affect_policy_or_fingerprints(self):
        a=data(n=6);b=copy.deepcopy(a)
        for node in b['nodes'][1:]: node['measurement']['p_activity']+=100
        x=StopEpisode(MenuEpisode(MeasuredPool(a),id_key='fixed',budget=75)).observation()
        y=StopEpisode(MenuEpisode(MeasuredPool(b),id_key='fixed',budget=75)).observation()
        self.assertEqual(x,y)
        p=policy.MixturePolicy('multiscale-m1',1);q=policy.MixturePolicy('multiscale-m1',1)
        self.assertEqual(p.choose(x),q.choose(y))
        visible={v['smiles'] for v in x['observed']+x['candidates']}
        self.assertLessEqual({k[1] for k in p.cache},visible)
        self.assertLessEqual(set(p.binary.cache),visible)

    def test_mixture_ei_is_componentwise_not_gaussian_moment_match(self):
        obs=observation();p=policy.MixturePolicy('multiscale-m1',2);d=p.choose(obs)['diagnostics']
        weights=np.array([v['posterior_weight'] for v in d['hyperparameters']])
        self.assertEqual(len(weights),108);self.assertAlmostEqual(weights.sum(),1.)
        # With one assay all REML evidences agree. Independently integrate each component EI.
        all_ei=[]
        for h in d['hyperparameters']:
            if h['representation'].startswith('binary'):
                a=p.binary.fingerprint(obs['observed'][0]['smiles']);b=p.binary.fingerprint(obs['candidates'][0]['smiles'])
                similarity=old.tanimoto(a[None,:],b[None,:])[0,0]
            else:
                radius=int(h['representation'][-1])
                similarity=policy.sparse_tanimoto([p.fingerprint(obs['observed'][0]['smiles'],radius)],
                                                  [p.fingerprint(obs['candidates'][0]['smiles'],radius)])[0,0]
            variance=2*h['signal_sd']**2*(1-similarity**h['power'])+2*h['noise_sd']**2+old.SETTINGS['jitter']
            all_ei.append(math.sqrt(variance)/math.sqrt(2*math.pi))
        self.assertAlmostEqual(d['candidates'][0]['expected_improvement'],float(weights@all_ei),places=9)

    def test_translation_invariance_and_censor_omission(self):
        obs=observation();obs['observed'].append(dict(id='c',smiles='CCC',measurement=dict(p_activity_upper=2.)))
        a=policy.MixturePolicy('count-m2',1).choose(obs)
        obs['observed'][0]['measurement']['p_activity']+=10;obs['best_p_activity']+=10
        obs['observed'][1]['measurement']['p_activity_upper']=1000
        b=policy.MixturePolicy('count-m2',1).choose(obs)
        self.assertEqual(a['action'],b['action'])
        for x,y in zip(a['diagnostics']['candidates'],b['diagnostics']['candidates']):
            self.assertAlmostEqual(x['expected_improvement'],y['expected_improvement'])
            self.assertAlmostEqual(y['mean']-x['mean'],10.)
        self.assertEqual(a['diagnostics']['censored_ignored'],1)

    def test_replay_resume_and_tampering(self):
        row=dict(environment_id='test',provenance_group='group',seed=0,start_id='a',id_key='fixed',
                 task_context={k:'Synthetic assay.' for k in CONTEXT_KEYS})
        pool=MeasuredPool(data(n=3))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);first=runner.episode(root,row,'multiscale-m2',1,pool)
            self.assertEqual(first,runner.episode(root,row,'multiscale-m2',1,pool,True))
            self.assertEqual(first,runner.episode(root,row,'multiscale-m2',1,pool))
            path=next(root.rglob('step-000.decision.json'));value=json.loads(path.read_text())
            value['observation']['best_p_activity']+=1;path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'differs from replay'):
                runner.episode(root,row,'multiscale-m2',1,pool,True)


if __name__=='__main__': unittest.main()
