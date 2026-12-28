import asyncio
from collections import Counter
import importlib.util
import itertools
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import contextlib
import io

import analyze
from evaluate import SamplingOnlyBackend
from environment import Episode
from common import observation,seed_for
from provider import render

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent/'rl_overfit_p2x3_bonus30_20261206_50updates'
HAS_PARENT=(PARENT/'results/evaluations/update-025/sample-00/result.json').is_file() and (ROOT/'private/row.json').is_file()


class ConfirmationTests(unittest.TestCase):
    def test_exact_distribution_agrees_with_exhaustive_label_swaps(self):
        for differences in [[0,0,0],[1,1,1,1,1],[-1,-1,-1],[-4,12,2,1,-2,10,1,-4],[1,11,0,-2,4,10,-1,-1]]:
            values=[sum(s*d for s,d in zip(signs,differences)) for signs in itertools.product([-1,1],repeat=len(differences))]
            expected=sum(abs(v)>=abs(sum(differences)) for v in values)/len(values)
            self.assertEqual(analyze.exact_signflip(differences)['p_two_sided'],expected)

    def test_exact_eighty_pair_tail_and_degenerate_case(self):
        self.assertEqual(analyze.exact_signflip([1]*80)['p_two_sided'],2/2**80)
        self.assertEqual(analyze.exact_signflip([0]*80)['p_two_sided'],1.)

    @unittest.skipUnless(HAS_PARENT, 'Requires private P2X3 parent evidence')
    def test_fixed_seed_count_freshness_and_counterbalanced_order(self):
        pairs=json.loads((ROOT/'pairs.json').read_text());config=json.loads((ROOT/'configuration.json').read_text())
        self.assertEqual(len(pairs),80);self.assertEqual(len({x['seed'] for x in pairs}),80)
        used=set(config['selection_seeds']+config['confirmation_seeds'])
        for p in (PARENT/'results').rglob('result.json'):used.add(json.loads(p.read_text())['seed'])
        self.assertFalse(used&{x['seed'] for x in pairs})
        self.assertEqual(Counter(x['order'][0] for x in pairs),{'baseline':40,'checkpoint25':40})

    def test_training_methods_are_disabled(self):
        backend=object.__new__(SamplingOnlyBackend)
        for name in ['connect','update','save_state']:
            with self.assertRaises(RuntimeError):asyncio.run(getattr(backend,name)())

    def backend(self,directory):
        config=json.loads((ROOT/'configuration.json').read_text())
        return SamplingOnlyBackend(config,SimpleNamespace(path=Path(directory)/'usage.json',check=lambda:None))

    @unittest.skipUnless(HAS_PARENT, 'Requires private P2X3 parent evidence')
    def test_first_request_matches_parent_prompt_and_fresh_sampling_seed(self):
        class Captured(Exception):pass
        captured={}
        class Client:
            async def sample(self,**kwargs):captured.update(kwargs);raise Captured()
        with tempfile.TemporaryDirectory() as directory:
            backend=self.backend(directory);row=json.loads((ROOT/'private/row.json').read_text());data=json.loads((ROOT/'private/environment.json').read_text())
            seed=json.loads((ROOT/'pairs.json').read_text())[0]['seed']
            with self.assertRaises(Captured):asyncio.run(backend.episode(Client(),Path(directory)/'sample',seed,'snapshot',row,data))
            for label in ['base-selection','update-025']:
                old=json.loads((PARENT/'results/evaluations'/label/'sample-00/turn-000.json').read_text())
                self.assertEqual(captured['prompt'].to_ints(),old['input_ids'])
            self.assertEqual(captured['sampling_params'].seed,seed_for(seed,0)%(2**31-1))
            self.assertEqual(captured['sampling_params'].max_tokens,4096)
            self.assertEqual(captured['num_samples'],1)

    @unittest.skipUnless(HAS_PARENT, 'Requires private P2X3 parent evidence')
    def test_completed_real_episode_replays_without_any_sampling(self):
        class Client:
            async def sample(self,**kwargs):raise AssertionError('Cached replay must not sample')
        source=PARENT/'results/evaluations/update-025/sample-00'
        original=json.loads((source/'result.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/'sample';folder.mkdir()
            for path in source.glob('turn-*.json'):shutil.copy2(path,folder/path.name)
            shutil.copy2(source/'result.json',folder/'result.json')
            backend=self.backend(directory);row=json.loads((ROOT/'private/row.json').read_text());data=json.loads((ROOT/'private/environment.json').read_text())
            result,records=asyncio.run(backend.episode(Client(),folder,original['seed'],original['behavior_version'],row,data))
            self.assertEqual(result,original);self.assertEqual(len(records),original['turns'])

    def synthetic_analysis(self,missing=False):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'results').mkdir()
            plan=dict(paired_seeds=80,alpha=.05,bootstrap_repetitions=200,bootstrap_seed=7,
                      policies={k:dict(sampler=k) for k in ['baseline','checkpoint25']})
            (root/'plan.json').write_text(json.dumps(plan))
            pairs=[dict(pair=i,seed=1000+i) for i in range(80)]
            (root/'pairs.json').write_text(json.dumps(pairs))
            (root/'results/independent-replay.json').write_text(json.dumps(dict(status='pass',completed_episodes=160)))
            for pair in pairs:
                for condition,elites in [('baseline',8),('checkpoint25',10)]:
                    folder=root/'results/pairs'/f"pair-{pair['pair']:03d}"/('sample-'+condition);folder.mkdir(parents=True)
                    if missing and pair['pair']==79 and condition=='checkpoint25':continue
                    result=dict(seed=pair['seed'],behavior_version=condition,elite_count=24,measurements=58,
                                elite_recovered=elites,elite_recall_percent=elites*100/24,
                                starting_elite_recall_percent=0.,termination='budget_exhausted')
                    (folder/'result.json').write_text(json.dumps(result))
            with patch.object(analyze,'ROOT',root),contextlib.redirect_stdout(io.StringIO()):
                if missing:
                    with self.assertRaises(FileNotFoundError):analyze.main()
                    self.assertFalse((root/'results/report.json').exists())
                else:
                    analyze.main();report=json.loads((root/'results/report.json').read_text())
                    self.assertAlmostEqual(report['mean_delta_pp'],100/12)
                    self.assertEqual(report['primary_test']['p_two_sided'],2/2**80)
                    self.assertTrue(report['significant_improvement'])
                    self.assertFalse(report['significant_decline'])

    def test_full_eighty_pair_analysis_preserves_effect_and_exact_p(self):self.synthetic_analysis()
    def test_missing_confirmation_outcome_cannot_be_dropped(self):self.synthetic_analysis(missing=True)


if __name__=='__main__':unittest.main()
