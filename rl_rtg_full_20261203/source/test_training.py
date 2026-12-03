"""Offline lifecycle tests with real environment transitions and a fake provider."""
import asyncio
import copy
import gzip
import json
from pathlib import Path
import tempfile
import time
import unittest

from environment import Episode, digest, save
from prepare import split_groups
from train import Capped, Experiment, Meter, ROOT, aggregate, campaign_order, freeze, load_panel, read


def panel_fixture(path):
    rows = []
    for j, eid in enumerate(['train-a', 'train-b', 'val', 'test']):
        data = dict(environment_id=eid,
            nodes=[dict(id=str(i), smiles=f'fixture-{eid}-{i}', measurement=dict(p_activity=9. if i >= 78 else 5., relation='=')) for i in range(80)],
            edges=[dict(source='0', target=str(i)) for i in range(1, 80)])
        filename = f'{eid}.json.gz'; path.mkdir(exist_ok=True)
        (path/filename).write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
        rows.append(dict(environment_id=eid, target=eid, provenance_group=eid, start_id='0', id_key=eid,
                         total_budget=4, public_context={}, file=filename, sha256=digest(path/filename)))
    save(path/'manifest.json', dict(environments=rows))
    save(path/'splits.json', dict(train=['train-a', 'train-b'], validation=['val'], test=['test']))
    save(path/'diagnostics.json', dict(unreachable=[]))


class FakeBackend:
    """Private-label scripted policy for test fixtures only, never a model result."""
    zero = False
    crash_update = False
    calls = []

    def __init__(self, config, meter): self.config, self.meter, self.policy = config, meter, 0
    async def connect(self, checkpoint=None):
        self.policy = int(checkpoint.split('//')[1]) if checkpoint else 0
        return dict(fake_provider=True)
    async def save_state(self, name): return f'fake://{self.policy}'
    async def sampler(self): return self.policy
    async def sampler_at(self, checkpoint): return int(checkpoint.split('//')[1])
    async def batch(self, client, folder, seeds, version, row, data):
        results, records = [], []
        for seed in seeds:
            self.meter.reserve(10); self.meter.settle(10, 2)
            ep = Episode(row, data)
            chosen = ['78', '79', '1'] if not self.zero and (client > 0 or seed % 2) else ['1', '2', '3']
            if not self.zero and client > 0 and seed % 2 == 0: chosen = ['78', '1', '2']
            immediate, turns = [], []
            for assay_index, node in enumerate(chosen):
                previous = ep.score()['training_reward']
                turns.extend([dict(fixture=True, assay_index=assay_index, turn=assay_index*2), dict(fixture=True, assay_index=assay_index, turn=assay_index*2+1)])
                ep.step(dict(action='branch', branch_compound_id=ep.to_id['0'], exact_jumps=1, rationale='Fixture branch.'))
                ep.step(dict(action='assay', compound_id=ep.to_id[node], rationale='Fixture measurement.'))
                immediate.append(ep.score()['training_reward']-previous)
            result = dict(environment_id=row['environment_id'], seed=seed, immediate_rewards=immediate, **ep.score())
            save(folder/f'seed-{seed}.json', result)
            results.append(result); records.append(turns)
            self.calls.append(row['environment_id'])
        return results, records
    async def update(self, episodes, advantages, folder):
        if self.crash_update: raise RuntimeError('Simulated lost optimizer reply')
        if not any(a != 0 for lane in advantages for a in lane): raise AssertionError('Zero-advantage update')
        self.policy += 1
    async def close(self, success): pass


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.base = Path(self.tmp.name)
        self.panel = self.base/'panel'; panel_fixture(self.panel)
        self.config = read(ROOT/'multicampaign.json')
        self.config.update(max_groups=2, target_updates=2, group_size=2, eval_repeats=2,
                           eval_every_groups=1, baseline_repeats=2, zero_signal_patience=2, campaign_prefix=[], wall_hours=4, max_sample_calls=4000, max_completion_tokens=2000000, recover_pending_from_checkpoint=False, probe_environment_ids=['val'], force_validation_on_resume=False)
        self.run = self.base/'run'
        FakeBackend.zero = False; FakeBackend.crash_update = False; FakeBackend.calls = []
    def tearDown(self): self.tmp.cleanup()
    def experiment(self): return Experiment(self.run, self.panel, self.config, FakeBackend)

    def test_training_validation_best_checkpoint_and_final_test(self):
        experiment = self.experiment(); result = asyncio.run(experiment.train())
        self.assertEqual(result['updates'], 2)
        self.assertEqual(result['status'], 'target_updates')
        self.assertEqual(result['best']['checkpoint'], 'fake://1')  # tie retains earlier
        self.assertNotIn('test', FakeBackend.calls)
        metrics = [read(p) for p in (self.run/'training').glob('*/metrics.json')]
        self.assertEqual({m['environment_id'] for m in metrics}, {'train-a', 'train-b'})
        for m in metrics:
            self.assertAlmostEqual(sum(a for lane in m['advantages'] for a in lane), 0)
        final = asyncio.run(self.experiment().test())
        self.assertEqual(final['recall_change_pp'], 25)
        self.assertIn('test', FakeBackend.calls)
        before = len(FakeBackend.calls)
        self.assertEqual(asyncio.run(self.experiment().test()), final)
        self.assertEqual(before, len(FakeBackend.calls))

    def test_completed_resume_performs_no_more_sampling_or_updates(self):
        result = asyncio.run(self.experiment().train()); before = len(FakeBackend.calls)
        resumed = asyncio.run(self.experiment().train())
        self.assertEqual(resumed, result); self.assertEqual(len(FakeBackend.calls), before)

    def test_group_cap_and_zero_signal_are_not_reported_as_successful_updates(self):
        FakeBackend.zero = True
        result = asyncio.run(self.experiment().train())
        self.assertEqual(result['updates'], 0)
        self.assertEqual(result['status'], 'no_signal')
        self.assertEqual(result['best']['label'], 'base')

    def test_call_cap_persists_across_resume(self):
        self.config['max_sample_calls'] = 3
        result = asyncio.run(self.experiment().train())
        self.assertEqual(result['status'], 'capped')
        self.assertEqual(read(self.run/'usage.json')['sample_calls'], 3)
        resumed = asyncio.run(self.experiment().train())
        self.assertEqual(resumed['status'], 'capped')
        self.assertEqual(read(self.run/'usage.json')['sample_calls'], 3)

    def test_uncertain_optimizer_attempt_blocks_blind_resume(self):
        FakeBackend.crash_update = True
        with self.assertRaises(RuntimeError): asyncio.run(self.experiment().train())
        self.assertTrue((self.run/'pending-update.json').exists())
        with self.assertRaisesRegex(RuntimeError, 'Uncommitted optimizer'): self.experiment()

    def test_frozen_config_drift_rejected(self):
        self.experiment(); self.config['max_groups'] += 1
        with self.assertRaisesRegex(ValueError, 'drift'): self.experiment()

    def test_data_and_split_tampering_rejected(self):
        m = read(self.panel/'manifest.json'); p = self.panel/m['environments'][0]['file']
        p.write_bytes(p.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError, 'Changed input'): load_panel(self.panel)

    def test_cross_split_target_and_smiles_rejected(self):
        m = read(self.panel/'manifest.json'); m['environments'][2]['target'] = 'train-a'
        save(self.panel/'manifest.json', m)
        with self.assertRaisesRegex(ValueError, 'Cross-split target'): load_panel(self.panel)

    def test_meter_reserves_concurrent_output_and_persists_deadline(self):
        path = self.base/'meter.json'; c = dict(self.config, max_completion_tokens=20)
        meter = Meter(path, c); meter.reserve(10); meter.reserve(10)
        with self.assertRaises(Capped): meter.reserve(1)
        meter.settle(10, 2)
        restarted = Meter(path, c)
        self.assertEqual(restarted.state['completion_tokens'], 12)
        restarted.state['started_at'] = time.time()-c['wall_hours']*3600-1; save(path, restarted.state)
        with self.assertRaises(Capped): Meter(path, c).check()

    def test_inflight_operation_respects_wall_clock(self):
        meter = Meter(self.base/'timeout.json', self.config)
        meter.state['started_at'] = time.time()-self.config['wall_hours']*3600+.01
        async def slow(): await asyncio.sleep(.1)
        with self.assertRaises(Capped): asyncio.run(meter.wait(slow()))

    def test_smoke_validation_limit_does_not_reduce_final_test(self):
        self.config.update(validation_campaign_limit=1, eval_repeats=1, test_eval_repeats=2)
        experiment = self.experiment()
        experiment.splits['validation'] = ['val', 'train-b']
        experiment.splits['test'] = ['test', 'train-a']
        val = asyncio.run(experiment.evaluate('validation', 'smoke-val', 'fake://0'))
        test = asyncio.run(experiment.evaluate('test', 'explicit-test', 'fake://0'))
        self.assertEqual(val['episodes'], 1)
        self.assertEqual(test['episodes'], 4)

    def test_schedule_reproducible_and_aggregate_equal_environment_weight(self):
        self.assertEqual(campaign_order(['a','b','c'], 3), campaign_order(['c','b','a'], 3))
        a = dict(environment_id='a', elite_recall_percent=100, starting_elite_recall_percent=0,
                 within_episode_recall_change_pp=100, elite_recovered=2, training_reward=1,
                 pactivity_gain=4, measurements=4, success=True, termination='budget_exhausted')
        b = dict(a, environment_id='b', elite_recall_percent=0, training_reward=0, success=False)
        self.assertEqual(aggregate([a, a, a, b])['mean_elite_recall_percent'], 50)

    def test_real_panel_leakage_checks_and_split_counts(self):
        rows, pools, splits = load_panel(ROOT/'panel')
        self.assertEqual([len(splits[s]) for s in ['train','validation','test']], [100,10,10])
        prior = read(ROOT.parent/'rl_elite/panel/manifest.json')['environments']
        old_targets = {r['target'] for r in prior}
        self.assertFalse(old_targets & {rows[e]['target'] for s in ['validation','test'] for e in splits[s]})


if __name__ == '__main__': unittest.main()
