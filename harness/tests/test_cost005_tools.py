import asyncio
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numeric_tool_protocol as old
import cost005_tool_protocol as new
import cost005_tool_benchmark as runner

ROWS = json.loads((Path(__file__).resolve().parents[1] / 'clean-frontier-20261113/manifest.private.json').read_text())['environments']
ROW = ROWS['bindingdb_patents_14b3d1aef11e2dac__b0ef757cd1fa']


class CostTests(unittest.TestCase):
    def test_recorded_trajectory_cost_and_checkpoint(self):
        ep = new.CleanContextEpisode(ROW)
        old_ep = old.CleanContextEpisode(ROW)
        rewards = []
        for count, action in enumerate([130, 83, 63], 1):
            before = ep.observation()['best_p_activity']
            transition = ep.step({'action': action})
            old_ep.step({'action': action})
            rewards.append(transition['reward'])
            self.assertEqual(transition['assay_cost'], .005)
            self.assertAlmostEqual(transition['reward'], ep.observation()['best_p_activity'] - before - .005)
            self.assertEqual(ep.observation()['reward_state']['assay_cost_paid'], .005 * count)
            self.assertEqual(ep.numeric_by_opaque, old_ep.numeric_by_opaque)
            self.assertEqual(ep.observation()['candidates'], old_ep.observation()['candidates'])
        self.assertAlmostEqual(sum(rewards), .717393759822969)
        self.assertAlmostEqual(ep.evaluation()['net_reward'], .717393759822969)
        self.assertEqual(ep.evaluation()['assay_cost_paid'], .015)
        saved = ep.inner.state()
        restored = new.Cost005StopEpisode.restore(ep.inner.pool, saved)
        self.assertEqual(restored.observation(), ep.inner.observation())
        self.assertEqual(restored.evaluation(), ep.inner.evaluation())
        with self.assertRaises(ValueError):
            new.Cost005StopEpisode.restore(ep.inner.pool, old_ep.inner.state())
        self.assertEqual(ep.step({'action': 'STOP'})['reward'], 0)
        self.assertAlmostEqual(ep.evaluation()['net_reward_curve_0_to_budget'][-1], .717393759822969)

    def test_censored_measurement_and_invalid_reselection(self):
        ep = new.CleanContextEpisode(ROW)
        for action in [130, 83, 63]: ep.step({'action': action})
        before = ep.state()
        with self.assertRaises(new.InvalidToolCall): ep.step({'action': 63})
        self.assertEqual(before, ep.state())
        best = ep.observation()['best_p_activity']
        result = ep.step({'action': 59})
        self.assertEqual(result['reward'], -.005)
        self.assertEqual(ep.observation()['best_p_activity'], best)
        self.assertIsNone(ep.observation()['observed'][-1]['measurement']['p_activity'])
        self.assertEqual(ep.evaluation()['assay_cost_paid'], .02)

    def test_budget_exhaustion_and_immediate_stop(self):
        ep = new.CleanContextEpisode(ROW)
        ep.step({'action': 'STOP'})
        self.assertEqual(ep.evaluation()['net_reward'], 0)
        self.assertEqual(ep.evaluation()['assay_cost_paid'], 0)
        ep = new.CleanContextEpisode(ROW)
        total = 0
        while not ep.observation()['terminated']:
            total += ep.step({'action': ep.observation()['candidates'][0]['id']})['reward']
        metrics = ep.evaluation()
        self.assertEqual(metrics['query_count'], 75)
        self.assertEqual(metrics['assay_cost_paid'], .375)
        self.assertAlmostEqual(total, metrics['net_reward'])

    def test_context_cleanup_preserves_real_conditions(self):
        a = old.public_input(old.CleanContextEpisode(ROW).observation(), ROW['all_references'])
        b = new.public_input(new.CleanContextEpisode(ROW).observation(), ROW['all_references'])
        context = b['original_prompt']['assay_context']['context']
        self.assertNotIn('scope', context)
        self.assertNotIn('assay_conditions', context)
        self.assertEqual(context['assay_description'], a['original_prompt']['assay_context']['context']['assay_description'])
        for value in ['Reported pH: 7; Reported temperature (°C): 25',
                      'PRMT5:MEP50 complex inhibition in presence of 2 uM methylthioadenosine (MTA).']:
            raw = dict(scope='boilerplate', assay_conditions=value)
            self.assertEqual(new.clean_context(raw), dict(assay_conditions=value))
        raw = dict(assay_conditions=new.CONDITION_PLACEHOLDERS[0] + ' Reviewed source context: IRE1 D688N residues 547-977.')
        self.assertEqual(new.clean_context(raw), dict(assay_conditions='IRE1 D688N residues 547-977.'))


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_runner_replay_preserves_charge_and_input(self):
        calls = []
        async def policy(public, step):
            calls.append(public)
            count = public['assay_cost']['assays_used']
            if count == 3:
                return dict(calls=[dict(name='stop', arguments=dict(rationale='Stop here.'))])
            return dict(calls=[dict(name='assay', arguments=dict(compound_id=[130, 83, 63][count], rationale='Test this analog.'))])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);config = dict(provider='codex', references='all')
            result = await runner.episode(root, ROW, 'gpt-6-luna', 1, config, policy=policy)
            self.assertEqual(result['status'], 'complete')
            self.assertAlmostEqual(result['metrics']['net_reward'], .717393759822969)
            self.assertEqual(result, await runner.episode(root, ROW, 'gpt-6-luna', 1, config, policy=policy))
            self.assertEqual(len(calls), 4)
            self.assertEqual([v['assay_cost']['total_cost'] for v in calls], [0, .005, .01, .015])


if __name__ == '__main__': unittest.main()
