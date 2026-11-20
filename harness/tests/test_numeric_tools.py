import asyncio
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compact_tool_protocol as old
import numeric_tool_protocol as new
import numeric_tool_benchmark as runner

ROWS = json.loads((Path(__file__).resolve().parents[1] / 'clean-frontier-20261113/manifest.private.json').read_text())['environments']
ROW = next(iter(ROWS.values()))


class NumericIdentityTests(unittest.TestCase):
    def test_mapping_is_stable_bijective_and_supports_large_environments(self):
        ids = ['opaque-' + str(i) for i in range(1608)]
        a = new.numeric_mapping('environment', 'secret', ids)
        self.assertEqual(a, new.numeric_mapping('environment', 'secret', reversed(ids)))
        self.assertEqual(set(a.values()), set(range(1, 1609)))
        self.assertNotEqual(a, new.numeric_mapping('different-environment', 'secret', ids))

    def test_public_state_only_changes_identity(self):
        a, b = old.CleanContextEpisode(ROW), new.CleanContextEpisode(ROW)
        ha, hb = [], []
        mapping = dict(b.numeric_by_opaque)
        for index in range(3):
            x, y = old.public_input(a.observation(), ROW['all_references'], ha), new.public_input(b.observation(), ROW['all_references'], hb)
            for entry in x['available_choices'] + x['assay_history']:
                entry['id'] = mapping[entry['id']]
            self.assertEqual(x, y)
            self.assertEqual(mapping, b.numeric_by_opaque)
            action = a.observation()['candidates'][0]['id']
            a.step({'action': action}); b.step({'action': mapping[action]})
            ha.append(dict(decision=index+1, action=action, rationale='Compare this substitution.'))
            hb.append(dict(decision=index+1, action=mapping[action], rationale='Compare this substitution.'))
            self.assertEqual(a.evaluation(), b.evaluation())
        a.step({'action': 'STOP'}); b.step({'action': 'STOP'})
        self.assertEqual(a.evaluation(), b.evaluation())

    def test_numeric_ids_cannot_unlock_unmeasured_neighbors(self):
        b = new.CleanContextEpisode(ROW)
        initial = {r['id'] for r in b.observation()['candidates']}
        measured = b.observation()['observed'][0]['id']
        hidden = set(b.opaque_by_numeric) - initial - {measured}
        self.assertTrue(hidden)
        before = b.state()
        for action in [measured, next(iter(hidden)), 0, -1, 100000, True, 1.0, str(next(iter(initial)))]:
            with self.subTest(action=action):
                with self.assertRaises(new.InvalidToolCall):
                    new.decision([dict(name='assay', arguments=dict(compound_id=action, rationale='Check analog.'))], b.observation())
                with self.assertRaises(new.InvalidToolCall): b.step({'action': action})
                self.assertEqual(before, b.state())

    def test_numeric_selection_is_removed_but_its_label_remains_in_history(self):
        ep = new.CleanContextEpisode(ROW)
        action = ep.observation()['candidates'][0]['id']
        parsed = new.decision([dict(name='assay', arguments=dict(compound_id=action, rationale='Check analog.'))], ep.observation())
        ep.step({'action': parsed['action']})
        self.assertEqual(action, ep.observation()['observed'][-1]['id'])
        self.assertNotIn(action, {c['id'] for c in ep.observation()['candidates']})
        with self.assertRaises(new.InvalidToolCall): ep.step({'action': action})

    def test_schema_requires_integer_without_total_pool_size(self):
        prop = new.tools()[0]['inputSchema']['properties']['compound_id']
        self.assertEqual(prop['type'], 'integer')
        self.assertNotIn('minimum', prop)  # App-server drops numeric bounds; controller validates legal IDs.
        self.assertNotIn('maximum', prop)
        self.assertNotIn('enum', prop)

    def test_type_rejection_does_not_coerce_boolean_into_integer(self):
        obs = dict(terminated=False, candidates=[dict(id=1)])
        for value in [True, 1.0, '1', None]:
            with self.subTest(value=value), self.assertRaises(new.InvalidToolCall):
                new.decision([dict(name='assay', arguments=dict(compound_id=value, rationale='Check analog.'))], obs)


class NumericReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_saved_decisions_replay_without_further_calls_or_charges(self):
        calls = []
        async def policy(public, step):
            calls.append(public)
            if len(calls) == 3:
                return dict(calls=[dict(name='stop', arguments=dict(rationale='Stop here.'))])
            return dict(calls=[dict(name='assay', arguments=dict(compound_id=public['available_choices'][0]['id'], rationale='Check analog.'))])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); config = dict(provider='codex', references='all')
            result = await runner.episode(root, ROW, 'gpt-6-luna', 1, config, policy=policy)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['metrics']['assay_cost_paid'], .02)
            self.assertEqual(result, await runner.episode(root, ROW, 'gpt-6-luna', 1, config, policy=policy))
            self.assertEqual(len(calls), 3)
            self.assertEqual([len(c['assay_history']) for c in calls], [1,2,3])


if __name__ == '__main__': unittest.main()
