import json
import random
import unittest
from pathlib import Path
from environment import Campaign, LETTERS, split_model_reply

DATA = Path(__file__).resolve().parent / "data"


class ControllerTests(unittest.TestCase):
    def test_prompt_framing_changes_no_observations_or_rewards(self):
        for name, contacts in (("pim1",False),("cdk9",False),("p2x3",False),("pim1",True)):
            old = Campaign(DATA,name,1,contacts=contacts,allow_stop=True,thinking=True)
            new = Campaign(DATA,name,1,contacts=contacts,allow_stop=True,thinking=True,prompt_version="explicit-v3")
            self.assertEqual([m["role"] for m in new.initial_messages()], ["system","user"])
            self.assertEqual([m["role"] for m in old.initial_messages()], ["user"])
            prompt = json.dumps(new.initial_messages())
            self.assertNotIn('"labels"',prompt)
            self.assertNotIn('initial_brier',prompt)
            self.assertNotIn('5V80',prompt)
            for action in ('A','C','STOP'):
                self.assertEqual(old.observation(),new.observation())
                self.assertEqual(old.act(json.dumps({"action":action})),new.act(json.dumps({"action":action})))
            self.assertEqual(old.score(),new.score())

    def test_three_measured_episodes_and_replay(self):
        for name in ("pim1", "cdk9", "p2x3"):
            a, b = Campaign(DATA,name,1), Campaign(DATA,name,1)
            for i in range(3):
                self.assertEqual(a.observation(), b.observation())
                obs = a.observation()
                for n in obs["candidates"]:
                    self.assertNotIn("measurement", n)
                    self.assertNotIn("pool_degree", n)
                choice = LETTERS[random.Random(i).randrange(len(obs["candidates"]))]
                self.assertTrue(a.act(json.dumps({"action":choice})))
                self.assertTrue(b.act(json.dumps({"action":choice})))
            self.assertEqual(a.score()["queries"],3)
            rewards = sum(t["feedback"]["reward"] for t in a.transitions)
            self.assertAlmostEqual(a.score()["potency_gain"],rewards)

    def test_invalid_action_never_measures(self):
        for value in ('', 'AB', 0, None, 'I'):
            a = Campaign(DATA,'pim1',0)
            self.assertFalse(a.act(json.dumps({"action":value})))
            self.assertEqual(a.score()["queries"],0)
            self.assertEqual(a.score()["format_penalty"],-1)

    def test_contact_labels_private_and_score(self):
        a=Campaign(DATA,'pim1',0,contacts=True)
        prompt=a.initial_prompt()
        self.assertNotIn('"labels"',prompt)
        self.assertNotIn('5V80',prompt)
        self.assertNotIn('initial_brier',prompt)
        prior=[r['initial_probability'] for r in a.contacts['public']['residues']]
        self.assertAlmostEqual(a.score(json.dumps({'probabilities':prior}))['contact_gain'],0)
        perfect=a.score(json.dumps({'probabilities':a.contacts['labels']}))
        self.assertAlmostEqual(perfect['contact_gain'],a.contacts['initial_brier'])
        self.assertEqual(perfect['final_brier'],0)
        self.assertFalse(a.score('{"probabilities":[]}')['contact_valid'])

    def test_stop_is_terminal_without_an_assay_and_preserves_reward(self):
        for measured_first in (False, True):
            a = Campaign(DATA, 'cdk9', 1, allow_stop=True, thinking=True)
            if measured_first:
                self.assertTrue(a.act('{"action":"A"}'))
            before = a.score()
            reasoning, answer = split_model_reply('Consider {"action":"B"}, but stop now.</think>\n{"action":"STOP"}', True)
            self.assertTrue(a.act(answer))
            after = a.score()
            self.assertEqual(after['queries'], before['queries'])
            self.assertEqual(after['reward'], before['reward'])
            self.assertEqual(after['format_penalty'], 0)
            self.assertTrue(after['stopped_by_model'])
            self.assertEqual(a.observation()['candidates'], [])
            self.assertEqual(a.observation()['termination_reason'], 'model_stop')
            snapshot = json.dumps(a.adapter_state())
            transitions = len(a.transitions)
            self.assertFalse(a.act('{"action":"A"}'))
            self.assertFalse(a.act('{"action":"STOP"}'))
            self.assertEqual(json.dumps(a.adapter_state()), snapshot)
            self.assertEqual(len(a.transitions), transitions)

    def test_contact_stop_uses_prior_or_explicit_vector(self):
        a = Campaign(DATA, 'pim1', 1, contacts=True, allow_stop=True)
        self.assertTrue(a.act('{"action":"STOP"}'))
        self.assertEqual(a.score()['queries'], 0)
        self.assertEqual(a.score()['contact_gain'], 0)
        self.assertEqual(a.score()['contact_prediction_source'], 'initial_hypothesis')
        b = Campaign(DATA, 'pim1', 1, contacts=True, allow_stop=True)
        probabilities = [.5] * 25
        self.assertTrue(b.act(json.dumps({'action':'STOP','probabilities':probabilities})))
        self.assertAlmostEqual(b.score()['final_brier'], .25)
        self.assertEqual(b.score()['contact_prediction_source'], 'stop_vector')
        c = Campaign(DATA, 'pim1', 1, contacts=True, allow_stop=True)
        self.assertFalse(c.act('{"action":"STOP","probabilities":[]}'))
        self.assertFalse(c.stopped)
        self.assertEqual(c.score()['queries'], 0)

    def test_incomplete_reasoning_cannot_execute_embedded_action(self):
        for text in ['{"action":"STOP"}', 'Thinking {"action":"A"}', 'a</think>b</think>{"action":"A"}']:
            with self.assertRaises(ValueError):
                split_model_reply(text, True)
        reasoning, answer = split_model_reply('<think>Compare analogs.</think>{"action":"C"}', True)
        self.assertEqual(reasoning, 'Compare analogs.')
        self.assertEqual(answer, '{"action":"C"}')

    def test_stop_disabled_for_legacy_and_no_actions_after_budget(self):
        a = Campaign(DATA, 'pim1', 0)
        self.assertFalse(a.act('{"action":"STOP"}'))
        b = Campaign(DATA, 'pim1', 1, horizon=1, allow_stop=True)
        b.act('{"action":"A"}')
        self.assertTrue(b.observation()['terminated'])
        self.assertEqual(b.observation()['available_actions'], {'measure':[], 'stop':None})
        self.assertFalse(b.act('{"action":"STOP"}'))


if __name__=='__main__':
    unittest.main()
