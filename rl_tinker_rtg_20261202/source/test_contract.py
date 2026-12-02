"""Reward, action-space, privacy, replay, and token-level gradient checks."""
import copy
import math
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tinker
import torch
from tml_renderers import chat
from tml_renderers.tinker import token_spans_to_tinker_model_input

from objective import (ROOT, Episode, InvalidAction, canonical, parse, read,
                       reward_to_go, turn_advantages)
from run import Runner, advance, final_text, render
from transport import CONFIG, loss_callback, make_datum, native


class Contract(unittest.TestCase):
    def setUp(self):
        self.data = read(ROOT/'environment.json')
        self.row = read(ROOT/'selection.json')['row']

    def test_reward_to_go_against_direct_sum(self):
        self.assertEqual(reward_to_go([0,1,1], 1.), [2.,2.,1.])
        for x,y in zip(reward_to_go([0,1,1], .9), [1.71,1.9,1.]):
            self.assertAlmostEqual(x,y)
        rng = random.Random(101)
        for length in range(15):
            rewards = [rng.randint(0,1) for _ in range(length)]
            for gamma in (0., .5, .99, 1.):
                actual = reward_to_go(rewards, gamma)
                expected = [sum(gamma**(k-t)*rewards[k] for k in range(t,length)) for t in range(length)]
                for x,y in zip(actual,expected):
                    self.assertAlmostEqual(x,y)
        with self.assertRaises(ValueError):
            reward_to_go([1], 1.01)

    def test_per_turn_advantages_survive_equal_terminal_totals(self):
        results = [dict(immediate_rewards=[1,0]), dict(immediate_rewards=[0,1])]
        records = [[dict(turn=t,assay_index=t) for t in range(2)] for _ in results]
        advantages, audit = turn_advantages(results, records, 1.)
        self.assertEqual(advantages, [[0.,-1.], [0.,1.]])
        self.assertEqual(audit['assay_returns'], [[1.,0.], [1.,1.]])
        zeros, _ = turn_advantages([dict(immediate_rewards=[0,0])]*2, records, 1.)
        self.assertEqual(zeros, [[0.,0.],[0.,0.]])

    def test_terminated_padding_and_correction_assay_clock(self):
        results = [dict(immediate_rewards=[0,1]), dict(immediate_rewards=[])]
        records = [[dict(turn=0,assay_index=0),dict(turn=1,assay_index=0),dict(turn=2,assay_index=1)],
                   [dict(turn=0,assay_index=0)]]
        advantages, _ = turn_advantages(results, records, .9)
        self.assertEqual(advantages[0], [.9,.9,1.])
        self.assertEqual(advantages[1], [-.9])

    def test_complete_one_hop_frontier_and_duplicate_rejection(self):
        ep = Episode(self.data,self.row)
        initial = set(ep.adj[self.row['start_id']])
        self.assertGreater(len(initial),8)
        obs = ep.observation()
        self.assertEqual(set(ep.to_node[c['compound_id']] for c in obs['available_choices']),initial)
        self.assertEqual(ep.measured,[self.row['start_id']])
        chosen = sorted(initial)[0]
        ep.step(parse(canonical(dict(action='assay',compound_id=ep.to_id[chosen],rationale='Test assay.'))))
        self.assertEqual(ep.frontier(),(initial|ep.adj[chosen])-set(ep.measured))
        before = copy.deepcopy(ep.measured)
        with self.assertRaises(InvalidAction):
            ep.step(dict(action='assay',compound_id=ep.to_id[chosen],rationale='Repeat.'))
        self.assertEqual(ep.measured,before)
        with self.assertRaises(InvalidAction):
            ep.step(dict(action='assay',compound_id=True,rationale='Bad ID.'))
        nonfrontier = set(ep.nodes)-ep.frontier()-set(ep.measured)
        with self.assertRaises(InvalidAction):
            ep.step(dict(action='assay',compound_id=ep.to_id[sorted(nonfrontier)[0]],rationale='Illegal jump.'))

    def test_exact_threshold_censoring_and_all_elites_count(self):
        data = dict(nodes=[dict(id=str(i),smiles='C',measurement=dict(relation=rel,p_activity=v))
                            for i,(v,rel) in enumerate([(5.,'='),(9.,'='),(9.-math.log10(3),'='),
                            (9.,'>'),(9.-math.log10(3)-1e-5,'=')])],
                    edges=[dict(source='0',target=str(i)) for i in range(1,5)])
        row = dict(self.row,start_id='0',total_budget=4)
        ep = Episode(data,row)
        self.assertEqual(ep.elite,{'1','2'})
        for n in ('1','2','3'):
            ep.step(dict(action='assay',compound_id=ep.to_id[n],rationale='Measure candidate.'))
        self.assertEqual(ep.rewards,[1,1,0])
        self.assertEqual(ep.score()['elite_recall_percent'],100.)
        self.assertEqual(ep.terminal,'budget_exhausted')
        with self.assertRaises(InvalidAction):
            ep.step(dict(action='stop',rationale='Already ended.'))

    def test_private_labels_never_enter_public_observation(self):
        ep = Episode(self.data,self.row)
        private = copy.deepcopy(self.data)
        for node in private['nodes']:
            if node['id'] != self.row['start_id']:
                node['measurement']['p_activity'] = 42.
                node['measurement']['source_url'] = 'PRIVATE_CANARY'
        self.assertEqual(ep.observation(),Episode(private,self.row).observation())
        serialized = canonical(ep.observation())
        for key in ('source_ids','source_records','source_url','elite_count','elite_recall_percent',
                    'immediate_reward','id_key','PRIVATE_CANARY'):
            self.assertNotIn(key,serialized)

    def test_renderer_preserves_input_and_replays_only_short_rationale(self):
        runner = Runner()
        ep = Episode(self.data,self.row)
        obs = ep.observation()
        messages,prompt,parser = render(runner.renderer,obs)
        candidate = obs['available_choices'][0]['compound_id']
        action = dict(action='assay',compound_id=candidate,rationale='Check this analog.')
        complete = messages+[dict(role='assistant',reasoning_content='PRIVATE_REASONING_CANARY',content=canonical(action))]
        example = runner.renderer.render_for_sft(chat.MessageList.from_openai_chat_dicts(complete))[0]
        full = token_spans_to_tinker_model_input(example.input_token_spans).to_ints()
        self.assertEqual(full[:len(prompt.to_ints())],prompt.to_ints())
        final,parsed = final_text(parser,full[len(prompt.to_ints()):])
        self.assertEqual(parse(final),action)
        self.assertIn('PRIVATE_REASONING_CANARY',parsed[0]['reasoning_content'])
        ep.step(action)
        self.assertNotIn('PRIVATE_REASONING_CANARY',canonical(ep.observation()))
        self.assertEqual(len(messages),2)
        self.assertNotIn('AGENTS.md',canonical(messages))

    def test_advance_replay_stop_invalid_and_output_limit(self):
        ep = Episode(self.data,self.row)
        action = dict(action='assay',compound_id=ep.observation()['available_choices'][0]['compound_id'],rationale='Check analog.')
        record = dict(assay_index=0,ended_with_eos=True,text=canonical(action))
        advance(ep,record,[],0)
        replay = Episode(self.data,self.row)
        saved = copy.deepcopy(record)
        advance(replay,record,[],0)
        self.assertEqual(record,saved)
        self.assertEqual(ep.score(),replay.score())
        invalid = Episode(self.data,self.row)
        feedback,rejected = [],0
        for _ in range(3):
            feedback,rejected = advance(invalid,dict(assay_index=0,ended_with_eos=True,text='broken'),feedback,rejected)
        self.assertEqual(invalid.terminal,'protocol_failure')
        self.assertEqual(len(invalid.measured),1)
        stopped = Episode(self.data,self.row)
        advance(stopped,dict(assay_index=0,ended_with_eos=True,text=canonical(dict(action='stop',rationale='Stop here.'))),[],0)
        self.assertEqual(stopped.terminal,'model_stop')
        limited = Episode(self.data,self.row)
        advance(limited,dict(assay_index=0,ended_with_eos=False),[],0)
        self.assertEqual(limited.terminal,'output_limit')
        self.assertEqual(limited.rewards,[])

    def test_gradient_masks_turn_specific_credit_and_likelihood_guard(self):
        records = [dict(input_ids=[10,11,12],output_ids=[20,21],sampling_logps=[-1.,-1.]),
                   dict(input_ids=[30,31],output_ids=[40,41,42],sampling_logps=[-1.]*3)]
        advantages = [2.,-1.]
        data = [make_datum(r,a) for r,a in zip(records,advantages)]
        lps = [d.loss_fn_inputs['logprobs'].to_torch().clone().requires_grad_() for d in data]
        with tempfile.TemporaryDirectory() as temp:
            loss,_ = loss_callback(Path(temp)/'audit.json')(data,lps)
            loss.backward()
            for record,adv,datum,lp in zip(records,advantages,data,lps):
                offset = len(record['input_ids'])-1
                self.assertEqual(datum.loss_fn_inputs['target_tokens'].tolist()[offset:],record['output_ids'])
                self.assertTrue(torch.equal(lp.grad[:offset],torch.zeros(offset)))
                self.assertTrue(torch.allclose(lp.grad[offset:],torch.full((len(record['output_ids']),),-adv/CONFIG['loss_divisor'])))
            bad = lps[0].detach().clone()
            bad[-1] += 2.
            with self.assertRaises(RuntimeError):
                loss_callback(Path(temp)/'bad.json')([data[0]],[bad])

    def test_serialization_and_malformed_json(self):
        seq = tinker.SampledSequence(stop_reason='stop',sequence_id='test',tokens_np=np.array([7,8],dtype=np.int32),
                                    logprobs_np=np.array([-.5,-1.],dtype=np.float32))
        raw = native(tinker.SampleResponse(sequences=[seq]))
        self.assertEqual(raw['sequences'][0]['tokens_np'],[7,8])
        for text in ('{"action":"stop","action":"assay","rationale":"Test."}',
                     '{"action":"stop","rationale":"Test.","x":NaN}', '[]', 'not json'):
            with self.assertRaises(InvalidAction):
                parse(text)


if __name__ == '__main__':
    unittest.main(verbosity=2)
