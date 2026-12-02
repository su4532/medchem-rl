"""Preserved three-hop interface, rewards, privacy, replay and token gradients."""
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
from objective import ROOT, Episode, InvalidAction, canonical, digest, parse, read, reward_to_go, turn_advantages
from run import Runner, advance, final_text, render
from transport import CONFIG, loss_callback, make_datum, native

class Contract(unittest.TestCase):
    def setUp(self):
        self.data=read(ROOT/'environment.json');self.row=read(ROOT/'selection.json')['row']
    def test_twenty_percent_budget_is_visible_and_enforced(self):
        self.assertEqual(CONFIG['assay_budget_percent'],20)
        self.assertEqual(self.row['total_budget'],16)
        self.assertEqual(CONFIG['new_assays'],15)
        ep=Episode(self.data,self.row);obs=ep.observation()
        self.assertEqual(obs['total_measurements_allowed'],16)
        self.assertEqual(obs['measurements_used'],1)
        self.assertEqual(obs['measurements_remaining'],15)
        self.assertIn('allowance is 16',obs['task'])
        self.assertIn('15 new assays',obs['task'])
        self.assertNotIn('0.05',obs['task'])
        runner=Runner();messages,prompt,_=render(runner.renderer,obs)
        self.assertIn(canonical(obs),runner.renderer.tokenizer.decode(prompt.to_ints()))
        for _ in range(15):
            self.assertIsNone(ep.terminal)
            self.branch(ep)
            c=ep.observation()['available_choices'][0]['compound_id']
            ep.step(dict(action='assay',compound_id=c,rationale='Use one assay.'))
        self.assertEqual(len(ep.measured),16)
        self.assertEqual(len(set(ep.measured)),16)
        self.assertEqual(len(ep.rewards),15)
        self.assertEqual(ep.terminal,'budget_exhausted')
        with self.assertRaises(InvalidAction):self.branch(ep)
    def test_exact_step_zero_initialization_lineage(self):
        lineage=read(ROOT/'lineage.json');parent=Path(lineage['parent'])
        initial=read(parent/'checkpoints/initial.json')
        self.assertEqual(initial['updates'],0)
        self.assertEqual(initial['completed_groups'],0)
        self.assertEqual(CONFIG['initialization_checkpoint'],initial['receipt']['path'])
        self.assertEqual(digest(parent/'experiment.json'),lineage['parent_experiment_sha256'])
        self.assertEqual(digest(ROOT/'environment.json'),lineage['parent_environment_sha256'])
        self.assertEqual(read(parent/'selection.json')['row']['start_id'],self.row['start_id'])
        self.assertEqual(read(parent/'selection.json')['row']['id_key'],self.row['id_key'])
    def branch(self,ep,public_id=None,k=None):
        o=ep.options()[0]
        action=dict(action='branch',branch_compound_id=public_id or o['compound_id'],exact_jumps=k or o['available_exact_jumps'][0],rationale='Choose this branch.')
        ep.step(action);return action
    def test_reward_to_go_against_direct_sum(self):
        self.assertEqual(reward_to_go([0,1,1],1.),[2.,2.,1.])
        for x,y in zip(reward_to_go([0,1,1],.9),[1.71,1.9,1.]):self.assertAlmostEqual(x,y)
        rng=random.Random(101)
        for length in range(15):
            rewards=[rng.randint(0,1) for _ in range(length)]
            for gamma in (0.,.5,.99,1.):
                for t,v in enumerate(reward_to_go(rewards,gamma)):
                    self.assertAlmostEqual(v,sum(gamma**(k-t)*rewards[k] for k in range(t,length)))
    def test_branch_selection_share_returns_even_with_equal_terminal_totals(self):
        results=[dict(immediate_rewards=[1,0]),dict(immediate_rewards=[0,1])]
        records=[[dict(turn=t,assay_index=t//2) for t in range(4)] for _ in results]
        advantages,audit=turn_advantages(results,records,1.)
        self.assertEqual(advantages,[[0.,0.,-1.,-1.],[0.,0.,1.,1.]])
        self.assertEqual(audit['assay_returns'],[[1.,0.],[1.,1.]])
        zeros,_=turn_advantages([dict(immediate_rewards=[0,0])]*2,records,1.)
        self.assertEqual(zeros,[[0.]*4,[0.]*4])
    def test_terminated_padding_and_correction_assay_clock(self):
        results=[dict(immediate_rewards=[0,1]),dict(immediate_rewards=[])]
        records=[[dict(turn=0,assay_index=0),dict(turn=1,assay_index=0),dict(turn=2,assay_index=1)],[dict(turn=0,assay_index=0)]]
        advantages,_=turn_advantages(results,records,.9)
        self.assertEqual(advantages,[[.9,.9,1.],[-.9]])
    def test_original_snapshot_exact_three_hop_shell_and_no_menu_cap(self):
        original=ROOT.parent/'rl_tinker_pilot_20261127_v2/source/environment.py'
        self.assertEqual(digest(original),digest(ROOT/'source/legacy_environment.py'))
        ep=Episode(self.data,self.row);start=self.row['start_id']
        self.assertEqual(ep.observation()['stage'],'branch')
        self.assertEqual(ep.options()[0]['available_exact_jumps'],[1,2,3])
        expected=set(ep.shell(start,3));self.assertGreater(len(expected),8)
        self.branch(ep,ep.to_id[start],3);obs=ep.observation()
        self.assertEqual(obs['stage'],'selection')
        self.assertEqual({ep.to_node[c['compound_id']] for c in obs['available_choices']},expected)
        self.assertEqual(ep.measured,[start])
        wrong=ep.shell(start,1)[0]
        with self.assertRaises(InvalidAction):ep.step(dict(action='assay',compound_id=ep.to_id[wrong],rationale='Wrong shell.'))
        chosen=sorted(expected)[0];ep.step(dict(action='assay',compound_id=ep.to_id[chosen],rationale='Measure endpoint.'))
        self.assertEqual(ep.measured,[start,chosen]);self.assertEqual(len(ep.rewards),1)
        self.assertEqual(ep.transitions[0]['exact_jumps'],3)
        self.assertEqual(ep.observation()['stage'],'branch')
        self.assertEqual({o['compound_id'] for o in ep.options()},{ep.to_id[start],ep.to_id[chosen]})
        self.assertNotIn('Recover at least one',obs['task']);self.assertNotIn('score is 1 if any',obs['task'])
    def test_display_does_not_measure_intermediates_and_duplicates_rejected(self):
        data=dict(nodes=[dict(id=str(i),smiles='C',measurement=dict(relation='=',p_activity=float(i))) for i in range(5)],edges=[dict(source=str(i),target=str(i+1)) for i in range(4)])
        ep=Episode(data,dict(self.row,start_id='0',total_budget=3));self.branch(ep,ep.to_id['0'],3)
        self.assertEqual([ep.to_node[c['compound_id']] for c in ep.observation()['available_choices']],['3'])
        self.assertEqual(ep.measured,['0'])
        ep.step(dict(action='assay',compound_id=ep.to_id['3'],rationale='Measure endpoint.'))
        self.assertEqual(ep.measured,['0','3']);self.branch(ep,ep.to_id['3'],1)
        self.assertEqual({ep.to_node[c['compound_id']] for c in ep.observation()['available_choices']},{'2','4'})
        for c in (True,ep.to_id['3'],ep.to_id['0']):
            with self.assertRaises(InvalidAction):ep.step(dict(action='assay',compound_id=c,rationale='Invalid repeat.'))
        self.assertEqual(ep.measured,['0','3'])
    def test_exact_threshold_censoring_and_each_distinct_elite_counts(self):
        data=dict(nodes=[dict(id=str(i),smiles='C',measurement=dict(relation=rel,p_activity=v)) for i,(v,rel) in enumerate([(5.,'='),(9.,'='),(9.-math.log10(3),'='),(9.,'>'),(9.-math.log10(3)-1e-5,'=')])],edges=[dict(source='0',target=str(i)) for i in range(1,5)])
        ep=Episode(data,dict(self.row,start_id='0',total_budget=4));self.assertEqual(ep.elite,{'1','2'})
        for n in ('1','2','3'):
            self.branch(ep,ep.to_id['0'],1);ep.step(dict(action='assay',compound_id=ep.to_id[n],rationale='Measure analog.'))
        self.assertEqual(ep.rewards,[1,1,0]);self.assertEqual(ep.score()['elite_recall_percent'],100.)
        self.assertEqual(ep.terminal,'budget_exhausted')
    def test_private_labels_invariant_in_both_public_stages(self):
        private=copy.deepcopy(self.data)
        for n in private['nodes']:
            if n['id']!=self.row['start_id']:n['measurement']['p_activity']=42.;n['measurement']['source_url']='PRIVATE_CANARY'
        a,b=Episode(self.data,self.row),Episode(private,self.row)
        self.assertEqual(a.observation(),b.observation());action=self.branch(a,k=3);b.step(action)
        self.assertEqual(a.observation(),b.observation())
        for key in ('source_ids','source_records','source_url','elite_count','elite_recall_percent','immediate_reward','id_key','PRIVATE_CANARY'):
            self.assertNotIn(key,canonical(a.observation()))
    def test_renderer_retains_private_reasoning_without_replaying_it(self):
        runner=Runner();ep=Episode(self.data,self.row);messages,prompt,parser=render(runner.renderer,ep.observation())
        action=dict(action='branch',branch_compound_id=ep.options()[0]['compound_id'],exact_jumps=3,rationale='Choose branch.')
        complete=messages+[dict(role='assistant',reasoning_content='PRIVATE_REASONING_CANARY',content=canonical(action))]
        example=runner.renderer.render_for_sft(chat.MessageList.from_openai_chat_dicts(complete))[0]
        full=token_spans_to_tinker_model_input(example.input_token_spans).to_ints()
        self.assertEqual(full[:len(prompt.to_ints())],prompt.to_ints())
        final,parsed=final_text(parser,full[len(prompt.to_ints()):]);self.assertEqual(parse(final),action)
        self.assertIn('PRIVATE_REASONING_CANARY',parsed[0]['reasoning_content']);ep.step(action)
        self.assertNotIn('PRIVATE_REASONING_CANARY',canonical(ep.observation()))
        self.assertEqual(len(messages),2);self.assertNotIn('AGENTS.md',canonical(messages))
    def test_replay_corrections_and_output_limits(self):
        ep=Episode(self.data,self.row);action=dict(action='branch',branch_compound_id=ep.options()[0]['compound_id'],exact_jumps=3,rationale='Choose branch.')
        record=dict(assay_index=0,ended_with_eos=True,text=canonical(action));advance(ep,record,[],0)
        saved=copy.deepcopy(record);replay=Episode(self.data,self.row);advance(replay,record,[],0)
        self.assertEqual(record,saved);self.assertEqual(ep.observation(),replay.observation())
        invalid=Episode(self.data,self.row);feedback,rejected=[],0
        for _ in range(3):feedback,rejected=advance(invalid,dict(assay_index=0,ended_with_eos=True,text='broken'),feedback,rejected)
        self.assertEqual(invalid.terminal,'protocol_failure');self.assertEqual(len(invalid.measured),1)
        limited=Episode(self.data,self.row);advance(limited,dict(assay_index=0,ended_with_eos=False),[],0)
        self.assertEqual(limited.terminal,'output_limit');self.assertEqual(limited.rewards,[])
    def test_token_gradient_masks_turn_credit_and_likelihood_guard(self):
        records=[dict(input_ids=[10,11,12],output_ids=[20,21],sampling_logps=[-1.]*2),dict(input_ids=[30,31],output_ids=[40,41,42],sampling_logps=[-1.]*3)]
        advantages=[2.,-1.];data=[make_datum(r,a) for r,a in zip(records,advantages)]
        lps=[d.loss_fn_inputs['logprobs'].to_torch().clone().requires_grad_() for d in data]
        with tempfile.TemporaryDirectory() as temp:
            loss,_=loss_callback(Path(temp)/'audit.json')(data,lps);loss.backward()
            for r,a,d,lp in zip(records,advantages,data,lps):
                offset=len(r['input_ids'])-1;self.assertEqual(d.loss_fn_inputs['target_tokens'].tolist()[offset:],r['output_ids'])
                self.assertTrue(torch.equal(lp.grad[:offset],torch.zeros(offset)))
                self.assertTrue(torch.allclose(lp.grad[offset:],torch.full((len(r['output_ids']),),-a/CONFIG['loss_divisor'])))
            bad=lps[0].detach().clone();bad[-1]+=2.
            with self.assertRaises(RuntimeError):loss_callback(Path(temp)/'bad.json')([data[0]],[bad])
        seq=tinker.SampledSequence(stop_reason='stop',sequence_id='test',tokens_np=np.array([7,8],dtype=np.int32),logprobs_np=np.array([-.5,-1.],dtype=np.float32))
        self.assertEqual(native(tinker.SampleResponse(sequences=[seq]))['sequences'][0]['tokens_np'],[7,8])

if __name__=='__main__':unittest.main(verbosity=2)
