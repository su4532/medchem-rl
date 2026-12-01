import copy
import tempfile
import unittest
from pathlib import Path

import torch
import tinker
import numpy as np
import json
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input

from run import CONFIG, Runner, final_text, loss_callback, make_datum, render, sample_json, json_value
from common import observation
from environment import Episode, canonical, parse


class TinkerContract(unittest.TestCase):
    def test_sdk_dataclass_response_serialization(self):
        sequence=tinker.SampledSequence(stop_reason='stop',sequence_id='test',
                 tokens_np=np.array([7,8],dtype=np.int32),logprobs_np=np.array([-.5,-1.],dtype=np.float32))
        response=tinker.SampleResponse(sequences=[sequence])
        raw=json.loads(json.dumps(sample_json(response),allow_nan=False))
        self.assertEqual(raw['sequences'][0]['tokens'],[7,8])
        self.assertEqual(raw['sequences'][0]['logprobs'],[-.5,-1.])
        fwd=tinker.ForwardBackwardOutput(loss_fn_output_type='test',loss_fn_outputs=[],metrics={'loss':0.})
        self.assertEqual(json_value(fwd)['metrics'],{'loss':0.})

    def test_real_prompt_visibility_and_private_outcome_invariance(self):
        runner = Runner()
        ep = Episode(runner.row, runner.data)
        obs = observation(ep, [], 'shaped')
        messages, prompt, parser = render(runner.renderer, obs)
        self.assertEqual(len(messages), 2)
        self.assertIn(canonical(obs), runner.renderer.tokenizer.decode(prompt.to_ints()))
        private = copy.deepcopy(runner.data)
        for node in private['nodes']:
            if node['id'] != runner.row['start_id']:
                node['measurement']['p_activity'] = 42.0
        obs2 = observation(Episode(runner.row, private), [], 'shaped')
        self.assertEqual(obs, obs2)
        # A real renderer round trip keeps reasoning private while parsing only the action.
        action = dict(action='branch', branch_compound_id=ep.to_id[ep.measured[0]],
                      exact_jumps=1, rationale='Test branch.')
        complete = messages + [dict(role='assistant', reasoning_content='PRIVATE_REASONING_CANARY', content=canonical(action))]
        example = runner.renderer.render_for_sft(chat.MessageList.from_openai_chat_dicts(complete))[0]
        full = token_spans_to_tinker_model_input(example.input_token_spans).to_ints()
        ids = prompt.to_ints()
        self.assertEqual(full[:len(ids)], ids)
        final, parsed = final_text(parser, full[len(ids):])
        self.assertEqual(parse(final), action)
        self.assertIn('PRIVATE_REASONING_CANARY', parsed[0]['reasoning_content'])
        ep.step(action)
        self.assertNotIn('PRIVATE_REASONING_CANARY', canonical(observation(ep, [], 'shaped')))

    def test_likelihood_alignment_mask_and_signed_credit(self):
        # Two decisions from the same trajectory receive identical terminal credit;
        # prompt gradients must remain exactly zero, including the shifted boundary.
        records = [dict(input_ids=[10, 11, 12], output_ids=[20,21,22,23], sampling_logps=[-1.]*4),
                   dict(input_ids=[30,31], output_ids=[40,41], sampling_logps=[-1.]*2)]
        data = [make_datum(r,2.) for r in records]
        logps = [d.loss_fn_inputs['logprobs'].to_torch().clone().requires_grad_() for d in data]
        with tempfile.TemporaryDirectory() as tmp:
            loss, metrics = loss_callback(Path(tmp)/'audit.json')(data, logps)
            loss.backward()
            self.assertEqual(metrics['trained_tokens'],6)
            for r,d,lp in zip(records,data,logps):
                offset=len(r['input_ids'])-1
                self.assertEqual(d.loss_fn_inputs['target_tokens'].tolist()[offset:],r['output_ids'])
                self.assertTrue(torch.equal(lp.grad[:offset],torch.zeros(offset)))
                self.assertTrue(torch.allclose(lp.grad[offset:],torch.full((len(r['output_ids']),),-2./2048)))
            negative=make_datum(records[0],-2.)
            lp=negative.loss_fn_inputs['logprobs'].to_torch().clone().requires_grad_()
            loss,_=loss_callback(Path(tmp)/'negative.json')([negative],[lp]);loss.backward()
            self.assertTrue(torch.all(lp.grad[2:]>0))
            corrupted=logps[0].detach().clone();corrupted[-1]+=2.
            with self.assertRaises(RuntimeError):
                loss_callback(Path(tmp)/'corrupt.json')([data[0]],[corrupted])


if __name__=='__main__':
    unittest.main(verbosity=2)
