"""Actual Inkling rendering/parsing only; no API/service initialization."""
import json
import unittest
from common import ROOT, canonical, load_panel, messages, read
from environment import Episode, parse
from worker import encode, decode, sample_json, json_value
from tml_renderers import chat
from tml_renderers.tinker import token_spans_to_tinker_model_input


class RendererTests(unittest.TestCase):
    def test_real_sdk_sample_dataclass_serialization(self):
        import tinker
        import numpy as np
        from tinker import types
        sequence=types.SampledSequence(stop_reason='stop',sequence_id='offline-serialization-test',
            tokens_np=np.array([1,2,3],dtype=np.int64),logprobs_np=np.array([-.1,-.2,-.3]))
        response=types.SampleResponse(sequences=[sequence])
        raw=sample_json(response)
        self.assertEqual(raw['sequences'][0]['tokens'],[1,2,3])
        self.assertEqual(raw['sequences'][0]['logprobs'],[-.1,-.2,-.3])
        self.assertEqual(raw['sequences'][0]['sequence_id'],'offline-serialization-test')
        self.assertEqual(json.loads(json.dumps(raw,allow_nan=False)),raw)
        params=tinker.SamplingParams(max_tokens=4096,temperature=1.,seed=1)
        self.assertEqual(json_value(params)['max_tokens'],4096)

    def test_actual_render_parse_execute_and_rationale_only_history(self):
        config=read(ROOT/'configuration.json');rows,data=load_panel()
        eid=read(ROOT/'panel/splits.json')['train'][0]
        ep=Episode(rows[eid],data[eid])
        for _ in range(2):
            obs=ep.observation();public=messages(obs,'Use acquired structure activity comparisons.')
            renderer,prompt,parser=encode(public,config)
            if obs['stage']=='branch':
                option=obs['branch_options'][0]
                action=dict(action='branch',branch_compound_id=option['compound_id'],
                    exact_jumps=option['available_exact_jumps'][0],rationale='Follow a measured branch.')
            else:
                action=dict(action='assay',compound_id=obs['available_choices'][0]['compound_id'],
                    rationale='Measure a legal untested analog.')
            sft=renderer.render_for_sft(chat.MessageList.from_openai_chat_dicts(
                public+[dict(role='assistant',content=canonical(action))]))[0]
            tokens=token_spans_to_tinker_model_input(sft.input_token_spans).to_ints()
            pids=prompt.to_ints();self.assertEqual(tokens[:len(pids)],pids)
            text,_=decode(renderer,parser,dict(sequences=[dict(tokens=tokens[len(pids):])]))
            self.assertEqual(parse(text),action);ep.step(parse(text))
        self.assertTrue(all(set(x)=={'rationale'} for x in ep.observation()['prior_decisions']))
        self.assertEqual(len(ep.measured),2)

    def test_public_worker_subprocess_offline(self):
        import asyncio,tempfile
        from endpoint import Workers
        config=read(ROOT/'configuration.json')
        rows,data=load_panel();eid=read(ROOT/'panel/splits.json')['train'][0]
        obs=Episode(rows[eid],data[eid]).observation()
        async def run(directory):
            directory.mkdir(exist_ok=True);(directory/'empty').mkdir()
            workers=Workers(config,directory)
            try:
                value=await workers.call(0,dict(config=config,messages=messages(obs,'Use measured chemistry.'),seed=1,audit_only=True))
                self.assertEqual(value['versions'],config['worker_versions'])
                self.assertIn('floor(0.10*N)',value['decoded'])
                self.assertNotIn('AGENTS.md',value['decoded'])
                self.assertNotIn('elite_count',value['decoded'])
            finally:
                await workers.close()
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(run(Path(tmp)))

    def test_large_selection_response_exceeds_default_pipe_limit(self):
        import asyncio,tempfile
        from pathlib import Path
        from endpoint import Workers
        config=read(ROOT/'configuration.json');rows,data=load_panel();splits=read(ROOT/'panel/splits.json')
        choices=[]
        for eid in splits['train']+splits['validation']:
            ep=Episode(rows[eid],data[eid])
            for k in (1,2,3):
                choices.append((len(ep.shell(rows[eid]['start_id'],k)),eid,k))
        count,eid,k=max(choices)
        ep=Episode(rows[eid],data[eid])
        ep.step(dict(action='branch',branch_compound_id=ep.to_id[rows[eid]['start_id']],exact_jumps=k,
                     rationale='Check the complete large candidate menu.'))
        public=messages(ep.observation(),'Use measured chemistry.')
        async def run(directory):
            (directory/'empty').mkdir()
            workers=Workers(config,directory)
            try:
                value=await workers.call(0,dict(config=config,messages=public,seed=1,audit_only=True))
                self.assertGreater(len(json.dumps(value)),65536)
                self.assertLess(len(value['input_ids'])+config['max_new_tokens'],config['max_sequence_tokens'])
                self.assertGreater(count,400)
            finally:
                await workers.close()
        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(run(Path(tmp)))


if __name__=='__main__':
    unittest.main()
