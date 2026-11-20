import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from luna_retry_benchmark import episode, verify_episode
from luna_retry_protocol import public_input, render_input, CleanContextEpisode

MANIFEST=Path(__file__).resolve().parents[1]/'decile-start-under100um-20261116/manifest.private.json'
ROW=next(iter(json.loads(MANIFEST.read_text())['environments'].values()))


class RetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_corrections_no_charge_then_feedback_clears_and_replay(self):
        seen=[]
        async def policy(public,path):
            seen.append(public)
            count=public['assay_cost']['assays_used']
            attempt=public.get('correction_feedback',{}).get('attempt',1)
            if count==1: return dict(calls=[dict(name='stop',arguments=dict(rationale='Done.'))])
            compound=-1 if attempt<3 else public['available_choices'][0]['id']
            return dict(calls=[dict(name='assay',arguments=dict(compound_id=compound,rationale='Try this compound.'))])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); config=dict(abort_scope='luna')
            result=await episode(root,ROW,1,config,policy=policy)
            self.assertEqual(result['status'],'complete')
            self.assertEqual(result['metrics']['query_count'],1)
            self.assertEqual(result['metrics']['assay_cost_paid'],0.005)
            self.assertEqual([p['assay_cost']['assays_used'] for p in seen],[0,0,0,1])
            self.assertEqual([p.get('correction_feedback',{}).get('attempt',1) for p in seen],[1,2,3,1])
            self.assertNotIn('correction_feedback',seen[-1])
            self.assertEqual(len(seen[2]['correction_feedback']['rejected_attempts']),2)
            self.assertEqual(await episode(root,ROW,1,config,policy=policy),result)
            self.assertEqual(len(seen),4)
            self.assertFalse((root/'abort.json').exists())
            self.assertEqual(verify_episode(root,ROW,1,config)['invalid_attempts'],2)

    async def test_three_invalid_attempts_abort_without_fourth_request(self):
        calls=[]
        async def policy(public,path):
            calls.append(path)
            return dict(calls=[dict(name='assay',arguments=dict(compound_id=public['assay_history'][0]['id'],rationale='Repeat.'))])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); config=dict(abort_scope='luna')
            result=await episode(root,ROW,1,config,policy=policy)
            self.assertEqual(result['status'],'protocol_failure')
            self.assertEqual(result['metrics']['query_count'],0)
            self.assertEqual(result['metrics']['assay_cost_paid'],0)
            self.assertEqual(len(calls),3)
            self.assertEqual(verify_episode(root,ROW,1,config)['new_attempts'],3)
            self.assertTrue((root/'abort.json').exists())
            other=await episode(root,ROW,2,config,policy=policy)
            self.assertEqual(other['status'],'run_aborted')
            self.assertEqual(len(calls),3)

    async def test_multiple_calls_are_rejected_as_one_attempt(self):
        seen=[]
        async def policy(public,path):
            seen.append(public)
            if len(seen)==1:
                call=dict(name='assay',arguments=dict(compound_id=public['available_choices'][0]['id'],rationale='Candidate.'))
                return dict(calls=[call,call])
            return dict(calls=[dict(name='stop',arguments=dict(rationale='Stop.'))])
        with tempfile.TemporaryDirectory() as tmp:
            result=await episode(Path(tmp),ROW,1,dict(abort_scope='episode'),policy=policy)
            self.assertEqual(result['status'],'complete')
            self.assertEqual(result['metrics']['query_count'],0)
            self.assertEqual(len(seen),2)
            self.assertEqual(len(seen[1]['correction_feedback']['rejected_attempts']),1)

    async def test_exhaustion_ends_only_one_episode(self):
        calls=[]
        async def invalid(public,path):
            calls.append(path)
            return dict(calls=[])
        async def valid(public,path):
            calls.append(path)
            return dict(calls=[dict(name='stop',arguments=dict(rationale='Stop this episode.'))])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); config=dict(abort_scope='episode')
            first=await episode(root,ROW,1,config,policy=invalid)
            self.assertEqual(first['status'],'protocol_failure')
            self.assertEqual(len(calls),3)
            self.assertFalse((root/'abort.json').exists())
            second=await episode(root,ROW,2,config,policy=valid)
            self.assertEqual(second['status'],'complete')
            self.assertEqual(len(calls),4)

    def test_prompt_has_only_new_invalid_action_rule(self):
        text=render_input(public_input(CleanContextEpisode(ROW).observation()))
        self.assertIn('two correction attempts',text)
        self.assertNotIn('Invalid or multiple calls end the attempt',text)

    async def test_original_invalid_attempt_keeps_only_two_corrections(self):
        from benchmark import digest
        import hybrid_effort_protocol as original
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp)/'parent'; root=Path(tmp)/'new'; root.mkdir()
            d=parent/'episodes/rationale_only/repeat-1/gpt-6-luna'/ROW['environment_id']/'decision-000'
            d.mkdir(parents=True)
            ep=CleanContextEpisode(ROW)
            (d/'input.json').write_text(json.dumps(original.public_input(ep.observation())))
            for name in ('rollout.jsonl','events.jsonl'): (d/name).write_text('')
            response=dict(calls=[dict(name='assay',arguments=dict(compound_id=-1,rationale='Invalid.'))],
                rollout_sha256=digest(d/'rollout.jsonl'),events_sha256=digest(d/'events.jsonl'))
            (d/'response.json').write_text(json.dumps(response))
            seen=[]
            async def policy(public,path):
                seen.append(public)
                return dict(calls=response['calls'])
            config=dict(parent_root=str(parent),abort_scope='episode')
            result=await episode(root,ROW,1,config,policy=policy)
            self.assertEqual(result['status'],'protocol_failure')
            self.assertEqual([p['correction_feedback']['attempt'] for p in seen],[2,3])
            self.assertEqual(result['metrics']['query_count'],0)
            self.assertEqual(verify_episode(root,ROW,1,config)['new_attempts'],2)


if __name__=='__main__': unittest.main()
