"""Exercise complete reporting with deterministic, tool-free synthetic episodes."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark import digest,save
import frontier_benchmark as runner
import frontier_report as reporter
from frontier_protocol import StopEpisode,BUDGET,ASSAY_COST,VERSION
from menu import MenuEpisode,MeasuredPool,CONTEXT_KEYS
from test_menu import data


class ReportTests(unittest.TestCase):
    def test_complete_report_replays_stop_and_costs(self):
        pool=MeasuredPool(data(n=2))
        context={k:'Synthetic assay context.' for k in CONTEXT_KEYS}
        def make_episode(row):
            return StopEpisode(MenuEpisode(pool,budget=BUDGET,seed=0,id_key='test',task_context=context))
        def fake_call(runtime,request,prefix):
            obs=json.loads(request['input'][0]['content'])['observation']
            action=obs['candidates'][0]['id'] if obs['query_count']==0 else 'STOP'
            answer=json.dumps(dict(action=action,rationale='This is a prospective synthetic test decision.'))
            usage=dict(input_tokens=10,output_tokens=5,reasoning_output_tokens=2)
            events=[dict(type='thread.started',thread_id='synthetic'),dict(type='item.completed',item=dict(type='agent_message',text=answer)),dict(type='turn.completed',usage=usage)]
            Path(str(prefix)+'.attempt-0.events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
            save(Path(str(prefix)+'.attempt-0.receipt.json'),dict(returncode=0))
            rec=dict(response=dict(status='completed',usage=usage,output=[dict(type='message',role='assistant',content=[dict(type='output_text',text=answer)])]),
                     transport=dict(requested_model='gpt-6-luna',requested_effort='high',route='codex_cli_chatgpt_sign_in',attempt=0,elapsed_seconds=1))
            save(Path(str(prefix)+'.response.json'),rec)
            return rec
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            manifest=dict(environments={f'e{i}':dict(environment_id=f'e{i}',provenance_group=f'g{i}') for i in range(100)},limitations=[])
            save(root/'manifest.private.json',manifest)
            code_hash=digest(runner.__file__)
            save(root/'benchmark.json',dict(protocol=VERSION,budget=BUDGET,assay_cost=ASSAY_COST,
                 code_sha256={'frontier_benchmark.py':code_hash},reproducibility='Synthetic test only.'))
            (root/'baselines').mkdir()
            baseline=[]
            for policy in ['random','knn-sar','immediate-stop']:
                episode=make_episode(None);actions=[]
                while not episode.observation()['terminated']:
                    action='STOP' if policy=='immediate-stop' else episode.observation()['candidates'][0]['id']
                    actions.append(action);episode.step({'action':action})
                baseline.extend(dict(policy=policy,replicate=i,actions=actions,metrics=episode.evaluation())
                                for i in range(1 if policy=='immediate-stop' else 20))
            with patch.object(runner,'create_episode',make_episode),patch.object(runner,'call',fake_call):
                for name,row in manifest['environments'].items():
                    runner.run_episode(root,row,'luna-high','gpt-6-luna','high')
                    save(root/'baselines'/(name+'.json'),dict(records=baseline,manifest_sha256=digest(root/'manifest.private.json'),code_sha256=code_hash))
            with patch.object(reporter,'load_manifest',return_value=manifest),patch.object(reporter,'create_episode',make_episode),\
                 patch.object(reporter,'ARMS',[('luna-high','gpt-6-luna','high')]),patch.object(reporter,'plot'),\
                 contextlib.redirect_stdout(io.StringIO()):
                result=reporter.report(root,require_complete=True)
            self.assertEqual(result['audit']['replayed_decisions'],200)
            self.assertEqual(result['audit']['baseline_episodes_replayed'],4100)
            summary=result['summary']['luna-high']
            self.assertAlmostEqual(summary['mean_net_reward'],summary['mean_gain']-ASSAY_COST)
            self.assertEqual(summary['stop_fraction'],1.)
            self.assertEqual(result['summary']['immediate-stop']['mean_net_reward'],0.)
            self.assertTrue((root/'per_environment.csv').exists())
            # A provider rejection is an external terminal event, never a fake
            # STOP action or an assay. Keep earned reward and report it separately.
            failed=root/'runs/luna-high/e0'
            (failed/'evaluation.private.json').unlink()
            for suffix in ('.response.json','.transition.json'):
                (failed/('step-001'+suffix)).unlink()
            message='Invalid prompt: your prompt was flagged as potentially violating our usage policy. Please try again with a different prompt: https://platform.openai.com/docs/guides/reasoning#advice-on-prompting'
            rejected=[dict(type='thread.started',thread_id='rejected'),dict(type='turn.started'),
                      dict(type='error',message=message),dict(type='turn.failed',error=dict(message=message))]
            (failed/'step-001.attempt-0.events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in rejected))
            save(failed/'step-001.attempt-0.receipt.json',dict(returncode=1))
            (failed/'error.txt').write_text('Preserved provider rejection.\n')
            save(root/'failure-policy.json',dict(version='provider-rejection-terminal-v1'))
            with patch.object(reporter,'load_manifest',return_value=manifest),patch.object(reporter,'create_episode',make_episode),\
                 patch.object(reporter,'ARMS',[('luna-high','gpt-6-luna','high')]),patch.object(reporter,'plot'),\
                 contextlib.redirect_stdout(io.StringIO()):
                rejected_result=reporter.report(root,require_complete=True)
            self.assertEqual(rejected_result['status'],'complete_with_provider_failures')
            self.assertEqual(rejected_result['model_episodes'],{'luna-high':99})
            self.assertEqual(rejected_result['provider_failed_episodes'],{'luna-high':1})
            self.assertEqual(rejected_result['accounted_model_episodes'],100)
            self.assertEqual(rejected_result['audit']['replayed_decisions'],199)
            self.assertEqual(rejected_result['audit']['provider_rejected_episodes'],1)
            self.assertAlmostEqual(rejected_result['summary']['luna-high']['stop_fraction'],.99)
            self.assertAlmostEqual(rejected_result['summary']['luna-high']['provider_failure_fraction'],.01)
            self.assertEqual(rejected_result['summary']['luna-high']['mean_queries_used'],1)
            self.assertEqual(rejected_result['summary']['luna-high']['mean_net_reward'],summary['mean_net_reward'])
            self.assertEqual(rejected_result['complete_environment_sensitivity']['paired_environments'],99)
            # Fail closed if a rejection transcript also contains a generated answer.
            rejected.insert(2,dict(type='item.completed',item=dict(type='agent_message',text='An answer.')))
            (failed/'step-001.attempt-0.events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in rejected))
            self.assertIsNone(reporter.provider_rejection(failed))


if __name__=='__main__':
    unittest.main()
