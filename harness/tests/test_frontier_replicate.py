import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import frontier_replicate as runner
import frontier_replicate_report as report
import frontier_extension as ext
from benchmark import save
from frontier_protocol import StopEpisode,BUDGET
from menu import MenuEpisode,MeasuredPool,CONTEXT_KEYS
from test_menu import data


class ReplicateTests(unittest.TestCase):
    def test_independent_directories_and_resume(self):
        pool=MeasuredPool(data(n=2));context={k:'Synthetic assay.' for k in CONTEXT_KEYS};row={'environment_id':'e','provenance_group':'g'};calls=[]
        def episode(row):return StopEpisode(MenuEpisode(pool,budget=BUDGET,seed=0,id_key='test',task_context=context))
        def call(root,request,prefix):
            path=Path(str(prefix)+'.response.json')
            if path.exists():return json.loads(path.read_text())
            calls.append((root.name,request));value={'response':{'status':'completed','output':[{'type':'message','role':'assistant','content':[{'type':'output_text','text':json.dumps({'action':'STOP','rationale':'The measured evidence supports stopping.'})}]}]},'transport':{}}
            save(path,value);return value
        with tempfile.TemporaryDirectory() as d,patch.object(ext,'create_episode',episode),patch.object(ext,'call',call):
            root=Path(d);first=runner.episode(root/'replicate-2',row,'sol-high','gpt-6.1-sol','high');second=runner.episode(root/'replicate-3',row,'sol-high','gpt-6.1-sol','high')
            self.assertEqual(runner.episode(root/'replicate-2',row,'sol-high','gpt-6.1-sol','high'),first)
            self.assertEqual(len(calls),2);self.assertEqual(calls[0][1],calls[1][1]);self.assertEqual(first,second)
    def test_known_within_environment_variance(self):
        values=np.array([[0,10],[1,11],[2,12]],dtype=float);v=report.variability(values)
        self.assertEqual(v['rms_within_environment_sd'],1);self.assertEqual(v['mean_within_environment_range'],2)
        self.assertAlmostEqual(v['nominal_single_repeat_mean_mcse'],1/np.sqrt(2));self.assertAlmostEqual(v['nominal_triplicate_mean_mcse'],1/np.sqrt(6))
    def test_pairing_clusters_and_failures(self):
        names=['e0','e1'];records=[];actions={}
        for rep in (1,2,3):
            for arm,_,_ in runner.ARMS:
                for i,n in enumerate(names):
                    value=float(i*10+rep-1)
                    records.append(dict(replicate=rep,arm=arm,environment=n,group='g'+str(i),net_reward=value,gain=value,queries_used=rep,stopped=1,model_failed=int(rep==1 and i==0)))
                    actions[rep,arm,n]=['A','STOP'] if rep<3 else ['B','STOP']
        indices=np.array([[0,0],[0,1],[1,0],[1,1]])
        result,rows,_=report.analyze(list(reversed(records)),actions,names,indices)
        self.assertEqual(result['episodes'],48);self.assertEqual(result['summary']['sol-high']['replicate_means'],[5,6,7])
        self.assertEqual(result['summary']['sol-high']['mean_net_reward'],6)
        # Resampling the two whole environments gives these bounds; treating
        # six repeat rows as independent observations would produce others.
        self.assertEqual(result['summary']['sol-high']['net_reward_ci95'],[1.375,10.625])
        self.assertEqual(result['summary']['sol-high']['reward_variability']['rms_within_environment_sd'],1)
        self.assertEqual(result['summary']['sol-high']['failures_by_replicate'],[1,0,0])
        self.assertAlmostEqual(result['summary']['sol-high']['first_action_agreement'],1/3)
        self.assertEqual(len(result['model_comparisons']),28);self.assertEqual(len(result['replicate_changes']),24)
        self.assertEqual(result['complete_environment_sensitivity']['remaining'],1)
        self.assertEqual(len(rows),16)
        with self.assertRaises(ValueError):report.analyze(records+[records[0]],actions,names,indices)
    def test_codex_provider_rejection_generalizes_to_all_seven_conditions(self):
        with patch.object(report,'provider_rejection',return_value={'decision_index':4}):
            report.verify_failure(Path('.'),Path('run/step-004'),{'model':'gpt-6.1-sol'},{'kind':'provider_rejection','decision_index':4})
        with patch.object(report,'provider_rejection',return_value=None):
            with self.assertRaises(ValueError):report.verify_failure(Path('.'),Path('run/step-004'),{'model':'gpt-6-luna'},{'kind':'provider_rejection','decision_index':4})
    def test_unknown_model_cannot_fall_back(self):
        with self.assertRaises(ValueError):runner.dispatch(Path('.'),{'model':'paid/unknown'},Path('step-000'))

    def test_routing_notification_recovers_saved_answer_without_inference(self):
        events=[dict(type='thread.started',thread_id='synthetic'),
                dict(type='error',message='Reconnecting... 2/5 (workspace routing discovery failed)'),
                dict(type='item.completed',item=dict(type='agent_message',text='{}')),
                dict(type='turn.completed',usage=dict(input_tokens=10,output_tokens=5))]
        self.assertEqual(runner.codex.parse_completed_events(events,0),('{}',events[-1]['usage']))
        for invalid in (events[:-1],events[0:2]+events[3:],events+[events[2]],
                        events+[dict(type='error',message='unrecognized failure')],
                        events+[dict(type='item.started',item=dict(type='command_execution'))]):
            with self.assertRaises(ValueError):runner.codex.parse_completed_events(invalid,0)
        with self.assertRaises(ValueError):runner.codex.parse_completed_events(events,1)
        with tempfile.TemporaryDirectory() as d,patch.object(runner.codex.subprocess,'run',side_effect=AssertionError('No inference allowed')):
            prefix=Path(d)/'step-000';stem=Path(str(prefix)+'.attempt-0')
            Path(str(stem)+'.events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
            save(Path(str(stem)+'.receipt.json'),dict(returncode=0,elapsed_seconds=1))
            request=dict(model='gpt-6.1-sol',reasoning=dict(effort='high'),tools=[],tool_choice='none',instructions='Test.',input=[])
            result=runner.dispatch(Path(d),request,prefix)
            self.assertEqual(result['transport']['attempt'],0)
            self.assertEqual(result['transport']['reconnect_notifications'],1)

    def test_exact_dns_fallback_notice_does_not_relax_completion_or_tools(self):
        events=[dict(type='thread.started',thread_id='synthetic'),
            dict(type='error',message='Reconnecting... waiting for network (Connection failed: error sending request)'),
            dict(type='item.completed',item=dict(type='error',message=runner.HTTPS_FALLBACK)),
            dict(type='item.completed',item=dict(type='agent_message',text='{}')),
            dict(type='turn.completed',usage=dict(input_tokens=10,output_tokens=5))]
        self.assertEqual(runner.codex.parse_completed_events(events,0),('{}',events[-1]['usage']))
        for invalid in (events[:-1],events[:3]+events[-1:],events+[events[-2]],
            events+[dict(type='item.completed',item=dict(type='error',message='Falling back to another model'))],
            events+[dict(type='item.completed',item=dict(type='command_execution'))]):
            with self.assertRaises(ValueError):runner.codex.parse_completed_events(invalid,0)
        with self.assertRaises(ValueError):runner.codex.parse_completed_events(events,1)


if __name__=='__main__':unittest.main()
