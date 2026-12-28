"""Check the external continuation gate with fixtures isolated from all runs."""
import json
from pathlib import Path
import tempfile,unittest
from unittest.mock import patch
import gate

def write(d,v):
    d.parent.mkdir(parents=True,exist_ok=True)
    d.write_text(json.dumps(v))

class TestGates(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        (self.root/'continuation.json').write_bytes((gate.HERE/'continuation.json').read_bytes())
        # A deterministic reference replaces the private control run in this test only.
        self.enter_fixture_reference()
        ref=gate.read(gate.REF/'report.json')
        plan=gate.read(gate.REF/'plan.json')
        cursor=plan['origin']['checkpoint']
        for i in [1,2]:
            d=self.root/f'stage{i}'
            write(d/'plan.json',dict(plan,origin=cursor,start=450+4*(i-1),group_seed0=plan['group_seed0']+64*(i-1),
                                     sources={},group_weight=.5,groups_per_update=2))
            groups=ref['groups']
            batches=[dict(g,session_peak=32) for g in groups[::2]]
            end=f'fixture-{i}'
            r=dict(ref,pairs=batches,steps=4,lagged_steps=3,peak_requests=32,updates=450+4*i,
                   committed_session_seconds=2500,checkpoint=end)
            write(d/'report.json',r)
            write(d/'resume.json',dict(updates=r['updates'],checkpoint=end))
            write(d/'verified.json',dict(groups=8,rollouts=64,origin=cursor,checkpoint=end,steps=4,lagged=3,
                hashes={k:gate.sha(d/k) for k in ('report.json','resume.json','plan.json')}))
            cursor=end
        self.patch=patch.object(gate,'HERE',self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
    def enter_fixture_reference(self):
        reference=self.root/'fixture'
        groups=[dict(n=8, assays=160, total_tokens=80000, cutoffs=1, invalid_actions=1,
                     mean_recall_percent=35., lag=int(i>0), signal=True, clipped_frac=.02,
                     kl=.005, surrogate_clipped_frac=.01, active_tokens=1200, gradient_norm=.4,
                     training_seconds=10, session_peak=16, target=str(i)) for i in range(8)]
        write(reference/'report.json',dict(complete=True, rollouts=64, max_lag=1, groups=groups, committed_session_seconds=3500, overlap_seconds=30))
        write(reference/'plan.json',dict(origin=dict(checkpoint="fixture-start"),group_seed0=10,
             group_order=[g['target'] for g in groups],bounds=dict(kl=.02,clipped_frac=.15),
             rule=dict(same_outside_limit=.05)))
        config=self.root/'continuation.json'
        rule=gate.read(config)
        write(config,dict(rule,reference_report_sha256=gate.sha(reference/'report.json')))
        patcher=patch.multiple(gate,REF=reference,RULE_HASH=gate.sha(config))
        patcher.start()
        self.addCleanup(patcher.stop)

    def replace(self,key,val):
        d=self.root/'stage2'
        r=gate.read(d/'report.json')
        r[key]=val
        write(d/'report.json',r)
        v=gate.read(d/'verified.json')
        v['hashes']['report.json']=gate.sha(d/'report.json')
        write(d/'verified.json',v)
    def test_accept(self):
        result=gate.gate()
        self.assertTrue(result['accepted'])
        self.assertEqual(result['start_update'],458)
        self.assertEqual(result['trial']['rollouts'],128)
        self.assertEqual(result['origin'],'fixture-2')
    def test_reject_slower(self):
        self.replace('committed_session_seconds',4900)
        self.assertFalse(gate.gate()['checks']['speed'])
    def test_reject_bad_cutoffs(self):
        groups=gate.read(self.root/'stage2/report.json')['groups']
        for g in groups:g['cutoffs']=6
        self.replace('groups',groups)
        self.assertFalse(gate.gate()['checks']['cutoffs'])
    def test_reject_recall_drop(self):
        groups=gate.read(self.root/'stage2/report.json')['groups']
        for g in groups:g['mean_recall_percent']=0
        self.replace('groups',groups)
        self.assertFalse(gate.gate()['checks']['recall'])
    def test_stop_on_unverified(self):
        write(self.root/'stage2/report.json',{})
        self.assertRaises(AssertionError,gate.gate)
    def test_stop_on_rejection(self):
        write(self.root/'stage1/sessions/a/pair-00/reject.json',{})
        self.assertRaises(AssertionError,gate.gate)
    def test_stop_on_drift(self):
        groups=gate.read(self.root/'stage2/report.json')['groups']
        groups[2]['kl']=.03
        self.replace('groups',groups)
        self.assertRaises(AssertionError,gate.gate)
if __name__=='__main__':unittest.main()
