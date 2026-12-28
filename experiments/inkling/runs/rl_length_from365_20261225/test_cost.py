import unittest
from length_cost import adjust,measure,verify_tokenizer,THRESHOLD,LIMIT,MAX_ELITES,CUTOFF_ELITES,THINK,TEXT,MODEL,END,EOS

def mock(n=100,cap=False,final=3,reasoning=True):
    ids=([MODEL,THINK]+[17]*n+[END] if reasoning else [])+[MODEL,TEXT]+[16]*final+[END,EOS]
    if cap:ids=ids[:LIMIT]
    return dict(output_ids=ids,stop_reason='length' if cap else 'stop',ended_with_eos=not cap,
                sampling_params={'max_tokens':LIMIT},turn=1,assay_index=1,assay_committed=not cap,
                input_ids=[18]*16000)

class TestCost(unittest.TestCase):
    def test_channels(self):
        self.assertEqual(measure(mock(123,final=14000))['fraction'],0.)
        self.assertEqual(measure(mock(0,final=14000,reasoning=False))['fraction'],0.)
        self.assertEqual(measure(mock(THRESHOLD))['fraction'],0.)
        self.assertEqual(measure(mock(12288))['fraction'],.5)
        self.assertEqual(measure(mock(16384,True))['fraction'],1.)
        self.assertEqual(measure(mock(100,True,final=16384))['fraction'],1.)
        m=mock()
        m['output_ids']=[MODEL,THINK,3,END]+m['output_ids']
        self.assertEqual(measure(m)['reasoning'],101)
        self.assertEqual(measure(m)['visible'],3)
    def test_boundary_and_cutoff(self):
        self.assertEqual((THRESHOLD,LIMIT,MAX_ELITES,CUTOFF_ELITES),(8192,16384,.10,.50))
        for e in [1,3,7]:
            rs=[dict(elite_count=e,immediate_rewards=[]) for _ in range(8)]
            for packet,exp in [(mock(8191),0),(mock(8192),0),(mock(8193),.10/8192),
                               (mock(12288),.05),(mock(16370),.10*(16370-8192)/8192),
                               (mock(0,False,final=15000),0),
                               (mock(16000,True,final=2000),.5),
                               (mock(0,True,final=20000,reasoning=False),.5)]:
                vals,details=adjust(rs,[[packet] for i in range(8)],[[0.] for i in range(8)],True)
                self.assertAlmostEqual(vals[0][0]*e,-exp)
                self.assertAlmostEqual(details[0][0]['local_cost']*e,exp)
    def test_bad_packets(self):
        for m in (mock(17000),mock(51,True),dict(mock(),stop_reason='timeout'),dict(mock(),ended_with_eos=False)):
            with self.assertRaises(ValueError):measure(m)
    def test_groups(self):
        for e in (3,4,5,7):
            r=[dict(elite_count=e,immediate_rewards=[]) for _ in range(8)]
            t=[[mock(LIMIT,True)] for _ in range(8)]
            v=[[0.]]*8
            self.assertEqual(adjust(r,t,v,False)[0],v)
            new,audit=adjust(r,t,v,True)
            self.assertTrue(all(lane==[-CUTOFF_ELITES/e] for lane in new))
            r[0]['immediate_rewards']=[1/e]
            t[0]=[mock(14500),mock(LIMIT,True)]
            v[0]=[1/(7*e),0.]
            self.assertGreater(adjust(r,t,v,True)[0][0][0],0.)
            t[0][0]=mock(112)
            self.assertEqual(adjust(r,t,v,True)[0][0][0],v[0][0])
            bad=mock(12288)
            bad['assay_committed']=False
            t[0]=[bad,mock(100)]
            new,_=adjust(r,t,v,True)
            self.assertAlmostEqual(new[0][0],v[0][0]-.05/e)
            self.assertEqual(new[0][1],v[0][1])
if __name__=='__main__':unittest.main()
