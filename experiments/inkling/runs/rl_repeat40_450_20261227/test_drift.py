"""Test lag, identity, numerical validity, clipping, and batch aggregation."""
from drift import *
from types import SimpleNamespace as NS
import unittest
def record(deltas,adv=1):
    record=dict(input_ids=[1,2],output_ids=[3]*len(deltas),sampling_logps=[-5.]*len(deltas))
    r=torch.tensor([-2.]+[v-5. for v in deltas],dtype=torch.float64)
    result=NS(loss_fn_outputs=[{'logprobs':NS(to_torch=lambda:r)}])
    return measure([(record,adv)],result)[0]
def diag(*a):return dict(audits=list(a),loss_sum=0)
class Test(unittest.TestCase):
    def setUp(self):self.bound={'kl':.02,'clipped_frac':.15}
    def test_versions(self):
        d=diag(record([0]*999+[-2]))
        self.assertRaises(native.LikelihoodMismatch,guard,0,d)
        self.assertGreater(guard(1,d,self.bound)['kl'],0)
        for i in [-1,2]:
            self.assertRaises(native.PolicyVersionMismatch,guard,i,d,self.bound)
    def test_kl(self):
        d=diag(record([0]*99+[-4]))
        self.assertLess(aggregate(d['audits'])['clipped_frac'],.15)
        self.assertRaises(native.LikelihoodMismatch,guard,1,d,self.bound)
    def test_clip(self):
        d=diag(record([.19]*20+[0.]*80))
        self.assertLess(aggregate(d['audits'])['kl'],.02)
        self.assertRaises(native.LikelihoodMismatch,guard,1,d,self.bound)
    def test_batch(self):
        early=record([.23]*10);late=record([0]*990)
        for a,b in [(early,late),(late,early)]:
            r=guard(1,diag(a,b),self.bound)
            self.assertAlmostEqual(r['clipped_frac'],.01)
            self.assertAlmostEqual(r['kl'],.01*(math.expm1(.23)-.23))
    def test_sign(self):
        x=record([.23,.23,-.3],1);y=record([.23,.23,-.3],-1)
        self.assertEqual((x['outside'],y['outside']),(3,3))
        self.assertEqual((x['surrogate_clipped'],y['surrogate_clipped']),(2,1))
    def test_numerics(self):
        for x in [float('inf'),float('nan'),-900.,5.1]:
            self.assertRaises(ValueError,record,[x])
        for lag in (0,1):
            self.assertRaises(native.LikelihoodMismatch,guard,lag,dict(audits=[record([0])],loss_sum=float('nan')),self.bound)
    def test_wire(self):
        cfg=dict(max_tokens=16384,temperature=1.,top_p=1.,top_k=-1,stop=[200006])
        x=dict(input_ids=[1,2],output_ids=[3],sampling_logps=[-.3],behavior_version='x',sampling_params=cfg)
        r=dict(prompt=dict(chunks=[dict(tokens=[1,2])]),behavior_version='x',sampling_params=cfg)
        q=dict(tokens=[3],logprobs=[-.3])
        bind_input(x,r,q)
        for changes in [dict(input_ids=[2,1]),dict(output_ids=[4]),dict(sampling_logps=[-.2]),dict(behavior_version='y')]:
            self.assertRaises(ValueError,bind_input,dict(x,**changes),r,q)
    def test_limits(self):
        self.assertEqual(limits([dict(kl=.006,clipped_frac=.066)]),dict(kl=.012,clipped_frac=.132))
        self.assertEqual(limits([dict(kl=1,clipped_frac=1)]),dict(kl=.03,clipped_frac=.20))
if __name__=='__main__':unittest.main()
