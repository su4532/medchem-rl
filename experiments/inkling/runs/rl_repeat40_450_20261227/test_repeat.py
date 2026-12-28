# Loading drift first can put an older pilot ahead of this suite on sys.path.
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot
assert Path(pilot.__file__).resolve() == Path(__file__).resolve().with_name('pilot.py')
from pilot import repeat_cost as rc
from unittest import TestCase
from test_drift import record
from unittest.mock import patch
from tempfile import TemporaryDirectory
import torch

def req(ids):
    return dict(input_ids=[11,12,13],output_ids=ids,sampling_logps=[-.75]*len(ids),turn=0)
def apply(ids,base,think):
    r=req(ids)
    values,info,metrics=rc.apply([dict(elite_count=4)],[[r]],[[base]],[[dict(reasoning=think,applied=base,cutoff=False)]],.5)
    return values[0][0],info[0][0],metrics

class Credit(TestCase):
    def test_mask(self):
        block=list(range(40))
        ids=[200001,200008]+block+[73]+block+[200010,200001,200004]+block*2+[200010,200006]
        r=req(ids)
        for base in [.25,0.,-.125]:
            v,m,tot=apply(ids,base,81)
            self.assertEqual(m['ranges'],[[43,83]])
            self.assertEqual(tot['repeat40_tokens'],40)
            self.assertEqual(tot['repeat40_original_zero'],int(base==0))
            datum=rc.datum(pilot.native,r,v,16384)
            ctrl=pilot.native.make_datum(r,base*.5,16384)
            self.assertEqual(ctrl.model_input,datum.model_input)
            for field in ['logprobs','target_tokens']:
                self.assertTrue(torch.equal(datum.loss_fn_inputs[field].to_torch(),ctrl.loss_fn_inputs[field].to_torch()))
            expected=ctrl.loss_fn_inputs['advantages'].to_torch().clone()
            expected[2+43:2+83]=(min(base,0)-.125)/2/16384
            self.assertTrue(torch.equal(datum.loss_fn_inputs['advantages'].to_torch(),expected))
            self.assertEqual(len(pilot.native.split_records([[r]],[[v]],131072,24)),1)
    def test_channels(self):
        a=[200001,200008]; end=[200010]; text=[200001,200004]
        block=list(range(40))
        for ids in [text+block*3,a+block[:39]*2,a+block+end+a+block,a+block+end+text+block*2]:
            self.assertEqual(rc.detect(ids)[0],())
        self.assertEqual(rc.detect(a+block*3)[0],((42,122),))
        self.assertEqual(rc.detect(a+[17]*55)[0],((42,57),))
        self.assertEqual(rc.detect(a+block*2+end+a+block*2)[0],((42,82),(125,165)))
    def test_long(self):
        w,info,m=apply([200001,200008]+[42]*16382,-.125,16382)
        self.assertEqual(m['repeat40_tokens'],16342)
        self.assertAlmostEqual(info['extra_cost']*16342,2048*.50/4)
        self.assertLess(w.repeat,w.base)
        self.assertTrue(info['heavy'])
    def test_clipping(self):
        w=rc.Local(.25,-.125,((1,3),))
        self.assertEqual(record([.25,-.30,.26,0.],w)['surrogate_clipped'],2)
        self.assertEqual(record([-.30,.26,.26,.30],w)['surrogate_clipped'],1)
    def test_storage(self):
        with TemporaryDirectory() as d, patch.object(pilot.retention,'ROOT',Path(d)):
            out=Path(d)/'main'; state=dict(committed=[],updates=463);owned=[]
            for k in range(459,464):
                ck=f'tinker://mock/weights/repeat40-s3-{k}'
                state.update(checkpoint=ck)
                owned.append(dict(path=ck,deleted=False,kind='state'))
                state['committed'].append(str(k))
                pilot.save(out/str(k)/'metrics.json',dict(signal=True,session='mock',updates=k,checkpoint=ck))
            pilot.save(out/'resume.json',state)
            self.assertEqual([int(x.split('-')[-1]) for x in pilot.retention.scheduled(out,state,owned)],[459,461,462])
            owned[0]['path']='tinker://unrelated'
            with self.assertRaises(AssertionError):list(pilot.retention.scheduled(out,state,owned))
