from guard import CycleGuard, WarningAt
from audit import D,load
import csv
def test_guard():
    a=CycleGuard()
    assert a.feed([3]*255) is None
    assert a.feed([3])==WarningAt(1,0,256)
    assert a.feed([4])==a.first
    for p in [1,5,7,32,33,63,64]:
        seq=[-1]+list(range(p))*max(8,256)
        threshold=max(256,p*8)
        assert CycleGuard().feed(seq[:threshold]) is None
        assert CycleGuard().feed(seq)==WarningAt(p,1,threshold+1)
    assert CycleGuard().feed(list(range(65))*100) is None
    assert CycleGuard().feed([1]*255+[2]+[1]*255) is None
    assert CycleGuard().feed(list(range(10_000))) is None
    assert CycleGuard().feed(list(range(20))*9) is None
    assert CycleGuard().feed(list(range(1000))+list(range(1000))) is None
def test_archive():
    n=0
    flags=0
    for r in csv.DictReader(open('calls.csv')):
        path=D/r['protocol']/r['policy']/r['feedback']/('%02d-sample.json.gz'%int(r['round']))
        ids=load(path)['sequences'][0]['tokens']
        g=CycleGuard()
        # Deliberately run over every channel for an offline comparison with the complete-path detector.
        for i in range(0,len(ids),103):
            if g.feed(ids[i:i+103]):break
        assert (g.first.end if g.first else 0)==int(r['flag256_at'])
        flags+=int(g.first is not None)
        n+=1
    assert n==114 and flags==8
    print(n, 'offline completions matched the independent batch implementation including flag positions,',flags,'alerts.')
if __name__=='__main__':
    test_guard()
    test_archive()
