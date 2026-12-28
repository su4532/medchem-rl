"""Rescore saved turns from 451–500, holding every sampled action and reward fixed."""
from repetition_stats import z, get, flag, v

rows = [x for x in z if x.mode == 'async32' and 451 <= x.step <= 500]
assert len(rows) == 13427
valid = [x for x in rows if get(x).ok]
positive = [x for x in valid if get(x).applied > 1e-10]
repeated = [x for x in positive if flag(x)]

def credit(x, peak, repeat):
    """Turn-level advantage, expressed in elite units before group averaging."""
    t = get(x)
    ramp = max(0, min(1, (x.think - 8192) / 8192))
    return t.adv * t.E - (0.5 if x.cut else peak * ramp + repeat * int(flag(x)))

assert all(abs(credit(x,0.1,0) - get(x).applied * get(x).E) < 1e-8 for x in rows)
print('Offline replay of turn-level penalties at updates 451–500')
print('Valid choices', len(valid), 'currently positive', len(positive))
print('Positive flagged choices', len(repeated), 'under threshold',sum(x.think <= 8192 for x in repeated),
      'immediate elite hits', sum(get(x).hit for x in repeated))
print('First flagged cutoff', min(x.step for x in rows if x.cut and flag(x)))
print('First flagged positive valid turn', min(x.step for x in repeated))
print('Counts of positive valid choices that would lose positive credit')
print('length peak | extra repetition cost | flagged | unflagged | immediate hits across both')
for peak, repeat in [(.1,0),(.5,0),(1,0),(.1,.5),(.1,1)]:
    lost = [x for x in positive if credit(x,peak,repeat) <= 1e-10]
    n = sum(flag(x) for x in lost)
    print(peak, repeat, n, len(lost)-n, sum(get(x).hit for x in lost), sep=' | ')
for step in (450,500):
    w = [x for x in v if x.step == step]
    print('Held-out',step,'flagged',sum(flag(x) for x in w),'of',len(w))
