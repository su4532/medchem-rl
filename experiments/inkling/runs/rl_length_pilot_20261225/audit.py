"""Recalculate credit on the 24 original groups following the saved starting state."""
from pathlib import Path
from collections import Counter
import json,gzip,sys,hashlib
from tml_renderers import renderers
from tail_cost import adjust, summarize, verify_tokenizer, LIMIT
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'rl_multitarget20_ppo400_20261223'
OLD=ROOT/'results'
sys.path.insert(0,str(HERE.parent/'rl_rorgamma_three_assay_dense_20261209/source'))
from credit import turn_advantages

def read(p):return json.loads(p.read_text())
def main():
    src=read(OLD/'resume.json')['milestones']['300']
    session=OLD/'sessions'/src.split('/')[2].replace(':','-')
    tok=renderers.Inkling2(effort=.05).tokenizer
    verify_tokenizer(tok)
    train=read(OLD/'selection.json')['training_targets']
    plan=read(ROOT/'panel-plan.json')
    n=308
    prev=read(session/f'group-{n:03d}'/'metrics.json')
    assert prev['updates']==300 and prev['signal']
    stats=[]
    def episode(d):
        ep=read(d/'result.json')
        turns=[]
        for path in sorted(d.glob('turn-*.json.gz')):
            with gzip.open(path) as f:t=json.load(f)
            assert t['turn']==len(turns) and len(t['output_ids'])==len(t['sampling_logps'])
            turns.append(t)
        assert ep['turns']==len(turns)
        return ep,turns
    for g in range(n+1,n+25):
        folder=session/f'group-{g:03d}'
        m=read(folder/'metrics.json')
        assert m['target']==train[(g-1)%len(train)]
        scores,traces=zip(*(episode(folder/f'sample-{i:02d}') for i in range(8)))
        assert all(s['seed']==plan['seed_domains']['training']+(g-1)*8+i for i,s in enumerate(scores))
        assert all(s['behavior_version']==src.split('/')[2]+'/update-'+str(prev['updates']) for s in scores)
        values,credit=turn_advantages(scores,traces)
        assert credit==read(folder/'credit.json')
        assert any(v!=0 for row in values for v in row)==m['signal']
        assert adjust(scores,traces,values,False)[0]==values
        charged,audit=adjust(scores,traces,values,True,tok)
        row=dict(group=g,target=m['target'],signal=m['signal'],updates=m['updates'],
                **summarize(audit,scores[0]['elite_count']))
        stats.append(row)
        print(json.dumps(row),flush=True)
        prev=m
    totals={k:sum(row[k] for row in stats) for k in stats[0] if k not in ('group','target','updates')}
    result=dict(checkpoint=src,groups=24,rollouts=192,training_order=train,
                old_group_offset=n,totals=totals,rows=stats)
    p=HERE/'verified-training.json'
    if p.exists():assert result==read(p)
    else:p.write_text(json.dumps(result,indent=2))
    print('Verified',totals)
if __name__=='__main__':main()
