"""Read-only analysis of archived responses and pre-optimizer credits. No model calls."""
import gzip,hashlib,json,sys,statistics
from pathlib import Path
W=Path.cwd()
A=W/'rl_async32_450_20261227'
S=W/'rl_length_from400_20261226'
O=W/'rl_multitarget20_ppo400_20261223'
def read(f):return json.loads(f.read_bytes())
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert read(A/'heldout/verified.json')['hashes']['report.json']==digest(A/'heldout/report.json')
assert read(A/'main/verified.json')['hashes']['report.json']==digest(A/'main/report.json')
assert digest(S/'length_cost.py')==read(W/'rl_async_guard_450_20261226/pilot/plan.json')['cost']
sys.path.insert(0,str(S))
import length_cost as cost
plan=read(A/'heldout/plan.json')
def evalrows():
    prompts={}; budgets={};rows=[]
    for step,folder in [(450,S/'results'),(500,A/'heldout'),(0,O/'results'),(300,O/'results'),(400,W/'rl_length_from365_20261225/results')]:
        d=folder/'evaluation'/('base' if not step else f'update-{step}')
        for target in plan['targets']:
            summary=read(d/target/'summary.json')
            assert len(summary['episodes'])==8
            for j,s in enumerate(summary['episodes']):
                seed=s['seed']
                assert plan['seeds'][target][j]==seed
                meta=s['environment_id'],s['total_budget'],s['elite_count']
                assert budgets.setdefault(seed,meta)==meta
                total=0
                for k in range(s['turns']):
                    x=json.loads(gzip.decompress((d/target/f'sample-{j:02d}'/f'turn-{k:03d}.json.gz').read_bytes()))
                    assert x['seed']==seed and x['behavior_version']==summary['policy']
                    if k==0:
                        key=hashlib.sha256(json.dumps([x['input_ids'],x['sampling_params']],sort_keys=True).encode()).hexdigest()
                        assert key==prompts.setdefault(seed,key),(target,step,seed)
                    m=cost.measure(x)
                    total+=m['generated']
                    # Fraction of 16-token windows in final 1024 tokens already seen in those 1024 tokens.
                    tail=x['output_ids'][-1024:]
                    grams=[tuple(tail[z:z+16]) for z in range(len(tail)-15)]
                    dup=1-len(set(grams))/len(grams) if grams else 0
                    rows.append([step,target,j,k,m['assay_index'],m['generated'],m['reasoning'],m['visible'],int(m['cutoff']),int(m['committed']),round(dup,5),s['total_budget'],s['new_assays'],s['elite_count'],s['elite_recovered'],int(x['immediate_reward']>0)])
                assert total==s['output_tokens']
        print('checked',step,len(rows),file=sys.stderr,flush=True)
    print(json.dumps(rows))
def trainrows():
    rows=[]
    def load(root,rel,mode,update,lag):
        p=root/rel
        m=read(p/'metrics.json')
        audit=read(p/'applied.json')
        assert len(audit)==8
        assert sum(v['reasoning'] for seq in audit for v in seq)==m['reasoning_tokens']
        for j,seq in enumerate(audit):
            s=read(p/f'sample-{j:02d}'/'result.json')
            E=s['elite_count']
            assert len(seq)==s['turns'] and sum(v['generated'] for v in seq)==s['output_tokens']
            for v in seq:
                assert abs(v['original']-v['local_cost']-v['applied'])<1e-9
                rows.append([mode,update,lag,m['target'],j,v['turn'],v['assay_index'],v['generated'],v['reasoning'],v['visible'],int(v['cutoff']),int(v['committed']),E,v['original'],v['local_cost'],v['applied'],int(s['immediate_rewards'][v['assay_index']]>0) if v['committed'] else 0])
    root=S/'results'
    session=read(root/'resume.json')['checkpoint'].split('/')[2].replace(':','-')
    for n in range(412,462):
        f=f'sessions/{session}/group-{n:03d}'
        m=read(root/f/'metrics.json')
        assert m['updates']==n-11 and m['signal']
        load(root,f,'sync8',n-11,0)
    root=W/'rl_async_guard_450_20261226/pilot'
    for rel in read(root/'resume.json')['committed']:
        m=read(root/rel/'metrics.json')
        load(root,rel,'async16',m['updates'],m['lag'])
    for name in ('stage1','stage2','main'):
        root=A/name
        for rel in read(root/'resume.json')['committed']:
            m=read(root/rel/'metrics.json')
            for g in m['groups']:
                load(root,rel+f"/group-{g['index']:02d}",'async32',m['updates'],m['lag'])
    print(json.dumps(rows))
if sys.argv[1]=='heldout':evalrows()
else:trainrows()
