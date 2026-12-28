"""Choose effort only on training histories. Reference runs remain read-only."""
from setup_eval import *
from statistics import mean
from tempfile import TemporaryDirectory


def design(plan,cases):
    levels={'base':plan['calibration']['selected']}
    pin(ROOT/'evaluation-plan.json',dict(plan_sha256=digest(ROOT/'plan.json'),
        target='Full-context vanilla vs archived full-context PPO update 300. One vanilla setting.',
        sensitivity='Compare each pair at the smaller realized output count within target and seed. This horizon depends on behavior.',
        selection_sha256=plan['calibration']['source'],evaluator_sha256=digest(__file__),levels=levels,
        unit='Target, eight paired seeds each. Equal weight per target. All terminations included.',
        expected_rollouts_per_arm=64,token_gap='New / archived mean generated tokens - 1',
        limit=plan['match_tolerance'],secondary_caps=token_limits(plan),
        secondary_method='Replay up to rounded original mean allowance. Count only complete assays.',
        p='Exploratory two-sided paired sign flip across eight targets.'))
    return levels


def path(name,new):
    assert (name,new) in [('base',True),('ppo',False)]
    return OUT/'evaluation'/name if new else REF


async def collect(plan,cases,levels):
    for name,e in levels.items():
        paused()
        folder=path(name,True)
        pending=[k for k in plan['heldout'] if not (folder/k/'summary.json').exists()]
        if not pending:continue
        async with client(name) as sample:
            b=backend(e)
            limited=b.limit(sample)
            # Stagger targets, sharing the original eight-request ceiling.
            slots=asyncio.Semaphore(2)
            async def one(label):
                async with slots:
                    paused()
                    status('sampling',policy=name,effort=e,target=label)
                    scores,lanes=await b.batch(limited,folder/label,plan['seeds'][label],POLICIES[name],*cases[label])
                    value=dict(policy=POLICIES[name],episodes=scores,**orig.score_summary(scores,lanes))
                    pin(folder/label/'summary.json',value)
                    status('target_complete',policy=name,effort=e,target=label,
                           completed=len(list(folder.glob('*/summary.json'))),
                           tokens=mean(x['output_tokens'] for x in scores))
            results=await asyncio.gather(*(one(k) for k in pending),return_exceptions=True)
            for r in results:
                if isinstance(r,BaseException):raise r
        status('arm_complete',policy=name,effort=e)
    status('sampling_complete')


def token_limits(plan):
    return {'high':round(plan['reference_tokens']['ppo'])}


def prefix(s,lane,cap):
    spent=hits=used=0
    for r in lane:
        spent+=len(r['output_ids'])
        if spent>cap:break
        if r['assay_committed']:
            inc=r['immediate_reward']*s['elite_count']
            assert math.isclose(inc,round(inc),abs_tol=1e-9) and round(inc) in [0,1]
            hits+=round(inc)
            used+=1
    assert hits<=s['elite_recovered']
    if spent<=cap:assert hits==s['elite_recovered'] and used==s['new_assays']
    return dict(allowance=cap,tokens=min(spent,cap),assays=used,recovered=hits,recall=100*hits/s['elite_count'])


def account(s,lane,plan,label,i,name,tok):
    assert s['seed']==plan['seeds'][label][i] and s['behavior_version']==POLICIES[name]
    assert s['turns']==len(lane) and s['starting_elite_recall_percent']==0
    assert s['total_budget']==plan['assays'][label]+1
    assert len(set(s['measured_node_ids']))==s['measurements']==s['new_assays']+1<=s['total_budget']
    assert math.isclose(s['elite_recall_percent'],100*s['elite_recovered']/s['elite_count'])
    rows=[measure(r,check=tok) for r in lane]
    assert sum(r['committed'] for r in rows)==s['new_assays']
    assert sum(r['generated'] for r in rows)==s['output_tokens']
    assert sum(r['cutoff'] for r in rows)==int(s['termination']=='output_limit')
    assert all(r['behavior_version']==POLICIES[name] and r['seed']==s['seed'] for r in lane)
    spent=0
    completed=[]
    for r in lane:
        spent+=len(r['output_ids'])
        if r['assay_committed']:
            completed.append([spent,round(r['immediate_reward']*s['elite_count'])])
    assert sum(pair[1] for pair in completed)==s['elite_recovered']
    return dict(seed=s['seed'],completions=completed,prefix={k:prefix(s,lane,n) for k,n in token_limits(plan).items()},termination=s['termination'],assays=s['new_assays'],budget=s['total_budget'],
        recovered=s['elite_recovered'],elites=s['elite_count'],recall=s['elite_recall_percent'],
        inputs=sum(len(r['input_ids']) for r in lane),turns=len(rows),
        **{k:sum(r[k] for r in rows) for k in ('reasoning','visible','generated','invalid','cutoff')})


def stats(rows):
    return dict(n=len(rows),cutoffs=sum(r['cutoff'] for r in rows),
        completed=sum(r['termination']=='budget_exhausted' for r in rows),
        invalid_turns=sum(r['invalid'] for r in rows),
        **{k:mean(r[k] for r in rows) for k in ('recall','generated','reasoning','visible','inputs','turns','assays')})


async def replay(b,plan,cases,name,label,i,new,fixture=False):
    # Reconstruct the entire trajectory from the provider's raw token IDs.
    # No remote client is passed and the archived directories remain read-only.
    saved=path(name,new)/label/f'sample-{i:02d}'
    score=read(saved/'result.json')
    n=score['turns']
    assert n>0
    for tag in ('request','raw','turn'):
        assert len(list(saved.glob(tag+'-*.json.gz')))==n
    with TemporaryDirectory(dir=OUT) as tmp:
        dest=Path(tmp)
        for j in range(n):
            raw=saved/f'raw-{j:03d}.json.gz'
            (dest/raw.name).symlink_to(raw)
        got,lane=await b.episode(None,dest,score['seed'],POLICIES[name],*cases[label])
        assert got==score
        for j,r in enumerate(lane):
            old=provider.read_trace(saved/f'turn-{j:03d}.json.gz')
            if fixture:
                check_wire(b,r['observation'],old)
                assert dict(r,input_ids=old['input_ids'])==old
            else:
                assert r==old
                req=f'request-{j:03d}.json.gz'
                assert provider.read_trace(dest/req)==provider.read_trace(saved/req)
        if fixture:
            assert (await b.episode(None,dest,score['seed'],POLICIES[name],*cases[label]))[0]==score
        return account(score,lane,plan,label,i,name,b.renderer.tokenizer)


async def audit(plan,cases,levels):
    paused()
    panels={}
    for new in (False,True):
        for name in (levels if new else ['ppo']):
            key=name+('_adjusted' if new else '_reference')
            e=levels[name] if new else .05
            b=backend(e)
            targets={}
            for label in plan['heldout']:
                paused()
                source=path(name,new)/label
                summary=read(source/'summary.json')
                assert len(summary['episodes'])==8 and summary['policy']==POLICIES[name]
                rows=[]
                for i,ep in enumerate(summary['episodes']):
                    assert ep==read(source/f'sample-{i:02d}'/'result.json')
                    rows.append(await replay(b,plan,cases,name,label,i,new))
                s=stats(rows)
                assert math.isclose(s['recall'],summary['mean_recall_percent'],abs_tol=1e-9)
                targets[label]=dict(episodes=rows,mean_recall_percent=s['recall'],metrics=s)
                status('verified_target',arm=key,target=label)
            overall=stats([r for t in targets.values() for r in t['episodes']])
            assert overall['n']==64
            if not new:assert overall['generated']==plan['reference_tokens'][name]
            panels[key]=dict(effort=e,metrics=overall,targets=targets)
    def contrast(a,b):
        return orig.compare(panels[a],panels[b],plan['heldout'])
    def match(new,old):
        x=panels[new]['metrics']
        y=panels[old]['metrics']
        gap=x['generated']/y['generated']-1
        return dict(adjusted=new,reference=old,generated_gap=gap,reasoning_gap=x['reasoning']/y['reasoning']-1,
            input_gap=x['inputs']/y['inputs']-1,within_tolerance=abs(gap)<=plan['match_tolerance'],
            target_gaps={l:panels[new]['targets'][l]['metrics']['generated']/panels[old]['targets'][l]['metrics']['generated']-1 for l in plan['heldout']})
    secondary={}
    equal_spend={}
    for budget,pair in [('high',('base_adjusted','ppo_reference'))]:
        def partial(key):
            targets={}
            for l,t in panels[key]['targets'].items():
                episodes=[dict(seed=r['seed'],**r['prefix'][budget]) for r in t['episodes']]
                targets[l]=dict(episodes=episodes,mean_recall_percent=mean(e['recall'] for e in episodes))
            rows=[e for x in targets.values() for e in x['episodes']]
            return dict(targets=targets,summary={k:mean(e[k] for e in rows) for k in ('tokens','recall','assays')})
        base,ppo=map(partial,pair)
        secondary[budget]=dict(policies=pair,allowance=token_limits(plan)[budget],base=base['summary'],ppo=ppo['summary'],
                               ppo_minus_base_pp=orig.compare(base,ppo,plan['heldout']))
        def aligned(a,b):
            targets={}
            for l,t in panels[a]['targets'].items():
                episodes=[]
                for x,y in zip(t['episodes'],panels[b]['targets'][l]['episodes'],strict=True):
                    assert (x['seed'],x['elites'])==(y['seed'],y['elites'])
                    cap=min(x['generated'],y['generated'])
                    hits=[h for n,h in x['completions'] if n<=cap]
                    episodes.append(dict(seed=x['seed'],tokens=cap,assays=len(hits),
                                         recall=100*sum(hits)/x['elites']))
                targets[l]=dict(episodes=episodes,mean_recall_percent=mean(e['recall'] for e in episodes))
            rows=[e for x in targets.values() for e in x['episodes']]
            return dict(targets=targets,summary={k:mean(e[k] for e in rows) for k in ('tokens','recall','assays')})
        x=aligned(*pair)
        y=aligned(*reversed(pair))
        assert x['summary']['tokens']==y['summary']['tokens']
        equal_spend[budget]=dict(policies=pair,base=x['summary'],ppo=y['summary'],
            ppo_minus_base_pp=orig.compare(x,y,plan['heldout']),by_policy={k:v['targets'] for k,v in zip(pair,(x,y))})
    report=dict(equal_spend_sensitivity=equal_spend,common_token_allowance=secondary,assay_budget_percent=20,includes_start=True,panels=panels,
        high=match('base_adjusted','ppo_reference'),
        ppo_minus_base_pp={'high':contrast('base_adjusted','ppo_reference')})
    pin(OUT/'report.json',report)
    paused()
    assert not (ROOT/'STOP').exists()
    save(OUT/'VERIFIED',dict(report_sha256=digest(OUT/'report.json'),plan_sha256=digest(ROOT/'evaluation-plan.json'),
        timestamp=time.time(),replayed=64*len(panels),adjusted=64*len(levels)))
    status('verified',counts={k:v['metrics']['n'] for k,v in panels.items()})


async def main():
    assert sys.argv[1:] in (['--run'],['--verify'],['--check'])
    plan,cases=setup()
    paused()
    if sys.argv[1]=='--check':
        for v in (.05,.58):
            row=await replay(backend(v),plan,cases,'ppo',plan['heldout'][0],0,False,v!=.05)
            print('offline',v,row['turns'],row['generated'])
        print(design(plan,cases))
        return
    levels=design(plan,cases)
    if sys.argv[1]=='--run':await collect(plan,cases,levels)
    else:await audit(plan,cases,levels)


if __name__=='__main__':
    os.umask(0o077)
    with (OUT/'evaluation.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        asyncio.run(main())
