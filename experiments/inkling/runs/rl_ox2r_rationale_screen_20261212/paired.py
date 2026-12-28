"""Matched fresh replicates of two archived rationales for the same first action."""
import asyncio, fcntl, itertools, json, time
from statistics import mean
from screen import p, tinker, OUT, ROOT, WORK, PILOT, CONFIRM, read_trace, prepare
DEST=OUT/'rationale-comparison'
async def run():
    b,rows,graph=prepare()
    p.engine.OUT=DEST
    b=p.Backend(b.config,p.engine.Meter(b.config))
    first=rows['12']
    orig=p.read(PILOT/'plan.json')
    path=WORK/orig['source']
    assert p.digest(path)==orig['source_sha256']
    r=read_trace(path)
    assert r['behavior_version']==p.FREE_MODEL and r['assay_committed'] and r['action']==orig['archived_action']
    prior=dict(first,prefix_actions=[r['action']])
    cases=dict(screen=first,pilot=prior)
    obs=[p.observation(p.Episode(c,graph),(),b.config['contract']) for c in cases.values()]
    assert obs[0].keys()==obs[1].keys() and [k for k in obs[0] if obs[0][k]!=obs[1][k]]==['prior_decisions']
    assert p.render(b.renderer,obs[1],b.config)[1].to_ints()==p.read(PILOT/'reset-prompt.json')['tokens']
    plan=dict(seeds=CONFIRM,actions={k:v['prefix_actions'] for k,v in cases.items()},script_sha256=p.digest(__file__),
              screen_sha256=p.digest(OUT/'plan.json'),pilot_sha256=p.digest(PILOT/'plan.json'),
              endpoint='Mean paired difference in full-pool elite recall, screen rationale minus pilot rationale, 16 fresh seeds, excluding screening samples')
    if (DEST/'plan.json').exists(): assert p.read(DEST/'plan.json')==plan
    else:p.save(DEST/'plan.json',plan)
    assert (OUT/'report.json').exists()
    reuse=p.read(OUT/'report.json')['selected']=='12'
    svc=tinker.ServiceClient(display_name='OX2R two archived rationales matched seeds')
    ok=False
    try:
        sampler=b.limit(await b.meter.wait(svc.create_sampling_client(base_model=p.FREE_MODEL)))
        results={}
        for arm,case in cases.items():
            counts=[]
            for i in range(2):
                folder=OUT/f'confirm-{i}'/'12' if arm=='screen' and reuse else DEST/arm/str(i)
                if arm=='screen' and reuse: assert len(list(folder.glob('sample-*/result.json')))==8
                seeds=CONFIRM[i*8:(i+1)*8]
                scores,rec=await b.batch(sampler,folder,seeds,p.FREE_MODEL,case,graph)
                assert [x['seed'] for x in scores]==seeds
                assert all(x['new_assays']==4 and x['termination']=='budget_exhausted' and x['elite_count']==3 for x in scores)
                counts.extend(x['new_elites'] for x in scores)
                print(arm,counts,flush=True)
            results[arm]=dict(counts=counts,hits=sum(x>0 for x in counts),mean_recall_percent=100*mean(counts)/3)
        delta=[a-b for a,b in zip(results['screen']['counts'],results['pilot']['counts'])]
        nz=[x for x in delta if x]
        pval=sum(abs(sum(x*s for x,s in zip(nz,signs)))>=abs(sum(delta)) for signs in itertools.product([-1,1],repeat=len(nz)))/2**len(nz)
        report=dict(results=results,delta_pp=100*mean(delta)/3,delta_counts=delta,paired_sign_flip_two_sided=pval,matched_seeds=len(delta))
        print(json.dumps(report),flush=True)
        p.save(DEST/'report.json',report)
        ok=True
    finally:
        await asyncio.wait_for(svc.close('success' if ok else 'errored'),timeout=30)
if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with (DEST/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (DEST/'report.json').exists():asyncio.run(run())
