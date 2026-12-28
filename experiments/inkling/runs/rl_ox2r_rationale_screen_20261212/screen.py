"""Screen base-policy continuations from archived OX2R assay histories."""
import asyncio, fcntl, gzip, json, sys, time, hashlib
from pathlib import Path
from statistics import mean
from importlib.metadata import version
import tinker
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
OUT=ROOT/'results'
PILOT=WORK/'rl_ox2r_rationale_reset_20261212/results'
PRIOR=WORK/'rl_cross_target_budgets_20261211'
sys.path.insert(0,str(PRIOR))
import train10 as p
from provider import read_trace
BASE=PRIOR/'results/train10/eval/base/OX2R'
ORIG=PILOT/'original_start'
SPEC=[(BASE/'sample-03',[12]),(BASE/'sample-03',[12,44]),(BASE/'sample-03',[12,44,16]),
      (ORIG/'sample-03',[12,16]),(ORIG/'sample-03',[12,16,48]),(BASE/'sample-02',[3,12,16])]
SCREEN=list(range(847770000,847770008))
CONFIRM=list(range(847771000,847771016))
def prepare():
    p.engine.ROOT=ROOT
    p.engine.OUT=OUT
    for rel,h in p.read(p.REF/'frozen-hashes.json').items():
        assert p.digest(p.REF/rel)==h
    plan=p.read(PRIOR/'results/train10/plan.json')
    meta=plan['cases']['OX2R']
    assert meta['split']=='train'
    paths=p.read(p.CANONICAL/'manifest.private.json')['environments'][meta['environment_id']]
    i,g=[Path(paths[x+'_path']) for x in ('input','graph')]
    assert p.digest(i)==meta['input_sha256'] and p.digest(g)==meta['graph_sha256']
    raw=g.read_bytes()
    graph=json.loads(gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw)
    row=dict(p.read(i),prefix_actions=[],budget_percent=10,total_budget=6,additional_budget=5)
    assert len(graph['nodes'])//10==6
    assert sorted(hashlib.sha256(c['amino_acid_sequence'].encode()).hexdigest() for c in row['public_context']['assayed_protein']['chains'])==meta['protein_sequence_sha256']
    cfg=dict(plan['config'],display_name='OX2R replay screening with base Inkling')
    assert cfg['model']==p.FREE_MODEL and not cfg['auxiliary_progress_weight']
    b=p.Backend(cfg,p.engine.Meter(cfg))
    rows={}; states={}
    for folder,ids in SPEC:
        label='-'.join(map(str,ids))
        acts=[]; sources={}
        for turn in range(len(ids)+1):
            path=folder/f'turn-{turn:03d}.json.gz'
            trace=read_trace(path)
            case=dict(row,prefix_actions=list(acts))
            ep=p.Episode(case,graph)
            obs=p.observation(ep,(),cfg['contract'])
            msgs,prompt,_=p.render(b.renderer,obs,cfg)
            assert trace['behavior_version']==p.FREE_MODEL and trace['input_ids']==prompt.to_ints()
            assert trace['observation']==obs and trace['messages']==msgs
            assert obs['prior_decisions']==[dict(rationale=a['rationale']) for a in acts]
            sources[str(path.relative_to(WORK))]=p.digest(path)
            if turn<len(ids):
                assert trace['assay_committed'] and trace['action']['compound_id']==ids[turn]
                acts.append(trace['action'])
        elites=p.elite_nodes(ep)
        assert len(elites)==3 and not (set(ep.measured)&elites)
        assert obs['measurements_remaining']==5-len(ids) and obs['measurements_used']==1+len(ids)
        legal=set(ep.frontier())
        assert len(legal & elites)>=2 and set(c['compound_id'] for c in obs['available_choices'])=={ep.to_id[n] for n in legal}
        states[label]=dict(actions=acts,source_hashes=sources,remaining=5-len(ids),legal=len(legal),accessible_elites=len(legal&elites))
        rows[label]=case
    record=dict(sources=states,metadata=meta,runner_sha256=p.digest(__file__),prior_sha256=p.digest(p.__file__),
                runtime={k:version(k) for k in ('tinker','torch','tml-renderers','numpy')},
                seeds=SCREEN,confirmation_seeds=CONFIRM,config=cfg,selection='Among complete mixed groups maximize fraction nonzero turn advantages, then balance of hits and misses, then remaining assays. Confirm top history on 2 disjoint groups of 8.')
    dest=OUT/'plan.json'
    if dest.exists(): assert p.read(dest)==record
    else:p.save(dest,record)
    return b,rows,graph

async def run():
    b,rows,graph=prepare()
    s=tinker.ServiceClient(display_name=b.config['display_name'])
    ok=False
    try:
        sampler=b.limit(await b.meter.wait(s.create_sampling_client(base_model=p.FREE_MODEL)))
        async def collect(phase,key,seeds):
            p.save(OUT/'progress.json',dict(phase=phase,key=key,time=time.time()))
            folder=OUT/phase/key
            case=rows[key]
            scores,records=await b.batch(sampler,folder,seeds,p.FREE_MODEL,case,graph)
            a,audit=p.turn_advantages(scores,records,assignment='reward_to_go')
            p.save(folder/'advantages.json',audit)
            left=5-len(case['prefix_actions'])
            elites=p.elite_nodes(p.Episode(case,graph))
            ids=[]
            for sc,lane in zip(scores,records):
                ep=p.Episode(case,graph)
                assert lane[0]['assay_index']==0 and sc['starting_elite_recall_percent']==0
                for rec in lane:
                    if rec['assay_committed']:ep.step(rec['action'])
                assert ep.measured==sc['measured_node_ids'] and len(ep.measured)<=6
                ids.append([ep.to_id[n] for n in ep.measured if n in elites])
                assert len(ids[-1])==sc['new_elites']
            hit=sum(bool(x) for x in ids)
            active=sum(v!=0 for lane in a for v in lane)
            turns=sum(map(len,a))
            result=dict(history=key,remaining=left,hits=hit,n=len(scores),elite_ids=ids,
                        recall_percent=mean(sc['elite_recall_percent'] for sc in scores),
                        active=active,turns=turns,active_fraction=active/turns,
                        complete=all(sc['termination']=='budget_exhausted' and sc['new_assays']==left for sc in scores))
            p.save(folder/'summary.json',result)
            print(json.dumps(result),flush=True)
            return result
        results=[await collect('screen',key,SCREEN) for key in rows]
        valid=[r for r in results if r['complete'] and 0<r['hits']<8]
        best=max(valid,key=lambda r:(r['active_fraction'],-abs(4-r['hits']),r['remaining']))['history'] if valid else None
        confirm=[await collect(f'confirm-{i}',best,CONFIRM[i*8:(i+1)*8]) for i in range(2)] if best else []
        p.save(OUT/'report.json',dict(screen=results,selected=best,confirm=confirm,status='complete'))
        p.save(OUT/'progress.json',dict(phase='complete',time=time.time()))
        ok=True
    finally:
        await asyncio.wait_for(s.close('success' if ok else 'errored'),timeout=30)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists(): asyncio.run(run())
