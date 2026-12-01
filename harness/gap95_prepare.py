"""Freeze 100 gap-qualified plus 20 random, group-disjoint environment views."""
import argparse
import copy
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
import numpy as np
from benchmark import digest,save
from context import generate,reviewed_for
from decile_start_prepare import decile_candidates,choose
from gap95_protocol import GapEpisode,public,render_input

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SEED=20261122


def prepare(out):
    out=out.resolve()
    if (out/'manifest.private.json').exists(): raise ValueError('Use a new panel directory')
    catpath=ROOT/'bindingdb_campaigns/reports/environment_catalog.json'
    cat=json.loads(catpath.read_text())
    records=[]
    data_by_id={}
    # Read all candidates before sampling; hidden labels never enter selection prompts.
    for r in cat['environments']:
        if not r['potential_sequential_training']:continue
        path=ROOT/'bindingdb_campaigns'/r['environment_file']
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['environment_sha256']
        d=json.loads(raw)
        exact=sorted(n['measurement']['p_activity'] for n in d['nodes'] if n['measurement'].get('p_activity') is not None)
        upper=sorted(n['measurement']['p_activity'] if n['measurement'].get('p_activity') is not None else
                     n['measurement']['p_activity_upper'] if n['measurement'].get('p_activity_upper') is not None else math.inf
                     for n in d['nodes'])
        resolved=upper[-1]<=exact[-1]+1e-10
        gap=exact[-1]-upper[math.ceil(.95*len(upper)-1e-12)-1]
        _,starts,_=decile_candidates(d)
        record=dict(environment_id=r['environment_id'],provenance_group=r['provenance_group'],
                    path=str(path),sha256=r['environment_sha256'],nodes=len(d['nodes']),
                    best_exact_pactivity=exact[-1],optimum_resolved=resolved,
                    gap95_certified_strict=resolved and gap>math.log10(3)+1e-10,
                    gap95_lower_bound_fold=0 if gap==-math.inf else 10**gap,
                    start_available=bool(starts),target=r['target'],endpoint=r['endpoint'])
        records.append(record)
        # Keep metadata only; reread chosen files after selection to bound RAM.
        if len(records)%100==0:print('Inspected',len(records),flush=True)
    rng=random.Random(SEED)
    candidates=[r for r in records if r['gap95_certified_strict'] and r['start_available']]
    rng.shuffle(candidates)
    chosen=[];groups=set()
    for r in candidates:
        if r['provenance_group'] in groups:continue
        chosen.append(dict(r,stratum='gap95'));groups.add(r['provenance_group'])
        if len(chosen)==100:break
    if len(chosen)!=100:raise ValueError(f'Only {len(chosen)} independent eligible groups')
    control=[r for r in records if r['start_available'] and r['provenance_group'] not in groups]
    rng.shuffle(control)
    for r in control:
        if r['provenance_group'] in groups:continue
        chosen.append(dict(r,stratum='random'));groups.add(r['provenance_group'])
        if len(chosen)==120:break
    assert len(chosen)==120 and len(groups)==120
    pilot_rng=random.Random(SEED+1)
    pilot=pilot_rng.sample([r['environment_id'] for r in chosen if r['stratum']=='gap95'],10)
    pilot+=pilot_rng.sample([r['environment_id'] for r in chosen if r['stratum']=='random'],2)
    out.mkdir(parents=True,exist_ok=True)
    (out/'environments').mkdir(exist_ok=True)
    (out/'previews').mkdir(exist_ok=True)
    save(out/'candidate-screen.private.json',dict(catalog_path=str(catpath),catalog_sha256=digest(catpath),
        candidates=records, eligible_gap_views=len(candidates),
        eligible_gap_groups=len({r['provenance_group'] for r in candidates})))
    rows={}
    for r in chosen:
        raw=Path(r['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==r['sha256']
        data=json.loads(raw);_,starts,_=decile_candidates(data);start=choose(r['environment_id'],starts)
        original_path,original_hash=r['path'],r['sha256']
        data['starts']=[start['id']]
        path=out/'environments'/f"{r['environment_id']}.json";save(path,data)
        context=generate(data['metadata'],reviewed_for(original_hash))
        task_context=context['public']
        pub_context={k:copy.deepcopy(v) for k,v in task_context.items() if k in ('program_goal','assay_description','assay_conditions')}
        pub_context['program_goal']=pub_context['program_goal'].replace('A therapeutic indication is not documented in the supplied context.','').strip()
        if pub_context.get('assay_conditions','').startswith('Use the method excerpt'):pub_context.pop('assay_conditions')
        row=dict(r,path=str(path),sha256=digest(path),original_path=original_path,original_sha256=original_hash,
                 start_id=start['id'],seed=SEED,id_key=hashlib.sha256(('gap95:'+r['environment_id']).encode()).hexdigest(),
                 task_context=task_context,public_context=pub_context,
                 total_budget=len(data['nodes'])//20,additional_budget=len(data['nodes'])//20-1,
                 context_generation=context['generation'])
        assert row['additional_budget']>=1
        # Connectedness is necessary for unrestricted random's eventual reachability.
        ep=GapEpisode(row);seen={start['id']};queue=[start['id']]
        for node in queue:
            for other in ep.pool.adjacency[node]-seen:seen.add(other);queue.append(other)
        assert len(seen)==len(data['nodes'])
        rows[r['environment_id']]=row
    manifest=dict(seed=SEED,selection='Seeded shuffle of qualifying views, accepting first per provenance group; then 20 from remaining groups without potency-gap filtering.',
        gap_rule='Best exact >= every censored upper bound, and strictly more than 3x all-compound empirical-nearest-rank P95 using upper bounds.',
        start_policy='Existing seeded weak-decile exact measurements strictly below 100uM; same start across models/repeats.',
        budget_rule='floor(N/20) total measurements including free start; additional budget=floor(N/20)-1.',
        success_rule='At least one exact observed pActivity >= best exact - log10(3); census-bound optimum status reported separately.',
        reward='Terminal exact-label success minus additional assays / N; lambda=1; hidden success until end.',
        random_rule='Uniform legal (measured branch, distance) pair; uniform unmeasured endpoint in that shell; run to first success, otherwise exhaustion. Score same first-hit path at model budget.',
        models=['gpt-6-astra','gpt-6-luna'],effort='high',repeats=3,pilot_ids=pilot,environments=rows)
    save(out/'manifest.private.json',manifest)
    save(out/'pilot-manifest.private.json',{**manifest,'environments':{eid:rows[eid] for eid in pilot}})
    samples=[]
    for eid in pilot:
        r=rows[eid];p=public(GapEpisode(r),[])
        samples.append({k:r[k] for k in ('environment_id','stratum','target','nodes','total_budget','additional_budget','optimum_resolved')})
        save(out/'previews'/f'{eid}.json',p)
        (out/'previews'/f'{eid}.txt').write_text(render_input(p))
    save(out/'selection-summary.json',dict(total=120,pilot=12,selected_counts=dict(Counter(r['stratum'] for r in rows.values())),
         eligible_gap_views=len(candidates),eligible_gap_groups=len({r['provenance_group'] for r in candidates}),
         pilot_rows=samples,manifest_sha256=digest(out/'manifest.private.json')))
    print(json.dumps(json.loads((out/'selection-summary.json').read_text()),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);prepare(p.parse_args().output)
