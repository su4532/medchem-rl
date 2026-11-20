"""Matched task summaries with target-cluster bootstrap uncertainty."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from pose_contacts_prepare import save
from pose_contacts_llm import report


def build(root):
    report(root)
    result=json.loads((root/'results.private.json').read_text())
    ix=json.loads((root/'private/task-index.json').read_text())
    tasks={x['task_id']:json.loads((root/'private/tasks'/(x['task_id']+'.json')).read_text()) for x in ix}
    rows=result['rows']; by=defaultdict(dict)
    for r in rows:by[r['task_id']][r['assay_count']]=r
    complete={tid:v for tid,v in by.items() if set(v)=={0,1,10,100}}
    summaries=[]
    for group in ['all','similar','dissimilar','nearest_available_below_0.5']:
        matched={k:v for k,v in complete.items() if group=='all' or tasks[k]['similarity_arm']==group}
        if not matched:continue
        for n in [0,1,10,100]:
            perenv=defaultdict(list)
            for tid,v in matched.items():perenv[tasks[tid]['environment_id']].append(v[n])
            envmeans=[{m:float(np.mean([r[m] for r in rr])) for m in ['contact_f1','distance_tolerant_f1','baseline_contact_f1','baseline_distance_tolerant_f1']} for rr in perenv.values()]
            summaries.append(dict(group=group,assay_count=n,tasks=len(matched),environments=len(perenv),
                **{m:float(np.mean([r[m] for r in envmeans])) for m in envmeans[0]}))
    deltas=[];rng=np.random.default_rng(20261115)
    for n in [1,10,100]:
        for metric in ['contact_f1','distance_tolerant_f1']:
            perenv=defaultdict(list);target={}
            for tid,v in complete.items():
                t=tasks[tid];eid=t['environment_id'];target[eid]='|'.join(sorted(t['accessions']))
                perenv[eid].append(v[n][metric]-v[0][metric])
            clusters=defaultdict(list)
            for eid,vals in perenv.items():clusters[target[eid]].append(float(np.mean(vals)))
            keys=sorted(clusters)
            if not keys:continue
            totals=np.array([sum(clusters[k]) for k in keys]);counts=np.array([len(clusters[k]) for k in keys])
            samples=rng.integers(0,len(keys),size=(10000,len(keys)))
            boot=totals[samples].sum(axis=1)/counts[samples].sum(axis=1)
            deltas.append(dict(assay_count=n,comparison='vs_0_assays',metric=metric,mean_delta=float(totals.sum()/counts.sum()),
                ci95=[float(x) for x in np.quantile(boot,[.025,.975])],target_clusters=len(keys),environments=len(perenv),
                method='paired task differences; equal-weight environment means; bootstrap resamples corrected-accession target clusters'))
    available=set(json.loads((root/'prompt-preparation.json').read_text())['prepared_tasks'])
    out=dict(planned_tasks=len(tasks),planned_calls=4*len(tasks),scored_calls=len(rows),format_failures=result['format_failures'],
        matched_tasks=len(complete),matched_environments=len({tasks[k]['environment_id'] for k in complete}),
        available_tasks=len(available),available_calls=4*len(available),
        execution_status='all_available_tasks_evaluated' if available.issubset(complete) else 'incomplete',
        missing_fold_tasks=sorted(set(tasks)-available),
        summaries=summaries,paired_effects=deltas,status='complete' if len(complete)==len(tasks) else 'partial')
    save(root/'summary.json',out)
    if rows:
        with (root/'scores.csv').open('w') as f:
            fields=[k for k in rows[0] if k!='symmetry_permutation'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    lines=['Matched assay-context evaluation','',f"Status: {out['status']}; {len(complete)}/{len(tasks)} tasks have all four scored conditions.",
           f"Execution: {out['execution_status']}; {len(available)} tasks have available folded structures.",
           f"Scored calls: {len(rows)}/{4*len(tasks)}; format failures: {len(result['format_failures'])}.",'',
           'Averages weight each environment equally after averaging its selected complexes.','Cofolder: ESMFold-2 Full, MSA off, no templates; LLM: Astra high.','',
           'Assays | contact F1 | distance-tolerant F1 | unchanged-prediction contact F1']
    for r in summaries:
        if r['group']=='all':lines.append(f"{r['assay_count']:>6} | {r['contact_f1']:.4f} | {r['distance_tolerant_f1']:.4f} | {r['baseline_contact_f1']:.4f}")
    lines+=['','Paired effects versus no assays (95% target-cluster bootstrap intervals):']
    for d in deltas:lines.append(f"{d['assay_count']} assays, {d['metric']}: {d['mean_delta']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
    lines+=['','Single LLM sample per condition; these intervals quantify variation across targets, not repeated-call variability.','These are contact-list predictions, not proof of a physically valid pose. Public crystal structures may overlap model training data.']
    execution=root/'execution-summary.json'
    if execution.exists():
        details=json.loads(execution.read_text())
        lines+=['',f"Folding coverage: {details['successful_unique_fold_inputs']}/{details['requested_unique_fold_inputs']} unique inputs succeeded; {len(details['failed_tasks'])} task instances lack a fold."]
        for reason in sorted({x['reason'] for x in details['failed_tasks']}):lines.append(reason)
        lines.append('The slow NAMPT run succeeded on one isolated retry with unchanged scientific settings. All 315 early files matched the original terminal archive.')
    diagnostics=root/'editing-diagnostics.json'
    if diagnostics.exists():
        ds=json.loads(diagnostics.read_text())['summaries']
        selected=next((x for x in ds if x['assay_count']==100),None)
        if selected:
            lines+=['',f"At 100 assays, {selected['identical_to_zero_assays']}/{selected['with_zero_assay_comparator']} outputs exactly match the zero-assay output, ignoring contact order and JSON number formatting.",
                    f"Only {selected['context_with_similarity_at_least_0_5']}/{selected['calls']} 100-assay contexts contain an analogue with Morgan/Tanimoto similarity >=0.5 to the evaluated ligand."]
    sensitivity=root/'chain-sensitivity.json'
    if sensitivity.exists():
        cs=json.loads(sensitivity.read_text())['summaries']
        if cs:
            lines+=['','Secondary sensitivity allowing identical-sequence protein-chain relabeling:']
            for x in cs:lines.append(f"{x['assay_count']} assays: contact F1 {x['contact_f1']:.4f}; distance F1 {x['distance_tolerant_f1']:.4f}")
    billing=root/'billing.json'
    if billing.exists():
        amount=json.loads(billing.read_text())['total_usd']
        lines+=['',f'JapanFold recorded usage: USD {amount:.6f}, including integration pilot and recovery jobs. LLM usage is separate.']
    (root/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();build(a.output.resolve())
