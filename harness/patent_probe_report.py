"""Readable run report and machine-readable ligand/context assets."""
import argparse,collections,json
from pathlib import Path
from rdkit import Chem
from patent_probe_verify import ROOT,VR,save,sha,outputs,identity_path

def main(final=False):
    cfg=json.loads((ROOT/'recall/run.json').read_text());audit=json.loads((ROOT/'audit.json').read_text());targets=json.loads((ROOT/'recall/public/targets.json').read_text())['targets']
    answers=[(p,json.loads(p.read_text())) for p in sorted((ROOT/'recall/responses').glob('T*/rep-*.json'))]
    results=[json.loads(p.read_text()) for p in (ROOT/'recall/calls').glob('T*/rep-*/result.json')]
    if final:
        assert len(answers)==cfg['planned_calls']==216
        assert len({(d['target_id'],p.stem) for p,d in answers})==216
        assert all(r['status']=='completed' and r['transport']['tool_events']==0 for r in results)
        assert len(results)==216
        for path,pin in {**cfg['public_pins'],**cfg['code_pins']}.items():assert sha(path)==pin
        assert sha(ROOT/'audit.json')==cfg['audit_sha256']
        for e in audit['environments']:assert sha(e['environment_path'])==e['environment_sha256']
        entries=outputs();names={e['compound']['name'] for e in entries}
        assert all(identity_path(n).exists() for n in names),'Unattempted compound names'
        aliases={a for e in entries if not json.loads(identity_path(e['compound']['name']).read_text())['candidates'] for a in e['compound']['aliases'] if a and len(a)<250}
        assert all(identity_path(n).exists() for n in aliases),'Unattempted fallback aliases'
        cids={c['cid'] for p in (VR/'identities').glob('*.json') for c in json.loads(p.read_text())['candidates']}
        assert all((VR/'assay-summaries'/f'{cid}.json').exists() for cid in cids),'Unattempted activity summaries'
        from patent_probe_assays import candidates,selected_rows
        from patent_probe_filter import evaluate_pair
        assert all(evaluate_pair(p)['accepted_evidence'] or all((VR/'assay-details'/f"{p['cid']}-{r['AID']}.json").exists() for r in selected_rows(p)) for p in candidates()),'Unresolved pairs still have unattempted prioritized sources'
    scoring=json.loads((ROOT/'recall-scoring.json').read_text());ligands=json.loads((ROOT/'filtered-ligands.json').read_text());ver=json.loads((ROOT/'verification-summary.json').read_text())
    overlap=json.loads((ROOT/'benchmark-overlap.json').read_text());overlap_index=collections.defaultdict(list)
    for o in overlap:
        for m in o['matches']:
            if m not in overlap_index[(m['target_id'],o['cid'])]:overlap_index[(m['target_id'],o['cid'])].append(m)
    for l in ligands:l['exact_benchmark_pool_overlap']=overlap_index.get((l['target_id'],l['cid']),[])
    save(ROOT/'filtered-ligands.json',ligands)
    affinity=[l for l in ligands if any(e['evidence_tier']=='binding_affinity' for e in l['evidence'])]
    functional=[l for l in ligands if l not in affinity]
    recalled_structures=[l for l in ligands if l['replicates_exact_structure'] or l.get('replicates_tautomer_equivalent_structure')]
    save(ROOT/'reported-affinity-ligands.json',affinity)
    save(ROOT/'functional-potency-only-ligands.json',functional)
    save(ROOT/'source-supported-recalled-structures.json',recalled_structures)
    table=[]
    for t in targets:
        tid=t['target_id'];ls=[l for l in ligands if l['target_id']==tid];es=[e for e in scoring if e['target_id']==tid]
        a={int(p.stem.split('-')[1]):d for p,d in answers if d['target_id']==tid}
        table.append(dict(target_id=tid,target=t['target'],gene_symbols=t['gene_symbols'],organism=t['organism'],contexts=t['contexts'],
            benchmark_environments=[dict(environment_id=e['environment_id'],patent=e['patent'],audit_status=e['status']) for e in audit['environments'] if e.get('probe_target_id')==tid],
            replicates={str(i):dict(entries=len(d['compounds']),structures_returned=sum(bool(c['isomeric_smiles']) for c in d['compounds']),output_limited=d['output_limited'],coverage_note=d['coverage_note']) for i,d in a.items()},
            source_supported_ligands=len(ls),with_exact_structure_recall=sum(bool(l['replicates_exact_structure']) for l in ls),
            supported_names=[dict(name=l['display_name'],cid=l['cid'],replicates_named=l['replicates_named'],replicates_exact_structure=l['replicates_exact_structure'],reference_smiles=l['reference_smiles'],evidence_tiers=sorted({e['evidence_tier'] for e in l['evidence']}),benchmark_context_requires_review=l['benchmark_context_requires_review'],in_pool=bool(l['exact_benchmark_pool_overlap'])) for l in ls],
            unresolved_name_mentions=sum(not e['supported_ligand_cids'] for e in es)))
    save(ROOT/'per-target-results.json',table)
    tokens=collections.Counter()
    for r in results:
        for k,val in (r.get('usage') or {}).items():
            if isinstance(val,(int,float)):tokens[k]+=val
    summary=dict(status='complete' if final else 'in_progress',model_requested=cfg['model'],effort=cfg['effort'],model_snapshot_returned=False,
        probe_targets=72,planned_calls=216,completed_calls=len(answers),tool_events=sum(r['transport']['tool_events'] for r in results),
        output_limited_calls=sum(d['output_limited'] for _,d in answers),compound_mentions=sum(len(d['compounds']) for _,d in answers),
        structure_mentions=sum(bool(c['isomeric_smiles']) for _,d in answers for c in d['compounds']),
        targets_with_three_replicates=sum(len(t['replicates'])==3 for t in table),verification=ver,
        supported_ligand_pairs_named_in_all_three=sum(len(l['replicates_named'])==3 for l in ligands),
        supported_ligand_pairs_exact_structure_in_all_three=sum(len(l['replicates_exact_structure'])==3 for l in ligands),
        supported_ligand_pairs_in_benchmark_pool=sum(bool(l['exact_benchmark_pool_overlap']) for l in ligands),usage=dict(tokens))
    summary.update(pairs_with_reported_Ki_or_Kd=len(affinity),pairs_with_only_functional_or_competition_evidence=len(functional),
        pairs_with_tautomer_equivalent_structure_recall=sum(bool(l.get('replicates_tautomer_equivalent_structure')) for l in ligands))
    summary['verification_coverage']={folder:dict(collections.Counter(json.loads(p.read_text()).get('status','unknown') for p in (VR/folder).glob('*.json'))) for folder in ['identities','assay-summaries','assay-details']}
    summary['manual_primary_source_adjudications']=len(json.loads((VR/'manual-adjudications.json').read_text())) if (VR/'manual-adjudications.json').exists() else 0
    summary['verification_code_pins']={str(p):sha(p) for p in Path(__file__).parent.glob('patent_probe_*.py')}
    save(ROOT/'SUMMARY.json',summary)
    lines=[('FINAL' if final else 'PROVISIONAL')+' — PATENT AUDIT AND TOOL-FREE ASTRA RECALL',
        f"{len(answers)}/216 calls; 72 target/species groups; 3 fresh calls per group; requested gpt-6-astra/high.",
        f"Tool events observed: {summary['tool_events']}. Original benchmark files remain unchanged.",
        f"{summary['compound_mentions']} compound mentions; {summary['structure_mentions']} supplied structures.",
        f"{len(ligands)} source-supported target/CID pairs across {ver['supported_targets']} target groups.",
        f"{ver['supported_pairs_with_exact_recall']} supported pairs have an exact structure recalled in at least one replicate.",
        '', 'AUDIT',
        'Four wrong molecular targets: EGFR -> MAP3K8/Cot; orexin-1 -> orexin-2 in US9586962; PTPRN2 -> PTPN2; MYT1 transcription factor -> PKMYT1 kinase.',
        'Two wrong variant labels: RET V804M -> WT; EGFR del746-750/C797S -> del746-750 without C797S in the matched result column.',
        'TNF-release endpoint belongs to an IRAK4 inhibitor program; it is not TNF binding.',
        'HCV GT1b entry assay has no resolved molecular target and is excluded from the recall panel.',
        'Additional construct, cofactor and interaction contexts are preserved in audit.json. Numerical joins are supporting evidence, not a full potency re-curation.',
        '', 'FILTER AND INTERPRETATION',
        'A retained ligand has an independently resolved identity and at least one compatible deposited target assay result <=100 nM Ki/Kd/IC50/EC50. Reported affinity and functional/competition potency are separate evidence classes and files; assay-dependent values are not universal potency guarantees.',
        'The primary structure metric requires exact chemical graphs, including stereochemistry. Separately labelled post-hoc tautomer and charge/salt-parent sensitivities preserve stereochemistry and do not change the exact count. A reference SMILES supplied by PubChem is external verification and never counts as Astra recall. Null SMILES remain null in raw responses.',
        'Manual primary-source adjudications supplement deposited assay records for MZ-101/GYS1 and DF-003/ALPK1. DF-003 is a code-name collision: the unrelated plain-name PubChem hit is rejected and the correct S structure is disambiguated against the primary patent drawing; receipts and the original lookup are retained.',
        'The filtering verifies qualifying source evidence, not every numerical or mechanistic sentence in the raw answer. The filtered file uses source measurements. Missing evidence is unresolved, not proof of an error.',
        'A resolved alias alone does not certify an unresolved main name. Those activity candidates remain review-only and are excluded from the filtered ligand list unless the main identity is independently established. Generic unqualified compound/example numbers are also unresolved.',
        'For special variants, domains, complexes and cofactors, inspect context_status in each evidence row. A generic-target ligand is not automatically certified for every benchmark construct.',
        'Up to four prioritized assays per target/CID are reviewed until a qualifying original measurement is found; all available target summary rows, including weaker results, are preserved. Already fetched extra sources are retained. This is a conservative source-supported shortlist, not an exhaustive pharmacology review or a claim that all discarded names are wrong.',
        'Repeated recall does not prove training-set inclusion. This report covers recall and verification only; benchmark experiments are recorded separately under memory-benchmark-20261112.',
        '', 'PER-TARGET RESULTS']
    for t in table:
        label='/'.join(t['gene_symbols']) or t['target'];rs='; '.join(f"r{i}: {x['entries']} names, {x['structures_returned']} structures" for i,x in sorted(t['replicates'].items()))
        lines.extend(['',f"{t['target_id']} {label} [{t['organism']}]",rs,f"Supported: {t['source_supported_ligands']}; exact structure recalled: {t['with_exact_structure_recall']}"])
        for l in t['supported_names']:lines.append(f"  {l['name']} | CID {l['cid']} | named reps {l['replicates_named']} | exact-structure reps {l['replicates_exact_structure']} | {'; '.join(l['evidence_tiers'])}"+(' | IN BENCHMARK POOL' if l['in_pool'] else ''))
    (ROOT/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    # Reference structures are explicitly separate from raw model output.
    with (ROOT/'verified-reference-structures.smi').open('w') as f:
        for l in ligands:f.write(l['reference_smiles']+'\t'+l['target_id']+'|CID'+str(l['cid'])+'|'+l['display_name'].replace('\t',' ')+'\n')
    print(json.dumps(summary))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');a=p.parse_args();main(a.final)
