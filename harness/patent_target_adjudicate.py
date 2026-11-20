"""Freeze reviewed target identities; expose no patent or ligand data to recall."""
import collections,json,re
from pathlib import Path
from patent_target_probe_audit import ROOT,BASE,save,sha

# Decisions below follow original assay paragraphs AND result column joins.
CORRECTIONS={
1:('MAP3K8 / Cot / TPL2','P41279','target_mismatch','Table 3 Cot HTRF IC50 column, not EGFR. Example 41 is Cot; Example 42 and Tables 4/5 contain the separate EGFR counterscreen.'),
22:('RET','P07949','variant_mismatch','Table 5 wild-type RET column 1 matches 503/503 source values. The V804M column is a different column.'),
38:('EGFR','P00533','variant_mismatch','Table 2 EGFR exon19 del746-750 column matches 220/220 values. C797S is mentioned among possible assay constructs, but absent from this result-column header.'),
39:('HCRTR2 / orexin receptor 2','O43614','target_mismatch','OR2 Ki column matches 275/280 values. OR1 Ki is a separate column. Do not generalize this correction to the other orexin patents.'),
59:('PTPN2 / TC-PTP','P17706','target_mismatch','Example 72 human PTPN2 residues 1-387; PTPN2 IC50 result column matches 362/362 values. PTPRN2 is a different gene.'),
65:('PKMYT1 / Myt1 kinase','Q99640','target_mismatch','Full-length recombinant PKMYT1 enzymatic assay; Table 2 Myt1 IC50 matches 211/211 values. MYT1 transcription factor is a different gene.'),
87:('IRAK4','Q9NWZ3','readout_misattributed_as_target','Table 3 EC50 TNF column matches 786 source values. This is LPS-induced TNF release from monocytes in an IRAK4 inhibitor program, not TNF binding. The separate IRAK4 biochemical column is not the benchmark endpoint.'),
96:('SOS1','Q07889','interaction_context_refined','SOS1:KRAS G12C interaction inhibition in a SOS1 inhibitor program. The interaction assay alone does not establish which partner is directly bound.'),
}
NOTES={
6:'Hepatic lipase is correct despite endothelial lipase patent title: HL column 6 matches 240/243 source values.',
15:'NAMPT Table 1 probe-2 value is the second comma-separated value. Example 3: 0.00252 uM; Example 5: 0.00832 uM. This is not the ROCK2 selectivity table.',
16:'Kinase-site competition against kinase-dead IRE1alpha D688N residues 547-977; not a generic RNase assay.',
20:'Mouse/rat paired Ki table: rat is the second value. Example 1: 0.0056/0.0072 uM; recorded rat 7.2 nM.',
28:'HCV pseudoparticle GT1b entry EC50 column (238/239 matches). Recorded HCV1a H77 polyprotein accession is not a resolved molecular binding target. Excluded from target recall.',
34:'Result column includes 2 uM MTA. Cofactor context omitted by imported assay label; target complex itself correct.',
36:'MAP4K3/GLK is correct despite HPK1 patent title: GLK column 3 matches 152/152 values.',
40:'Mouse/rat paired Ki table: rat is second value. Example 1: rat 0.0072 uM; Example 2: rat 0.001 uM.',
45:'eIF4E competition assay confirmed. Source does not unambiguously specify recombinant protein species in the assay paragraph; do not assert human construct.',
50:'Table 25 KAT6A Ki column includes replicate counts in parentheses. Human KAT6A residues 1-2004, Q92794-1, specified in expression section.',
53:'Imported enzyme-assay label is misleading; source measures kappa opioid receptor antagonist activity via beta-arrestin recruitment.',
58:'BRD4 BD1 residues 42-168; distinguish from CBP and cell endpoints in same table.',
61:'PARG enzyme EC50 column, not cellular PARG IC50 or ARH3/PARP1 selectivity columns.',
68:'OR1 is correct in this related patent: OR1 Ki column matches 245/248 values. The source repeats NM_001526 for both receptors; use distinct result columns, not that duplicated accession.',
71:'RORgammaT ligand-binding-domain ThermoFluor Kd column, not reporter or Th17 endpoints.',
77:'Missing imported assay text resolved from original BTK_I_binding LanthaScreen assay, unphosphorylated BTK residues 389-659; Table 2 pIC50.',
79:'SOS1 intended target; SOS1 residues 564-1049 with KRAS G12D residues 1-169 in interaction-inhibition assay. Interaction IC50 is not independently a direct Kd.',
81:'Mouse/rat paired Ki table: mouse is first value. Example 1 mouse 0.0056 uM; Example 109 mouse 0.0017 uM.',
82:'BTK_I_binding table and assay confirmed; original source names lack this patent ID, preventing identifier-based join. First two printed pIC50 values 7.61/7.36 convert to 24.5/43.7 nM as recorded. This is a spot check, not rowwise identity validation.',
85:'Ox2 IC50 columns confirmed; Ex. 1.1 is 108 nM Ox2 vs 1500 nM Ox1.',
92:'Original Src IC50 table uses chemical names, not imported numeric IDs. First two values 1520/5800 nM agree; target supported by table and assay, not a complete compound-identity join.',
93:'DYRK1A assay description specifies inhibition, but result table labels EC50; preserve endpoint-label discrepancy.',
100:'Intended target is NLRP3; benchmark measures THP1 IL-1beta production. It does not by itself establish direct NLRP3 binding.',
}
CONTEXT={
1:'Cot/TPL2 kinase inhibition; biochemical HTRF IC50.',2:'PI3Kdelta enzyme inhibition.',3:'VIM-1 metallo-beta-lactamase enzyme inhibition.',
4:'TASK-1 potassium channel inhibition.',5:'TASK-1 potassium channel inhibition.',6:'Hepatic lipase enzyme inhibition.',
7:'TBK1 kinase inhibition.',8:'TLR7 functional inhibition.',9:'Wild-type RET kinase domain, residues 658-end; enzyme inhibition.',
10:'PLD1 enzyme inhibition.',11:'BACE2 enzyme inhibition.',12:'TTK/MPS1 kinase inhibition.',13:'BRAF V600E kinase inhibition.',
14:'P2X3 receptor inhibition.',15:'NAMPT competition binding; probe-2 IC50.',16:'IRE1alpha kinase-domain competition binding; kinase-dead D688N, residues 547-977.',
17:'Homomeric P2X3 inhibition; distinguish heteromeric P2X2/3.',18:'SGK1 kinase inhibition.',19:'KRAS G12C/C118A residues 1-169; inhibition of SOS-mediated nucleotide exchange after 2 h preincubation.',
20:'Rat TAAR1 radioligand binding Ki; binding does not determine agonism.',21:'Orexin receptor 1 radioligand binding Ki.',22:'Wild-type RET residues 658-1114; enzyme inhibition.',23:'Wild-type RET kinase inhibition.',
24:'RIPK1 competition binding HTRF IC50.',25:'Mu opioid receptor binding Ki; binding does not determine agonism.',26:'NTRK1/TrkA enzyme inhibition.',27:'FYN kinase inhibition.',
29:'GYS1/GN1 coupled enzyme assay; glycogen synthase inhibition.',30:'NaV1.7 membrane ligand competition binding.',31:'JAK2 enzyme inhibition Ki.',32:'Apelin receptor agonism, GTPgammaS functional EC50.',33:'TRPV1 antagonism.',
34:'PRMT5:MEP50 complex inhibition in presence of 2 uM methylthioadenosine (MTA).',35:'TLR9 functional inhibition.',36:'MAP4K3/GLK kinase inhibition.',37:'TLR7 functional inhibition.',
38:'EGFR exon19 del746-750 enzyme inhibition; no C797S substitution in the assayed result column.',39:'Orexin receptor 2 binding Ki.',40:'Rat TAAR1 radioligand binding Ki.',
41:'GLS GAC isoform delta-N2 enzyme inhibition, 60-minute preincubation.',42:'MAPK1/ERK2 kinase inhibition.',43:'Galectin-1 carbohydrate-site competition binding.',44:'Human FASN enzyme inhibition.',45:'eIF4E cap-site competition binding; species not explicit in source assay.',
46:'PIM1 kinase inhibition.',47:'PRMT5:MEP50 complex inhibition in presence of 2 uM methylthioadenosine (MTA).',48:'Galectin-1 carbohydrate-site competition binding.',49:'SCN8A/NaV1.6 inhibition; sodium influx functional assay.',
50:'Human KAT6A full length residues 1-2004, enzyme inhibition Ki.',51:'TLR9 functional inhibition.',52:'GLS GAC isoform delta-N2 enzyme inhibition, 60-minute preincubation.',53:'Kappa opioid receptor antagonism; beta-arrestin functional assay.',
54:'SYK kinase inhibition.',55:'ALPK1 kinase inhibition with ADP-heptose activation and TIFA substrate.',56:'JAK1 enzyme inhibition Ki.',57:'WDR5 binding Kd.',58:'BRD4 first bromodomain BD1 residues 42-168 competition binding.',
59:'Human PTPN2 residues 1-387; phosphatase inhibition.',60:'PARP1 enzyme inhibition Ki.',61:'PARG biochemical enzyme inhibition.',62:'BCL2 competition binding Ki.',63:'P2X3 receptor inhibition.',64:'Activated coagulation factor XI (FXIa) enzyme inhibition.',
65:'PKMYT1 full-length kinase inhibition.',66:'PBK/TOPK kinase inhibition.',67:'TLR9 functional inhibition.',68:'Orexin receptor 1 binding Ki.',69:'IRAK4 kinase inhibition.',70:'PIM1 enzyme inhibition Ki.',
71:'RORgammaT ligand-binding-domain binding, thermal-shift Kd.',72:'TPH1 enzyme inhibition.',73:'Microsomal prostaglandin E synthase-1 inhibition.',74:'EGLN1/PHD2 residues 181-417 enzyme inhibition.',75:'Nociceptin opioid receptor binding Ki; binding does not determine agonism.',
76:'CDK9/cyclin T1 complex kinase inhibition.',77:'BTK unphosphorylated residues 389-659; kinase-site competition binding.',78:'Human FASN enzyme inhibition.',79:'SOS1 residues 564-1049; inhibition of interaction with KRAS G12D residues 1-169.',80:'CD73/NT5E enzyme inhibition.',
81:'Mouse TAAR1 radioligand binding Ki.',82:'BTK kinase-site competition binding.',83:'JAK1 kinase inhibition.',84:'Wild-type RET residues 658-1114; enzyme inhibition.',85:'Orexin receptor 2 antagonism; calcium functional assay.',86:'IRAK4 kinase inhibition.',
87:'IRAK4 is intended molecular target; benchmark endpoint is downstream TNF release inhibition in human monocytes. Do not interpret this as TNF binding.',88:'FPR2 agonism; cAMP functional EC50.',89:'IRAK4 enzyme inhibition Ki.',90:'TBK1 kinase inhibition.',91:'F2RL3/PAR4 antagonism; calcium functional assay.',
92:'SRC kinase inhibition.',93:'DYRK1A kinase inhibition; source table labels endpoint EC50.',94:'IGF1R kinase inhibition.',95:'PIM1 enzyme inhibition Ki.',96:'SOS1 residues 564-1049; inhibition of interaction with KRAS G12C residues 1-169. Distinguish direct SOS1 binding from interaction inhibition.',
97:'Wild-type RET kinase inhibition.',98:'Wild-type RET residues 658-1114; enzyme inhibition.',99:'PDK2/PDHK2 enzyme inhibition measured by residual PDH activity; not PDPK1.',100:'NLRP3 inflammasome functional inhibition; downstream IL-1beta endpoint is not direct binding evidence.',
}

def main():
    es=json.loads((ROOT/'private/environments.json').read_text())
    ds={d['index']:d for d in json.loads((ROOT/'private/column-diagnostics.json').read_text())}
    ss={d['index']:d for d in json.loads((ROOT/'private/source-evidence.json').read_text())}
    audit=[];groups={}
    for e in es:
        i=e['index'];acs=e['accessions'][:1];name=e['recorded_target'];species=e['organism'];status='target_supported'
        if species=='Human':species='Homo sapiens'
        if i in CORRECTIONS:
            name,acc,status,note=CORRECTIONS[i];acs=[acc]
        else:note=NOTES.get(i,'Original patent assay and results support the target identity; numerical diagnostics are supporting evidence, not a complete potency re-curation.')
        if i in [59,65,87,50]:species='Homo sapiens'
        if i==28:status='unresolved_molecular_target';name='HCV genotype 1b pseudoparticle entry';acs=[];species='Hepatitis C virus genotype 1b'
        if i==45:acs=[];species='not explicitly specified'
        if i in [34,47]:acs=['O14744','Q9BQA1'];name='PRMT5:MEP50 / PRMT5:WDR77'
        if i==76:acs=['P50750','O60563'];name='CDK9:cyclin T1'
        if i==96:species='Homo sapiens'
        # Official UniProt gene names aid disambiguation; no compound data here.
        genes=[]
        for acc in acs:
            p=ROOT/'identity'/f'{acc}.json'
            if not p.exists():p=BASE/'harness/target-memory-20261112/identity-audit/uniprot'/f'{acc}.json'
            if p.exists():
                u=json.loads(p.read_text());genes.extend(g['geneName']['value'] for g in u.get('genes',[]) if 'geneName' in g)
        diag=ds[i]
        row=dict(**e,adjudicated_target=name,adjudicated_accessions=acs,adjudicated_species=species,status=status,decision=note,
            public_context=CONTEXT.get(i),source_receipt=ss[i]['source_receipt'],
            numerical_diagnostic={k:v for k,v in diag.items() if k!='candidates'},
            candidate_column_evidence=diag['candidates'],assay_evidence_fragments=ss[i]['matched_assay_fragments'],probe_included=i!=28)
        if i!=28:
            key=(tuple(acs) if acs else (name,),species)
            if key not in groups:
                tid=f'T{len(groups)+1:03d}'
                groups[key]=dict(target_id=tid,target=name,gene_symbols=genes,uniprot_accessions=acs,organism=species,contexts=[],
                    scope_rule='Recall only established strong ligands. State which contexts are supported; do not infer mutant, species or construct potency from generic target activity.')
            target=groups[key];cid=f"{target['target_id']}-C{len(target['contexts'])+1:02d}"
            # Duplicate contexts collapse only when exactly identical.
            existing=next((x for x in target['contexts'] if x['description']==CONTEXT[i]),None)
            if existing:cid=existing['context_id']
            else:target['contexts'].append(dict(context_id=cid,description=CONTEXT[i]))
            row.update(probe_target_id=target['target_id'],probe_context_id=cid)
        audit.append(row)
    targets=list(groups.values())
    obj=dict(scope=json.loads((ROOT/'scope.json').read_text()),review_method='Original patent assay text, results-table headers, and source compound-ID/value joins. No source-pool label taken as decisive. Manual adjudication in patent_target_adjudicate.py.',
        limitations=['Target-level audit, not full reconstruction of every potency or chemical structure. Unmatched and ambiguous rows retained in diagnostics.','Numeric matching alone does not validate units or molecular identity.','Intended targets of cellular/interaction assays do not establish direct binding.'],
        script_sha256=sha(__file__),environments=audit,probe_targets=len(targets),planned_calls=3*len(targets))
    save(ROOT/'audit.json',obj);save(ROOT/'recall/public/targets.json',dict(targets=targets))
    lines=['PATENT/TARGET AUDIT — frozen 100-environment benchmark',f'{len(targets)} target/species groups; three fresh independent recall calls each.','Frozen benchmark unchanged. One HCV entry environment excluded: molecular binding target unresolved.','']
    for a in audit:
        lines.extend([f"{a['index']:03d} {a['patent']} | {a['status']}",f"  Recorded: {a['recorded_target']}",f"  Reviewed: {a['adjudicated_target']} | {a['adjudicated_species']}",f"  {a['decision']}",f"  {a['source_url']}"])
    (ROOT/'AUDIT.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(targets=len(targets),calls=len(targets)*3,status_counts=collections.Counter(x['status'] for x in audit))))

if __name__=='__main__':main()
