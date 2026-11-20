"""Conservative, traceable post-hoc filtering; no evidence fed back to recall."""
import collections,json,re
from rdkit.Chem.MolStandardize import rdMolStandardize
from patent_probe_verify import ROOT,VR,v,save,outputs,sha
from patent_probe_assays import candidates,target_maps,identities,summary_matches

SPECIAL_CONTEXTS={'T012':'BRAF V600E','T015':'IRE1 D688N residues 547-977','T017':'KRAS G12C/C118A residues 1-169','T029':'PRMT5:MEP50 with 2 uM MTA','T032':'EGFR del746-750 without C797S','T034':'GLS GAC delta-N2','T047':'BRD4 BD1','T056':'RORgammaT ligand-binding domain','T059':'EGLN1 residues 181-417','T061':'CDK9:cyclin T1','T062':'unphosphorylated BTK residues 389-659','T063':'SOS1:KRAS G12C/G12D interaction'}

def decoded(detail):
    a=(detail.get('data') or {}).get('PC_AssaySubmit',{});d=a.get('assay',{}).get('descr',{})
    fields={x['tid']:x['name'] for x in d.get('results',[])}
    out=[]
    for row in a.get('data',[]):
        vals={fields.get(x['tid'],str(x['tid'])):next(iter(x['value'].values())) for x in row.get('data',[])}
        out.append(dict(sid=str(row['sid']),outcome=row.get('outcome'),values=vals))
    return d,out

def evaluate_pair(p):
    t=target_maps()[p['target_id']];cid=p['cid'];support=[];excluded=[]
    for path in (VR/'assay-details').glob(f'{cid}-*.json'):
        detail=json.loads(path.read_text());aid=str(detail['aid']);srows=[r for r in p['strong_rows'] if r['AID']==aid]
        if not srows:continue
        d,rows=decoded(detail);title=d.get('name','');text=' '.join([title]+d.get('description',[]));source=(d.get('aid_source',{}).get('db',{}).get('name'))
        for r in rows:
            vals=r['values'];ep=str(vals.get('Standard Type','')).upper();rel=vals.get('Standard Relation','=');val=vals.get('PubChem Standard Value')
            if ep not in ['KI','KD','IC50','EC50'] or rel not in ['=','<','<=',None,'']:continue
            if not isinstance(val,(float,int)) or not (0<val<=.1000001):continue
            # Match the SAME compound SID, target, endpoint and value, never a
            # favorable assay row for another target or another measurement.
            matches=[s for s in srows if s['SID']==r['sid'] and s['Activity Name'].upper()==ep and abs(float(s['Activity Value [uM]'])-val)<=max(1e-8,val*.0001)]
            if not matches:continue
            row_accs=set(re.split(r'[,;\s|]+',str(vals.get('Target Accession(s)',''))))
            if row_accs and row_accs!={''} and not row_accs&set(t['verification_accessions']):continue
            if vals.get('Data Validity Comment'):excluded.append(dict(aid=aid,reason='data_validity_flag',flag=vals['Data Validity Comment']));continue
            if r['outcome']!=2:excluded.append(dict(aid=aid,reason='not_active_outcome'));continue
            # Broad phenotype/cell viability is not sufficient evidence for a
            # target-directed strong ligand even if the database annotates it.
            if re.search(r'viability|proliferation|cytotoxic|growth inhibition|antiproliferative',title,re.I):
                excluded.append(dict(aid=aid,reason='downstream_phenotype_only'));continue
            if re.search(r'unknown origin',title,re.I):excluded.append(dict(aid=aid,reason='species_origin_unspecified'));continue
            wrong_species=(t['organism']=='Homo sapiens' and re.search(r'\b(rat|mouse|murine|porcine|bovine)\b',title,re.I))
            if t['organism']=='Rattus norvegicus' and re.search(r'\b(human|mouse|murine|porcine|bovine)\b',title,re.I):wrong_species=True
            if t['organism']=='Mus musculus' and re.search(r'\b(human|rat|porcine|bovine)\b',title,re.I):wrong_species=True
            if wrong_species:excluded.append(dict(aid=aid,reason='species_conflict'));continue
            target_label=str(vals.get('Target','')) or ' / '.join(x.get('name','') for x in d.get('target',[]))
            focus=title+' '+target_label
            # Generic-target rows mentioning unrelated mutations need review.
            mutated=bool(re.search(r'\b[A-Z]\d{2,4}[A-Z]\b|\bmutant\b|\bmutation\b',focus))
            tid=p['target_id'];context_status='target_identity_supported_assay_context_not_identical'
            if tid=='T013' and re.search(r'P2X2\s*[/_-]\s*(?:P2X)?3|heteromer',focus,re.I):
                excluded.append(dict(aid=aid,reason='P2X2_3_heteromer_not_P2X3_homomer'));continue
            allowed_mutations={'T012':{'V600E'},'T015':{'D688N'},'T017':{'G12C','C118A'},'T063':{'G12C','G12D'}}.get(tid,set())
            named_mutations=set(re.findall(r'\b[A-Z]\d{2,4}[A-Z]\b',focus))
            if named_mutations-allowed_mutations:
                excluded.append(dict(aid=aid,reason='additional_or_incompatible_named_mutation',mutations=sorted(named_mutations-allowed_mutations)));continue
            if tid=='T012':
                if not re.search('V600E',focus,re.I):excluded.append(dict(aid=aid,reason='V600E_not_established'));continue
                context_status='specified_variant_supported'
            elif tid=='T032':
                if not re.search(r'del(?:etion)?[ _-]?(?:E)?746|746.{0,12}750|exon.?19|ex19',focus,re.I):excluded.append(dict(aid=aid,reason='exon19_deletion_not_established'));continue
                if re.search('C797S|T790M|L858R',focus,re.I):excluded.append(dict(aid=aid,reason='additional_EGFR_mutation'));continue
                context_status='exon19_deletion_supported_exact_residues_require_review'
            elif tid=='T017':
                if 'G12C' not in focus.upper():excluded.append(dict(aid=aid,reason='G12C_not_established'));continue
                context_status='G12C_supported_C118A_unresolved' if 'C118A' not in focus.upper() else 'G12C_C118A_supported'
            elif tid not in SPECIAL_CONTEXTS and mutated:
                excluded.append(dict(aid=aid,reason='mutant_in_generic_target_assay'));continue
            if tid=='T015':context_status='D688N_supported' if 'D688N' in focus.upper() else 'wild_type_or_unspecified_D688N_unresolved'
            if tid=='T029':
                if re.search(r'(?:absence of|without|no)\s+(?:added\s+)?(?:MTA|methylthioadenosine)|MTA[ -](?:free|depleted)|\b0\s*(?:uM|nM|micromolar)\s+MTA',focus,re.I):context_status='MTA_absent_not_matching'
                else:context_status='MTA_context_supported' if re.search(r'\bMTA\b|methylthioadenosine',focus,re.I) else 'MTA_context_unresolved'
            if tid=='T047':context_status='BD1_supported' if re.search(r'BD.?1|domain.?1|first bromodomain',focus,re.I) else 'BD1_unresolved'
            if tid=='T061':context_status='cyclin_T1_supported' if re.search('cyclin.?T1|CCNT1',focus,re.I) else 'cyclin_partner_unresolved'
            if tid=='T034':context_status='GAC_supported_N2_unresolved' if re.search(r'\bGAC\b',focus) else 'GAC_isoform_unresolved'
            if tid=='T063':context_status='SOS1_target_supported_partner_context_unresolved'
            if tid in ['T056','T059','T062']:context_status='target_supported_construct_details_unresolved'
            tier='binding_affinity' if ep in ['KI','KD'] else 'functional_or_competition_potency'
            if re.search(r'interaction|protein.protein|exchange',title,re.I):tier='interaction_or_exchange_inhibition'
            support.append(dict(aid=aid,cid=cid,sid=r['sid'],endpoint=ep,relation=rel or '=',value_nM=val*1000,
                evidence_tier=tier,target_label=target_label,assay_title=title,source=source,
                source_id=d.get('aid_source',{}).get('db',{}).get('source_id'),references=d.get('xref',[]),
                species_basis='explicit_assay_title' if re.search(r'human|Homo sapiens|rat|mouse|murine|Klebsiella',title,re.I) else 'curated_exact_target_accession_or_gene_annotation',
                context_status=context_status,detail_file=str(path),detail_sha256=sha(path),pubchem_url=f'https://pubchem.ncbi.nlm.nih.gov/bioassay/{aid}',
                assay_description=d.get('description',[])))
    return dict(**p,accepted_evidence=support,excluded_evidence=excluded,filter_status='supported_strong_target_ligand' if support else 'unresolved_or_scope_mismatch')

def main():
    ps=[evaluate_pair(p) for p in candidates()]
    manual=VR/'manual-adjudications.json'
    for m in json.loads(manual.read_text()) if manual.exists() else []:
        p=next((p for p in ps if (p['target_id'],p['cid'])==(m['target_id'],m['identity']['cid'])),None)
        if p is None:
            p=dict(target_id=m['target_id'],cid=m['identity']['cid'],identity=m['identity'],identity_basis=m['identity_basis'],all_target_rows=[],strong_rows=[],accepted_evidence=[],excluded_evidence=[]);ps.append(p)
        p['accepted_evidence'].extend(m['evidence']);p['filter_status']='supported_strong_target_ligand'
    index={(p['target_id'],p['cid']):p for p in ps};es=[]
    for e in outputs():
        c=e['compound'];cs,basis=identities(c,e['target_id']);keys=None
        if c['isomeric_smiles']:
            try:keys=v.structure_keys(c['isomeric_smiles'])
            except ValueError:pass
        matching=[x for x in cs if keys and x.get('keys',{}).get('strict')==keys['strict']]
        parent_matching=[x for x in cs if keys and not matching and keys.get('parent') and x.get('keys',{}).get('parent')==keys['parent']]
        tautomer_matching=[]
        if keys and not matching and cs:
            te=rdMolStandardize.TautomerEnumerator();te.SetRemoveSp3Stereo(False);te.SetRemoveBondStereo(False)
            model_tautomer=v.graph_key(te.Canonicalize(v.parse_structure(c['isomeric_smiles'])))
            for ref in cs:
                if ref.get('smiles'):
                    try:
                        if v.graph_key(te.Canonicalize(v.parse_structure(ref['smiles'])))==model_tautomer:tautomer_matching.append(ref)
                    except ValueError:pass
        if not c['isomeric_smiles']:status='not_recalled'
        elif not keys:status='invalid_smiles'
        elif matching:status='exact_reference_match'
        elif parent_matching:status='charge_or_salt_parent_equivalent_posthoc_sensitivity'
        elif tautomer_matching:status='tautomer_equivalent_reference_posthoc_sensitivity'
        elif cs:status='no_exact_graph_match_review_required'
        else:status='identity_unresolved'
        activity_candidates=[x['cid'] for x in cs if (e['target_id'],x['cid']) in index and index[(e['target_id'],x['cid'])]['accepted_evidence']]
        accepted=activity_candidates if basis in ['main_name','primary_source_disambiguated'] else []
        es.append(dict(**e,identity_basis=basis,reference_cids=sorted({x['cid'] for x in cs}),structure_status=status,
            exact_recalled_cids=sorted({x['cid'] for x in matching}),supported_ligand_cids=sorted(set(accepted)),
            tautomer_equivalent_cids=sorted({x['cid'] for x in tautomer_matching}),
            parent_equivalent_cids=sorted({x['cid'] for x in parent_matching}),
            alias_only_activity_candidates=sorted(set(activity_candidates)) if basis=='alias_only' else [],
            # Full numeric/mechanistic prose is retained, not declared validated.
            claim_precision_status='Exact recalled numerical claims and mechanistic prose not automatically certified; only cited <=100 nM evidence is accepted.'))
    supported=[]
    for p in ps:
        if not p['accepted_evidence']:continue
        matches=[e for e in es if e['target_id']==p['target_id'] and p['cid'] in e['supported_ligand_cids']]
        if not matches:continue
        recalled=[e for e in matches if p['cid'] in e['exact_recalled_cids']]
        tautomers=[e for e in matches if p['cid'] in e['tautomer_equivalent_cids']]
        main_names=sorted({e['compound']['name'] for e in matches if e['identity_basis'] in ['main_name','primary_source_disambiguated']})
        supported.append(dict(target_id=p['target_id'],cid=p['cid'],name=p['identity']['title'],reference_smiles=p['identity']['smiles'],
            display_name=main_names[0] if main_names else p['identity']['title'],
            identity_basis=sorted({e['identity_basis'] for e in matches}),
            recalled_name_note='Raw recalled names and aliases are preserved for traceability; unresolved main names are not certified merely because an alias resolves.',
            reference_structure_source='PubChem identity with separately recorded primary-source disambiguation where needed; external verification, not model recall',
            names_recalled=sorted({e['compound']['name'] for e in matches}),replicates_named=sorted({e['replicate'] for e in matches}),
            replicates_exact_structure=sorted({e['replicate'] for e in recalled}),recalled_smiles=sorted({e['compound']['isomeric_smiles'] for e in recalled}),
            replicates_tautomer_equivalent_structure=sorted({e['replicate'] for e in tautomers}),
            recalled_smiles_tautomer_equivalent=sorted({e['compound']['isomeric_smiles'] for e in tautomers}),
            evidence=[{k:value for k,value in e.items() if k!='assay_description'} for e in p['accepted_evidence']],benchmark_context_requires_review=True,
            special_construct_or_cofactor_context=SPECIAL_CONTEXTS.get(p['target_id']),
            mode_claim_status='Only source assay measurements are certified here; agonism/antagonism and mechanism require the matching source annotation.'))
    save(VR/'filtered-pair-assessment.json',ps);save(ROOT/'filtered-ligands.json',supported);save(ROOT/'recall-scoring.json',es)
    summary=dict(completed_responses=len(list((ROOT/'recall/responses').glob('T*/rep-*.json'))),entries=len(es),
        structure_status=collections.Counter(e['structure_status'] for e in es),supported_target_cid_pairs=len(supported),
        supported_targets=len({p['target_id'] for p in supported}),supported_pairs_with_exact_recall=sum(bool(p['replicates_exact_structure']) for p in supported),
        unique_reference_cids=len({p['cid'] for p in supported}),
        evidence_rule='Identity resolves to a PubChem compound; exact target accession/gene; original deposited assay row <=100 nM Ki/Kd/IC50/EC50 with compatible relation, no validity flag, and scope screening. Direct affinity and functional potency separate. Curated evidence is not an independent replication.',
        unresolved_is_not_incorrect=True,exact_numerical_claims_and_mechanism_not_fully_verified=True)
    save(ROOT/'verification-summary.json',summary);print(json.dumps(summary))

if __name__=='__main__':main()
