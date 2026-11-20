"""Select auditable ligand anchors without consulting benchmark outcome values."""
import collections,copy,json
from rdkit import Chem
from patent_probe_verify import v
from memory_benchmark import ROOT,RECALL,BASE,save,digest

# Target-appropriate, commonly named candidates, fixed before inspecting any
# new benchmark outcomes. Every preferred name must still pass source filters
# and pool-overlap exclusion. No potency-based optimization against the panel.
PREFERRED={
'T001':['GS-4875'],'T002':['Idelalisib'],'T003':['Taniborbactam'],
'T004':['A1899'],'T006':['GSK8612','MRT67307'],'T007':['Vesatolimod','DSR-6434'],
'T008':['Selpercatinib','Pralsetinib'],'T009':['VU0359595'],'T010':['Verubecestat'],
'T011':['CFI-402257'],'T012':['Dabrafenib'],'T013':['Gefapixant'],'T014':['Daporinad','FK866'],
'T015':['KIRA8'],'T016':['GSK650394'],'T017':['Sotorasib'],'T018':['RO5166017'],
'T019':['SB-334867'],'T020':['GSK2982772'],'T021':['Morphine'],'T022':['Larotrectinib'],
'T023':['Dasatinib'],'T024':['MZ-101'],'T025':['PF-05089771'],'T026':['Ruxolitinib'],
'T027':['CMF-019'],'T028':['AMG 517'],'T029':['MRTX1719'],'T030':['E6446'],
'T031':['Crizotinib'],'T032':['Osimertinib','Afatinib'],'T033':['Suvorexant'],
'T034':['IACS-6274'],'T035':['Ulixertinib'],'T037':['TVB-2640'],'T039':['PIM447'],
'T040':['NBI-921352'],'T041':['WM-8014'],'T042':['Nor-binaltorphimine'],
'T043':['Entospletinib'],'T044':['DF-003'],'T045':['Upadacitinib'],'T046':['OICR-9429'],
'T047':['(+)-JQ1'],'T048':['ABBV-CLS-484'],'T049':['Olaparib'],'T050':['PDD00017273'],
'T051':['Venetoclax'],'T052':['Asundexian'],'T053':['Lunresertib','RP-6306'],
'T054':['OTS964'],'T055':['PF-06650833'],'T056':['VTP-43742'],'T057':['Telotristat'],
'T058':['MF63'],'T059':['Vadadustat'],'T060':['J-113397'],'T061':['NVP-2'],
'T062':['Ibrutinib'],'T063':['BI-3406','BAY-293'],'T064':['Quemliclustat'],
'T065':['EPPTB'],'T066':['ACT-389949'],'T067':['BMS-986120'],'T068':['Dasatinib'],
'T069':['Harmine'],'T070':['Linsitinib'],'T071':['AZD7545'],'T072':['MCC950']}

def graph_index():
    p=ROOT/'preflight/pool-structure-exclusion.json'
    if p.exists():return json.loads(p.read_text())
    original=json.loads((RECALL/'verification/benchmark-graph-index.json').read_text())
    index=collections.defaultdict(lambda:collections.defaultdict(list))
    for graph,rows in original['by_graph'].items():
        keys=v.structure_keys(graph)
        # Drop stereochemistry/isotopes and counterions for a conservative
        # exclusion check, never for scoring recalled structure correctness.
        key=keys['parent_connectivity'] or keys['connectivity']
        for row in rows:
            tid=row['target_id'];rec={k:row[k] for k in ['environment_id','node_id']}
            if rec not in index[tid][key]:index[tid][key].append(rec)
    save(p,index);return index

def evidence_rank(tid,e):
    status=e['context_status'];title=e['assay_title'].lower();penalty=0
    desired={'T015':'D688N_supported','T029':'MTA_context_supported','T047':'BD1_supported','T061':'cyclin_T1_supported'}
    if tid in desired:penalty=int(status!=desired[tid])
    if status=='MTA_absent_not_matching':penalty=2
    if tid=='T061' and ('cyclink' in title or 'cyclin k' in title):penalty=2
    return (penalty,e['evidence_tier']!='binding_affinity',e['assay_title'])

def prepare():
    if (ROOT/'run.json').exists():raise ValueError('Do not replace frozen treatment')
    assert json.loads((RECALL/'SUMMARY.json').read_text())['status']=='complete'
    ls=json.loads((RECALL/'filtered-ligands.json').read_text());index=graph_index()
    targets=json.loads((RECALL/'recall/public/targets.json').read_text())['targets'];anchors=[]
    for t in targets:
        tid=t['target_id'];options=[];excluded=[]
        for l in ls:
            if l['target_id']!=tid:continue
            keys=v.structure_keys(l['reference_smiles']);k=keys['parent_connectivity'] or keys['connectivity']
            reason=None
            if k in index.get(tid,{}):reason='same_target_pool_parent_connectivity_overlap'
            elif not set(l['identity_basis'])&{'main_name','primary_source_disambiguated'}:reason='unresolved_main_name'
            elif Chem.MolFromSmiles(l['reference_smiles']).GetNumHeavyAtoms()>100:reason='large_molecule_outside_small_molecule_anchor_scope'
            if reason:excluded.append({'cid':l['cid'],'name':l['display_name'],'reason':reason});continue
            options.append(l)
        preferred=[v.name_key(n) for n in PREFERRED.get(tid,[])]
        def rank(l):
            names={v.name_key(n) for n in l['names_recalled']+[l['display_name']]}
            pref=min((i for i,n in enumerate(preferred) if n in names),default=len(preferred))
            context_penalty=min(evidence_rank(tid,e)[0] for e in l['evidence'])
            return (context_penalty,pref,-len(l['replicates_named']),not any(e['evidence_tier']=='binding_affinity' for e in l['evidence']),l['cid'])
        options.sort(key=rank);selected=options[0] if options else None
        anchors.append(dict(target_id=tid,target=t['target'],selected=selected,eligible_cids=[l['cid'] for l in options],excluded=excluded,
            no_anchor_reason=None if selected else 'No recalled small molecule with resolved name, qualifying source evidence, and no same-target pool structure overlap.'))
    save(ROOT/'anchors.json',anchors);aidx={a['target_id']:a for a in anchors}
    manifest=json.loads((BASE/'manifest.private.json').read_text());overlay=json.loads((RECALL/'target-overlay.json').read_text())['environments']
    for o in overlay:
        row=manifest['environments'][o['environment_id']];row['target_overlay']=o
        a=aidx.get(o.get('probe_target_id'));l=a['selected'] if a else None
        if not l:continue
        # Include source scope, but no source-patent table, CID, benchmark node
        # ID, hidden measurement, assay rank or pool optimum is exposed.
        e=min(l['evidence'],key=lambda e:evidence_rank(l['target_id'],e))
        row['memory_reference']=dict(name=l['display_name'],isomeric_smiles=l['reference_smiles'],target=o['adjudicated_target'],
            source='External reference: deposited structure and target activity checked against source records.',
            background_activity='A source reports '+e['endpoint']+' <=100 nM; this is an external assay, not an episode measurement.',
            evidence_type=e['evidence_tier'],source_assay_scope=e['assay_title'],context_limitation=e['context_status'])
    save(ROOT/'manifest.private.json',manifest)
    lines=['FROZEN DESIGN: VERIFIED RECALL STRUCTURE CONTEXT',
        'Astra high, Luna high, Qwen3.6 native thinking (no distinct high tier documented).',
        'Same 100 frozen environments, starts, IDs, menu seeds, eight choices, 75 decisions, STOP and 0.01 assay cost. Three fresh repeats per model and condition.',
        'Fresh control uses corrected target/species/assay context with no ligand. Supported original method descriptions are preserved with an appended source-review note; excerpts for seven wrong target/variant/readout labels are replaced by their adjudicated context. Treatment adds one fixed named, externally verified structure and its source activity scope. Same anchor for all models/repeats of a target. Target/context corrections apply to both conditions.',
        'Each target with no eligible anchor receives only the control runs; no duplicate no-ligand samples are described as treatment. The unresolved HCV target is control-only.',
        'Select from source-supported Astra recalled names, first preferring explicit D688N/MTA/BD1/cyclin-T1 context support where applicable (and penalizing explicitly different cyclin K), then the predeclared preferred names, recall count, reported Ki/Kd evidence and CID. Missing exact construct/cofactor evidence is stated in the prompt; generic target evidence is not an exact-context guarantee. Exclude unresolved main names, >100-heavy-atom molecules and same-target pool overlap after salt/charge/stereo/isotope normalization. No benchmark potency or optimum is used in selection. Tautomer equivalence is not guaranteed by the overlap screen.',
        'Primary endpoint: within-environment ligand minus contemporaneous control final net reward, averaging three repeats first, on eligible environments. 10000 bootstrap resamples of target groups; all environments/repeats for a target stay together. Report per-model 95% intervals, Bonferroni 98.333% intervals for three primary contrasts, and paired win/tie/loss counts. Also report gain, assays, STOP/failure, exact-optimum and token/latency differences.',
        'Historical triplicate comparison is secondary and explicitly confounded by target/context corrections, app release and elapsed-time/model-backend changes. It is not the causal estimate of the ligand-context effect.',
        'This tests benefit from supplied named ligand structures and activity context. It cannot identify training-set memorization or separate name recall from structural analogy; Astra-derived anchors may favor Astra. Source potency need not transfer to the benchmark construct/assay.',
        'No tools in any model call. Fresh public measurement state only; previous rationales/internal reasoning are not replayed. Invalid completed output is a model failure; never resample it. Retain all requests, raw outputs, receipts and transactions. Infrastructure interruptions pause affected conditions for review.',
        'Existing ChatGPT sign-in and verified-zero-cost UW proxy only. No paid fallback or remote GPU workload.',
        'Selection script SHA256: '+digest(__file__)]
    (ROOT/'PROTOCOL.txt').write_text('\n\n'.join(lines)+'\n')
    print(json.dumps({'eligible_targets':sum(a['selected'] is not None for a in anchors),'eligible_environments':sum(bool(r.get('memory_reference')) for r in manifest['environments'].values())}))
    for a in anchors:print(a['target_id'],a['selected']['display_name'] if a['selected'] else 'NO ANCHOR')

if __name__=='__main__':prepare()
