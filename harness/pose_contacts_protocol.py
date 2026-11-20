"""Compact public prompts and deterministic crystal-contact scoring."""
from __future__ import annotations
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem

from pose_contacts_prepare import save
from pose_contacts_structures import atoms,xyz,BACKBONE,SIDECHAINS

INSTRUCTIONS = '''Refine the supplied predicted protein–ligand contact distances using the ligand chemistry and any supplied assay results from the same target campaign. The initial contacts are computational predictions and may be wrong. Assay pActivity is minus log10 of the reported molar concentration; retain any inequality or interval meaning. Assay results describe potency, not measured contacts.
Return only the interactions object required by the output schema: the complete predicted contact list, not a patch. You may preserve, remove, change, or add contacts. Each contact gives a ligand atom ID, a residue_group, and a distance in Angstrom. residue_group is CHAIN:RESNAMEposition:BB or :SC, with 1-based positions in the modeled protein construct. BB comprises N, CA, C, O and terminal OXT; SC comprises the other nonhydrogen atoms. Distance is the minimum Euclidean distance from that ligand atom to any heavy atom in that residue group. Report only distances greater than 0 and at most 5 Angstrom, with no duplicate atom/group pairs. Do not output explanations, coordinates, atom lists, bonds, or SMILES. No tools are available.'''

SCHEMA={'type':'object','properties':{'interactions':{'type':'array','items':{
    'type':'object','properties':{'atom':{'type':'string'},'residue_group':{'type':'string'},'distance':{'type':'number'}},
    'required':['atom','residue_group','distance'],'additionalProperties':False}}},'required':['interactions'],'additionalProperties':False}


def prediction_contacts(task,path):
    block=gemmi.cif.read_file(str(path)).sole_block();aa=atoms(block)
    ligand=[a for a in aa if a['label_asym_id']=='L']
    mol=Chem.MolFromSmiles(task['ligand']['smiles']);mh=Chem.AddHs(mol)
    ranks=list(Chem.CanonicalRankAtoms(mh))
    expected=[a.GetSymbol().upper()+str(ranks[a.GetIdx()]+1) for a in mol.GetAtoms()]
    named={a['label_atom_id']:a for a in ligand}
    if len(named)!=len(ligand) or set(expected)!=set(named):
        raise ValueError('ESMFold2 SMILES atom-name mapping mismatch; refuse coordinate-based guess')
    for a,name in zip(mol.GetAtoms(),expected):
        if a.GetSymbol().upper()!=named[name]['type_symbol'].upper():raise ValueError('Element mapping mismatch')
    coords=np.array([xyz(named[n]) for n in expected])
    proteins={p['id']:p['sequence'] for p in task['proteins']}
    groups=defaultdict(list)
    for a in aa:
        chain=a['label_asym_id']
        if chain not in proteins:continue
        pos=int(a['label_seq_id']);res=a['label_comp_id']
        one=gemmi.find_tabulated_residue(res).one_letter_code
        if not 1<=pos<=len(proteins[chain]) or proteins[chain][pos-1]!=one:
            raise ValueError('Protein construct numbering mismatch')
        part='BB' if a['label_atom_id'] in BACKBONE|{'OXT'} else 'SC'
        groups[f'{chain}:{res}{pos}:{part}'].append(a)
    contacts=[]
    for group,pa in sorted(groups.items()):
        distance=np.linalg.norm(coords[:,None,:]-np.array([xyz(a) for a in pa])[None,:,:],axis=2).min(axis=1)
        for atom,d in zip(task['ligand']['atom_ids'],distance):
            if d<=5:contacts.append(dict(atom=atom,residue_group=group,distance=round(float(d),2)))
    return contacts,dict(method='ESMFold2 SMILES tokenizer: CanonicalRankAtoms(AddHs(MolFromSmiles)); element + (rank+1); exact names and elements verified',mapping=dict(zip(task['ligand']['atom_ids'],expected)),structure_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def prompt(task,initial,n):
    ligand=task['ligand'];byatom=defaultdict(list)
    for c in initial:byatom[c['atom']].append(f"{c['residue_group']}={c['distance']:.2f}")
    lines=['LIGAND POSE (compact).',f"atoms [{len(ligand['atom_ids'])}] (id = element symbol + zero-based SMILES atom index): "+' '.join(ligand['atom_ids']),
        f"bonds [{len(ligand['bonds'])}] (A-B single, A=B double, A#B triple, A:B aromatic): "+' '.join(ligand['bonds']),
        'target_smiles: '+ligand['smiles'],'interactions (ligand atom: protein CHAIN:RESIDUE:BB|SC=minimum heavy-atom distance in Angstrom; cutoff 5):']
    for atom in ligand['atom_ids']:lines.append(atom+': '+('; '.join(byatom[atom]) or 'none'))
    lines+=['','ASSAY RESULTS ['+str(n)+'] (same target; distinct compounds):']
    lines += [json.dumps(x,separators=(',',':')) for x in task['assay_context'][:n]]
    return '\n'.join(lines)


def parse(value,task):
    if isinstance(value,str):value=json.loads(value)
    if not isinstance(value,dict) or set(value)!={'interactions'} or not isinstance(value['interactions'],list):
        raise ValueError('Expected only an interactions array')
    output={};masked=0
    all_groups=set()
    for p in task['proteins']:
        for i,one in enumerate(p['sequence'],1):
            res=gemmi.expand_one_letter_sequence(one,gemmi.ResidueKind.AA)[0]
            all_groups.add(f"{p['id']}:{res}{i}:BB")
            if one!='G':all_groups.add(f"{p['id']}:{res}{i}:SC")
    evaluable=set(task['evaluable_residue_groups']);seen=set()
    for c in value['interactions']:
        if not isinstance(c,dict) or set(c)!={'atom','residue_group','distance'}:raise ValueError('Invalid contact fields')
        if not isinstance(c['atom'],str) or not isinstance(c['residue_group'],str):raise ValueError('Invalid contact identifiers')
        d=c['distance']
        if isinstance(d,bool) or not isinstance(d,(int,float)) or not math.isfinite(d) or not 0<d<=5:raise ValueError('Invalid contact distance')
        key=(c['atom'],c['residue_group'])
        if key in seen:raise ValueError('Duplicate contact')
        seen.add(key)
        if c['residue_group'] in all_groups-evaluable:
            masked+=1;continue
        # Unknown groups/atoms remain predictions and therefore count as false positives.
        output[key]=float(d)
    return output,masked


def score(value,task,tolerance=.5):
    pred,masked=parse(value,task)
    truth={(c['atom'],c['residue_group']):c['distance'] for c in task['crystal_interactions']}
    ids=task['ligand']['atom_ids'];best=None
    for permutation in task['ligand']['symmetry_permutations']:
        rename={ids[i]:ids[j] for i,j in enumerate(permutation)}
        mapped={(rename.get(a,a),r):d for (a,r),d in pred.items()}
        common=set(mapped)&set(truth);tp=len(common)
        errors=[abs(mapped[k]-truth[k]) for k in common]
        dtp=sum(e<=tolerance for e in errors);denom=len(mapped)+len(truth)
        rec=dict(contact_precision=tp/len(mapped) if mapped else 0.0,contact_recall=tp/len(truth),
            contact_f1=2*tp/denom,distance_tolerant_f1=2*dtp/denom,
            matched_distance_mae=float(np.mean(errors)) if errors else None,
            true_contacts=len(truth),predicted_contacts=len(mapped),matched_contacts=tp,
            distance_tolerant_matches=dtp,masked_predictions=masked,tolerance_angstrom=tolerance,
            symmetry_permutation=permutation)
        order=(rec['contact_f1'],rec['distance_tolerant_f1'],-(rec['matched_distance_mae'] or 0))
        if best is None or order>best[0]:best=(order,rec)
    return best[1]


def prepare_prompts(root):
    task_ids={x['task_id'] for x in json.loads((root/'private/task-index.json').read_text())}
    targets=json.loads((root/'fold-targets.private.json').read_text())
    prepared=[];failures=[]
    for target in targets:
        paths=list((root/'fold-jobs').glob('*/artifacts/'+target['name']+'.cif'))
        if not paths:continue
        if len(paths)>1:raise ValueError('Duplicate fold artifact')
        for tid in target['task_ids']:
            if tid not in task_ids:continue
            task=json.loads((root/'private/tasks'/(tid+'.json')).read_text())
            try:
                initial,mapping=prediction_contacts(task,paths[0])
                save(root/'private/initial-contacts'/(tid+'.json'),dict(interactions=initial,mapping=mapping,baseline=score({'interactions':initial},task)))
                for n in [0,1,10,100]:
                    text=prompt(task,initial,n)
                    path=root/'public/prompts'/f'{tid}-n{n:03}.txt';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text+'\n')
                prepared.append(tid)
            except ValueError as e:failures.append(dict(task_id=tid,error=str(e)))
    save(root/'prompt-preparation.json',dict(prepared_tasks=prepared,failures=failures))
    return prepared
