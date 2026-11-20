"""Coordinate validation, identity mappings, and hidden crystal contact labels."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

import gemmi
import numpy as np
import requests
from rdkit import Chem

from pose_contacts_prepare import save

BACKBONE = {'N', 'CA', 'C', 'O'}
SIDECHAINS = {
 'ALA':'CB','ARG':'CB CG CD NE CZ NH1 NH2','ASN':'CB CG OD1 ND2','ASP':'CB CG OD1 OD2',
 'CYS':'CB SG','GLN':'CB CG CD OE1 NE2','GLU':'CB CG CD OE1 OE2','GLY':'',
 'HIS':'CB CG ND1 CD2 CE1 NE2','ILE':'CB CG1 CG2 CD1','LEU':'CB CG CD1 CD2',
 'LYS':'CB CG CD CE NZ','MET':'CB CG SD CE','PHE':'CB CG CD1 CD2 CE1 CE2 CZ',
 'PRO':'CB CG CD','SER':'CB OG','THR':'CB OG1 CG2','TRP':'CB CG CD1 CD2 NE1 NE3 CE2 CE3 CZ2 CZ3 CH2',
 'TYR':'CB CG CD1 CD2 CE1 CE2 CZ OH','VAL':'CB CG1 CG2'}
# TRP has NE1 but no NE3.
SIDECHAINS['TRP'] = 'CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2'


def table(block, category):
    d = block.get_mmcif_category(category)
    return [dict(zip(d, vals)) for vals in zip(*d.values())] if d else []


def download_cif(root, identifier, ligand=False):
    path = root / 'private' / ('ccd' if ligand else 'structures') / (identifier + '.cif')
    if not path.exists():
        url = (f'https://files.rcsb.org/ligands/download/{identifier}.cif' if ligand
               else f'https://files.rcsb.org/download/{identifier}.cif')
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(response.text)
    return gemmi.cif.read_file(str(path)).sole_block()


def atoms(block):
    """Model 1, highest-occupancy conformer per residue (never mix A and B)."""
    grouped = defaultdict(list)
    for a in table(block, '_atom_site.'):
        if a.get('pdbx_PDB_model_num', '1') != '1' or a['type_symbol'] in {'H', 'D'}:
            continue
        if float(a['occupancy']) <= 0:
            continue
        key = (a['label_asym_id'], a['label_seq_id'], a['auth_seq_id'], a['label_comp_id'])
        grouped[key].append(a)
    result = []
    for group in grouped.values():
        scores = defaultdict(list)
        for a in group:
            if a['label_alt_id']:
                scores[a['label_alt_id']].append(float(a['occupancy']))
        alt = min(scores, key=lambda x: (-np.mean(scores[x]), x)) if scores else None
        chosen = [a for a in group if not a['label_alt_id'] or a['label_alt_id'] == alt]
        names = set()
        for a in sorted(chosen, key=lambda x: -float(x['occupancy'])):
            if a['label_atom_id'] not in names:
                result.append(a); names.add(a['label_atom_id'])
    return result


def xyz(a):
    return np.array([float(a['Cartn_' + k]) for k in 'xyz'])


def ligand_graph(root, ccd, smiles):
    """Map stable SMILES atom indices onto CCD atom names by full graph match."""
    block = download_cif(root, ccd, ligand=True)
    aa = [a for a in table(block, '_chem_comp_atom.') if a['type_symbol'] not in {'H', 'D'}]
    names = [a['atom_id'] for a in aa]
    rw = Chem.RWMol()
    for a in aa:
        atom = Chem.Atom(a['type_symbol'].title()); atom.SetFormalCharge(int(a.get('charge') or 0))
        rw.AddAtom(atom)
    order = {'SING': Chem.BondType.SINGLE, 'DOUB': Chem.BondType.DOUBLE, 'TRIP': Chem.BondType.TRIPLE, 'AROM': Chem.BondType.AROMATIC}
    for b in table(block, '_chem_comp_bond.'):
        if b['atom_id_1'] in names and b['atom_id_2'] in names:
            rw.AddBond(names.index(b['atom_id_1']), names.index(b['atom_id_2']), order[b['value_order'].upper()])
    cmol = rw.GetMol(); Chem.SanitizeMol(cmol)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() != cmol.GetNumAtoms():
        raise ValueError('CCD/SMILES atom count mismatch')
    matches = cmol.GetSubstructMatches(mol, uniquify=False, maxMatches=10000)
    if not matches:
        raise ValueError('CCD/SMILES graph mismatch')
    match = min(matches)
    atom_names = [names[i] for i in match]
    ids = [a.GetSymbol() + str(a.GetIdx()) for a in mol.GetAtoms()]
    bonds = []
    symbols = {Chem.BondType.SINGLE:'-', Chem.BondType.DOUBLE:'=', Chem.BondType.TRIPLE:'#', Chem.BondType.AROMATIC:':'}
    for b in mol.GetBonds():
        bonds.append(ids[b.GetBeginAtomIdx()] + symbols[b.GetBondType()] + ids[b.GetEndAtomIdx()])
    mapped = Chem.Mol(mol)
    for a in mapped.GetAtoms(): a.SetAtomMapNum(a.GetIdx()+1)
    return dict(smiles=smiles, mapped_smiles=Chem.MolToSmiles(mapped), atom_ids=ids,
        ccd_atom_names=atom_names, bonds=bonds,
        symmetry_permutations=[list(m) for m in mol.GetSubstructMatches(mol, uniquify=False, useChirality=True, maxMatches=10000)],
        formal_charges={ids[a.GetIdx()]:a.GetFormalCharge() for a in mol.GetAtoms() if a.GetFormalCharge()})


def validate(root, inventory, candidate, entries, graph):
    entry = entries[candidate['pdb_id']]
    block = download_cif(root, candidate['pdb_id'])
    aa = atoms(block)
    target_chains = set()
    chain_sequences = {}
    for entity in entry.get('polymer_entities') or []:
        ci = entity['rcsb_polymer_entity_container_identifiers']
        seq = entity['entity_poly']['pdbx_seq_one_letter_code_can']
        for chain in ci['asym_ids']:
            chain_sequences[chain] = seq
        refs = {r['database_accession'] for r in ci.get('reference_sequence_identifiers') or [] if r['database_name']=='UniProt'}
        if refs & set(inventory['accessions']): target_chains.update(ci['asym_ids'])
    proteins = [a for a in aa if a['label_seq_id'] and a['label_asym_id'] in chain_sequences]
    instances = defaultdict(list)
    for a in aa:
        if a['label_comp_id'] == candidate['ccd'] and not a['label_seq_id']:
            instances[(a['label_asym_id'], a['auth_seq_id'])].append(a)
    choices = []
    for key, ligand in instances.items():
        named = {a['label_atom_id']: a for a in ligand}
        if set(named) != set(graph['ccd_atom_names']):
            continue
        coords = np.array([xyz(named[n]) for n in graph['ccd_atom_names']])
        # Experimental covalent ligand complexes require a distinct input/scoring contract.
        covalent = any(c.get('conn_type_id', '').startswith('covale') and
            (c.get('ptnr1_label_asym_id') == key[0] or c.get('ptnr2_label_asym_id') == key[0])
            for c in table(block, '_struct_conn.'))
        if covalent: continue
        near = [a for a in proteins if np.linalg.norm(coords-xyz(a), axis=1).min() <= 5.0]
        near_target = [a for a in near if a['label_asym_id'] in target_chains]
        if len({(a['label_asym_id'], a['label_seq_id']) for a in near_target}) < 3:
            continue
        chains = sorted({a['label_asym_id'] for a in near})
        if sum(len(chain_sequences[c]) for c in chains) > 1664:
            continue
        if any(re.search('[^ACDEFGHIKLMNPQRSTVWY]', chain_sequences[c]) for c in chains):
            continue
        if any(a['label_comp_id'] not in SIDECHAINS for a in near):
            continue
        choices.append((sum(float(a['occupancy']) for a in ligand)/len(ligand), key, coords, chains))
    if not choices:
        raise ValueError('No complete noncovalent ligand instance contacting >=3 target residues within size/sequence limits')
    _, key, coords, chains = sorted(choices, key=lambda x:(-x[0], x[1]))[0]
    # Neutral chain labels and construct-relative sequence positions apply identically
    # to predictions and crystals, avoiding PDB author-numbering mismatch.
    remap = {c: chr(65+i) for i,c in enumerate(chains)}
    grouped = defaultdict(list)
    for a in proteins:
        if a['label_asym_id'] in chains:
            part = 'BB' if a['label_atom_id'] in BACKBONE | {'OXT'} else 'SC'
            grouped[(a['label_asym_id'], int(a['label_seq_id']), a['label_comp_id'], part)].append(a)
    contacts, eligible, masked = [], [], []
    for (chain, pos, resname, part), group in sorted(grouped.items()):
        group_id = f'{remap[chain]}:{resname}{pos}:{part}'
        expected = BACKBONE if part == 'BB' else set(SIDECHAINS.get(resname, '').split())
        names = {a['label_atom_id'] for a in group}
        if not expected or not expected <= names:
            masked.append(group_id); continue
        eligible.append(group_id)
        distances = np.linalg.norm(coords[:,None,:] - np.array([xyz(a) for a in group])[None,:,:],axis=2).min(axis=1)
        for atom, distance in zip(graph['atom_ids'], distances):
            if distance <= 5.0:
                contacts.append(dict(atom=atom, residue_group=group_id, distance=float(distance)))
    if len(contacts) < 5:
        raise ValueError('Too few fully observed contacts')
    return dict(pdb_id=candidate['pdb_id'], ligand_instance=list(key), chain_remapping=remap,
        proteins=[dict(id=remap[c], sequence=chain_sequences[c]) for c in chains],
        crystal_interactions=contacts, evaluable_residue_groups=eligible, masked_residue_groups=masked,
        crystal_file_sha256=hashlib.sha256((root/'private/structures'/f"{candidate['pdb_id']}.cif").read_bytes()).hexdigest(),
        structure_scope='Selected ligand instance and protein chains contacting it in the deposited asymmetric unit; no symmetry-generated crystal mates',
        construct_differences=table(block, '_struct_ref_seq_dif.'))


def identity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def context_rows(row, tasks):
    pool = json.loads(Path(row['path']).read_text())
    blocked = {identity(t['ligand']['smiles']) for t in tasks}
    nodes = {n['id']: n for n in pool['nodes'] if identity(n['smiles']) not in blocked}
    adjacency = {i:set() for i in nodes}
    for edge in pool['edges']:
        a,b=edge['source'],edge['target']
        if a in nodes and b in nodes: adjacency[a].add(b);adjacency[b].add(a)
    # Start and traverse without reading numerical results. Preserve graph-frontier rule.
    start = row['start_id']
    if start not in nodes: start = min(nodes)
    rng = random.Random(int(hashlib.sha256(row['environment_id'].encode()).hexdigest()[:16],16))
    selected = [start]; seen={start}; frontier=set(adjacency[start])
    while frontier and len(selected)<100:
        chosen=rng.choice(sorted(frontier));selected.append(chosen);seen.add(chosen)
        frontier=(frontier | adjacency[chosen])-seen
    if len(selected)<100: raise ValueError(f'Only {len(selected)} graph-reachable contexts after target identity exclusion')
    public=[]
    for i,nid in enumerate(selected):
        node=nodes[nid];m=node['measurement']
        measurement={k:v for k,v in m.items() if k in {'p_activity','relation','p_activity_lower','p_activity_upper','p_activity_lower_strict','p_activity_upper_strict','endpoint'} and v is not None}
        public.append(dict(id=f'assay_{i+1:03}',smiles=node['smiles'],measurement=measurement))
    return public,selected


def assemble(root):
    inventories=json.loads((root/'private/inventory.json').read_text())
    entries={e['rcsb_id']:e for e in json.loads((root/'private/entries.json').read_text())}
    panel=json.loads((root/'private/source-panel.json').read_text())['environments']
    tasks=[];exclusions=[];cache={}
    artifact_ids={l.split()[0] for l in (root/'private/docs/biolip-artifact-ligands.txt').read_text().splitlines() if l.strip()}
    artifact_ids.update('Y01 O4B ACK ADN APR AR6 AYU HBI GSH GSS BTN'.split())
    for env in inventories:
        eid=env['environment_id']; chosen=[]
        required = set(re.findall(r'\b([ACDEFGHIKLMNPQRSTVWY]\d+[ACDEFGHIKLMNPQRSTVWY])\b',panel[eid]['target']+' '+env['target']))
        if required:
            exclusions.append(dict(environment_id=eid,reason='Explicit assay variant requires manual construct adjudication: '+','.join(sorted(required))))
            continue
        # Two distinct chemotypes if available. Near means >=0.5; far <=0.3.
        eligible=[c for c in env['candidates'] if c['ccd'] not in artifact_ids]
        near=sorted(eligible,key=lambda c:(-c['maximum_environment_similarity'], c['resolution'],c['pdb_id'],c['ccd']))
        far=sorted((c for c in eligible if c['maximum_environment_similarity']<=.3),key=lambda c:(c['resolution'],-c['maximum_environment_similarity'],c['pdb_id'],c['ccd']))
        for arm,candidates in [('similar',near),('dissimilar',far)]:
            if arm=='similar' and near and near[0]['maximum_environment_similarity']<.5:
                arm='nearest_available_below_0.5'
            tested=set()
            for candidate in candidates:
                if candidate['ccd'] in {c['ligand']['ccd'] for c in chosen}:continue
                if candidate['resolution']>3.0:continue
                key=(candidate['pdb_id'],candidate['ccd'])
                if key in tested:continue
                tested.add(key)
                try:
                    if key not in cache:
                        graph=ligand_graph(root,candidate['ccd'],candidate['smiles'])
                        structure=validate(root,env,candidate,entries,graph)
                        cache[key]=(graph,structure)
                    graph,structure=cache[key]
                    tid='pose_'+hashlib.sha256((eid+'|'+candidate['pdb_id']+'|'+candidate['ccd']).encode()).hexdigest()[:16]
                    chosen.append(dict(task_id=tid,environment_id=eid,target=env['target'],accessions=env['accessions'],
                        similarity_arm=arm,selection=candidate,ligand=dict(ccd=candidate['ccd'],**graph),**structure))
                    break
                except (ValueError,RuntimeError,requests.RequestException) as error:
                    exclusions.append(dict(environment_id=eid,pdb_id=candidate['pdb_id'],ccd=candidate['ccd'],reason=str(error)))
        if chosen:
            try:
                assays,source_ids=context_rows(panel[eid],chosen)
                for task in chosen:
                    task['assay_context']=assays;task['assay_source_node_ids']=source_ids
                    save(root/'private/tasks'/(task['task_id']+'.json'),task)
                    tasks.append(task)
            except ValueError as error:
                exclusions.append(dict(environment_id=eid,reason=str(error)))
        save(root/'private/coordinate-exclusions.json',exclusions)
        save(root/'private/task-index.json',[{k:t[k] for k in ['task_id','environment_id','target','similarity_arm','selection']} for t in tasks])
        print(f"Validated {len(tasks)} tasks after {env['target']}",flush=True)
    summary=dict(tasks=len(tasks),environments=len({t['environment_id'] for t in tasks}),
        similar=sum(t['similarity_arm']=='similar' for t in tasks),dissimilar=sum(t['similarity_arm']=='dissimilar' for t in tasks),
        nearest_below_threshold=sum(t['similarity_arm']=='nearest_available_below_0.5' for t in tasks),
        conditions=[0,1,10,100],llm_model='gpt-6-astra',reasoning_effort='high',planned_llm_calls=4*len(tasks),
        status='coordinate_validated; prediction backend and prompt/scorer audit pending')
    save(root/'assembly-summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    assemble(p.parse_args().output.resolve())
