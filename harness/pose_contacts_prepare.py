"""Assemble crystal-grounded contact tasks from the frozen 100-environment panel.

Network responses, candidate selection, and exclusions are retained privately.
No model inference is performed by the discovery stage.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import requests
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

HERE = Path(__file__).resolve().parent
PANEL = HERE / 'frontier100-rationale-20261115/manifest.private.json'
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
RDLogger.DisableLog('rdApp.warning')
EXCLUDED_CCD = set('ATP ADP AMP ANP ACP GTP GDP GMP GNP GSP NAD NAP NAI NDP FAD FMN SAM SAH COA ACO HEM HEC HEO PLP PQQ NAG NDG BMA MAN GAL GLC BGC FUC GOL EDO PEG PGE PG4 P6G P33 P4G 1PE PEE PE4 PE5 PE8 PEO DMS MPD TRS MES HEP EPE BME DTT TCEP CHS CLR CHL LDA LMT DDM BOG C8E C10 C12 C14 SDS OLA OLC SO4 PO4 CIT ACT ACE'.split())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def cached(root, name, url, payload=None):
    path = root / 'private/http' / (name + '.json')
    if path.exists():
        return json.loads(path.read_text())['body']
    for attempt in range(4):
        try:
            response = (requests.post(url, json=payload, timeout=90) if payload is not None
                        else requests.get(url, timeout=90))
            if response.status_code == 204:
                body = {'total_count': 0, 'result_set': []}
            else:
                response.raise_for_status()
                body = response.json()
            if isinstance(body, dict) and body.get('errors'):
                raise ValueError(body['errors'])
            save(path, dict(url=url, request=payload, retrieved_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), body=body))
            return body
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def search(root, accession):
    nodes = [dict(type='terminal', service='text', parameters=dict(
        attribute='rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession',
        operator='exact_match', value=accession)),
        dict(type='terminal', service='text', parameters=dict(attribute='exptl.method', operator='exact_match', value='X-RAY DIFFRACTION'))]
    payload = dict(query=dict(type='group', logical_operator='and', nodes=nodes),
                   return_type='entry', request_options=dict(return_all_hits=True))
    body = cached(root, 'search-' + accession, 'https://search.rcsb.org/rcsbsearch/v2/query', payload)
    return accession, [r['identifier'] for r in body.get('result_set', [])]


def fetch_entries(root, ids):
    query = '''{entries(entry_ids:IDS){rcsb_id struct{title} rcsb_entry_info{resolution_combined}
    polymer_entities{rcsb_id entity_poly{pdbx_seq_one_letter_code_can} rcsb_polymer_entity_container_identifiers{asym_ids auth_asym_ids reference_sequence_identifiers{database_name database_accession}}}
    nonpolymer_entities{rcsb_id pdbx_entity_nonpoly{comp_id name} nonpolymer_comp{chem_comp{id name formula_weight} rcsb_chem_comp_descriptor{SMILES SMILES_stereo}}}}}'''.replace('IDS', json.dumps(ids))
    key = hashlib.sha256(query.encode()).hexdigest()[:16]
    return cached(root, 'entries-' + key, 'https://data.rcsb.org/graphql', {'query': query})['data']['entries']


def ligand_candidate(entity):
    comp = entity.get('nonpolymer_comp') or {}
    ccd = (comp.get('chem_comp') or {}).get('id')
    if not ccd or ccd in EXCLUDED_CCD:
        return None
    desc = comp.get('rcsb_chem_comp_descriptor') or {}
    smiles = desc.get('SMILES_stereo') or desc.get('SMILES')
    mol = Chem.MolFromSmiles(smiles or '')
    if not smiles or mol is None or '.' in smiles or not 12 <= mol.GetNumHeavyAtoms() <= 100:
        return None
    if sum(a.GetAtomicNum() == 6 for a in mol.GetAtoms()) < 6:
        return None
    return dict(ccd=ccd, smiles=Chem.MolToSmiles(mol), name=comp['chem_comp']['name'],
                heavy_atoms=mol.GetNumHeavyAtoms()), FP.GetFingerprint(mol)


def discover(root):
    rows = json.loads(PANEL.read_text())['environments']
    assert len(rows) == 100
    save(root / 'private/source-panel.json', dict(path=str(PANEL), sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(), environments=rows))
    accessions = sorted({a for r in rows.values() for a in r['target_overlay']['adjudicated_accessions']})
    found = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        for f in as_completed([executor.submit(search, root, a) for a in accessions]):
            accession, ids = f.result(); found[accession] = ids
    save(root / 'private/accession-pdbs.json', found)
    ids = sorted({x for v in found.values() for x in v})
    print(f'{len(accessions)} accessions; {len(ids)} unique X-ray entries', flush=True)
    entries = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for f in as_completed([executor.submit(fetch_entries, root, ids[i:i+40]) for i in range(0, len(ids), 40)]):
            entries.extend(x for x in f.result() if x)
    save(root / 'private/entries.json', entries)
    by_acc = {a: [] for a in accessions}
    for e in entries:
        proteins = e.get('polymer_entities') or []
        accs = {s['database_accession'] for p in proteins for s in
                (p['rcsb_polymer_entity_container_identifiers'].get('reference_sequence_identifiers') or []) if s['database_name'] == 'UniProt'}
        for a in accs & set(accessions):
            by_acc[a].append(e)
    ligand_cache = {}
    inventories = []
    for eid, row in rows.items():
        pool = json.loads(Path(row['path']).read_text())
        nodes = pool['nodes']
        molecules = [Chem.MolFromSmiles(n['smiles']) for n in nodes]
        if any(m is None for m in molecules):
            raise ValueError('Invalid environment SMILES: ' + eid)
        fps = [FP.GetFingerprint(m) for m in molecules]
        overlay = row['target_overlay']; candidate_entries = {}
        for a in overlay['adjudicated_accessions']:
            candidate_entries.update({e['rcsb_id']: e for e in by_acc.get(a, [])})
        candidates = []
        for e in candidate_entries.values():
            resolution = min((e.get('rcsb_entry_info') or {}).get('resolution_combined') or [99])
            for n in e.get('nonpolymer_entities') or []:
                ccd = n['pdbx_entity_nonpoly']['comp_id']
                if ccd not in ligand_cache:
                    ligand_cache[ccd] = ligand_candidate(n)
                v = ligand_cache[ccd]
                if v is None:
                    continue
                lig, fp = v
                similarities = DataStructs.BulkTanimotoSimilarity(fp, fps)
                best = max(range(len(nodes)), key=lambda i: similarities[i])
                candidates.append(dict(**lig, pdb_id=e['rcsb_id'], resolution=resolution,
                    maximum_environment_similarity=similarities[best], nearest_compound_id=nodes[best]['id'],
                    nearest_compound_smiles=nodes[best]['smiles']))
        candidates.sort(key=lambda c: (-c['maximum_environment_similarity'], c['resolution'], c['pdb_id'], c['ccd']))
        item = dict(environment_id=eid, target=overlay['adjudicated_target'], accessions=overlay['adjudicated_accessions'],
                    source_nodes=len(nodes), xray_entries=len(candidate_entries), candidates=candidates,
                    status='candidates_need_coordinate_validation' if candidates else ('no_adjudicated_accession' if not overlay['adjudicated_accessions'] else 'no_eligible_small_molecule_xray_candidate'))
        inventories.append(item)
        save(root / 'private/inventory' / (eid + '.json'), item)
    save(root / 'private/inventory.json', inventories)
    save(root / 'discovery-summary.json', dict(environments=100, accessions=len(accessions), unique_xray_entries=len(ids),
        environments_with_candidates=sum(bool(r['candidates']) for r in inventories),
        environments_with_similar_candidate=sum(any(c['maximum_environment_similarity'] >= .5 for c in r['candidates']) for r in inventories),
        environments_with_dissimilar_candidate=sum(any(c['maximum_environment_similarity'] <= .3 for c in r['candidates']) for r in inventories),
        similarity='RDKit Morgan radius 2, 2048 bits, Tanimoto; maximum over all environment compounds; does not use activities',
        note='Provisional candidates. Coordinate, target-chain, ligand completeness, covalency, and construct checks precede task admission.'))
    print((root / 'discovery-summary.json').read_text(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['discover'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    discover(args.output.resolve())
