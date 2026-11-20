"""Materialize source-defined pools without choosing compounds by activity rank."""
import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = ['patent_number','uniprot_acc','organism_scientific','mutations',
          'protein_modification','assay','assay_description_sha256','endpoint']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--harvest', type=Path, required=True)
    p.add_argument('--minimum', type=int, default=100)
    args=p.parse_args()
    index=ROOT.parent/'research/2026-10-20-medchem-rl/patents/candidate-pools.csv'
    groups=[r for r in csv.DictReader(index.open()) if int(r['n_exact_distinct_structure_ids'])>=args.minimum]
    by_target=defaultdict(list)
    for r in groups:
        # Some source UniProt fields contain multiple proteins; the input file is
        # resolved by searching original rows below, never by assuming a filename.
        by_target[r['uniprot_acc']].append(r)
    lookup={tuple(r[k] for k in FIELDS):r for r in groups}
    records=defaultdict(list);manifest=[]
    for src in sorted((args.harvest/'data/h_bench').glob('*.csv')):
        dst=ROOT/'raw/harvest'/src.name
        shutil.copyfile(src,dst)
        manifest.append({'file':str(dst.relative_to(ROOT)),'sha256':digest(dst),
          'source_url':f'https://raw.githubusercontent.com/gero-science/HARVEST/61fd705edbdfcd212f0c9ac23786412b8fdcede2/data/h_bench/{src.name}'})
        for line,r in enumerate(csv.DictReader(dst.open()),2):
            description_hash=hashlib.sha256(r['assay_description'].encode()).hexdigest()
            for endpoint in ['IC50 (nM)','Ki (nM)','Kd (nM)','EC50 (nM)']:
                key=tuple(r.get(k,'') if k not in ['assay_description_sha256','endpoint'] else description_hash if k=='assay_description_sha256' else endpoint for k in FIELDS)
                if key not in lookup or not r[endpoint]:continue
                try:value=float(r[endpoint])
                except ValueError:continue
                if not math.isfinite(value) or value<=0:continue
                exact=r['relation']=='=' and not r['original_range']
                records[key].append({'id':f'{src.stem}:{line}', 'smiles':r['SMILES'],
                    'source_compound_id':r['original_alias'],'chemical_id':r['chemical_id'],
                    'iupac_name':r['compound_IUPAC_name'], 'source_file':str(dst.relative_to(ROOT)),
                    'source_line':line, 'source_url':f"https://patents.google.com/patent/{r['patent_number']}/en",
                    'exact':exact,'value':value,'unit':'nM','relation':r['relation'],
                    'original_range':r['original_range'],'p_activity':9-math.log10(value) if exact else None,
                    'assay_description':r['assay_description'],'endpoint':endpoint,
                    'provided_inchikey':r['InChIKey']})
    out=ROOT/'screening/inputs';out.mkdir(exist_ok=True)
    inventory=[]
    for key,rows in records.items():
        meta=lookup[key]
        name=meta['patent_number']+'_'+meta['uniprot_acc'].replace(';','-').replace(',','-')+'_'+hashlib.sha256('|'.join(key).encode()).hexdigest()[:10]
        obj={'pool_id':name,'source':'HARVEST','metadata':meta,'records':rows,
             'status':'unvalidated_extraction','chronology':'unknown'}
        (out/(name+'.json')).write_text(json.dumps(obj,indent=2))
        inventory.append({'pool_id':name,'source':'HARVEST','input':str((out/(name+'.json')).relative_to(ROOT)),
                          'rows':len(rows),'exact_rows':sum(r['exact'] for r in rows),**meta})
    # Retain all original Moonshot assay rows. Semiquantitative points are not
    # converted to exact labels even when their value happens to look numeric.
    for filename in ['cdd_noncovalent_dates_2023_10_18_filt.csv','cdd_achiral_enantiopure_dates_2023_10_18_filt.csv']:
        src=ROOT/'raw/moonshot'/filename;rows=[]
        for line,r in enumerate(csv.DictReader(src.open()),2):
            raw=r['IC50_(µM)'].strip(); relation='='
            if raw.startswith(('>','<')):relation=raw[0];raw=raw[1:].lstrip('= ')
            try:value=float(raw)
            except ValueError:continue
            if value<=0 or not math.isfinite(value):continue
            exact=relation=='=' and r['Semiquant']=='Quant'
            rows.append({'id':f'moon:{line}','smiles':r['suspected_SMILES'],
              'source_compound_id':r['Canonical_PostEra_ID'],'source_file':str(src.relative_to(ROOT)),
              'source_line':line,'source_url':'https://github.com/asapdiscovery/COVID_moonshot_data_clean/blob/bb7317c5f8c122de5190fbaf7fc9e92d1077841b/'+filename+f'#L{line}',
              'exact':exact,'value':value,'unit':'uM','relation':relation,
              'p_activity':6-math.log10(value) if exact else None,'semiquant':r['Semiquant'],
              'ci_lower_um':r['IC50_CI_(Lower)_(µM)'],'ci_upper_um':r['IC50_CI_(Upper)_(µM)'],
              'hill_slope':r['Hill_slope'],'curve_class':r['CDD_curve_class'],'endpoint':'IC50'})
        name='moonshot_'+('all' if 'noncovalent' in filename else 'achiral_enantiopure')
        obj={'pool_id':name,'source':'Moonshot','metadata':{'target':'SARS-CoV-2 Mpro','assay':'Fluorescence Mpro inhibition','endpoint':'IC50','unit':'uM'},'records':rows,'chronology':'unknown_result_availability'}
        (out/(name+'.json')).write_text(json.dumps(obj,indent=2))
        inventory.append({'pool_id':name,'source':'Moonshot','input':str((out/(name+'.json')).relative_to(ROOT)),'rows':len(rows),'exact_rows':sum(r['exact'] for r in rows)})
    (ROOT/'raw/harvest/manifest.json').write_text(json.dumps(manifest,indent=2))
    (ROOT/'screening/inventory.json').write_text(json.dumps(inventory,indent=2))
    print(json.dumps({'candidate_pools':len(inventory),'harvest_groups':len(records),'moonshot_views':2,'minimum_original_exact_ids':args.minimum}))

if __name__=='__main__':main()
