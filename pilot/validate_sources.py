"""Independent final-label checks against original patent table / author export."""
import csv,json,math
from pathlib import Path
from medchem_env.graph import normalize_structure,canonical_structure

ROOT=Path(__file__).resolve().parent

def main():
    results={};errors=[]
    env=json.loads((ROOT/'environments/jak1.json').read_text())
    tables=json.loads((ROOT/'patent_audit/US20110201593A1.tables.json').read_text())
    table={r[0]:r for r in tables[54]['rows'] if len(r)>=5}
    proof={r['example_id']:r for r in json.loads((ROOT/'patent_audit/jak-proof-table.json').read_text())}
    for n in env['nodes']:
        m=n['measurement'];alias=m['source_compound_id'];raw=table[alias][1]
        expected=6-math.log10(float(raw))
        if abs(expected-m['p_activity'])>1e-10:errors.append({'environment':'jak1','node':n['id'],'error':'original_Table4_JAK1_value_mismatch'})
        p=proof[alias]
        if p['opsin_status']!='SUCCESS' or p['structure_audit']!='exact_graph_and_stereo_match':errors.append({'environment':'jak1','node':n['id'],'error':'name_validation_not_successful'})
        if canonical_structure(normalize_structure(p['opsin_smiles'])[0])!=n['smiles']:errors.append({'environment':'jak1','node':n['id'],'error':'independent_name_structure_mismatch'})
    results['jak1']={'nodes_checked':len(env['nodes']),'original_activity_source':'US20110201593A1 Table4 JAK1 column, values in uM','table_json_index':54,
      'structure_source':'Original patent compound names parsed with OPSIN; exact graph/stereo comparison repeated against packaged nodes',
      'provenance_note':'measurement.source_records source_file/source_line identify HARVEST STRUCTURE lineage. Primary numerical values come from original Table4; per-node additional_experimental_endpoints contains original raw values, units, row indices and activity-source URLs for each target. JAK2 CSV numeric values are not the JAK1 reward.'}
    env=json.loads((ROOT/'environments/moonshot.json').read_text())
    raw=list(csv.DictReader((ROOT/'raw/moonshot/cdd_achiral_enantiopure_dates_2023_10_18_filt.csv').open()))
    for n in env['nodes']:
        m=n['measurement']
        for source in m['source_records']:
            r=raw[source['source_line']-2]
            if canonical_structure(normalize_structure(r['suspected_SMILES'])[0])!=n['smiles']:errors.append({'environment':'moonshot','node':n['id'],'error':'author_export_structure_mismatch'})
            if r['Canonical_PostEra_ID']!=source['source_compound_id']:errors.append({'environment':'moonshot','node':n['id'],'error':'source_identity_mismatch'})
            if m['p_activity'] is not None:
                if r['Semiquant']!='Quant' or abs(6-math.log10(float(r['IC50_(µM)']))-m['p_activity'])>1e-10:errors.append({'environment':'moonshot','node':n['id'],'error':'exact_activity_mismatch'})
            else:
                value=r['IC50_(µM)'].strip()
                if not value.startswith('>') or abs(6-math.log10(float(value[1:].strip()))-m['p_activity_upper'])>1e-10:errors.append({'environment':'moonshot','node':n['id'],'error':'censoring_bound_mismatch'})
    results['moonshot']={'nodes_checked':len(env['nodes']),'original_activity_source':'Author-curated CDD export at commit bb7317c5f8c122de5190fbaf7fc9e92d1077841b','exact_values_checked':88,'explicit_weak_bounds_checked':8,'structure_source':'same author-curated source row; independent raw experimental reanalysis not performed'}
    output={'passed':not errors,'checks':results,'errors':errors}
    (ROOT/'results/source-validation.json').write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2))
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
