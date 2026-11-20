"""Separate source-report fidelity and scaffold informativeness from graph validity."""
import collections,hashlib,json,statistics
from decimal import Decimal
from pathlib import Path
from rdkit import Chem

PIM_EVIDENCE='audits/patent/reward_checks/PIM-record-dispositions.json'
CDK9_EVIDENCE='audits/patent/reward_checks/CDK9-record-dispositions.json'
RECOVERED='audits/patent/recovered/'
P2X3_DRAWING_RECEIPTS={
 'P2X3-largest-original-drawing-spotcheck.json':'729b7d4c6d25bad7debb4c67c2c468f968e50f5eb5019ce33754813632d0a9ea',
 'P2X3-largest-root-visual-review.json':'b4b3af7793fc3ecbd1af7b3bc2993d451b52d6777efb3b24edc9b2bac019cf2d'}
P2X3_POOL='bindingdb_patents_fb6c779faeae575e'
P2X3_ENV=P2X3_POOL+'__66ef2c54bec5'

def _p2x3_require(condition,message):
 if not condition:raise ValueError('P2X3 drawing qualification: '+message)

def _p2x3_merge_checks(audit,rows,retained,spot,review,pool,env):
 """Bind targeted manual checks to exact source rows/nodes; perform no new chemistry."""
 check=_p2x3_require
 check(spot['status']=='PASS_WITH_SCOPE_LIMITATIONS' and spot['full_original_drawing_identity_audit'] is False,'unsupported drawing-review scope')
 check(spot['source_pool_id']==pool['pool_id']==P2X3_POOL and spot['environment_id']==env['environment_id']==P2X3_ENV,'pool/environment identity mismatch')
 check(spot['assay_key']==pool['metadata']['assay_key']=='398_1' and pool['metadata']['document']=='US9718790'
       and pool['metadata']['endpoint']=='IC50 (nM)','source document or assay mismatch')
 check(env['metadata']['source_pool_id']==P2X3_POOL and env['metadata']['source_metadata']==pool['metadata'],'environment source metadata mismatch')
 check(spot['environment_nodes']==len(env['nodes']) and spot['environment_edges']==len(env['edges']),'reviewed environment size mismatch')
 check(review['schema']=='bounded-root-original-patent-visual-review-v1','unsupported root receipt')
 check(all(spot['provenance_checks'][key] is True for key in ['report_input_hash_matches_current','current_environment_listed_in_report',
       'current_embedded_selected_rows_equal_source_input','selected_aliases_each_have_one_human_source_cell','pins_stable_across_report_creation']), 'drawing provenance check did not pass')
 source={r['id']:r for r in pool['records']};nodes={n['id']:n for n in env['nodes']}
 observations={str(r['rsid']):r for r in review['observations']}
 check(len(source)==len(pool['records']) and len(nodes)==len(env['nodes']),'duplicate source/node identity')
 check(len(observations)==len(review['observations'])==len(spot['records'])==spot['distinct_original_drawings_checked_in_this_environment']==3,'drawing receipt duplicate/count mismatch')
 checks=[dict(r) for r in audit['structure_spot_checks']];earlier={r['rsid'] for r in checks}
 check(len(checks)==len(earlier)==3 and {r['alias'] for r in checks}==set(spot['earlier_original_drawing_checks']['aliases']),'earlier drawing checks mismatch')
 check(spot['earlier_original_drawing_checks']['in_current_largest_environment'] is False and
       spot['earlier_original_drawing_checks']['included_in_current_three_count'] is False,'earlier/new count scopes overlap')
 env_rsids={str(r['bindingdb_reactant_set_id']) for n in env['nodes'] for r in n['measurement']['source_records']}
 check(not earlier&env_rsids,'earlier checks unexpectedly lie in reviewed component')
 expected_records={};new_ids=set()
 for row in spot['records']:
  rsid=str(row['rsid']);alias=row['source_alias'];record=row['current_source_record'];node=nodes.get(row['node_id']);obs=observations.get(rsid)
  check(rsid not in earlier|new_ids and rsid in retained and rsid in rows,'duplicate, held or unmapped reviewed RSID');new_ids.add(rsid)
  check(obs is not None and node is not None,'missing root observation or graph node')
  check(source.get(row['source_record_id'])==record and record['id']==row['source_record_id'] and
        record['bindingdb_reactant_set_id']==rsid and record['source_compound_id']==row['source_compound_id'],'source record identity mismatch')
  check(record in node['measurement']['source_records'] and node['smiles']==record['smiles']==row['current_smiles'],'node/RSID/structure association mismatch')
  check(record['endpoint']=='IC50 (nM)' and record['unit']=='nM' and record['relation']=='=' and record['exact'] is True,'reviewed measurement identity mismatch')
  check(rows[rsid]['assay_key']=='398_1' and rows[rsid]['aliases']==[alias] and rows[rsid]['smiles']==record['smiles']
        and 'BDBM'+rows[rsid]['monomer']==row['source_compound_id'],'reconciliation identity mismatch')
  check(rows[rsid]['source_candidates']==[row['source_cell']] and row['source_cell']['source_alias']==alias
        and row['source_cell']['assay_key']=='398_1' and row['source_cell']['unit']=='uM','source cell identity mismatch')
  check(all(obs[key]==row[key] for key in ['source_compound_id','source_alias','rsid','node_id','current_smiles']),'root and original-drawing receipts disagree')
  check(Decimal(row['source_cell']['source_value'])*1000==Decimal(str(record['value']))==Decimal(str(obs['current_value_nM']))
        and obs['original_table_value_uM']==row['source_cell']['source_value'],'source value/unit mismatch')
  check(row['embedded_record_equals_current_input'] is True and row['selected_row_held'] is False and
        row['manual_original_drawing_discrepancy_found'] is False and row['provided_inchikey_used_as_stereo_evidence'] is False,'drawing identity/scope check failed')
  expected_records[rsid]=dict(record)
  checks.append({'alias':alias,'rsid':rsid,'source_compound_id':row['source_compound_id'],'node_id':row['node_id'],
    'reviewed_environment_id':P2X3_ENV,'current_value_nM':record['value'],'original_table_value_uM':row['source_cell']['source_value'],
    'evidence_files':[RECOVERED+p for p in P2X3_DRAWING_RECEIPTS],
    'scope':'Targeted original drawing and human IC50 cell checked against this retained source record; no visible mismatch found. No experimental stereoisomeric purity or independently characterized imino E/Z assignment established.'})
 check(new_ids==set(observations) and len(checks)==6,'drawing-check union does not contain six distinct source identities')
 check(len({r['alias'] for r in checks})==len({rows[r['rsid']]['monomer'] for r in checks})==6,'drawing-check aliases/compounds are not distinct')
 for row in checks:
  check(row['rsid'] in retained and rows[row['rsid']]['aliases']==[row['alias']],'earlier drawing identity not retained/reconciled')
 return checks,expected_records

def _p2x3_drawing_extension(root,read,audit,rows,retained,inputs):
 """Read only the selected pool/environment and exact reviewed receipts, not raw archives."""
 spot=read('P2X3-largest-original-drawing-spotcheck.json',P2X3_DRAWING_RECEIPTS['P2X3-largest-original-drawing-spotcheck.json'])
 review=read('P2X3-largest-root-visual-review.json',P2X3_DRAWING_RECEIPTS['P2X3-largest-root-visual-review.json'])
 pins={p['path']:p['sha256'] for p in spot['evidence_pins']}
 _p2x3_require(len(pins)==len(spot['evidence_pins']),'duplicate evidence path')
 for path,digest in review['evidence_sha256'].items():
  _p2x3_require(pins.get(path)==digest,'root/original evidence pin mismatch: '+path)
 def pinned_json(rel):
  _p2x3_require(rel in pins,'required evidence pin absent: '+rel)
  raw=(root/rel).read_bytes()
  _p2x3_require(hashlib.sha256(raw).hexdigest()==pins[rel],'current evidence hash mismatch: '+rel)
  return json.loads(raw)
 pool_rel='data/curated_pools/'+P2X3_POOL+'.json';env_rel='environments/'+P2X3_ENV+'.json'
 _p2x3_require(pins.get(pool_rel)==inputs.get(P2X3_POOL),'source application and drawing receipts disagree')
 _p2x3_require(pinned_json(RECOVERED+'P2X3-record-dispositions.json')==audit,'disposition evidence mismatch')
 reconciliation=pinned_json(RECOVERED+'US9718790-reconciliation.json')
 _p2x3_require({r['rsid']:r for r in reconciliation['records'] if r['assay_key']=='398_1'}==rows,'reconciliation evidence mismatch')
 report=pinned_json('reports/pool_builds/'+P2X3_POOL+'.json')
 _p2x3_require(report['input_sha256']==pins[pool_rel] and report['status']=='complete' and
               any(r['environment_id']==P2X3_ENV and r['file']==env_rel for r in report['environments']),'reviewed build/source lineage mismatch')
 return _p2x3_merge_checks(audit,rows,retained,spot,review,pinned_json(pool_rel),pinned_json(env_rel))

def load_repaired_source_validation(root):
 """Normalize reviewed P2X disposition artifacts without changing their source claims."""
 documents={};files=[];loaded={};hashes={}
 def read(name,expected=None):
  rel=RECOVERED+name
  if rel not in loaded:
   raw=(root/rel).read_bytes();loaded[rel]=json.loads(raw);hashes[rel]=hashlib.sha256(raw).hexdigest();files.append({'file':rel,'sha256':hashes[rel]})
  if expected is not None and hashes[rel]!=expected:raise ValueError('P2X3 drawing receipt hash mismatch: '+rel)
  return loaded[rel]
 if not (root/(RECOVERED+'P2X3-record-dispositions.json')).exists() and not (root/(RECOVERED+'P2X7-recommended-corrections.json')).exists():return documents,files
 verification=read('production-source-repairs-independent-verification.json')
 if verification.get('verdict')!='PASS' or not verification.get('checks') or not all(v is True for v in verification['checks'].values()):raise ValueError('Repaired source application evidence did not pass')
 inputs={Path(p).stem:h for p,h in verification['current_input_sha256'].items()}
 if (root/(RECOVERED+'P2X3-record-dispositions.json')).exists():
  audit=read('P2X3-record-dispositions.json');reconciliation=read('US9718790-reconciliation.json');retained=set(audit['retained_rsids']);held={r['rsid']:r for r in audit['holds']}
  rows={r['rsid']:r for r in reconciliation['records'] if r['assay_key']=='398_1'}
  if len(retained)!=audit['retained_unique_numeric_or_bound_matches'] or retained&held.keys() or set(rows)!=retained|held.keys():raise ValueError('P2X3 source disposition identities do not reconcile')
  records=[]
  for rsid in sorted(retained|held.keys()):
   records.append({'rsid':rsid,'action':'quarantine' if rsid in held else 'retain_source_numeric_or_bound','source_aliases':rows[rsid].get('aliases',[])})
  drawing_checks,drawing_records=_p2x3_drawing_extension(root,read,audit,rows,retained,inputs)
  documents['US9718790']={'patent':'US9718790','assay_key':'398_1','_source_kind':'p2x3','records':records,'verified_inputs':inputs,
   '_evidence_files':[RECOVERED+p for p in ['P2X3-record-dispositions.json','US9718790-reconciliation.json','production-source-repairs-independent-verification.json',*P2X3_DRAWING_RECEIPTS]],
   'audit_source_totals':{k:audit[k] for k in ['source_table_cell_count','export_row_count','retained_unique_numeric_or_bound_matches','retained_exact','retained_bounds']},
   'original_structure_spot_checks':drawing_checks,'_drawing_source_records':drawing_records,
   'drawing_review_summary':{'source_assay_original_structure_spot_check_count':6,'earlier_checks_outside_reviewed_largest_environment':3,'additional_checks_in_reviewed_largest_environment':3},
   'drawing_review_scope':'Six distinct retained original patent structures were visually spot checked: three earlier checks outside the reviewed 1608-node component and three additional checks inside it. These targeted checks do not estimate library-wide accuracy, establish experimental stereoisomeric purity or independently characterized imino E/Z assignment, or constitute an exhaustive drawing identity audit.',
   'qualification':audit['qualification']+' Sixteen unresolved source identities remain held; scope is human IC50 assay398_1 only, not the rat assays.',
   'experimental_context':{'target':'human P2X3','endpoint':'IC50','source_unit':'uM','normalized_unit':'nM'},
   'display_label':'Human-assay numeric values/bounds, aliases and units reconciled; six distinct original structures spot checked across the source assay'}
 if (root/(RECOVERED+'P2X7-recommended-corrections.json')).exists():
  corrections=read('P2X7-recommended-corrections.json');holds=read('P2X7-recommended-holds.json');visual=read('P2X7-rebuilt-visual-source-spotcheck.json');read('P2X7-assay-method-evidence.json')
  if visual.get('verdict')!='PASS_WITH_SCOPE_LIMITATIONS':raise ValueError('P2X7 bounded visual/source-cell evidence did not pass')
  for patent,assay in [('US10774051','9358_1'),('US11124486','10156_1')]:
   records=[]
   for row in corrections['corrections']+holds['holds']:
    if row['patent']!=patent or row['assay_key']!=assay:continue
    if row['action'] not in {'retain_verified_numeric','replace_with_source_bounds','quarantine'}:raise ValueError('Unknown P2X7 disposition')
    records.append({'rsid':row['rsid'],'action':row['action'],'source_aliases':[row['source_alias']] if row.get('source_alias') else row.get('source_evidence',{}).get('source_alias_candidates',[])})
   if len(records)!=len({r['rsid'] for r in records}) or len(records)!=1232:raise ValueError('P2X7 source disposition identities do not reconcile')
   counts=dict(collections.Counter(r['action'] for r in records))
   documents[patent]={'patent':patent,'assay_key':assay,'_source_kind':'p2x7','records':records,'verified_inputs':inputs,
    '_evidence_files':[RECOVERED+p for p in ['P2X7-recommended-corrections.json','P2X7-recommended-holds.json','production-source-repairs-independent-verification.json','P2X7-rebuilt-visual-source-spotcheck.json','P2X7-assay-method-evidence.json']],
    'audit_source_totals':{'original_source_cells':len(records),'disposition_counts':counts},
    'original_structure_spot_checks':[],
    'drawing_review_scope':'The rebuilt review covers six selected graph edges and twelve endpoint occurrences across the two assays plus original numeric/bin source cells. This is not a twelve-original-drawing identity audit or exhaustive source-structure validation.',
    'qualification':'Retained Table243 numeric values and aliases were reconciled; category cells use source intervals with strict boundaries. Unresolved records remain quarantined. Distinct patent assays and family split linkage are preserved; shared aliases do not prove identical structures or values. Interval-only compounds are not point rewards or negative outcomes. Original chronology is unknown.',
    'experimental_context':{'target':'human P2X7','endpoint':'IC50','source_unit':'nM','normalized_unit':'nM','assay_key':assay},
    'display_label':'Numeric table and source intervals reconciled; limited graph-image and source-cell review; original drawing identity not exhaustively checked'}
 return documents,files

def load_source_validation(root):
 documents={};files=[]
 for rel in [PIM_EVIDENCE,CDK9_EVIDENCE]:
  path=root/rel
  if not path.exists():continue
  raw=path.read_bytes();data=json.loads(raw);data['_evidence_file']=rel;documents[data['patent']]=data;files.append({'file':rel,'sha256':hashlib.sha256(raw).hexdigest()})
 repaired,repaired_files=load_repaired_source_validation(root);documents.update(repaired);files.extend(repaired_files)
 return documents,files

def source_validation(meta,group,embedded,evidence,pool_id=None,pool_sha256=None):
 base={'status':'no_original_source_audit_declared','numeric_alias_unit_audit':False,'full_original_drawing_identity_audit':False,'independent_experimental_replication':False,'source_gold':False}
 if not evidence:return base
 document=meta.get('document') or meta.get('patent') or meta.get('grouping',{}).get('publication')
 assay=meta.get('assay_key') or meta.get('grouping',{}).get('assay_key')
 evidence=evidence.get(document)
 if not evidence or assay!=evidence['assay_key']:return base
 embedded=list(embedded)
 rsids={str(r.get('bindingdb_reactant_set_id') or r.get('raw_fields',{}).get('BindingDB Reactant_set_id','')) for r in embedded}
 if evidence.get('_source_kind'):
  lookup={str(r['rsid']):r for r in evidence['records']};dispositions=collections.Counter(lookup[r]['action'] if r in lookup else 'unmapped' for r in rsids)
  current=bool(pool_id and pool_sha256 and evidence['verified_inputs'].get(pool_id)==pool_sha256)
  held=sorted(r for r in rsids if r in lookup and lookup[r]['action']=='quarantine');unknown=sorted(r for r in rsids if r not in lookup)
  original_checks=evidence['original_structure_spot_checks'];represented_spotchecks=[r for r in original_checks if r['rsid'] in rsids]
  if evidence['_source_kind']=='p2x3':
   if not current:represented_spotchecks=[]
   for r in embedded:
    rsid=str(r.get('bindingdb_reactant_set_id') or r.get('raw_fields',{}).get('BindingDB Reactant_set_id',''))
    if current and rsid in evidence.get('_drawing_source_records',{}):
     _p2x3_require(r==evidence['_drawing_source_records'][rsid],'represented reviewed source record differs from receipt')
  return {**base,'status':'source_reporting_reconciled_with_limited_structure_review' if current else 'source_application_evidence_input_hash_mismatch',
   'numeric_alias_unit_audit':current,'source_interval_audit':current,'source_application_input_hash_matched':current,
   'evidence_files':evidence['_evidence_files'],'patent':document,'assay_key':assay,'audit_source_totals':evidence['audit_source_totals'],
   'represented_unique_rsids':len(rsids),'represented_rsid_dispositions':dict(dispositions),'held_rsids_represented':held,
   'unmapped_rsids':unknown if current else sorted(rsids),'represented_original_structure_spot_checks':represented_spotchecks,
   'drawing_review_scope':evidence['drawing_review_scope'],**evidence.get('drawing_review_summary',{}),'experimental_context':evidence['experimental_context'],
   'display_label':evidence['display_label'] if current else 'Source application evidence does not match this input',
   'qualification':evidence['qualification']+' This is not source-gold data or independent experimental replication.'}
 lookup={str(r['rsid']):r for r in evidence['records']}
 dispositions=collections.Counter(lookup[r]['action'] if r in lookup else 'unmapped' for r in rsids)
 aliases={a for r in rsids if r in lookup for a in lookup[r].get('source_aliases',[])}
 checks=evidence.get('visual_source_checks',{});spot_aliases={a for pair in checks.get('chemistry_alias_pairs_drawings_examined',[]) for a in pair}
 if document=='US9260425':spot_aliases.update(['242','244'])
 counts=evidence['disposition_counts'];total=evidence.get('current_bindingdb_records',evidence.get('current_records'))
 qualification=f"Source numeric values, units, and aliases were reconciled across {total} current source rows: {counts.get('retain',0)} retained, {counts.get('retain_with_alias_ambiguity',0)} retained with numbered-alias ambiguity, {counts.get('quarantine',0)} held. "
 if counts.get('retain_with_alias_ambiguity'):qualification+='Retained alias-ambiguous records can match depicted chemistry while exact rsid-to-example identity remains unresolved. '
 qualification+='This is not a full structure-identity audit or experimental validation.'
 return {**base,'status':'numeric_alias_unit_audited_with_spot_checked_drawings','numeric_alias_unit_audit':True,
  'evidence_file':evidence['_evidence_file'],'patent':document,'assay_key':assay,
  'audit_source_totals':{k:evidence[k] for k in ['source_aliases','source_nonblank_cells','source_blank_cells','current_bindingdb_records','source_rows','source_biochemical_nonblank','source_biochemical_exact','source_biochemical_bounds','source_biochemical_ND','current_records','disposition_counts'] if k in evidence},
  'represented_unique_rsids':len(rsids),'represented_rsid_dispositions':dict(dispositions),
  'held_rsids_represented':sorted(r for r in rsids if r in lookup and lookup[r]['action']=='quarantine'),
  'unmapped_rsids':sorted(r for r in rsids if r not in lookup),
  'represented_retained_alias_ambiguous_rsids':sorted(r for r in rsids if r in lookup and lookup[r]['action']=='retain_with_alias_ambiguity'),
  'drawing_review_scope':evidence.get('source_quality_scope','Selected PDF pages and seven ambiguous alias pairs plus compounds242/244; the other source drawings have not all been independently checked.'),
  'represented_aliases_with_declared_drawing_spotcheck':sorted(aliases&spot_aliases,key=int),
  'experimental_context':evidence['experimental_context'],
  'qualification':qualification}

def core_confidence(env):
 """Describe the environment's fixed core, never its larger proposal or edge cores."""
 meta=env.get('metadata',{});audit=meta.get('series_audit',{});query=Chem.MolFromSmarts(audit.get('core_smarts',''))
 declared=audit.get('core_atoms');inferred=meta.get('source_series','unspecified')=='unspecified'
 counts=[n.get('heavy_atoms') for n in env['nodes']]
 valid_counts=all(isinstance(n,int) and n>0 for n in counts)
 query_count=query.GetNumAtoms() if query is not None else None
 # Audited cores use explicit heavy elements; an element-ambiguous query is not assigned an invented size.
 known_heavy=query is not None and all(a.GetAtomicNum()>1 for a in query.GetAtoms())
 heavy=query.GetNumHeavyAtoms() if known_heavy else None
 fractions=[heavy/n for n in counts] if heavy is not None and valid_counts else []
 phenyl=bool(query is not None and query_count==6 and query.GetNumBonds()==6 and all(a.GetAtomicNum()==6 and a.GetDegree()==2 for a in query.GetAtoms()) and all(b.GetBondType()==Chem.BondType.AROMATIC for b in query.GetBonds()))
 tiny=bool(inferred and heavy is not None and heavy<8)
 warnings=[]
 if tiny:warnings.append('Inferred fixed core has fewer than8 heavy atoms; connected edits alone provide weak evidence for a single medicinal chemistry series.')
 if inferred and phenyl:warnings.append('Inferred core is a generic six-carbon aromatic ring; shared phenyl membership alone does not establish a congeneric optimization series.')
 if heavy is None or not valid_counts:warnings.append('Heavy-atom coverage could not be computed from unambiguous core and molecule counts.')
 if declared is not None and query_count!=declared:warnings.append('Declared core atom count differs from the serialized SMARTS query count.')
 return {'core_atoms':declared,'core_query_atoms':query_count,'core_heavy_atoms':heavy,'minimum_core_fraction_of_molecule_heavy_atoms':min(fractions) if fractions else None,'median_core_fraction_of_molecule_heavy_atoms':statistics.median(fractions) if fractions else None,'maximum_core_fraction_of_molecule_heavy_atoms':max(fractions) if fractions else None,
  'inferred_core':inferred,'inferred_core_below_8_heavy_atoms':tiny,'generic_phenyl_core':phenyl,'warnings':warnings,
  'series_confidence':'source_series_label_present_requires_review' if not inferred else 'weak_inferred_core_requires_review' if tiny or phenyl else 'inferred_fixed_core_requires_review',
  'structural_validity_distinct_from_series_confidence':True,'used_to_exclude_from_sequential_view':False,
  'interpretation':'Core coverage is the fixed scaffold heavy-atom count divided by each molecule heavy-atom count. It is distinct from the two-thirds local unchanged-core rule on individual graph edges. These diagnostics do not establish historical order, campaign identity, or global medicinal chemistry coherence.'}
