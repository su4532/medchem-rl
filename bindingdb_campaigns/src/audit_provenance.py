"""Source/assay coverage and conservative provenance groups; no graph mutations.

Group by explicit source-document aliases and shared BindingDB reaction IDs.
Never group merely because two unrelated assays measured the same molecule.
"""
from __future__ import annotations
import argparse,collections,hashlib,json,re,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
QUAL_FIELDS=('structure_qualification','cross_source_structure_discrepancy','cross_source_discrepancy','unit_qualification','source_condition_qualification')
VERIFIED_FAMILY_FILES=('audits/patent/ire1/family-mapping.json','audits/patent/recovered/P2X7-family-mapping.json')

def save(p,x):
    if p.exists():
        raw=p.read_bytes();prior=json.loads(raw);stamp=int(prior.get('created_at_unix',p.stat().st_mtime) if isinstance(prior,dict) else p.stat().st_mtime)
        archive=p.parent/'snapshots'/(p.stem+'__'+str(stamp)+'__'+hashlib.sha256(raw).hexdigest()[:12]+'.json')
        if not archive.exists():archive.parent.mkdir(exist_ok=True);archive.write_bytes(raw)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def doc_key(v,kind=None):
    if not v:return None
    v=str(v).strip()
    if not v or v.lower() in ['unknown','none','null','nan']:return None
    if kind=='doi' or v.lower().startswith(('10.','https://doi.org/','http://doi.org/')):
        return 'doi:'+re.sub(r'^https?://(?:dx\.)?doi\.org/','',v.lower()).strip()
    if kind=='pmid' or v.isdigit():return 'pmid:'+v
    if kind=='patent' or re.match(r'^(US|WO|EP)\d',v,re.I):
        return 'patent:'+re.sub(r'([A-Z]\d?)$','',re.sub(r'[\s,/-]','',v.upper()))
    return None


def load_verified_families(root,relative_paths=VERIFIED_FAMILY_FILES):
    """Load reviewed memberships; every evidence entry owns only its own keys.

    Family unions are conservative train/eval split constraints. They never merge
    assay pools, compare chemical identity, or imply repeated results are equal.
    Ambiguous memberships fail instead of silently assigning the last family.
    """
    verified=[];patent_to_family={};seen_families=set()
    for rel in relative_paths:
        path=root/rel
        if not path.exists():raise FileNotFoundError('Required reviewed family evidence missing: '+str(path))
        raw=path.read_bytes();family=json.loads(raw);program=family.get('program_id')
        if not isinstance(program,str) or not program.strip():raise ValueError('Missing family program_id: '+str(rel))
        fkey='verified_family:'+program
        if fkey in seen_families:raise ValueError('Duplicate reviewed family key: '+fkey)
        pubs=set()
        for field in ['audited_publications','same_program_related_publications','bindingdb_patent_keys']:
            values=family.get(field,[])
            if not isinstance(values,list) or any(not isinstance(v,str) for v in values):raise ValueError('Invalid family publications: '+str(rel))
            pubs.update(values)
        keys={doc_key(pub,'patent') for pub in pubs}
        if len(keys)<2 or any(k is None or not re.fullmatch(r'patent:[A-Z]{2}\d+',k) for k in keys):
            raise ValueError('Expected at least two valid patent publication keys: '+str(rel))
        for key in keys:
            if key in patent_to_family:raise ValueError('Publication belongs to conflicting reviewed families: '+key)
        seen_families.add(fkey);patent_to_family.update({key:fkey for key in keys})
        verified.append({'key':fkey,'evidence_file':str(path.relative_to(root)),'evidence_sha256':hashlib.sha256(raw).hexdigest(),'publication_keys':sorted(keys),'limitation':family.get('limitations',[]),'relationship_scope':'Reviewed family membership constrains data splits only; separate source assays, structures, and measurements are retained.'})
    return verified,patent_to_family

def run():
    start=time.time();builder_text=(ROOT/'src/build_environments.py').read_text();builder_version=re.search(r"VERSION='([^']+)'",builder_text).group(1);files=sorted(list((ROOT/'data/pools').glob('*.json'))+list((ROOT/'data/curated_pools').glob('*.json')))
    verified_families,patent_to_family=load_verified_families(ROOT)
    # Refresh inventories from the same source reads; never rerun ingestion or rewrite input pools.
    curated_inventory=[];special_inventory=[]
    names=[];parent=[];rank=[];key_owner={};rxn_owner={};rxn_shared=set();rxn_pools=collections.defaultdict(set)
    poolkeys={};poolinfo={};errors=[];sourcecounts=collections.Counter();records=collections.Counter();originalcells=collections.Counter();derivedconstraints=collections.Counter();quarantinedcells=collections.Counter();qualification_cells=collections.Counter();qualification_by_field=collections.defaultdict(collections.Counter);unknown=[]
    validation_combos=collections.defaultdict(list)
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        i=find(i);j=find(j)
        if i==j:return
        if rank[i]<rank[j]:i,j=j,i
        parent[j]=i
        if rank[i]==rank[j]:rank[i]+=1
    for index,f in enumerate(files):
        try:p=json.loads(f.read_text())
        except Exception as e:errors.append({'file':str(f.relative_to(ROOT)),'error':repr(e)});continue
        pid=p['pool_id'];i=len(names);names.append(pid);parent.append(i);rank.append(0)
        m=p.get('metadata',{});coll=m.get('collection_id','');source=p.get('source','');sourcecounts[source]+=1;records[source]+=len(p['records'])
        originalcells[source]+=len({r.get('source_original_record_id',r['id']) for r in p['records']})
        derivedconstraints[source]+=sum(r.get('source_adjudication_action')=='replace_with_source_bounds' for r in p['records'])
        quarantinedcells[source]+=len({r.get('source_original_record_id',r['id']) for r in p['records'] if r.get('source_adjudication_action')=='quarantine'})
        missing_assay='missing_assay' in m.get('qualification','')
        qualification_cells[source]+=len({r.get('source_original_record_id',r['id']) for r in p['records'] if missing_assay or any(r.get(k) for k in QUAL_FIELDS)})
        for field in QUAL_FIELDS:
            qualification_by_field[source][field]+=len({r.get('source_original_record_id',r['id']) for r in p['records'] if r.get(field)})
        if missing_assay:qualification_by_field[source]['missing_assay']+=len({r.get('source_original_record_id',r['id']) for r in p['records']})
        keys=set()
        for field,kind in [('document',None),('article_doi','doi'),('pmid','pmid'),('patent','patent')]:
            k=doc_key(m.get(field),kind)
            if k:keys.add(k)
        k=doc_key(m.get('grouping',{}).get('publication'))
        if k:keys.add(k)
        # Official challenge subsets are views of a common source collection.
        if source=='D3R_CSAR' and coll!='CSAR_BindingDB_current':keys.add('d3r_collection:'+coll)
        # Mapping directly supported by the six corresponding CSAR source collections.
        current_alias={'5624':'CSAR_CDK2','5625':'CSAR_CDK2-CyclinA','5626':'Abbott_Chk1','5627':'Vertex_ERK2','5628':'CSAR_LpxC','5629':'Abbott_UroKinase'}
        akey=m.get('assay_key')
        if coll=='CSAR_BindingDB_current' and akey and akey.split('_')[0] in current_alias:
            keys.add('d3r_collection:'+current_alias[akey.split('_')[0]])
        for r in p['records']:
            raw=r.get('raw_fields',{})
            for field,kind in [('Article DOI','doi'),('PMID','pmid'),('Patent Number','patent')]:
                k=doc_key(raw.get(field),kind)
                if k:keys.add(k)
            rsid=r.get('bindingdb_reactant_set_id')
            if rsid:
                rsid=int(rsid) if str(rsid).isdigit() else str(rsid)
                prev=rxn_owner.setdefault(rsid,i)
                if prev!=i:
                    union(i,prev);rxn_shared.add(rsid);rxn_pools[rsid].update([names[prev],pid])
        if coll.startswith('validation_'):
            combo=json.dumps({'grouping':m.get('grouping'),'target':m.get('target'),'endpoint':m.get('endpoint')},sort_keys=True)
            validation_combos[combo].append(pid)
            if not m.get('assay_key'):unknown.append({'pool_id':pid,'rows':len(p['records']),'qualification':m.get('qualification')})
        keys.update(patent_to_family[k] for k in list(keys) if k in patent_to_family)
        for k in keys:
            prev=key_owner.setdefault(k,i);union(i,prev)
        poolkeys[pid]=sorted(keys);poolinfo[pid]={'path':str(f.relative_to(ROOT)),'source':source,'rows':len(p['records']),'input_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'collection_id':coll}
        inventory_counts={'rows':len(p['records']),'original_cells':len({r.get('source_original_record_id',r['id']) for r in p['records']}),'derived_constraint_rows':sum(r.get('source_adjudication_action')=='replace_with_source_bounds' for r in p['records']),'input_sha256':poolinfo[pid]['input_sha256']}
        if f.parent.name=='curated_pools':
            curated_inventory.append({'pool_id':pid,'source':source,'document':m.get('document'),'assay_key':m.get('assay_key'),'target':m.get('target'),'endpoint':m.get('endpoint'),**inventory_counts,'distinct_source_ids':len({r.get('source_compound_id',r['id']) for r in p['records']}),'input':str(f.relative_to(ROOT))})
        else:
            special_inventory.append({'pool_id':pid,'path':str(f.relative_to(ROOT)),'collection_id':coll,'target':m.get('target'),'assay':m.get('assay'),'endpoint':m.get('endpoint'),**inventory_counts,'exact_rows':sum(bool(r.get('exact')) for r in p['records']),'valid_positive_rows':sum(r.get('value') is not None and r['value']>0 for r in p['records']),'unique_source_ids':len({r.get('source_compound_id',r['id']) for r in p['records']}),'affinity_pool':True})
        if index%5000==0:print('provenance_scan',index,'of',len(files),flush=True)
    for f in sorted((ROOT/'data/supplemental_pools').glob('*.json')):
        raw=f.read_bytes();p=json.loads(raw);m=p.get('metadata',{});rows=p['records']
        special_inventory.append({'pool_id':p['pool_id'],'path':str(f.relative_to(ROOT)),'collection_id':m.get('collection_id'),'target':m.get('target'),'assay':m.get('assay'),'endpoint':m.get('endpoint'),'rows':len(rows),'original_cells':len({r.get('source_original_record_id',r['id']) for r in rows}),'derived_constraint_rows':sum(r.get('source_adjudication_action')=='replace_with_source_bounds' for r in rows),'input_sha256':hashlib.sha256(raw).hexdigest(),'exact_rows':sum(bool(r.get('exact')) for r in rows),'valid_positive_rows':sum(r.get('value') is not None and r['value']>0 for r in rows),'unique_source_ids':len({r.get('source_compound_id',r['id']) for r in rows}),'affinity_pool':False})
    save(ROOT/'reports/curated_pool_inventory.json',sorted(curated_inventory,key=lambda x:x['pool_id']))
    save(ROOT/'reports/source_inventory_pools.json',sorted(special_inventory,key=lambda x:x['pool_id']))
    save(ROOT/'reports/current_source_inventory_summary.json',{'created_at_unix':time.time(),'curated_pools':len(curated_inventory),'special_affinity_pools':sum(x['affinity_pool'] for x in special_inventory),'special_supplemental_pools':sum(not x['affinity_pool'] for x in special_inventory),'curated_normalized_rows':sum(x['rows'] for x in curated_inventory),'curated_original_cell_occurrences':sum(x['original_cells'] for x in curated_inventory),'special_normalized_rows':sum(x['rows'] for x in special_inventory),'special_original_cell_occurrences':sum(x['original_cells'] for x in special_inventory),'note':'Current inventories were regenerated from source JSONs in the provenance pass. Original raw-ingestion summaries remain historical acquisition evidence. Original cells collapse derived source constraints within each pool; overlapping source views remain occurrences.'})
    components=collections.defaultdict(list)
    for i,name in enumerate(names):components[find(i)].append(name)
    mapping={};groups=[]
    for members in components.values():
        keys=sorted(set(k for p in members for k in poolkeys[p]));gid='prov_'+hashlib.sha256(json.dumps(keys or sorted(members)).encode()).hexdigest()[:20]
        for p in members:mapping[p]=gid
        groups.append({'group_id':gid,'pool_ids':sorted(members),'source_document_keys':keys,'pool_count':len(members),'source_types':sorted({poolinfo[p]['source'] for p in members}),'related_patent_family_status':'verified_relations_applied_not_exhaustive' if any(k.startswith('verified_family:') for k in keys) else 'not_resolved' if any(k.startswith('patent:') for k in keys) else 'not_applicable'})
    sharedcombos=[{'grouping':json.loads(k),'pool_ids':v,'count':len(v)} for k,v in validation_combos.items() if len(v)>1]
    result={'created_at_unix':time.time(),'definition':'Connected components of pools sharing explicit document identifiers (DOI/PMID/patent/official D3R collection) or BindingDB reaction IDs. Shared molecule identity alone never creates an edge. Source groups are conservative split units, not counts of independent campaigns.','pool_id_to_group':mapping,'groups':groups,'summary':{'pool_files_seen':len(files),'pool_files_parsed':len(names),'source_pool_counts':sourcecounts,'source_record_occurrences':records,'provenance_groups':len(groups),'multi_pool_groups':sum(len(g['pool_ids'])>1 for g in groups),'cross_pool_shared_reaction_ids':len(rxn_shared),'validation_repeated_source_assay_endpoint_groups':len(sharedcombos),'validation_pools_in_repeated_source_assay_groups':sum(len(x['pool_ids']) for x in sharedcombos),'validation_missing_assay_pools':len(unknown),'validation_missing_assay_rows':sum(x['rows'] for x in unknown),'seconds':time.time()-start},'limitations':['Patents with different publication numbers are not joined as a family unless linked by exact shared reaction IDs; family leakage remains unresolved.','Grouping a source paper across its assays is conservative for data splitting and does not assert all compounds form one medicinal chemistry campaign.','Unverified similar structures and duplicated text are not used to assert same experiments.'],'errors':errors}
    result['verified_patent_family_evidence']=verified_families
    result['summary'].update(source_original_cell_occurrences=dict(originalcells),source_derived_constraint_occurrences=dict(derivedconstraints),source_bin_quarantined_original_cell_occurrences=dict(quarantinedcells),source_constraint_expansion_rows={s:records[s]-originalcells[s] for s in records},source_count_units='source_record_occurrences counts current normalized derivative rows; source_original_cell_occurrences collapses source-adjudicated bounds back to their original cell IDs within each pool. source_bin_quarantined_original_cell_occurrences counts only unresolved bin-adjudication cells; other source holds are reported in builder dispositions. Overlapping pools remain repeated occurrences, not independent experiments.')
    result['limitations'][0]='Patents with different publication numbers are joined only through shared reaction IDs or explicit audited family relations listed in verified_patent_family_evidence. Other family leakage remains unresolved.'
    result['summary']['verified_family_groups']=sum(g['related_patent_family_status']=='verified_relations_applied_not_exhaustive' for g in groups)
    result['summary'].update(source_qualification_held_original_cell_occurrences=dict(qualification_cells),source_qualification_original_cell_occurrences_by_field={s:dict(v) for s,v in qualification_by_field.items()},qualification_count_scope='Counts all current input source-qualification and missing-assay holds, whether or not their build has completed. Deduplicated across derived constraints within each pool; overlapping pools remain occurrences. Field-specific counts can overlap and must not be added.')
    save(ROOT/'reports/provenance_groups.json',result)
    save(ROOT/'reports/provenance_overlap_details.json',{'validation_same_source_assay_endpoint':sharedcombos,'shared_bindingdb_reaction_ids':{str(k):sorted(v) for k,v in rxn_pools.items()},'missing_assay_pools':unknown})
    # Snapshot exact source-to-environment accounting for completed, current-input builds.
    represented=collections.Counter();represented_original=collections.Counter();processed=collections.Counter();disposition=collections.Counter();disposition_original=collections.Counter();unaccounted=[];stale=[];missingbuild=[];ineligible_represented=[];environment_ids=set()
    for pid,info in poolinfo.items():
        rp=ROOT/'reports/pool_builds'/(pid+'.json')
        if not rp.exists():missingbuild.append(pid);continue
        try:b=json.loads(rp.read_text())
        except (OSError,json.JSONDecodeError):stale.append(pid);continue
        if b.get('input_sha256')!=info['input_sha256'] or b.get('status')!='complete' or b.get('builder_version')!=builder_version or any(not (ROOT/e['file']).exists() for e in b.get('environments',[])):stale.append(pid);continue
        try:sourcebytes=(ROOT/info['path']).read_bytes();source=json.loads(sourcebytes)
        except (OSError,json.JSONDecodeError):stale.append(pid);continue
        if hashlib.sha256(sourcebytes).hexdigest()!=info['input_sha256']:stale.append(pid);continue
        allids={r['id'] for r in source['records']};original_by_id={r['id']:r.get('source_original_record_id',r['id']) for r in source['records']};seen=set();covered=set();local_envs=set();local_bad=[];raced=False
        for e in b.get('environments',[]):
            ep=ROOT/e['file']
            try:env=json.loads(ep.read_text())
            except (OSError,json.JSONDecodeError):raced=True;break
            local_envs.add(env['environment_id'])
            for n in env['nodes']:
                for r in n['measurement']['source_records']:
                    covered.add(r['id'])
                    if 'provisional_missing_assay' in source.get('metadata',{}).get('qualification',''):local_bad.append({'pool_id':pid,'environment_id':env['environment_id'],'record_id':r['id']})
        if raced:stale.append(pid);continue
        processed[info['source']]+=1;environment_ids.update(local_envs);ineligible_represented.extend(local_bad)
        seen.update(covered);represented[info['source']]+=len(covered)
        represented_original[info['source']]+=len({original_by_id[r] for r in covered if r in original_by_id})
        local_disposition_original=collections.defaultdict(set)
        for kind in ['exclusions','structure_exclusions','unrepresented_normalized_nodes']:
            for x in b.get(kind,[]):
                ids=x.get('source_ids',[])
                if x.get('source_id'):ids=ids+[x['source_id']]
                seen.update(ids);disposition[x.get('reason',kind)]+=len(ids)
                local_disposition_original[x.get('reason',kind)].update(original_by_id[r] for r in ids if r in original_by_id)
        disposition_original.update({reason:len(ids) for reason,ids in local_disposition_original.items()})
        if allids-seen:unaccounted.append({'pool_id':pid,'count':len(allids-seen),'source_ids':sorted(allids-seen)})
    cov={'created_at_unix':time.time(),'state':'snapshot; build may still be running','required_builder_version':builder_version,'source_pool_counts':sourcecounts,'completed_matching_input_pool_builds':processed,'pools_missing_build':len(missingbuild),'pools_stale_or_incomplete_build':len(stale),'current_environment_count':len(environment_ids),'represented_source_record_occurrences':represented,'explicit_disposition_counts':disposition,'unaccounted_source_records_in_completed_builds':unaccounted,'missing_assay_records_represented':ineligible_represented,'missing_pool_ids':missingbuild,'stale_pool_ids':stale}
    cov.update(represented_original_source_cell_occurrences=dict(represented_original),explicit_disposition_original_cell_occurrences=dict(disposition_original),source_original_cell_occurrences=dict(originalcells),source_derived_constraint_occurrences=dict(derivedconstraints),source_constraint_expansion_rows={s:records[s]-originalcells[s] for s in records},count_units='Record counts describe current derivative records. Original-cell counts collapse interval constraints by source_original_record_id within each pool; source pools overlap. Explicit disposition original-cell counts deduplicate within each reason; one original cell can appear under multiple reasons.')
    cov['source_qualification_held_original_cell_occurrences']=dict(qualification_cells)
    save(ROOT/'reports/source_environment_coverage.json',cov)
    print(json.dumps(result['summary'],indent=2));print('coverage',json.dumps({k:v for k,v in cov.items() if k not in ['unaccounted_source_records_in_completed_builds','missing_assay_records_represented','missing_pool_ids','stale_pool_ids']}))
if __name__=='__main__':run()
