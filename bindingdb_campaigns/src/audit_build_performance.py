"""Read-only live build timing/duplicate-structure census; estimates are censored."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,re,time,statistics
ROOT=Path(__file__).resolve().parents[1]
BINS=[(1,'1'),(10,'2-10'),(30,'11-30'),(100,'31-100'),(300,'101-300'),(1000,'301-1000'),(10000000,'1001+')]
def quant(vals,q):
 vals=sorted(vals);return vals[round((len(vals)-1)*q)] if vals else None
def run():
 start=time.time();files=sorted(list((ROOT/'data/pools').glob('*.json'))+list((ROOT/'data/curated_pools').glob('*.json')));version=re.search(r"VERSION='([^']+)'",(ROOT/'src/build_environments.py').read_text()).group(1)
 stats=defaultdict(lambda:{'pools':0,'rows':0,'completed':0,'seconds':[],'max_rows':0,'pending':[]});exact=Counter();by_source=defaultdict(Counter);singletons=Counter();sizes=[];graphsets=Counter();graphset_sizes={};graphset_members=defaultdict(list);timings=[]
 for f in files:
  raw=f.read_bytes();p=json.loads(raw);src=p['source'];n=len(p['records']);b=next(label for upper,label in BINS if n<=upper);key=(src,b);st=stats[key];st['pools']+=1;st['rows']+=n;st['max_rows']=max(st['max_rows'],n);sizes.append((n,p['pool_id']))
  rpath=ROOT/'reports/pool_builds'/(p['pool_id']+'.json')
  complete=False
  if rpath.exists():
   try:r=json.loads(rpath.read_text())
   except: r={}
   if r.get('status')=='complete' and r.get('builder_version')==version and r.get('input_sha256')==hashlib.sha256(raw).hexdigest():
    complete=True;sec=r.get('seconds',0);st['completed']+=1;st['seconds'].append(sec);timings.append((sec,p['pool_id'],n))
  if not complete:st['pending'].append(p['pool_id'])
  groups=defaultdict(set)
  for r in p['records']:
   if 'missing_assay' in p.get('metadata',{}).get('qualification','') or any(r.get(k) for k in ['structure_qualification','cross_source_structure_discrepancy','cross_source_discrepancy','unit_qualification','source_condition_qualification']):continue
   series=str(r.get('chemical_series')) if r.get('chemical_series') is not None and str(r.get('chemical_series')).strip() else 'unspecified'
   if r['smiles']:groups[series].add(r['smiles'])
  for gs in groups.values():
   if len(gs)==1:singletons[src]+=1
   # Exact input strings give a conservative cache-reuse census: normalization
   # can merge additional variants. Invalid strings are not excluded here.
   exact.update(gs);by_source[src].update(gs);gkey=hashlib.sha256(json.dumps(sorted(gs)).encode()).hexdigest();graphsets[gkey]+=1;graphset_sizes[gkey]=len(gs);graphset_members[gkey].append(p['pool_id'])
 tables=[]
 for (src,b),st in stats.items():
  vals=st.pop('seconds');pending=st.pop('pending');med=quant(vals,.5);p90=quant(vals,.9)
  tables.append({'source':src,'row_bin':b,**st,'pending':len(pending),'completion_fraction':st['completed']/st['pools'],'completed_seconds_sum':sum(vals),'seconds_median':med,'seconds_p90':p90,'seconds_max':max(vals) if vals else None,'remaining_worker_seconds_at_median':None if med is None else len(pending)*med,'remaining_worker_seconds_at_p90':None if p90 is None else len(pending)*p90})
 result={'created_at_unix':time.time(),'builder_version':version,'pool_files':len(files),'seconds':time.time()-start,'timings_by_source_size':tables,'exact_string_fragment_cache_census':{'definition':'One occurrence per distinct raw nonempty SMILES per source chemical-series subgroup, after qualification skips, before normalization. Invalid SMILES still included. Raw-string duplicates are a proxy/lower bound on reuse among valid normalized molecules, not observed cache hit rate.','calls_without_cross_group_cache':sum(exact.values()),'distinct_smiles':len(exact),'repeated_calls':sum(exact.values())-len(exact),'repeat_fraction':1-len(exact)/sum(exact.values()),'by_source':{s:{'calls':sum(c.values()),'distinct_strings':len(c),'repeated_calls':sum(c.values())-len(c),'repeat_fraction':1-len(c)/sum(c.values())} for s,c in by_source.items()},'singleton_groups':dict(singletons),'exact_duplicate_structure_set_groups':sum(c-1 for c in graphsets.values()),'distinct_structure_sets':len(graphsets),'duplicate_structure_set_molecule_occurrences':sum((count-1)*graphset_sizes[key] for key,count in graphsets.items()),'repeated_structure_sets_by_size':{label:sum(count-1 for key,count in graphsets.items() if next(l for upper,l in BINS if graphset_sizes[key]<=upper)==label) for _,label in BINS},'largest_repeated_structure_sets':[{'molecules':graphset_sizes[key],'occurrences':count,'pool_ids':graphset_members[key]} for key,count in sorted(graphsets.items(),key=lambda x:((x[1]-1)*graphset_sizes[x[0]]),reverse=True) if count>1][:12]},'largest_pools':sorted(sizes,reverse=True)[:30],'slowest_completed_pools':sorted(timings,reverse=True)[:30],'caveats':['Active-build snapshot; completed timings are right-censored and may overrepresent fast/simple molecules.','Source-row count is only a rough work predictor; size, flexibility, core ambiguity, graph density, timeouts, and overlapping environments affect cost.','Do not extrapolate unsampled large-pool strata; no justified end-to-end ETA for them.','Sum of process wall-times divided by worker count is an idealized estimate; workers may compete for CPU and I/O.','A structural fragment cache preserves chemistry if keyed by canonical structure, RDKit version, all helper code/rules and arguments and if both rows and per-call counters are reproduced.']}
 out=ROOT/'reports/build_performance_snapshot.json'
 if out.exists():
  raw=out.read_bytes();old=json.loads(raw);snap=out.parent/'snapshots'/(out.stem+'__'+str(int(old['created_at_unix']))+'__'+hashlib.sha256(raw).hexdigest()[:12]+'.json');snap.parent.mkdir(exist_ok=True)
  if not snap.exists():snap.write_bytes(raw)
 out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
