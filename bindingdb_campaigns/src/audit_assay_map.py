"""Independently check raw reaction-to-assay and assay-description maps for collisions."""
import collections,csv,hashlib,io,json,re,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def scan():
    start=time.time();path=ROOT/'data/curated_raw/BindingDB_rsid_eaids_202610_tsv.zip';seen={};duplicates=0;conflicts={};malformed=[];multi=[];rows=0
    with zipfile.ZipFile(path) as z:
        member=z.namelist()[0]
        reader=csv.reader(io.TextIOWrapper(z.open(member)),delimiter='\t');header=next(reader)
        assert header==['REACTANT_SET_ID','ENTRYID_ASSAYID'],header
        for line,row in enumerate(reader,2):
            rows+=1
            if len(row)!=2 or not re.fullmatch(r'\d+',row[0]):malformed.append({'line':line,'row':row});continue
            rsid,key=row
            if not re.fullmatch(r'\d+_\d+',key):multi.append({'line':line,'rsid':rsid,'value':key})
            if rsid in seen:
                duplicates+=1
                if seen[rsid]!=key:conflicts.setdefault(rsid,set()).update([seen[rsid],key])
            else:seen[rsid]=key
    ap=ROOT/'data/curated_raw/BindingDB_Assays_202610_tsv.zip';assays={};adup=0;aconf={};arows=0;amalf=[]
    with zipfile.ZipFile(ap) as z:
        for line,row in enumerate(csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0])),delimiter='\t'),2):
            arows+=1
            if None in row or not row.get('ENTRYID') or not row.get('ASSAYID'):amalf.append({'line':line,'row':row});continue
            key=row['ENTRYID']+'_'+row['ASSAYID'];value=(row['ASSAY_NAME'],row['DESCRIPTION'])
            if key in assays:
                adup+=1
                if assays[key]!=value:aconf.setdefault(key,set()).update([assays[key],value])
            else:assays[key]=value
    absent=collections.Counter(key for key in seen.values() if key not in assays)
    out={'created_at_unix':time.time(),'seconds':time.time()-start,'reaction_map':{'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'member':member,'rows':rows,'unique_rsids':len(seen),'duplicate_rows':duplicates,'conflicting_duplicate_rsids':{k:sorted(v) for k,v in conflicts.items()},'malformed_rows':malformed,'non_single_assay_values':multi,'referenced_assay_keys_missing_description_count':len(absent),'rsids_with_missing_assay_description':sum(absent.values()),'missing_assay_keys':dict(absent)},'assay_descriptions':{'path':str(ap.relative_to(ROOT)),'sha256':hashlib.sha256(ap.read_bytes()).hexdigest(),'rows':arows,'unique_keys':len(assays),'duplicate_rows':adup,'conflicting_duplicate_keys':{k:sorted(v) for k,v in aconf.items()},'malformed_rows':amalf},'conclusion':'one_to_one_verified' if not(conflicts or multi or malformed or aconf or amalf) else 'requires_review'}
    dest=ROOT/'reports/assay_mapping_integrity.json';dest.write_text(json.dumps(out,indent=2));print(json.dumps({**out,'reaction_map':{k:v for k,v in out['reaction_map'].items() if k!='missing_assay_keys'}},indent=2))
if __name__=='__main__':scan()
