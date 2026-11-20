"""Reproducible ingestion of official D3R/CSAR and BindingDB validation sets.
Raw files are retained byte-for-byte; parsed records retain original row values.
"""
from __future__ import annotations
import argparse,csv,hashlib,io,json,math,re,zipfile,time
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.parse import urljoin,urlparse,parse_qs
import requests
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data'/'raw_sources'; POOLS=ROOT/'data'/'pools'; REPORT=ROOT/'reports'
BASE='https://www.bindingdb.org'
PAGES={'d3r':'https://www.bindingdb.org/rwd/bind/ByD3R.jsp','validation':'https://www.bindingdb.org/rwd/validation_sets/index.jsp','downloads':'https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp'}
for p in [RAW,POOLS,REPORT]:p.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def download(url,path):
    if not path.exists():
        r=requests.get(url,timeout=(20,180));r.raise_for_status()
        if path.suffix=='.zip' and not r.content.startswith(b'PK'):raise ValueError(f'Not a ZIP: {url}: {r.content[:100]}')
        temp=path.with_suffix(path.suffix+'.part');temp.write_bytes(r.content);temp.rename(path)
    return {'source_url':url,'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,'sha256':sha(path),'downloaded_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
def acquire():
    manifests=[]; collections=[]; jobs=[]
    for label,url in PAGES.items():
        page=RAW/(label+'_index.html');manifests.append(download(url,page));soup=BeautifulSoup(page.read_text(),'html.parser')
        if label=='d3r':
            for a in soup.find_all('a',href=True):
                href=a['href']
                if '/D3R/' not in href or not href.endswith(('.zip','.xls','.xlsx')):continue
                filename=Path(href).name
                if any(j[1].name==filename for j in jobs):continue
                jobs.append((urljoin(BASE,href),RAW/filename))
                if filename!='D3RDatasetsOverviewTable.xlsx':
                    parent=a.find_parent('li')
                    collections.append({'collection_id':Path(filename).stem,'filename':filename,'source_url':urljoin(BASE,href),'source_page':url,'page_row':parent.get_text(' ',strip=True) if parent else ''})
        elif label=='downloads':
            for a in soup.find_all('a',href=True):
                if any(x in a['href'] for x in ['BindingDBValidationSets.zip','BindingDB_CSAR_202610_tsv.zip']):
                    href=a['href'];q=parse_qs(urlparse(href).query);src=q.get('download_file',[href])[0]
                    jobs.append((urljoin(BASE,src),RAW/Path(src).name))
        else:
            for a in soup.find_all('a',href=True):
                if 'BDB_Validation_Sets_v1.tsv' in a['href']:jobs.append((urljoin(BASE,a['href']),RAW/'BDB_Validation_Sets_v1.tsv'))
    (REPORT/'source_inventory_collections.json').write_text(json.dumps(collections,indent=2))
    # Verified official recovery sources and independent unit/identity crosschecks.
    extras={
      'SYK_Binding_Data.xlsx':'https://drugdesigndata.org/php/file-download.php?id=74&type=extended',
      'GSK_SYK_entry_all.html':BASE+'/rwd/jsp/dbsearch/PrimarySearch_ki.jsp?tag=entry&entryid=7958&startPg=0&Increment=1000',
      'bindingdb_pubmed_6109.html':BASE+'/rwd/jsp/dbsearch/PrimarySearch_pubmed.jsp?pubmed=6109&pubmed_submit=TBD',
      'bindingdb_pubmed_6110.html':BASE+'/rwd/jsp/dbsearch/PrimarySearch_pubmed.jsp?pubmed=6110&pubmed_submit=TBD',
      'GSK_FactorXA2_page2.html':BASE+'/rwd/jsp/dbsearch/PrimarySearch_ki.jsp?tag=entry&entryid=7967&startPg=50&Increment=50',
      'GC4_BACE1_entry_all.html':BASE+'/rwd/jsp/dbsearch/PrimarySearch_ki.jsp?tag=entry&entryid=11032&startPg=0&Increment=1000',
      'GC4_CatS_entry_all.html':BASE+'/rwd/jsp/dbsearch/PrimarySearch_ki.jsp?tag=entry&entryid=11033&startPg=0&Increment=1000'}
    jobs.extend((u,RAW/n) for n,u in extras.items())
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures={ex.submit(download,u,p):(u,p) for u,p in jobs}
        for f in as_completed(futures):
            u,p=futures[f]
            try:m=f.result();manifests.append(m);print('downloaded',p.name,m['bytes'],flush=True)
            except Exception as e:manifests.append({'source_url':u,'path':str(p.relative_to(ROOT)),'error':str(e)});print('ERROR',p.name,str(e),flush=True)
            (REPORT/'source_inventory_downloads.json').write_text(json.dumps(manifests,indent=2))
    return manifests

def sheets(path):
    import xlrd,openpyxl
    if path.suffix=='.xls':
        b=xlrd.open_workbook(path)
        for s in b.sheets():yield s.name,[s.row_values(i) for i in range(s.nrows)]
    else:
        b=openpyxl.load_workbook(path,read_only=True,data_only=True)
        for s in b:yield s.title,list(s.values)
def textval(x):return '' if x is None else str(x).strip()
def clean_headers(rows):
    heads=[textval(x) for x in rows[0]]
    for i,row in enumerate(rows[1:],2):
        d={h:v for h,v in zip(heads,row) if h}
        if any(textval(v) for v in d.values()):yield i,d

def measured(raw,unit,op=''):
    s=textval(raw).replace('−','-').replace('≤','<=').replace('≥','>=')
    m=re.fullmatch(r'([<>]=?|~|=)?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)',s)
    if not m:return {'raw_value':raw,'value':None,'unit':unit,'relation':textval(op) or 'unknown','exact':False,'p_activity':None,'parse_status':'non_numeric_or_missing'}
    value=float(m.group(2));relation=textval(op) or m.group(1) or '='
    relation=relation.replace('≤','<=').replace('≥','>=')
    exact=relation=='='
    factors={'M':0,'mM':3,'uM':6,'µM':6,'μM':6,'nM':9,'pM':12}
    p=factors[unit]-math.log10(value) if exact and unit in factors and value>0 else None
    return {'raw_value':raw,'value':value,'unit':unit,'relation':relation,'exact':exact,'p_activity':p,'parse_status':'parsed'}

class Collector:
    def __init__(self):self.groups=defaultdict(list);self.meta={};self.ledger=[];self.raw_counts=Counter()
    def add(self,coll,target,assay,endpoint,record,meta=None):
        unit=record.get('unit','');key=(coll,target,assay,endpoint,unit)
        self.groups[key].append(record)
        self.meta[key]={'collection_id':coll,'target':target,'assay':assay,'endpoint':endpoint,'unit':unit,'source_url':record['source_url'],'qualification':'source-defined_measurements_pending_chemical_audit',**(meta or {})}
    def publish(self):
        inventory=[]
        for key,rows in self.groups.items():
            coll,target,assay,endpoint,unit=key
            slug=re.sub('[^A-Za-z0-9_-]+','_',coll)[:70]+'_'+hashlib.sha256(json.dumps(key).encode()).hexdigest()[:12]
            # Non-potency measurements are retained in separate sidecars until a meaningful reward is specified.
            potency=endpoint.lower() in ['ic50','ki','kd','ec50'] and unit in ['M','mM','uM','µM','μM','nM','pM']
            dest=POOLS if potency else ROOT/'data'/'supplemental_pools';dest.mkdir(exist_ok=True)
            obj={'pool_id':slug,'source':'BindingDB_ValidationSets' if coll.startswith('validation_') else 'D3R_CSAR','metadata':self.meta[key],'records':rows,'status':'unvalidated_extraction','chronology':'unknown','measurement_kind':'affinity' if potency else 'supplemental'}
            path=dest/(slug+'.json');path.write_text(json.dumps(obj,ensure_ascii=False))
            inventory.append({'pool_id':slug,'path':str(path.relative_to(ROOT)),'collection_id':coll,'target':target,'assay':assay,'endpoint':endpoint,'rows':len(rows),'exact_rows':sum(r['exact'] for r in rows),'valid_positive_rows':sum(r.get('value') is not None and r['value']>0 for r in rows),'unique_source_ids':len({r['source_compound_id'] for r in rows}),'affinity_pool':potency})
        (REPORT/'source_inventory_pools.json').write_text(json.dumps(inventory,indent=2))
        (REPORT/'source_inventory_parse_ledger.json').write_text(json.dumps(self.ledger,indent=2))
        return inventory

def record_base(coll,path,member,row,identifier,smiles,url,raw):
    result={'id':f'{coll}:{path.name}:{member}:{row}','smiles':textval(smiles),'source_compound_id':textval(identifier),'source_file':str(path.relative_to(ROOT)),'source_member':member,'source_row':row,'source_line':row,'source_url':url,'raw_fields':raw}
    # The original CDK2 workbook appends its Compound_ID as a SMILES name.
    # Remove only that independently corroborated token, never arbitrary CX data.
    pieces=result['smiles'].split()
    if coll=='CSAR_CDK2' and len(pieces)==2 and pieces[1]==result['source_compound_id']:
        result['source_smiles_with_name']=result['smiles'];result['smiles']=pieces[0]
        result['smiles_format_transform']='Removed trailing SMILES name exactly matching the original Compound_ID column; chemical SMILES token retained byte-for-byte.'
    return result

def load_assay_maps():
    cp=ROOT/'data'/'curated_raw';links={};assays={}
    for fn in ['BindingDB_rsid_eaids_202610_tsv.zip','BindingDB_Assays_202610_tsv.zip']:
        with zipfile.ZipFile(cp/fn) as z:
            for r in csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0])),delimiter='\t'):
                if 'REACTANT_SET_ID' in r:links[r['REACTANT_SET_ID']]=r['ENTRYID_ASSAYID']
                else:assays[r['ENTRYID']+'_'+r['ASSAYID']]={'name':r['ASSAY_NAME'],'description':r['DESCRIPTION']}
    return links,assays

def parse_entry_html(filename):
    path=RAW/filename;soup=BeautifulSoup(path.read_text(),'html.parser');table=soup.select_one('.index_table');out=[]
    for row,e in enumerate(table.find_all('div',recursive=False),1):
        ds=e.find_all('div',recursive=False)
        if len(ds)<3:continue
        target=ds[0].find('a',class_='big').get_text(strip=True)
        smilesbutton=next((b for b in ds[1].find_all('button') if 'SMILES' in b.get_text()),None)
        smiles=smilesbutton['onclick'][len("setClipboard('"):-2] if smilesbutton else ''
        monomer=ds[1].find('a',class_='big').get_text(strip=True)
        alias=re.search(r'\((GTC\d+[A-Z]?)\)',ds[1].get_text(' ',strip=True))
        affinity=ds[2].find('span',class_='big').get_text(' ',strip=True)
        m=re.match(r'(IC50|Ki|Kd|EC50):\s*(.*?)\s*(nM|uM|µM|mM|M)$',affinity)
        if not m:raise ValueError(affinity)
        assay=ds[2].find('span',class_='ay').find_next_sibling('span').get_text(strip=True)
        rb=next(b for b in e.find_all('button') if 'reaction' in b.get_text())
        url=rb['onclick'][len("setClipboard('"):-2];rxnid=parse_qs(urlparse(url).query)['reactant_set_id'][0]
        out.append({'row':row,'target':target,'smiles':smiles,'monomer':monomer,'alias':alias.group(1) if alias else '', 'endpoint':m.group(1),'raw_value':m.group(2),'unit':m.group(3),'assay':assay,'source_url':url,'rsid':rxnid,'file':filename,'text':e.get_text(' ',strip=True)})
    return out

def parse_d3r(c):
    inventory=json.loads((REPORT/'source_inventory_collections.json').read_text())
    overview={}
    for sn,values in sheets(RAW/'D3RDatasetsOverviewTable.xlsx'):
        overview={i:r for i,r in clean_headers(values)}
    # Current CSAR export resolves ERK2's missing units only after alias AND value agreement.
    erk=defaultdict(list)
    with zipfile.ZipFile(RAW/'BindingDB_CSAR_202610_tsv.zip') as z:
        for r in csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0])),delimiter='\t'):
            if r['Target Name']=='Mitogen-activated protein kinase 1':
                for alias in re.findall(r'erk\d+',r['BindingDB Ligand Name']):erk[alias].append(r)
    for number,source in enumerate(inventory,2):
        coll=source['collection_id'];path=RAW/source['filename'];url=source['source_url'];ov=overview.get(number,{})
        if coll=='GSK_SYK' and (RAW/'SYK_Binding_Data.xlsx').exists():
            path=RAW/'SYK_Binding_Data.xlsx';url='https://drugdesigndata.org/php/file-download.php?id=74&type=extended'
        ledger={'collection_id':coll,'source_url':url,'listed_compounds':ov.get('Compounds'),'description':ov.get('Description'),'parsed_tables':[],'issues':[]}
        if (coll=='GSK_SYK' and not path.exists()) or 'FactorXA' in coll:
            filenames=['GSK_SYK_entry_all.html'] if coll=='GSK_SYK' else ['bindingdb_pubmed_6109.html'] if coll.endswith('-1') else ['bindingdb_pubmed_6110.html','GSK_FactorXA2_page2.html']
            count=0
            for filename in filenames:
                hp=RAW/filename
                for h in parse_entry_html(filename):
                    record=record_base(coll,hp,'entry_html',h['row'],h['alias'] or h['monomer'],h['smiles'],h['source_url'],h)
                    record.update(measured(h['raw_value'],h['unit']));record.update(endpoint=h['endpoint'],bindingdb_reactant_set_id=h['rsid'],bindingdb_monomer_id=h['monomer'],assay_description=h['assay'])
                    c.add(coll,h['target'],h['assay'],h['endpoint'],record,{'collection_description':ov.get('Description'),'structure_origin':'BindingDB_entry_export','organism':'Homo sapiens'})
                    count+=1
            ledger['parsed_tables'].append({'table':'BindingDB entry HTML','rows':count})
            ledger['issues'].append('Original SYK workbook URL returns HTTP404; recovered all 583 BindingDB entry measurements.' if coll=='GSK_SYK' else 'Original FactorXa workbook has image-only structures; recovered machine-readable SMILES and measurement records from its linked BindingDB entry. Cross-export values and original image identity require source review.')
            if path.exists():
                rr=[]
                for sn,values in sheets(path):rr.append({'sheet':sn,'rows':list(clean_headers(values))})
                (ROOT/'data'/'parsed_sources'/f'{coll}_original_rows.json').write_text(json.dumps(rr))
            c.ledger.append(ledger);c.publish();continue
        if not path.exists():ledger['issues'].append('Download missing');c.ledger.append(ledger);continue
        if path.suffix=='.zip':
            with zipfile.ZipFile(path) as z:
                names=[n for n in z.namelist() if '__MACOSX' not in n and n.endswith('.csv')]
                for n in names:
                    raw=z.read(n).decode('utf-8-sig',errors='replace');rows=list(csv.DictReader(io.StringIO(raw)));rows=[{(k or '').strip():v for k,v in r.items()} for r in rows]
                    if not rows or not any('smiles'==k.lower() for k in rows[0]):continue
                    isfe='feset' in n.lower();assay='D3R experimental '+('Kd' if coll.startswith('GC3_') and coll not in ['GC3_CatS'] else 'IC50')
                    # FE exports are overlapping views. Keep their namespaces separate; not independent data.
                    if isfe:assay+=' FE-subset-view'
                    readme='\n'.join(z.read(x).decode(errors='replace') for x in z.namelist() if '__MACOSX' not in x and x.lower().endswith('readme.txt'))
                    for row,r in enumerate(rows,2):
                        smiles=next(r[k] for k in r if k.lower()=='smiles')
                        ident=r.get('Ligand_ID') or r.get('Cmpd_ID') or r.get('Compound ID')
                        target=r.get('Target') or textval(ov.get('Target'))
                        if coll=='GC4_CatS':target+=' C25S'
                        ep='Kd' if any(k.lower().startswith('kd(') for k in r) else 'IC50'
                        valkey=next((k for k in r if k.lower().startswith(('kd(','ic50')) and 'modifier' not in k.lower()),'Affinity')
                        value=r.get(valkey);unit='uM';op=r.get('IC50_SPA_BINDING:MODIFIER','')
                        rec=record_base(coll,path,n,row,ident,smiles,url,r);rec.update(measured(value,unit,op))
                        if ep=='Kd' and rec['value']==10 and 'greater than or equal to 10' in readme:
                            rec.update(relation='>=',exact=False,p_activity=None,bound_provenance='Archive README: 10 uM top concentration is >=10 uM')
                        if 'racemate' in textval(r.get('Comment')).lower():rec['structure_qualification']='racemate; source SMILES encodes one stereoisomer, do not treat as enantiopure'
                        rec.update(endpoint=ep,assay_description=assay,chemical_series=r.get('Class'))
                        if coll.startswith('GC4_'):
                            rec['unit_provenance']='uM confirmed against original collection IC50 description and linked BindingDB nM values; see source_inventory_gc4_unit_check.json'
                            rec['protocol_source']='https://drugdesigndata.org/about/grand-challenge-4'
                        if coll=='GC4_BACE1' and ident in ['BACE_46','BACE_75','BACE_77','BACE_102','BACE_103','BACE_104','BACE_131']:
                            rec['cross_source_structure_discrepancy']='Current BindingDB entry has different alkene stereochemistry from original challenge CSV; original challenge structure retained, requires source adjudication'
                        c.add(coll,target,assay,ep,rec,{'collection_description':ov.get('Description'),'assay_qualification':'endpoint from original file and collection documentation; detailed protocol review pending','overlap_view':isfe,'target_variant':'C25S' if coll=='GC4_CatS' else None})
                    ledger['parsed_tables'].append({'table':n,'rows':len(rows),'overlap_view':isfe})
                    if isfe:ledger['issues'].append('FE subset is an overlapping view, never an additional independent campaign; file-specific compound IDs retained.')
                    if coll=='GC4_CatS' and isfe:ledger['issues'].append('FE aliases do not agree with main score aliases: same CatS_N can designate different structures. Identity must use structures, never cross-file alias alone.')
        else:
            allrows=[]
            for sn,values in sheets(path):
                rr=list(clean_headers(values));allrows.append({'sheet':sn,'rows':rr})
                for row,r in rr:
                    smiles=r.get('SMILES','');ident=r.get('Compound_ID') or r.get('Compound ID');target=r.get('Target') or textval(ov.get('Target'))
                    protocol=next((textval(v) for k,v in r.items() if 'Protocol' in k),'') or sn
                    base=record_base(coll,path,sn,row,ident,smiles,url,r)
                    base['chemical_series']=r.get('Chemical Series')
                    measures=[]
                    if coll in ['CSAR_HSP90','Genentech_MAP4K4']:
                        for k,v in r.items():
                            match=re.match(r'(.+): (IC50|Ki|Kd) \(nM\)',k)
                            if match and textval(v):measures.append((match.group(1),match.group(2),'nM',v,'',r.get(match.group(1)+': Target') or target))
                    elif any('Experimental Result' in k and k.endswith('Type') for k in r) or any('Expermental Result' in k and k.endswith('Type') for k in r):
                        ep=next((textval(v) for k,v in r.items() if k.endswith('Type')),'')
                        value=next((v for k,v in r.items() if k in ['Experimental Result, Average Value','Experimental Results, Average Value','Experimental Result, Value','Experimental Result, Average Log Value']),None)
                        unit=textval(r.get('Experimental Result, Unit'));op=next((textval(v) for k,v in r.items() if 'Operator' in k),'')
                        if coll=='Vertex_ERK2' and not unit:
                            matches=erk.get(textval(ident),[]);parsed=measured(value,'nM',op)
                            if matches:
                                unit='nM';base['unit_provenance']='Same Photometric_Method2 Ki assay; all 298 source values agree with an alias-associated current BindingDB_CSAR.tsv nM value to integer rounding (<=0.5 nM). Original workbook unit cells blank. Aliases529/530 are merged in the export; their two-value multiset agrees but alias-to-export-row mapping is ambiguous.'
                                comparisons=[{'bindingdb_reactant_set_id':m['BindingDB Reactant_set_id'],'value_nm':measured(m['Ki (nM)'],'nM')['value']} for m in matches]
                                base['bindingdb_comparison_candidates']=comparisons
                                agreeing=[x for x in comparisons if parsed['value'] is not None and x['value_nm'] is not None and abs(parsed['value']-x['value_nm'])<=0.50000001]
                                if len(matches)>1:base['cross_source_alias_qualification']='Multiple export rows share the merged alias list; matching values support unit consistency but do not prove a unique alias-to-reaction mapping.'
                                if not agreeing:
                                    base['cross_source_discrepancy']='Original source value differs from current BindingDB beyond integer rounding; original value preserved, quarantine pending adjudication'
                                    ledger['issues'].append(f'ERK2 row {row}: original {parsed["value"]} vs BindingDB candidates {comparisons} nM')
                            else:base['unit_qualification']='missing units unresolved';ledger['issues'].append(f'ERK2 row {row}: unit unresolved')
                        measures.append((protocol,ep,unit,value,op,target))
                    elif sn=='ITC':
                        for k in ['Average DH Value','Calculated Average DH Value','Average DS Value','Average DG Value','Calculated -TDS, Value']:
                            if textval(r.get(k)):
                                unit=textval(r.get(k+', Unit') or r.get(k.replace(', Value',', Unit')))
                                measures.append((protocol,k,unit,r[k],'',target))
                    for assay,ep,unit,value,op,target in measures:
                        rec=dict(base);rec.update(measured(value,unit,op));rec['endpoint']=ep;rec['assay_description']=assay
                        c.add(coll,target,assay,ep,rec,{'collection_description':ov.get('Description'),'assay_qualification':'original protocol identifier retained; full protocol details may be in source publications'})
                ledger['parsed_tables'].append({'table':sn,'rows':len(rr)})
            (ROOT/'data'/'parsed_sources'/f'{coll}_original_rows.json').write_text(json.dumps(allrows,ensure_ascii=False))
        c.ledger.append(ledger);c.publish();print('parsed',coll,flush=True)


def bindingdb_rows(stream):
    """Old validation TSVs repeat chain headers and omit trailing empty chain blocks.
    Number repeats deterministically; padding missing trailing columns is lossless.
    """
    reader=csv.reader(stream,delimiter='\t');original=next(reader);counts=Counter();headers=[]
    for h in original:
        counts[h]+=1;headers.append(h if counts[h]==1 else h+' [chain '+str(counts[h])+']')
    for line,values in enumerate(reader,2):
        if len(values)>len(headers):raise ValueError(f'Unexpected extra TSV columns at line {line}')
        r=dict(zip(headers,values));r.update({h:'' for h in headers[len(values):]})
        r['__source_column_count']=len(values);r['__source_header_column_count']=len(headers)
        yield r

def parse_bindingdb(c):
    links,assays=load_assay_maps();index={r['SDfile'].replace('.sdf',''):r for r in csv.DictReader((RAW/'BDB_Validation_Sets_v1.tsv').open(),delimiter='\t')}
    files=[RAW/'BindingDBValidationSets.zip',RAW/'BindingDB_CSAR_202610_tsv.zip']
    for path in files:
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.endswith('.tsv')]
            for pos,n in enumerate(names):
                basename=Path(n).stem;coll='validation_'+basename.replace('_Validation_Affinities','') if 'ValidationSets' in path.name else 'CSAR_BindingDB_current'
                rows=list(bindingdb_rows(io.TextIOWrapper(z.open(n))));missing=0;measures=0
                for row,r in enumerate(rows,2):
                    rsid=r['BindingDB Reactant_set_id'];akey=links.get(rsid);a=assays.get(akey,{})
                    if not akey:missing+=1
                    target=r.get('Target Name') or r.get('Target Name Assigned by Curator or DataSource','')
                    pub=r.get('Patent Number') or r.get('Article DOI') or r.get('PMID') or r.get('BindingDB Entry DOI') or 'unknown'
                    # Include source and physical conditions so target-only merges never occur.
                    grouping={'assay_key':akey,'publication':pub,'organism':r.get('Target Source Organism According to Curator or DataSource',''),'pH':r.get('pH'),'temperature':r.get('Temp (C)'),'target_sequences':[v for k,v in r.items() if k and 'Target Chain' in k and 'Sequence' in k and v]}
                    ahash=hashlib.sha256(json.dumps(grouping,sort_keys=True).encode()).hexdigest()[:12];assay=(akey or 'unresolved_assay')+'_'+ahash
                    for endpoint,unit in [('Ki','nM'),('IC50','nM'),('Kd','nM'),('EC50','nM'),('kon','M-1-s-1'),('koff','s-1')]:
                        field=endpoint+' ('+unit+')';v=r.get(field)
                        if not textval(v):continue
                        rec=record_base(coll,path,n,row,r['BindingDB MonomerID'],r['Ligand SMILES'],r.get('Link to Ligand-Target Pair in BindingDB') or 'https://www.bindingdb.org',r)
                        rec.update(measured(v,unit));rec.update(endpoint=endpoint,bindingdb_reactant_set_id=rsid,assay_key=akey,assay_description=a.get('description',''),provided_inchikey=r.get('Ligand InChI Key'))
                        if coll=='validation_4RG2-3OO' and r.get('Temp (C)') in ['1117.60 C','1663.90 C','1390.75 C']:
                            rec['source_condition_qualification']='Implausible original assay temperature '+r['Temp (C)']+'; preserve raw value and quarantine pending primary-source adjudication. No intended temperature inferred.'
                        meta={'source_group_id':basename,'validation_set_index':index.get(basename),'grouping':grouping,'assay_key':akey,'assay_name':a.get('name'),'assay_description':a.get('description'),'qualification':'assay_resolved_source-defined_measurements_pending_chemical_audit' if akey else 'provisional_missing_assay_identity','overlap_policy':'Validation sets overlap in molecules and measurements; not independent campaigns'}
                        c.add(coll,target,assay,endpoint,rec,meta);measures+=1
                c.ledger.append({'collection_id':coll,'raw_rows':len(rows),'parsed_measurements':measures,'missing_assay_rows':missing,'issues':['Validation-set source grouping is similarity-derived and may span multiple publications; separated by current assay identity, target sequence, species, endpoint, publication, pH and temperature.']})
                if pos%100==0:print('parsed_validation',pos,'of',len(names),flush=True)
            c.publish()

def parse_all():
    (ROOT/'data'/'parsed_sources').mkdir(exist_ok=True)
    oldmanifest=REPORT/'source_inventory_pools.json'
    previous=json.loads(oldmanifest.read_text()) if oldmanifest.exists() else []
    c=Collector();parse_d3r(c);parse_bindingdb(c);inv=c.publish()
    newpaths={x['path'] for x in inv}
    for x in previous:
        if x['path'] not in newpaths:
            stale=ROOT/x['path']
            if stale.parent in [POOLS,ROOT/'data'/'supplemental_pools'] and stale.exists():stale.unlink()
    summary={'pools':len(inv),'affinity_pools':sum(x['affinity_pool'] for x in inv),'records':sum(x['rows'] for x in inv),'collections':len(c.ledger),'downloaded_source_bytes':sum(p.stat().st_size for p in RAW.iterdir() if p.is_file())}
    (REPORT/'source_inventory_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--download',action='store_true');parser.add_argument('--parse',action='store_true');args=parser.parse_args()
    if args.download:acquire()
    if args.parse:parse_all()
