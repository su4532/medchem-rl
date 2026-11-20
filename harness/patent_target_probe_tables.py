"""Preserve assay table headers and original source row names for target auditing."""
from pathlib import Path
import concurrent.futures as cf
import csv,io,json,re,zipfile
from bs4 import BeautifulSoup
from patent_target_probe_audit import ROOT,BASE,save

def source_rows():
    rows=json.loads((ROOT/'private/environments.json').read_text()); wanted={}
    for r in rows:
        pool=json.loads((BASE/'bindingdb_campaigns/data/curated_pools'/f"{r['pool_id']}.json").read_text())
        for rec in pool['records']:wanted[rec['bindingdb_reactant_set_id']]=r['index']
    selected={str(r['index']):[] for r in rows}
    archive=BASE/'bindingdb_campaigns/data/curated_raw/BindingDB_Patents_202610_tsv.zip'
    with zipfile.ZipFile(archive) as z:
        with z.open(z.namelist()[0]) as f:
            reader=csv.reader(io.TextIOWrapper(f),delimiter='\t');next(reader)
            for rec in reader:
                if not rec:continue
                if rec[0] in wanted:
                    selected[str(wanted[rec[0]])].append(dict(reactant_set_id=rec[0],monomer_id=rec[4],name=rec[5],
                        recorded_target=rec[6],ki=rec[8],ic50=rec[9],kd=rec[10],ec50=rec[11],patent=rec[21],
                        pubchem_cid=rec[31],chembl_id=rec[34]))
    save(ROOT/'private/original-source-rows.json',selected)
    print('source rows',sum(map(len,selected.values())),flush=True)

def tables(r):
    p=ROOT/'sources'/f"{r['patent']}.html";out=p.with_suffix('.fulltables.json')
    if out.exists():return
    if not p.exists():return
    soup=BeautifulSoup(p.read_bytes(),'html.parser');result=[]
    for i,t in enumerate(soup.select('section[itemprop="description"] table')):
        content=t.get_text(' ',strip=True)
        rows=[]
        for tr in t.find_all('tr'):
            cells=[td.get_text(' ',strip=True) for td in tr.find_all(['td','th'],recursive=False)]
            if cells:rows.append(cells)
        prev=t.find_previous(['div','p'])
        result.append(dict(table_index=i,preceding_text=prev.get_text(' ',strip=True)[-1200:] if prev else '',rows=rows))
    save(out,result)

if __name__=='__main__':
    source_rows()
    rows=json.loads((ROOT/'private/environments.json').read_text())
    with cf.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(tables,rows))
    print('tables complete',flush=True)
