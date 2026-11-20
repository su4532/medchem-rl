"""Read-only source audit staging for the frozen frontier100 panel."""
from pathlib import Path
import concurrent.futures as cf
import hashlib
import json
import re
import time
import unicodedata
import requests
from bs4 import BeautifulSoup

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / 'harness/patent-target-probes-20261112'
MANIFEST = BASE / 'harness/frontier100-q75-triplicate-20261109/manifest.private.json'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False)+'\n')
def norm(t):
    return re.sub(r'[^a-z0-9]+', '', unicodedata.normalize('NFKD', t).lower())

def stage():
    manifest = json.loads(MANIFEST.read_text())
    rows=[]
    for i,(eid,r) in enumerate(manifest['environments'].items(),1):
        p=Path(r['path'])
        if sha(p)!=r['sha256']: raise ValueError('Frozen environment changed: '+eid)
        m=json.loads(p.read_text())['metadata'];s=m['source_metadata']
        rows.append(dict(index=i,environment_id=eid,pool_id=r['pool_id'],provenance_group=r['provenance_group'],
            recorded_target=m['target'],organism=m.get('organism'),variant=m.get('variant'),
            assay=m.get('assay'),assay_description=m.get('assay_description'),endpoint=m.get('endpoint'),
            source_url=s.get('source_url'),patent=s.get('patent'),accessions=s.get('uniprot'),
            assay_key=s.get('assay_key'),environment_path=str(p),environment_sha256=sha(p),
            original_source_audit=r.get('source_validation')))
    save(ROOT/'private/environments.json',rows)
    save(ROOT/'scope.json',dict(source_manifest=str(MANIFEST),manifest_sha256=sha(MANIFEST),
         environments=len(rows),recorded_target_labels=len({r['recorded_target'] for r in rows}),
         scope='The existing 100-environment benchmark, not the larger 621-candidate catalog.',
         original_files_modified=False))
    return rows

def fetch(row):
    patent=row['patent'];base=ROOT/'sources'/patent
    receipt=base.with_suffix('.json');html=base.with_suffix('.html');txt=base.with_suffix('.txt')
    if receipt.exists() and html.exists() and txt.exists(): return json.loads(receipt.read_text())
    try:
        r=requests.get(row['source_url'],timeout=60);r.raise_for_status()
        soup=BeautifulSoup(r.content,'html.parser')
        for tag in soup(['script','style','nav']):tag.decompose()
        title=soup.title.get_text(' ',strip=True) if soup.title else ''
        desc=soup.select_one('section[itemprop="description"]')
        if desc is None:desc=soup.select_one('[itemprop="description"]')
        if desc is None:raise ValueError('No original patent description found')
        text='\n'.join(line.strip() for line in desc.get_text('\n',strip=True).splitlines() if line.strip())
        html.parent.mkdir(parents=True,exist_ok=True);html.write_bytes(r.content);txt.write_text(text)
        d=dict(patent=patent,url=row['source_url'],resolved_url=r.url,title=title,
               retrieved_at_unix=time.time(),html_sha256=sha(html),text_sha256=sha(txt),characters=len(text))
    except Exception as exc:d=dict(patent=patent,url=row['source_url'],error=repr(exc))
    save(receipt,d);return d

def evidence(rows):
    out=[]
    for row in rows:
        p=ROOT/'sources'/f"{row['patent']}.txt"
        rec=json.loads((ROOT/'sources'/f"{row['patent']}.json").read_text())
        d=dict(**row,source_receipt=rec)
        if p.exists():
            lines=p.read_text().splitlines(); fragments=[]
            description=row['assay_description'] or ''
            needles=[norm(x) for x in re.split(r'(?<=[.!?])\s+',description)[:4] if len(norm(x))>45]
            assaynorm=norm(row['assay'] or '')
            for i,line in enumerate(lines):
                n=norm(line)
                matched=any(needle[:110] in n for needle in needles) or (len(assaynorm)>12 and assaynorm in n)
                if matched:
                    start=max(0,i-2);end=min(len(lines),i+5)
                    fragments.append(dict(line_start=start+1,line_end=end,text='\n'.join(lines[start:end])))
            d['matched_assay_fragments']=fragments[:12]
            d['matched_assay_fragment_count']=len(fragments)
        out.append(d)
    save(ROOT/'private/source-evidence.json',out)
    return out

if __name__=='__main__':
    rows=stage()
    unique={r['patent']:r for r in rows}
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        for i,rec in enumerate(pool.map(fetch,unique.values()),1):
            print(json.dumps(dict(finished=i,total=len(unique),patent=rec['patent'],error=rec.get('error'))),flush=True)
    e=evidence(rows)
    print(json.dumps(dict(environments=len(e),fetched=sum('error' not in r['source_receipt'] for r in e),
                         assay_matches=sum(bool(r.get('matched_assay_fragments')) for r in e))),flush=True)
