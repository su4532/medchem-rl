"""Exact chemical graph overlap with unchanged benchmark environments."""
import json
from pathlib import Path
from patent_probe_verify import ROOT,VR,v,save,sha

def main():
    path=VR/'benchmark-graph-index.json'
    if not path.exists():
        index={};errors=[];count=0
        for e in json.loads((ROOT/'audit.json').read_text())['environments']:
            if not e['probe_included']:continue
            p=Path(e['environment_path']);assert sha(p)==e['environment_sha256']
            for n in json.loads(p.read_text())['nodes']:
                count+=1
                try:key=v.graph_key(v.parse_structure(n['smiles']))
                except ValueError:errors.append(dict(environment_id=e['environment_id'],node_id=n['id']));continue
                m=n['measurement'];rec=dict(target_id=e['probe_target_id'],environment_id=e['environment_id'],node_id=n['id'],patent=e['patent'],endpoint=m['endpoint'],value=m['original_value'],unit=m['original_unit'],relation=m['relation'],source_ids=n['source_ids'])
                index.setdefault(key,[]).append(rec)
        save(path,dict(nodes=count,errors=errors,by_graph=index));print('indexed',count,'nodes',flush=True)
    index=json.loads(path.read_text())['by_graph'];out=[]
    for p in (VR/'identities').glob('*.json'):
        d=json.loads(p.read_text())
        for c in d['candidates']:
            key=c.get('keys',{}).get('strict')
            if key in index:out.append(dict(name=d['name'],cid=c['cid'],matches=index[key]))
    save(ROOT/'benchmark-overlap.json',out);print('reference_name_matches',len(out))

if __name__=='__main__':main()
