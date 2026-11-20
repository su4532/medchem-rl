"""Verify served graph payloads and parent component accounting against source files."""
import hashlib,json,time
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
import networkx as nx
ROOT=Path(__file__).resolve().parents[2]
BASE='http://127.0.0.1:8766'
def get(path):
    with urlopen(BASE+path,timeout=180) as r:return json.load(r)
index=get('/api/index')['environments'];assert len(index)==100
manifest=json.loads((ROOT/'harness/frontier100-20261106/manifest.private.json').read_text())
results=[];start=time.time()
for ordinal,row in enumerate(index,1):
    eid=row['id'];data=get('/api/graph?'+urlencode({'id':eid}));raw=Path(manifest['environments'][eid]['path']).read_bytes();source=json.loads(raw)
    assert hashlib.sha256(raw).hexdigest()==data['sha256']==row['sha256']
    assert len(data['nodes'])==len(source['nodes'])==row['nodes']
    assert len(data['edges'])==len(source['edges'])==row['edges']
    for actual,expected in zip(data['nodes'],source['nodes']):
        assert actual['id']==expected['id'] and actual['smiles']==expected['smiles']
        assert actual['rgroups']==source['metadata']['series_audit']['R_group_rows'][expected['id']]
    for actual,expected in zip(data['edges'],source['edges']):
        assert data['nodes'][actual['a']]['id']==expected['source']
        assert data['nodes'][actual['b']]['id']==expected['target']
        assert actual['edit']==expected['edit'] and actual['series']==expected['series_edit']
    graph=nx.Graph();graph.add_nodes_from(range(row['nodes']));graph.add_edges_from((e['a'],e['b']) for e in data['edges']);assert nx.is_connected(graph)
    parent=get('/api/components?'+urlencode({'id':eid}))
    assert sum(c['nodes'] for c in parent['components'])==parent['nodes']
    assert sum(c['edges'] for c in parent['components'])==parent['edges']
    assert sum(c['panel_nodes'] for c in parent['components'])==row['nodes']
    for text,kind in [(data['labeled_core'],'smiles'),(data['scaffold']['core_smarts'],'smarts'),(data['nodes'][0]['smiles'],'smiles')]:
        with urlopen(BASE+'/api/draw?'+urlencode({'text':text,'kind':kind}),timeout=30) as r: assert b'<svg' in r.read()
    results.append(dict(environment=eid,nodes=row['nodes'],edges=row['edges'],parent_components=len(parent['components']),passed=True))
    if ordinal%10==0:print(json.dumps({'verified':ordinal,'total':100,'seconds':round(time.time()-start,1)}),flush=True)
first=index[0]['id'];parent=get('/api/components?'+urlencode({'id':first}))
for c in [parent['components'][1],next(c for c in parent['components'] if c['nodes']==1)]:
    d=get('/api/graph?'+urlencode({'id':first,'component':c['index']}))
    assert len(d['nodes'])==c['nodes'] and len(d['edges'])==c['edges'] and d['scope']=='parent_component'
    assert sum(n['in_panel'] for n in d['nodes'])==c['panel_nodes']
assert len(get('/api/code'))==7
out={'passed':True,'environments':len(results),'nodes':sum(r['nodes'] for r in results),'edges':sum(r['edges'] for r in results),'all_frozen_files_hash_verified':True,'all_payload_nodes_edges_rgroups_equal_source':True,'all_parent_component_counts_reconcile':True,'all_100_scaffold_query_labeled_core_and_first_molecule_depictions_succeeded':True,'parent_multinode_and_singleton_payloads_checked':True,'seconds':time.time()-start,'results':results}
(Path(__file__).parent/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='results'},indent=2))
