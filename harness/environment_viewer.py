"""Read-only curator explorer for the frozen Frontier 100 and saved parent graphs.
Run: pilot/.venv/bin/python harness/environment_viewer.py --port 8766
Only new drawing/layout caches are written; benchmark/source artifacts are immutable.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, math, threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import networkx as nx
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / 'bindingdb_campaigns'
STATIC = HERE / 'environment_viewer'
MANIFEST = HERE / 'frontier100-20261106/manifest.private.json'
CACHE = HERE / 'environment-viewer-cache-v1'
LOCK = threading.RLock()

def digest(raw): return hashlib.sha256(raw).hexdigest()
def read(path): return json.loads(path.read_bytes())
def connected(data):
    g = nx.Graph(); g.add_nodes_from(n['id'] for n in data['nodes'])
    g.add_edges_from((e['source'], e['target']) for e in data['edges'])
    return g, sorted(nx.connected_components(g), key=lambda c: (-len(c), min(c)))

class Store:
    def __init__(self):
        self.manifest_raw = MANIFEST.read_bytes()
        self.entries = json.loads(self.manifest_raw)['environments']
        self.index = []
        for ordinal, (eid, entry) in enumerate(self.entries.items(), 1):
            env = self.environment(eid)
            graph, components = connected(env)
            m = env['metadata']; s = m['series_audit']
            self.index.append(dict(id=eid, ordinal=ordinal, target=m.get('target'), endpoint=m.get('endpoint'),
                document=m.get('program_group'), nodes=len(env['nodes']), edges=len(env['edges']),
                components=len(components), diameter=entry['diameter'], core_atoms=s['core_atoms'],
                sites=s.get('variable_R_labels', []), pool_id=entry['pool_id'], sha256=entry['sha256']))
        if len(self.index) != 100: raise ValueError('Expected exactly the frozen 100 environments')

    @lru_cache(maxsize=10)
    def environment(self, eid):
        entry = self.entries[eid]; path = Path(entry['path'])
        if not path.exists(): path = DATA / entry['file']
        raw = path.read_bytes()
        if digest(raw) != entry['sha256']: raise ValueError('Frozen environment hash mismatch: '+eid)
        return json.loads(raw)

    @lru_cache(maxsize=5)
    def parent(self, eid):
        env = self.environment(eid); pid = self.entries[eid]['pool_id']
        report_path = DATA / 'reports/pool_builds' / (pid+'.json')
        raw = report_path.read_bytes(); report = json.loads(raw)
        source_series = env['metadata']['source_series']
        suffix = hashlib.sha256(source_series.encode()).hexdigest()[:8]
        expected = 'graphs/'+pid+'__'+suffix+'.json.gz'
        if expected not in report.get('raw_graphs', []):
            raise ValueError('Saved parent graph for this source series is unavailable')
        path = DATA / expected
        graph_bytes = path.read_bytes(); data = json.loads(gzip.decompress(graph_bytes))
        g, comps = connected(data); selected = {n['id'] for n in env['nodes']}
        siblings = []
        for item in report.get('environments', []):
            if item.get('source_series') != source_series: continue
            sibling_path = (DATA/item['file']).resolve()
            if not sibling_path.is_relative_to(DATA.resolve()): raise ValueError('Unexpected sibling path')
            sibling = read(sibling_path)
            siblings.append(dict(id=item['environment_id'], nodes={n['id'] for n in sibling['nodes']},
                size=len(sibling['nodes']), core_atoms=sibling['metadata']['series_audit']['core_atoms'],
                core_smarts=sibling['metadata']['series_audit']['core_smarts'],
                labeled_core=next(iter(sibling['metadata']['series_audit']['R_group_rows'].values()))['Core'],
                panel=item['environment_id'] == eid))
        summaries = []
        for j, ids in enumerate(comps):
            views = [{**{k:v for k,v in s.items() if k!='nodes'}, 'overlap':len(ids & s['nodes'])} for s in siblings if ids & s['nodes']]
            summaries.append(dict(index=j, nodes=len(ids), edges=g.subgraph(ids).number_of_edges(),
                panel_nodes=len(ids & selected), views=views))
        return dict(data=data, components=comps, summary=dict(nodes=len(g), edges=g.number_of_edges(),
            components=summaries, raw_graph=expected, sha256=digest(graph_bytes),
            build_report_sha256=digest(raw), build_status=report['status'],
            scope='Current saved pre-scaffold graph for this source series, not a frozen benchmark artifact. Views may overlap and are not disjoint components.'))

    def layout(self, data, key):
        file = CACHE / (key+'.json')
        if file.exists(): return read(file)
        g, comps = connected(data)
        # Pack connected components separately; geometry never uses activity.
        positions = {}; columns = max(1, math.ceil(math.sqrt(len(comps))))
        for j, ids in enumerate(comps):
            sub = g.subgraph(sorted(ids))
            if len(ids)==1: pos={next(iter(ids)):(0.,0.)}
            else: pos=nx.spring_layout(sub, seed=23, iterations=65, method='energy', gravity=1.)
            for nid, xy in pos.items(): positions[nid]=[round(float(xy[0])+3*(j%columns),6),round(float(xy[1])+3*(j//columns),6)]
        CACHE.mkdir(exist_ok=True)
        temp=file.with_suffix('.tmp'); temp.write_text(json.dumps(positions,separators=(',',':'))); temp.replace(file)
        return positions

    def payload(self, eid, component=None):
        env=self.environment(eid); selected={n['id'] for n in env['nodes']}
        if component is None:
            data=env; key=self.entries[eid]['sha256']; scope='environment'
        else:
            parent=self.parent(eid)
            if component<0 or component>=len(parent['components']): raise ValueError('No such component')
            ids=parent['components'][component]
            data={**parent['data'],'nodes':[n for n in parent['data']['nodes'] if n['id'] in ids],
                'edges':[e for e in parent['data']['edges'] if e['source'] in ids and e['target'] in ids]}
            key=digest((parent['summary']['sha256']+':'+str(component)).encode()); scope='parent_component'
        with LOCK: pos=self.layout(data,key)
        ids={n['id']:i for i,n in enumerate(data['nodes'])}
        nodes=[]
        for n in data['nodes']:
            m=n.get('measurement',{})
            nodes.append(dict(id=n['id'],smiles=n['smiles'],xy=pos[n['id']],in_panel=n['id'] in selected,
                compound=m.get('source_compound_id',n['id']),heavy_atoms=n.get('heavy_atoms'),
                activity={k:m.get(k) for k in ['p_activity','relation','p_activity_lower','p_activity_upper','p_activity_lower_strict','p_activity_upper_strict','original_value','original_unit']},
                rgroups=env['metadata']['series_audit']['R_group_rows'].get(n['id'])))
        edges=[dict(a=ids[e['source']], b=ids[e['target']], edit=e['edit'], series=e.get('series_edit')) for e in data['edges']]
        audit=env['metadata']['series_audit']
        return dict(id=eid,scope=scope,parent_component=component,nodes=nodes,edges=edges,
            metadata={k:env['metadata'].get(k) for k in ['target','endpoint','assay','assay_description','program_group','source_series','graph_rules','core_proposal']},
            scaffold={k:v for k,v in audit.items() if k!='R_group_rows'},
            labeled_core=next(iter(audit['R_group_rows'].values()))['Core'],
            start_id=self.entries[eid].get('start_id'), sha256=self.entries[eid]['sha256'],
            layout='Structure-only spring layout, seed 23. Distance on screen is not an edit count.')

@lru_cache(maxsize=2048)
def drawing(text, kind, core):
    if len(text)>16000 or len(core)>16000: raise ValueError('Structure too long')
    mol=Chem.MolFromSmarts(text) if kind=='smarts' else Chem.MolFromSmiles(text)
    if mol is None: raise ValueError('Cannot parse structure')
    atoms=[]
    if core:
        query=Chem.MolFromSmarts(core)
        if query is not None: atoms=list(mol.GetSubstructMatch(query))
    for a in mol.GetAtoms():
        if a.GetAtomicNum()==0 and a.GetAtomMapNum(): a.SetProp('atomLabel','R'+str(a.GetAtomMapNum()))
    drawer=rdMolDraw2D.MolDraw2DSVG(600,300)
    opts=drawer.drawOptions();opts.clearBackground=False;opts.padding=.08;opts.addStereoAnnotation=True
    drawer.DrawMolecule(mol,highlightAtoms=atoms,highlightAtomColors={a:(.73,.91,.87) for a in atoms})
    drawer.FinishDrawing(); return drawer.GetDrawingText()

CODE_BLOCKS=[
 ('local','Local substitutions','pilot/medchem_env/graph.py',112,166),
 ('pairs','Pairing and stereoflips','pilot/medchem_env/graph.py',226,238),
 ('pairing','Match identical retained cores','pilot/medchem_env/graph.py',275,327),
 ('scaffold','Propose a shared scaffold','pilot/medchem_env/series.py',20,57),
 ('decompose','Align and reconstruct R groups','pilot/medchem_env/series.py',108,156),
 ('edges','Filter edges by R-group changes','pilot/medchem_env/series.py',157,202),
 ('components','Emit connected environments','bindingdb_campaigns/src/build_environments.py',229,284),
]

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            url=urlparse(self.path); q=parse_qs(url.query)
            if url.path=='/api/index': value=dict(environments=STORE.index,manifest_sha256=digest(STORE.manifest_raw))
            elif url.path=='/api/graph': value=STORE.payload(q['id'][0],int(q['component'][0]) if 'component' in q else None)
            elif url.path=='/api/components': value=STORE.parent(q['id'][0])['summary']
            elif url.path=='/api/code':
                value=[dict(key=k,title=t,path=p,start=a,end=b,code='\n'.join((ROOT/p).read_text().splitlines()[a-1:b])) for k,t,p,a,b in CODE_BLOCKS]
            elif url.path=='/api/draw':
                with LOCK: svg=drawing(q['text'][0],q.get('kind',['smiles'])[0],q.get('core',[''])[0])
                self.send(200,svg.encode(),'image/svg+xml');return
            else:
                name={'/':'index.html','/index.html':'index.html','/app.js':'app.js','/style.css':'style.css'}.get(url.path)
                if not name: self.send(404,b'Not found','text/plain');return
                mime={'html':'text/html','js':'text/javascript','css':'text/css'}[name.split('.')[-1]]
                self.send(200,(STATIC/name).read_bytes(),mime);return
            self.send(200,json.dumps(value,separators=(',',':'),allow_nan=False).encode(),'application/json')
        except (KeyError,ValueError,IndexError,FileNotFoundError) as e:
            self.send(400,json.dumps({'error':str(e)}).encode(),'application/json')
        except Exception as e:
            self.log_error('%s',repr(e));self.send(500,json.dumps({'error':str(e)}).encode(),'application/json')
    def send(self,status,body,mime):
        self.send_response(status);self.send_header('Content-Type',mime+'; charset=utf-8');self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store' if mime!='image/svg+xml' else 'private, max-age=3600')
        self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
    def log_message(self,format,*args):
        if len(args)>1 and str(args[1])=='200': return
        super().log_message(format,*args)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8766);args=parser.parse_args()
    STORE=Store()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'Frontier 100 explorer: http://127.0.0.1:{args.port} — {len(STORE.index)} verified environment files',flush=True)
    server.serve_forever()
