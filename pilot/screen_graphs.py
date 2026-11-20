"""Structure-only graph screen. Labels are not passed to graph construction."""
import argparse
import json
import time
from pathlib import Path
from medchem_env.graph import build_graph, graph_metrics

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--match',nargs='+',default=['moonshot','US20190241588A1','US20110201593A1','US20140349987A1','US20230212153A1','US20100168065A1'])
    p.add_argument('--refresh',action='store_true')
    args=p.parse_args()
    out=ROOT/'screening/graphs';out.mkdir(exist_ok=True)
    for src in sorted((ROOT/'screening/inputs').glob('*.json')):
        if not any(x in src.stem for x in args.match):continue
        dst=out/src.name
        if dst.exists() and not args.refresh:continue
        started=time.time();pool=json.loads(src.read_text())
        # Include measured censored endpoints structurally. Measurement qualification
        # and consistency are applied later and the final induced graph is rechecked.
        structures=[{'id':r['id'],'smiles':r['smiles']} for r in pool['records']]
        g=build_graph(structures,compute_metrics=False)
        g['metrics']=graph_metrics(g['nodes'],g['edges'])
        g['pool_id']=pool['pool_id'];g['source_input']=str(src.relative_to(ROOT))
        g['screen_seconds']=time.time()-started
        dst.write_text(json.dumps(g,indent=2))
        comps=g['metrics']['components']
        print(json.dumps({'pool':src.stem,'nodes':len(g['nodes']),'edges':len(g['edges']),
           'components':[{k:v for k,v in c.items() if k in ['nodes','n_nodes','node_count','size','diameter','radius','edges','n_edges']} for c in comps[:3]],
           'seconds':round(g['screen_seconds'],2)}),flush=True)

if __name__=='__main__':main()
