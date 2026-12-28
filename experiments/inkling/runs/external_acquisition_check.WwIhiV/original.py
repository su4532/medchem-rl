from pathlib import Path
import json,hashlib,urllib.request as u,concurrent.futures,sys
t=json.load(open('official-tree.json'))
repo='https://raw.githubusercontent.com/Genentech/AssayLoop/'+t['sha']+'/'
def fetch(p):
 a=next(x for x in t['tree'] if x['path']==p)
 out=Path('reference')/p
 assert not '..' in p and not p.startswith('/')
 data=u.urlopen(repo+p,timeout=18).read()
 assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==a['sha']
 out.parent.mkdir(parents=True,exist_ok=True)
 out.write_bytes(data)
if __name__=='__main__':
 fs=sys.argv[1:] or [x['path'] for x in t['tree'] if x['path'].endswith(('llm_single_acq.py','llm_incontext_ranker.py','assaybench_config.py','llm/client.py','parse_genes.py','example_llm_prompt.py','gene_batch.py','collect-qwen3.6-27b.yaml','collect-gpt-5.5.yaml','collect-assayllm.yaml','collect-predictions.yaml'))]
 with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(fetch,fs))
