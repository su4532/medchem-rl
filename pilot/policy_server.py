"""Local observation/action broker for a fresh, protocol-blinded LLM policy.

No endpoint returns hidden outcomes, source files, or post-hoc optima. This is a
local experimental protocol, not an adversarial filesystem security boundary.
"""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from medchem_env.runtime import MeasuredPool,Episode,InvalidAction

def compact(observation):
    o=observation
    return {k:o[k] for k in ['environment_id','metadata','query_count','remaining_budget','best_p_activity','terminated']} | {
      'observed':[{'id':n['id'],'smiles':n['smiles'],'p_activity':n['measurement']['p_activity'],
                   'relation':n['measurement']['relation'],'lower':n['measurement'].get('p_activity_lower'),
                   'upper':n['measurement'].get('p_activity_upper')} for n in o['observed']],
      'available_actions':[{'id':n['id'],'smiles':n['smiles'],'pool_degree':n['pool_degree'],
          'observed_neighbors':[e['source'] for e in n['edits_from_observed']]} for n in o['available_actions']]}

def main():
    p=argparse.ArgumentParser();p.add_argument('--environments',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--budget',type=int,default=20)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--port',type=int,default=0);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    episodes={};locks={}
    for file in a.environments:
        pool=MeasuredPool.load(file);episodes[pool.environment_id]=Episode(pool,a.budget,a.seed);locks[pool.environment_id]=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,status,data):
            body=json.dumps(data,allow_nan=False).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self):
            parts=self.path.strip('/').split('/')
            if len(parts)!=2 or parts[0] not in episodes or parts[1]!='observation':return self.reply(404,{'error':'unknown endpoint'})
            key=parts[0]
            with locks[key]:self.reply(200,compact(episodes[key].observation()))
        def do_POST(self):
            parts=self.path.strip('/').split('/')
            if len(parts)!=2 or parts[0] not in episodes or parts[1]!='action':return self.reply(404,{'error':'unknown endpoint'})
            key=parts[0]
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=10000:raise ValueError('invalid request size')
                request=json.loads(self.rfile.read(size))
                with locks[key]:
                    episode=episodes[key];before=compact(episode.observation())
                    result=episode.step(request['action'])
                    record={'step':episode.query_count,'observation_before':before,'action':request['action'],
                            'brief_rationale':str(request.get('rationale',''))[:1000], 'reward':result['reward'],
                            'measurement':result['observation']['observed'][-1]['measurement']}
                    with (a.output/(key+'.jsonl')).open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
                    (a.output/(key+'.state.json')).write_text(json.dumps(episode.state(),indent=2))
                    if episode.termination_reason:
                        (a.output/(key+'.evaluation.json')).write_text(json.dumps(episode.evaluation(),indent=2))
                    self.reply(200,{'reward':result['reward'],'observation':compact(result['observation'])})
            except (ValueError,KeyError,InvalidAction) as exc:self.reply(400,{'error':str(exc)})
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    connection={'base_url':f'http://127.0.0.1:{server.server_port}','environments':list(episodes),'budget':a.budget,'seed':a.seed,
       'policy':'fresh Codex LLM subagent, no weight updates, same session model; exact deployment model identifier not independently logged',
       'blinding':'Only broker observations provided; no prior task history or source/label file access permitted to policy agents. Protocol-blinded, not sandbox-enforced.',
       'model_metadata':{'model_override':None,'fork_turns':'none'}}
    (a.output/'connection.json').write_text(json.dumps(connection,indent=2));print(json.dumps(connection),flush=True)
    server.serve_forever()

if __name__=='__main__':main()
