"""Actual SDK wire isolation, full episode legality, fresh context and replay."""
import asyncio
import json
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import experiment
from experiment import ROOT, Endpoint, render, SEED, instances, save
import transport


def main():
    transport.prepare_runtime();bodies=[]
    class Mock(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));bodies.append(body)
            obs=json.loads(body['messages'][1]['content'])
            if obs['stage']=='branch':
                b=obs['branch_options'][0]
                a=dict(action='branch',branch_compound_id=b['compound_id'],exact_jumps=b['available_exact_jumps'][0],rationale='Test a valid branch.')
            else:a=dict(action='assay',compound_id=obs['available_choices'][0]['compound_id'],rationale='Test the selected endpoint.')
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
            chunks=[dict(model=transport.MODEL,choices=[dict(index=0,delta=dict(role='assistant',
                reasoning_content='PRIVATE_REASONING_SENTINEL',content=json.dumps(a)),finish_reason=None)]),
                dict(model=transport.MODEL,choices=[dict(index=0,delta={},finish_reason='stop')],
                     usage=dict(prompt_tokens=100,completion_tokens=40,total_tokens=140))]
            for c in chunks:self.wfile.write(('data: '+json.dumps(c)+'\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')
    server=ThreadingHTTPServer(('127.0.0.1',0),Mock)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    endpoint=Endpoint();item=instances(1,201000000,10)[0]
    url=f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
    try:
        result=asyncio.run(endpoint.episode(item,render(SEED),scope='audit/episodes',mock_endpoint=url))
        assert len(bodies)==14 and result['result']['measurements']==8
        for body,t in zip(bodies,result['trace']):
            assert body['model']==transport.MODEL and not body['tools']
            assert [m['role'] for m in body['messages']]==['system','user']
            assert json.loads(body['messages'][1]['content'])==t['observation']
            assert body['messages'][0]['content']==render(SEED,10)
            for bad in ['PRIVATE_REASONING_SENTINEL','AGENTS.md','Global compute access','offline-test-credential']:
                assert bad not in json.dumps(body)
            assert 'reasoning_effort' not in body and 'enable_thinking' not in body
        again=asyncio.run(endpoint.episode(item,render(SEED),scope='audit/episodes',mock_endpoint=url))
        assert again==result and len(bodies)==14
        save(ROOT/'audit/result.json',dict(status='PASS',requests=14,live_model_calls=0,
            fresh_thread_every_decision=True,full_state_preserved=True,private_reasoning_not_replayed=True,
            saved_calls_replayed_without_provider=True,budget_and_legal_actions=True))
        print('PASS: fourteen real-SDK mock decisions; correct 10% budget through terminal state, full public state, no reasoning replay and disk resume.')
    finally:
        save(ROOT/'audit/qwen-wire-bodies.json',bodies);server.shutdown();server.server_close()


if __name__=='__main__':main()
