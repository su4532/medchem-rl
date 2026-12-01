"""Bounded endpoint-only GEPA sanity check; frozen environment and upstream GEPA."""
import argparse
import asyncio
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
sys.path.append(str(ROOT.parent/'gepa_strategy_20261127'))
from gepa_strategy_20261127.controller import Adapter, render, SEED, REFLECTION, gepa
from gepa.utils.stop_condition import MaxCandidateProposalsStopper, TimeoutStopCondition
from common import load_panel, observation, shaped_score, seed_for, canonical, save, Episode
from environment import InvalidAction, parse
import reviewer
import transport


def instances(count,base):
    rows,_=load_panel()
    return [dict(environment_id=e,seed=base+i*1000+j,sample=j)
            for i,e in enumerate(rows) for j in range(count)]


class Endpoint:
    def __init__(self):self.rows,self.data=load_panel()

    async def episode(self,item,strategy,*,scope='episodes',mock_endpoint=None):
        key=hashlib.sha256(canonical(dict(item=item,strategy=strategy)).encode()).hexdigest()
        directory=ROOT/scope/key
        ep=Episode(self.rows[item['environment_id']],self.data[item['environment_id']])
        trace=[];feedback=[];rejected=0
        while not ep.terminal:
            obs=observation(ep,feedback,'shaped');obs['response_token_limit']=transport.MAX_TOKENS
            record=await transport.call(directory/f'turn-{len(trace):03d}',obs,strategy,
                seed_for(item['seed'],len(trace))%2147483647,mock_endpoint=mock_endpoint)
            t=dict(observation=obs,response='<think>'+record['reasoning']+'</think>'+record['text'],
                   action=None,error=None)
            try:
                t['action']=parse(record['text']);ep.step(t['action']);feedback=[];rejected=0
            except InvalidAction as exc:
                t['error']=str(exc);rejected+=1
                feedback.append(dict(error=str(exc),remaining_corrections=3-rejected))
                if rejected==3:ep.ending='protocol_failure'
            trace.append(t)
        value=dict(result=dict(item=item,adapter='off',contract='shaped',**shaped_score(ep)),trace=trace)
        save(directory/'episode.json',value)
        return value

    def rollouts(self,items,adapter,contract,strategy):
        assert adapter=='off' and contract=='shaped'
        async def batch():
            semaphore=asyncio.Semaphore(3)
            async def one(item):
                async with semaphore:return await self.episode(item,strategy)
            return await asyncio.gather(*(one(x) for x in items))
        return asyncio.run(batch())


def summarize(outputs):
    rs=[o['result'] for o in outputs];targets={}
    for env in sorted({r['item']['environment_id'] for r in rs}):
        v=[r for r in rs if r['item']['environment_id']==env]
        targets[env]=dict(rollouts=len(v),hits=sum(r['success'] for r in v),
                         pass_at_8=int(any(r['success'] for r in v)) if len(v)==8 else None)
    return dict(episodes=len(rs),hits=sum(r['success'] for r in rs),
        mean_gain=sum(r['pactivity_gain'] for r in rs)/len(rs),
        mean_reward=sum(r['training_reward'] for r in rs)/len(rs),per_target=targets)


def protocol():
    return dict(model=transport.MODEL,reviewer=reviewer.MODEL,reviewer_effort='low',
        reward='best exact pActivity gain + 5 * elite hit',max_proposals=5,max_metric_calls=100,
        train=instances(4,111000000),validation=instances(2,121000000),test=instances(8,131000000),
        temperature=.6,max_output_tokens=transport.MAX_TOKENS,concurrency=3,
        seed_semantics='Provider seed requested per decision; determinism not assumed; cached raw responses replayed.',
        history='Fresh SDK thread per decision; ledger and one-sentence rationale only.',
        limitation='Same five target environments and starts; no new-target or scaffold generalization.',
        instructions_excluded=True,versions={name:version(name) for name in ['openai-codex','jinja2','tokenizers','numpy']},
        gepa_version='0.1.4 (unchanged vendored upstream)',implementation_sha256={str(p.relative_to(ROOT.parent)):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'transport.py',ROOT/'reviewer.py',
                ROOT.parent/'gepa_strategy_20261127/controller.py',ROOT.parent/'gepa_strategy_20261127/source/environment.py',
                ROOT.parent/'gepa_strategy_20261127/source/common.py',ROOT.parent/'harness/pocket_qwen64_bridge.py',
                transport.TEMPLATE_ROOT/'official-chat-template.jinja',transport.TEMPLATE_ROOT/'official-tokenizer.json']},
        source_manifest_sha256=hashlib.sha256(
            (ROOT.parent/'gepa_strategy_20261127/source/panel/manifest.json').read_bytes()).hexdigest())


def run():
    import fcntl
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        expected=protocol();p=ROOT/'protocol.json'
        if p.exists():assert json.loads(p.read_text())==expected
        else:save(p,expected)
        assert json.loads((ROOT/'audit/result.json').read_text())['status']=='PASS'
        assert json.loads((ROOT/'audit/audit.json').read_text())['status']=='PASS'
        assert json.loads((ROOT/'probe/template-audit.json').read_text())['full_public_content_preserved']
        endpoint=Endpoint();reviewer.prepare_runtime();transport.prepare_runtime()
        started_path=ROOT/'started.json'
        if not started_path.exists():save(started_path,dict(unix=time.time(),deadline=time.time()+6*3600))
        deadline=json.loads(started_path.read_text())['deadline']
        best_path=ROOT/'best.json'
        if not best_path.exists():
            result=gepa.optimize(seed_candidate={'strategy':SEED},trainset=expected['train'],
                valset=expected['validation'],adapter=Adapter(endpoint,ROOT/'evaluation-events.jsonl'),
                reflection_lm=reviewer.Astra(),reflection_prompt_template=REFLECTION,
                reflection_minibatch_size=3,candidate_selection_strategy='pareto',module_selector='round_robin',
                skip_perfect_score=False,use_merge=False,max_metric_calls=100,
                stop_callbacks=[MaxCandidateProposalsStopper(5),TimeoutStopCondition(max(0,deadline-time.time()-3600))],
                run_dir=str(ROOT/'gepa-run'),cache_evaluation=True,seed=20261128,
                raise_on_exception=True,track_best_outputs=True,display_progress_bar=False)
            save(best_path,dict(candidate=result.best_candidate,best_idx=result.best_idx,
                candidates=result.candidates,val_aggregate_scores=result.val_aggregate_scores,
                total_metric_calls=result.total_metric_calls))
        best=json.loads(best_path.read_text())['candidate']['strategy']
        reports={}
        for label,strategy in [('baseline',SEED),('optimized',best)]:
            path=ROOT/'evaluations'/f'{label}.json'
            if path.exists():value=json.loads(path.read_text())
            else:
                outputs=endpoint.rollouts(expected['test'],'off','shaped',render(strategy))
                value=dict(strategy=strategy,outputs=outputs,**summarize(outputs));save(path,value)
            reports[label]={k:v for k,v in value.items() if k not in ('strategy','outputs')}
        save(ROOT/'complete.json',dict(status='complete',reports=reports))
        print(json.dumps(reports),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['run','probe']);a=p.parse_args()
    transport.prepare_runtime()
    if a.command=='probe':
        assert json.loads((ROOT/'audit/result.json').read_text())['status']=='PASS'
        endpoint=Endpoint();item=instances(1,141000000)[0]
        ep=Episode(endpoint.rows[item['environment_id']],endpoint.data[item['environment_id']])
        obs=observation(ep,[],'shaped');obs['response_token_limit']=transport.MAX_TOKENS
        r=asyncio.run(transport.call(ROOT/'probe',obs,render(SEED),141000000))
        action=parse(r['text']);ep.step(action)
        print(json.dumps(dict(status='PASS',action=action,usage=r['usage'],elapsed_seconds=r['elapsed_seconds'],
                             provider_seconds=r['provider_seconds'])),flush=True)
    else:run()


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        save(ROOT/'interruption.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise
