"""Persistent episode evidence, strict split gates, and bounded public-only sampling."""
import asyncio
import contextlib
import hashlib
import os
import time
from pathlib import Path
from common import ROOT, canonical, digest, load_panel, messages, read, seed_for
from environment import Episode, InvalidAction, parse, save


class Limits(RuntimeError):
    pass


class Meter:
    def __init__(self,path,config,phase):
        self.path,self.config,self.phase=Path(path),config,phase
        if self.path.exists():
            self.value=read(self.path)
        else:
            self.value=dict(started=time.time(),calls=0,completion_tokens=0,reserved=0)
            save(self.path,self.value)
        # Any uncertain sample keeps its full reserved allowance on disk. No refund on crash.

    def check(self):
        if time.time() >= self.value['started']+3600*self.config[self.phase+'_wall_hours']:
            raise Limits('Original wall-time deadline reached')

    def reserve(self):
        self.check()
        c,v=self.config,self.value
        if v['calls'] >= c['max_'+self.phase+'_sample_calls']:
            raise Limits('SDK sample-invocation cap reached')
        if v['completion_tokens']+v['reserved']+c['max_new_tokens'] > c['max_'+self.phase+'_completion_tokens']:
            raise Limits('Completion-token reservation cap reached')
        v['calls']+=1;v['reserved']+=c['max_new_tokens'];save(self.path,v)

    def settle(self,tokens):
        v=self.value
        v['reserved']-=self.config['max_new_tokens'];v['completion_tokens']+=tokens;save(self.path,v)


class Workers:
    def __init__(self,config,run_dir):
        self.config,self.run_dir=config,run_dir
        default=ROOT.parent.parent/'.venv-tinker/bin/python'
        self.python=Path(os.environ.get('MEDCHEM_TINKER_PYTHON',str(default)))
        self.processes={}

    async def call(self,index,request):
        if index not in self.processes:
            log=(self.run_dir/f'worker-{index}.stderr.log').open('a')
            process=await asyncio.create_subprocess_exec(str(self.python),'-B',str(ROOT/'source/worker.py'),
                cwd=str(self.run_dir/'empty'),stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=log,
                limit=16*1024*1024)
            self.processes[index]=(process,log)
        p,_=self.processes[index]
        p.stdin.write((canonical(request)+'\n').encode());await p.stdin.drain()
        line=await asyncio.wait_for(p.stdout.readline(),self.config['sample_timeout_seconds']+180)
        if not line:
            raise RuntimeError('Sampling worker exited; inspect worker stderr and saved request')
        response=__import__('json').loads(line)
        if not response['ok']:
            raise RuntimeError('Sampling infrastructure interruption: '+response['error_type']+': '+response['error'])
        return response['result']

    async def close(self):
        for p,log in self.processes.values():
            if p.stdin:
                p.stdin.close()
            try:
                await asyncio.wait_for(p.wait(),35)
            except asyncio.TimeoutError:
                p.terminate()
                await p.wait()
            log.close()
        self.processes.clear()


class Endpoint:
    def __init__(self,config,run_dir,phase='search',fake=None):
        self.config,self.run_dir,self.phase,self.fake=config,Path(run_dir),phase,fake
        self.run_dir.mkdir(parents=True,exist_ok=True);(self.run_dir/'empty').mkdir(exist_ok=True)
        self.rows,self.data=load_panel();self.splits=read(ROOT/'panel/splits.json')
        self.meter=Meter(self.run_dir/'usage.json',config,phase)
        self.workers=Workers(config,self.run_dir)
        self.allowed=set(self.splits['test'] if phase=='test' else self.splits['train']+self.splits['validation'])

    async def episode(self,item,strategy,worker):
        eid=item['environment_id']
        if item['split'] not in (('test',) if self.phase=='test' else ('train','validation')) or eid not in self.allowed or eid not in self.splits[item['split']]:
            raise ValueError('Split gate rejected episode')
        key=hashlib.sha256(canonical(dict(item=item,strategy=strategy)).encode()).hexdigest()
        directory=self.run_dir/'episodes'/key
        if not directory.exists():
            if self.phase=='search':
                n=sum(1 for p in (self.run_dir/'episodes').glob('*') if p.is_dir())
                if n>=self.config['max_unique_search_episodes']:
                    raise Limits('Hard unique-episode cap reached')
            directory.mkdir(parents=True)
        ep=Episode(self.rows[eid],self.data[eid]);trace=[];feedback=[];rejected=0
        turn=0
        while not ep.terminal:
            if getattr(self,'batch_failure',None) is not None:
                raise RuntimeError('Batch stopped after a peer infrastructure failure')
            obs=ep.observation(feedback);obs['response_token_limit']=self.config['max_new_tokens']
            public=messages(obs,strategy)
            seed=seed_for(item['seed'],turn)%(2**31-1)
            request=dict(messages=public,seed=seed,config=self.config)
            path=directory/f'turn-{turn:03d}.json';pending=directory/f'pending-{turn:03d}.json'
            if path.exists():
                record=read(path)
                if record['request']!=request:
                    raise RuntimeError('Replay request drift')
            else:
                if pending.exists():
                    raise RuntimeError('Uncertain sampling request; inspect receipts before manual recovery; no blind retry')
                self.meter.reserve();save(pending,request)
                try:
                    remaining=self.meter.value['started']+3600*self.config[self.phase+'_wall_hours']-time.time()
                    response=await asyncio.wait_for(
                        self.fake(request) if self.fake else self.workers.call(worker,request),
                        max(.01,min(remaining,self.config['sample_timeout_seconds']+180)))
                except BaseException:
                    self.meter.settle(self.config['max_new_tokens'])
                    raise
                self.meter.settle(response['output_tokens'])
                record=dict(request=request,response=response)
                save(path,record);pending.unlink()
            response=record['response']
            entry=dict(observation=obs,response=response['text'],action=None,error=None)
            if not response['ended_with_eos']:
                ep.ending='output_limit';entry['error']='output_limit'
            else:
                try:
                    if response.get('parse_error'):
                        raise InvalidAction(response['parse_error'])
                    action=parse(response['text']);ep.step(action)
                    entry['action']=action;feedback=[];rejected=0
                except InvalidAction as exc:
                    rejected+=1;entry['error']=str(exc)
                    feedback.append(dict(error=str(exc),remaining_corrections=3-rejected))
                    if rejected==3:
                        ep.ending='protocol_failure'
            trace.append(entry);turn+=1
        result=dict(environment_id=eid,target=self.rows[eid]['target'],item=item,**ep.score())
        value=dict(result=result,trace=trace,public_final_ledger=ep.observation()['assay_history'])
        final=directory/'episode.json'
        if final.exists() and read(final)!=value:
            raise RuntimeError('Episode replay drift')
        save(final,value)
        return value

    async def batch(self,items,strategy):
        self.batch_failure=None
        available=asyncio.Queue()
        for i in range(self.config['concurrency']):
            available.put_nowait(i)
        async def one(item):
            index=await available.get()
            try:
                if self.batch_failure is not None:
                    raise RuntimeError('Queued episode not started after batch infrastructure failure')
                return await self.episode(item,strategy,index)
            except BaseException as exc:
                if self.batch_failure is None:
                    self.batch_failure=exc
                raise
            finally:
                available.put_nowait(index)
        try:
            results=await asyncio.gather(*(one(i) for i in items),return_exceptions=True)
            errors=[r for r in results if isinstance(r,BaseException)]
            if errors:
                raise self.batch_failure
            return results
        finally:
            await self.workers.close()

    def rollouts(self,items,strategy):
        return asyncio.run(self.batch(items,strategy))
