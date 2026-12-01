"""GPU inference worker; per-episode/per-decision RNG and frozen task replay."""
import argparse
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import boto3
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor
from peft import PeftModel
from common import HERE, read, save, digest, canonical, seed_for, load_panel, observation, shaped_score, replay, SYSTEM, Episode
from environment import InvalidAction, parse


class LaneSampler(LogitsProcessor):
    """Categorical sampling via standard torch, with independent lane generators.

    HF receives one-hot permitted logits, so its greedy selection executes the
    categorical draw made here. No top-k/top-p filtering or reward shaping occurs.
    """
    def __init__(self,seeds,device):
        self.generators=[torch.Generator(device=device).manual_seed(s) for s in seeds]
        self.logps=[];self.tokens=[]

    def __call__(self,input_ids,scores):
        lp=torch.log_softmax(scores.float(),dim=-1)
        token=torch.cat([torch.multinomial(lp[i].exp(),1,generator=g) for i,g in enumerate(self.generators)])
        self.tokens.append(token.detach());self.logps.append(lp.gather(1,token[:,None]).squeeze(1).detach())
        return torch.full_like(scores,-torch.inf).scatter_(1,token[:,None],0.)


class Policy:
    def __init__(self,root):
        self.root=root;self.rows,self.data=load_panel()
        spec=read(HERE/'model.json')
        self.tokenizer=AutoTokenizer.from_pretrained(spec['model_id'],revision=spec['revision'])
        self.tokenizer.pad_token_id=self.tokenizer.eos_token_id;self.tokenizer.padding_side='left'
        base=AutoModelForCausalLM.from_pretrained(spec['model_id'],revision=spec['revision'],
            dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':0})
        self.model=PeftModel.from_pretrained(base,str(root/'original-adapter'),adapter_name='original',is_trainable=False)
        self.model.eval();self.loaded={'original'}
        self.gc=GenerationConfig(do_sample=False,max_new_tokens=4096,use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,eos_token_id=self.tokenizer.eos_token_id)

    def context(self,adapter):
        if adapter=='off': return self.model.disable_adapter()
        if adapter not in self.loaded:
            assert adapter in ('shaped-020','shaped-050','shaped-100')
            milestone=adapter.split('-')[1]
            self.model.load_adapter(str(self.root/'training/snapshots'/f'updates-{milestone}'/'adapter'),adapter_name=adapter,is_trainable=False)
            self.loaded.add(adapter)
        self.model.set_adapter(adapter);self.model.eval()
        return contextlib.nullcontext()

    @torch.inference_mode()
    def generate(self,observations,seeds,adapter,strategy=SYSTEM,max_tokens=None):
        messages=[[dict(role='system',content=strategy),dict(role='user',content=canonical(o))] for o in observations]
        rendered_prompts=[self.tokenizer.apply_chat_template(m,tokenize=True,add_generation_prompt=True,enable_thinking=True) for m in messages]
        prompts=[p if isinstance(p,list) else p['input_ids'] for p in rendered_prompts]
        for prompt,obs in zip(prompts,observations):
            rendered=self.tokenizer.decode(prompt,skip_special_tokens=False)
            assert canonical(obs) in rendered and strategy in rendered,'Provider template omitted public input'
        assert all(len(p)+4096<=32768 for p in prompts),'Full public observation exceeds context guard'
        inputs=self.tokenizer.pad({'input_ids':prompts},padding=True,return_tensors='pt').to(self.model.device)
        sampler=LaneSampler(seeds,self.model.device);width=inputs['input_ids'].shape[1]
        started=time.monotonic()
        with self.context(adapter):
            generated=self.model.generate(**inputs,generation_config=self.gc,logits_processor=[sampler],
                                          **({} if max_tokens is None else {'max_new_tokens':max_tokens}))[:,width:]
        ids=generated.cpu().tolist();logps=torch.stack(sampler.logps,1).cpu().tolist()
        sampled=torch.stack(sampler.tokens,1).cpu().tolist();records=[]
        for i,tokens in enumerate(ids):
            ended=self.tokenizer.eos_token_id in tokens
            if ended:tokens=tokens[:tokens.index(self.tokenizer.eos_token_id)+1]
            assert tokens==sampled[i][:len(tokens)]
            records.append(dict(messages=messages[i],input_ids=prompts[i],output_ids=tokens,
                sampling_logps=logps[i][:len(tokens)],text=self.tokenizer.decode(tokens,skip_special_tokens=True),
                ended_with_eos=ended,observation=observations[i],sampling_seed=seeds[i],adapter=adapter,
                batch_size=len(prompts),batch_seconds=time.monotonic()-started))
        return records

    def rollouts(self,request,directory):
        items=request['items'];adapter=request['adapter'];contract=request['contract'];strategy=request.get('strategy',SYSTEM)
        episodes=[Episode(self.rows[x['environment_id']],self.data[x['environment_id']]) for x in items]
        traces=[[] for _ in items];feedback=[[] for _ in items];rejected=[0]*len(items)
        while any(not ep.terminal for ep in episodes):
            active=[i for i,ep in enumerate(episodes) if not ep.terminal]
            obs=[observation(episodes[i],feedback[i],contract) for i in active]
            seeds=[seed_for(items[i]['seed'],len(traces[i])) for i in active]
            records=self.generate(obs,seeds,adapter,strategy)
            for i,record in zip(active,records):
                ep=episodes[i];record['turn']=len(traces[i]);record['lane']=i
                if not record['ended_with_eos']:record['error']='output_limit';ep.ending='output_limit'
                else:
                    try:
                        action=parse(record['text']);ep.step(action);record['action']=action;rejected[i]=0;feedback[i]=[]
                    except InvalidAction as exc:
                        rejected[i]+=1;record['error']=str(exc)
                        feedback[i].append(dict(error=str(exc),remaining_corrections=3-rejected[i]))
                        if rejected[i]==3:ep.ending='protocol_failure'
                traces[i].append(record);save(directory/f'lane-{i:02d}'/f'turn-{record["turn"]:03d}.json',record)
        outputs=[]
        for i,(item,ep,trace) in enumerate(zip(items,episodes,traces)):
            result=dict(item=item,adapter=adapter,contract=contract,**shaped_score(ep),
                        turns=len(trace),output_tokens=sum(len(t['output_ids']) for t in trace))
            replay(item,result,trace,contract)
            save(directory/f'lane-{i:02d}'/'result.json',result)
            # Full public traces are suitable for the GEPA reviewer; no unmeasured labels.
            public=[dict(observation=t['observation'],response=t['text'],action=t.get('action'),error=t.get('error')) for t in trace]
            outputs.append(dict(result=result,trace=public))
        return dict(outputs=outputs,replay_passed=True)

    def probe(self,directory):
        items=list(self.rows)[:5]
        obs=[observation(Episode(self.rows[k],self.data[k]),[],'binary') for k in items]
        seeds=[seed_for(101+i,0) for i in range(5)]
        a=self.generate(obs,seeds,'off',max_tokens=64)
        b=self.generate(obs,seeds,'off',max_tokens=64)
        assert [r['output_ids'] for r in a]==[r['output_ids'] for r in b]
        assert [r['sampling_logps'] for r in a]==[r['sampling_logps'] for r in b]
        # Adapter switching must not contaminate subsequent base inference.
        c=self.generate(obs,seeds,'original',max_tokens=64)
        d=self.generate(obs,seeds,'off',max_tokens=64)
        assert [r['output_ids'] for r in a]==[r['output_ids'] for r in d]
        save(directory/'probe-records.json',dict(off=a,off_repeat=b,on=c,off_after_on=d))
        return dict(status='passed',repeat_identical=True,disable_after_enable_identical=True,
                    peak_cuda_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name())


def main():
    p=argparse.ArgumentParser();p.add_argument('--prefix',required=True);p.add_argument('--root',type=Path,required=True)
    args=p.parse_args();root=args.root;bucket,key=args.prefix.removeprefix('s3://').split('/',1)
    torch.set_num_threads(min(8,os.cpu_count() or 1))
    s3=boto3.client('s3',region_name='us-east-1');policy=Policy(root);results=root/'results'
    probe=policy.probe(results);save(results/'probe.json',probe)
    def sync():
        subprocess.run(['aws','s3','sync',str(results),args.prefix+'/results/','--only-show-errors'],check=True)
    sync();s3.put_object(Bucket=bucket,Key=key+'/ready.json',Body=json.dumps(probe).encode())
    print(json.dumps(dict(event='ready',**probe)),flush=True)
    last_job=time.monotonic()
    while True:
        timer=dict(line.split('=',1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
        if int(timer['USEC'])/1e6-time.time()<900:raise TimeoutError('Saving before bounded instance shutdown')
        response=s3.list_objects_v2(Bucket=bucket,Prefix=key+'/queue/')
        pending=[]
        for obj in response.get('Contents',[]):
            if not obj['Key'].endswith('.json'):continue
            jobid=Path(obj['Key']).stem
            try:s3.head_object(Bucket=bucket,Key=key+'/responses/'+jobid+'.json')
            except s3.exceptions.ClientError as exc:
                if exc.response['Error']['Code'] not in ['404','NoSuchKey','NotFound']:raise
                pending.append((obj['LastModified'],obj['Key'],jobid))
        if not pending:
            if time.monotonic()-last_job>1800:raise TimeoutError('No controller work for 30 minutes')
            time.sleep(3);continue
        _,request_key,jobid=min(pending)
        request=json.loads(s3.get_object(Bucket=bucket,Key=request_key)['Body'].read())
        assert hashlib.sha256(canonical(request).encode()).hexdigest()==jobid
        folder=results/'jobs'/jobid
        if folder.exists():folder.rename(folder.with_name(jobid+'-interrupted-'+str(time.time_ns())))
        folder.mkdir(parents=True);save(folder/'request.json',request)
        try:
            if request['op']=='rollout': answer=policy.rollouts(request,folder)
            elif request['op']=='train':
                del policy;gc.collect();torch.cuda.empty_cache()
                from shaped_train import run_training
                answer=run_training(root,request['target_updates'])
                policy=Policy(root)
            elif request['op']=='finish_training':
                # Finish the predeclared schedule on the GPU even if the Mac
                # disconnects or its local AWS login expires while polling.
                answer=dict(milestones=[])
                for target in (50,100):
                    del policy;gc.collect();torch.cuda.empty_cache()
                    from shaped_train import run_training
                    training=run_training(root,target)
                    assert training['status']=='complete',training
                    policy=Policy(root);outputs=[]
                    stage=folder/f'updates-{target:03d}'
                    for offset in range(0,len(request['items']),8):
                        batch=dict(op='rollout',items=request['items'][offset:offset+8],
                            adapter=f'shaped-{target:03d}',contract='shaped',strategy=request['strategy'])
                        outputs.extend(policy.rollouts(batch,stage/f'batch-{offset:03d}')['outputs'])
                        sync()
                    milestone=dict(target_updates=target,training=training,outputs=outputs)
                    save(stage/'summary.json',milestone);answer['milestones'].append(milestone);sync()
            elif request['op']=='stop':
                answer=dict(status='stopped');save(folder/'answer.json',answer);sync()
                s3.put_object(Bucket=bucket,Key=key+'/responses/'+jobid+'.json',Body=canonical(answer).encode());break
            else:raise ValueError('Unsupported request operation: '+request['op'])
            save(folder/'answer.json',answer);sync()
            s3.put_object(Bucket=bucket,Key=key+'/responses/'+jobid+'.json',Body=canonical(answer).encode())
            print(json.dumps(dict(event='request_complete',id=jobid,episodes=len(answer.get('outputs',[])))),flush=True)
            last_job=time.monotonic()
            if request['op']=='finish_training':break
        except BaseException as exc:
            failure=dict(error=type(exc).__name__,message=str(exc));save(folder/'failure.json',failure);sync()
            s3.put_object(Bucket=bucket,Key=key+'/failures/'+jobid+'.json',Body=canonical(failure).encode());raise


if __name__=='__main__':main()
