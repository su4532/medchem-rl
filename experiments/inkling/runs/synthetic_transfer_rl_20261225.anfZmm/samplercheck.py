from api import *
meta=read('tokens.json')
txt=read('access_check.json')['text']
ids=inp(txt)+meta['prefix']
check()
s=tinker.ServiceClient(display_name='Synthetic transfer | sampler action probe',user_metadata={'experiment':D.name})
try:
    sc=s.create_sampling_client(base_model=FREE)
    log('sampling_probe')
    for size in (3,180):
        opts=meta['options'][:size]
        prompt=tinker.ModelInput.from_ints(ids+[opts[0]])
        target=datum(ids,opts).loss_fn_inputs['target_tokens']
        params=tinker.SamplingParams(seed=314159,max_tokens=1,temperature=0.)
        start=time.monotonic()
        out=sc.sample(prompt=prompt,num_samples=1,sampling_params=params,include_prompt_logprobs=True,prompt_logprobs_last_n=1,target_prompt_logprobs=target).result(timeout=100)
        z=out.target_prompt_logprobs
        log('probe_sampled',size=size,elapsed=time.monotonic()-start,last=out.prompt_logprobs[-1],probs=z.tolist()[-1][:3])
        write(f'sample-check-{size}.json',dict(ids=ids,options=opts,values=z.tolist()[-1],last=out.prompt_logprobs[-1]))
except BaseException:
    s.close('errored').result(timeout=60);raise
else:
    s.close('success').result(timeout=60)
