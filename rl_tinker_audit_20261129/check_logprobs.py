"""Read-only rescoring of saved outputs on the two existing free-model samplers."""
import asyncio, json, statistics, time
from pathlib import Path
import tinker

OUT=Path(__file__).resolve().parent
RUN=OUT.parent/'rl_tinker_fixed10pct_20261128'
read=lambda p:json.loads(p.read_text())

async def main():
    service=tinker.ServiceClient()
    paths={v:read(RUN/f'samplers/updates-{v}.json')['path'] for v in (100,200)}
    clients={v:await service.create_sampling_client(model_path=paths[v]) for v in paths}
    records=sorted((RUN/'results/train/group-037/sample-03').glob('turn-*.json'))
    records += [RUN/f'results/updates-100-new-07/sample-{lane:02d}/turn-{turn:03d}.json' for lane,turn in [(0,0),(0,1),(1,0),(1,1)]]
    semaphore=asyncio.Semaphore(4)
    rawdir=OUT/'logprob_records';rawdir.mkdir(exist_ok=True)
    manifest=dict(model=read(RUN/'configuration.json')['model'], samplers=paths, records=[str(p.relative_to(RUN)) for p in records],
                  method='compute_logprobs on saved input+output; only output tokens scored; no optimizer calls',start_time=time.time())
    (OUT/'logprob_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    async def score(i,path,version):
        output=rawdir/f'{i:02d}-updates-{version}.json'
        if output.exists():return read(output)['output_logprobs']
        r=read(path);p,c=r['input_ids'],r['output_ids']
        async with semaphore:
            lp=await clients[version].compute_logprobs(tinker.ModelInput.from_ints(p+c),prompt_logprobs_last_n=len(c))
        assert len(lp)==len(p+c) and all(x is not None for x in lp[-len(c):])
        values=lp[-len(c):]
        output.write_text(json.dumps(dict(record=str(path.relative_to(RUN)),sampler=paths[version],output_logprobs=values),indent=2)+'\n')
        print(json.dumps(dict(record=i,version=version,tokens=len(c))),flush=True)
        return values
    scored=await asyncio.gather(*(score(i,p,v) for i,p in enumerate(records) for v in (100,200)))
    results=[];all_deltas=[]
    for i,path in enumerate(records):
        a,b=scored[2*i:2*i+2];r=read(path);ds=[y-x for x,y in zip(a,b)];all_deltas.extend(ds)
        results.append(dict(record=str(path.relative_to(RUN)),action=r.get('action'),tokens=len(a),
            mean_abs_delta=statistics.mean(abs(d) for d in ds),mean_signed_delta=statistics.mean(ds),
            sequence_logprob_delta=sum(ds),max_abs_delta=max(abs(d) for d in ds),
            step100_vs_saved_mean_abs=statistics.mean(abs(x-y) for x,y in zip(a,r['sampling_logps'])) if r['behavior_version']==100 else None))
    summary=dict(records=len(records),tokens=len(all_deltas),changed_tokens=sum(d!=0 for d in all_deltas),
        mean_abs_logprob_delta=statistics.mean(abs(d) for d in all_deltas),max_abs_logprob_delta=max(abs(d) for d in all_deltas),results=results)
    (OUT/'logprob_comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},indent=2),flush=True)

asyncio.run(main())
