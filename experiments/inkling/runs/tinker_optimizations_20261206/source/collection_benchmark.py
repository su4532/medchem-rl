"""Fixed-snapshot single-decision transport microbenchmark, not off-policy RL."""
import asyncio
from pathlib import Path
import statistics
import sys
import time

import tinker
from benchmark import ROOT,read,save,legacy
sys.path.insert(0,str(ROOT.parents[3]/'harness'))
from tinker_rollout_queue import Request,collect


async def main():
    plan=read(ROOT/'plan.json');source=Path(plan['source_run']);mapping=read(source/'results/sampler-paths.json');snapshot=mapping[plan['checkpoint']]
    rows=[x for chunk in plan['chunks'] for x in chunk];indices=[round(i*(len(rows)-1)/7) for i in range(8)]
    records=[read(ROOT/rows[i]['file']) for i in indices]
    payload=[dict(prompt=tinker.ModelInput.from_ints(r['input_ids']),num_samples=1,sampling_params=tinker.SamplingParams(**r['sampling_params'])) for r in records]
    service=tinker.ServiceClient(display_name='Medchem fixed-snapshot collection benchmark');measurements=[];ok=False
    try:
        client=await service.create_sampling_client(model_path=snapshot)
        async def sample(value):return await client.sample(**value)
        for repeat,order in enumerate([['existing_gather','producer_consumer'],['producer_consumer','existing_gather'],['existing_gather','producer_consumer'],['producer_consumer','existing_gather']]):
            outputs={}
            for arm in order:
                start=time.perf_counter()
                if arm=='existing_gather':results=await asyncio.gather(*(sample(x) for x in payload))
                else:results=await collect([Request(i,plan['checkpoint'],x) for i,x in enumerate(payload)],sample,plan['checkpoint'],8)
                elapsed=time.perf_counter()-start;outputs[arm]=[r.sequences[0].tokens for r in results]
                save(ROOT/'collection'/f'{repeat}-{arm}.json',dict(seconds=elapsed,responses=[legacy.sample_json(r) for r in results]))
                measurements.append(dict(repeat=repeat,arm=arm,seconds=elapsed));print('COLLECTION',repeat,arm,elapsed,flush=True)
            matches=[a==b for a,b in zip(outputs['existing_gather'],outputs['producer_consumer'],strict=True)]
            save(ROOT/'collection'/f'{repeat}-comparison.json',dict(identical_token_sequences=matches))
        medians={arm:statistics.median(x['seconds'] for x in measurements if x['arm']==arm) for arm in ['existing_gather','producer_consumer']}
        identical=all(all(read(ROOT/'collection'/f'{i}-comparison.json')['identical_token_sequences']) for i in range(4))
        report=dict(measurements=measurements,median_seconds=medians,speedup=medians['existing_gather']/medians['producer_consumer'],identical_token_sequences=identical,
                    scope='Eight immutable saved prompts per trial, original sampling settings/seeds, same frozen snapshot, concurrency eight in both arms. Single-decision transport only, not complete environment rollouts.',
                    full_async_training_gate='Not eligible for exact on-policy promotion: generating the next update group before publication of that next policy necessarily uses stale weights. Strict policy-version validation rejects it.')
        save(ROOT/'collection/report.json',report);print('COLLECTION REPORT',report,flush=True);ok=True
    finally:await service.close('success' if ok else 'errored')


if __name__=='__main__':asyncio.run(main())
