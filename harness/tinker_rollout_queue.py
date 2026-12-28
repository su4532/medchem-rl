"""Experimental bounded collector; fixed-policy groups stay ordered and intact."""
import asyncio
from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    index:int
    policy_version:str
    payload:object


async def collect(requests,sample,policy_version,concurrency):
    requests=list(requests)
    if [r.index for r in requests]!=list(range(len(requests))):raise ValueError('Requests must have stable consecutive indexes')
    if any(r.policy_version!=policy_version for r in requests):raise ValueError('Mixed or stale policy versions')
    if concurrency<1:raise ValueError('Concurrency must be positive')
    queue=asyncio.Queue(maxsize=concurrency)
    results=[None]*len(requests)
    async def producer():
        for request in requests:await queue.put(request)
        for _ in range(concurrency):await queue.put(None)
    async def worker():
        while True:
            request=await queue.get()
            if request is None:return
            results[request.index]=await sample(request.payload)
    tasks=[asyncio.create_task(producer())]+[asyncio.create_task(worker()) for _ in range(concurrency)]
    try:await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
        raise
    return results
