"""Keep paired gradient timings separate from the numerical GPU probes."""
import asyncio
import subprocess
import time

import benchmark


async def main():
    targets={74754:'source/reproducibility.py',74755:'source/integration.py --stage full'}
    print('Waiting for numerical probes to close before isolated paired timings',flush=True)
    while True:
        active=[]
        for pid,expected in targets.items():
            value=subprocess.run(['ps','-p',str(pid),'-o','stat=,command='],capture_output=True,text=True).stdout.strip()
            if value and not value.split()[0].startswith('Z') and expected in value:active.append(pid)
        if not active:break
        benchmark.save(benchmark.ROOT/'timing/wait-status.json',dict(numerical_probe_pids=active,checked_at=time.time()))
        await asyncio.sleep(5)
    for relative in ['full-update/report.json','reproducibility/report.json','rollback/report.json','collection/report.json']:
        assert (benchmark.ROOT/relative).exists(),f'Numerical probe did not finish: {relative}'
    assert len(benchmark.read(benchmark.ROOT/'reproducibility/report.json')['comparisons'])==2
    print('Numerical probes closed; starting paired timings',flush=True)
    await benchmark.main('timing')


if __name__=='__main__':asyncio.run(main())
