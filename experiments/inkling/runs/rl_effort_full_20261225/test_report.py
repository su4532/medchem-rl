"""Run report checks on PPO raw files in isolated scratch space, without service calls."""
from tempfile import TemporaryDirectory
import asyncio
from pathlib import Path
import evaluate as ev

async def rehearse():
    plan,cases=ev.setup()
    with TemporaryDirectory(dir=ev.ROOT) as tmp:
        ev.OUT=ev.ROOT=Path(tmp)
        ev.save(ev.ROOT/'evaluation-plan.json',dict(offline_fixture=True))
        ev.path=lambda name,new:ev.REF
        ev.paused=lambda:None
        ev.POLICIES['base']=ev.CK
        await ev.audit(plan,cases,dict(base=.05))
        report=ev.read(ev.OUT/'report.json')
        assert ev.read(ev.OUT/'VERIFIED')['replayed']==128
        assert report['ppo_minus_base_pp']['high']['macro_delta_pp']==0
        assert report['equal_spend_sensitivity']['high']['base']['tokens']==report['equal_spend_sensitivity']['high']['ppo']['tokens']
        print('Full context PPO raw replay and report test passed in temporary directory.')

if __name__=='__main__':asyncio.run(rehearse())
