"""Exercise the complete scoring and marker code in scratch space without any model calls."""
from tempfile import TemporaryDirectory
import asyncio
from pathlib import Path
import evaluate as ev

async def rehearse():
    plan,cases=ev.setup()
    with TemporaryDirectory(dir=ev.ROOT) as tmp:
        ev.OUT=Path(tmp)
        ev.ROOT=Path(tmp)
        ev.save(ev.ROOT/'evaluation-plan.json',dict(offline_fixture=True))
        historical=ev.path
        ev.path=lambda name,new:historical(name,False)
        ev.paused=lambda:None
        await ev.audit(plan,cases,dict(base=.05))
        report=ev.read(ev.OUT/'report.json')
        assert ev.read(ev.OUT/'VERIFIED')['replayed']==192
        assert report['base_change']['macro_delta_pp']==0
        assert report['ppo_minus_base_pp']['high']==report['ppo_minus_base_pp']['original']
        assert len(report['panels'])==3
        assert all(report['equal_spend_sensitivity'][k]['base']['tokens']==report['equal_spend_sensitivity'][k]['ppo']['tokens'] for k in ['high','low'])
        print('Complete historical replay and report test passed in scratch space.')

if __name__=='__main__':asyncio.run(rehearse())
