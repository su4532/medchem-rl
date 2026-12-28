"""Offline rehearsal of the verifier on all original paired seeds."""
from evaluate import *
async def check():
    plan,cases=setup()
    for name in POLICIES:
        b=backend(.05)
        rows=[]
        for label in plan['heldout']:
            saved=read(path(name,False)/label/'summary.json')
            assert saved['policy']==POLICIES[name]
            for i in range(8):
                rows.append(await replay(b,plan,cases,name,label,i,False))
            assert math.isclose(stats(rows[-8:])['recall'],saved['mean_recall_percent'],abs_tol=1e-9)
            print(name,label,len(rows),flush=True)
        assert stats(rows)['generated']==plan['reference_tokens'][name]
        print(stats(rows))
asyncio.run(check())
