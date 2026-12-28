"""A shorter TTL only for superseded intermediate checkpoints in this experiment."""
from shared import ROOT,read,save,tinker
import time
TTL=3600
def scheduled(out,state,owned):
    assert out in (ROOT/'stage1',ROOT/'stage2',ROOT/'main')
    assert state==read(out/'resume.json') and state['checkpoint']==read(out/state['committed'][-1]/'metrics.json')['checkpoint']
    names={r['path'] for r in owned if not r['deleted'] and r['kind']=='state'}
    assert state['checkpoint'] in names
    for rel in state['committed'][:-1]:
        m=read(out/rel/'metrics.json')
        step=m['updates']
        if not m['signal'] or step%5==0 or step in (454,458) or step>=state['updates']:continue
        path=m['checkpoint']
        assert 450<step<500 and path in names and path!=state['checkpoint']
        stage={'stage1':1,'stage2':2,'main':3}[out.name]
        assert path==f"tinker://{m['session']}/weights/repeat40-s{stage}-{step}"
        yield path

async def retire(out,state,b):
    record=out/'retention.json'
    seen=read(record) if record.exists() else {}
    for path in scheduled(out,state,b.owned):
        if path in seen:continue
        if (ROOT/'STOP').exists():raise RuntimeError('Stopped')
        await b.meter.wait(tinker.RestClient().set_checkpoint_ttl_from_tinker_path(path,TTL))
        seen[path]=dict(at=time.time(),ttl_seconds=TTL,successor=state['checkpoint'])
        save(record,seen)
