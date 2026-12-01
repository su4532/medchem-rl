"""Preserve the live control's latest committed state in an independent session."""
import asyncio
import json
import time
from pathlib import Path
import tinker

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'rl_tinker_continue_20261128'
MODEL='thinkingmachines/Inkling-2-Mini:peft:65536:free'

def save(name,value):
    p=ROOT/name;tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)

async def main():
    assert not (ROOT/'bootstrap.json').exists()
    usage=(await tinker.AdminClient().get_current_checkpoint_storage_usage()).model_dump(mode='json')
    save('storage-before.json',usage)
    assert usage['effective_rate_usd_per_gigabyte_month']==0
    assert sum(x['checkpoint_count'] for x in usage['data'])<85
    assert sum(x['size_bytes'] for x in usage['data'])<80*1024**3
    caps=(await tinker.RestClient().get_server_capabilities()).model_dump(mode='json')
    save('capabilities.json',caps)
    assert MODEL in json.dumps(caps)
    p=json.loads((PARENT/'progress.json').read_text())
    save('capture-intent.json',dict(checkpoint=p['checkpoint'],updates=p['updates'],time=time.time()))
    service=tinker.ServiceClient(display_name='Medchem budget curriculum checkpoint capture')
    ok=False
    try:
        save('capture-session.json',dict(url=service.get_console_url()))
        training=await service.create_training_client_from_state_with_optimizer(p['checkpoint'])
        info=training.get_info().model_dump(mode='json')
        assert info['model_data']['model_name']==MODEL
        checkpoint=await training.save_state('budget-probe-bootstrap')
        save('bootstrap.json',dict(path=checkpoint.path,parent_checkpoint=p['checkpoint'],
             parent_updates=p['updates'],training_run_id=training.model_id,model_info=info,
             optimizer_preserved=True,new_optimizer_steps=0,created_at=time.time()))
        ok=True
        print(json.dumps(dict(captured_updates=p['updates'],path=checkpoint.path)),flush=True)
    finally:
        await service.close('success' if ok else 'errored')

if __name__=='__main__':asyncio.run(main())
