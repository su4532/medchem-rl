from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'rl_overfit_p2x3_bonus30_20261206_50updates'


def read(path):return json.loads(path.read_text())
def save(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    if (ROOT/'plan.json').exists():raise FileExistsError('Prepared benchmark already exists')
    config=read(SOURCE/'configuration.json');folder=SOURCE/'results/training/group-002';credit=read(folder/'credit.json')
    rows=[]
    for lane,turns in enumerate(credit['turns']):
        for turn in turns:
            if turn['advantage']==0:continue
            path=folder/f'sample-{lane:02d}'/f"turn-{turn['turn']:03d}.json";record=read(path)
            rows.append(dict(path=str(path),advantage=turn['advantage'],tokens=len(record['input_ids'])+len(record['output_ids'])-1,
                             behavior_version=record['behavior_version']))
    assert len({r['behavior_version'] for r in rows})==1
    chunks=[];chunk=[];tokens=0
    for row in rows:
        if chunk and (tokens+row['tokens']>config['backward_token_budget'] or len(chunk)>=config['backward_max_records']):
            chunks.append(chunk);chunk=[];tokens=0
        chunk.append(row);tokens+=row['tokens']
    if chunk:chunks.append(chunk)
    indexes=sorted({0,len(chunks)//3,2*len(chunks)//3,len(chunks)-1})
    short=[min((r for r in rows if r['advantage']*sign>0),key=lambda r:r['tokens']) for sign in [-1,1]]
    selected=[chunks[i] for i in indexes]
    assert any(r['advantage']>0 for c in selected for r in c) and any(r['advantage']<0 for c in selected for r in c)
    files={}
    for row in [r for chunk in selected for r in chunk]+short:
        if row['path'] not in files:
            raw=Path(row['path']).read_bytes();name=f'record-{len(files):03d}.json';target=ROOT/'private/records'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
            files[row['path']]=dict(file=str(target.relative_to(ROOT)),source_file=row['path'],sha256=hashlib.sha256(raw).hexdigest())
    def item(row):return dict(files[row['path']],advantage=row['advantage'],tokens=row['tokens'])
    plan=dict(model=config['model'],checkpoint=rows[0]['behavior_version'],source_run=str(SOURCE),source_group=2,
              config=config,full_source_chunks=len(chunks),selected_chunk_indexes=indexes,
              chunks=[[item(r) for r in chunk] for chunk in selected],short=[item(r) for r in short],
              pipeline_depth=4,timing_repeats=4,
              numerical_tolerances=dict(loss_atol=1e-6,loss_rtol=1e-5,logprob_atol=2e-5,
                  gradient_norm_rtol=1e-4,adapter_max_abs=2e-7,adapter_update_relative_l2=1e-3),
              synthetic_ratios=[.7,.79,.81,1.,1.19,1.21,1.3],
              promotion_min_median_speedup=1.15,
              limitations=['No public raw parameter-gradient tensor API; validate local logprob gradients, server gradient norms and complete updated adapter tensors.',
                  'Async groups sampled before the next optimizer update are stale relative to that next policy; they cannot pass strict on-policy numerical-equivalence gating.'])
    save(ROOT/'plan.json',plan);print(json.dumps(dict(records=len(files),source_chunks=len(chunks),selected=indexes,
        tokens=[sum(r['tokens'] for r in c) for c in selected],short_tokens=[r['tokens'] for r in short],checkpoint=plan['checkpoint']),indent=2))


if __name__=='__main__':main()
