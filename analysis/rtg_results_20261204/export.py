"""Publish compact result snapshots; read-only toward frozen/live experiment data."""
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
RESULTS=Path('/home/adityashah/cluster-results/local/medchem-rl')
FIELDS=['phase','arm','environment_id','seed','elite_count','elite_recovered','elite_recall_percent',
        'starting_elite_recall_percent','within_episode_recall_change_pp','training_reward','elite_training_reward',
        'auxiliary_reward','pactivity_gain','measurements','total_budget','termination','turns','output_tokens']


def read(p):return json.loads(p.read_text())


def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)


def copy_json(src,dest):
    if src.exists():write(dest,read(src))


def episodes(src,dest,pattern):
    records=[]
    for p in sorted(src.glob(pattern)):
        r=read(p);rel=p.relative_to(src).parts
        records.append(dict(phase=rel[0],arm=rel[1] if len(rel)>4 else '',**{k:r[k] for k in FIELDS if k in r}))
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=FIELDS,extrasaction='ignore',lineterminator='\n')
    writer.writeheader();writer.writerows(records)
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.csv.tmp');tmp.write_text(stream.getvalue());tmp.replace(dest)
    return len(records)


def stable_plot(src,dest):
    if not src.exists():return
    data=src.read_bytes()
    # A plot can be replaced while the live supervisor writes it; skip partial images.
    from PIL import Image
    try:Image.open(io.BytesIO(data)).verify()
    except Exception:return
    if hashlib.sha256(src.read_bytes()).digest()!=hashlib.sha256(data).digest():return
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)


def run_summary(src,dest):
    for name in ['progress','best','report','promotion','configuration','training-schedule']:
        copy_json(src/f'{name}.json',dest/f'{name}.json')
    metrics=[]
    for p in sorted((src/'training').glob('group-*/metrics.json')):
        m=read(p);row={k:m[k] for k in ['group','environment_id','rewards','optimizer_step','zero_reward_group','updates','checkpoint'] if k in m}
        optimizer=p.parent/'optimizer.json'
        if optimizer.exists():row['optimizer_metrics']=read(optimizer).get('metrics',{})
        metrics.append(row)
    write(dest/'training-metrics.json',metrics)
    for folder in sorted((src/'evaluations').glob('*')):
        if (folder/'summary.json').exists():
            for name in ['summary','receipt','cache-provenance']:
                copy_json(folder/f'{name}.json',dest/'evaluations'/folder.name/f'{name}.json')
    episodes(src/'evaluations',dest/'evaluation-episodes.csv','*/*/sample-*/result.json')


def main():
    confirmation=RESULTS/'rtg-confirmation-20261203'
    for phase in ['validation','test']:
        for name in ['comparison.json','episodes.csv']:
            src=confirmation/phase/name;dest=HERE/'original-five-seed'/phase/name
            if src.exists():dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
    for name in ['decision','seed-variance']:
        copy_json(confirmation/f'{name}.json',HERE/'original-five-seed'/f'{name}.json')
    stable_plot(confirmation/'confirmation.png',HERE/'original-five-seed/confirmation.png')
    run_summary(RESULTS/'rtg-full-20261203/full',HERE/'original-full-training')
    sweep=RESULTS/'rtg-sweep-20261204';dest=HERE/'sweep'
    for name in ['monitor','ranking','diagnostics','selected','decision']:
        copy_json(sweep/f'{name}.json',dest/f'{name}.json')
    copy_json(sweep/'allowance-control/comparison.json',dest/'allowance-control/comparison.json')
    episodes(sweep/'allowance-control/evaluations',dest/'allowance-control/episodes.csv','*/*/sample-*/result.json')
    stable_plot(sweep/'comparison.png',dest/'comparison.png')
    for src in sorted((sweep/'screens').glob('*')):run_summary(src,dest/'screens'/src.name)
    for src in sorted((sweep/'promotion').glob('*')):
        if (src/'progress.json').exists():run_summary(src,dest/'promotion'/src.name)
    for phase in ['confirmation','new-holdout']:
        copy_json(sweep/phase/'comparison.json',dest/phase/'comparison.json')
        if (sweep/phase/'complete.json').exists():episodes(sweep/phase,dest/phase/'episodes.csv','*/*/sample-*/result.json')
    priority=RESULTS/'rtg-priority-20261205';pdest=HERE/'priority'
    for name in ['monitor','takeover','replication-comparison','decision']:
        copy_json(priority/f'{name}.json',pdest/f'{name}.json')
    for phase in ['early-confirmation','final-confirmation','new-holdout']:
        for name in ['comparison','bonus-vs-elite-only']:
            copy_json(priority/phase/f'{name}.json',pdest/phase/f'{name}.json')
        for arm in (priority/phase).glob('*'):
            if arm.is_dir():
                for name in ['summary','receipt']:
                    copy_json(arm/f'{name}.json',pdest/phase/arm.name/f'{name}.json')
        if (priority/phase).exists():episodes(priority/phase,pdest/phase/'episodes.csv','*/*/sample-*/result.json')
    for name in ['replication-8-campaigns','full-pass']:
        if (priority/name/'progress.json').exists():run_summary(priority/name,pdest/name)
    for name in ['comparison','monitor','experiment']:
        copy_json(priority/'cheap-controls'/f'{name}.json',pdest/'cheap-controls'/f'{name}.json')
    stable_plot(priority/'cheap-controls/controls.png',pdest/'cheap-controls/controls.png')
    write(HERE/'snapshot.json',dict(active_monitor=str(priority/'monitor.json'),exported_at=datetime.now(timezone.utc).isoformat(),
        sources=dict(original_full_training=str(RESULTS/'rtg-full-20261203/full'),original_confirmation=str(confirmation),sweep=str(sweep)),
        scope='Compact researcher-facing snapshot. Live progress and partial episode CSVs are not completed evaluation results. Completed comparison/summary JSON is authoritative; frozen source and full wire evidence remain in source result folders. One training seed; rollout seed variation does not measure training seed variation.'))
    print('Exported compact results to',HERE)


if __name__=='__main__':main()
