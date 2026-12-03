"""Create a separate full-epoch continuation from the committed pilot checkpoint.

Parent artifacts remain immutable. Large completed traces are hard-linked on the
same filesystem; atomic writes in the runner replace only the new directory's
links. The pending attempt is archived by Experiment, then replayed against a
fresh client restored from the LAST COMMITTED optimizer checkpoint.
"""
import argparse
import json
import os
from pathlib import Path
import shutil

from environment import digest, save
from train import ROOT, read, load_panel


def bootstrap(parent,output):
    if output.exists():raise FileExistsError('Continuation directory already exists')
    old=read(parent/'experiment.json');progress=read(parent/'progress.json')
    config=read(ROOT/'multicampaign.json')
    for key in ['model','contract','assay_budget_percent','group_size','gamma','effort','rank','learning_rate',
                'loss_divisor','temperature','top_p','top_k','max_new_tokens','max_sequence_tokens','seed']:
        if old['configuration'][key]!=config[key]:raise ValueError('Parent policy contract differs: '+key)
    if old['panel_manifest_sha256']!=digest(ROOT/'panel/manifest.json') or old['splits_sha256']!=digest(ROOT/'panel/splits.json'):
        raise ValueError('Parent data/split mismatch')
    expected_source=ROOT.parent/'rl_rtg_multicampaign_20261202_v2/source'
    for name,expected in old['sources'].items():
        if digest(expected_source/name)!=expected:raise ValueError('Frozen parent source drift: '+name)
    if progress['updates']!=5 or progress['completed_groups']!=5:raise ValueError('Unexpected committed parent progress')
    checkpoint=progress['checkpoint']
    last=read(parent/'training/group-004/metrics.json')
    if last['checkpoint']!=checkpoint or last['updates']!=5:raise ValueError('Committed checkpoint receipt mismatch')
    pending=read(parent/'pending-update.json')
    if pending['group']!=5 or pending['previous_checkpoint']!=checkpoint:raise ValueError('Unexpected pending attempt')
    for index in range(5):
        folder=parent/'training'/f'group-{index:03d}'
        if not read(folder/'likelihood-audit.json')['pass_guard']:raise ValueError('Parent likelihood audit failed')
        if read(folder/'optimizer.json')['metrics']['unclipped_grad_l2:mean']<=0:raise ValueError('Invalid committed parent gradient')
    rows,pools,splits=load_panel(ROOT/'panel')
    completed=[read(parent/'training'/f'group-{i:03d}'/'metrics.json')['environment_id'] for i in range(5)]
    if not set(completed)<=set(splits['train']):raise ValueError('Parent training split mismatch')
    output.mkdir(parents=True)
    for name in ['training','evaluations','offline']:
        shutil.copytree(parent/name,output/name,copy_function=os.link)
    preflight=read(parent/'offline/preflight.json')
    preflight['caps']={k:config[k] for k in ['max_groups','target_updates','max_sample_calls','max_completion_tokens','wall_hours']}
    preflight['inherited_controls']=dict(parent_preflight_sha256=digest(parent/'offline/preflight.json'),
        note='Identical frozen inputs and offline baseline seeds/repeats; reused controls; full-run limits updated by explicit user authorization.')
    save(output/'offline/preflight.json',preflight)
    for name in ['progress.json','usage.json','sampler-paths.json','pending-update.json','best.json']:
        shutil.copyfile(parent/name,output/name)
    progress.update(status='running');progress.pop('cap_reason',None);save(output/'progress.json',progress)
    save(output/'continuation.json',dict(parent=str(parent),parent_experiment_sha256=digest(parent/'experiment.json'),
        restore_checkpoint=checkpoint,committed_updates=5,committed_groups=5,
        discarded_uncommitted_attempt=pending,
        recovery='Fresh client restores immutable checkpoint weights AND optimizer; previous tentative remote state is not resumed.',
        reused_completed_rollouts='Five committed groups plus eight group-005 rollouts; cached requests replay with original seeds and policy identity.',
        inherited_usage=read(parent/'usage.json'),
        authorization='User explicitly requested full training without the small pilot limits.'))
    print(json.dumps(dict(output=str(output),checkpoint=checkpoint,committed_updates=5)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--parent',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();bootstrap(args.parent,args.output)
