"""Reuse the parent's GRPO implementation, changing the explicit reward contract."""
import argparse
import json
import time
from pathlib import Path
import environment
import train_parent
from common import HERE, SHAPED_INSTRUCTIONS, shaped_score, read, save, digest


class ShapedEpisode(environment.Episode):
    def score(self):
        score=shaped_score(self)
        return dict(score,reward=score['training_reward'])


def run_training(root,target_updates):
    assert target_updates in (4,20,50,100)
    additional_updates=100
    max_groups=200
    output=root/'training'
    finished=output/'snapshots'/f'updates-{target_updates:03d}'/'summary.json'
    if finished.exists():return read(finished)
    original_instructions=environment.INSTRUCTIONS
    original_class=train_parent.Episode
    original_prefix=train_parent.os.environ.get('RUN_S3_PREFIX')
    environment.INSTRUCTIONS=SHAPED_INSTRUCTIONS
    train_parent.Episode=ShapedEpisode
    train_parent.HERE=HERE
    train_parent.os.environ['RUN_S3_PREFIX']=original_prefix+'/training'
    try:
        args=argparse.Namespace(output=output,groups=25+max_groups,group_size=8,eval_repeats=20,
            seed=20261126,learning_rate=1e-5,max_new_tokens=4096,max_sequence_tokens=32768,wall_hours=35.,
            additional_updates=additional_updates,max_additional_groups=max_groups)
        runner=train_parent.Runner(args)
        initial=read(HERE/'lineage.json')['parent_adapter_sha256']
        updates=sum(read(p)['optimizer_step'] for p in (output/'train').glob('group-*/metrics.json')
                    if read(p)['group']<runner.completed_groups)
        for index in range(runner.completed_groups,25+max_groups):
            if updates>=target_updates:break
            timer=dict(line.split('=',1) for line in Path('/run/systemd/shutdown/scheduled').read_text().splitlines())
            if int(timer['USEC'])/1e6-time.time()<1800:raise TimeoutError('Not enough allocation time for another training group')
            runner.train_group(index)
            updates+=int(read(output/'train'/f'group-{index:03d}'/'metrics.json')['optimizer_step'])
        runner.model.save_pretrained(output/'final-adapter')
        snapshot=output/'snapshots'/f'updates-{updates:03d}'
        runner.model.save_pretrained(snapshot/'adapter')
        result=dict(status='complete' if updates>=target_updates else 'group_cap_reached',
            target_updates=target_updates,
            additional_optimizer_updates=updates,total_optimizer_updates=5+updates,
            completed_groups=runner.completed_groups,additional_groups=runner.completed_groups-25,
            initial_adapter_state=initial,final_adapter_state=train_parent.state_hash(runner.model),
            final_adapter_file_sha256=digest(output/'final-adapter/adapter_model.safetensors'),
            reward='best exact measured pActivity - exact starting pActivity + 5 * elite hit')
        save(snapshot/'summary.json',result)
        save(output/'progress.json',result)
        if updates>=additional_updates:save(output/'complete.json',result)
        train_parent.sync(output)
        return result
    finally:
        environment.INSTRUCTIONS=original_instructions;train_parent.Episode=original_class
        if original_prefix is None:train_parent.os.environ.pop('RUN_S3_PREFIX',None)
        else:train_parent.os.environ['RUN_S3_PREFIX']=original_prefix
