"""Replay public observations/actions and independently recalculate terminal rewards."""
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
import environment
from environment import Episode, InvalidAction, parse, SYSTEM
from common import SHAPED_INSTRUCTIONS

environment.INSTRUCTIONS=SHAPED_INSTRUCTIONS
rows={r['environment_id']:r for r in json.loads((ROOT/'source/panel/manifest.json').read_text())['environments']}
report={}
for precision in ['bf16','fp16']:
    folders=sorted((ROOT/'results'/precision/'fresh').glob('sample-*'))
    count=tokens=0
    rewards=[]
    for folder in folders:
        result=json.loads((folder/'result.json').read_text())
        row=rows[result['environment_id']]
        data=json.loads((ROOT/'source/panel'/row['file']).read_text())
        ep=Episode(row,data)
        feedback=[]
        rejected=0
        for path in sorted(folder.glob('turn-*.json')):
            record=json.loads(path.read_text())
            obs=ep.observation(feedback)
            obs['response_token_limit']=4096
            assert record['observation']==obs,path
            assert [m['role'] for m in record['messages']]==['system','user']
            assert record['messages'][0]['content']==SYSTEM
            assert json.loads(record['messages'][1]['content'])==obs
            assert not any(word in obs['task'].lower() for word in ['cost','penalty','loss'])
            assert len(record['output_ids'])==len(record['sampling_logps'])
            assert all(math.isfinite(x) for x in record['sampling_logps'])
            if not record['ended_with_eos']:
                ep.ending='output_limit'
            else:
                try:
                    action=parse(record['text'])
                    ep.step(action)
                    assert record['action']==action
                    feedback=[]
                    rejected=0
                except InvalidAction as exc:
                    assert record['error']==str(exc)
                    rejected+=1
                    feedback.append(dict(error=str(exc),remaining_corrections=3-rejected))
                    if rejected==3:ep.ending='protocol_failure'
            count+=1
            tokens+=len(record['output_ids'])
        assert ep.terminal==result['termination']
        assert ep.measured==result['measured_node_ids']
        exact={n['id']:n['measurement'].get('p_activity') for n in data['nodes']}
        threshold=max(v for v in exact.values() if v is not None)-math.log10(3)
        hits=[n for n in ep.measured if exact[n] is not None and exact[n]>=threshold-1e-10]
        gain=max(exact[n] for n in ep.measured if exact[n] is not None)-exact[row['start_id']]
        reward=gain+5*bool(hits)
        assert result['reward']==reward
        assert result['binary_reward']==int(bool(hits))
        assert len(ep.measured)<=row['total_budget']
        rewards.append(reward)
    metric_path=ROOT/'results'/precision/'update.json'
    if metric_path.exists():
        metric=json.loads(metric_path.read_text())
        assert metric['decisions']==count and metric['completion_tokens']==tokens
        assert metric['rewards']==rewards
        if metric['optimizer_step']:
            assert len(metric['discrepancy'])==count
            assert sum(x['tokens'] for x in metric['discrepancy'])==tokens
            assert all(x['passes'] for x in metric['discrepancy'])
            assert metric['parameter_delta_l2']>0 and metric['gradient_norm']>0
    report[precision]=dict(episodes=len(folders),decisions=count,completion_tokens=tokens,
        public_observations_actions_and_rewards_replayed=True)
for name,expected in json.loads((ROOT/'source-checksums.json').read_text()).items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
report['frozen_sources_unchanged']=True
(ROOT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
