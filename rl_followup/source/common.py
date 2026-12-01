import hashlib
import json
import math
from pathlib import Path
from environment import Episode, INSTRUCTIONS, SYSTEM, canonical, save, digest

HERE = Path(__file__).resolve().parent
SHAPED_INSTRUCTIONS = INSTRUCTIONS.replace(
    'Final score is exactly 1 if any measured compound is elite, otherwise 0. There is no assay-cost penalty or additional reward for greater potency.',
    'Your terminal reward is the increase in best exact measured pActivity over the starting compound, plus a bonus of 5 if any measured compound is elite. The binary pass score is 1 exactly when an elite is found. There is no assay-cost penalty. The hidden global optimum must not be replaced by the best value measured so far.')


def read(path):
    return json.loads(Path(path).read_text())


def seed_for(seed, turn):
    return int(hashlib.sha256(f'matched-v1:{seed}:{turn}'.encode()).hexdigest()[:15],16)


def shaped_score(ep):
    score = Episode.score(ep)
    values = [ep.nodes[n]['measurement'].get('p_activity') for n in ep.measured]
    gain = max(v for v in values if v is not None)-values[0]
    return dict(score, binary_reward=score['reward'], pactivity_gain=gain,
                training_reward=gain+5*score['reward'])


def observation(ep, feedback, contract):
    obs=ep.observation(feedback)
    if contract=='shaped': obs['task']=SHAPED_INSTRUCTIONS
    elif contract!='binary': raise ValueError(contract)
    obs['response_token_limit']=4096
    return obs


def load_panel():
    rows=read(HERE/'panel/manifest.json')['environments']
    data={}
    for row in rows:
        path=HERE/'panel'/row['file']
        assert digest(path)==row['sha256']
        data[row['environment_id']]=read(path)
    return {r['environment_id']:r for r in rows},data


def replay(item, result, records, contract):
    rows,data=load_panel(); ep=Episode(rows[item['environment_id']],data[item['environment_id']])
    feedback=[]; rejected=0
    from environment import InvalidAction, parse
    for i,record in enumerate(records):
        assert record['observation']==observation(ep,feedback,contract)
        assert record['sampling_seed']==seed_for(item['seed'],i)
        if not record['ended_with_eos']:
            ep.ending='output_limit'
        else:
            try:
                action=parse(record['text']);ep.step(action)
                assert record['action']==action
                feedback=[];rejected=0
            except InvalidAction as exc:
                assert record['error']==str(exc)
                rejected+=1;feedback.append(dict(error=str(exc),remaining_corrections=3-rejected))
                if rejected==3:ep.ending='protocol_failure'
    assert ep.terminal
    for key,value in shaped_score(ep).items(): assert result[key]==value,(key,result[key],value)
    return True
