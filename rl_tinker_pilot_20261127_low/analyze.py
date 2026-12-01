"""Independent saved-rollout score audit and paired pilot uncertainty."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'source'))
from environment import Episode, canonical, digest, save
from common import load_panel, observation, read, shaped_score
from run import Runner, advance, render


def main():
    runner = Runner()
    rows,data = load_panel()
    audit=[]; max_prompt=0; max_total=0
    for path in sorted((ROOT/'results').rglob('result.json')):
        result=read(path)
        row=rows[result['environment_id']]
        ep=Episode(row,data[row['environment_id']])
        feedback=[]; rejected=0
        for p in sorted(path.parent.glob('turn-*.json')):
            rec=read(p)
            obs=observation(ep,feedback,'shaped')
            assert rec['observation']==obs
            messages,prompt,parser=render(runner.renderer,obs)
            assert messages==rec['messages'] and prompt.to_ints()==rec['input_ids']
            before=canonical(rec)
            feedback,rejected=advance(ep,rec,feedback,rejected)
            assert canonical(rec)==before
            max_prompt=max(max_prompt,len(rec['input_ids']))
            max_total=max(max_total,len(rec['input_ids'])+len(rec['output_ids']))
        assert ep.terminal
        for k,v in shaped_score(ep).items(): assert result[k]==v
        # Separate numerical calculation, directly from the pool and selected IDs.
        nodes={n['id']:n for n in data[row['environment_id']]['nodes']}
        values={n:x['measurement'].get('p_activity') for n,x in nodes.items()}
        best=max(x for x in values.values() if x is not None)
        measured=[values[n] for n in result['measured_node_ids'] if values[n] is not None]
        hit=max(measured)>=best-math.log10(3)-1e-10
        gain=max(measured)-values[row['start_id']]
        assert result['success']==hit and abs(result['training_reward']-(gain+5*hit))<1e-10
        audit.append(str(path.relative_to(ROOT)))
    save(ROOT/'audit.json',dict(episodes_replayed=len(audit),independent_scores_verified=len(audit),
                               maximum_prompt_tokens=max_prompt,maximum_context_tokens=max_total,
                               episode_paths=audit))
    if not (ROOT/'report.json').exists():
        print(json.dumps(dict(audited_episodes=len(audit),comparison='not yet complete')))
        return
    paired=[]
    for p in sorted((ROOT/'results/baseline').glob('sample-*/result.json')):
        b=read(p);f=read(ROOT/'results/final'/p.parent.name/'result.json')
        assert b['seed']==f['seed']
        paired.append((b,f))
    rng=np.random.default_rng(20261127)
    intervals={}
    for name,key in [('mean_pactivity_gain','pactivity_gain'),('mean_training_reward','training_reward')]:
        diffs=np.array([float(f[key])-float(b[key]) for b,f in paired])
        boot=diffs[rng.integers(len(diffs),size=(20000,len(diffs)))].mean(axis=1)
        intervals[name]=dict(delta=float(diffs.mean()),paired_bootstrap_95_percentile_ci=np.quantile(boot,[.025,.975]).tolist())
    up=sum(not b['success'] and f['success'] for b,f in paired)
    down=sum(b['success'] and not f['success'] for b,f in paired)
    n=up+down
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(up,down)+1))/2**n) if n else 1.
    def wilson(hits,n):
        z=1.959963984540054; proportion=hits/n;denom=1+z*z/n
        center=(proportion+z*z/(2*n))/denom
        radius=z*math.sqrt(proportion*(1-proportion)/n+z*z/(4*n*n))/denom
        return [max(0.,center-radius),min(1.,center+radius)]
    binary={phase:dict(hits=sum(pair[i]['success'] for pair in paired),
                      wilson_95_interval=wilson(sum(pair[i]['success'] for pair in paired),len(paired)))
            for i,phase in enumerate(['baseline','final'])}
    save(ROOT/'uncertainty.json',dict(episodes_per_arm=len(paired),paired_changes=intervals,
          elite_recovery=binary,
          elite_discordant_pairs=dict(improved=up,worsened=down),exact_two_sided_mcnemar_p=p,
          caveat='Exploratory, one training environment/start and 16 stochastic samples per arm; seeds do not guarantee matched random token streams.'))
    print(json.dumps(dict(audited_episodes=len(audit),paired_changes=intervals,elite_improved=up,elite_worsened=down,mcnemar_p=p)))


if __name__=='__main__':main()
