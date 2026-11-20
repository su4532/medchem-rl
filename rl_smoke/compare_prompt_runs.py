"""Descriptive comparison; frozen-policy samples are not a training result."""
import argparse
import json
import statistics
from pathlib import Path


def rows(root, mode):
    return [json.loads(s) for s in (root/mode/'rollouts.jsonl').read_text().splitlines()]


def metrics(records):
    outputs=[o for r in records for o in r['outputs']]
    return {'rollouts':len(records),'responses':len(outputs),
        'stops':sum(r['score'].get('stopped_by_model',False) for r in records),
        'assays':sum(r['score']['queries'] for r in records),
        'invalid_rollouts':sum(r['score']['invalid'] or r['score']['contact_valid'] is False for r in records),
        'output_limit_hits':sum(o.get('hit_token_limit',False) for o in outputs),
        'max_input_tokens':max(o['input_tokens'] for o in outputs),
        'max_output_tokens':max(o['tokens'] for o in outputs),
        'mean_reasoning_tokens':statistics.mean(o['reasoning_tokens'] or 0 for o in outputs),
        'mean_potency_gain':statistics.mean(r['score']['potency_gain'] for r in records),
        'mean_reward':statistics.mean(r['score']['reward'] for r in records),
        'mean_contact_gain':statistics.mean(r['score']['contact_gain'] for r in records),
        'potency_after_assays':{str(q):statistics.mean(potency_at(r,q) for r in records) for q in [1,2,3]}}


def potency_at(row, budget):
    before=row['transitions'][0]['before']
    start=best=before['best_p_activity']
    for t in row['transitions']:
        obs=t.get('feedback',{}).get('observation')
        if obs and obs['query_count']<=budget:
            best=obs['best_p_activity']
    return best-start


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--old',type=Path,default=Path(__file__).parent/'results/thinking-stop-v2')
    p.add_argument('--new',type=Path,default=Path(__file__).parent/'results/explicit-prompt-v3')
    args=p.parse_args()
    old_all,new_all,groups=[],[],[]
    for mode in ['traversal','contacts']:
        old,new=rows(args.old,mode),rows(args.new,mode)
        old_all+=old;new_all+=new
        for env in dict.fromkeys(r['environment'] for r in new):
            a=[r for r in old if r['environment']==env];b=[r for r in new if r['environment']==env]
            assert len(a)==len(b)==4
            assert a[0]['state']['selected_ids'][0]==b[0]['state']['selected_ids'][0]
            groups.append({'mode':mode,'environment':env,'old':metrics(a),'new':metrics(b)})
    result={'old':metrics(old_all),'new':metrics(new_all),'groups':groups,
        'qualification':'Same starting compounds, group policies, menus, rewards and limits; independent stochastic samples. Four rollouts per group. Potency curves carry forward an early-stopped incumbent. A gain from using more assays is not evidence of better chemical selection.'}
    (args.new/'prompt-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
