"""Read-only accounting of actual prompt and generation sizes in saved rollouts."""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np

from benchmark import digest, save


def stats(values):
    if not values:
        return None
    x = np.asarray(values, dtype=float)
    return dict(n=len(x), min=float(x.min()), median=float(np.median(x)),
                p95=float(np.quantile(x, .95)), max=float(x.max()))


def analyze(root, require_complete=False):
    root = Path(root).resolve()
    records = []
    counts = collections.Counter()
    completed = list((root / 'runs').glob('*/*/evaluation.private.json'))
    rejected=list((root/'provider-failures').glob('*/*.json'))
    accounted=len(completed)+len(rejected)
    if require_complete and accounted != 600:
        raise ValueError('All 600 attempted episodes must be accounted for')
    for path in sorted((root / 'runs').glob('*/*/step-*.response.json')):
        value = json.loads(path.read_text())
        request = json.loads(path.with_name(path.name.replace('.response.json', '.request.json')).read_text())
        usage = value['response']['usage']
        counts['responses'] += 1
        counts['single_user_message_inputs'] += int(len(request['input']) == 1 and request['input'][0]['role'] == 'user')
        counts['zero_offered_tools'] += int(request['tools'] == [])
        counts['zero_tool_events'] += int(value['transport']['tool_events'] == 0)
        if 'input_tokens' not in usage or 'output_tokens' not in usage:
            counts['missing_token_usage'] += 1
            continue
        assert usage['output_tokens'] >= usage.get('reasoning_output_tokens', 0)
        records.append(dict(arm=path.parent.parent.name, environment=path.parent.name,
                            decision=int(path.name.split('.')[0].split('-')[1])+1,
                            input_tokens=usage['input_tokens'], output_tokens=usage['output_tokens'],
                            reasoning_output_tokens=usage.get('reasoning_output_tokens'),
                            input_plus_output_tokens=usage['input_tokens']+usage['output_tokens']))
    fields = ('input_tokens', 'output_tokens', 'reasoning_output_tokens', 'input_plus_output_tokens')

    def summarize(rows):
        return {key:stats([r[key] for r in rows if r[key] is not None]) for key in fields}

    arms = sorted({r['arm'] for r in records})
    episodes = collections.defaultdict(list)
    for row in records:
        episodes[(row['arm'], row['environment'])].append(row)
    report = dict(status=('complete_with_provider_failures' if rejected else 'complete') if accounted==600 else 'partial',
                  completed_episodes=len(completed), counts=dict(counts),
                  provider_failed_episodes=len(rejected),accounted_model_episodes=accounted,
                  analysis_sha256=digest(__file__), benchmark_sha256=digest(root/'benchmark.json'),
                  scope='Saved successful responses, not failed transport attempts or preflight probes.',
                  interpretation=[
                      'Input tokens are the observed per-call prompt size, including reported runtime overhead.',
                      'Input plus output is observed total usage for one call; reasoning output is already included in output and is not added again.',
                      'Cumulative episode input usage counts repeated ledger/context tokens again. It is not a context-window requirement.',
                      'Each decision starts a fresh model call; previous private reasoning and public rationales are not replayed.',
                      'Late-turn summaries include only episodes that continued that long; STOP changes their composition.',
                      'Observed maxima do not guarantee capacity for unseen rollouts or specify server-side output reservations.',
                  ],
                  all_calls=summarize(records),
                  usage_totals={key:sum(r[key] for r in records if r[key] is not None) for key in fields},
                  by_arm={arm:summarize([r for r in records if r['arm']==arm]) for arm in arms},
                  by_decision={str(i):summarize([r for r in records if r['decision']==i]) for i in range(1,76) if any(r['decision']==i for r in records)},
                  episode_cumulative_input=stats([sum(r['input_tokens'] for r in rows) for rows in episodes.values()]),
                  largest_input_call=max(records,key=lambda r:r['input_tokens']),
                  largest_total_call=max(records,key=lambda r:r['input_plus_output_tokens']))
    save(root/'context-window-usage.json',report)
    with (root/'context-window-usage.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    plot(root, records, report)
    print(json.dumps({k:report[k] for k in ('status','completed_episodes','counts','all_calls','largest_total_call')}))
    return report


def plot(root, records, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.7))
    steps=sorted(map(int,report['by_decision']))
    median=[];lo=[];hi=[]
    for step in steps:
        values=[r['input_tokens']/1000 for r in records if r['decision']==step]
        median.append(np.median(values));lo.append(np.quantile(values,.1));hi.append(np.quantile(values,.9))
    ax.plot(steps,median,color='#1A7264',label='Median prompt')
    ax.fill_between(steps,lo,hi,color='#1A7264',alpha=.15,label='10–90% of continuing episodes')
    ax.set(xlabel='Decision number',ylabel='Input tokens (thousands)',xlim=(1,75),xticks=[1,20,50,75])
    ax.legend(frameon=False,fontsize=8)
    arms=list(report['by_arm'])
    for i,arm in enumerate(arms):
        s=report['by_arm'][arm]['input_plus_output_tokens']
        bx.plot([s['median']/1000,s['max']/1000],[i,i],color='#9AB2AC')
        bx.scatter(s['median']/1000,i,color='#1A7264',marker='o',label='Median call' if i==0 else None)
        bx.scatter(s['max']/1000,i,color='#B64F66',marker='|',s=120,label='Largest observed call' if i==0 else None)
    bx.set(yticks=range(len(arms)),yticklabels=arms,xlabel='Input + generated output tokens (thousands)')
    bx.invert_yaxis();bx.legend(frameon=False,fontsize=8)
    fig.suptitle('Actual context usage · fresh state-only input at every decision',fontweight='bold')
    fig.tight_layout();fig.savefig(root/'context-window-usage.png',dpi=200);fig.savefig(root/'context-window-usage.svg');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--require-complete',action='store_true')
    args=p.parse_args();analyze(args.root,args.require_complete)
