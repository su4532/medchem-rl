"""Local summary based on durably committed batches only."""
from gate import HERE,REF,read,summary,sha,gate
from pathlib import Path
from datetime import datetime,timezone
def f(x,d=2):
    return '—' if x is None else f'{x:.{d}f}'
def pct(x):
    return '—' if x is None else f'{100*x:.2f}%'
def rates(label,s):
    return (f"| {label} | {s['rollouts']} | {s['steps']} | {s['assays_h']:,.0f} | {s['rollouts_h']:.1f} | "
            f"{s['updates_h']:.2f} | {s['training_recall_pct']:.2f}% | {s['cutoffs']} | {s['tokens_per_assay']:,.0f} |")
def drift(label,s):
    return (f"| {label} | {s['lagged_steps']} | {f(s['kl'],5)} | {pct(s['outside'])} | {pct(s['ppo_limited'])} | "
            f"{f(s['median_grad_norm'],3)} | {s['grad_clipped']}/{s['steps']} | {pct(s['overlap_fraction'])} |")
def as_report(folder):
    if not (folder/'resume.json').exists():return
    state=read(folder/'resume.json')
    if (folder/'verified.json').exists():
        v=read(folder/'verified.json')
        assert all(sha(folder/name)==h for name,h in v['hashes'].items())
        assert v['checkpoint']==state['checkpoint']
        return read(folder/'report.json')
    if not state['committed']:return
    pairs=[read(folder/r/'metrics.json') for r in state['committed']]
    groups=[g for p in pairs for g in p['groups']]
    elapsed=0
    overlap=0
    for s in {p['session'] for p in pairs}:
        episodes=[g for g in groups if g['session']==s]
        steps=[p for p in pairs if p['session']==s]
        elapsed+=max(p['completed_at'] for p in steps)-min(g['sample_start'] for g in episodes)
        for p in steps:
            until=p['train_start']
            for g in sorted(episodes,key=lambda x:x['sample_start']):
                end=min(g['sample_end'],p['train_end'])
                overlap+=max(0,end-max(until,g['sample_start']))
                until=max(until,end)
    return dict(groups=groups,pairs=pairs,committed_session_seconds=elapsed,overlap_seconds=overlap)
def main():
    baseline=summary([read(REF/'report.json')])
    rows=[('16 reference',baseline)]
    reports=[]
    links=[]
    details=[]
    loops=[]
    for name in ('stage1','stage2','main'):
        folder=HERE/name
        report=as_report(folder)
        if not report:continue
        verified=(folder/'verified.json').exists()
        label={'stage1':'32 first 64','stage2':'32 second 64','main':'32 continuation'}[name]
        label=label if verified else name+' (partial)'
        rows.append((label,summary([report])))
        if verified:
            links.append(f'[{label} replay]({name}/verified.json)')
            if name!='main':
                reports.append(report)
                if len(reports)==2:rows.append(('32 pooled pilot',summary(reports)))
        for pair in report['pairs']:
            g=report['groups'][2*pair['index']:2*pair['index']+2]
            loops.append(f"| {pair['updates']} | {sum(x['repeat40_turns'] for x in g)} | {sum(x['repeat40_tokens'] for x in g):,} | {sum(x['heavy_repetition'] for x in g)} | {sum(x['heavy_cutoffs'] for x in g)} | {sum(x['cutoffs'] for x in g)} |")
            details.append(f"| {pair['updates']} | {' + '.join(x['target'] for x in g)} | {pair['lag']} | {f(pair.get('kl'),5)} | "
                           f"{pct(pair.get('clipped_frac'))} | {pct(pair.get('surrogate_clipped_frac'))} | {f(pair.get('gradient_norm'),3)} | "
                           f"{sum(x['mean_recall_percent'] for x in g)/2:.2f}% | {sum(x['cutoffs'] for x in g)} |")
    lines=['# Repeated-token penalty from checkpoint 450','']
    if (HERE/'decision.json').exists():
        result=gate()
        assert read(HERE/'decision.json')==result
        failed=', '.join(k for k,v in result['checks'].items() if not v)
        lines.append('The pilot passed the continuation checks for training to update 500.' if result['accepted'] else 'Training stopped after the pilot. The following criteria failed — '+failed+'.')
    else:
        lines.append('The first 128 rollouts determine whether training continues through update 500. The tables include committed updates only.')
    lines+=['',f"Last sync on {datetime.now(timezone.utc).strftime('%B %d at %H:%M UTC')}.", '']
    if (HERE/'ttl60-recovery.json').is_file():
        lines.extend(['Tinker rejected a 15-minute expiry for the superseded checkpoint at 451. The trainer resumed from 452 with a one-hour expiry for superseded intermediates. Usage includes interrupted sampling. The [restart notes](README.md#restart-at-update-452) describe the effect on policy lag.', ''])
    for d,title in [('stage1','First pilot panel'),('stage2','Second pilot panel'),('main','Continuation'),('heldout','Evaluation')]:
        path=HERE/d
        if not (path/'progress.json').is_file():continue
        status=read(path/'progress.json')
        activity=read(path/'usage.json') if (path/'usage.json').exists() else dict(calls=0,tokens=0)
        progress=read(path/'resume.json') if (path/'resume.json').exists() else dict(updates=500)
        phase='verified' if (path/'verified.json').is_file() else status['phase'].replace('_',' ')
        if list(path.glob('sessions/*/pair-*/reject.json')):phase='rejected'
        lines.append(f"- {title} · {phase} · saved step {progress['updates']} · {activity['calls']:,} calls · {activity['tokens']:,} generated tokens")
    lines+=['','## Training at the 20% assay budget','',
        '| Run | Rollouts | Steps | New assays/h | Rollouts/h | Updates/h | Elite recall | Cutoffs | Tokens/assay |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',*[rates(*r) for r in rows],'',
        'The 16-rollout reference used one group per optimizer step. The repetition experiment keeps the original 32-rollout schedule, averaging two groups per step. Each full panel covers eight targets and eight seeds per target. The first 64 seeds match the reference. The next 64 are fresh. The starting measurement counts toward the budget. Recall counts distinct elites measured, including before a cutoff. Partial rows can differ in target mix.',
        '', '## Drift and gradients','',
        '| Run | Lagged steps | KL per token | Outside 0.8–1.2 | PPO limited | Median norm | Norm above 1 | Training overlapped |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',*[drift(*r) for r in rows],'',
        'Drift is weighted by active completion tokens on lagged batches. PPO limiting depends on the sign of the advantage. Gradient norms are measured before clipping. Overlap counts time spent training while at least one recorded group was sampling. The historical comparison excludes initialization and replay verification. Service load, sampled trajectories and policy updates can change throughput.',
        '', '## Committed steps','',
        '| Update | Targets | Lag | KL | Outside | PPO limited | Gradient norm | Elite recall | Cutoffs |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',*details,'']
    lines+=['## Repetition in training','',
        'Each row covers 16 rollouts. Heavy repetition means more than half of the 16-token windows in the final 1,024 thinking tokens are duplicates. The penalty operates on exact 40-token copies.','',
        '| Update | Turns with copies | Penalized tokens | Heavy turns | Heavy cutoffs | All cutoffs |',
        '|---|---:|---:|---:|---:|---:|',*loops,'']
    h=HERE/'heldout'
    if (h/'verified.json').exists():
        v=read(h/'verified.json')
        assert sha(h/'report.json')==v['hashes']['report.json']
        r=read(h/'report.json')
        lines+=['## Held-out elite recall at 20% budget','',
            'Eight targets with eight paired seeds each. P-values use exploratory two-sided sign flips over the eight target averages.','',
            '| Policy | Recall | Cutoffs | Tokens/assay | Gain to 500 | Paired p |','|---|---:|---:|---:|---:|---:|']
        for k in ('base','update-450','update-500'):
            x=r['heldout_summary'][k]
            d=r['paired_target_sign_flips_vs'].get(k,{})
            lines.append(f"| {k} | {x['recall_pct']:.2f}% | {x['cutoffs']}/64 | {x['tokens_per_assay']:,.0f} | {f(d.get('macro_delta_pp'))} | {f(d.get('target_unit_p'),4)} |")
        links.append('[Held-out evidence](heldout/report.json)')
    if (h/'repetition-summary.json').exists():
        comp=read(h/'repetition-summary.json')
        lines+=['','## Matched comparison with the original update 500','',
            '| Arm | Elite recall at 20% | Assays completed | Heavy cutoffs | All cutoffs |',
            '|---|---:|---:|---:|---:|']
        for name,key in [('Original','original_500'),('Repeated-token penalty','repeat40_500')]:
            x=comp[key]
            lines.append(f"| {name} | {x['macro_recall_pct']:.2f}% | {x['assays']} | {x['heavy_cutoffs']}/64 | {x['cutoffs']}/64 |")
        lines+=['',f"Change in recall {comp['macro_delta_pp']:+.2f} percentage points. Exploratory two-sided paired target sign-flip p = {comp['target_p']:.4f}."]
    lines+=['',' · '.join(['[Protocol](README.md)','[Continuation criteria](continuation.json)',*links]),'']
    out=HERE/'RESULTS.md'
    tmp=out.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines))
    tmp.replace(out)
    print(lines[2])
if __name__=='__main__':main()
