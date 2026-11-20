"""Descriptive complete-case Qwen results and same-environment model comparison.

No inference. The full planned Qwen comparison remains unfinished. Missing
episodes may select for longer trajectories, so uncertainty intervals do not
account for the selection introduced by incomplete coverage.
"""
import collections
import csv
import json
from pathlib import Path

from benchmark import digest, save
import memory_benchmark as b
from memory_benchmark_report import clustered_ci


def report():
    b.check()
    root = b.ROOT
    audit = json.loads((root/'partial-evidence-audit.json').read_text())
    assert audit['status'] == 'PASS'
    pairs = json.loads((root/'paired-environments.json').read_text())
    qwen = [r for r in pairs if r['arm'] == 'qwen-thinking']
    eligible = {r['environment'] for r in qwen}
    assert len(eligible) == 81
    episodes = list(csv.DictReader((root/'per_episode.csv').open()))
    summary = []
    metrics = ['net_reward', 'gain', 'queries_used', 'pool_optimum_found', 'model_failed']
    for arm, _, _ in b.ARMS:
        rows = sorted([r for r in pairs if r['arm'] == arm and r['environment'] in eligible], key=lambda r:r['environment'])
        assert {r['environment'] for r in rows} == eligible
        selected = [r for r in episodes if r['arm'] == arm and r['environment'] in eligible]
        counts = collections.Counter((r['environment'], r['condition']) for r in selected)
        assert len(selected) == 486 and len(counts) == 162 and set(counts.values()) == {3}
        groups = [r['target_group'] for r in rows]
        means = {c:{m:sum(r[m+'_'+c] for r in rows)/len(rows) for m in metrics} for c in ['control','ligand']}
        differences = {m:clustered_ci([r[m+'_delta'] for r in rows], groups) for m in metrics}
        failure_counts = {c:sum(r['status']=='model_failure' for r in selected if r['condition']==c) for c in ['control','ligand']}
        summary.append(dict(arm=arm, paired_environments=len(rows), target_groups=len(set(groups)),
            means=means, differences=differences, failure_counts=failure_counts,
            environment_wins=sum(r['net_reward_delta']>1e-9 for r in rows),
            environment_ties=sum(abs(r['net_reward_delta'])<=1e-9 for r in rows),
            environment_losses=sum(r['net_reward_delta']< -1e-9 for r in rows)))
    # Direct comparison of uplift, rather than comparing two significance labels.
    indexed={(r['arm'], r['environment']):r for r in pairs}
    contrasts=[]
    for arm in ['astra-high','luna-high']:
        rows=sorted(qwen,key=lambda r:r['environment'])
        differences=[r['net_reward_delta']-indexed[arm,r['environment']]['net_reward_delta'] for r in rows]
        contrasts.append(dict(comparison='Qwen uplift minus '+arm+' uplift',
            result=clustered_ci(differences,[r['target_group'] for r in rows])))
    qrows=[r for r in episodes if r['arm']=='qwen-thinking']
    result=dict(status='preliminary_incomplete_qwen_complete_case_subset',
        qwen_completed_episodes=len(qrows), qwen_planned_episodes=588, qwen_remaining_episodes=588-len(qrows),
        paired_environments=len(eligible), eligible_environments=96, target_groups=62,
        paired_episodes_per_model=486, repeats_per_condition=3,
        definition='Complete cases require all three control and all three ligand episodes. Scored model failures remain outcomes. No partial trajectories are treated as finished.',
        selection_caveat='The 15 excluded eligible environments each lack at least one completed episode. Completion can depend on trajectory length; confidence intervals do not account for this selection. No full-suite Qwen conclusion is established.',
        common_subset_comparison='Astra and Luna are recomputed on exactly the same 81 environments. These differ from their primary 96-environment results.',
        model_setting='Qwen3.6-35B-A3B uses native thinking; it has no separate high-effort tier in the released template.',
        statistical_method='Average three repeats per condition and environment; 10,000 bootstrap resamples of 62 target groups. 95% intervals are descriptive. Wider 98.333% intervals use the original three-model correction. Uplift contrasts are exploratory, not multiplicity-adjusted for the new pairwise family.',
        summary=summary, exploratory_uplift_contrasts=contrasts,
        input_hashes={name:digest(root/name) for name in ['run.json','per_episode.csv','paired-environments.json','partial-evidence-audit.json']},
        analysis_code_sha256=digest(__file__), network_calls=0)
    save(root/'partial-qwen-results.json',result)
    lines=['PRELIMINARY QWEN RESULTS — INCOMPLETE BENCHMARK',
        '572/588 Qwen episodes recorded; 16 remain blocked by the proxy key.',
        'Analysis: 81/96 eligible environments have all six episodes; 62 target clusters; 486 episodes per model.',
        'All model rows below use those SAME 81 environments.',
        'Reward = best exact pActivity improvement minus 0.01 per assay.', '',
        'Model | Control reward | Ligand reward | Change | 95% target-cluster CI | W/T/L']
    for s in summary:
        d=s['differences']['net_reward'];lo,hi=d['ci95']
        lines.append(f"{s['arm']} | {s['means']['control']['net_reward']:.4f} | {s['means']['ligand']['net_reward']:.4f} | {d['mean']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {s['environment_wins']}/{s['environment_ties']}/{s['environment_losses']}")
    q=next(s for s in summary if s['arm']=='qwen-thinking')
    lines+=['',f"Qwen model failures retained: control {q['failure_counts']['control']}/243; ligand {q['failure_counts']['ligand']}/243.",
        f"Qwen mean assays: {q['means']['control']['queries_used']:.2f} -> {q['means']['ligand']['queries_used']:.2f}.",
        '',result['selection_caveat'],result['common_subset_comparison'],result['model_setting'],
        'All completed records passed offline replay. Qwen remains paused; this report made no inference calls.',
        'The account change and transport notice amendments affecting OpenAI runs are documented in COMPLETED-MODELS.txt and operations/.']
    (root/'PARTIAL-QWEN.txt').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.3))
    fig.subplots_adjust(left=.20,right=.96,bottom=.29,top=.77)
    for i,s in enumerate(summary):
        d=s['differences']['net_reward'];m=d['mean'];lo,hi=d['ci95']
        ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='o',color=['#5b52a3','#218c8d','#bd6e28'][i],capsize=5,lw=2.5)
    ax.axvline(0,color='#555555',ls='--',lw=1)
    ax.set_yticks(range(3),['Astra · high','Luna · high','Qwen · thinking'])
    ax.set_ylim(2.5,-.5)
    ax.set_xlabel('Ligand-context reward minus matched-control reward')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15)
    fig.text(.05,.95,'Partial Qwen results: same-environment comparison',weight='bold',fontsize=13)
    fig.text(.05,.88,'81 fully paired environments × 3 repeats per condition',fontsize=11)
    fig.text(.5,.12,'95% confidence intervals; 10,000 bootstrap resamples of 62 target groups',ha='center',fontsize=8.5)
    fig.text(.5,.06,'Preliminary: 16 Qwen episodes unfinished; missing-data selection is not covered by the intervals',ha='center',fontsize=8)
    for suffix in ['png','pdf']:
        fig.savefig(root/('partial-qwen-effects.'+suffix),dpi=200,bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(dict(status=result['status'],paired_environments=len(eligible),summary=summary,contrasts=contrasts)))


if __name__=='__main__':
    report()
