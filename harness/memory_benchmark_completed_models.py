"""Report fully completed model arms while the Qwen credential is blocked.

Uses the frozen analysis unchanged, excludes incomplete models from the reported
comparisons, and never marks the full experiment complete. No inference calls.
"""
import collections
import json

from benchmark import digest, save
import memory_benchmark as b
import memory_benchmark_report as r


def report():
    b.check()
    from memory_benchmark_reconnect_review import install
    install()
    expected, observed = collections.Counter(), collections.Counter()
    for rep, row, arm, model, effort in b.jobs():
        name = arm.split('--')[0]
        expected[name] += 1
        if (b.ROOT / f'replicate-{rep}/runs' / arm / row['environment_id'] / 'evaluation.private.json').exists():
            observed[name] += 1
    complete = [arm for arm, _, _ in b.ARMS if observed[arm] == expected[arm]]
    assert {'astra-high', 'luna-high'} <= set(complete)
    assert len(complete) < len(b.ARMS), 'Use the frozen final report when every model is complete'
    audit = json.loads((b.ROOT / 'partial-evidence-audit.json').read_text())
    assert audit['status'] == 'PASS' and audit['episodes'] == sum(observed.values())
    r.report(final=False)
    source = b.ROOT / 'results.json'
    result = json.loads(source.read_text())
    account_resume = b.ROOT / 'operations/account-switch-checkpoint-1/resume.json'
    result.update(status='partial_benchmark_complete_models_only', complete_models=complete,
        summary=[s for s in result['summary'] if s['arm'] in complete],
        pending_models={arm: dict(completed=observed[arm], planned=expected[arm], remaining=expected[arm]-observed[arm])
                        for arm in expected if arm not in complete},
        pending_reason='UW proxy administrator disabled the Qwen key; no further Qwen inference is authorized by current access.',
        comparison_episodes=sum(observed[arm] for arm in complete),
        source_results_sha256=digest(source), evidence_audit_sha256=digest(b.ROOT/'partial-evidence-audit.json'),
        account_change=dict(record_sha256=digest(account_resume),
            limitation='The user changed Codex accounts before the final 28 Astra and 30 Luna episodes resumed. Model names, high reasoning, prompts and settings remained fixed; backend snapshot equivalence across accounts is unverified.'),
        additional_report_code_sha256=digest(__file__))
    assert all(s['paired_environments'] == 96 and s['differences']['net_reward']['target_groups'] == 69 for s in result['summary'])
    save(b.ROOT / 'completed-model-results.json', result)
    lines = ['VERIFIED LIGAND CONTEXT: COMPLETED MODELS',
             f"Full benchmark pending: {sum(observed.values())}/{sum(expected.values())} episodes recorded.",
             'Astra and Luna: all 588 episodes per model complete (300 controls, 288 ligand-context episodes).',
             'Qwen: 572/588 recorded; 16 unfinished after an administrative key block. Its incomplete comparison is excluded here.',
             'Primary analysis: 96 eligible environments, three repeats, 69 target clusters.',
             'Reward = best exact pActivity improvement minus 0.01 per assay.', '',
             'Model | Control reward | Ligand reward | Change | 95% CI | Planned-three-model simultaneous CI']
    for s in result['summary']:
        d = s['differences']['net_reward']
        lo, hi = d['ci95']; wide = d['ci_simultaneous_three_models']
        lines.append(f"{s['arm']} | {s['means']['control']['net_reward']:.4f} | {s['means']['ligand']['net_reward']:.4f} | {d['mean']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | [{wide[0]:+.4f}, {wide[1]:+.4f}]")
    lines += ['', 'Supporting endpoints (same 96 paired environments):']
    for s in result['summary']:
        c, t = s['means']['control'], s['means']['ligand']
        lines.append(f"{s['arm']}: mean gain {c['gain']:.4f} -> {t['gain']:.4f}; assays {c['queries_used']:.2f} -> {t['queries_used']:.2f}; pool-optimum fraction {c['pool_optimum_found']:.3f} -> {t['pool_optimum_found']:.3f}; failure fraction {c['model_failed']:.3f} -> {t['model_failed']:.3f}; environment wins/ties/losses {s['environment_wins']}/{s['environment_ties']}/{s['environment_losses']}.")
    lines += ['', 'Full 100-environment means (historical comparison is descriptive and confounded by target/context, client and time changes):']
    for s in result['summary']:
        lines.append(f"{s['arm']}: historical {s['historical_suite_mean']:.4f}; fresh corrected-context control {s['fresh_control_suite_mean']:.4f}; ligand where available {s['ligand_where_available_suite_mean']:.4f}.")
    lines += ['', result['interpretation'], result['full_suite_treatment'], result['bootstrap'],
              result['account_change']['limitation'],
              'The uncertainty correction remains for the original family of THREE planned model effects, even while only two models are fully reported.',
              'All completed episodes passed offline evidence replay, including failed model outputs. Checkpointed responses/evaluations retain their hashes.',
              'Qwen blocking investigation: operations/proxy-key-blocked/INVESTIGATION.txt',
              'Target audit and verified recall catalog: ../patent-target-probes-20261112/RESULTS.txt']
    (b.ROOT / 'COMPLETED-MODELS.txt').write_text('\n'.join(lines) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    fig.subplots_adjust(left=.19, right=.97, top=.70, bottom=.31)
    colors = ['#5b52a3', '#218c8d']
    for i, s in enumerate(result['summary']):
        d = s['differences']['net_reward']; m = d['mean']; lo, hi = d['ci95']
        ax.plot(d['ci_simultaneous_three_models'], [i, i], color=colors[i], alpha=.35, lw=2)
        ax.errorbar(m, i, xerr=[[m-lo], [hi-m]], fmt='o', color=colors[i], capsize=5, lw=3)
    ax.axvline(0, color='#555555', ls='--', lw=1)
    ax.set_yticks(range(len(result['summary'])), ['Astra · high', 'Luna · high'])
    ax.set_ylim(len(result['summary'])-.5, -.5)
    ax.set_xlabel('Ligand-context reward minus matched-control reward')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', alpha=.15)
    fig.text(.05, .94, 'Verified ligand context: completed models', fontsize=14, weight='bold')
    fig.text(.05, .86, '96 environments × 3 repeats; Qwen pending 16 episodes', fontsize=11)
    fig.text(.5, .12, 'Thick: 95% CI  •  Thin: simultaneous intervals for three planned model effects', ha='center', fontsize=8.5)
    fig.text(.5, .06, '10,000 bootstrap resamples of 69 target groups; complete models only', ha='center', fontsize=8.5)
    for suffix in ['png', 'pdf']:
        fig.savefig(b.ROOT / ('completed-model-effects.' + suffix), dpi=200, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    report()
