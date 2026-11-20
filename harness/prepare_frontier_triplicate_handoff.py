"""Package a verified, completed triplicate study as an additive Hyak handoff.

This is a post-processing transfer helper, not part of model sampling or scoring.
It refuses incomplete studies and does not make model or network calls.
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def readable_repeatability(source, destination, arms):
    """Presentation-only redraw; original verified figures remain in evidence."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(r['arm'], r['environment'], int(r['replicate'])): float(r['net_reward']) for r in rows}
    names = sorted({r['environment'] for r in rows})
    lo, hi = min(lookup.values()) - .1, max(lookup.values()) + .1
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True)
    for ax, arm in zip(axes.flat, arms):
        x = [lookup[arm, name, 1] for name in names]
        for rep, color in ((2, '#4C8078'), (3, '#C05B38')):
            ax.scatter(x, [lookup[arm, name, rep] for name in names], s=16,
                       alpha=.5, color=color, label=f'Repeat {rep}')
        ax.plot([lo, hi], [lo, hi], color='#777777', linewidth=.7)
        ax.set(title=arm, xlim=(lo, hi), ylim=(lo, hi))
    axes[0, 0].legend(frameon=False)
    fig.suptitle('Repeatability on identical environment starts', fontweight='bold')
    fig.supxlabel('Repeat 1 net reward', y=.025)
    fig.supylabel('Repeat 2 / 3 net reward', x=.018)
    fig.subplots_adjust(left=.075, right=.985, bottom=.105, top=.89, wspace=.13, hspace=.26)
    for suffix in ('png', 'svg'):
        fig.savefig(destination / f'repeatability-readable.{suffix}', dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--previous-handoff', type=Path, required=True)
    p.add_argument('--base-context', type=Path, required=True)
    p.add_argument('--destination', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    results = read(root / 'results.json')
    audit = read(root / 'archive-and-relocation-verification.json')
    assert read(root / 'execution.json')['status'] == 'complete'
    assert results['status'] == 'complete' and results['episodes'] == 2400
    assert audit['status'] == 'PASS' and all(audit['identical_outputs'].values())
    assert read(root / 'final-audit.json')['status'] == 'PASS'
    assert read(root / 'preflight/repeat-identity-audit.final.json')['status'] == 'PASS'
    assert results['configuration_sha256'] == digest(root / 'benchmark.json')
    packaging = root / 'amendments/archive-packaging-20261110'
    previous_results = read(packaging / 'before-results.json')
    changed = sorted(k for k in set(previous_results) | set(results)
                     if previous_results.get(k) != results.get(k))
    assert changed == ['configuration_sha256']
    preserved = {name: digest(root / name) == sha for name, sha in
                 read(packaging / 'inspection.json')['scientific_outputs_sha256'].items()}
    assert all(preserved.values())
    receipt = read(root / 'archive-receipt.json')
    archive = Path(receipt['path'])
    assert archive.stat().st_size == receipt['bytes']
    assert digest(archive) == receipt['sha256'] == audit['archive_sha256']
    dest = a.destination.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    (dest / 'evidence').mkdir()
    (dest / 'archives').mkdir()
    (dest / 'evidence' / 'packaging-fix-equivalence.json').write_text(json.dumps(dict(
        status='PASS', changed_result_fields=changed, identical_scientific_outputs=preserved,
        new_inference_calls=0), indent=2) + '\n')
    names = [
        'results.json', 'per_episode.csv', 'per_environment_variability.csv',
        'triplicate-summary.png', 'triplicate-summary.svg', 'repeatability.png',
        'repeatability.svg', 'benchmark.json', 'PROTOCOL.txt', 'execution.json',
        'final-audit.json', 'replay-audit.json', 'archive-receipt.json',
        'archive-and-relocation-verification.json', 'input-archive-receipt.json',
        'original-input-archive.json', 'preflight/repeat-identity-audit.final.json',
        'preflight/audit_repeat_identities.py',
        'preflight/recovered-qwen-response-audit.json',
        'preflight/recovered-qwen-response-audit-2.json',
        'preflight/recovered-qwen-network-response-audit.json',
        'preflight/recovered-startup-sleep-response-audit-3.json',
        'preflight/recovered-account-response-audit.json',
        'preflight/after-account-switch-wire-audit/isolation-audit.json',
        'preflight/timing-interpretation.json',
        'amendments/auth-process-recovery-20261110/amendment.json',
        'amendments/archive-packaging-20261110/amendment.json',
    ]
    for name in names:
        target = dest / 'evidence' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, target)
    shutil.copy2(archive, dest / 'archives' / archive.name)
    shutil.copy2(a.base_context, dest / 'evidence' / 'repeat-1-base-context-window-usage.json')
    shutil.copy2(a.previous_handoff / 'verify_payload.py', dest / 'verify_payload.py')
    shutil.copy2(__file__, dest / Path(__file__).name)
    readable_repeatability(root / 'per_episode.csv', dest / 'evidence', list(results['summary']))
    totals = collections.Counter()
    for conditions in results['token_usage'].values():
        for usage in conditions.values():
            totals.update(usage)
    with (root / 'per_episode.csv').open() as stream:
        episodes = list(csv.DictReader(stream))
    stopped = sum(int(float(row['stopped'])) for row in episodes)
    failures = sum(int(float(row['model_failed'])) for row in episodes)
    max_assays = max(int(float(row['queries_used'])) for row in episodes)
    base_context = read(a.base_context)
    extension = read(root / 'replicate-1/extension/results.json')
    context = {}
    for arm in results['summary']:
        if arm in base_context['by_arm']:
            v = base_context['by_arm'][arm]
            inputs = [int(v['input_tokens']['max'])]
            combined = [int(v['input_plus_output_tokens']['max'])]
        else:
            v = extension['summary'][arm]
            inputs = [v['max_observed_input_tokens']]
            combined = [v['max_observed_input_plus_output_tokens']]
        for rep in ('2', '3'):
            v = results['new_call_statistics'][rep][arm]
            inputs.append(v['max_input_tokens'])
            combined.append(v['max_input_plus_output_tokens'])
        context[arm] = dict(max_input_by_repeat=inputs, max_input_plus_output_by_repeat=combined,
                            max_input=max(inputs), max_input_plus_output=max(combined))
    (dest / 'evidence' / 'observed-context-maxima.json').write_text(json.dumps(dict(
        scope='Recorded per-call usage across all three repeats; not cumulative episode usage.',
        by_arm=context, base_context_sha256=digest(a.base_context),
        results_sha256=digest(root / 'results.json'),
        missing_usage_in_new_repeats=results['new_responses_without_usage'],
        caveat='Tokenizers differ. Observed maxima do not guarantee capacity for unseen 75-decision trajectories or include provider output reservations.'
    ), indent=2) + '\n')
    lines = [
        'COMPLETED FRONTIER BENCHMARK: THREE REPEATS',
        '',
        '100 fixed environments x 8 conditions x 3 repeats = 2,400 episodes.',
        'Repeat 1 retains the verified original 800 episodes; repeats 2/3 add',
        '1,600 fresh episodes. All failures remain in the primary comparison.',
        'The final archive passed file hashing and relocated replay with model',
        'and network calls blocked; the analyzed JSON/CSV outputs match exactly.',
        '',
        'Protocol: 75 decisions, voluntary STOP, assay cost 0.01 pActivity per',
        'additional assay. State-only inputs include the complete acquired ledger,',
        'current menu and remaining budget/cost; no prior reasoning or rationale',
        'is replayed. Rationale limit: 60 words and 600 characters. The earlier',
        'handoff contains the decisions, historical context audit and RL design.',
        f'Outcomes: {stopped:,} voluntary STOPs, {failures} retained model failures;',
        f'maximum assays in an episode: {max_assays}.',
        '',
        'Condition       Repeat 1 Repeat 2 Repeat 3  Mean   RMS SD Assays Failures/300',
    ]
    for arm, s in results['summary'].items():
        means = ' '.join(f'{v:8.4f}' for v in s['replicate_means'])
        sd = s['reward_variability']['rms_within_environment_sd']
        lines.append(f'{arm:14} {means} {s["mean_net_reward"]:7.4f} {sd:7.4f}'
                     f' {s["mean_queries"]:6.2f} {sum(s["failures_by_replicate"]):5d}')
    lines += ['', 'Scores are net pActivity improvement. RMS SD is the square root',
              'of the mean within-environment sample variance across three repeats.',
              'Three repeats give noisy environment-specific variance estimates.',
              'The main bootstrap keeps all repeats and models together and',
              'resamples 100 provenance groups, not 300 independent environments.',
              '', 'Model contrasts excluding zero under the 28-comparison',
              'Bonferroni group-bootstrap intervals:']
    separated = []
    for c in results['model_comparisons']:
        lo, hi = c['simultaneous_ci95_all_28']
        if lo > 0 or hi < 0:
            separated.append(f'  {c["a"]} minus {c["b"]}: '
                             f'{c["mean_reward_difference"]:.4f} [{lo:.4f}, {hi:.4f}]')
    lines += separated or ['  None.']
    lines += [
        '', 'Recorded token usage (all three repeats):',
        f'  input: {totals["input_tokens"]:,}',
        f'  output: {totals["output_tokens"]:,}',
        f'  input + output: {totals["input_tokens"] + totals["output_tokens"]:,}',
        f'  reported reasoning output: {totals["reasoning_output_tokens"]:,}',
        'Reasoning is already included in output. Totals omit development chat,',
        'preflight calls and interrupted requests without returned usage.',
        f'New saved responses without usage: {results["new_responses_without_usage"]}.',
        f'New saved responses without latency: {results["new_responses_without_latency"]}.',
        'Transport elapsed_seconds use a monotonic client clock. Suspended Mac',
        'periods can be excluded; see evidence/preflight/timing-interpretation.json.',
        'Call-duration statistics are not total wall-clock completion times.',
        '', 'Observed per-call context maxima across all three repeats:',
        'Condition         Input  Input + output',
    ]
    for arm, values in context.items():
        lines.append(f'{arm:14} {values["max_input"]:8,d} {values["max_input_plus_output"]:15,d}')
    lines += [
        'These are observed maxima, not capacity guarantees for every possible',
        '75-decision rollout. Tokenizers and provider output reservations differ.',
        'Repeated state input counts toward total usage each call but does not',
        'accumulate inside a persistent model context. Reasoning is included once.',
        '', 'Interpretation limits:',
    ] + ['  ' + s for s in results['limitations']]
    (dest / 'FINDINGS.txt').write_text('\n'.join(lines) + '\n')
    (dest / 'START_HERE.txt').write_text(
        'VERIFIED TRIPLICATE COMPLETION SUPPLEMENT\n\n'
        'This additive handoff supersedes only the in-progress status in\n'
        '../hyak-20261109-update/. That dated handoff remains unchanged.\n'
        'Read FINDINGS.txt and evidence/results.json for final results.\n'
        'The plots and per-episode/per-environment CSV files are in evidence/.\n'
        'repeatability-readable.* redraws the same CSV with additional label\n'
        'spacing; original verified figures are also retained.\n'
        'archives/ contains all new raw transactions, per-step rationales,\n'
        'recovery evidence, source and compact repeat-1 data.\n\n'
        'Reproduction requires the original input archive already stored in\n'
        '../hyak-20261109-update/archives/frontier100-q75-state-inputs-20261109.tar.gz.\n'
        'See evidence/PROTOCOL.txt for relocated replay instructions.\n'
        'Remote scientific replay must run in a Slurm allocation. Uploading this\n'
        'handoff performs file verification only and starts no scientific jobs.\n'
        'No credentials are included. Hyak scrubbed storage expires after 21\n'
        'days without opening; local archives are also retained.\n')
    metadata = dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    source_root=str(root), episodes=2400,
                    archives=[dict(file='archives/' + archive.name,
                                   bytes=receipt['bytes'], sha256=receipt['sha256'])],
                    verification=audit, scientific_compute_on_hyak=False)
    (dest / 'ARTIFACTS.json').write_text(json.dumps(metadata, indent=2) + '\n')
    rows = [dict(file=str(path.relative_to(dest)), bytes=path.stat().st_size,
                 sha256=digest(path)) for path in sorted(dest.rglob('*')) if path.is_file()]
    (dest / 'FILES.sha256.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    print(json.dumps(dict(destination=str(dest), files=len(rows),
                          bytes=sum(row['bytes'] for row in rows),
                          manifest_sha256=digest(dest / 'FILES.sha256.jsonl'))))


if __name__ == '__main__':
    main()
