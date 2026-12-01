"""Summarize recorded update, precision, speed, and memory evidence; no model calls."""
import json
import statistics
import subprocess
from deploy import ROOT, PREFIX, ENV, save


def main():
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    report = dict(protocol='Checkpoint 100 to 200; recorded committed groups only', branches={})
    for precision in ('fp16', 'fp32'):
        folder = ROOT / 'analysis' / precision / 'training'
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(['aws', 's3', 'sync', PREFIX + '/' + precision + '/results/training/train/',
            str(folder), '--exclude', '*', '--include', '*/metrics.json', '--only-show-errors'],
            env=ENV, check=True, timeout=60)
        metrics = [json.loads(p.read_text()) for p in sorted(folder.glob('*/metrics.json'))]
        if not metrics:
            report['branches'][precision] = dict(status='no_committed_groups')
            continue
        previous = protocol['initial_adapter_state']; updates = 100
        for i, metric in enumerate(metrics, start=protocol['initial_completed_groups']):
            assert metric['group'] == i and metric['adapter_before'] == previous
            assert (metric['adapter_after'] != previous) == metric['optimizer_step']
            updates += int(metric['optimizer_step'])
            assert metric['optimizer_updates'] == updates
            previous = metric['adapter_after']
        errors = [d for m in metrics for d in m['likelihood_discrepancy']]
        assert all(d['finite'] and d['mean'] <= .05 and d['max'] <= 1 for d in errors)
        seconds = sum(m['total_seconds'] for m in metrics)
        report['branches'][precision] = dict(status='complete' if updates == 200 else 'in_progress',
            optimizer_updates=updates, additional_updates=updates-100, committed_groups=len(metrics),
            zero_advantage_groups=sum(not m['optimizer_step'] for m in metrics),
            adapter_chain_audit='PASS', final_adapter_state=previous,
            total_group_seconds=seconds, mean_seconds_per_update=seconds/(updates-100) if updates>100 else None,
            completion_tokens=sum(m['completion_tokens'] for m in metrics),
            peak_cuda_gib=max(m['peak_cuda_bytes'] for m in metrics)/2**30,
            median_group_seconds=statistics.median(m['total_seconds'] for m in metrics),
            replay_max_turn_mean=max((d['mean'] for d in errors), default=None),
            replay_max_token_error=max((d['max'] for d in errors), default=None),
            scaler_backoffs=sum(len(m['scaler_backoffs']) for m in metrics),
            final_scaler=metrics[-1]['scaler'],
            max_gradient_norm=max(m['gradient_norm'] for m in metrics),
            mean_update_l2=statistics.mean(m['parameter_delta_l2'] for m in metrics if m['optimizer_step']) if updates>100 else None)
    report['limitations'] = 'Different sampled trajectories and skipped homogeneous-reward groups affect timing. One continuation seed per precision; this is not a repeated-seed estimate.'
    save(ROOT / 'analysis/numerics.json', report)
    subprocess.run(['aws', 's3', 'cp', str(ROOT / 'analysis/numerics.json'), PREFIX + '/analysis/numerics.json',
                    '--only-show-errors'], env=ENV, check=True, timeout=60)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
