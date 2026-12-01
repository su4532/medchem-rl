"""Audit both final evaluations without depending on the Mac's AWS login."""
import json
import os
from pathlib import Path
import sys
import boto3

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analysis_helpers import inspect, summarize, paired, load_panel


def main():
    prefix = os.environ['PAIR_S3_PREFIX']
    bucket, key = prefix.removeprefix('s3://').split('/', 1)
    s3 = boto3.client('s3', region_name='us-east-1')
    outputs = {'checkpoint-100': json.loads((ROOT / 'baseline-100.json').read_text())['outputs']}
    training = {}
    for precision in ('fp16', 'fp32'):
        try:
            raw = json.loads(s3.get_object(Bucket=bucket,
                Key=key + '/' + precision + '/results/evaluation-summary.json')['Body'].read())
        except s3.exceptions.ClientError as exc:
            if exc.response['Error']['Code'] in ('NoSuchKey', '404', 'NotFound'):
                print(json.dumps(dict(status='waiting_for_other_branch', missing=precision)), flush=True)
                return
            raise
        assert raw['precision'] == precision and raw['target_updates'] == 200
        assert raw['evaluation_precision'] == 'bf16' and len(raw['outputs']) == 50
        outputs[precision + '-200'] = raw['outputs']
        training[precision] = raw['training']
    rows, data = load_panel()
    episodes = {k: [inspect(o, rows, data) for o in v] for k, v in outputs.items()}
    keys = [e['key'] for e in episodes['checkpoint-100']]
    assert all([e['key'] for e in values] == keys for values in episodes.values())
    pass8 = {}
    for label, values in episodes.items():
        per_target = {}
        for target in sorted({e['target'] for e in values}):
            selected = [e for e, o in zip(values, outputs[label])
                        if e['target'] == target and o['result']['item']['sample'] < 8]
            assert len(selected) == 8
            per_target[target] = int(any(e['success'] for e in selected))
        pass8[label] = dict(targets_recovered=sum(per_target.values()), targets=5,
                            pass_at_8=sum(per_target.values()) / 5, per_target=per_target)
    report = dict(status='complete', independent_raw_label_graph_history_audit='PASS',
        audited_episodes=150, training=training, pass_at_8=pass8,
        conditions={k: summarize(v) for k, v in episodes.items()},
        per_target={target: {k: summarize([e for e in values if e['target'] == target])
                     for k, values in episodes.items()} for target in sorted({e['target'] for e in episodes['checkpoint-100']})},
        comparisons={'fp16_minus_fp32': paired(episodes['fp32-200'], episodes['fp16-200']),
                     'fp16_minus_checkpoint100': paired(episodes['checkpoint-100'], episodes['fp16-200']),
                     'fp32_minus_checkpoint100': paired(episodes['checkpoint-100'], episodes['fp32-200'])},
        interpretation='One paired training seed from the same checkpoint and optimizer. Both evaluated in BF16 on fixed seeds for the same five training targets. Seed-bootstrap intervals describe evaluation sampling, not training-seed or new-target uncertainty.')
    directory = ROOT / 'results/paired-analysis'
    directory.mkdir(exist_ok=True)
    path = directory / 'results.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    s3.upload_file(str(path), bucket, key + '/analysis/results.json')
    print(json.dumps(dict(status='paired_analysis_complete',
        conditions={k: dict(hits=v['hits'], mean_gain=v['mean_gain']) for k, v in report['conditions'].items()})), flush=True)


if __name__ == '__main__':
    main()
