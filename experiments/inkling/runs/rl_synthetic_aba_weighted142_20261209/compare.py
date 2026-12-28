"""Summarize the saved weighted ABA arm and its matched equal-weight control."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONTROL = ROOT.parent / 'rl_synthetic_aba_positive_control_20261209/results/partial-credit'
WEIGHTED = ROOT / 'results'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluation_records(folder):
    return {int(path.stem): read(path) for path in folder.glob('[0-9]*.json')}


def describe(run):
    return {
        'updates': run['updates'],
        'baseline_exact': run['baseline']['exact'],
        'final_exact': run['final']['exact'],
        'samples': run['final']['samples'],
        'baseline_probability': run['baseline']['target_likelihood']['exact_probability'],
        'final_probability': run['final']['target_likelihood']['exact_probability'],
        'trajectory': [dict(step=step['step'],
                            matched=step['accepted_rollouts']['exact'],
                            exact_probability=step['target_likelihood']['exact_probability'])
                       for step in run['trajectory']],
        'baseline_position_accuracy': run['baseline']['position_accuracy'],
        'final_position_accuracy': run['final']['position_accuracy'],
        'final_counts': run['final']['counts'],
    }


def main():
    inputs = read(ROOT / 'comparison-inputs.json')
    assert digest(CONTROL / 'report.json') == inputs['equal_weight_report_sha256']
    assert digest(CONTROL / 'plan.json') == inputs['equal_weight_plan_sha256']
    equal_plan, weighted_plan = (read(p / 'plan.json') for p in (CONTROL, WEIGHTED))
    for key in ('messages', 'prompt_ids', 'initial', 'updates', 'group', 'eval_samples'):
        assert equal_plan[key] == weighted_plan[key], key
    assert weighted_plan['position_weights'] == [1, 4, 2]
    equal_config, weighted_config = (p['config'] for p in (equal_plan, weighted_plan))
    assert all(equal_config[key] == weighted_config[key] for key in equal_config if key != 'display_name')

    equal, weighted = (read(p / 'report.json') for p in (CONTROL, WEIGHTED))
    baseline_equal, baseline_weighted = (evaluation_records(p / 'baseline') for p in (CONTROL, WEIGHTED))
    eval_equal, eval_weighted = (evaluation_records(p / 'final') for p in (CONTROL, WEIGHTED))
    assert baseline_equal.keys() == baseline_weighted.keys() == eval_equal.keys() == eval_weighted.keys()
    assert len(eval_equal) == 48
    assert all(baseline_equal[s]['input_ids'] == baseline_weighted[s]['input_ids']
               and eval_equal[s]['sampling_params'] == eval_weighted[s]['sampling_params'] for s in eval_equal)
    baseline_token_agreement = sum(baseline_equal[s]['output_ids'] == baseline_weighted[s]['output_ids'] for s in eval_equal)
    paired = [(eval_equal[s]['label'] == 'ABA', eval_weighted[s]['label'] == 'ABA') for s in eval_equal]
    gains, losses = paired.count((False, True)), paired.count((True, False))
    n = gains + losses
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n)
    report = {
        'equal_weight': describe(equal),
        'weighted_1_4_2': describe(weighted),
        'same_initial_baseline_tokens_count': baseline_token_agreement,
        'paired_final_exact_match': {'samples': len(paired), 'weighted_only_exact': gains,
                                    'equal_only_exact': losses, 'weighted_minus_equal_pp': 100 * (gains - losses) / len(paired),
                                    'two_sided_exact_p': p},
        'weighted_minus_equal_final_target_probability_pp': 100 * (
            weighted['final']['target_likelihood']['exact_probability'] - equal['final']['target_likelihood']['exact_probability']),
        'limitation': 'One training run per reward rule. Paired sampling uncertainty does not measure variation across training runs.',
    }
    path = WEIGHTED / 'comparison.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n')
    temp.replace(path)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
