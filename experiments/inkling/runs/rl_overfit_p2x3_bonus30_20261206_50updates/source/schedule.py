"""Versioned training seeds and descriptive same-instance stopping rules."""
import math
import random
import statistics


def training_seeds(config, group):
    base = config['training_seed_base'] if group < config['seed_switch_group'] else config['continuation_training_seed_base']
    return [base+group*100+i for i in range(config['group_size'])]


def paired_interval(values, repeats, seed):
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(repeats))
    return [draws[int(.025*repeats)],draws[min(repeats-1,int(.975*repeats))]]


def stopping_decision(history, config, baseline_recall):
    rules = config['early_stopping']
    if not history:
        return dict(stop=False,reason=None)
    updates=[r['update'] for r in history]
    if updates != sorted(set(updates)):
        raise ValueError('Evaluation history must have distinct increasing update counts')
    for result in history:
        scores=result['per_seed_recall_percent']
        if result['seeds'] != config['selection_seeds'] or len(scores) != len(config['selection_seeds']):
            raise ValueError('Stopping evaluations must use the fixed paired seed set')
        if any(not math.isfinite(x) or not 0 <= x <= 100 for x in scores):
            raise ValueError('Invalid recall score')
        if not math.isclose(statistics.mean(scores),result['mean_recall_percent'],abs_tol=1e-9):
            raise ValueError('Evaluation mean disagrees with per-seed scores')
    latest=history[-1]
    score=latest['mean_recall_percent']
    result=dict(stop=False,reason=None,update=latest['update'],mean_recall_percent=score,
                improvement_over_untrained_pp=score-baseline_recall)
    if score >= rules['near_ceiling_mean_recall_percent'] and score-baseline_recall >= config['success_threshold_gain_pp']:
        return dict(result,stop=True,reason='near_ceiling')
    window=rules['plateau_evaluations']
    if latest['update'] < rules['plateau_min_updates'] or len(history)<window:
        return result
    recent=history[-window:]
    width=max(r['mean_recall_percent'] for r in recent)-min(r['mean_recall_percent'] for r in recent)
    delta=[b-a for a,b in zip(recent[0]['per_seed_recall_percent'],recent[-1]['per_seed_recall_percent'],strict=True)]
    interval=paired_interval(delta,rules['bootstrap_repeats'],rules['bootstrap_seed'])
    plateau=width <= rules['plateau_mean_range_pp'] and interval[1] <= rules['plateau_paired_upper95_pp']
    return dict(result,stop=plateau,reason='plateau' if plateau else None,
                plateau_window_updates=[r['update'] for r in recent],mean_range_pp=width,
                last_vs_first_mean_gain_pp=statistics.mean(delta),paired_bootstrap_95_interval_pp=interval,
                caveat='Descriptive stopping rule for this fixed instance and seed set; not proof of convergence or a formal sequential test.')
