"""Fixed-N, paired inference for one checkpoint on entirely fresh seeds."""
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import statistics
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def exact_signflip(differences):
    distribution={0:1}
    for difference in differences:
        if type(difference) is not int:raise ValueError('Integer elite-count differences required')
        updated=defaultdict(int)
        for value,count in distribution.items():
            updated[value+difference]+=count
            updated[value-difference]+=count
        distribution=dict(updated)
    observed=sum(differences);denominator=2**len(differences)
    assert sum(distribution.values())==denominator
    two=sum(count for value,count in distribution.items() if abs(value)>=abs(observed))
    greater=sum(count for value,count in distribution.items() if value>=observed)
    return dict(p_two_sided=float(Fraction(two,denominator)),p_one_sided_greater=float(Fraction(greater,denominator)),
                two_sided_numerator=str(two),denominator=str(denominator),support_size=len(distribution))


def bootstrap_interval(differences,repetitions,seed,elite_count):
    rng=np.random.default_rng(seed);values=np.asarray(differences,dtype=np.float64);draws=[]
    for start in range(0,repetitions,4096):
        indices=rng.integers(0,len(values),size=(min(4096,repetitions-start),len(values)))
        draws.append(values[indices].mean(axis=1)*100/elite_count)
    return np.quantile(np.concatenate(draws),[.025,.975]).tolist()


def main():
    plan=json.loads((ROOT/'plan.json').read_text());pairs=json.loads((ROOT/'pairs.json').read_text())
    replay=json.loads((ROOT/'results/independent-replay.json').read_text())
    assert replay['status']=='pass' and replay['completed_episodes']==2*plan['paired_seeds']
    rows=[];baseline=[];trained=[]
    for pair in pairs:
        values={}
        for condition in ['baseline','checkpoint25']:
            path=ROOT/'results/pairs'/f"pair-{pair['pair']:03d}"/('sample-'+condition)/'result.json'
            result=json.loads(path.read_text())
            assert result['seed']==pair['seed'] and result['behavior_version']==plan['policies'][condition]['sampler']
            assert result['elite_count']==24 and result['measurements']<=58
            values[condition]=result
        baseline.append(values['baseline']);trained.append(values['checkpoint25'])
        rows.append(dict(pair=pair['pair'],seed=pair['seed'],
            baseline_elites=values['baseline']['elite_recovered'],checkpoint25_elites=values['checkpoint25']['elite_recovered']))
    assert len(rows)==plan['paired_seeds']==80
    differences=[r['checkpoint25_elites']-r['baseline_elites'] for r in rows]
    test=exact_signflip(differences);delta=statistics.mean(differences)*100/24
    def summary(results):
        return dict(rollouts=len(results),mean_elite_recall_percent=statistics.mean(r['elite_recall_percent'] for r in results),
            mean_starting_elite_recall_percent=statistics.mean(r['starting_elite_recall_percent'] for r in results),
            mean_elites_recovered=statistics.mean(r['elite_recovered'] for r in results),
            mean_measurements_used=statistics.mean(r['measurements'] for r in results),
            terminations={name:sum(r['termination']==name for r in results) for name in sorted({r['termination'] for r in results})})
    report=dict(status='complete',analysis_plan='plan.json',environment_count=1,pool_compounds=196,elite_count=24,
        assay_allowance_including_start=58,assay_budget_percent=30,paired_seeds=80,
        baseline=summary(baseline),checkpoint25=summary(trained),mean_delta_pp=delta,
        paired_bootstrap_95_percent_interval_pp=bootstrap_interval(differences,plan['bootstrap_repetitions'],plan['bootstrap_seed'],24),
        primary_test=dict(method='Exact paired sign-flip distribution, integer dynamic programming',alpha=plan['alpha'],
            family_size=1,**test),
        significant_improvement=delta>0 and test['p_two_sided']<plan['alpha'],
        significant_decline=delta<0 and test['p_two_sided']<plan['alpha'],
        pairs=rows,completed_at=time.time(),
        limitation='One trained checkpoint on the same training environment/start. Seeds replicate rollouts, not training runs or independent targets. Sign-flip validity assumes within-pair label exchangeability under the null.')
    (ROOT/'results/report.json').write_text(json.dumps(report,indent=2)+'\n')
    text=(f"P2X3 checkpoint25 fresh-seed confirmation\n80 paired seeds; 160 rollouts; 58 measurements including start (30%).\n"
          f"Untrained elite recall: {report['baseline']['mean_elite_recall_percent']:.4f}%\n"
          f"Checkpoint25 elite recall: {report['checkpoint25']['mean_elite_recall_percent']:.4f}%\n"
          f"Difference: {delta:+.4f} percentage points\n"
          f"Exact paired two-sided p: {test['p_two_sided']:.10g}; alpha={plan['alpha']}\n"
          f"Paired bootstrap95% interval: {report['paired_bootstrap_95_percent_interval_pp']}\n"
          f"Significant improvement: {report['significant_improvement']}\n"
          f"Independent replay: PASS\nSame environment/start; no cross-target generalization claim.\n")
    (ROOT/'results/REPORT.txt').write_text(text)
    print(text,flush=True)


if __name__=='__main__':main()
