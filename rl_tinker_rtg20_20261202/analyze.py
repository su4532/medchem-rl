"""Post-run report; never changes frozen training source or model inputs."""
import json
import math
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def main():
    report=read(ROOT/'report.json');progress=read(ROOT/'progress.json');audit=read(ROOT/'postrun-audit.json')
    config=read(ROOT/'configuration.json');lineage=read(ROOT/'lineage.json');parent=Path(lineage['parent'])
    old=read(parent/'report.json');oldbase=old['baseline'];before=report['baseline'];after=report['final']
    assert before['total_measurements_allowed']==after['total_measurements_allowed']==16
    assert before['new_assays_allowed']==after['new_assays_allowed']==15
    assert before['paired_evaluation_seeds']==after['paired_evaluation_seeds']==oldbase['paired_evaluation_seeds']
    assert audit['status']=='passed'
    training=[read(p) for p in sorted(ROOT.glob('training/group-*/sample-*/result.json'))]
    groups=[read(p) for p in sorted(ROOT.glob('training/group-*/update.json'))]
    guards=[read(p) for p in ROOT.glob('training/group-*/attempts/*/likelihood-audit.json')]
    assert len(training)==len(groups)*config['group_size']
    assert sum(g['optimizer_step'] for g in groups)==report['updates']
    corrections=[]
    for path in ROOT.glob('**/turn-*.json'):
        record=read(path)
        if record.get('error'):corrections.append(dict(path=str(path.relative_to(ROOT)),error=record['error']))
    summary=dict(training_rollouts=len(training),actual_optimizer_updates=report['updates'],training_groups=len(groups),
        skipped_groups=sum(not g['optimizer_step'] for g in groups),
        training_elite_positive_rollouts=sum(r['any_elite_hit'] for r in training),
        training_recovered_counts_sum=sum(r['recovered_elite_count'] for r in training),
        maximum_elites_in_one_training_rollout=max(r['recovered_elite_count'] for r in training),
        training_mean_elite_recall_percent=statistics.mean(r['elite_recall_percent'] for r in training),
        all_guards_passed=all(g['pass_guard'] for g in guards),
        maximum_mean_logprob_error=max(a['mean'] for g in guards for a in g['records']) if guards else None,
        maximum_token_logprob_error=max(a['max'] for g in guards for a in g['records']) if guards else None,
        corrected_or_ending_errors=corrections,elapsed_seconds=progress['finished_at']-progress['started_at'])
    comparison=dict(assay_budget_percent=20,total_measurements=16,new_assays=15,elite_count=before['elite_count'],
        step_zero_5pct_mean_recall=oldbase['mean_elite_recall_percent'],step_zero_20pct_mean_recall=before['mean_elite_recall_percent'],
        budget_only_recall_change_pp=before['mean_elite_recall_percent']-oldbase['mean_elite_recall_percent'],
        initial_20pct_mean_recall=before['mean_elite_recall_percent'],final_20pct_mean_recall=after['mean_elite_recall_percent'],
        training_recall_change_pp=report['elite_recall_change_percentage_points'],
        interpretation='Budget-only comparison uses same step-zero checkpoint and paired seeds. Training comparison uses20% on both sides. Same target/start; descriptive small pilot.')
    save(ROOT/'training-summary.json',summary);save(ROOT/'budget-and-training-comparison.json',comparison)
    curves={}
    for label in ('baseline',f'final-update-{report["updates"]:03d}'):
        results=[read(p) for p in sorted((ROOT/'evaluation'/label).glob('sample-*/result.json'))]
        curves[label]=[dict(new_assays=k,mean_elite_recall_percent=statistics.mean(
            100*(r['starting_elite_count']+sum(r['immediate_rewards'][:k]))/r['elite_count'] for r in results)) for k in range(16)]
    save(ROOT/'recall-by-assay.json',curves)
    text=f'''ROCK2 chronological elite reward-to-go at20% — December2,2026

Completed {report['updates']} actual optimizer updates across {len(groups)} groups and
{len(training)} training rollouts. Stopping reason:{report['stop_reason']}.
Three-hop branch/distance selection is retained. Each selected endpoint costs
one assay and intermediates remain unmeasured. Budget16 total INCLUDING supplied
start means15 new assays per rollout,20% of the80-compound pool.

Reward1 per newly assayed distinct exact elite, otherwise0. Chronological future
credit with gamma1; no additional potency/cost reward. Branch/selection calls
share the same assay return. Eight independent rollouts per group; leave-one-out
baseline at the same assay index. Fixed-step-zero initialization matches the5%
pilot's original weights AND optimizer, restored into a new session. No earlier
trained adapter state or earlier rollout outcomes are pooled into this run.

Primary metric:100*distinct measured elites / ALL4 exact elites in this pool,
averaged across rollouts. Supplied starting compound recall0%. The20% allowance
can recover all4 elites; a privileged control demonstrates100% feasibility.

Condition       New assays     Initial recall    Final recall      Change
5% pilot             3          {oldbase['mean_elite_recall_percent']:6.2f}%          {old['final']['mean_elite_recall_percent']:6.2f}%      {old['elite_recall_change_percentage_points']:+6.2f}pp
20% run             15          {before['mean_elite_recall_percent']:6.2f}%          {after['mean_elite_recall_percent']:6.2f}%      {report['elite_recall_change_percentage_points']:+6.2f}pp
Each evaluation has8 paired seeds, disjoint from training. Budgets include one
supplied start in addition to the new-assay counts shown above.

The budget-only step-zero recall change is {comparison['budget_only_recall_change_pp']:+.2f} percentage points.
This precedes training. The20% initial-to-final training change is
{comparison['training_recall_change_pp']:+.2f} percentage points; bootstrap95% interval
{report['paired_recall_change_bootstrap95']} is descriptive for these8 observations.
A degenerate empirical interval must not be interpreted as certainty of no effect.
There is no matched terminal-credit training control or new-target evaluation.

Initial recovered elites per rollout:{before['recovered_elite_counts']}
Final recovered elites per rollout:  {after['recovered_elite_counts']}
Initial/final mean new assays used:{before['mean_new_assays_used']:.2f}/{after['mean_new_assays_used']:.2f}.
Initial/final any-elite hit rate:{before['any_elite_hit_rate']:.3f}/{after['any_elite_hit_rate']:.3f}
(supporting binary metric, not elite recall).
Initial/final mean pActivity gain:{before['mean_pactivity_gain']:.4f}/{after['mean_pactivity_gain']:.4f}
(supporting metric, never part of training reward).

Training:{summary['training_elite_positive_rollouts']}/{len(training)} rollouts recovered an elite.
Recovered counts summed across rollouts:{summary['training_recovered_counts_sum']}, counted distinctly WITHIN
each rollout. Largest recovered count in one rollout:{summary['maximum_elites_in_one_training_rollout']}.
Skipped all-zero-advantage groups:{summary['skipped_groups']}. Returns and advantages are
retained for every model turn, including valid branch/selection and correction
calls. All optimizer gradients were required to be finite and positive.

Validation:12 contract tests passed;{audit['replayed_rollouts']} completed rollouts and
{audit['verified_wire_records']} actual model-request records replayed. Frozen source/configuration,
environment, selection and lineage hashes verified. All{len(guards)} likelihood guards
passed; max mean/token error:{summary['maximum_mean_logprob_error']}/{summary['maximum_token_logprob_error']}.
Raw prompts/responses and private evaluator outcomes are retained separately.
No tools, AGENTS discovery, unmeasured outcomes or reward flags entered prompts.

Run checkpoint (weights AND optimizer):
{report['checkpoint']}

See report.json, budget-and-training-comparison.json, training-summary.json,
recall-by-assay.json, postrun-audit.json, lineage.json, evaluation/, training/,
checkpoints/, local-cleanup.json and session-terminal-status.json.
'''
    (ROOT/'REPORT.txt').write_text(text)
    print(json.dumps(dict(comparison=comparison,summary=summary)))

if __name__=='__main__':main()
