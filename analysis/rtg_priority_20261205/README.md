This is a separately frozen priority revision; the original sweep sources and configurations remain unchanged.

The user approved addressing weak statistical evidence, selection bias, reward alignment, missing cheap controls and slow broad screening. The revised order is:

1. Park the old exploratory supervisor and current third screen gracefully. Preserve its committed weights, optimizer state, partial validation requests and recovery journal. It can resume using its original config.
2. Lock the bonus and elite-only checkpoints after the same eight training campaigns. Evaluate both plus untrained weights on all ten validation campaigns with five fresh paired rollout seeds. No training or checkpoint selection occurs in this step.
3. Only if the bonus arm has a positive point difference versus both comparators, repeat its eight-campaign protocol with a different training sampling seed, same zero-update initialization, same campaigns, allowance, reward, hyperparameters and five validation seeds.
4. Only if that replication also improves over its matched untrained baseline, continue the original confirmed bonus checkpoint through one full training pass. Select using the original two-seed validation schedule; then lock the selected checkpoint before final confirmation with a different five-seed set.
5. Only after positive final confirmation, run the reserved new holdout once with the locked baseline and selected full-pass policy. All gates use positive point differences, not significance thresholds. Report intervals and failures regardless of direction.

This reduces additional configuration search. All existing configurations/results remain reportable, including parked/incomplete runs. Full-pass training still has one training seed; second-seed replication covers the original eight-campaign protocol only. Fresh seeds on the validation campaigns reduce rollout noise but do not turn validation into independent data. The new holdout remains excluded from tuning.

Separately, `controls.py` makes no model calls. It evaluates three public-observation policies at 5% and 10% allowance on validation only, with 32 random seeds per campaign: uniform legal branch-distance plus uniform endpoint, highest measured exact-potency branch with a random legal distance, and a local version preferring the smallest available distance. These are deliberately simple legal heuristics, not trained QSAR models. They use the same stage/menu contract and cannot see unmeasured activities.

The controls also compute evaluator-only budget bounds. The upper bound uses remaining assay slots and elites individually reachable within the budget; it can be loose because routes to multiple elites can conflict. A greedy clairvoyant policy legally routes to the nearest remaining elite; its achieved score is a feasible lower bound on optimal recall, not an exact oracle optimum or deployable baseline. Both are labeled separately from ordinary policy results.

`POLO.md` records the related paper and what might transfer. The active reward is unchanged; POLO-style reward/loss changes would require a separate experiment.

Outputs stay in the existing results hierarchy:
`/home/adityashah/cluster-results/local/medchem-rl/rtg-priority-20261205`

`monitor.json` tracks live model work; `cheap-controls/monitor.json` tracks the independent CPU controls. The original sweep's monitor stops updating after takeover; use this new monitor. `plan.json` fixes selected checkpoints, seeds, recovery and gates before evaluation. The supervisor uses the original free Inkling model and storage checks with no paid fallback. Five offline tests check public-input isolation, budget bounds against an exact small fixture, reproducibility and replication/seed configuration.
