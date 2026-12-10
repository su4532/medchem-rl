P2X3 potency-bonus overfit sanity check, December 5, 2026

User-authorized replacement for the stopped TYK2 run. Train and evaluate on
the same graph, fixed starting compound, public IDs and protein context.

Environment bindingdb_patents_6d7841f9c3a5dd31__123b23595673:
196 compounds; 24 exact elites; 58 total measurements including the start
(floor(30% * 196)), leaving 57 new assays. Starting elite recall is 0%.
An independently checked legal route recovers all 24 elites in 25 measurements.
That evaluator-owned certificate and hidden labels never enter policy prompts.

Protein context is included in the stable system prefix for both train/eval.
The user chose the assay-cited GenBank Y07683.1 / CAA68947.1 sequence: 397 aa,
P126. It differs from recorded BindingDB/current UniProt P56373 only at residue
126 (R in UniProt). The conflict is retained in the canonical sequence registry.
private/sequence-provenance.json pins the exact sequence, registry file hashes,
source conflict and explicit user choice. Unreported tags are not invented.

Main reward per newly measured exact elite: 1/24. Auxiliary reward is .05 times
the improvement in best measured exact pActivity divided by the pool-best-minus-
start gap; total episode bonus is bounded by .05. Supplied start earns no action
reward. Continue to the fixed assay allowance; do not stop at the first elite.
Evaluation reports elite recall separately from the shaped training return.

Fresh free Inkling 2 Mini, rank-8 LoRA, learning rate 3e-5, eight rollouts/group.
Undiscounted reward-to-go, same-assay-index leave-one-out baseline, no group SD
normalization, clipped PPO loss (0.2), no critic or reference KL. No TYK2 update
or rollout is reused. Keep the frozen parent sources and evidence unchanged.

Eight optimizer updates, at most twelve groups. Eight fixed paired selection
seeds at zero updates and updates 2/4/8; early stop requires >=75% mean recall
and >=25 percentage-point gain. Final confirmation uses sixteen different paired
seeds per policy. All training, selection and confirmation seeds are disjoint.
These are same-instance overfit results, not held-out environment generalization.

Only the explicitly free model/storage route is allowed; no paid fallback or
plan change. Retain the untrained sampler and latest resumable checkpoint;
prune only intermediate checkpoints created by this run. Preserve raw requests,
responses, tokens, sampling log probabilities, likelihood/gradient audits and
optimizer resume state. The bounded supervisor retries transient interruptions
at most three times and runs independent graph/reward replay and plotting.

Resume with identical frozen files:
  .venv-tinker/bin/python -u rl_overfit_p2x3_bonus30_20261205/source/run.py

Status: results/progress.json, results/operation.json, results/supervisor.json
Logs: launcher.log, supervisor.log
Final results: results/report.json, results/REPORT.txt, results/learning-curve.png
