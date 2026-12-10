TYK2 single-environment potency-bonus overfit sanity check, December 5, 2026

User request: train and evaluate on the same larger environment, with a 30%
assay allowance, and verify that all elites can be recovered within budget.

Environment: bindingdb_patents_0e51e80e8175dadc__74fbb96d8dd8
168 compounds; five exact-valued elites; 50 total measurements including the
supplied starting compound, leaving 49 new assays. Starting elite recall is 0%.
An independently checked legal route measures all five elites in six total
measurements. The evaluator-only route is in private/all-elites-route.json.
The policy never receives elite labels, the route or unmeasured activities.

Protein context: human TYK2 residues 580-1182, C936A/C1142A, 603 amino acids.
The recorded BindingDB target chain exactly matches the corresponding slice
of UniProt P29597 with those mutations. Purification tags are unspecified.
Sequence provenance/checksums are private; the sequence and fixed assay context
are present in the stable system prefix for both training and evaluation.

Reward: newly assayed distinct elites / five, plus 0.05 times the increase in
best measured exact pActivity divided by the full-pool best-minus-start gap.
The auxiliary episode bonus is bounded by 0.05. Supplied start earns no action
reward. Evaluation reports unshaped elite recall separately from shaped return.
Use the fixed allowance rather than stopping at the first elite hit.

Training: free Inkling 2 Mini, fresh rank-8 LoRA, Adam learning rate 3e-5,
eight independent rollouts per group, undiscounted reward-to-go and same-index
leave-one-out advantages without standard-deviation normalization, clipped
PPO loss with clip 0.2, no learned critic or reference KL. This derives from
Aditya's December 4 frozen bonus implementation; that implementation is intact.
Rank 8 controls storage; the higher learning rate deliberately targets overfit.

Schedule: eight optimizer updates, at most twelve sampled groups. Selection
evaluation uses eight fixed paired seeds at zero updates and updates 2, 4, 8.
Early stopping requires mean recall >=75% and gain >=25 percentage points.
Final confirmation compares the last committed policy and the untrained policy
on sixteen different paired seeds, unused for early stopping. Success requires
the same two thresholds on that final comparison. Failure is reportable.
This is an instance overfit check, not a held-out generalization experiment.

Only the free route is permitted. No paid fallback, top-up or storage-plan
change is authorized. Before launch the account had 51 checkpoints and
93,622,822,417 bytes stored, with zero effective storage cost. Keep the initial
sampler and latest resumable state; delete only intermediate checkpoints owned
by this new run. Do not remove any older experiment's checkpoints.

Resume using the identical frozen files and environment:
  .venv-tinker/bin/python -u rl_overfit_bonus30_20261205/source/run.py
The runner locks results/run.lock and validates frozen-hashes.json. Each
committed group preserves behavior samples, likelihood/gradient evidence and
weights with optimizer. An interrupted update resumes from the preceding
committed state and replays its saved samples. Sampling requests/responses,
input IDs, output IDs and sampling log probabilities remain private evidence.

Status: results/progress.json and results/operation.json
Log: launcher.log
Final output: results/report.json

The earlier rl_overfit_bonus_20261205 directory was a prepared 54-compound
draft superseded before any live model calls by the user's larger-pool request.
