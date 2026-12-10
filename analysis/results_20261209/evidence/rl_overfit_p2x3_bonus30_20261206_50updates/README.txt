P2X3 50-update potency-bonus overfit continuation — December 6, 2026

User-authorized extension of rl_overfit_p2x3_bonus30_20261205. Two optimizer
updates were committed before the handoff. Restore weights AND optimizer from
that update-2 checkpoint; train to 50 TOTAL actual updates, not 50 additional.
The parent source/config/evidence remain unchanged. Its partial update-2
evaluation is preserved in the parent and is not used for checkpoint selection.

Same P2X3 instance, starting compound, 196 compounds, 24 exact elites, and 58
total measurements including the supplied start (30% rounded down). All 24
elites are legally recoverable within 25 total measurements. Continue after
elite hits until the allowance ends. Evaluation is macro elite recall over
rollout repetitions of this same instance, not held-out target generalization.

The full 397-aa assay-cited P126 protein sequence remains in the stable system
prefix in both training and evaluation. The user-selected GenBank sequence,
its R126/P126 source conflict, private provenance, registry receipt and original
prompt/data snapshots are copied byte-for-byte from the parent.

Model, reward, loss and sampling settings are unchanged: free Inkling 2 Mini,
rank-8 LoRA, learning rate 3e-5, eight rollouts/group, undiscounted reward-to-go,
same-index leave-one-out baseline without group SD normalization, PPO clip .2.
Per new elite reward is 1/24; the best-potency improvement bonus telescopes to
at most .05 per episode. No reference KL or critic is added.

Evaluate at updates 5,10,...,50 on the same eight paired selection seeds. Keep
the untrained baseline, latest resumable state and best trained checkpoint by
selection mean recall. Lock the best trained checkpoint before the final
sixteen fresh paired-seed comparison against the untrained sampler. Keep the
latest training state separately for possible future continuation.

Early stopping, fixed before additional updates:
  Near ceiling: selection mean recall >=95% and gain >=25 percentage points
  over the matched untrained baseline.
  Plateau: at least 25 updates and five scheduled evaluations; their mean
  recall range must be <=2 pp and the 95% paired-bootstrap upper bound for
  last-versus-first improvement must be <=2 pp. These five evaluations span
  20 updates. This is a descriptive fixed-instance stopping heuristic, not a
  formal sequential test or proof of convergence.
Stop at 50 actual updates otherwise. A safety allowance of 100 sampled groups
permits skipped zero-advantage groups; hitting it before 50 is reported as
needing attention rather than successful completion of the requested budget.

Historical groups 0/1 retain their original seeds. New groups use a separate
training seed namespace, preventing collisions with fixed selection or fresh
confirmation seeds as the group allowance expands. The prompt and action
protocol do not change. New scientific settings belong to this version only.

Inherited completed training and baseline evidence is hard-linked to save disk.
Existing evidence is read-only to the new run. Live progress/usage/mappings are
independent copies. Parent checkpoints and samplers are borrowed, never entered
into this continuation's deletion ownership list. Only newly created intermediate
checkpoints may be pruned. Best/latest states remain on the free storage plan.

Run (explicit live command):
  .venv-tinker/bin/python -u rl_overfit_p2x3_bonus30_20261206_50updates/source/run.py

The bounded supervisor resumes transient failures from committed weights and
optimizer (at most three retries), preserving partial sampling and uncertain-
update evidence. It independently replays graph legality, charges and rewards
and generates the final comparison and learning curve. No paid fallback or
storage-plan change is allowed. Individual API operations retain a 900s bound.

Status: results/progress.json, results/operation.json, results/supervisor.json
Evaluations: results/evaluations/update-*/summary.json
Stopping evidence: results/evaluation-history.json, results/stopping-decision.json
Final: results/report.json, results/REPORT.txt, results/learning-curve.png
