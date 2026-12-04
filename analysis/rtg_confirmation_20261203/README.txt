Locked five-seed checkpoint confirmation and gated final test

The full epoch completed98campaigns and58updates. Its best one-seed validation
score was11.3743%, versus3.2982% for the initial policy. The final checkpoint
scored1.5789%. This workflow confirms the PRESELECTED best checkpoint rather
than selecting a new checkpoint using the fresh seeds.

plan.json locks both state/sampler paths, five fresh validation seeds, five
independent test seeds, and the gate BEFORE any new policy rollouts. Existing
checkpoint-selection/training seeds are excluded. Both models receive the same
seed set within each phase. Validation:10campaigns*5seeds*2models=100episodes.
If the selected model's macro validation recall is higher than the base model,
the monitor automatically runs the previously locked test comparison, also100
episodes. This is a positive POINT ESTIMATE gate, not a significance claim.
A nonpositive validation difference leaves test untouched and records a need
for method revision. There is no automatic checkpoint reselection or training.

Only the free Inkling sampler is used. No TrainingClient, forward/backward,
optimizer, checkpoint creation/deletion or paid-model fallback is invoked.
The audited frozen full-run renderer and environment are imported read-only.
All episodes share one eight-call semaphore; campaign state is episode-local.
Interrupted requests are conservatively charged; successful turns replay from
saved observations/actions. A supervisor retries transient sampling failures
up to three times with the same frozen checkpoints, seeds and inputs.

Run using the existing tested environment from the repository root:
  python -B -m unittest discover -s analysis/rtg_confirmation_20261203 -p 'test_*.py' -v
  python -u analysis/rtg_confirmation_20261203/run.py --output /absolute/path/to/new/results
The supervisor reads ~/.config/tinker/api-key and never prints it.

monitor.json updates every15seconds with phase and completed episodes/turns.
The phase comparison.json records macro recall, failures, paired mean change,
and a95% hierarchical paired bootstrap interval: sample campaigns, then paired
seeds within campaigns. Only10campaigns are available, so this is exploratory
uncertainty; repeated selection on validation is not a clean external test.
Failures remain in means. Final test results must not be used for more tuning
and then presented as an untouched evaluation.

comparison.json, episodes.csv, decision.json and confirmation.png are generated
automatically inside the ONE existing result directory. Raw requests/responses
remain there for audit; no files are copied to the Mac. No weights are changed.
