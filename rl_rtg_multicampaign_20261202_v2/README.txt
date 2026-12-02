Multi-campaign normalized elite reward-to-go pilot, December 2, 2026

Uses Douglas's per-assay chronological credit rule (commit 48847f2) inside the
prepared multi-campaign lifecycle. Immediate reward is 1 / full-pool exact elite
count for each new distinct elite; gamma=1; leave-one-out baseline at the same
assay index; zero return after termination. Branch, selection and corrections
share assay credit. Prompt tokens are masked. All-zero TURN advantages skip the
update; equal terminal totals alone do not imply that an update must be skipped.
Loss is divided by group_size*2048. Inkling effort=0.05, LR=1e-5, rank16 LoRA.
Only the free model route and free checkpoint-storage plan are accepted.

Shared frozen panel: ../rl_elite_recall_20261201/panel (portable Git symlink).
100/10/10 split, 98 eligible training views; fixed 5% allowance including start.
Original terminal-credit code/configs and Douglas's runs are preserved.
The new run changes credit, effort and group-size loss scaling; it is not a
matched causal comparison against the earlier terminal-credit experiments.

Smoke: eight attempts/group, at most three groups or one actual update, 64,000
completion tokens, 200 sample calls, one hour including initialization/evaluation.
A short training campaign was selected using previous offline random-policy
controls only. No new model outcomes or held-out outcomes were used to choose it.
Pilot: eight attempts/group, up to 12 updates/24 groups, 2 million completion
tokens, 4,000 sample calls, four hours. Stop also after eight consecutive groups
without informative per-turn advantages. First four distinct training views are
ordered by prior offline random-policy discovery rate to establish a signal;
remaining campaigns follow the original seeded shuffle. Validation baseline,
every eight groups, and end; one paired seed per each of ten validation campaigns.
Ties retain the earlier checkpoint. Final test is never launched automatically.

Run offline checks with the environment from the prepared runner:
  python -B -m unittest discover -s rl_rtg_multicampaign_20261202/source -p 'test_*.py' -v

The monitor reads ~/.config/tinker/api-key without printing it. It starts a fresh
smoke and starts a fresh pilot only if the smoke has a committed checkpoint,
positive actual update count, passing likelihood guard and completed evaluation.
Each run has a separate fresh adapter; smoke weights do not seed the pilot.
  python -u rl_rtg_multicampaign_20261202_v2/source/monitor.py --output /absolute/path/to/new/output

Monitor writes monitor.json every 15 seconds, launch.json, smoke-gate.json,
smoke/runner.log and pilot/runner.log. Progress, usage, credit.json, likelihood
audits and optimizer receipts are in each run. One sampling-only poisoned-client
failure may resume with the same counters/deadline. An uncertain optimizer
attempt always blocks automatic retry. No hyperparameter changes, cap expansion,
paid fallback, or final test are automatic. Inspect validation before defining
any separately frozen follow-up. A small pilot does not guarantee improvement.

Tinker holds model weights remotely; this PC runs the coordinator/renderer.
Live access was authenticated before launch, and free storage had no checkpoints.
The account balance is checked by the service when requests are attempted.
See the prepared runner's README for dependency installation and manual recovery.

Transport revision v2 exports/caches sampling snapshots from the current trainer.
The initial v1 was interrupted during validation-sampler initialization, before
any optimizer update. A request entered sampling during shutdown; its full
allowance is retained in the inherited counters. Source/evidence are preserved.
The v2 smoke inherits the original usage counters and one-hour deadline.
32 offline tests, including direct current/old-policy sampler reuse, passed.
