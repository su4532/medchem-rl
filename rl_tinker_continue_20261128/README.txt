Inkling continuation to 100 total updates — November 28, 2026

User authorized continuing after the five-update pilot and direct weight check.
Resume its update-5 training checkpoint with optimizer state. The model, ROR-gamma
80-compound environment, fixed start, three new assays, shaped reward, rank16,
LR1e-5, optimizer settings, PPO loss, temperature1, effort0.2, 4,096 output-token
cap and rationale-only history are unchanged. Source/run.py, environment.py,
common.py, the panel and original tests are copied byte-for-byte. New orchestration
is source/continuation.py. The old pilot remains frozen and separate.

Run to 100 actual total optimizer updates, bounded by 200 total groups and
16 hours from setup. Checkpoints are committed after every actual update.
Evaluation: 64 paired seeds each at baseline and updates5,20,50,100. The first16
baseline/update5 episodes are exact copies of the pilot's raw records, with
source paths and hashes in lineage.json; the other48 per condition are new.
Training seeds do not overlap evaluation seeds. This is an exploratory learning
curve on one training environment/start, not new-target generalization.

Use only thinkingmachines/Inkling-2-Mini:peft:65536:free. Authentication, model
availability, current $0 token rates and free storage were verified before launch.
The account had seven checkpoints using about12.84GiB. No paid fallback, top-up,
or storage-plan change. Keep the original seven checkpoints; among checkpoints
created by this continuation, keep the latest two plus milestones20,50,100.
Delete older continuation checkpoints only after their replacement is durably
committed; preserve every rollout, request, response, gradient receipt and deletion
receipt locally. Milestone sampler checkpoints remain available for inference.

A process lock prevents duplicate workers. Each gradient attempt has a separate
journal. Restart restores the last committed checkpoint with optimizer, replays
completed decisions and never counts infrastructure failures as zero reward.
After an uncertain optimizer/save reply, a new client restores the prior known
checkpoint; no update is blindly repeated against the uncertain live model.

Launch from project root:
.venv-tinker/bin/python -u rl_tinker_continue_20261128/source/continuation.py

The launcher detaches the process and uses macOS caffeinate only while that
process lives. Logs: runner.log. Live phase: status.json. Durable resume state:
progress.json. Evaluation curve: learning-curve.json. No AWS/IPD/Hyak resources.
