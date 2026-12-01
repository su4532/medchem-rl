Five-target Qwen3-8B elite-recovery RL pilot, November 26, 2026

Precision continuation (v3): v2 stopped before its group-11 optimizer update
because three of 53,102 sampled-token likelihood differences exceeded 1 nat.
The original cached BF16 likelihood was reproduced exactly. FP32 cached and
full teacher forcing agreed to about 0.0001 nat on the worst token; FP32 teacher
forcing passed the original thresholds on all three affected turns. This version
retries only failing turns with frozen base parameters temporarily in FP32 through
backward. Trainable LoRA parameters and optimizer tensors retain their precision;
base BF16 bytes are restored before any subsequent sampling. Mean .05 / max 1 nat
audit limits, the loss, reward, and sampling policy are unchanged. Tiny-model and
real-8B tests check gradients, precision restoration, and unchanged parameter bytes.

lineage.json records the preserved v2 run and checkpoint: inherit 100 baseline
episodes, 11 completed groups (two actual updates), and the already sampled group
11. That group is trained once using the repaired likelihood computation. The v2
source, evidence, and checkpoint remain in their original directory/S3 prefix.
The same instance has a verified shutdown at 2026-11-27 01:51:23 UTC, less than
ten hours after launch (~$34 maximum compute). The current driver stops before
that timer and the instance is explicitly terminated once results are secured.

User-approved contract: best >3x stronger than the all-compound P95; any exact
assayed compound within 3x of the optimum succeeds. Binary terminal reward, no
assay penalty. Budget floor(0.05*N) includes the supplied weak-decile start.
Model chooses measured branch and exact graph-edit distance 1, 2, or 3, then any
unmeasured endpoint in that shell. Branches only unlock after measurement.
One sentence per prior decision carries into the next fresh call alongside the
complete measurement ledger. The full original per-turn tokens are retained
privately for gradient computation. No AGENTS files or external tools enter the
policy's messages. This is local open-weight training, not Codex SDK inference.

Panel selection is frozen in panel/manifest.json: sort by N then environment ID,
require N>=80 (at least three new measurements), certified gap and budget-feasible
elite reachability, accept five distinct targets and provenance groups. This is
a short-episode pilot selected without model outcomes. The legal-action random
baseline was run only after selection. Historical environment files, trainers,
and running benchmark states are unchanged.

Initial bounded training: pinned Qwen3-8B BF16; rank-16 all-linear LoRA, alpha 32,
dropout zero; AdamW lr 1e-5, weight decay zero, clip grad norm 1; 25 fresh groups,
8 episodes/group, five groups per target in round-robin order. 20 untouched-base
and 20 final-adapter evaluation episodes per target, separate fixed sampling seeds.
Same environments and starts are used for train/eval deliberately. These scores
measure in-sample learning/memorization and do not demonstrate generalization.

Thinking enabled; 4096 generated tokens per call; 32768 full sequence guard;
full-vocabulary temperature 1, no top-k/top-p truncation. Output cap failure
cannot execute partial JSON. Invalid actions receive up to two corrections.
Infrastructure interruption, including context overflow/OOM, is not reward zero.
Protocol failures terminate the episode; recovery already achieved still earns
1, consistent with the binary task. Success remains hidden during the episode.

GRPO: center binary returns within an identical environment/start group, no
standard-deviation scaling, KL coefficient zero. Every sampled assistant token
(including local thinking, JSON, rationale, EOS and rejected attempts) is scored
once under its original input. Prompt/ledger/copied rationale tokens are masked.
Each turn is a separate attention sequence; gradients accumulate before a single
optimizer update. Ratio clip .2; fixed divisor group_size*256 preserves the
trajectory token sum up to a constant, avoiding per-trajectory length averaging.
Cached-generation log probabilities are saved and compared with teacher forcing;
mean absolute discrepancy >.05 or max >1 nat aborts rather than hiding mismatch.
Zero-advantage groups skip the optimizer, including momentum/weight decay effects.
Finite gradient norms, actual adapter deltas and hashes are saved for each group.

Resume: checkpoint contains adapter, optimizer, completed group index. Rollouts
have deterministic per-episode seeds and behavior versions; completed episodes
can be reused only at the identical checkpoint. Incomplete episodes are archived
and replayed. Checkpoint.previous protects the atomic-directory-swap window.
No source/config changes are accepted on resume. Interruption evidence is retained.

Validation: test_environment.py covers oracle recovery, independent graph paths,
censoring/boundaries, non-leakage, invalid/repeated actions, budgets and parsing.
test_gradients.py uses a tiny random Qwen model to verify prefix likelihoods,
terminal credit to both turns, gradient signs and isolated attention boundaries.
report.py independently replays all public states and checks raw labels, raw
graph distances, unique measurement budgets, starting/final pass rates and deltas.

Original v2 AWS allocation: one g7e.2xlarge On-Demand (96 GB), initially bounded to eight hours (~$27 compute at
the checked $3.36312/hour, plus storage). Driver has a seven-hour timeout; trainer
stops between records after 6.5 hours. Model cache uses instance-local NVMe.
Save results/checkpoints to the recorded S3 prefix; explicitly terminate after
verification. aws-run.json records live identifiers. Do not duplicate a live run.

Batched revision: v1 was stopped before any optimizer update after its 2048-token
fit probe hit the output cap and serial generation proved inefficient. All v1
evidence is retained. This new version uses up to eight left-padded independent
rollouts per generation call, 4096 output tokens, and the same isolated per-turn
training likelihoods. Batch seeds and sampling lanes replace individual RNG seeds.
An interrupted batch is fully archived and reproduced with the same seed/policy.
The same task instance remains bounded by its original eight-hour shutdown.
