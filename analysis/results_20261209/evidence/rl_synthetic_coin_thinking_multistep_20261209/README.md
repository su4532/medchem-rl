# Eight-step coin RL comparison

Douglas requested more optimizer steps on December 9, 2026 before interpreting
the one-step thinking experiment. This separately versioned follow-up restarts
from the same shared weights and Adam state for each of four conditions:
thinking/direct answer crossed with heads/tails reward. The earlier runs and
their evidence remain intact.

Use the screened prompt from `rl_synthetic_coin_thinking_20261209`, effort 0.05,
native PPO, AdamW learning rate 3e-5, rank-8 attention/expert LoRA, clipping
[0.8,1.2], divisor 16,384, and the same backward chunking/pipeline. Each actual
optimizer step uses 32 on-policy completions in four mixed-reward groups of
eight. The first step reuses the original saved batch; subsequent steps draw
fresh samples from an immutable snapshot of the updated policy. Both reward
arms start from the same original batch for their mode. All generated tokens
receive the sequence advantage; prompt tokens are masked.

Target eight optimizer steps per condition. Allow at most 12 groups (96
draws) to find four mixed, valid groups at each step. If that fails, terminate
with `insufficient_reward_diversity`, retain the last actual policy and evaluate
it; never count a zero-gradient non-update as an optimizer step. Training
sample frequencies and invalid outputs are retained. There are no held-out
evaluations between steps. The final policy is evaluated on the same 128
independent seeds as the untrained baseline, reporting starting/final rewarded
choice frequency and signed change. Sampling uncertainty is distinct from
variation between independent training runs; only one run per cell is planned.

The account was at its free persistent checkpoint count limit. Ephemeral
immutable snapshots allow the experiment to proceed without changing existing
checkpoints or storage billing. Save final optimizer state with a seven-day
TTL only if free headroom appears. Otherwise all raw evidence, model/session
IDs and temporary sampler receipts remain local, but there is no durable
post-update optimizer checkpoint. A partially completed condition requires
inspection before any restart.

Run the offline checks with `.venv-tinker/bin/python
rl_synthetic_coin_thinking_multistep_20261209/run.py`, then append `--run` for
the authorized live experiment. The runner imports the audited one-step
utilities read-only and pins their hash in its plan.

## Execution amendment

The heads-reward thinking condition completed all eight updates and its
128-sample evaluation. Before the next condition began, Tinker rejected
resetting an already-trained client: `load_state` must be its first operation.
No tails-reward update had occurred. `execution_v2/run.py` creates a fresh
training client for each remaining condition and reuses the completed heads
result by reference. All training settings, samples and scoring rules remain
unchanged. The original source, successful result and failed reset log are
preserved; `execution_v2/amendment.json` records both source hashes.

Continue with `.venv-tinker/bin/python
rl_synthetic_coin_thinking_multistep_20261209/execution_v2/run.py --run`.
The combined results and raw-outcome audit are written under
`execution_v2/results`; `analyze.py` checks both original and wrapper hashes.

## Outcome

More updates produced learning on this coin task. In this comparison the
direct-answer conditions improved more than the thinking-enabled conditions.
Every row below uses the same 128 held-out seeds as its corresponding starting
policy. Success means emitting the rewarded letter; invalid outputs count as
failures. There is one training realization per condition.

| Mode | Rewarded side | Actual updates | Starting successes / 128 | Final successes / 128 | Starting % | Final % | Change, percentage points | Paired exact p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking | Heads | 8 | 88 | 103 | 68.75 | 80.47 | +11.72 | 0.03999 |
| Thinking | Tails | 8 | 40 | 51 | 31.25 | 39.84 | +8.59 | 0.18485 |
| Direct | Heads | 5 | 82 | 126 | 64.06 | 98.44 | +34.38 | 1.14e-13 |
| Direct | Tails | 4 | 41 | 96 | 32.03 | 75.00 | +42.97 | 5.55e-17 |

The direct conditions ended under the prespecified batch rule before eight
updates. The attempted sixth heads batch had 93 heads, 2 tails and 1 invalid
output across 96 draws, yielding one usable mixed group. The attempted fifth
tails batch had 89 tails, 6 heads and 1 invalid output, yielding three usable
mixed groups. Four groups were required. These are observations in that
collection, not proof that the policies were deterministic or had converged.

The direct heads policy's exact heads probability was 98.13% (98.57% conditional
on A/B); the direct tails policy's exact tails probability was 78.33% (84.27%
conditional on A/B). Thus the final sampled outcomes agree with the scored
policies within sampling variability. The held-out evaluation remains the
common metric across modes because the full marginal probability after
variable thinking was not calculated analytically.

All 128 baseline and final thinking-enabled outputs contained reasoning and
were valid. Mean reasoning length was about 510 tokens initially, 396 after
heads training and 512 after tails training. Direct answers had 5 invalid
baseline outputs, 0 after heads training and 9 after tails training.

The audit recomputed results from the raw records, checked exact source hashes,
verified on-policy versions at every update, and confirmed disjoint training
and evaluation seeds. Maximum sampling/training log-probability discrepancy
was zero across all 25 completed updates. The paired p-values above are
uncorrected exploratory evaluation tests; they do not capture training-run
variability, prompt-screening uncertainty, or establish a general advantage
of either generation mode. Thinking also changes sequence length and trained
token count, so this is a practical generation-mode comparison rather than an
isolation of reasoning content alone.

Evidence: `execution_v2/results/report.json`, `analysis.json`, `plan.json`, and
the per-condition `training` and `evaluation` directories. All task sessions
were closed after completion. No existing checkpoints were changed, and free
storage remained at 100 checkpoints. Raw evidence is durable locally; final
trained weights were temporary because the checkpoint quota prevented a
persistent save.
