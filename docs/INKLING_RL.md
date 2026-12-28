# What we learned training Inkling 2 Mini for assay selection

**Handoff through December 28, 2026 UTC** · [Run the offline checks](../experiments/inkling/README.md) · [Find an experiment](../experiments/inkling/runs/README.md) · [Paper training protocols](TRAINING.md)

**Start from the 450 protocol for a controlled follow-up.** The best observed standard-budget held-out recall was 23.30% at update 300, but half those rollouts hit the output limit. At 450, fewer rollouts cut off and recall was 19.48%. The first continuation to 500 deteriorated sharply. We restarted from 450 with a penalty on repeated tokens. The first eight updates passed operational checks. The effect on held-out targets remains open.

## Rebuild the comparison

Run `python3 experiments/inkling/results.py` from the repository root. The [576 rollout records](../experiments/inkling/evidence/heldout.csv) contain the counts for all nine conditions below. The [panel](../experiments/inkling/panel.json) fixes pool identities, sequence checksums, budgets, seeds and renderer settings.

| Policy | Elite recall | Change vs base (pp) | Cutoffs / 64 | New assays | Tokens per rollout | Target p |
|---|---:|---:|---:|---:|---:|---:|
| Base | 14.33% | — | 0 | 1,808 | 25,816 | — |
| 100 | 17.72% | +3.39 | 0 | 1,808 | 24,965 | .2812 |
| 200 | 16.03% | +1.70 | 0 | 1,808 | 35,593 | .5000 |
| 300 | 23.30% | +8.98 | 32 | 1,500 | 100,855 | .0781 |
| 400 | 18.62% | +4.29 | 16 | 1,636 | 90,580 | .1250 |
| 450 | 19.48% | +5.15 | 11 | 1,685 | 99,730 | .2344 |
| 500, original async continuation | 8.27% | −6.06 | 62 | 707 | 57,682 | .1250 |

Each policy had **20% of each pool, rounded down, including the supplied measurement**. New assays are summed over all episodes. Tokens are mean generated tokens for a whole episode. A cutoff retains credit for completed measurements. An infrastructure interruption needs recovery and stays missing until resolved. Dropping truncated episodes would select different cases for different policies.

**What counts as independent evidence?** Average eight matched seeds within each target, then weight the eight targets equally. For each comparison, flip the signs of the eight paired target differences in all 256 ways and count two-sided extremes. These exploratory p-values have no correction for checkpoint selection or repeated comparisons. At 450 we saw four wins, one tie and three losses. More seeds refine estimates on the same targets. A claim about new targets needs more independent targets.

**Could additional inference compute explain the gain?** The output cap is visible in the prompt. Both sides therefore needed the full-context protocol. At the same 20% assay budget, base at effort 0.58 scored 22.21% with 0/64 cutoffs and 172,709 tokens per episode. Update 300 at 0.05 scored 24.30% with 2/64 cutoffs and 137,171 tokens. The difference was +2.09 points (p = .4688). Base used 25.9% more tokens, outside our planned 15% tolerance. We still lack a compute-matched estimate.

## What the model sees and earns

The screen considered ten candidates for variation in reward and budget completion. Eight entered training, in pairs of **OX2R + DGAT2**, **ROCK1 + IKBKE**, **FLAP + MCL1**, **P2X7 + PDE10A**. CDK9-cyclinT1 and TLR9 remained outside training. Evaluation used CatS, TYK2, GSK3B, LIPG, NaV1.5, KCNK3, PRMT5-MEP50 and IRAK4. The [split checks](../experiments/inkling/panel.py) cover source groups, exact chain sequences and exact ligand strings. Related chemical scaffolds may still cross splits. Repeated inspection makes these eight targets a development panel.

- Keep the assay and recorded protein sequence in the prompt prefix. Check construct provenance before adding a target. Replay the measured ledger and accepted short rationales. Keep hidden scores and future labels in the evaluator.
- Offer every unmeasured neighbor of **any measured molecule**. Displaying a molecule unlocks nothing. Assaying it expands the frontier. Continue after the first elite. A legal route verifies that all elites are reachable within budget.
- Compute the elite set over the whole pool from exact pActivity values within `log10(3)` of the best, inclusive with numerical tolerance. Exclude censored labels. Score distinct measured elites divided by the number of elites `E`. The supplied start counts in recall but earns no action reward.
- In the current [reward code](../experiments/inkling/runs/rl_rorgamma_three_assay_dense_20261209/source/credit.py), each new elite earns `1/E`. The early P2X3 experiment also paid up to 0.05 for potency progress. The current panel has zero potency bonus.

For rollout `i` at assay `t`, sum current and future rewards without discounting. Subtract the mean return of the other seven rollouts on the same target at the same assay index. Use zero after termination. Correction turns share the pending assay index. We use neither standard-deviation scaling nor a reference-policy KL penalty.

In [updates 401–450](../experiments/inkling/evidence/group-subsets.csv), 43 of 50 eight-rollout groups had different terminal rewards. Return-to-go produced nonzero credit in 49 groups. One group had only penalty signal. Different hit times can distinguish trajectories with the same final count, but that alone cannot teach where a second elite is.

### What actually receives a gradient

Keep the original token IDs and behavior log probabilities. Give prompt tokens zero advantage. The generated reasoning, answer and rationale all receive credit. A teacher-prefilled action has zero PPO weight. To teach that action directly, include it in supervised targets.

The current learner averages two groups of eight with weight 0.5 each and divides token advantages by 16,384. Native PPO clips the likelihood ratio at 0.8–1.2 according to advantage sign. Adam separately clips the global gradient norm at 1. Rank-8 LoRA trains attention and MLP layers with learning rate 0.00003, betas 0.9 and 0.999, epsilon 1e−8. The centered surrogate can stay near zero even when a policy changes. Track held-out recall, valid assays, truncations, repetition and drift alongside loss.

## Why we restarted from 450

**Length and repetition need separate diagnostics.** The standard sampler uses effort 0.05, temperature and top-p 1, top-k disabled, a 16,384-token output limit and a 65,536-token context. At updates 351–365 the length charge ramped above 12,288 thinking tokens. From 366 the [stronger rule](../experiments/inkling/runs/rl_length_from400_20261226/length_cost.py) ramps above 8,192 to 0.10 elite. An output-limit stop replaces the ramp with 0.50 elite. Divide by `E` and subtract locally after the baseline. This cost does not propagate to earlier turns.

The original 500 continuation lost **11.21 points vs 450** (p = .0156). [Mean thinking tokens per turn](../experiments/inkling/evidence/lengths.csv) grew from 3,678 to 4,685. Among turns that finished normally, the means were 3,595 and 3,669. At 450, none of 11 cutoffs showed heavy repetition. At 500, 53 of 62 did, including 31 exact cycles. The [audit](../experiments/inkling/runs/rl_length_audit500_20261227/repetitions.py) counts repeated 16-token windows in the final 1,024 thinking tokens. More than half repeated qualifies as heavy. A lower episode token count can simply reflect fewer completed assays.

**The new [repetition penalty](../experiments/inkling/runs/rl_repeat40_450_20261227/repeat_cost.py)** marks later exact copies of 40-token spans within each reasoning block. Overlaps count once. For `M` marked tokens in a response, replace the length-adjusted advantage `A` at those positions with

```text
min(A, 0) − (0.5 / E) × min(1, 2048 / M)
```

This removes positive credit at repeated positions and caps the added penalty mass. Unmarked tokens retain their original credit. Apply group weight and loss divisor afterward. The evaluation score stays unchanged.

[Updates 451–458 on the restart](../experiments/inkling/evidence/updates.csv) passed both replay checks. At 20% budget the pooled pilot reached 38.60% **training** recall with 20/128 cutoffs and 1,662 new assays/hour. The 16-concurrent reference reached 36.16%, 12/64 cutoffs and 1,326 assays/hour. Only the first 64 seeds matched. A rejected expiry request forced a restart after 452, resetting policy lag for 453. The [continuation criteria](../experiments/inkling/runs/rl_repeat40_450_20261227/continuation.json) check operational readiness. We have no held-out score for the new penalty in this snapshot.

## Where the time goes

- On saved batches the median training call took 76.9 seconds with the callback, 38.4 with native PPO and 11.5 with pipelining. Strict gradient agreement failed on some replay checks, including a 74-chunk batch. Treat these as timing results. Matching forward losses alone cannot establish identical optimizer updates.
- [Synchronous updates 401–450](../experiments/inkling/evidence/sync-timings.csv) spent 91.2% of 9.88 hours sampling, averaging 786 new assays/hour. A [frozen decision sweep](../experiments/inkling/evidence/sampling.csv) measured 504, 1,014, 1,440 and 1,647 valid actions/hour at concurrency 8, 16, 32 and 64. The 14% gain from 32 to 64 still needs a full-episode test. Frozen evaluation defaults to two waves of 32.
- In the earlier async pilot, 16 to 32 concurrent requests raised throughput from 1,326 to 2,167 assays/hour. Updates/hour fell from 8.54 to 7.02 as the batch doubled. The learner overlaps up to four groups, consumes two in order and permits at most one optimizer update of lag. Extra training, batch size and scheduling all changed before the collapse. We cannot isolate their effects.

**Check drift before stepping.** Up to four backward requests can be in flight. The [guard](../experiments/inkling/runs/rl_repeat40_450_20261227/drift.py) checks token identity, behavior version and returned log probabilities before the optimizer step. At lag zero, require mean absolute log-probability gap ≤0.05 and maximum ≤1 per response, with ≤5% of ratios outside the clip interval. For one-step lag, check each group and the pooled batch against empirical bounds of 0.0254641 estimated KL per token and 20% outside. A rejection invalidates accumulated gradients. Discard the trainer and investigate before restoring a committed state. Small consecutive steps can still produce large cumulative drift.

## What the earlier controls tell us

These are historical observations from individual experiments. Budget conventions differ. The public count table above covers the eight-target comparison only.

| Question | Observation | Practical implication |
|---|---|---|
| Can a simple control move? | Coin and ABA probes were unstable. The XML control's teacher-forced normalized XML share rose from 0.104 to 0.234 by update 4. | Check sampled behavior separately. One reversed step is weak evidence of a sign error. |
| Does a fixed prefix help? | After eight RORγ assays, with 47 legal choices and one assay left, the selected elite went from 39/64 to 32/64 after six updates (p = .265). With six new assays, the 200-update arms averaged 2.00 new elites with return-to-go and 1.94 with terminal credit across 16 seeds each. | Use multiple attainable elites. A single training run per arm cannot settle credit assignment. |
| Can we memorize a path? | JESSE 2 mini followed all 22 planned RORγ choices in two fresh numbered rollouts, recovering 16/16 elites via six connectors. | A useful overfit test. Check spontaneous reasoning and the whole path without a forced first action. |
| Does route SFT transfer? | On a 66-compound RORγ pool with eight elites and 18 new assays, 12 pairs averaged 33.33% to 57.29%. On the 30% panel, 49/50 pairs completed. Excluding the training case left 48 single-seed pairs, 45.37% to 37.08%, with 11 wins, 11 ties and 26 losses. | Closely related pools can hide broader regressions. One context overflow limited coverage. |
| Does the budget matter? | A three-target training run evaluated on four other targets at update 100 moved from 14.41% to 24.83% with eight new assays, but 61.67% to 62.81% at 30%. A separate fresh 10% run moved from 18.58% to 17.19%. | State the budget with every result. Evaluate from the original start for the deployment question. |

The [route SFT sequence](../experiments/inkling/runs/rl_rorgamma_late_prefix_sft_20261209/) first supplied the correct action, generated a rationale and trained on both. Then we supplied the thinking opener, filtered generated responses for the correct action and trained on successful completions. Rehearsing earlier assay numbers and action IDs helped maintain the sequence. A generated rationale can rationalize a supplied answer. Check the free-running policy for retention and correctness.

**External acquisition checks were inconclusive.** On 11 fresh AssayBench screens the gain from real over hidden feedback was +0.154× for update 300 and +0.215× for base. A MINOS BRD4 run terminated after a malformed tool call at 24 tests versus 99 for base. Synthetic training moved real-target recall from 31.3% to 28.2% at 20% budget, with one paired draw per target. Track format recovery, retries and completion coverage separately from scientific performance.

## Next experiment

1. Compare the two continuations from 450 on identical held-out seeds at the same checkpoint. Include all cutoffs. Examine repetition **and** valid assay counts before attributing a recall change to the penalty.
2. To isolate scheduling, match two groups of eight per update, seed order, training budget, penalty and evaluation settings. Change only whether samples may be one update old. Monitor beyond the earlier failure around update 475.
3. Freeze the chosen policy before evaluating additional untouched targets. Pair seeds within each target, report target-level uncertainty and track both generated tokens and completed assays. Keep feedback-withheld controls to test whether new assay results inform later choices.
