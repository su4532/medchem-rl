# Elite-recall training results (running log, Dec 6-7 2026)

Primary metric: **elite recall** = % of all exact elites (within 3x of the
pool's best exact pActivity) measured within the assay allowance. 10 validation
campaigns, 10% allowance, paired rollout seeds, untrained Inkling-2-Mini as the
matched baseline.

## 1. RL screens did not survive fresh seeds

| Arm | Screen gain (2 seeds) | Fresh matched seeds | Verdict |
|---|---|---|---|
| Potency bonus | positive | **-5.58 pp** (95% CI -18.74, +3.82) | failed |
| Reward scaling / standardized advantage | **+6.15 pp** | **-3.03 pp** (95% CI -9.50, +2.92) | failed |
| Original LR | +2.54 pp | not confirmed | - |
| Exploration hint | +6.04 pp | not confirmed | - |

Fresh-seed check of the reward-scaling checkpoint: base **14.07%**, trained
**11.05%**, 100 paired episodes (a 10-seed extension is running).

Why the screens misled us: untrained Inkling scores 15.8%, 17.3% and 14.1% on
different validation seed sets, so seed noise is ~3 pp. Selecting the best of
16 checkpoints on 2 seeds each manufactures a +2 to +6 pp "gain" with no
learning. Training rewards confirm this: the three screens have near-identical
per-batch reward curves, and batches 5, 10, 11 and 12 are zero-signal in every
screen. The reward-scaling gain was also driven by a single 2-elite campaign
(`5028c`, 2 elites / 5 assays): excluding it, the checkpoint is below base.

## 2. Overlong turns cost ~5 pp - bigger than any RL effect

See [analysis/truncation_20261206](../analysis/truncation_20261206/README.md).
0.3% of turns exceed the 4096-token cap, all at the selection stage, but one
such turn ends the episode, so **30% of episodes die with a median 50% of the
assay budget unspent**. Base recall 18.71%; 23.90% under a no-truncation
arithmetic what-if.

## 3. SFT experiments

| Run | Data | LR | Held-out NLL | Status |
|---|---|---|---|---|
| base | - | - | **0.7357** | reference |
| run1 | 1046 filtered self-imitation turns | 1e-4 | 0.7410 (ep1), 0.7386 (ep2) | **worse; abandoned** |
| run3 | 1663 oracle-guided turns | 3e-5 | **1.1576 -> 0.7300 (ep1) -> 0.7123 (ep2)** | **learning** |

Run1 and run3 use different held-out sets, so compare each against its own
starting NLL, not against each other. Run3's base NLL of 1.1576 on oracle
actions (vs 0.7357 on the model's own accepted turns) is itself informative:
value-optimal actions are far from what the base policy would produce. One
epoch closes 37% of that gap and a second closes 41%.

**Filtered self-imitation failed.** Keeping episodes that beat their own
8-rollout group mean does not produce a learnable signal: held-out NLL rose.
Within-group recall differences appear to be mostly luck, which is the same
conclusion the fresh-seed RL checks reached.

**Oracle-guided data.** Showing the oracle's action as a hint makes the model's
chain of thought say "reference decision says X", which is incongruent with a
reasoning model's own CoT, so that mode is not used for training. Two label-free
variants keep the reasoning the model's own:

| Mode | Kept / samples | States yielding an example |
|---|---|---|
| Exact oracle match (rejection) | 166 / 10,702 (1.6%) | 17% |
| Value-optimal best-of-n | 1,709 / 14,904 (11.5%) | 69% |

Best-of-n scores every sampled action with an evaluator-only value (reaching an
unmeasured elite > getting closer to one) and keeps samples that tie the best
legal action, preferring the shortest completion. Offline selectivity: only
8.5% of legal actions are value-optimal at the selection stage (strong filter);
67% at the branch stage (weak), so branch value counts elites in the shell.
Oracle examples are median 221-284 output tokens vs 548 for base, so the data
also targets truncation.

Hidden labels are used only to *choose among the model's own rollouts*; they
never enter a prompt, so the trained policy needs no labels at inference.

### SFT run3 epoch 1: paired validation (5 fresh rollout seeds, 10 campaigns, 10% allowance)

| Arm | Elite recall | Elites recovered | Any-elite hit rate | Output-limit endings | Mean assays | Output tokens/turn |
|---|---|---|---|---|---|---|
| Untrained Inkling-2-Mini | **13.34%** | 109 (2.18/ep) | 56% | 11/50 | 38.2 | 720 |
| SFT run3 epoch 1 | **10.39%** | 68 (1.36/ep) | 64% | 7/50 | 42.3 | 583 |
| Change | **-2.95 pp** (95% CI -10.54, +4.01) | -41 | +8 pp | -4 | +4.1 | -19% |

Starting recall is 0% in both arms, so final minus starting equals the final
value. The pre-declared confirmation check did **not** pass. SFT shortened
turns, cut output-limit endings from 11 to 7 and spent more of the budget, but
recovered fewer distinct elites. It found at least one elite slightly more often
(32 vs 28 episodes) but fewer per episode. Per campaign: better on 4/10, tied on
1/10, worse on 5/10; the largest loss is `fc6d2e` (31.6 -> 8.4).

Interpretation: the greedy value function ranks an action by distance to the
*nearest* unmeasured elite, so imitating it teaches "reach one elite" rather than
"collect many". That is consistent with a higher any-elite rate but lower
recall. Training data also under-covers deep, long-context states
(training prompt median 3.7k tokens vs eval median 12.2k).

### 30% allowance eval stopped

The untrained-model 30% allowance run stopped after 45 episodes with a recorded
infrastructure interruption: the prompt exceeded the 65,536-token context. It
was not resumed; a 30% allowance needs a shorter history rendering first.
