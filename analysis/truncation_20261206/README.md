# Overlong turns forfeit ~5 pp of elite recall (Dec 6, 2026)

Untrained Inkling, validation campaigns, pooled base arms (205 episodes).

| | |
|---|---|
| Episodes ended by an overlong turn | **62 / 205 (30%)** |
| Median assay budget unused at that point | **50%** |
| Mean recall, truncated episodes | 10.38% |
| Mean recall, episodes that spent the budget | 22.32% |
| Elites per assay, truncated vs complete | 0.027 vs 0.100 |
| Observed overall recall | 18.71% |
| Arithmetic what-if with no truncation | 23.90% |

**Per-turn view.** Only 26 of 7,770 turns (0.3%) hit the cap, and every one was at
the selection stage (0.7% of selection turns; the branch stage never hit it).
Because a single overlong turn ends the episode, that compounds over ~45
selection turns into ~27% of episodes - matching the 30% observed. Base output
length is median 548 tokens, p90 1,567, p99 3,082; risk rises with episode
length (0% in the first 10 assays, 1.3% after 60).

A turn that exceeds `max_new_tokens` (4096) without emitting EOS sets
`ep.ending = 'output_limit'` in `rl_rtg_sweep_20261204/source/provider.py`,
ending the episode and forfeiting all remaining assays.

Why this matters: the loss is larger than any RL gain measured in this project
so far (screens showed +2.5 to +6.1 pp, none of which survived fresh rollout
seeds). It is a format/length failure, not a chemistry failure, so supervised
fine-tuning on short completed turns targets it directly.

Caveats: the projection assumes each truncated episode keeps recovering elites
at its own observed rate over the unused budget, so it is an arithmetic
what-if, not a measured result. Truncated episodes also have a much lower hit
rate per assay, so they may be intrinsically harder campaigns. The frozen
protocol is unchanged; any retry-on-overlong amendment is a separate condition.
