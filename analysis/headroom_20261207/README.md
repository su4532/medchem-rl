# How much elite recall is actually available? (validation, 10% allowance)

CPU-only, no model calls. Same panel, split and allowance as the SFT paired
validation, so these numbers sit on the same axis as the trained-policy results.

| Reference | Mean elite recall |
|---|---|
| Budget upper bound (every reachable elite, one per assay) | **94.62%** |
| Clairvoyant greedy (full labels, routes to nearest unfound elite) | **94.62%** |
| Untrained Inkling-2-Mini | ~14-19% (seed-dependent) |
| `best_measured` heuristic (branch from the most potent measurement) | 11.36% |
| `random` legal moves | 9.34% |
| `best_measured_local` (same, shortest jump) | 8.29% |

## What this means

**The ceiling is not the obstacle.** With full labels a feasible greedy policy
recovers ~95% of elites inside the same assay budget, matching the combinatorial
upper bound on 8 of 10 campaigns. The graph and the budget are not what limit
performance - the missing information is. Elite recall here measures how well a
policy infers hidden potency from structure, not how well it routes.

**The LLM is doing real work, but a small amount of it.** Untrained Inkling
(~14-19%) beats every public-observation heuristic, so it is not merely
exploiting the most potent measurement so far. But it captures under a fifth of
what the labels make available.

**Any honest gain is worth reporting.** With a ~95% ceiling and ~15% current
performance, the task is nowhere near saturated, so a few points of improvement
is not a ceiling effect - it is a small step across a very wide gap.

The oracle sees hidden labels and is a *reference*, never a baseline a policy
could match. The budget upper bound ignores whether a policy could know where to
go, so it is a ceiling, not a target.
