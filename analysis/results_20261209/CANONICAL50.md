# Canonical 50-environment results

30% assay allowance, including the supplied start; three fixed rollout seeds per environment. Elite recall averages seeds within environments and weights the 50 environments equally. All 600 selected records match the previously saved verification receipt. Protocol failures and output-limit outcomes retain their actual acquired-compound scores.

| Model condition | Episodes | Start recall % | Final recall % | Change pp | Terminations |
| --- | ---: | ---: | ---: | ---: | --- |
| astra-high | 150 | 0.00 | 74.99 | +74.99 | budget_exhausted: 150 |
| astra-low | 150 | 0.00 | 73.87 | +73.87 | budget_exhausted: 150 |
| inkling | 150 | 0.00 | 48.17 | +48.17 | output_limit: 17, budget_exhausted: 133 |
| luna-low | 150 | 0.00 | 35.56 | +35.56 | protocol_failure: 54, budget_exhausted: 96 |

These are descriptive scores, not a paired significance claim. The remaining canonical roster is recorded separately and has uneven seed-3 coverage in this snapshot. Do not pool it into this complete, fixed panel.

See [per-episode counts and budgets](canonical50-episodes.csv), [panel definition](evidence/medchem-rl/output/canonical-frontier30-largest50-20261208/panel.private.json), and [snapshot verification](https://github.com/su4532/medchem-rl/blob/archive/pre-presentation-main-20261210/analysis/results_20261209/verification.json).
