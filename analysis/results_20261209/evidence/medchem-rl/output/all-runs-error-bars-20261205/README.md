# All-run benchmark error bars and Luna/random comparison

The plot includes all 4,000 original rollouts on all 20 targets and all five
assay budgets. Policy failures and output-limit endings retain their observed
elite-recall scores. No filtering, source changes or new model calls occurred.
One-hop and staged results are separated into panels to avoid confusing the
one-hop random baseline with a matched staged random control, which is absent.

Error bars use the same verified target-bootstrap implementation as the prior
subset plot: 50,000 target resamples per budget, with target means weighted
equally and within-target rollout means held fixed. All curves use the same
target draws, including the exact oracle means. Oracle error bars describe
variation in the target mix, not solver uncertainty. Paired one-hop differences
from random are bootstrapped directly, rather than inferred from overlap of
individual curves' intervals. Source hashes, seeds and target vectors are saved.

The existing bootstrap implementation was reused without changes and verified
against its saved hash. It previously passed four tests covering constant data,
singletons, paired draws, reproducibility and input alignment. This report
checks all 45 plotted means/intervals against the original 20-target metrics.
Original benchmark and oracle artifact hashes were verified unchanged.

Artifacts: all_runs_with_error_bars.png and .svg; all-runs-with-ci.json;
REPORT.txt includes per-budget intervals and paired one-hop contrasts.
