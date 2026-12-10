# December 9 benchmark evidence

This directory keeps the paper-relevant records from the December 9 snapshot.
The [full snapshot and its integrity tools](https://github.com/su4532/medchem-rl/tree/archive/pre-presentation-main-20261210/analysis/results_20261209)
remain on the archive branch.

- [50-environment canonical comparison](CANONICAL50.md) and its
  [per-episode CSV](canonical50-episodes.csv) cover a complete panel of 600
  recorded episodes.
- The [canonical episode records](evidence/medchem-rl/output/canonical-frontier30-final-20261207)
  have incomplete third-seed coverage for the full roster. The paper's
  [117-environment figure](../../paper_results/figures/main-benchmark-results.pdf)
  uses the completed paper analysis. Reaggregating this partial snapshot
  cannot reproduce that figure.
- The [random-frontier results](evidence/medchem-rl/output/canonical-frontier30-seed1-random-20261208/random.private.json)
  preserve the saved baseline trials.
- The [assay-recall audit report](evidence/medchem-rl/output/assay-batches-astra-inkling-20261209/analysis/REPORT.txt)
  and [feedback-shuffle summary](evidence/medchem-rl/output/astra-low-shuffle50-20261209/summary.json)
  preserve the archived diagnostic results.

Use the [paper map](../../docs/PAPER.md) to distinguish the canonical benchmark
from the separate Inkling adaptation panel and historical oracle runs.
