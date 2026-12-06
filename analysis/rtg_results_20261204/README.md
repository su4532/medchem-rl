Latest result: five fresh validation rollout seeds did **not** confirm the early potency-bonus gain. Untrained: **17.32%**; elite-only: **17.26%**; bonus: **11.74%**. Bonus minus untrained: **−5.58 pp**, paired hierarchical bootstrap 95% **[−18.74, +3.82] pp**. The early two-seed plot remains historical evidence, not a confirmed benefit. Further training was gated off and the new holdout remains unused. See [completed comparison](priority/early-confirmation/comparison.json).

Current priority: [live-run snapshot](priority/monitor.json) and [priority protocol](../rtg_priority_20261205/README.md). The old seven-run supervisor is parked; its monitor is historical. Five-seed matched confirmation and cheap legal-policy controls take priority over further search.

Compact training results and plots. Start with:

- [Original five-seed comparison plot](original-five-seed/confirmation.png), [validation](original-five-seed/validation/comparison.json), and [original test](original-five-seed/test/comparison.json).
- [New sweep learning curves](sweep/comparison.png), [completed-screen ranking](sweep/ranking.json), and [latest exported status](sweep/monitor.json).
- [10% allowance-only diagnostic](sweep/allowance-control/comparison.json): old trained checkpoint versus untrained weights, validation only; this is not a new training result.
- [Original full-training report](original-full-training/report.json) and [per-group training metrics](original-full-training/training-metrics.json).

Each screen folder contains completed validation summaries, per-episode evaluation CSVs, training rewards and optimizer diagnostics. Ongoing runs can have partial CSVs; only completed `summary.json`/`comparison.json` files establish evaluation results. `snapshot.json` records export time and source locations. The exported status is a snapshot, not a live dashboard.

The original five-seed test difference was +0.88 percentage points, with a paired hierarchical bootstrap interval crossing zero. The first completed new screen (`10pct_low_lr`) selected 16.62% validation recall versus its matched untrained 15.79%, a +0.83 pp exploratory gain. It has not yet undergone fresh-seed confirmation or the new holdout. These are not claims of reliable improvement.

The new sweep uses a newly reserved 10-campaign holdout from old training, clean zero-update initialization, and excludes the already reported original test. Original and new holdout results must stay separately labeled. All arms are evaluated using elite recall; the progress-bonus arm explicitly changes the training reward only. There is one training seed; multiple rollout seeds do not measure training-seed variance.

Full raw prompts, token arrays, likelihoods, optimizer checkpoints and archives remain in the existing local results hierarchy. They are omitted from this compact Git snapshot. No credentials or model weights are included. Frozen source/configuration lives in `rl_rtg_sweep_20261204` and preceding dated experiment directories.

Refresh from labpc without changing live experiments:

```bash
/home/adityashah/.cache/medchem-recall-sdk-venv/bin/python analysis/rtg_results_20261204/export.py
```
