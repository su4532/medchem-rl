# Code and evidence for the LeadOptBench paper

The archived measurements and scoring inputs are evaluator-owned. Inspect
them offline and keep them outside the filesystem and prompts of evaluated
models.

| Paper material | Code, inputs, and evidence |
| --- | --- |
| Campaign curation and provenance | [BindingDB curation](../bindingdb_campaigns/src), [other sources](../chembl_pubchem_mining), [sequence registry](../protein_sequences/README.txt), [canonical roster decisions](CANONICAL_BENCHMARK_CHANGES.md) |
| Appendix scaffold inference and graph edges | [Series and scaffold inference](../pilot/medchem_env/series.py), [graph building and reconstruction](../pilot/medchem_env/graph.py), [environment builder](../bindingdb_campaigns/src/build_environments.py), [graph tests](../pilot/tests/test_graph.py) |
| Benchmark protocol and environment statistics | [Frozen environment bundle](../canonical_frontier30_final_20261207/README.md), [portable loader](../canonical_frontier30_final_20261207/bundle.py), [one-hop environment](../output/canonical-frontier30-prompt-preview-20261207-v2/source/astra-low/environment.py), [budget and recall tests](../canonical_frontier30_final_20261207/test_bundle.py) |
| Main benchmark and random baseline | [Recorded evidence](../analysis/results_20261209/README.md), [manuscript figure](../paper_results/figures/main-benchmark-results.pdf) |
| Perfect-information oracle appendix | The paper gives the rooted connectivity formulation and replay certification procedure. [Earlier oracle evidence](../analysis/results_20261209/evidence/medchem-rl/output/recovery-oracle-20261205/README.md) and the [10% staged validation headroom check](../analysis/headroom_20261207/README.md) use their own settings. |
| Assay-value memorization and feedback ablation | [Probe and ablation tools](../leakage_ablations/README.md), [archived assay scores](../analysis/results_20261209/evidence/medchem-rl/output/assay-batches-astra-inkling-20261209/analysis/REPORT.txt), [feedback-shuffle evidence](../analysis/results_20261209/evidence/medchem-rl/output/astra-low-shuffle50-20261209/summary.json) |
| GEPA prompt optimization | The paper describes the final one-hop comparison. The [GEPA research branch](https://github.com/su4532/medchem-rl/tree/codex/gepa-elite-recall-20261202) preserves earlier prompt-search implementations and run definitions. |
| GRPO, SFT, and RAFT | [Recall reward and return-to-go](../rl_rtg_sweep_20261204/source/credit.py), [policy loss](../rl_rtg_sweep_20261204/source/provider.py), [oracle-filtered SFT examples](../rl_sft_20261207/rationalize.py), [SFT trainer](../rl_sft_20261207/train_sft.py), [paired results](../paper_results/inkling/README.md) |
| Appendix forced SFT and trace audits | [Forced SFT workflow](../paper_results/figures/forced-sft-workflow.pdf), [TLR9 decision trace](../paper_results/figures/astra-inkling-tlr9-trajectory.pdf), [across-model trace audit](../paper_results/figures/trace-mechanism-five-cases.pdf). These manuscript figures document the findings. The exact forced-SFT runner and full trace-audit inputs are absent from the available repository snapshots. |
| Appendix potency endpoints | The paper defines the endpoint scales and censoring conventions. The [canonical loader](../canonical_frontier30_final_20261207/bundle.py) validates the preserved measurement records and the [environment](../output/canonical-frontier30-prompt-preview-20261207-v2/source/astra-low/environment.py) scores exact elite labels. |

The [figure manifest](../paper_results/figures/manifest.json) identifies the
source paper revision and SHA-256 of each copied figure. Only figures
referenced by the manuscript or its appendices are included.

The canonical bundle and documented offline checks work from a checkout.
Historical live runners preserve the original assumptions about provider
credentials, absolute paths, and checkpoints. The old checkout and full
archived run evidence are linked from the [repository overview](../README.md).
