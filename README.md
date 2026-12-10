# MedChem RL

**New results:** [December 9 benchmark, training, transfer, and assay-recall evidence](analysis/results_20261209/README.md), including the completed 600-episode canonical 50-environment comparison and explicitly unfinished follow-ups.

Medicinal chemistry optimization environments, model harnesses, experiment evidence, and viewers for the CSE 599J project by Douglas Lin, Dhanasri Prabhu, Shayaan Uddin, and Aditya Shah.

**New teammate or coding agent?** Start with [onboarding and the repo map](docs/ONBOARDING.md), then [design rationale](docs/DESIGN_RATIONALE.md) and [training infrastructure](docs/TRAINING.md). These explain the main decisions, where the code and evidence live, and which findings remain exploratory.

The December 1 workspace update includes the [two-mode multienv](multienv/README.md), [rollout implementations](multienv_rollout), the [trajectory and exact model I/O viewer](viewers/multienv/README.md), and the [prepared panel and recorded multienv runs](output). The remaining historical datasets, benchmark traces, research artifacts, and RL results are distributed as credential-screened bundles in the private [workspace snapshot release](https://github.com/su4532/medchem-rl/releases/tag/workspace-20261201). See [SNAPSHOT_20261201.md](SNAPSHOT_20261201.md) for scope, checksums, and restoration.

[Current protocol decisions](PROTOCOL_DECISIONS.md) records the November 22–30 updates: fresh-call multiturn episodes with one saved sentence per decision, exact 1–3-step graph actions, and environments with a certified best-versus-P95 potency gap greater than 3×. The primary benchmark metric is **elite recall (%)**: the percentage of all exact-valued compounds within 3× of the pool's best exact activity that are recovered within the stated assay budget. The record also specifies the 5% measurement budget and the differences between the benchmark and RL pilot. Read this before designing a new experiment; the implementation-status section identifies which pieces are present in this source snapshot.

The initial import contains the 374 files marked as code in the November 18, 2026 Klone deployment manifest. Their bytes were verified against the recorded SHA-256 hashes. The source directory, owned by Douglas Lin, is `/gscratch/scrubbed/dlin26/medchem-rl`. This repository's Git history begins with the import.

[START_HERE.txt](START_HERE.txt) preserves the historical November 18 Klone deployment instructions. The December 1 snapshot adds local source and evidence separately; it does not alter those frozen deployment records or run new experiments.
