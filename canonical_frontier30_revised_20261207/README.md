# Revised canonical single-hop benchmark

The run plan is pinned to the approved 124-environment canonical roster. Four prior sequence exclusions leave 120 scheduled environments per seed. The 15 retained familiar environments form the first phase of each seed. Astra low, Astra high, Luna low and free-tier Inkling run at 30% assay budget for three sequential seeds.

The input manifest includes the approved exclusions, the deduplication decisions, the four corrected potency inputs, and the earlier FLAP prompt correction. Preparation stages the exact approved input bytes and verifies every referenced graph by hash.

Run these offline from the workspace root:

```sh
pilot/.venv/bin/python -B medchem-rl/canonical_frontier30_revised_20261207/panel.py
pilot/.venv/bin/python -B medchem-rl/canonical_frontier30_revised_20261207/launch.py --preflight
```

The default output directory is `medchem-rl/output/canonical-frontier30-revised-20261207`. For a dedicated storage volume, verify it is mounted and set `MEDCHEM_CANONICAL_RUN_ROOT` to a new directory on that volume before preparing the run. Keep the setting for all commands. Requests, raw evidence, run status and private Codex state use that directory. Graph files are read by their existing pinned paths.

`launch.py --preflight` reports the input counts, audit receipts, context holds, and available storage. The live path requires source-matched input receipts and resolution of the outstanding assay-context mismatches. The original run's paused coordinators and episode records belong to its frozen plan.
