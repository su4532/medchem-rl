#!/bin/sh
# Offline checks for the paper checkout. Requires only Python 3.10+.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"

python3 -m unittest -q canonical_frontier30_final_20261207.test_bundle \
    paper_results.test_paper_artifacts harness.tests.test_isolated_codex
python3 -m unittest discover -s leakage_ablations -q
PYTHONPATH=protein_sequences python3 -m unittest discover -s protein_sequences -q
PYTHONPATH=rl_rtg_sweep_20261204/source python3 -m unittest -q \
    rl_rtg_sweep_20261204.source.test_credit \
    rl_rtg_sweep_20261204.source.test_recall \
    rl_rtg_sweep_20261204.source.test_training
(cd experiments/inkling && python3 -B -m unittest -q test_panel test_results)
