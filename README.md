# LeadOptBench

LeadOptBench evaluates how well a policy selects compounds to assay under a
fixed budget. It replays recorded measurements on molecular graphs. The
canonical experiment starts with one measured compound and lets the policy
test any unmeasured one-hop neighbor of a measured compound. The score is
the fraction of the environment's elite compounds that it recovers.

## Start here

- [Pick up the Inkling RL experiments](experiments/inkling/README.md). Run the
  offline checks, reproduce the [paired results](docs/INKLING_RL.md), or inspect
  the single-hop training and evaluation code.

- [Inspect the benchmark offline](canonical_frontier30_final_20261207/README.md).
  The checkout contains 121 curated graphs and the 117 frozen inputs used by
  the sequence-enabled benchmark. The other four graphs are retained for
  provenance.
- [Find code and evidence by paper section](docs/PAPER.md), including the
  benchmark appendices, memorization and feedback studies, and Inkling
  fine-tuning experiments.
- [Browse the manuscript figures](paper_results/figures) and
  [paired Inkling comparisons](paper_results/inkling/README.md).

From the repository root, using Python 3.10 or later:

```sh
scripts/smoke.sh
python3 -m canonical_frontier30_final_20261207.bundle --validate
python3 -m canonical_frontier30_final_20261207.bundle --list
```

The smoke checks cover the bundle, legal transitions, paper evidence,
assay ablations, and GRPO credit and lifecycle using a fake provider.
The loader opens the benchmark without model calls. To run the optional
structure and graph tests, install the dependencies in
[pilot/requirements.txt](pilot/requirements.txt) and run
`PYTHONPATH=pilot python3 -m unittest discover -s pilot/tests -q`. The benchmark, scorer, and oracle own the hidden measurements. A
policy may receive only the public observation.

## Research archives

The [December 9 snapshot](https://github.com/su4532/medchem-rl/tree/archive/pre-presentation-main-20261210)
preserves the full previous checkout, including legacy protocols, provider
pilots, deployment tools, viewers, and the original results manifest.
The [Inkling research archive](https://github.com/su4532/medchem-rl/tree/archive/inkling-research-20261210)
covers earlier training families and operational scripts. Large historical
artifacts are indexed in [SNAPSHOT_20261201.md](SNAPSHOT_20261201.md).
