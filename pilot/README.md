# Measured lead-optimization pilot

Two audited, runnable environments are ready for inspection. Every query reveals
an archived experimental result. No docking score, QSAR prediction, or other
computed endpoint supplies the reward. No RL training was performed in this pilot.

Open [the interactive inspector](inspect.html). It shows molecular structures,
allowed edits, source records, graph depth, and saved policy results. Select
**Reveal measurements** to inspect outcomes. This is a curator artifact containing
all labels; it must never be supplied to a policy during evaluation.

| Environment | Compounds | Primary results | Allowed edges | Graph diameter | Fixed scaffold |
|---|---:|---|---:|---:|---|
| JAK1 (`environments/jak1.json`) | 153 | 153 exact biochemical Ki | 1,838 | 8 edits | 12 heavy atoms; 2 variable R positions |
| Moonshot Mpro (`environments/moonshot.json`) | 96 | 88 exact fluorescence IC50; 8 weak-binding bounds | 573 | 4 edits | 14 heavy atoms; 7 variable R positions |

Both selected series are connected. Diameter is the greatest shortest-path
distance between two compounds, not the number of historical design rounds.
JAK1 offers more structural depth. Moonshot is smaller and shallower, but supplies
an independent program, target, chemistry, and source workflow. Both support the
20- and 40-query pilot budgets. The 96-compound Moonshot set was preferred over a
larger set containing unresolved stereochemistry.

## Screening and evidence

The inventory contains 276 HARVEST patent/target/assay groups with at least 100
supplied structure identifiers, plus two overlapping Moonshot views. These are
candidate pools, not 278 independent campaigns. Nine candidate graphs were
screened and five original patents were audited in detail. The remaining groups
were not individually reviewed. See the disposition ledger (`screening/disposition.json`)
and selection protocol (`screening/selection-protocol.json`).

JAK1 comes from [Genentech patent US20110201593A1](https://patents.google.com/patent/US20110201593A1/en).
The source describes synthesized tricyclic inhibitors and measured SAR. The
HARVEST JAK2 pool supplied the structure candidates; the primary **JAK1** values
were extracted from the original patent's Table 4. The funnel was 490 source
rows → 317 exact name-to-structure matches → 314 warning-free matches → 292
after quarantining ambiguous duplicate identities → 244 after excluding
unassigned potential tetrahedral stereochemistry → a 153-compound connected
fixed-scaffold series. All final compounds have one source row; none required
averaging across examples. Exact JAK1 Ki spans 0.30–480.61 nM.

Original systematic names were independently parsed with OPSIN 2.9.0 and matched
to the extracted structures, including specified stereochemistry. This was not
an image-by-image manual audit of every patent drawing. Details, exclusions,
source names, assay conditions, and the other four patent audits are in the
patent audit (`patent_audit/README.md`). RORγ, PARP, and c-Cbl candidates exposed
structure, alias, or value disagreements that require further adjudication;
they were not silently corrected and included.

Moonshot uses the authors' [achiral/enantiopure export at pinned commit
bb7317c5](https://github.com/asapdiscovery/COVID_moonshot_data_clean/blob/bb7317c5f8c122de5190fbaf7fc9e92d1077841b/cdd_achiral_enantiopure_dates_2023_10_18_filt.csv).
The corresponding pool has 803 rows and 796 normalized structures. The retained
96-compound isoquinoline/amide series has exact IC50 values of approximately
0.133–72.5 µM, plus eight explicit IC50 >99.5 µM bounds. Each retained structure,
value, and censoring flag was checked against its original export row. This
validates the export mapping, not the underlying raw laboratory measurements.
The broader project is described in the [Moonshot paper](https://doi.org/10.1126/science.abo7201).

**Provenance convention:** in JAK1 `measurement.source_records`, `source_file`
and `source_line` identify HARVEST **structure lineage**. They do not identify
the JAK1 numeric column. The node's private `additional_experimental_endpoints`
records contain the original Table 4 row, column, raw µM value, and URL for
JAK1/JAK2/JAK3/TYK2. Only JAK1 is rewarded. The independent validator directly
checks that column rather than reading JAK2 values from the HARVEST CSV.

## Structural rules and episode behavior

A substitution edge changes one connected terminal fragment at one attachment
position. The exact unchanged core retains at least two-thirds of the heavy
atoms of each endpoint; each changed fragment has at most eight heavy atoms.
Hydrogen is permitted. Unchanged stereochemistry is preserved. A single
tetrahedral stereocenter flip is represented as a separate edit type.

Every series also has one fixed, chemically reviewed scaffold and a consistent
R-group decomposition. A substitution must change exactly one R-group column,
and its local unchanged core must contain the fixed scaffold. This prevents
two separate scaffold-site changes from hiding within a large terminal fragment.
All decompositions and retained edit witnesses reconstruct their endpoints.
R-group labels are computational alignment conventions, not patent numbering.
Edges are structural changes; they do not imply a verified one-step synthesis.
No reagent library or synthesis template restrictions were added.

An episode starts with one free measured compound. Each action selects one
unobserved neighbor of **any already observed compound**, costs one query, and
reveals its actual recorded primary result. Invalid or repeated actions consume
no budget. The available frontier includes SMILES, edit witnesses, and degree;
unobserved assay labels are withheld. No result is available outside this pool.

Higher pActivity is better: `9 − log10(value in nM)` or
`6 − log10(value in µM)`. The reward is the increase in the best observed exact
pActivity. Bounds are preserved, never point-imputed. When a start is censored,
the first exact result establishes the baseline and earns no artificial gain.
Ki and IC50 from different targets are not interchangeable measurements.

Five starts per environment were fixed without assay magnitudes: one peripheral
graph root and four roots chosen by a fixed structure-ID hash. These are
**synthetic starts**, not documented historical hits. Neither environment has
established historical result-availability order. Patent example numbering,
publication dates, and graph distance do not supply that order.

Private evaluation reports best pActivity, its acquisition curve, improvement,
and regret relative to the best exact measurement in the reachable series.
“Full pool” in these metrics means the selected 153- or 96-compound environment,
not the original patent or entire Moonshot archive. Both selected environments
are fully connected, so their reachable and full-pool optima coincide.

## Completed runs

There are **120 conventional baseline episodes**: two environments × random,
highest-degree, and Morgan random-forest UCB policies × 20/40-query budgets ×
10 seeds. The starts are paired across policies. The degree policy measures the
value of graph topology alone. RF-UCB uses radius-2, 2,048-bit chiral Morgan
fingerprints, 128 trees, and mean + 1×tree-prediction standard deviation; it
omits censored labels and samples randomly until two exact observations exist.
These are untuned implementation baselines. Settings and environment hashes are
in configuration.json (`results/baselines/configuration.json`), with
aggregate results (`results/baselines/summary.csv`) and complete trajectories.

Two fresh LLM subagents also completed one 20-query episode each, making
individual decisions and recording short SAR rationales. Their weights remained
fixed. The broker supplied only observed outcomes and current candidates. The
blinding was enforced by the agent protocol, not a filesystem/network sandbox.
The exact deployment model identifier was not independently logged, so this is
a current-session Codex smoke test, not a reproducible named-model benchmark.

The comparison below uses the same seed-0 starting compound and 20-query budget
for every policy. Lower Ki/IC50 is better.

| Policy | JAK1 best Ki, nM | Moonshot best IC50, µM |
|---|---:|---:|
| Random | 0.75 | 0.331 |
| Highest degree | 0.57 | 0.392 |
| Random forest UCB | 0.84 | 0.331 |
| Frozen LLM | 0.57 | 0.353 |

The LLM improved from its starts (JAK1 10.8 nM; Moonshot approximately 3.35 µM),
but tied the degree baseline on JAK1 and trailed random/RF on Moonshot. **There
is no consistent LLM advantage in these two smoke tests.** One episode per
environment cannot estimate efficacy or generalization. See the
paired comparison (`results/matched-comparison.json`) and
LLM traces (`results/llm`).

Baseline aggregate plots use regret rather than mean gain: some starts are
censored, making gain undefined for those episodes. Ten random seeds are not
ten independent campaigns. Both environments were frozen before these runs.

## Run locally

Commands below run from the project root. The existing `pilot/.venv` has Python
3.11.8 and the versions in [requirements.txt](requirements.txt). A fresh setup is:

```sh
python3.11 -m venv pilot/.venv
pilot/.venv/bin/python -m pip install -r pilot/requirements.txt
```

Create an episode and inspect its public observation:

```sh
pilot/.venv/bin/python pilot/medchem_env/runtime.py init \
  --environment pilot/environments/jak1.json \
  --state pilot/results/manual/jak1-state.json --budget 20 --seed 0 \
  --output pilot/results/manual/observation.json
```

Choose an ID from `available_actions`, then substitute it for `CANDIDATE_ID`:

```sh
pilot/.venv/bin/python pilot/medchem_env/runtime.py step \
  --environment pilot/environments/jak1.json \
  --state pilot/results/manual/jak1-state.json --action CANDIDATE_ID \
  --trajectory pilot/results/manual/trajectory.jsonl \
  --output pilot/results/manual/transition.json
```

`observe` restores the current observation; `evaluate` returns private metrics
and should only be called after the policy finishes. Both accept the same
`--environment` and `--state`. Replace `jak1.json` with `moonshot.json` for Mpro.
The Python interface is `MeasuredPool.load(path)`, then
`Episode(pool, budget=20, seed=0)`, `observation()`, and `step(node_id)`.

Re-run baselines into a new output directory:

```sh
pilot/.venv/bin/python pilot/medchem_env/baselines.py \
  --environment pilot/environments/jak1.json \
  --environment pilot/environments/moonshot.json \
  --output pilot/results/baselines-rerun \
  --seeds 0 1 2 3 4 5 6 7 8 9 --budgets 20 40
```

Recreate the final environments from the frozen audited inputs and compare their
canonical hashes. The output directory must be new:

```sh
pilot/.venv/bin/python pilot/reproduce_selected.py \
  --output pilot/results/reproduction-rerun
```

This reproduces final curation, not source extraction from scratch. Source
downloads, intermediate pool tables, graph builders, scaffold selections,
OPSIN audit code, and original patent tables are retained. The patent audit
README explains historical script dependencies and paths. Neither the original
276-group inventory nor the source-name audit is a polished one-command pipeline.

Validation and inspector regeneration:

```sh
PYTHONPATH=pilot pilot/.venv/bin/python -m unittest discover -s pilot/tests -v
pilot/.venv/bin/python pilot/validate_sources.py
pilot/.venv/bin/python pilot/inspect_environments.py --results pilot/results/baselines
```

The standalone HTML can be opened locally. The current in-app preview serves
only `pilot/view/index.html` on `127.0.0.1:8768`. To start that preview again:

```sh
cp pilot/inspect.html pilot/view/index.html
python3 -m http.server 8768 --bind 127.0.0.1 --directory pilot/view
```

## Validation and interpretation

All **42 unit tests**, **249 final source checks**, and **6,742 edge-endpoint
reconstruction checks** pass. The independent audit (`results/independent-audit.json`)
also replayed both LLM trajectories and checked matched starts, query budgets,
rewards, and frozen environment hashes. It returned a qualified pass with no
blocking issues. A subsequent runtime guard rejects exact values conflicting
with supplied bounds; it did not change these environments or run results.

This establishes two useful development environments for measured-potency
acquisition. It does not yet establish full multi-objective lead optimization,
historical decision reconstruction, synthesis feasibility, or an RL benefit.
The observed pool contains publication/selection bias, and its topology reveals
where human chemists invested effort. Public compounds may also be in model
pretraining. Later learning claims need additional program and patent-family
holdouts, repeated matched LLM runs, isolated policy workers, immutable model
identifiers, and preferably genuinely chronological evaluation campaigns.

All work ran locally on CPU. Source and derived files remain local; no assertion
of a permissive HARVEST or patent-material redistribution license is made.
