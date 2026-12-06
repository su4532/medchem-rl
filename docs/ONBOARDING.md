# Start here: project and repository map

This is a research workspace for learning how to choose medicinal chemistry
experiments. An agent explores a fixed graph of compounds, pays a limited assay
allowance to reveal archived measurements, and tries to recover desirable
compounds. We study the environment, the agent's information and memory, model
behavior, and training separately. The archived measurements are experimental
source data; running this environment does not perform new chemistry.

This guide records the project rationale and implementation structure as of
December 1, 2026. It summarizes decisions and evidence; the versioned source,
configuration and receipts of a particular experiment define what actually ran.

## Read in this order

1. This page for the map and terminology.
2. [Design rationale](DESIGN_RATIONALE.md) for the decisions, tradeoffs and open
   questions, especially the distinction between controlling disclosure and
   demonstrating that a leakage channel has been removed.
3. [Training infrastructure](TRAINING.md) for trainer families, frozen source
   copies, launch/dependency files, checkpoints and resume behavior.
4. [Protocol decisions](../PROTOCOL_DECISIONS.md) for precise potency benchmark
   definitions and the historical objectives that must stay separately labeled.
5. [Multienv](../multienv/README.md) and the [viewer](../viewers/multienv/README.md)
   for the latest multiproperty environment and the actual prompts and outputs.

Agents making changes should also read [AGENTS.md](../AGENTS.md) and
[environment validation lessons](../harness/RL_ENVIRONMENT_LESSONS.md).

## The data and execution path

```mermaid
flowchart TD
  A[Archived assay sources] --> B[Curation and provenance]
  B --> C[Frozen environment panel]
  C --> D[Evaluator: private graph and outcomes]
  D --> E[Broker: legal actions and purchased measurements]
  E --> F[Agent or training policy]
  F -->|validated action| E
  E --> G[Saved requests, outputs and transitions]
  G --> H[Independent replay and metrics]
  G --> I[Trajectory and model I/O viewer]
```

The environment owns outcomes; the agent gets a public observation. A harness
turns that observation into a model call, validates its action and persists the
result. A trainer additionally collects per-turn tokens/log probabilities and
updates a policy. The viewer reads saved evidence and makes no model calls.

| Location | Responsibility | Good entry point |
| --- | --- | --- |
| `bindingdb_campaigns/` | Source ingestion, assay/scaffold grouping, graph inputs, provenance and curation audits | [Source tools](../bindingdb_campaigns/src) |
| `protein_sequences/` | Canonical environment-to-construct sequence registry, source conflicts, checksums and user resolutions | [Registry instructions](../protein_sequences/README.txt), [review queue](../protein_sequences/REVIEW.txt) |
| `chembl_pubchem_mining/` | Separate ChEMBL/PubChem candidate and draft-environment work | [README](../chembl_pubchem_mining/README.md) |
| `pilot/medchem_env/` | Earlier graph, series and runtime machinery reused by later work | [Runtime](../pilot/medchem_env/runtime.py) |
| `harness/` | Panel preparation, model transports, action protocols, evidence capture, replay and benchmark reports | [README](../harness/README.md), [GAP95 protocol](../harness/gap95_protocol.py) |
| `multienv/` | Model-independent two-mode environment, censoring-aware ranking, panel preparation and CLI | [README](../multienv/README.md), [engine](../multienv/environment.py) |
| `multienv_rollout/` | Codex SDK orchestration, separate-cap protocols, audits and exports | [10% runner](../multienv_rollout/run.py), [50% runner](../multienv_rollout/half50_run.py) |
| `rl_*`, `gepa_*` | Dated training, continuation, precision and prompt-search families | [Training map](TRAINING.md) |
| `deploy/` | Historical deployment and input preparation tooling | [Hyak deployment](../deploy/hyak-20261118/README.txt) |
| `output/multienv-*` | Frozen panel, pilot configurations, requests, responses, transitions, evaluations and audits | [Prepared-panel report](../output/multienv-v1-20261130/REPORT.txt) |
| `viewers/multienv/` | Static graph/assay/trajectory viewer with per-call raw I/O and ZIP exports | [Local viewing](../viewers/multienv/README.md) |
| `tools/` | Workspace snapshot staging, credential screening and release upload | [Snapshot scope](../SNAPSHOT_20261201.md) |

Large historical data/evidence lives in the private GitHub snapshot release.
[Restoration instructions](../SNAPSHOT_20261201.md) explain groups, parts and
checksums. A clone contains the current code, training source/panels/configs and
latest multienv evidence; it does not need the whole historical release to open
the multienv viewer or run its standard-library tests.

## Terms that are easy to confuse

**Environment** means one fixed assay/scaffold graph and its outcome table.
**Endpoint** usually means an assay/property in multienv; older graph code may
use it for a compound at the end of a graph action. **Measured** means an assay
result was acquired in that episode. Displaying a candidate does not measure it.
The supplied starting potency is included in the potency measurement count.

**Potency elite** means an exact activity within 3-fold of the pool's best exact
activity. **Elite recall** is the percentage of all those elites recovered.
**Joint qualifier** in multienv means certified membership in both the primary
top decile and every declared secondary top decile. Its recovery requires all
those assays. These are different sets and metrics.

**Pass@8**, **any-elite hit rate**, **elite recall**, **joint recall**, and
**shaped training reward** cannot be substituted for one another. In particular,
some frozen RL runs optimize potency gain plus an elite-hit bonus, while the
current potency benchmark's headline metric is elite recall. A new metric
decision does not rewrite a past training reward.

## How to inspect an experiment

Start with its README/report, `configuration.json`, lineage and frozen `source/`
if present. Check the panel/start, model and reasoning setting, objective,
assay accounting, sampling seeds, stopping rule and completion status. Follow
the saved requests and responses to verify what the model actually received.
Then inspect transitions and independent replay/evaluation. A model's rationale
is a recorded explanation, not proof of its causal decision mechanism.

Date-named directories preserve different protocols and continuations. Several
contain similar-looking `environment.py` or `run.py` files on purpose. Do not
consolidate them or update a frozen source copy during a cleanup. For a new
experiment, copy the selected implementation into a new directory, declare
changes and lineage, and retain the parent evidence.

For new protein-sequence contexts, resolve the exact environment input hash
through `protein_sequences/registry.py`. Recorded target chains remain
candidates until the assayed construct is checked or the user explicitly
resolves the uncertainty. Keep ambiguous mappings in the review queue rather
than silently choosing a chain or full-length wild type. Freeze the selected
sequence, checksum, provenance and decision receipt with the new run; a registry
update must not rewrite a frozen prompt.

The source data, environment JSON, evaluator state, hidden labels, whole-run
traces and curator view are available to researchers in this private repository.
They must remain outside the evaluated agent's filesystem/tools and observation.
The file broker is a disclosure contract, not a filesystem sandbox.

## A safe local first session

From the repository root, no API keys, model calls or compute allocation are
needed for these checks:

```sh
python3 -m unittest discover -s multienv/tests -v
python3 -m unittest multienv_rollout.test_protocol multienv_rollout.test_half50 -v
python3 -m http.server 8000 --directory viewers/multienv/dist
```

Open `http://localhost:8000/?run=irak4-50&view=io&step=1&v=wire-v2`.
Inspect the full supplied messages/tools and the actual function-call output;
switch to trajectory mode for graphs and acquired assays. The curator toggle
reveals evaluator information and is for retrospective inspection only.

Before reporting a score, state its metric, denominator, budget including the
starting measurement, aggregation and stopping rule. Distinguish completed
episodes, protocol errors and infrastructure interruption. Inspect actual
receipts/status before resuming anything or proposing a new workload.
