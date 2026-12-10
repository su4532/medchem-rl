# multienv

Two-mode acquisition from archived experimental measurements. The first panel
contains ten environments: five from the frozen 100-elite panel and five from
outside that panel's provenance groups. Each has one declared secondary scoring
objective; other accepted secondary endpoints remain available for purchase.
The runtime also supports requiring multiple named secondary objectives.

The shared-budget contract below describes the generic engine. The recorded
10% and 50% pilots use separately versioned caps and stopping rules in
`multienv_rollout/`; see [the design rationale](../docs/DESIGN_RATIONALE.md).
For commands from this GitHub checkout's root, begin with
[onboarding](../docs/ONBOARDING.md). The build examples below retain the original
outer-workspace layout used to prepare the frozen panel.

## Action contract

Every episode begins with one free potency measurement. The shared allowance is
`floor(0.05 * N)`, including that measurement. A new potency assay or one
compound–secondary-endpoint assay costs one unit. This equal-cost convention is
benchmark accounting, not an estimate of experimental prices.

1. At `mode`, choose `potency` or `endpoint`, or stop.
2. Potency mode has a `potency_branch` decision (a previously potency-measured
   compound and exact graph distance 1–3), then `potency_selection` (assay one
   of **all** unmeasured compounds in that shell). Intermediates are unmeasured.
3. Endpoint mode has `endpoint_selection`: assay one listed endpoint of a
   previously potency-measured compound. Reveal only the purchased endpoint.
4. Return to mode selection. Joint success does not terminate an episode.

Unsupported, malformed, and repeated assay requests do not spend budget. Valid
unfavorable results spend budget and remain in the ledger. Missing archival
values are not failures. Choosing a mode or branch costs no assay units.
Displaying a structure does not make it a legal branch or endpoint-assay subject.
Every accepted decision retains one short prospective sentence, not hidden
reasoning. The engine contains no model client or training implementation.

Example actions, each supplied at its appropriate stage:

```json
{"action":"choose_mode","mode":"potency","rationale":"Explore a new analog."}
{"action":"branch","branch_compound_id":123,"exact_jumps":2,"rationale":"Explore the next structural shell."}
{"action":"assay_potency","compound_id":456,"rationale":"Measure this analog first."}
{"action":"choose_mode","mode":"endpoint","rationale":"Characterize a measured candidate."}
{"action":"assay_endpoint","compound_id":456,"endpoint_id":"E001","rationale":"Measure the stated secondary property."}
{"action":"stop","rationale":"Stop this episode."}
```

Use IDs from the current observation. Each line above is a separate action,
not one JSON document. Rationales must be single-line, at most 40 words and 400
characters, with at most one sentence-ending punctuation mark.

## Top-decile intersection and censoring

The user's updated joint criterion replaces the earlier prospective cutoff
proposal **only in multienv**. Existing experiments and potency-elite definitions
are unchanged.

- Primary: top `ceil(0.10 * N)` ranks over all graph compounds, higher pActivity
  better, including usable censoring intervals.
- Secondary: top `ceil(0.10 * n_endpoint)` ranks over distinct compounds with
  usable numeric measurements/bounds for that exact endpoint and condition.
  Missing values and quarantined conflicts are absent from this reference
  population. Categorical/approximate values are preserved but not ranked.
- Include all ties: rank is one plus the number of strictly better compounds.
  A tied boundary can include more than 10% of the population.
- Compute both worst- and best-case rank under the reported intervals. A
  **certified** member qualifies in every consistent assignment; a **possible**
  member qualifies in at least one. Bounds are never replaced by their limits.
  Compatible multiple bounds are intersected; conflicting exact/bound records
  are excluded from ranking without averaging.
- A certified joint qualifier belongs to the primary and every declared
  secondary certified set. Recovery requires purchasing its potency and all
  required secondary measurements. The free starting potency counts.

The evaluator reports `joint_recall_percent = 100 * recovered / certified_joint`
and `reward = recovered / certified_joint`, without an extra assay penalty.
This is recall **conditional on the certified recorded-data set**, not an estimate
of full-population joint recall. It separately reports possible membership and
the original exact within-3x potency elite recall.

When the certified intersection is empty:

- `empty_certified`: even the possible intersection is empty among recorded
  secondary data. Missing measurements elsewhere can still hide joint qualifiers.
- `censoring_unresolved`: the possible intersection is nonempty but censoring
  prevents certifying any member.

Both return `null` joint recall/reward; they must not become zero-reward policy
evaluations. They remain useful diagnostic environments. The ten-environment
panel retains both categories rather than selecting only successful overlaps.

## Directions and sampling limits

Directions and purposes are explicit in `panel10.json`; nothing infers "good"
from "high" globally. Solubility and oral bioavailability are maximized. hERG
IC50 and cytotoxicity CC50 are also maximized because higher concentrations are
required for adverse effects. Cellular potency IC50/EC50 is minimized. Declared
selectivity tasks maximize the off-target Ki/IC50; the declared dual CDK4/CDK6
task minimizes CDK6 IC50. Those selectivity/dual-target tasks are benchmark
choices, not universal clinical desirability or historical intent claims.

Only `primary_verified` secondary links are used. Reviewed exclusions remove
identified calculated properties, experimental-condition columns and statistics.
Source conditions and units stay distinct; unit conversion is explicit. Source
drawing and absolute-stereochemistry validation limitations remain. Numeric
values are archived source results, not new experimental replication.

Selection spans **any-secondary union coverage**; scored-endpoint coverage may
be much smaller. `selection.csv` reports both. In particular, a high union
coverage does not imply dense solubility or PK measurements. Sparse endpoints
can have very small reference populations, so top-decile membership is coarse.

The eligible-endpoint menu reveals retrospective data support for compounds
whose potency has been measured. It does not eliminate historical testing-policy
cues, publication bias, or pretraining contamination. Paired-world tests address
outcome disclosure, not every possible information channel.

## Build and run locally

The package uses only Python's standard library. From the working project root
`/Users/linair23/Desktop/projects/medchem-llm`, use the existing Python environment:

```sh
PYTHONPATH=medchem-rl pilot/.venv/bin/python -m multienv.census \
  --project "$PWD" --output output/multienv-census-NEW

PYTHONPATH=medchem-rl pilot/.venv/bin/python -m multienv.prepare \
  --project "$PWD" --output output/multienv-panel-NEW

PYTHONPATH=medchem-rl pilot/.venv/bin/python -m multienv.validate \
  --panel output/multienv-panel-NEW --output output/multienv-panel-NEW/validation.json

PYTHONPATH=medchem-rl pilot/.venv/bin/python -m unittest discover \
  -s medchem-rl/multienv/tests -v
```

The census reports lower/higher sensitivity analyses for every numeric assay;
those are **not** automatic desirability assignments. Environment-level census
status aggregates across endpoint conditions and is empty only when all of
them are empty for the chosen direction. The selected panel uses individually
declared directions and does not aggregate arbitrary opposing goals.

Initialize one environment, substituting its actual filename:

```sh
PYTHONPATH=medchem-rl pilot/.venv/bin/python -m multienv init \
  --environment output/multienv-v1-20261130/environments/ENVIRONMENT_ID.json \
  --state output/manual-multienv/private-state.json \
  --output output/manual-multienv/observation.json
```

Write one action object to `action.json`, then:

```sh
PYTHONPATH=medchem-rl pilot/.venv/bin/python -m multienv step \
  --environment output/multienv-v1-20261130/environments/ENVIRONMENT_ID.json \
  --state output/manual-multienv/private-state.json \
  --action output/manual-multienv/action.json \
  --request-id unique-request-id --expected-revision 0 \
  --trajectory output/manual-multienv/private-trajectory.jsonl \
  --output output/manual-multienv/observation.json
```

Reuse a request ID only for retrying the identical action. A committed retry
returns the original response without another charge, including after disk
resume. A different action under that ID is rejected. Revisions reject stale
actions. State restoration replays accepted events against the pinned data hash.
The CLI locks each state file across read/validate/write on macOS, Linux, and Windows to serialize
concurrent retries; separate episodes use separate state paths.
`observe` restores the public observation. `evaluate` writes private metrics
and the CLI permits it only after termination.

Give an agent only the public observation and action interface. The environment
JSON, state, manifests, source database, trajectories, census, and evaluation
outputs are broker/evaluator artifacts. This file-based broker is not an OS
sandbox. Future Codex model runs must use the official SDK, isolated persistent
state, instruction exclusion and a wire audit required by the project; this
implementation does not launch any model calls.
