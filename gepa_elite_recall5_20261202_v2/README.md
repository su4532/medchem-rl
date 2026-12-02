# Five-round GEPA elite-recall experiment, December 2, 2026

Prepared for Douglas: **frozen free Inkling 2 Mini**, **Astra low reviewer**, **20
training environments**, **10 validation environments**, and **20 held-out test
environments**, all at a **10% assay allowance**. Preparation makes no provider
inference calls and launches no optimizer. GEPA evolves the selection strategy;
Inkling weights are never trained or restored from a historical adapter.

## Ready-to-run commands

From the repository root:

```sh
bash gepa_elite_recall5_20261202_v2/launch.sh preflight
bash gepa_elite_recall5_20261202_v2/launch.sh check
```

Both commands are offline with respect to model inference. `check` uses actual
SDK/renderer objects, a local HTTP server for the Codex wire audit, and scripted
providers for GEPA lifecycle tests. It never calls a live reviewer or policy.

The following commands **do make live model calls** and are authorized for the five-round run; consult live receipts for execution status:

```sh
bash gepa_elite_recall5_20261202_v2/launch.sh search
# Only after search is complete and its selection is frozen:
bash gepa_elite_recall5_20261202_v2/launch.sh test
```

The launcher uses the existing `pilot/.venv/bin/python` for the official Codex
SDK and vendored upstream GEPA, and `.venv-tinker/bin/python` for Tinker and
Inkling rendering. It changes no installed packages. Exact current distributions
are captured in `requirements-coordinator.lock.txt` and
`requirements-worker.lock.txt`. Override interpreter locations with
`MEDCHEM_CODEX_PYTHON` and `MEDCHEM_TINKER_PYTHON` when restoring elsewhere;
restore the recorded versions. Worker dependency drift stops before sampling.

Default outputs: the workspace's
`gepa-elite-recall-runs/5rounds-20261202-v2/`. Default private Codex state: the workspace's
`.benchmark-codex-state/gepa-elite-recall5-20261202-v2/`. Both sit outside the
interactive `~/.codex` directory. Their locations may be selected once, before
a live run, with `MEDCHEM_GEPA_RUN_DIR` / `MEDCHEM_GEPA_STATE_DIR`; preserve those
same directories for every continuation. The launcher uses
`harness/isolated_codex.py --exclude-instructions --freeze-config` and links the
existing sign-in rather than copying credentials. Tinker uses its ordinary SDK
credential chain; no key or credential file is copied or parsed by this code.

Tinker authentication and account identity were checked successfully during
preparation. That read-only check does not establish free-tier capacity or a
successful live sampling session. Before sampling, the worker verifies that
`thinkingmachines/Inkling-2-Mini:peft:65536:free` is advertised and requests that
exact route. It never falls back to the paid Mini route. The requested reviewer
is `gpt-6-astra` with low reasoning, from the current local model catalog.

## Dataset and split

The new panel uses the frozen primary-only 120-view panel at parent commit
`1876dd2`, preserving compressed input bytes and hashes. Its selection is
deterministic and uses no model results.

| Split | Environments | Compound entries | Elite entries | Total assays | New assays |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 20 | 4,937 | 157 | 485 | 465 |
| Validation | 10 | 4,879 | 126 | 483 | 473 |
| Test | 20 | 4,668 | 262 | 458 | 438 |

Assay totals above are **one rollout per environment**, including one supplied
starting measurement in each environment. Repeats multiply those totals.
Compound and elite entries can overlap between environments inside one split.

The original ten test environments and original ten validation environments
are retained. Ten additional tests are selected from the parent's unused-for-
training prepared training pool, excluding its forced historical training
groups. The remaining 20 training environments are chosen from the residual
pool; 70 environments are unused. Whole groups linked by target name,
provenance, or identical recorded SMILES stay together across train,
validation, test, and unused. Independent overlap checks cover all three
active split pairs. This is not a scaffold-disjoint or pristine external split.
The full panel has been benchmarked previously by the team; no claim of
pretraining decontamination is made.

All ten **added** tests have an independently replayed, legal action route that
recovers every exact elite within the allowance. This is stronger than a
counting bound: the certificate contains actual measured branches, exact graph
distances and assayed endpoints. It need not be the shortest route. The private
certificates and all outcomes stay evaluator-owned and are never forwarded to
either model as hidden-label answer lists. Failed greedy certification would
not prove infeasibility; only successfully replayed certificates qualify here.

| Added test target / view | Compounds | Elites | Total / new allowance | Certificate new assays |
| --- | ---: | ---: | ---: | ---: |
| PDE10A, articles `e9335a0f` | 91 | 1 | 9 / 8 | 2 |
| PDE10A, patents `0b30d535` | 95 | 4 | 9 / 8 | 4 |
| Lysophosphatidic acid receptor 1 | 278 | 5 | 27 / 26 | 6 |
| PDE10A, patents `28f3c5d9` | 126 | 4 | 12 / 11 | 4 |
| Lysine-specific histone demethylase 1A, `30d46477` | 69 | 1 | 6 / 5 | 2 |
| BRD4 [352–457] | 277 | 8 | 27 / 26 | 8 |
| Sodium channel type 8 alpha | 160 | 5 | 16 / 15 | 7 |
| Lysine-specific histone demethylase 1A, `4ab058a7` | 54 | 4 | 5 / 4 | 4 |
| Sodium channel type 5 alpha | 157 | 4 | 15 / 14 | 5 |
| 5′-nucleotidase | 308 | 7 | 30 / 29 | 7 |

Use `test-environments.csv` and `panel/splits.json` for authoritative full view
IDs. The original ten still include three environments whose elite counts alone
prevent 100% recall at 10%. The combined test's mean counting ceiling is 92.12%,
before graph constraints. Added tests are explicitly selected for full
recoverability and must be reported separately from the original cohort.
There are 14 linked groups across the 20 test environments, not 20 independent
biological targets. Strata: training 19 gap95 / 1 random; validation 7 / 3;
test 15 / 5. This prepared split is not optimized for balanced strata.

## Fixed environment and score

Every episode gets `floor(0.10*N)` total potency measurements, including the
supplied start. There is no STOP action, first-hit stopping, assay-use penalty,
potency-gain reward, or any-hit bonus. The episode continues to budget exhaustion
or no legal candidates. Invalid outputs get two correction attempts after the
first rejection, with no assay charge; a third invalid answer ends that stage's
episode as a protocol failure. Truncated completions cannot execute actions.
Infrastructure failures interrupt the run and never become zero-reward episodes.

The elite set is every finite **exact** pActivity at least the full-pool best
exact pActivity minus `log10(3)`, inclusive tolerance `1e-10`. Censored values
remain bounds and receive no exact elite label. Score = distinct measured elites
/ full-pool exact elites. The headline is the mean across environments of each
environment's mean over repeats. Denominators, recovered counts, starting/final
recall, signed within-episode changes, any-hit, assay use and protocol failures
are retained. Paired optimized-minus-base recall is a separate reported change.

Each decision receives the full acquired ledger and **only the one-sentence
rationale** from each previous accepted decision. Old branch/endpoint answer
objects and detailed thinking are not replayed. The currently committed branch
remains visible at selection stage. Committing to a measured branch and an
exact distance of 1–3 reveals every unmeasured endpoint in that shell, without
an eight-choice cap. Displaying an endpoint never measures it or unlocks it.

The model has no tools or filesystem access through Tinker. A separate sampling
subprocess receives only the public messages and sampling configuration, never
the full graph or hidden outcomes. Astra gets only training public traces and
terminal scalar/count feedback. Reflection shows the complete acquired ledger
once plus the actions/rationales and errors; repeated candidate menus are
omitted to keep inputs bounded. Original full requests/outputs remain on disk.
An explicit 200,000-character prompt guard stops before reviewer submission if
exceeded, without silent truncation. Astra cannot read validation or test traces,
files, certificates, or unmeasured labels through tools. Both models' exact
requests, original outputs and usage are retained as private evidence.

## GEPA and evaluation protocol

The pinned vendored upstream GEPA implementation owns reflective mutation,
minibatch acceptance, Pareto candidate selection, validation, caching and disk
resume. Only `strategy` is editable, with a 6000-character limit. Fixed task
rules are appended authoritatively after the strategy. Format rejection is
distinct from an evaluated chemical failure; ordinary words such as cost or
penalty do not trigger a lexical filter.

Training uses one fixed seeded rollout per each of the 20 environments, with
epoch-shuffled reflection minibatches of four. Validation uses two fixed seeded
rollouts per each of ten separate environments. The highest full-validation
macro recall selects the strategy, with the earlier candidate (including base)
winning ties. Validation provides selection scores but no reflection traces.

The separate `test` command evaluates **base and selected prompts on the same
four fresh seeds per each of the 20 tests**: 80 episodes per prompt. It reports
original, added fully recoverable, and combined cohorts, with paired differences
and per-environment counts. The seeds are requested, not assumed to guarantee
server determinism. Starting test disables further search in that run directory.
Re-running a completed final test returns its saved comparison. Four repeats
are an exploratory evaluation; the default does not report pass@8.

## Limits and resumption

Search limits: at most 5 Astra calls/proposals, a nominal 400 GEPA episode
metric calls, a hard 450 unique episode directories, 16,000 SDK sample
invocations, 8 million completion tokens, and 12 hours from original start.
The metric limit can overshoot within one GEPA iteration; hard caps remain
separate. GEPA may stop sooner and has no guaranteed improvement.

Final test has separate caps: 16,000 SDK sample invocations, 8 million completion
tokens, and eight hours from its original start. Remaining output allowance is
reserved before concurrent calls, so a token cap can stop with unused tokens.
Uncertain samples retain or consume their full allowance. Counts describe SDK
invocations, not the provider's internal HTTP retries. Up to four sampling
workers run concurrently. Astra calls have a 15-minute timeout; sampling has a
10-minute timeout, additionally limited by remaining phase time.

Repeat the identical command with the same source, configuration, data, private
Codex state and output directory. Source/data/config/runtime hashes are pinned
when a live run starts; drift stops resumption. One owner lock excludes a second
coordinator. Completed decisions are replayed from exact saved inputs and raw
responses without new calls. An uncertain reviewer/sample request stops for
receipt inspection rather than being blindly resubmitted. A capped run must not
be restarted in another directory to evade its limits.

`selected.json` and `validation-{base,selected}.json` are search deliverables;
`test-comparison.json` is written only by explicit final evaluation. No remote
compute, optimizer step, paid fallback, historical adapter modification, or
checkpoint write is part of this GEPA implementation.

References: [upstream GEPA](https://github.com/gepa-ai/gepa),
[official Tinker sampling API](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/serviceclient/),
[free Inkling route announcement](https://tinker-docs.thinkingmachines.ai/changelog/).
