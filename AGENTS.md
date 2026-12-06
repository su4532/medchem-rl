# Start here for agents and teammates

Read [docs/ONBOARDING.md](docs/ONBOARDING.md) for the repository map and local
offline entry points, [docs/DESIGN_RATIONALE.md](docs/DESIGN_RATIONALE.md) for
decision summaries and open research questions, and
[docs/TRAINING.md](docs/TRAINING.md) for trainer families and frozen lineage.
Use a run's actual configuration/source/receipts as the authority for that run.
Preserve frozen experiments and keep researcher/evaluator data outside the
evaluated agent's observation and filesystem. Documentation is not authorization
to launch or resume a workload.

# Protein sequence registry for future contexts

New medicinal chemistry training, evaluation and benchmark contexts include the
target protein sequence by default, alongside target and assay context. Follow
[the registry instructions](protein_sequences/README.txt) and resolve the exact
environment input SHA256 with `protein_sequences/registry.py`. Use the actual
assayed organism, construct, chains and mutations when established; retain
qualifications on user-selected references and keep unreviewed mappings blocked.
Honor source-pool exclusions and the explicit scenario-only exception rather
than inventing a protein sequence. Freeze sequence/scenario context, provenance
and checksums with each new run, and use a stable prompt prefix for caching.
Preserve frozen prompts, results, source snapshots and resume state.

# Benchmark and model-call implementations

Douglas requested on November 12, 2026 that future benchmarks and Codex model
calls use the official Codex Python SDK: package `openai-codex`, imported as
`openai_codex`. Prefer `AsyncCodex` for concurrent calls.

Preserve the experiment's requested model, reasoning effort, authentication,
tool isolation, independent-call boundaries, raw evidence, and resume behavior
when implementing the SDK transport. This preference applies to future
implementations; retain the frozen transport of experiments already running.

Official documentation: https://learn.chatgpt.com/docs/codex-sdk#python-library

# Keep automated calls out of desktop chat history

Douglas requested on November 13, 2026 that benchmark/test calls stop filling
his Codex UI history. Launch NEW SDK experiments and offline audits through
`harness/isolated_codex.py`, using `pilot/.venv/bin/python` and a stable private
`--state-dir` outside the interactive `~/.codex` directory. See the launch
example in `harness/README.md`. Keep that same directory for continuation and
disk resume. The wrapper preserves persistent threads and links the existing
sign-in/configuration/instructions; it does not copy credentials or change
model calls. Do not run login/logout or configuration-editing commands through it.

Use the official Python SDK inside the launched benchmark. Do not switch a
resumable experiment to ephemeral threads just to hide its chats. Do not migrate
an existing experiment to a different Codex home or edit its frozen source,
settings, hashes, or evidence; resume it with its original storage. Previously
created chats can be archived separately after their work has completed.

# Benchmark prompt isolation and action space

Douglas clarified on November 13, 2026 that benchmark inputs must exclude
global/project AGENTS instructions. For NEW benchmark states use
`harness/isolated_codex.py --exclude-instructions`, disable project instruction
discovery, and verify the actual request messages in an offline SDK wire audit.
Do not modify the user's shared AGENTS files or migrate frozen experiments.

New reference prompts omit `source`, `background_activity`, and
`context_limitation`; keep verification provenance in private artifacts.
The intended action space is every unmeasured graph neighbor of the starting
compound or any previously assayed compound, without an eight-candidate cap.
Displaying an unmeasured candidate does not unlock its neighbors. Preserve
historical sampled-menu results and label the new protocol separately.

# RL environment design and validation

Douglas requested on November 13, 2026 that lessons from other RL environments
carry into this benchmark. For future environment/harness changes, read
`harness/RL_ENVIRONMENT_LESSONS.md`. It records the inspected MiMo task, practical
contract/visibility/replay/verifier controls, and limits of the research. Keep
evaluator-owned outcomes separate from actual agent observations; test both
valid solutions and adversarial failures; distinguish task termination from
infrastructure interruption. Do not infer that a released benchmark or a passing
partial verifier is correct. Preserve frozen experiment definitions and evidence.

# Report starting and final F1 together

Douglas requested on November 18, 2026 that F1 reports always show the starting
prediction's F1 alongside the model's final F1 and the signed change
(final minus starting). Include this comparison in each condition's results row
for both contact F1 and distance-tolerant F1; a separate baseline row alone is
not sufficient.

# Primary benchmark metric: elite recall

Douglas decided on November 30, 2026 that **% elite recovery** is the primary
benchmark metric, and clarified that this means **elite recall**: the percentage
of all elite compounds in an environment that are recovered, rather than the
percentage of rollouts finding at least one elite.

For each rollout, report `100 * |measured compounds intersect elite set| /
|elite set|`, counting distinct compounds. Define the elite set over the full
environment pool: exact pActivity within `log10(3)` of the best exact pActivity,
inclusive with the existing numerical tolerance. Censored values are not exact
elite labels. Displayed or proposed compounds do not count as recovered. State
the assay budget alongside the score and retain per-environment counts and
aggregation details. Pass@8, any-elite hit rate, potency gain, and assay use are
supporting metrics; existing binary `elite_recovery_rate` fields must not be
silently relabeled as elite recall.

New benchmark prompts should ask for as many distinct elite compounds as
possible within the fixed assay allowance, and should not stop at the first
elite hit. Keep hidden labels evaluator-owned. This decision supersedes the
earlier headline emphasis on binary recovery/pass@8. Preserve frozen experiment
prompts, training rewards, sources, evidence, and resume state; any retrospective
recall analysis belongs in a separately labeled report.
