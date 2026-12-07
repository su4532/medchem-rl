# Controlled-menu campaign harness

## Native PPO and pipelined Tinker training

[`tinker_ppo.py`](tinker_ppo.py) sends existing GRPO-style advantages to Tinker's
built-in PPO loss, with bounded gradient-request pipelining and an optimizer
gate on returned completion likelihoods. See the [integration and validation
guide](../docs/TINKER_NATIVE_PPO.md) for token records, checkpoint recovery,
dependencies and offline tests. This transport is explicitly selected by the
P2X3 continuation from update 16; numerical equivalence remains uncertified and
existing trainer defaults are unchanged.

## Current elite-recovery decisions (November 26)

See [the protocol decision record](../PROTOCOL_DECISIONS.md) for the saved-sentence
multiturn contract, exact 1–3-step actions, conservative >3× best-versus-P95
environment filter, and 5% measurement budget. It distinguishes the newer
GAP95/elite experiments from the historical conditions documented below and
records the implementation gaps in this Git snapshot.

## Cacheable rationale-only transport for the next run (November 16)

Use `cache_layout_codex.call` for newly prepared v9 experiments. Its call signature
matches the existing fresh-decision SDK transport, including explicit model and
effort. Existing v7/v8 controllers and frozen run definitions are unchanged; do
not retrofit their imports or resume them under v9. A new controller must select
this transport explicitly and freeze its source dependencies with the new run.

The official `openai-codex` SDK still owns authentication, fresh persistent
threads, native tools, interruption and usage receipts. A single-request loopback
adapter forwards only to the existing HTTPS OpenAI Codex backend. Credentials
remain in memory and are never logged. Actual SDK and upstream request bodies,
the upstream response stream, hashes and forwarding receipts are saved.

The concatenated task text and all public fields are unchanged. The transport
splits that text into immutable user messages for the task and chronological
assay-history entries, then a developer message containing the evaluator-owned
current choices, activity, costs, budget and any correction feedback. JSON text
can span those message boundaries; `input.txt` remains the joined hybrid text,
while `upstream-wire-request.json` records the actual roles and boundaries.
The current-state message follows user history, so it does not replace the last
history message as an implicit cache-write boundary. Prior hidden reasoning and
old choice snapshots are never included. Stable cache affinity is scoped to
protocol/model/effort/task/start; the real SDK thread ID remains distinct.

The backend rejected both explicit cache options and breakpoint markers for
Astra. V9 uses neither. Stable routing alone and splitting into text blocks or
user-only messages did not produce hits on unseen changing states in the probes.
Separating the final environment state as above did. Cache reuse still depends
on prefix size and backend routing; repeated identical inputs are not evidence
of equivalent savings throughout a benchmark.

The final offline audit is `cache-layout-final-audit-20261116/audit.json` and
the final unseen-state live probe is
`cache-layout-final-unseen-live-20261116/audit.json`. The audit covers Astra
low/medium/high and Luna high, exact text preservation, no inherited instructions
or hidden reasoning, immutable history prefixes, correction feedback, strict
tool isolation, and replay without another request. Live probes use archived
observations only to test transport; they are not scored benchmark episodes.
Keep Luna's three-attempt, episode-only failure policy in the next controller.

```sh
pilot/.venv/bin/python harness/isolated_codex.py \
  --state-dir .benchmark-codex-state/NEW_CACHE_AUDIT --exclude-instructions -- \
  pilot/.venv/bin/python harness/cache_layout_preflight.py --output harness/NEW_CACHE_AUDIT
```

## Luna correction amendment (November 16)

`luna_retry_benchmark.py` implements a separate v8 Luna-high condition with up to
three attempts per decision: the initial answer and two corrections. Invalid
actions receive explicit environment feedback and leave measurements, frontier,
reward and assay budget unchanged. Each attempt uses a fresh isolated SDK thread
with the same public state, prior valid rationales, and rejected calls/error
feedback for that decision. After a valid action, rejected-attempt feedback is
discarded. Native tool validation remains strict; no selection is repaired.

The active amendment is `luna-retry-high-20261116`, with private state
`.benchmark-codex-state/luna-retry-high-20261116`. Its abort scope is pinned in
`configuration.json`. Douglas clarified that three invalid attempts end only
that episode; Luna proceeds to the next episode and Astra continues. There is
no fourth attempt at the failed decision. Transport errors remain separate
infrastructure interruptions.

Original Luna work is held in `hybrid100-noref-triplicate-20261116/luna-high`.
The amended runner waits for its lock, validates and replays existing evidence,
labels completed original episodes as legacy, and runs remaining work under v8.
It does not re-query completed decisions or rewrite original inputs or scores.
Each attempt, error, usage receipt and committed transition is saved, and each
finished episode is independently replayed. The six regression tests cover
retry limits, charge accounting, feedback reset, replay and adoption of an
already rejected original attempt. The official-SDK loopback audit is
`luna-retry-audit-v3-20261116`, covering six cases and 15 mocked generations.

Use the amendment's `combined-summary.json` for the three ongoing Astra arms and
the amended Luna status. Its `summary.json` explicitly counts legacy episodes,
new model calls and invalid attempts. The original panel summary still describes
the original, held Luna arm.

## Four-condition hybrid benchmark (November 16)

`hybrid_effort_panel.py` runs the authorized comparison in
`hybrid100-noref-triplicate-20261116`: 100 matched environments, three repeats,
and four conditions (Astra low, medium, high; Luna high), totaling 1,200 episodes.
Each condition has its own configuration and results directory. The v7 transport
pins effort in the SDK configuration, actual turn, saved request and recovery
validation. The hybrid v6 prompt renderer itself is unchanged.

All conditions use no reference ligands, rationale-only carryover, stable numeric
compound IDs, weakest-decile starts among exact measurements below 100 uM, the
full measured-neighbor frontier, 75 additional assays and 0.005 cost per assay.
Two episodes per condition run concurrently (eight total). Any infrastructure
interruption holds unstarted work across the panel. Protocol failures remain
scored attempts and do not cause automatic retries.

`hybrid-effort-audit-20261116` audits every model/effort combination through the
official SDK against a loopback mock. The live run uses the separate stable
instruction-free state directory
`.benchmark-codex-state/hybrid100-noref-triplicate-20261116`. Historical runs and
their state directories stay unchanged. The root `summary.json` is refreshed
every 30 seconds; arm `progress.json` files update when episodes change status.

Refresh a report without inference:

```sh
pilot/.venv/bin/python harness/hybrid_effort_panel.py report \
  --output harness/hybrid100-noref-triplicate-20261116
```

## Current prompt format: hybrid prose and JSON (v6; November 16)

`hybrid_tool_protocol.py` renders the existing v5 public state as prose task rules
and labeled assay context, followed by JSON assay history, the full candidate
list, best activity, cost and remaining budget. It preserves the rule wording,
source context text, measurement precision, censoring relations and candidate
order. Reference ligands get a separate JSON block only when supplied. Native
`assay`/`stop` schemas and action validation are unchanged.

`hybrid_tool_benchmark.py` and `hybrid_tool_codex.py` are separate v6 entry points;
historical sources and runs remain frozen. The actual user-message string is
saved as `input.txt` and `request.json.input_text`. `input.json` remains the
canonical public state used for replay; its JSON wrapper is not sent to the
model. The Qwen adapter uses the same hybrid renderer. Continuous sessions begin
with the hybrid prompt and continue receiving JSON tool observations.

`hybrid-preview-20261116` contains complete EGFR examples before and after one
offline assay, using the existing weakest-decile-below-100uM starts, **no reference
ligands**, 0.005 assay cost and rationale-only history. The preview's rationale
is an explicitly labeled fixture. This is a format preview, not a configured
model/effort comparison or a launched benchmark.

`hybrid_prepare.py` checks 400 public states across all 100 environments, with
and without references, initially and after one assay. The isolated official-SDK
wire audit is `hybrid-audit-20261116`: 24 mock generations test exact hybrid
messages, instruction/tool isolation, fresh-thread rationale carryover,
continuous replay, usage recovery, and invalid/multiple native calls. No model
inference is used. Its stable private state directory is
`.benchmark-codex-state/hybrid-audit-20261116`.

## Current start selection: weakest decile below 100 uM (November 16)

`decile_start_prepare.py` prepares `decile-start-under100um-20261116` with one
reproducibly sampled start per environment. First retain exact point measurements
strictly **below 100 uM**. Within each environment, sort by increasing pActivity
(weakest first) and include through rank `ceil(N/10)`, including all ties at that
boundary. A fixed seeded hash selects one candidate, shared across models and
repeats. The decile is defined after filtering, not across all environments.

Censored measurements can establish cutoffs but do not have exact decile ranks;
this policy excludes them from ranking and starting selection. They remain in
the full assayable graph, as do compounds at or above 100 uM. No bound is imputed
as a point. There is no degree, peripherality, molecular-size or headroom filter.
These are relative-potency starts, not documented historical hits.

The engine remains v5: numeric IDs, 0.005 assay cost, 75 additional assays, and
rationale-only carryover. Preparation retains Astra/Luna high, three repeats,
and references all; it does not launch inference or resume old runs. Inspect
`selection-report.private.json` and `example-egfr-after-one-assay.json` in the
prepared directory. Future calls must use `isolated_codex.py
--exclude-instructions` and the stable private state directory
`.benchmark-codex-state/decile-start-under100um-20261116`.

## Starting-potency subset: around 10 uM (November 16)

`hit_start_prepare.py` prepares `hit-start-10um-20261116` using an exact **3-30 uM**
starting measurement. It selects one compound per eligible environment by a
fixed seeded hash, shared across models and repeats. Degree, molecular size and
future improvements do not enter selection. Censored bounds are ineligible;
environments without an exact value in range are excluded without fallback.
These are retrospective potency-defined starts, not documented historical hits.

The new start policy is pinned in the manifest, with derived environment files
that change only the declared starts. The engine remains the audited v5 below:
numeric IDs, rationale-only history, 0.005 assay cost and 75 additional assays.
Preparation validates the frontier and cost before/after one assay, rejects a
repeat of the starting compound, and preserves original environment hashes.
The prepared comparison uses Astra/Luna high, three repeats and references all.
No inference is launched, and old runs stay paused. For future calls use
`isolated_codex.py --exclude-instructions` with the stable private state directory
`.benchmark-codex-state/hit-start-10um-20261116`.

Inspect `selection-report.private.json` for eligibility/exclusions and
`example-near-10um-after-one-assay.json` for an offline input preview. Compare
scores against the same environment subset and assay cost; greater potency
headroom alone does not establish harder search or transfer to real experiments.

## Current revision: numeric IDs and 0.005 assay cost (v5; November 16)

New work uses `cost005_tool_benchmark.py` and `cost005_tool_preflight.py`
(`native-tools-numeric-cost005-v5`). Each additional assay now costs **0.005**,
including censored measurements. The starting compound and STOP remain free;
the 75-assay budget has a maximum cost of **0.375**. The observation, transition
reward, cumulative cost, checkpoint, final reward and reward curve all use this
same cost. Historical v3/v4 results and reward contracts remain frozen.

The public context omits the `scope` disclaimer and the generic “Use the method
excerpt...” / “Additional structured assay conditions...” placeholders. The
TTK/MPS1 conditions note is also omitted because it repeats the target and
method. Other reviewed construct/cofactor details and explicit conditions are
retained. Source provenance remains in private records. Numeric IDs, candidate
order and eligibility, measurements, reference ligands, rationale carryover,
budget and invalid-action rules are unchanged. This revision changes cost and
context formatting together; it is not a cost-only ablation.

`cost005_prepare.py` checks 400 matched public states across the 100 environments
and prepares `cost005-numeric-20261116` without inference. The SDK wire audit is
`cost005-numeric-audit-20261116`; its private instruction-free state is
`.benchmark-codex-state/cost005-numeric-20261116`. The prepared directory contains
`example-ttk-after-three-assays.json`, a preview replaying the historical TTK
choices under the new cost, and `ttk-source-provenance.private.json`, which links
the BindingDB assay description, Astra's original recall and external ligand
verification evidence. Preparing this revision does not launch or resume a run.

## Numeric compound IDs (v4; November 15)

The frozen v4 pilot uses `numeric_tool_benchmark.py` and
`numeric_tool_preflight.py` (`native-tools-numeric-ids-v4`). Each environment
assigns compounds positive integer IDs `1..N` once, using a keyed hash
permutation. IDs stay fixed across turns, models, repeats, and reference
conditions. Assignment does not use potency, graph position, or display order.
Environments larger than 1,000 compounds retain every compound and use IDs above
1,000. The native `assay.compound_id` argument requires an integer. Strings,
decimals, booleans, unavailable IDs, and already assayed IDs are rejected without
an assay charge; there is no fuzzy matching or repair of model selections.

The joined assay history, candidate ordering, full measured-neighbor frontier,
structures, references, assay values, reward, budget, instructions, and
rationale-only carryover are otherwise unchanged from v3. The existing v3 runs
and their frozen source remain unchanged. The separate v4 transport also
recognizes explicit provider errors and can recover a missing token-usage
notification only from matched original persisted SDK evidence.

`numeric_pilot_prepare.py` validates relabeling across 400 public states covering
all 100 environments, with and without references, initially and after one assay.
It prepares `numeric-ids-luna-20261115`: the established 10 pilot environments,
Luna high, three repeats, references present, rationale-only history (30 episodes).
Use corresponding Luna v3 environments/repeats as the comparator when available;
the older Astra pilot is not a matched Luna control. The real SDK wire audit is
`numeric-ids-luna-audit-20261115-v2`, with 18 offline mock generations and no
inference calls. The first audit is retained with its schema mismatch documented.

Retain `.benchmark-codex-state/numeric-ids-luna-20261115` for continuation. Launch
through `isolated_codex.py --exclude-instructions`; the run directory records the
exact command. Refresh summaries without inference using:

```sh
pilot/.venv/bin/python harness/numeric_tool_run.py report \
  --output harness/numeric-ids-luna-20261115
```

## Full 100-environment rationale-only run (November 15)

After the later provider usage limit, `rationale_limit_retry.py` implements the
explicitly requested retry. It accepts only failed `usageLimitExceeded` turns
with no generated output, tool call, usage receipt, or committed transition.
One actual pending decision per model checks restored access; successful trial
responses are adopted into those decisions without re-querying. Every original
denied attempt and hold record is preserved under the labeled recovery directory.
Current retry details and logs are under `recovery/usage-limit-user-retry-001` and
`recovery/usage-limit-user-retry-001.log`; root `progress.json` remains live.

Both runs initially held on an absent SDK token-usage notification. Their saved
rollouts contained the complete native call, usage receipt, and turn boundary.
The separately versioned `rationale_usage_recovery.py` runner recovers only this
case after matching the original model, input, thread/turn IDs, call IDs,
arguments, completion, and persisted token totals. It calls the unchanged frozen
transport and never reissues the captured decision. Original raw evidence and
invalid model selections remain intact. Prior hold/interruption records and
progress snapshots are preserved under `recovery/persisted-usage-recovery-v1`.
See that directory's amendment, validation, launch arguments, and controller log
for the resumed runs; the root `progress.json` remains the live status file.

The matched `frontier100-rationale-noref-20261115` condition adds 600 episodes
with `references=none`. Its manifest is identical to the reference condition;
`frontier100_noref_prepare.py` checks that the sole public-input difference is
an empty `original_prompt.reference_ligands` list across 200 matched states
(initial and after one assay for every environment). Its separate offline wire
audit passed 16 mock generations. It retains its own private state directory,
`.benchmark-codex-state/frontier100-rationale-noref-20261115`. For the reference
effect, distinguish the 96 environments with supplied references from the four
that have empty lists in both conditions. Use the report command below with the
no-reference output path for that condition's progress and summaries.

`frontier100-rationale-20261115` schedules Astra high and Luna high on the existing
100 environments, with three repeats each (600 episodes). It uses the v3 joined
assay history below, the complete measured-neighbor frontier, and the same verified
reference selection as the 10-environment pilot (96 environments have references).
Historical starts, seeds, neutral IDs, target corrections, budget, and cost are
retained. The earlier full-panel runs used sampled menus; the completed native-tool
pilot covered only ten environments with Astra.

`frontier100_rationale_prepare.py` builds and audits the panel without inference.
`compact_tool_launch.py` schedules bounded concurrent episodes while preserving
the v3 runner's calls and replay behavior. `frontier100_rationale_run.py` launches
the scheduler, then replays completed episodes and writes a per-model summary.
The offline wire audit is in `frontier100-rationale-audit-20261115` and passed 16
mock generations with no inference calls. The private Codex state is
`.benchmark-codex-state/frontier100-rationale-20261115`; retain it for continuation.

See the run directory's `launcher-process.json` for the exact launch arguments,
`progress.json` and `controller.log` for current progress, and `PROTOCOL.txt` for
the frozen design. Refresh the summary without making model calls:

```sh
pilot/.venv/bin/python harness/frontier100_rationale_run.py report \
  --output harness/frontier100-rationale-20261115
```

## Joined assay history (v3; frozen full-panel runs)

The v3 full-panel runs use `compact_tool_benchmark.py` and
`compact_tool_preflight.py` (`native-tools-joined-assay-history-v3`). Version 3
removes the therapeutic-indication disclaimer from program goals, including
contexts loaded from older manifests. Historical context generators and manifests
remain frozen. The completed `native-tools-astra-20261113` results and their v1
source files remain frozen.

`assay_history` replaces the separate `measured_chemicals` and `prior_rationales`
lists. Each row joins `decision`, `id`, `smiles`, the prospective `rationale`, and
the subsequent `p_activity` result. Entry 0 is the free starting compound and has
no rationale. This same current ledger is supplied in both history modes;
continuous mode also retains the native conversation as before.

Activity results use explicit comparisons, for example
`{"relation":"<","value":5.175874166083451}` or
`{"relation":"=","value":8.0}`. Two-sided intervals contain `lower` and `upper`
comparison objects. No null bounds, separate strictness flags, or redundant
`kind` are needed. `=` denotes a reported point result; it does not claim infinite
experimental precision. Original full-precision measurements still determine
reward. Bounds are never imputed as points, and strict/inclusive comparisons
retain the original reported meaning.

Use the same commands shown below with `compact_tool_preflight.py` for the wire
audit and `compact_tool_benchmark.py` for `prepare` / `run`, choosing new private
state and output directories. The current formatter reuses v1's public-field/history
validation, native tools, and SDK transport. The runner/audit have separate files
so the frozen v1 entry points and integrity hashes are unchanged.

The historical v2 preview of the formerly largest rationale-only prompt is
`compact-tools-20261113/example-largest-rationale-only-input.json`. Formatting
validation checked 2,802 measurements without changing values or comparisons;
25 tests and 16 mocked SDK generations passed. No v2 model-inference run was made.

## Native-tool transport and history modes (v1)

The v1 entry point is `state_tool_benchmark.py` (`native-tools-history-modes-v1`). The
sections below this one also describe earlier, frozen protocols; their sampled
menus and final-JSON actions are not the new defaults.

Both versions expose exactly two native tools: `assay(compound_id, rationale)`
and `stop(rationale)`. Arguments are structured tool calls, not JSON extracted
from final-answer prose. Each decision allows fresh internal reasoning; GPT uses
high reasoning effort, and local Qwen uses its thinking-enabled chat template.
The prospective rationale is brief (at most 60 words / 600 characters).

| Mode | What is retained for the next decision |
| --- | --- |
| `continuous` | One persistent SDK conversation and native tool loop for the entire episode: original prompt, reasoning items, assistant messages, rationales, calls, and tool results. Each assay returns the current state. |
| `rationale_only` | A fresh persistent SDK thread for each decision, containing the original prompt, current state, and every previous brief rationale with its selected compound ID. Prior internal reasoning, assistant prose, and old choice-list snapshots are excluded. |

The fresh state contains measured compounds (IDs, SMILES, exact values or bounds),
all available choices (IDs and SMILES), best exact activity, per-assay/cumulative
cost, and remaining assay budget. The original prompt contains the target/assay
context, reward/STOP rules, and the selected verified reference structures. It
omits `source`, `background_activity`, and `context_limitation`. Global/project
AGENTS instructions and unrelated tools are excluded. In continuous mode, old
states remain in history; only the latest choices are legal.

The full frontier includes every unmeasured neighbor of the starting compound
or any assayed compound. Displaying a candidate never unlocks its neighbors.
The starting measurement is free; the budget is 75 additional assays at 0.01
reward units each. Censored assays retain bounds, cost an assay, and cannot
improve the best exact value. STOP and budget/frontier exhaustion are terminal.
The controller validates the entire generated call batch before mutation;
multiple, malformed, unavailable, or repeated selections fail without charging
for that decision. Protocol failures and infrastructure interruptions stay
separate from completed scores.

The GPT transport uses the official `openai-codex` Python SDK (`AsyncCodex`) and
[app-server dynamic tools](https://learn.chatgpt.com/docs/app-server).
SDK 0.168.0 needs a small compatibility bridge for deferred native tool replies;
both that version and the Codex executable are pinned and checked. A passing
offline wire audit against the same source/runtime is required before a new
prepared GPT run can launch. In rationale-only mode the runner captures the tool
call, deliberately interrupts that SDK turn before continuation, and applies the
action locally. That interruption is a decision boundary, not an assay STOP.
Continuous mode replies to each nonterminal native call in the same conversation.
Compaction or model rerouting aborts the experiment instead of silently changing
the history/model condition.

Audit and prepare (no model inference):

```sh
pilot/.venv/bin/python harness/isolated_codex.py \
  --state-dir .benchmark-codex-state/native-tools-audit \
  --exclude-instructions -- \
  pilot/.venv/bin/python harness/state_tool_preflight.py \
  --output harness/native-tools-audit

pilot/.venv/bin/python harness/state_tool_benchmark.py prepare \
  --output harness/native-tools-pilot \
  --mode both --references all --repeats 3 \
  --audit harness/native-tools-audit/audit.json
```

The default manifest has 10 environments and defaults to Astra + Luna: 60
episodes per mode, 120 total. Preparing does not start them. Use new output paths
for a new protocol; completed experiment definitions remain frozen. Launch when
the experiment is requested, retaining the same private state directory on resume:

```sh
pilot/.venv/bin/python harness/isolated_codex.py \
  --state-dir .benchmark-codex-state/native-tools-pilot \
  --exclude-instructions -- \
  pilot/.venv/bin/python harness/state_tool_benchmark.py run \
  --output harness/native-tools-pilot
```

`--mode continuous` or `--mode rationale_only` prepares just one condition.
`run --limit 2` selects the first two scheduled episodes (both modes for the first
model/environment/repeat), not two episodes per condition. Finished decisions
are replayed deterministically without charging twice or querying again.
Unknown in-flight outcomes, including interrupted continuous sessions, require
evidence review; the runner does not blindly restart or resubmit them.

Each episode saves `context-usage.json` with per-decision input, cached-input,
output, and reasoning-output token counts reported by the provider. GPT also
reports the context-window limit. Missing counts remain null, not estimates.
`request.json`/`input.json` record controller inputs, `events.jsonl` and
`rollout.jsonl` retain native SDK evidence, and `evaluation.private.json` holds
evaluator-owned results. Continuous `public-state.json` files are reconstructed
state snapshots, not claims about the complete wire input. The offline audit's
`request-bodies.json` contains actual HTTP payloads sent to the loopback mock.
Keep private artifacts out of model-visible files and shared public bundles.

Local Qwen uses the same native schemas through an OpenAI-compatible local
`/chat/completions` endpoint, with `parallel_tool_calls=false` and
`chat_template_kwargs.enable_thinking=true`. Use the model's original template
and supported server parsers (`qwen3` reasoning / `qwen3_coder` tools for
[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)). The template emits
the raw tool delimiters; the serving parser returns `message.tool_calls` to the
controller. The runner neither invents its own byte parser nor manually adds
tool wrappers. Prepare with `--provider qwen --base-url http://127.0.0.1:PORT/v1`.
Only an explicitly selected loopback endpoint is accepted; no UW proxy calls,
weight downloads, or GPU launches occur automatically. The continuous adapter
replays the original assistant messages, including returned `reasoning_content`;
verify actual tokenized history on the chosen local server before an RL study.
The adapter/mock tests do not establish live model or server behavior.

## Historical controlled-menu contract

The controller owns the measured data and graph. A model client receives a JSON
observation, returns one candidate ID, and receives the next observation. The controller never invokes a model; `benchmark.py` is the separate policy client. Existing graph construction remains paused.

## Episode contract

- One free, declared starting compound with an exact assay result. Start selection
  uses the seed and exact-result availability, not potency magnitude. For paired
  comparisons, fix the same explicit start and sampler seed.
- Default budget: 20 additional compounds. Default menu: eight unique eligible
  compounds. Eligibility is an unmeasured neighbor of **any** measured compound.
- Menu sampling chooses an eligible observed parent uniformly, then one of its
  eligible fixed-scaffold R sites uniformly, then a coarse edit class uniformly,
  then a molecule uniformly. Repeat without replacement and shuffle display order.
  Classes are addition from H, removal to H, growth, shrinkage, same-size
  replacement, or stereochemical change. These are structural conventions, not
  synthesis rules. Depleted buckets leave the sampler.
- Each candidate has a neutral ID, SMILES, and one parent/edit explanation. It does
  not expose other neighbors, total degree, branch size, source IDs, citations,
  patent numbering, full assay prose, full-pool size, or unobserved assay values.
- A menu stays fixed until a valid selection. There is no refresh, search, or
  pagination action. Observing again or sending an invalid ID cannot browse more
  candidates for free. Unselected compounds may be offered again on later rounds.
- Each valid selection reveals exactly one archived experimental result. Reward
  is improvement in best exact pActivity. Bounds and their strictness are retained
  in pActivity coordinates; they are never converted into point labels. Raw Ki/
  IC50 inequality symbols are not copied onto pActivity, which would invert their
  meaning.
- Invalid IDs, malformed messages, off-menu compounds, and already measured
  compounds receive the same error. Three total invalid requests stop the run and
  are recorded as a protocol failure, not successful completion.
- If fewer than eight legal compounds remain, show the available compounds. Do
  not pad with fabricated compounds or invented measurements. Short menus are
  logged privately. Empty frontiers end the episode. Keep early-ended runs in
  reporting; do not silently discard trajectories that encounter small frontiers.

This reduces explicit branch-size cues, but does **not** eliminate selection bias.
The presence of a substitution, candidate recurrence, short menus, inferred
structural clusters, and graph-derived starting compounds can remain informative.
Repeated sampling across rounds can still reveal density. Neither the graph nor
the menus reconstruct documented historical decision order.

## Components

- `menu.py`: sampler, strict public observation, action validation, replay and metrics.
- `prepare.py`: freeze the selected existing panel and verify saved evidence.
- `run.py`: stdin/stdout controller, durable checkpoints and private logs.
- `smoke.py`: random-policy integration check across six actual environments.
- `tests/test_menu.py`: leakage, balancing, censoring, replay and wire-protocol tests.

`panel-v3.private.json` contains PIM1, CDK9, P2X3, GSK SYK, JAK1 and Moonshot.
Its preparation resolves current evidence for the four BindingDB entries and
records the diagnosed resolver-code hash update in this manifest only. It does
not edit or refresh the main catalog. The two original pilot environments are
matched to their existing qualified source audit. This is admission of existing
evidence, not a new original-source or drawing audit. Source qualifications remain
in the private manifest, including unresolved stereochemical annotations.

## Run

From the project root, create a new manifest after intentional code changes:

```sh
PYTHONDONTWRITEBYTECODE=1 pilot/.venv/bin/python -B harness/prepare.py \
  --output harness/panel-next.private.json
```

Start the controller with the existing frozen manifest:

```sh
PYTHONDONTWRITEBYTECODE=1 pilot/.venv/bin/python -B harness/run.py \
  --manifest harness/panel-v3.private.json --environment pim1 \
  --run-dir harness/runs/pim1-demo --seed 0 --budget 20 --menu-size 8
```

The first stdout line is `{"observation": {...}}`. Send a single JSON object on
stdin, substituting an ID from that observation:

```json
{"action":"C_..."}
```

The response contains the action, reward, and next observation. A client should
retain the conversation, or explicitly manage a fixed memory protocol shared
across compared models. Observations always include all acquired structures and
the measurements allowed by the condition. IDs are stable within the episode,
keyed independently of source IDs and assay values. The private key is stored
only in the controller checkpoint for replay.

Use `--no-feedback` for the control that reveals only the initial measurement.
Subsequent acquired structures remain visible, but their measurements, rewards,
and best-potency summaries are withheld. Sampling never consults assay values,
so identical action histories have identical menus in both conditions. Different
policy choices can produce different subsequent menus; this is an adaptive task.

To resume an EOF/interrupted run, use the same manifest and run directory with
`--resume`. Saved episode configuration takes precedence over other episode
flags on resume. Environment and code hashes must still match. The controller
replays the saved legal actions to reconstruct precisely the same current menu.

Private files in each run directory:

- `run.json`, `state.private.json`: configuration, frozen manifest hash and replay state.
- `messages.jsonl`: exact incoming/outgoing policy messages, including invalid requests.
- `menus.private.json`: menu-generation witnesses and shortage flags.
- `evaluation.private.json`: realized acquisition curve, improvement and pool-relative
  regret. Pool optima are reference ceilings, **not** proven attainable under the
  sampled-menu protocol. Early termination is not extrapolated to a full budget.

## Model connection and isolation

### Keep new SDK experiments out of desktop history

Use a separate durable Codex home and SQLite index for each new benchmark or
offline audit. The official Python SDK inherits these environment settings:

```sh
pilot/.venv/bin/python harness/isolated_codex.py \
  --state-dir .benchmark-codex-state/EXPERIMENT_NAME --exclude-instructions -- \
  pilot/.venv/bin/python harness/YOUR_NEW_BENCHMARK.py
```

Use the same absolute state directory for every process and resume of that
experiment. It stores persistent threads and their index separately from the
desktop, while symlinking the existing authentication and user configuration.
The `--exclude-instructions` mode omits global AGENTS files. Combine it with
`project_doc_max_bytes=0`, an empty working directory, and a strict offline wire
audit that rejects unexpected instruction messages. The mode is pinned in the
state marker and cannot be changed when reusing that state. The launcher's
legacy default still inherits global instructions for existing experiments.
It never copies credentials. Keep this private directory
out of source control and shared artifact bundles. Only run benchmark commands
through the wrapper, not login/logout or config-editing commands. The launcher
rejects a user-configured `sqlite_home`, which could redirect the private index.
Managed configuration can also override SQLite placement: verify the rollout
path and database location in the offline audit before making model calls.

Existing frozen experiments retain their original storage and source. Do not
change their home during recovery: their saved thread IDs belong to that home.
Persistent threads are required when testing disk resume or retaining raw
rollouts; ephemeral threads would remove that recovery evidence.

### Complete measured-neighbor protocol

`full_frontier.py` enumerates every unmeasured graph neighbor of the initial
compound or any assayed compound. Unchosen candidates persist; merely showing
a candidate does not unlock its neighbors. `clean_frontier_protocol.py` supplies
the complete current candidate list, full measurement ledger, all prior brief
rationales, and reference compounds without `source`, `background_activity`,
or `context_limitation`. Prior candidate-list snapshots and hidden reasoning
are not replayed. This is a new protocol, not a rewrite of sampled-menu results.

Prepare and audit without making model-inference calls:

```sh
pilot/.venv/bin/python harness/clean_frontier_protocol.py
pilot/.venv/bin/python harness/isolated_codex.py \
  --state-dir .benchmark-codex-state/clean-frontier-20261113 \
  --exclude-instructions -- \
  pilot/.venv/bin/python harness/clean_frontier_preflight.py
```

Reference: [independent Codex batch jobs](https://learn.chatgpt.com/docs/environments/network-file-systems#run-independent-batch-jobs).

### Historical CLI transport

`benchmark.py --policy codex` uses the installed Codex CLI and its existing
ChatGPT sign-in. It requests `gpt-5.6-luna` with medium reasoning effort. Every
selection starts an ephemeral CLI invocation in a fresh temporary directory,
with the full public controller transcript and prior action JSON. No private
environment, graph, source identifiers, or evaluation metrics are included.
Hidden model reasoning is not replayed. Codex's global compute instructions are
still injected by this CLI version; the captured audit request records this
wrapper context. The model sees SMILES, while the human UI additionally depicts
those same public structures.

The default Codex model catalog enables tools even when some feature flags are
off. `codex-runtime/model-catalog.json` preserves the requested Luna model ID and
model defaults while changing only tool registration: direct mode, disabled
shell, no patch tool, no tool search, and disabled multi-agent support. The
per-invocation settings disable web, MCP/apps/plugins, skills, image tools,
memories, and other integrations. The user's installed configuration and
credentials are not modified.

`audit_codex.py` captures a real serialized CLI request at a local mock provider
that requires no authentication and performs no inference. Both ordinary and
nested tool lists must be empty. The CLI binary, configuration and model catalog
are hashed. A live capability probe separately returned an empty tool list and
no tool calls. Each production JSONL transcript is retained and rejected if it
contains any tool event, unknown event, fallback warning, or incomplete answer.
The local audit establishes client-side tool registration, not visibility into
OpenAI's server internals. Merely asking a tool-enabled agent not to use tools
would not provide this boundary.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  pilot/.venv/bin/python -B harness/benchmark.py --policy codex \
  --output harness/runs/luna-new --seeds 0 --max-requests 120
```

The pilot uses six environments, 20 queries and up to eight candidates. The CLI
uses the normal Codex sign-in, not an API key. CLI events record usage and thread
IDs but do not return a server model snapshot: reports distinguish the requested
model from unavailable returned-model telemetry. The CLI route has a 120-second
request timeout and no configured output-token cap. The Responses API route
(`--policy openai`) uses `tools: []`, `tool_choice: "none"`, `store: false`, an
output-token cap and strict JSON-schema actions, and requires `OPENAI_API_KEY`.
These routes have different wrapper prompts and are distinct benchmark conditions.

`--policy random` uses the same controller. All clients validate current-menu IDs
and save request/response artifacts before delivering an action. `--resume`
requires unchanged settings and client hashes. An unresolved request is retained
and stops the run instead of being silently retried. Random comparison runs are
plumbing/baseline evidence, not sufficient to establish model quality or saturation.

## Verification

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  pilot/.venv/bin/python -B -m unittest discover -s harness/tests -v

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  pilot/.venv/bin/python -B harness/smoke.py \
  --manifest harness/panel-v3.private.json --output harness/runs/smoke-new
```

The smoke policy chooses randomly using only the public observation. Its scores
are plumbing checks, not an estimate of model quality or benchmark saturation.
Before RL training, reserve source/series groups for evaluation, freeze the menu
rule, and compare equal-budget policies through this same interface. Changing
menu size or batching defines a separate benchmark condition.

## Step through as a human

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  pilot/.venv/bin/python -B harness/human_server.py \
  --environment pim1 --run-dir harness/runs/my-human-episode --port 8780
```

Open the printed localhost URL. Compare the public candidate structures, click
**Measure candidate**, and review the newly revealed result. The browser uses
the **unmodified `run.py` subprocess**, forwarding the same action JSON and
receiving exactly the same response messages as an LLM client. The bridge does
not import the pool or implement a second episode, sampler, reward, or evaluator.

The **Exact model JSON** button opens the actual controller response and a menu
of previous public observations. Molecular drawings are generated only from
SMILES already exposed by the controller. The ordinary display rounds numbers
to three decimals; full precision is retained in JSON and measurement tooltips.
There are no web routes for private files, hidden structures, or scoring metrics.

Refreshing the browser preserves the existing episode and menu. Duplicate or
stale browser submissions do not spend a second query. Progress is checkpointed
by the same CLI controller. To restart a stopped server on an existing episode,
use the same command and run directory with `--resume`.

Click **Reset episode** to save the current run and start a new trial with the
same starting point, menu-sampling seed and query budget. The initial candidate
structures are therefore the same; IDs are fresh. Previous files are retained in
their run directories. A private pointer lets `--resume` on the original run
directory restore the latest reset episode. Reset is a human exploration control,
not an action an evaluated model may use within a budgeted episode.

Choose another panel environment with `--environment` (`pim1`, `cdk9`, `p2x3`,
`syk`, `jak1`, or `moonshot`) and a new run directory. The server also accepts the
CLI's seed, budget, menu size, and no-feedback settings. Changing these settings
creates a separate experimental condition, not a free redraw within an episode.

## Assay and drug-program context

The six-environment v3 manifest adds reviewed `task.context` to the same public
observation used by both humans and models. It describes the intended drug
program, assay readout and conditions, the scored endpoint, and what the endpoint
does not measure. The UI presents the goal and assay above the compound menu.
SYK's missing therapeutic indication and detailed protocol are explicitly marked
as undocumented; generic target biology is not substituted for campaign evidence.

`task_contexts.private.json` separates the public wording from source URLs, local
evidence and checksums. Only its `public` fields enter observations. The context
file and local evidence are pinned by the manifest. No lead identities, achieved
potencies, source identifiers, or campaign sizes appear in the public context.
These descriptions still add scientific context that may help source recognition;
they are not a guarantee against memorization.

The sampler remains `balanced-menu-v1`; `context_schema: assay-context-v1` versions
the added observation fields without changing the RNG or menus. Context is saved
and checked on resume. New benchmark runs should use the v3 manifest from their
first observation. Earlier runs retain their original logs and frozen manifest;
the pre-context code is archived in `archive/balanced-menu-v1-before-context`.
The current human demonstration was explicitly migrated with an immutable backup
and a migration receipt; its mixed-context history is not a benchmark run.

## Automatic context coverage

`context.py` deterministically builds context from source metadata, with no new
LLM or network calls. It reuses the six previously source-checked descriptions
only when the environment hash matches a reviewed binding. For other entries it
screens source method sentences, retains safe assay labels and structured
conditions, and generates the objective from the endpoint and actual reward.
Missing therapeutic indications and protocols are explicitly identified.
No activity table, graph statistics, or compound ranking is used to generate text.
The text filter removes common identifiers, outcome language and instructions;
it is a heuristic, not a proof that every recognition cue is absent.

`context-catalog-v1.private.json` covers the 2,884 catalogued environments plus
JAK1 and Moonshot: 2,886 contexts across 81 catalog source pools and two pilot
sources. There are 2,738 method-excerpt contexts, 142 label-only contexts and six
reused source-checked contexts. These counts describe context coverage, not
independent campaigns or benchmark admission.

The catalog marks 86 entries as passing its existing sequential screen; adding
the pilots gives 88 candidates. Preparing the larger screened manifest stopped
because a measurement-precision approval file's checksum changed after the
catalog was frozen. That evidence was not waived or overwritten. The six-entry
`panel-v3.private.json` passed current evidence checks and is the benchmark panel.
Uncatalogued environment files are excluded, and graph construction remains paused.

The human demonstration was migrated to v3 with a backup and exact verification
that the non-context observation, selected compounds, IDs and menu were unchanged.
Its mixed-context history remains unsuitable as a model benchmark run.

## Live results webpage

Run the read-only dashboard alongside the human harness:

```sh
PYTHONDONTWRITEBYTECODE=1 pilot/.venv/bin/python -B harness/results_server.py --port 8781
```

Open http://127.0.0.1:8781/. The page refreshes every three seconds and reads the
existing benchmark files. It shows progress, measured pActivity curves, matched
random controls and raw JSON for the summary, selected metrics, current model
observation and settings. Table gains compare the same query count. The chart
shows the completed random trajectory alongside the model's available trajectory.
Use `--run-dir` and `--baseline-dir` to inspect another saved run. This is an
operator results page, separate from the model/human selection interface. It
exposes no routes for arbitrary files and has no write or benchmark-control actions.

The **Transcripts** link opens a selection-by-selection viewer for model and
matched random runs. Choose an environment and selection to see the preceding
controller message, the model reply, and the resulting assay feedback. Candidate
menus, selected SMILES and complete messages expand in place. The artifact
viewer exposes the saved policy request (including its public history), response
and Codex events. **Download full JSONL** returns the original controller log
byte-for-byte. Only configured episode identifiers and bounded step indices are
accepted; these endpoints never accept filesystem paths.

The original pilot replies contain action JSON, not written explanations.
Reasoning token counts are usage metadata. The policy request file is not a full
Codex wire capture: the CLI adds its configured instruction wrapper. The interface
preserves this distinction and does not reconstruct missing reasoning text.

### Decision explanations as a separate condition

The Run selector preserves the original `luna-codex-context-v3` run and adds
`luna-explanations-v1`. The latter requests four brief fields with each selection:
chemical hypothesis, evidence from prior observations, an alternative considered,
and uncertainty. These are model-reported justifications, not a verified account
of internal computation. Both the response and any returned Codex reasoning
summary are saved **before** the controller receives the action and reveals the
next assay result. The controller still accepts only `{"action":"C_..."}`.
Explanations and summaries are not replayed to subsequent calls; the same public
observation/action history is replayed. This prompt change defines a separate
experimental condition, not an annotation retroactively added to the old run.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  pilot/.venv/bin/python -B harness/benchmark.py --policy codex \
  --response-mode decision_record --reasoning-summary auto --workers 3 \
  --output harness/runs/luna-explanations-v1 --seeds 0 --max-requests 120
```

The command above describes the existing run; use a fresh output directory for a
new experiment. Workers run independent environments concurrently. A shared lock
reserves requests within the total request limit. Each episode remains sequential,
and an error retains its artifacts without automatic retries. Other independent
episodes finish and are retained. `--explanations-run-dir` selects the second
dashboard run; its default is the directory above.

### Graph and traversal replay

The **Graph** section displays each existing measured network. Query 0 is the free
starting compound; subsequent node numbers are acquisition order. Play or scrub
the query slider to reveal acquired compounds, the current menu, and compounds
offered earlier. Click a node or an acquired-compound number to inspect its
structure and available measurement, then **View this decision** to jump to the
matching transcript. The policy selector also shows the matched random run.

- Gray lines: original stored chemical edges, with no new graph construction.
- Solid green arrows: the acquired candidate's parent link as shown in its menu.
  This sampler witness is not an independently selected parent or evidence of the
  model's thought process.
- Dashed orange arrows: chronological selection order. They may connect compounds
  that do not share a chemical edge because a new candidate can come from any
  previously acquired parent.
- **Offered so far**: only compounds and parent links previously shown in menus,
  plus the starting compound. **Full network**: the entire stored graph.

The graph endpoints are confined to the operator results server. Full topology
and unseen structures never enter the policy input or human selection harness.
Node inspection shows measurements only when they have been revealed by the
selected query. Layout positions are computed from edges, not potency, and
spatial distance has no chemical interpretation. These are simulated selection
trajectories, not recovered historical campaign chronology.

`graph_view.py` prepares deterministic NetworkX layouts and maps public episode
SMILES onto the frozen graph. Layouts are cached by environment SHA-256 under
`graph-layouts-v1/`; source hashes are checked before initial preparation. To
prepare the six current layout files again without changing any graph:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  pilot/.venv/bin/python -B harness/graph_view.py
```

`graph-verification.json` records validation of all 240 selections in the original
model and matched-random trajectories: node/structure mapping, parent edges,
chronological predecessors, revealed-only measurements, and SVG depiction checks.
