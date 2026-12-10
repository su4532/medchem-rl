# Saved-sentence multiturn and elite-gap environments

Decision record, updated November 30, 2026 with elite recall as the primary
metric. Earlier decisions were reconciled from the November 22 GAP95 panel
and the November 26 benchmark and RL pilot definitions in the working project.
These decisions define separately versioned experiments; existing frozen runs
retain their original prompts, rewards, source hashes, and resume state.

## 1. Carry measured state and one sentence per decision

Every branch or compound-selection stage starts a fresh model call. Its input
contains the task and assay context, the complete measurement ledger, the prior
accepted decisions with one short prospective rationale each, and the current
stage's legal actions and remaining budget.

"One saved sentence" means **one sentence per decision**, accumulated across the
episode. It does not mean one rolling sentence replacing the whole history.
An assay normally has two decisions: a branch/distance choice and an endpoint
choice. Preserve both rationales and their action IDs. Record the endpoint
rationale before revealing its assay result.

The ledger preserves measured compound IDs, structures, exact values or bounds,
and measurement order. Prior detailed reasoning, full assistant responses, and
old candidate lists are excluded from subsequent stages. For the selection
stage, also supply the newly committed branch/distance and its rationale.
Brief rejected-action feedback may be supplied while correcting the same stage;
discard it once a valid decision is accepted.

The November 26 RL pilot specifies a single-line rationale of at most **40 words
and 400 characters**, with one sentence and semicolons allowed. The earlier
GAP95/elite8 benchmark permits brief rationales up to **60 words and 600
characters**; its validator does not enforce one-sentence punctuation. Keep
that distinction in experiment metadata instead of claiming historical runs
used the stricter contract.

For Codex inference, use the official `openai-codex` SDK, with a fresh persistent
thread per stage/attempt, isolated durable state, and inherited AGENTS/project
instructions excluded. A persistent record enables disk resume; it does not
authorize replaying earlier reasoning into the next stage. Audit actual wire
messages and retain exact requests, responses, rejected attempts, receipts,
decisions, and transitions privately. See [the isolation instructions](AGENTS.md).

For open-weight RL, keep each turn's original tokens and masks privately for
gradient computation. Score generated tokens under that turn's original input
and separate attention sequence; mask copied ledger/rationale/prompt tokens.
Retaining evidence for training does not make it model-visible episode memory.

## 2. Commit a measured branch, then select an exact-distance endpoint

1. Choose a previously measured compound and an exact shortest-path distance of
   **1, 2, or 3 graph edits**, or STOP. Offer only branch/distance pairs with an
   unmeasured endpoint. Endpoint choices remain hidden until this commitment.
2. Show **every unmeasured endpoint** at exactly the committed distance in the
   fixed structural graph. Select one to assay, with no eight-candidate cap.
3. Charge one measurement, reveal that endpoint's archived assay result, append
   it to the ledger, and start a fresh branch-stage call.

Intermediate path nodes are neither measured nor added to the ledger. Merely
displaying a compound never makes it an eligible branch. A newly assayed
endpoint becomes an eligible branch. Graph distance counts graph edits, which
need not equal the number of distinct R sites changed. This is a separate action
protocol from the historical one-hop full-frontier and sampled-menu conditions.
The existing [exact-jump controller](https://github.com/su4532/medchem-rl/blob/archive/pre-presentation-main-20261210/harness/exact_jump_protocol.py) implements
the two-stage graph action mechanics.

## 3. Require a certified best-versus-P95 potency gap greater than 3×

Screen each eligible assay/scaffold environment separately. Let `N` be its full
compound count and `p = -log10(concentration in mol/L)`; higher `p` is stronger.
The percentile population includes **all compounds**, including censored rows.

- Let `b` be the largest exact pActivity; require an exact value to exist.
- For each compound, use its exact pActivity if available; otherwise use its
  pActivity upper bound. An absent upper bound contributes positive infinity.
- Sort those `N` values ascending and take the empirical nearest-rank P95:
  `u95 = sorted_values[ceil(0.95*N) - 1]`.
- Require `b >= max(sorted_values)` so no censored compound can be stronger than
  the best exact value under the recorded bounds.
- Require **`b - u95 > log10(3)`**, approximately `0.4771212547` pActivity units.
  Equivalently, the conservative fold separation must be strictly greater than
  3. Exactly 3× does not qualify. Current preparation uses a `1e-10` numerical
  tolerance: `max_upper <= b + 1e-10` and `b - u95 > log10(3) + 1e-10`.

This is an environment-level separation criterion, not a best-versus-start gap
or a percentile pooled across an entire patent. For example, a best potency of
50 nM with a conservative P95 equivalent to 200 nM has 4× separation and passes
if the optimum is resolved; a P95 equivalent to 150 nM is exactly 3× and fails.
Censoring remains interval evidence, never a point-value imputation.

Freeze selection before seeing model outcomes, deduplicate by provenance group,
and record data hashes, starts, seeds, bounds, and inclusion reasons privately.
The November 22 panel selected 100 gap-qualified environments from distinct
groups, then 20 controls from other groups without applying the gap filter
(selection seed `20261122`). Its 10-gap-plus-2-control pilot used seed `20261123`.
A control may pass the gap rule by chance; label the strata by selection policy.

## 4. Use a weak start and a 5% measurement budget

Choose the start from exact measurements strictly below **100 µM** (`p > 4`).
Within that eligible population, take the weakest decile by ascending pActivity,
including ties at rank `ceil(eligible_count/10)`, then use the existing seeded
selection. [Start preparation](https://github.com/su4532/medchem-rl/blob/archive/pre-presentation-main-20261210/harness/decile_start_prepare.py) defines the
deterministic ranking. Match starts, IDs, graphs, and budgets across conditions
and repeats. Compounds outside the starting eligibility rule remain assayable.

The total distinct-measurement budget is `floor(N/20)`, **including the supplied
starting measurement**. New assays therefore have budget `floor(N/20) - 1`.
For `N = 100`, this is the free start plus four new assays. Require enough budget
for the intended experiment; do not silently round up or exclude the start.

The November 26 five-target RL pilot additionally requires `N >= 80`, an elite
reachable within budget, and distinct target labels and provenance groups. It
selects by increasing `N`, then environment ID, without model outcomes. Those
are pilot-specific restrictions, not part of the general P95 gap definition.

## 5. Use elite recall as the primary benchmark metric

Douglas clarified on November 30 that **% elite recovery** means the fraction
of **all elite compounds recovered**, computed separately for each rollout:

`elite_recall_percent = 100 * |M intersect E| / |E|`

Here `M` is the set of distinct measured compounds, including the supplied
starting measurement, and `E` is the elite set over the full environment pool.
An elite is an **exact-valued compound** with
`p >= b - log10(3)` (inclusive, with `1e-10` numerical tolerance). In concentration
units, it is within 3× of the best exact compound. Censored measurements do not
establish exact elite membership. Count each elite once; displaying an unmeasured
candidate does not recover it. The denominator remains the full pool's elite
set, regardless of which candidates have been displayed or reached.

Lead comparisons with elite recall at the stated assay budget; retain
per-environment elite and recovered counts and state the aggregation rule.
Pass@8, any-elite rollout hit rate, potency gain, and assay use are secondary.
For example, recovering 2 of 10 elites scores 20% elite recall even though that
rollout has already succeeded under the older binary objective. Existing
`elite_recovery_rate` fields that average binary success are not elite recall.

New benchmark prompts should ask for as many distinct elites as possible within
the fixed allowance. Keep the optimum, elite membership, gap statistics, and
live recovery score evaluator-private; reveal assay values only through valid
actions, with no automatic stop at the first elite. This metric decision does
not rewrite frozen prompts or training rewards. Derive retrospective recall
from saved ledgers in separately labeled reports, preserving original results.

The following rewards and binary success definition describe historical runs:
binary success means observing at least one elite.

| Experiment | Terminal reward | Rationale constraint |
| --- | --- | --- |
| November 22 GAP95 and November 26 elite8 benchmark | `I(success) - additional_assays/N` | Brief prospective rationale, at most 60 words / 600 characters |
| November 26 open-weight RL pilot | `I(success)`; no assay penalty or extra potency bonus | One sentence, at most 40 words / 400 characters |

STOP spends no assay. Invalid actions leave state and budget unchanged; allow
the initial attempt plus at most two corrections. Record a later protocol
failure separately even if an earlier measurement already achieved recovery.
Infrastructure interruptions remain incomplete evaluations, rather than
silently becoming reward zero. Resume from saved evidence without resampling
completed decisions or charging an assay twice.

For the November 26 elite8 benchmark, use eight fresh rollouts per condition on
each of the ten preselected gap targets. Report pass@8 as the fraction of targets
with at least one successful rollout among eight, alongside per-rollout recovery.
Publish a final pass@8 only after all required rollouts complete. Repeats of a
target are clustered observations, not additional distinct targets.

## 6. Include protein sequence in future contexts

Douglas requested on December 5, 2026 that new medicinal chemistry training,
evaluation and benchmark contexts include the target protein's amino-acid
sequence by default. The sequence accompanies the existing target identity and
assay description; its inclusion is no longer only an optional ablation.

Match the actual assayed organism, construct boundaries, chain and mutations.
For example, the panel's TYK2 `[580-1182,C936A,C1142A]` record must not silently
receive a full-length wild-type sequence. Report unresolved mappings instead
of treating a guessed canonical sequence as verified. Retain sequence source,
construct mapping and checksum in private provenance; keep the constant sequence
and target context in a stable prompt prefix to support caching.

This applies prospectively. Preserve all frozen model inputs, source snapshots,
results and resume states. Add sequences in a new protocol/condition version;
older prepared templates also need a separately versioned sequence-aware follow-up
before being used for a new run under this default.

## Implementation status and source of these decisions

The December 1 workspace update imports the integrated GAP95 runner and RL
implementations, the two-mode multienv environment and rollout harnesses, and
the saved viewer and multienv evidence. Larger historical evidence is available
in the private workspace snapshot release. This decision record preserves the
historical protocol definitions and does not relabel frozen runs. The following working-project
artifacts were inspected to reconcile the record:

| Working-project artifact | What it establishes | In this Git snapshot? |
| --- | --- | --- |
| `harness/exact_jump_protocol.py` | Branch/shell actions and brief-rationale validation | Yes |
| `harness/decile_start_prepare.py` | Weak-decile start eligibility and selection | Yes |
| `harness/gap95_prepare.py` | Conservative P95 filter and group-disjoint panel | Yes |
| `harness/gap95_protocol.py`, `harness/gap95_run.py`, `harness/gap95_sdk.py` | Recovery objective, measured/rationale history, fresh-stage SDK calls | Yes |
| `harness/elite8-20261126/PROTOCOL.txt` | Eight-rollout benchmark contract | Release bundle |
| `rl_elite/README.txt`, `rl_elite/environment.py`, `rl_elite/prepare.py` | Stricter saved-sentence contract, binary RL reward, five-target selection | Yes |

Validate each implementation and its restored inputs before launching a new
experiment. Required checks include conservative censoring
and exact-3× boundaries, independent graph/action and budget replay, legal oracle
recovery, invalid/repeated actions, model-input non-leakage, fresh-call history,
and interruption/resume behavior. The [environment lessons](harness/RL_ENVIRONMENT_LESSONS.md)
remain applicable. This decision record makes no new training-performance claim.
