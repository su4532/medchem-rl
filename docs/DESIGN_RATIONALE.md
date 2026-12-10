# Why the environment and evaluation look this way

These are concise project decision summaries and research hypotheses, grounded
in the implemented contracts and saved experiments. They distinguish what we
intend to test from what existing checks establish.

## What we want the agent to learn

The basic question is whether a policy can use chemical structure and acquired
measurements to choose informative, useful experiments under a small budget.
The graph fixes the candidate universe and makes legal exploration/replay
auditable. It approximates a bounded analog campaign: the agent chooses which
existing analog to test. It does not synthesize a new molecule or reproduce a
full medicinal chemistry program's changing chemistry, assay costs, turnaround
times, uncertainty, synthesis failures or team decisions.

The newer multiproperty task adds allocation between discovering potent
compounds and profiling already potency-measured compounds. That is the
intended scientific judgment: which candidate merits a secondary assay and
when to spend the next measurement on potency instead.

## Why separate potency and endpoint acquisition

An archived dataset has secondary values only where historical researchers
chose to measure and publish them. Showing those values or their availability
for the whole graph can reveal information about the historical testing policy
before the agent has done any work. The two-mode contract first requires a
potency measurement, then offers supported secondary assays for that compound.
Only a purchased assay result enters the observation.

The current implementation uses a selection of legal, supported assays. A
malformed, repeated or unsupported request is rejected without spending assay
budget; an eligible assay with an unfavorable result spends budget normally.
This keeps missing archival data from becoming a fabricated chemical failure.
The useful scientific decision is assay allocation. Whether requesting an
unavailable assay should carry a separate operational cost is a different,
currently unimplemented experiment.

This is a partial control on disclosure. A supported-endpoint menu still reveals
historical availability after potency measurement. Publication bias, source
recognition/pretraining contamination, and the association between availability
and compound quality remain possible channels. Do not claim the design removes
all leakage or reproduces a prospective campaign.

## What would count as evidence against leakage

Lower success rates alone are insufficient: a changed task, budget, candidate
set or objective can reduce success without fixing a disclosure bug. Compare
conditions with the same environment, starting compound, legal chemistry,
budget accounting, model/effort and matched rollout seeds; vary the information
channel being tested and score them with the same evaluator.

Implemented paired-world tests change unpurchased outcomes while checking that
the public observation and legal actions remain invariant until purchase. A
deliberately leaky control must fail that check, and buying the altered result
must change the observation. Independent replay checks acquired outcomes and
budgets. The [saved ten-environment validation](https://github.com/su4532/medchem-rl/blob/archive/pre-presentation-main-20261210/output/multienv-v1-20261130/validation.json)
records those checks and legal oracle recoveries for its six certifiable cases.
These checks establish the tested disclosure behavior, not absence of every
statistical or model-memory cue.

Further model experiments could compare the current gated menu with a full
availability menu and an explicitly oracle-informed upper bound, under matched
budgets. An availability-only baseline can test how predictive the historical
mask is. Carefully labeled label-permutation or synthetic-mask controls can
test shortcut use, but they change the chemistry/data-generating relationship;
they are diagnostics, not factual new assay measurements. These are proposed
controls, not completed studies in this update.

## Why joint top-decile success and explicit directions

For this prototype the requested joint criterion is the intersection of the
best primary decile and the best decile for each declared secondary objective,
with boundary ties included. A secondary decile uses its own recorded numeric
population for the exact endpoint/condition. This gives a reproducible relative
benchmark without inventing clinical thresholds, but sparse endpoints can make
the reference set small and coarse. This is recorded-data joint recall, not
full-population or clinical candidate quality.

Directions belong to the endpoint definition. Greater solubility is desirable
for the declared solubility objective; lower MDR1-MDCK efflux ratio is the
declared IRAK4 objective. A larger hERG IC50 or toxicity CC50 can be desirable
because it takes more compound to cause the unwanted effect. Off-target
inhibition and dual-target inhibition have different intended directions.
Never infer desirability from a column being called "toxicity" or from a
globally applied "larger is better" rule.

Censored values remain intervals. Membership is certified only when it holds
for every value consistent with the bounds. Possible membership is reported
separately; compatible bounds are intersected and conflicting measurements are
quarantined instead of averaged. See [multienv's exact ranking definition](https://github.com/su4532/medchem-rl/blob/archive/pre-presentation-main-20261210/multienv/README.md).

The frozen ten-environment panel contains six nonempty certified intersections,
three censoring-unresolved cases and one empty possible intersection among
recorded secondary data. The latter four have null joint recall/reward and must
not become zero-scored policy failures. Missing measurements elsewhere can
still hide joint qualifiers. Keeping these cases documents feasibility and
coverage rather than selecting the panel on favorable model results.

## Why the model gets a goal and budget but no hidden optimum

The separate-cap rollout prompts state the joint objective, ranking/censoring
rules, endpoint directions and assay caps, with remaining allowances updated
at each decision. For the 50% IRAK4 condition this is 43 potency measurements
including the supplied start and 43 secondary measurements; both use the full
87-compound pool as denominator. Allowances cannot be transferred.

The numerical cutoffs, unmeasured measurements, optimum, membership labels and
live success status are evaluator-owned in those saved prompts. Disclosing the
greatest potency or a cutoff derived from the full hidden pool gives additional
information about that pool. A separately versioned condition could provide
prospectively chosen target-product thresholds when that is the scientific
question. It should identify their origin and compare against matched controls;
it must not silently rewrite these recorded prompts.

## Why short rationales, exact actions and raw wire evidence

Each decision starts a fresh model call with the full purchased measurement
ledger and one short prospective rationale per prior accepted decision. The
rationale is accumulated history, not one rolling summary. Earlier detailed
responses, private reasoning and old candidate menus do not become later-turn
memory. The actual original requests/responses remain research evidence.

Potency exploration commits to a measured branch and exact shortest-path
distance before all unmeasured candidates in that shell are shown. Displaying
a candidate does not unlock its neighbors; only measurement does. This prevents
candidate-display side effects from expanding the search. There is no arbitrary
eight-candidate cap in the current action protocol.

Wire audits inspect actual supplied messages and tools, rather than assuming a
prompt template arrived intact. Independent replay checks executed actions and
outcomes rather than trusting model explanations. The viewer separates exact
forwarded request JSON, SDK-side request, returned tool arguments, final provider
response and SSE stream; a joined task string alone is not the full model input.

## Why we keep metrics and frozen conditions separate

Potency elite recall is the primary potency benchmark metric: distinct recovered
exact-valued elites divided by every exact-valued elite in the full pool. A
single hit cannot distinguish recovering one of many elites from recovering
most of them. Historical any-elite/pass@8 conditions and shaped RL rewards stay
labeled with their original objectives.

Multienv has a separate joint criterion. The generic engine uses a shared 5%
allowance and continues after a joint hit; the 10% pilots use separate caps;
the requested 50% IRAK4 condition stops automatically at its first certified
joint recovery or exhausted acquisition. Those choices are versioned protocols,
not interchangeable results or global defaults. The two IRAK4 runs each missed
their one joint qualifier; that observation alone neither validates nor refutes
the leakage hypothesis.

Training/evaluation on the same environment and start can demonstrate learning
or memorization in that setting. Fresh seeds on that same environment do not
establish new-target or scaffold generalization. A broader claim needs a held-out
split with the corresponding provenance and matched evaluation design.
