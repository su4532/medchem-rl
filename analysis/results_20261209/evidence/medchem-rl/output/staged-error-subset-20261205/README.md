# Staged rollout subsets after policy errors

This retrospective analysis preserves all original benchmark results and plots.
It covers the same completed staged Inkling (800), Astra low (400), and Luna low
(400) rollouts without new model calls.

Two definitions are reported and plotted:

- full_budget: the rollout ended by exhausting its assay budget. Corrected
  invalid actions are allowed; early protocol/output-limit endings are excluded.
- zero_invalid_actions: full-budget completion with no invalid model actions,
  including actions later corrected successfully.

In the staged interface every new assay requires one valid branch and one valid
endpoint-selection call. Thus a full-budget rollout has exactly
2*(measurements-1) valid calls, with the supplied start already measured. The
excess of committed calls above that count is its invalid-action count. This
identity was checked against raw saved transitions in 50 sampled episode traces
across models, budgets, and corrected/uncorrected strata. Three unit tests cover
unequal repeat counts, shared targets, missing values, and filter definitions.
Successfully recovered provider interruptions are excluded from this policy-error
count because they do not add committed action turns.

For each budget and filter, retain only targets with at least one qualifying
rollout in each of the three models. Compute repeat means within each retained
target, then weight those targets equally. The oracle is averaged over exactly
that same target cohort. Repeat identifiers are not paired across models, whose
provider samples are independent and whose original repeat counts differ.

The shared target counts are 20/18/16/11/3 for full_budget and 20/14/12/6/1 for
zero_invalid_actions. Luna retains 71/61/45/25/7 full-budget rollouts and
63/44/22/9/3 strict zero-invalid rollouts at 5/10/20/30/50% assay budgets.
At 50%, the three strict Luna rollouts are all for Metallo-beta-lactamase type 2.

These are conditional survivor analyses with budget-dependent target support.
They do not measure what error-terminated trajectories would have recovered if
allowed to continue. Raw rollout-weighted means and each model's own unshared
coverage are saved as diagnostics; the plot uses equal target weighting on
shared support throughout. Original one-hop results remain unchanged.

Artifacts: staged_error_subsets.png and .svg, REPORT.txt, subset-results.json.
The JSON retains every original episode's filter decision and source hash,
per-target repeat counts, elite counts, starting/final recall and signed changes.
