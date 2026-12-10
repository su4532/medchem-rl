# Error bars for the staged subset comparison

The points, target cohorts and filtering definitions match the previous staged
subset comparison. Bars are 95% percentile bootstrap intervals across retained
target means, with 50,000 resamples at each budget/filter. Each target receives
equal weight. The retained rollout mean within each target is held fixed, so
these bars describe across-target mean uncertainty rather than within-target
rollout variability. They remain conditional on the selected survivors.

Target IDs are aligned across all model curves and the oracle. The same target
resampling indices are used for every curve at a given budget/filter. Seeds,
NumPy version, target means, confidence limits and bootstrap standard errors
are recorded in interval-results.json. Oracle centers remain exact optima for
the retained cohort; their bars reflect changes in target mix, not solver error.

With just one retained target, no across-target interval can be estimated.
Those four curve points have null interval limits rather than zero-width bars,
and are marked with a dagger on the figure. Small horizontal offsets separate
model markers/error bars without changing their nominal assay-budget groups.

Four unit tests check constant data, singleton handling, shared resampling,
reproducibility, simple two-target limits and input alignment. Means and cohort
membership are checked against the original subset analysis. No model calls
were made and all original benchmark/subset artifacts remain unchanged.

Artifacts: staged_error_subsets_with_error_bars.png and .svg;
interval-results.json contains the numerical intervals.
