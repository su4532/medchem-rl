# Theoretical optimal elite-recovery curves

Perfect-information evaluator oracles know the full graph and activity labels.
They obey the original one-hop or staged exact 1–3-hop action rules and each
fixed allowance floor(percent*N/100), including the supplied starting assay.
The reported curves are equally weighted means over the same 20 target pools.
The exact elite definition and numerical tolerance match the frozen benchmark.

A legal acquisition sequence selects a connected set containing the start in
the graph of legal endpoints. For one-hop that is the original graph. For
multi-hop, two vertices are adjacent exactly when their original shortest-path
distance is 1, 2 or 3; intervening compounds are not assayed. Conversely, any
rooted connected set has a legal acquisition order. Thus maximizing selected
elite vertices with a node-budget constraint is an exact formulation.

For 189 cases, a legal witness meets a rigorous upper bound derived from the
assay count, reachable elite count and minimum travel to the first elite. The
other 11 cases use a rooted single-commodity-flow mixed-integer formulation,
with matching integer primal and dual objective bounds. Every selected set is
converted to actions and replayed in the original frozen environment, finishing
the original no-STOP task. All 200 cases are certified and replayed. Every one
of the 4,000 observed benchmark outcomes is checked below its matching oracle.

The solver also passed four unit tests, including 240 comparisons against
exhaustive enumeration of small graphs. Cases cover disconnected graphs,
connector costs, the charged starting assay and unassayed multihop intermediates.

Results: oracle-results.json and REPORT.txt. Per-case solutions, bounds and full
valid acquisition traces: cases/. Plot: elite_recall_with_optimal.png and .svg.
The graph-free assay-only ceiling is saved separately in the JSON/report and is
not used as the plotted graph-constrained optimum. Original benchmark artifacts
and prompts are unchanged. No model calls were made.

From medchem-rl:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../pilot/.venv/bin/python -m unittest discover -s output/recovery-oracle-20261205 -p 'test_*.py' -v
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../pilot/.venv/bin/python output/recovery-oracle-20261205/run_analysis.py
    ../pilot/.venv/bin/python output/recovery-oracle-20261205/plot_with_oracles.py
