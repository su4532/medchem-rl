# Frontier 100 chemistry explorer

Local, read-only curator viewer for the exact 100 environment files pinned in
`harness/frontier100-20261106/manifest.private.json`. It displays all 30,341
compounds and 418,294 stored edges, with no edge sampling or graph rebuilding.

From the project directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pilot/.venv/bin/python harness/environment_viewer.py --port 8766
```

Open http://127.0.0.1:8766/. The server binds only to loopback. If it is already
running, reuse it rather than starting another instance on that port.

- Search by target, patent, environment ID, or panel ordinal; use previous/next.
- Pan/zoom the graph. Click a node or edge, or use the compound/neighbor selectors.
- Filter edges by R-group site or stereoflip. Component counts are recomputed over
  the visible edges while retaining all nodes, including newly isolated nodes.
- The inspector displays full molecules, saved R groups, every local-edit witness,
  unchanged-core fractions, and the exact stored edge evidence.
- The scaffold panel shows a representative labeled core from the saved R-group
  decomposition. The exact SMARTS query remains available, together with saved
  alignment method, search-completion status, and filtering rejection counts.
- Parent components come from the current saved pre-scaffold graph for the same
  source series, not an assumed frozen benchmark artifact. Counts include
  singletons. Open any component to inspect its local graph; expand scaffold
  views to compare derived, potentially overlapping environment scaffolds.
- The source-code tab reads actual repository source with line numbers. Current
  source excerpts are explanatory, not a new software provenance attestation.

The service validates all frozen environment hashes at startup. Only the new
`harness/environment-viewer-cache-v1` layout cache is written by the service;
source pools, graphs, audits, catalogs and benchmark results are not modified.
Activity colors and full measurements make this an operator viewer, not a policy
observation surface. Layout positions are illustrative and use topology only.

Verification:

```sh
pilot/.venv/bin/python harness/environment_viewer/verify.py
```

This compares all served nodes, edges and R-group rows to their frozen files,
checks connectedness and parent-component accounting for all 100 environments,
renders 300 representative molecule/scaffold SVGs, and exercises both a separate
multi-node parent component and a singleton. It also prepares the layout cache.
Results are saved to `verification.json`. This is viewer verification, not a new
independent chemistry or source-document audit.
