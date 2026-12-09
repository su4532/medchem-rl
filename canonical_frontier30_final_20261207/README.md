# Canonical environment set

The December 7 final roster contains **121 environments** and **117 prepared
inputs** for the sequence-enabled benchmark. Three eIF4E views and one
Cathepsin D view remain in the historical roster, but are excluded from that
run. Their graphs are included; the loader refuses to create episodes for them.

The complete dataset is in
[`output/canonical-frontier30-final-20261207`](../output/canonical-frontier30-final-20261207).
A normal clone includes every graph; no release download, external data folder,
model account, or installation beyond Python 3.10+ is needed to inspect it.

## Read and verify offline

From the repository root:

```sh
python3 -m canonical_frontier30_final_20261207.bundle --validate
python3 -m canonical_frontier30_final_20261207.bundle --list
python3 -m unittest canonical_frontier30_final_20261207.test_bundle -v
```

```python
from canonical_frontier30_final_20261207.bundle import Bundle

bundle = Bundle()
environment_id = bundle.prepared_ids[0]
row, graph = bundle.load_environment(environment_id)
episode = bundle.episode(environment_id)
observation = episode.observation()
```

`row`, `graph`, the bundle index, and `episode.score()` are evaluator-owned.
Only the observation and the frozen protocol's instructions belong in model
inputs. The raw dataset must remain outside an evaluated agent's filesystem.
The loader does not start a model, resume a run, or submit compute.

## Data identity and provenance

- `manifest.private.json` and `plan.private.json` retain the original bytes.
- `inputs/` contains all 117 original rows and the 11 final context receipts.
- `pools/` contains all 121 graphs. Originally uncompressed JSON is wrapped in
  deterministic gzip; already compressed graphs keep their exact bytes.
  `bundle.private.json` records both stored-file hashes and the original graph
  hashes, as well as repository-relative locations.
- `provenance/original-sequence-receipts/` contains the earlier sequence receipts
  for all 117 prepared inputs. These document lineage; later corrections in
  the final rows/context receipts supersede the earlier assignments.
- The index also records the fixed public-context and amino-acid-sequence
  checksums. Assay-only inputs retain their approved descriptions without a
  fabricated protein sequence.

The frozen rows retain historical absolute paths as provenance. The portable
loader resolves graph locations through the bundle index and returns the
unchanged row plus the loaded graph. Do not open `row["path"]` directly on a new
machine. Packaging changes neither starts, ID mappings, target/assay contexts,
potencies, elite labels, nor budgets.

## Protocol and source snapshot

The allowance is `floor(0.30 * compound_count)`, including the supplied starting
measurement. Each action measures one unmeasured neighbor of any measured
compound. The primary score is elite recall: distinct measured exact-valued
elites divided by all exact-valued elites in the entire environment. Elites are
within `log10(3)` of the best exact pActivity, with the frozen numeric tolerance.
See [canonical decisions](../docs/CANONICAL_BENCHMARK_CHANGES.md) for exclusions
and assay corrections.

The unchanged environment/protocol/transport files for the original four arms
are under
[`output/canonical-frontier30-prompt-preview-20261207-v2/source`](../output/canonical-frontier30-prompt-preview-20261207-v2/source).
The final runner and its preparation ancestors are included as source history.
Their original launchers depend on the original workspace layout, frozen
audit/resume state, and provider environments; they are not portable launch
commands. Use `bundle.py` for a fresh offline checkout. This package does not
include live continuation state, model traces, credentials, or results and
does not migrate any running experiment.
