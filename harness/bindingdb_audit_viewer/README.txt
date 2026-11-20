BindingDB extraction audit viewer
================================

Start from /Users/linair23/Desktop/projects/medchem-llm:

  pilot/.venv/bin/python harness/bindingdb_audit_viewer.py --port 8774

Open http://127.0.0.1:8774/ (defaults to WDR5 compound 8).
The service binds only to this computer. Stop its foreground process with Ctrl-C.
The initially launched background process ID and log are in
output/bindingdb-audit-viewer-20261114/server.pid and server.log.

Use the benchmark/patent selector for all 100 frozen environments. Search by
patent alias, BDBM identifier, Reactant_set_id, target, or physical archive row.
Filters distinguish records in the selected graph, source-structure/value/target
changes, multiple patent aliases, and records outside the graph. There are 60
records per page; j/k and the record arrows move within that page.

The two cards show original BindingDB SMILES and our saved associated SMILES,
their molecular drawings, compound IDs, aliases, target, endpoint, relation,
value and unit. A graph-level aggregate is separate from the selected source
measurement. Click a structure to enlarge it. Expand stored-source and raw-TSV
sections to inspect the original values.

Read patent opens a searchable cached patent description and publisher-hosted
chemical drawings. The original patent and BindingDB links open their websites.
Publisher images require internet access; record data and structure drawings
are local. Patent search navigates exact text occurrences; it does not prove
that an example number names the associated chemical drawing.

Looks right / Needs review and review notes are stored in this browser's local
storage. Export reviews downloads all such reviews. Download record JSON saves
one record, its associations, provenance, and local review. Reviews do not edit
the dataset. They belong to the browser origin (host and port); export them
before clearing browser storage or moving to a different browser.

Scientific boundaries
---------------------
Source: October 2026 BindingDB patent TSV archive, 92,290 rows from the 100
benchmark patents. Graphs: harness/memory-benchmark-20261112/manifest.private.json;
every graph hash is verified on startup. Source-pool records come from the
curated SQLite snapshot, opened read-only. Benchmark target adjudications are
shown alongside original labels rather than overwriting the source.

Joins use the exact BindingDB Reactant_set_id saved in each source record.
Identical compounds in different assays remain separate. Outside graph does
not mean incorrect or uncurated. No nearest-structure or alias-based match is
presented as a saved association.

Numbered patent aliases are often absent from saved extraction records. The
viewer says so and labels its own parsing of BindingDB Ligand Name separately.
It preserves multiple aliases and never guesses a unique patent example.

Structure equivalence uses canonical isomeric SMILES with stereo, charge and
isotopes retained. It does not independently verify the patent drawing, resolve
tautomers, or adjudicate source mistakes. Source value comparisons preserve
relations and units; graph aggregation is displayed separately. Target change
flags compare labels and are not an automatic biological-identity adjudication.

The viewer writes only its own cache under
output/bindingdb-audit-viewer-20261114/. It exposes evaluator-owned data for
human auditing and must not be included in model benchmark observations.
It makes no model calls and does not change frozen benchmarks or source data.

Validation
----------
With the viewer running:

  pilot/.venv/bin/python harness/bindingdb_audit_viewer/verify.py

This verifies all graph-source joins and hashes, compares WDR5's raw fields
against a previous independent archive extraction, checks cross-assay false
joins, aliases, aggregation, corrected targets, stereo/bound/unit distinctions,
SVGs, patent sanitization, and restricted routes. Results are saved in
output/bindingdb-audit-viewer-20261114/validation.json.

The source archive and immutable source cache have a SHA-256 receipt. Cache
reuse checks archive size/mtime and manifest hash. Delete only the viewer's
data cache to force re-extraction if the source archive is intentionally replaced.
