Canonical environment-to-protein-sequence registry

Use this registry for new sequence-containing prompts. Preserve frozen runs;
copy the resolved sequence context and registry receipt into a new run's private
artifacts before freezing its prompts. Do not read a changing registry on every
model turn. No credentials, hidden potency labels or elite labels are needed.

Files
  environments.jsonl: catalog IDs plus exact-SHA256 frozen environment versions
  assignments.json: source-pool target/organism, chain candidates and decisions
  sequences.json / sequences.fasta: deduplicated sequences keyed by full SHA256
  overrides.json: reviewed construct mappings and explicit user choices
  review_queue.json: unresolved/unreviewed assignments, current panel first
  REVIEW.txt: current panel review status and retained source conflicts
  evidence/: raw authoritative sequence records and their checksums
  summary.json: current coverage and status counts
  build-log.txt: historical initial-build output; not the current coverage summary
  validation.json: saved panel validation and accepted mapping receipts
  history/: preserved earlier registries and resolver source

"Canonical" refers to the project's maintained mapping. It does not mean that
canonical full-length wild-type UniProt is always the correct assay construct.
Keep organism, chain identities, stoichiometry, boundaries, mutations, isoforms
and tags explicit. Multiple recorded chains must not become "pick the first".

Coverage currently includes 42,063 catalog environment IDs and exact file-hash
bindings for the current 110-view benchmark panel. Catalog-only bindings use
source-pool metadata and remain unpinned. They cannot be exported by resolve.
The source metadata for catalog graph variants is read from one representative
per source pool; frozen input versions are independently hash-checked.

Recorded target-chain sequences are imported as candidates, not certified assay
constructs. The loader rejects unreviewed candidates, absent/changed input
hashes and sequence checksum mismatches. Approved mappings distinguish verified
reference reconstruction from an explicit user decision under uncertainty.
Do not silently substitute a wild-type sequence when a fragment/mutant is needed.

P2X3: the assay description cites GenBank Y07683.1, whose translated protein
CAA68947.1 is 397 aa with P126. BindingDB instead records the current UniProt
P56373 sequence (version 2), also 397 aa, with R126. All other residues match.
UniProt explicitly annotates this sequence conflict. On December 5, 2026 the
user chose the assay-cited P126 sequence for the overfit run, while retaining
the conflict for later review. This is not a claim of sequencing the assay vial.

TYK2: recorded human 580-1182 / C936A / C1142A sequence exactly matches the
specified reconstruction of UniProt P29597. Unspecified tags are excluded.

December 6, 2026 reviewed choices
  ADAMTS7 pool bindingdb_patents_45a9dcbd2d39a1ff is excluded from future
  sequence-enabled runs; the registry retains its historical bindings.
  The reviewed Cathepsin D pool validation_4OBZ-2S4_d1c95b590a60 and eIF4E
  pool bindingdb_patents_b3d4788c46a5ee6a are also excluded by user request.
  These exclusions cover the reviewed source pools and their graph variants;
  they do not exclude distinct, separately documented assays for the same target.
  Both CDK9/Cyclin T1 entries retain both full-length human protein portions,
  with the different Millipore and Carna fusion configurations annotated.
  IRAK4 uses the user-selected full 460-aa human reference, with unresolved
  assay boundaries retained as a qualification. IDH1 R132H uses patent
  SEQ ID 2 including GPG (417 aa). KIT V654A uses residues 544-976 (433 aa).
  PRMT5/MEP50 uses the user-selected supplier reconstruction, residues 2-637
  and 2-342, with historical lot/version uncertainty and 4:4 stoichiometry.
  PIM1 uses the user-selected 313-aa human reference, with the unspecified
  bacterial fusion construct retained as a qualification.
  Fusion tag/linker sequences are not invented or silently appended.
  User-selected references remain distinct from verified assay constructs.
  The pre-review registry is preserved in history/20261206-before-user-review.tar.gz.

  User-approved scenario exception: bindingdb_patents_4d72dfe160f98214 uses
  the p38alpha-dependent MK2 activation assay scenario instead of sequences.
  resolve returns context_mode=scenario_only, an empty chains list, and the
  explicit assay_scenario text. Put that scenario in the stable prompt prefix.
  Do not substitute a single binding protein or export the historical
  MAPK1/MAPK14 candidate chains. This exception does not relax sequence
  requirements for other environments. Historical inputs remain unchanged.

Commands from the repository root (standard-library Python only):
  python3 -m unittest discover -s protein_sequences -p test_registry.py -v
  python3 protein_sequences/registry.py build --workspace /path/to/medchem-llm
  python3 protein_sequences/registry.py resolve ENVIRONMENT_ID --sha256 INPUT_SHA

build is deterministic except for explicit timestamps already stored in reviewed
decisions; it imports local source metadata and makes no model/network calls.
For a reviewed decision, retain the candidate(s), source URLs/accession versions,
sequence evidence/checksums, decision and who made it in overrides.json, then
rebuild. Never rewrite a previously frozen run's copied sequence or receipts.

Using a clone
  resolve and the unit tests read only this checked-in registry and need no
  assay workspace, credentials, model calls or third-party Python packages.
  Rebuilding requires the original assay workspace (or an equivalent restored
  layout), including all three inputs below relative to --workspace:
    bindingdb_campaigns/environments/
    bindingdb_campaigns/data/curated.sqlite
    medchem-rl-aditya/rl_rtg_sweep_20261204/panel/manifest.json
  The panel directory must also contain the environment files named by that
  manifest. The builder verifies their hashes before binding sequences.
  A clone of medchem-rl alone does not supply that sibling-workspace layout.

GitHub follow-up issues
  Verify the 97 remaining protein constructs in the current benchmark panel
    https://github.com/su4532/medchem-rl/issues/1
  Follow up the P2X3 P126/R126 sequence-source conflict
    https://github.com/su4532/medchem-rl/issues/2
  Review catalog sequence gaps and pin additional environment versions
    https://github.com/su4532/medchem-rl/issues/3
