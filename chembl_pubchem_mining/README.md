# ChEMBL / PubChem source-linked environment mining

## Expanded screen: more than the two packaged programs

A follow-up on 13 November screened 12 further PubChem assays, bringing the total
structurally assessed to **20 PubChem assays plus one ChEMBL assay**. Of these
21 assay datasets, **13 contain a fixed-core connected component of at least 30
compounds, and 9 contain one of at least 50 compounds**. These are source-linked
assay candidates, not a count of independently established programs or finished
environments. The number of packaged drafts remains three across two programs.

New fixed-core candidates in the expanded scan:

| PubChem AID | Candidate | Largest fixed-core component |
|---|---|---:|
| 1070 | Bfl-1 antagonism | 78 |
| 488832 | SMN2 splice-variant expression enhancement | 58 |
| 602427 | NTR1 agonism | 54 |
| 504537 | Menin–MLL interaction inhibition | 49 |

NTR1 and menin–MLL have explicit links to PubChem summary assays 493055 and 2076,
respectively. All retain the depositor, assay identifier, original rows and
structures. Numeric-field inclusion can include bounds or fitted results;
measurement interpretation and identity reconciliation remain open. The other
eight additional assays had largest local-edit components below 30 compounds;
this bounded pass did not attempt fixed-core qualification on those smaller
components. Large assay size alone is therefore not a sufficient yield estimate.

See the combined shortlist and source links (`runs/2026-11-13-expanded/combined_shortlist.json`),
selection (`runs/2026-11-13-expanded/selection.json`),
download status (`runs/2026-11-13-expanded/download_status.json`), and
software versions (`runs/2026-11-13-expanded/software.json`). The expanded pass uses
the existing project virtualenv with RDKit 2026.09.1; the earlier pass used system
RDKit 2023.09.6. These are candidate counts, not a controlled version comparison.
The additional ChEMBL motilin/P-glycoprotein activity request timed out again;
those sources are not counted in the 21 assessed datasets.

## Initial bounded run

Bounded mining run: 13 November 2026. This directory is separate from the frozen
BindingDB/D3R corpus. No production catalogs, benchmark inputs, or running jobs
were changed. Everything here is local; no remote compute or model calls were used.

## Result

Three runnable **draft** environments were built from two source programs:

| Source | Compounds | Edges | Diameter | Assay |
|---|---:|---:|---:|---|
| GSK ghrelin supplement | 76 | 277 | 10 | CHEMBL2364493, human receptor EC50 |
| TASK1 component 1 | 56 | 322 | 6 | PubChem AID 652212, IC50 |
| TASK1 component 2 | 31 | 196 | 4 | PubChem AID 652212, IC50 |

All three pass the existing independent chemistry, measurement and actual-runtime
validator: **163 nodes and 795 edges**. This verifies structural reconstruction,
source-record arithmetic and replay behavior; it does not independently verify
the laboratory experiments or establish cross-database novelty. The 31-node
component is below the current catalog's default 50-node sequential screen.
Components from the same program must stay together in data splits.

- Draft manifest (`runs/2026-11-13/draft_environment_manifest.json`)
- Independent validation (`runs/2026-11-13/draft_audits/validation-summary.json`)
- Raw/archive and staged-row verification (`runs/2026-11-13/verification.json`)

## Discovery scope and yield

The PubChem search is deliberately narrow: assays with SAR, “structure activity,”
or “structure-activity” in their names, confirmatory outcome method, excluding
depositors named ChEMBL or BindingDB. All **605** search hits were retrieved and
summarized. **226** have at least 50 tested substances, **81** have at least 100,
and 11 have at least 200. These are assay/substance counts, not independent
campaigns, unique compounds, quantitative labels, or qualified environments.
Excluding those two depositors does not establish absence of mirrored experiments.

Eight selected PubChem assays were downloaded with full descriptions, protocols,
result-column definitions, original row CSVs, SID/CID identities and depositor
SMILES. Structure-only qualification produced these largest fixed-core components:

| AID | Program / endpoint | Numeric-field normalized structures | Largest fixed-core component | Diameter |
|---|---|---:|---:|---:|
| 602370 | Sfp / PPTase | 205 | 123 | 7 |
| 493206 | DYRK1A | 141 | 70 | 6 |
| 1056 | TNAP | 465 | 62 | 8 |
| 652212 | TASK1 | 94 | 56 | 6 |
| 651605 | USP1/UAF1 | 133 | 52 | 7 |
| 652211 | TASK3 selectivity | 66 | 38 | 5 |
| 2533 | Pyruvate kinase M2 activation | 123 | 35 | 5 |
| 743408 | EBI2 / GPR183 | 73 | 30 | 5 |

These counts precede measurement/duplicate-identity adjudication. Numeric-field
presence is not certification of an exact reward. In particular, NCATS “Potency”
column descriptions explicitly discuss extrapolated AC50s; those datasets need
curve-class, efficacy, QC and censoring review before reward construction. Their
numeric values were used only for presence screening, never graph construction.
TNAP and EBI2 have explicit qualifier columns, retained as bounds where appropriate.

The ChEMBL DATASET-document census retrieved **465** documents. Three explicit
supplementary-SAR deposits were followed:

| Dataset | Parent publication | Download outcome |
|---|---|---|
| CHEMBL2364335, ghrelin | CHEMBL1140573; DOI 10.1016/j.bmcl.2007.09.067; PMID 17942309 | 157 EC50 rows, all 157 exact, 76-node fixed-core component |
| CHEMBL2364262, motilin | CHEMBL1141008; DOI 10.1016/j.bmcl.2008.10.071; PMID 18980843 | Document acquired; activity calls timed out twice. Abstract reports 71 compounds; not independently recounted here. |
| CHEMBL2449286, P-glycoprotein | CHEMBL1142990; DOI 10.1021/jm060604z; PMID 17352460 | Document acquired; activity calls timed out/returned HTTP 500. Abstract reports 314 compounds; not independently recounted here. |

ChEMBL parent-document calls also failed, so publication identities were resolved
through unique PubMed journal/year/start-page searches against the bibliography
explicitly supplied by each dataset. All three parent DOI/PMID pairs have **zero
exact matches in local ingested source metadata** (2,655 DOI and 2,636 PMID keys).
This is a bounded bibliography overlap check, not proof of entirely new chemistry
or measurements. Raw responses and link evidence are retained in
chembl_publication_links.json (`runs/2026-11-13/chembl_publication_links.json`).

Ghrelin and motilin supplements select compounds active on at least four test
occasions with standard deviation at most 0.5. They therefore omit failures and
are not unbiased campaign histories. Original pEC50 values remain in raw activity
records; standardized concentrations do not add experimental precision.

## Shared-source and multi-objective links

The TASK3 assay title explicitly describes a selectivity assay on TASK1-program
compounds. Its 104 tested substances include **98 shared SIDs** with TASK1, all
with identical CIDs and depositor SMILES. **65** shared substances have numerical
IC50s in both assays; 37 and 24 belong to the two TASK1 draft components. This is
a concrete selectivity-environment candidate, with missing results retained as
missing. No categorical inactivity was converted into a numerical bound.
See the source join (`runs/2026-11-13/task1_task3_source_join.json`).

Use explicit publication/deposition relationships for provenance groups; then
partition by assay, target/construct/organism, endpoint, units and compatible
conditions. Shared target or molecular identity alone is insufficient to merge
programs or rewards. PubChem reference PMIDs frequently identify background or
methods papers, so they are not automatic same-study join keys. ChEMBL imports
other sources, including PubChem and BindingDB; see its official
[data-source documentation](https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/document-and-data-source-questions).

## Staged artifacts and reproduction

Five pools contain **875 source rows**, including **264 retained bounds**. The
four PubChem pools use explicitly mapped IC50 columns; the fifth is ghrelin.
Forty-two blank PubChem measurements are preserved in disposition files and
excluded from quantitative pools. The three drafts require exactly one exact
source result per normalized structure. Other candidates remain staged.

The scripts use the existing graph and R-group implementation without modifying
it. Fixed-core prequalification inspects up to five components of at least 30
nodes per assay, with a five-second core proposal and 15-second decomposition
budget. It is not an exhaustive search over alternative cores or smaller series.

From the project root, using Python with requests, RDKit and NetworkX:

```sh
python3 chembl_pubchem_mining/src/mine_sources.py --run chembl_pubchem_mining/runs/2026-11-13 --discover pubchem
python3 chembl_pubchem_mining/src/mine_sources.py --run chembl_pubchem_mining/runs/2026-11-13 --discover chembl
python3 chembl_pubchem_mining/src/mine_sources.py --run chembl_pubchem_mining/runs/2026-11-13 --chembl-document CHEMBL2364335
python3 chembl_pubchem_mining/src/mine_sources.py --run chembl_pubchem_mining/runs/2026-11-13 --pubchem-assay 652212
python3 chembl_pubchem_mining/src/stage_pools.py --run chembl_pubchem_mining/runs/2026-11-13
python3 chembl_pubchem_mining/src/build_drafts.py --run chembl_pubchem_mining/runs/2026-11-13
python3 bindingdb_campaigns/src/validate_environments.py --directory chembl_pubchem_mining/runs/2026-11-13/draft_environments --output chembl_pubchem_mining/runs/2026-11-13/draft_audits
```

Use additional `--pubchem-assay` values to fetch the other table entries.
`assess_candidates.py` accepts repeated `--pubchem-assay` or `--chembl-group`
arguments to regenerate graphs. API cache reuse verifies URL and SHA-256. The
retained run includes 44 response-provenance sidecars; initial exploratory files
without sidecars are not the authoritative reproducible inputs. The local Python
installation printed optional NumPy/BLAS bridge import errors during RDKit
imports, while the used graph operations and all independent validator checks
completed successfully; logs retain those messages.

## Expansion priorities

1. Finish the two interrupted supplementary datasets and the remaining explicit
   SAR depositions, including the earlier P2X7 lead and DNDi optimization releases.
2. Inventory ChEMBL publications/patents as well as DATASET documents. For broad
   coverage, use the bulk relational release to rank document × assay groups,
   preserving source flags, bounds, assay context and parent publication links.
3. Expand the PubChem SAR inventory and explicit primary/confirmatory/selectivity
   assay relationships. Counterscreens can add objectives when compound and
   protocol identity are verified; they should not inflate independent-program counts.
4. Resolve source/measurement overlap against the current corpus, audit finalist
   source quality, run the full environment validator and integrate approved
   provenance groups into the catalog. Runtime-ready drafts are not automatic
   benchmark-ready environments.
