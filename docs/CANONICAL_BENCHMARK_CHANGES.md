# Canonical benchmark decisions and changes

**December 7, 2026.** The current roster has **121 canonical environments** and **117 prepared inputs** after the four prior sequence exclusions. All assay-context holds have been resolved by correction or exclusion. The original benchmark is paused.

The [complete canonical environment package](../canonical_frontier30_final_20261207/README.md)
includes all 121 graphs, the 117 frozen inputs, provenance, checksums, and an
offline loader that works from a fresh checkout.

## Roster and exclusions

| Decision | Count | Reason |
|---|---:|---|
| Original canonical roster | 139 | Use the environments underlying the paper's gap95 figures. The best exact activity must be resolved and more than threefold better than the pool's 95th-percentile activity, accounting for bounds. |
| Deduplicate nine documented overlap groups | 126 | Keep the environment with the most assayed compounds in each group. Thirteen views were dropped. The two mutant IDH1 views share the same published assay table, and the 73-compound view contains all 70 compounds from the smaller one. |
| Remove the PRC2 activity assay and the PDE10A structural-validation set | 124 | Both potency assays lack enough information to choose the assayed protein sequences. |
| Apply the four existing sequence-context exclusions | 120 | Three eIF4E views and one Cathepsin D view are excluded from the sequence-enabled run by prior decision. The 124-environment inventory includes these four historical canonical views. |
| Remove the GluA1–γ8 fusion assay | 119 | The assay uses a fused receptor and auxiliary subunit, with exact cloned sequences unverified. This removes one 181-compound environment from the canonical inventory. [Patent method](https://patents.google.com/patent/US11312712B2/en#description) |
| Remove the influenza PA endonuclease assay | 118 | The 72-compound view was deposited as PB2. The PA method lists possible strains without identifying which supplied these measurements. [Patent method](https://patents.google.com/patent/US11312727B1/en#description) |
| Remove the 249-compound GSK3β assay | 117 | The supplier calls the construct H350L, and the human reference has leucine at residue 350. The exact assay sequence is unresolved. [Supplier](https://www.sigmaaldrich.com/US/en/product/mm/14306m) · [Reference](https://rest.uniprot.org/uniprotkb/P49841.fasta) |

- **PRC2 complex activity, 210 compounds.** The assay used a five-subunit complex. The deposited record supplies sequences for EZH2, EED and SUZ12. The patent also names RbAp48 and a component called AEBP. The exact AEBP identity and protein forms are unresolved. [Assay method](https://patents.google.com/patent/US9580437B2/en#description)
- **PDE10A structural-validation set, 123 compounds.** The linked structure describes a human crystal construct. The potency method mentions a commercial PDE10 enzyme or tissue homogenate and lacks an assay-level species, isoform and reagent assignment. The supplier offers multiple forms. Three other PDE10A environments remain in the roster. [Crystal structure](https://www.rcsb.org/structure/4PHW) · [Supplier catalog](https://bpsbioscience.com/research-areas/phosphodiesterase/enzymes)
- **Largest representatives.** The table shows the size of the selected environment in each overlap group. The TASK-1 selection uses the 182-compound version in place of the 176-compound view from the familiar panel. The GSK3β overlap pair concerns a different assay from the mutant GSK3β potency correction below.

| Overlap group | Compounds kept in the representative | Sizes of omitted views |
|---|---:|---|
| DYRK1A kinase | 275 | 273, 272, 270 |
| GSK3β inhibition | 152 | 142 |
| Mutant IDH1 | 73 | 70 |
| PRMT5 with MEP50 | 181 | 179 |
| TASK-1 potassium channel | 182 | 176 |
| Toll-like receptor 7 | 901 | 900 |
| Toll-like receptor 8 | 638 | 623, 598 |
| Toll-like receptor 9, larger series | 902 | 901 |
| Toll-like receptor 9, smaller series | 662 | 646, 615 |

## Applied assay and potency changes

| Assay | Change and verification |
|---|---|
| Familiar human FLAP binding | Corrected the FEN1 label in the prepared prompt to human 5-lipoxygenase-activating protein (FLAP, encoded by ALOX5AP). Used the reviewed 161-residue human reference and labeled the exact tagged clone as unverified. [Patent assay](https://patents.google.com/patent/US9745328B2/en#description) |
| Mutant IDH1 LC-MS activity | Kept the 73-compound environment. Stored the six published repeat-measurement ranges as intervals for exact-only scoring. Removed the conflicting 86 nM reading and retained the published 163 nM reading. The starting compound and elite set are preserved. [Patent method and potency table](https://patents.google.com/patent/US10112931B2/en#description) |
| Mutant GSK3β inhibition | Retained the patent-matched companion readings for 25 conflicting records. Removed 11 compounds whose named examples have no reported value in either grant. The connected graph has 249 compounds, four elites, and a 74-assay allowance at 30%. The starting compound is preserved and the gap95 ratio is 4.87-fold. [Original method and table](https://patents.google.com/patent/US11718603B2/en#description) · [Related grant](https://patents.google.com/patent/US11773082B2/en#description) |
| Cardiac and neuronal sodium-channel flux | Removed one misassigned measurement per environment. The verified values for the affected compound are 18,628 nM for the cardiac channel and 8,062 nM for the neuronal channel. Both environments retain their starting compounds and elite sets. [Flux assay and original table](https://patents.google.com/patent/US10815229B1/en#description) |

## Protein and assay context decisions

Use the assayed construct when the source establishes it. A source-recorded sequence is allowed when the protein and organism agree, with the exact construct marked unverified. Source conflicts require review. Keep sequence provenance and checksums in the evaluator's records and place the approved assay and protein context in the fixed prompt prefix.

| Assay | Context used |
|---|---|
| Mutant IDH1 | The 417-residue cleaved human R132H construct, including the patent's three-residue cloning scar. |
| Cathepsin S | The 218-residue challenge construct with the mature-domain C25S mutation. This is distinct from the excluded Cathepsin D source. |
| TYK2 | The human protein segment from residues 580–1182 with C936A and C1142A, as reconstructed from the recorded reference. |
| KIT | The human segment from residues 544–976 with V654A. The documented GST tag is described separately from the supplied protein sequence. |
| Two CDK9/Cyclin T1 assays | Both human protein chains are supplied. The Millipore and Carna preparations retain their respective tag descriptions. |
| PRMT5/MEP50 | The approved supplier-based reconstruction includes both human chains and identifies the uncertainty about the historical supplier version. |
| Direct biochemical IRAK4 assay | The approved full-length human reference is labeled as such. The exact historical reagent boundaries are unverified. |
| PIM1 | The approved full-length human reference is qualified as a reference for a bacterial fusion construct with unspecified boundaries. |
| p38α and MK2 | The approved prompt describes the coupled functional assay and downstream readout without supplying a protein sequence. The assay does not assign a direct binding target. [Coupled assay and separate p38 control](https://patents.google.com/patent/US20250051309A1/en#TABLE-US-00020) |

The preceding 120-input revision used 109 labeled source-recorded sequences, nine verified or specifically selected constructs or references, one corrected human FLAP reference, and one sequence-free p38α–MK2 assay description. The assay QC revision below supersedes affected prompts and preserves per-input provenance and sequence checksums in private receipts.

## Prompt and execution decisions

- The original execution plan used Astra low, Astra high, Luna low and free-tier Inkling 2 Mini. Use three seeds and finish all environments for a seed before advancing.
- On December 8, Qwen3.6-35B-A3B was added as a separate arm using the Allen School course proxy. It uses the same 117 corrected environments and three seeds, with the 15 familiar environments first in each seed. The arm uses the Inkling JSON message layout, native Qwen reasoning, a 16,384-token completion cap, and four concurrent rollouts.
- The December 8 seed 1 follow-up starts fresh reruns for the six Inkling and three Qwen rollouts that had hit the output limit when selected. The requested cap increases from 16,384 to 32,768 tokens, subject to the model context limit. The original scores and termination records are retained. Luna low's 27 protocol failures remain in the results with an explicit label. The repeated random baseline uses 1,000 independent uniform-frontier trials in each of the 117 frozen environments.
- The Inkling 2 Mini Toll-like receptor 7 assay reached the free tier's 65,536-token context limit in the main seed 2 run and in its seed 1 higher-cap rerun. Both rollouts record an input-context-limit termination and compute partial elite recall from the committed assays. The seed 2 termination clears the seed gate for seed 3.
- The December 8 Claude Opus 5.5 pilot used the 15 familiar seed 1 environments at the same 30% allowance. It used the official Claude Agent SDK on the first-party Claude subscription, with medium effort, a 16,384-token response cap, and tools disabled. The wire audit checked the benchmark records and SDK-supplied context. Opus 5.5 refused all 15 inputs at the first assay decision with a biology safeguard flag. The initial automatic Opus 5 fallback response was excluded and the allowed model was then pinned to Opus 5.5. All refusals have private evidence and no elite recall score.
- The separate Claude Opus 5 pilot uses high effort on the same 15 familiar environments, with the same seed 1 inputs and assay allowance, and the same Claude Agent SDK and response cap. Provider refusals are recorded as such. The pilot uses only Opus 5.
- The December 9 Opus 5 High follow-up repeats the 15-environment pilot from the original starts. The Claude prompt explicitly requires exactly three unique JSON keys and gives examples of fields to omit. Correction feedback identifies missing, extra, and repeated keys. The action validator and the two-correction allowance remain the same.
- The December 9 Sonnet 5.5 High pilot uses the revised Claude prompt and the same 15 seed 1 environments, assay allowance, response cap, and correction rules. The Claude Agent SDK is pinned to Sonnet 5.5 for this pilot.
- The December 9 required-keys pilots repeat those 15 environments for Opus 5 High and Sonnet 5.5 High with the same prompts. After parsing valid JSON, the evaluator retains only `action`, `compound_id`, and `rationale`, then checks the same action and rationale rules. It preserves original replies and logs ignored keys. Malformed JSON, duplicate keys, missing fields, invalid rationales, and illegal compounds still fail validation. Strict and required-keys pilots retain separate results.
- The Opus 5 Low pilot repeats the same 15 environments with the revised Claude prompt and required-keys evaluator. It keeps the 30% assay allowance and 16,384-token completion cap and records low effort as a separate condition.
- Codex and Inkling advance independently after the first Inkling sampling interruption and its retry. Each provider finishes its familiar phase and then its remaining environments before starting its next seed. The three Codex arms share one phase gate. The continuation uses the existing run inputs and committed assay decisions.
- The Inkling continuation uses a six-minute sampling timeout in place of the original 30-minute timeout. The 78 returned samples in the first wave took up to four minutes and 35 seconds from request to response. The continuation preserves the original run inputs, saved decisions, and seed schedule. Outstanding timed-out requests remain subject to the resume gate.
- After the six-minute retry batch was cancelled, the resumed Inkling worker changed six minutes to a progress alert and delegated sampling waits and transient retries to Tinker's SDK. One exact held request must return before the other cancelled attempts are released for recovery. The resumed run uses four concurrent rollouts and the same free model, prompts, sampling parameters, seeds, and scoring.
- The original launch scheduled the 20 familiar environments first within each seed. Fifteen of those views are members of the revised canonical run roster. Inference on the revised roster is a separate run decision.
- Allow `floor(0.30 × compound count)` assays including the supplied starting measurement. Show the total allowance and remaining measurements. Omit a separate assay-budget percentage field.
- Use the full one-hop frontier of unmeasured neighbors of any measured compound. Displaying a compound leaves its neighbors locked. Each valid decision assays one compound.
- Use JSON observation records for assay context, acquired measurements and the current decision state. Replay the saved prospective rationale for each completed decision. The audited Codex requests place the current-state JSON in a developer message, while Inkling sends it as a user message. The fixed instructions and assay context precede the growing history.
- Score distinct measured elite compounds divided by all exact elites in the environment. The elite cutoff is within threefold of the best exact activity. Bounds and repeat ranges are outside the exact elite set. Keep source provenance, unmeasured labels, inherited project instructions and evaluator metadata outside the agent observations.

## December 7 assay and sequence QC

The assay QC revision replaced 13 staged prompt contexts and removed the AMPA receptor fusion environment. The follow-up approved two cellular inputs and removed the PA endonuclease and 249-compound GSK3β environments. The revised roster retains all 15 familiar environments. Retained inputs use the existing potency values, structures, and starting compounds.

| Assay | Prompt or roster change |
|---|---|
| Second human FLAP binding assay | Replaced FEN1 with human FLAP. Described the tagged membrane-reagent binding assay and used the same 161-residue reference as the familiar FLAP environment. The exact tag junction and clone sequence are unverified. [Assay](https://patents.google.com/patent/US9732093B2/en#description) |
| Human prolyl oligopeptidase | Replaced mitochondrial presequence protease with recombinant human PREP from the named 4308-SE reagent. Supplied human PREP Leu2–Pro710 and recorded the documented N-terminal Met and His6 separately. [Assay](https://patents.google.com/patent/US20230312550A1/en#p-1887) · [Datasheet](https://resources.rndsystems.com/pdfs/datasheets/4308-se.pdf) |
| Hepatitis C entry | Corrected the endpoint to inhibition of genotype 1b pseudoparticle entry and removed the mismatched genotype 1a polyprotein sequence. All 239 deposited values map to the genotype 1b column. One compound entry with two example aliases remains documented as a lineage caveat. [Assay and table](https://patents.google.com/patent/US9693997B2/en#description) |
| Human monocyte TNF-α response | Labeled IRAK4 as the program target, with the human IRAK4 reference, and described the measured endpoint as reduced TNF-α release. The direct biochemical IRAK4 result is a separate column. [Assay and table](https://patents.google.com/patent/US10336762B2/en#description) |
| Wnt signaling | Retained the SW480 SP5-luciferase pathway reporter. The prompt uses the reporter description without assigning a target protein or sequence. [Assay](https://patents.google.com/patent/US10669240B2/en#description) |
| Three sodium-channel flux assays | Described coexpression of NaV1.1 or NaV1.5 with β1 and supplied both human reference chains. Exact cloned sequences remain unverified. [Two flux assays](https://patents.google.com/patent/US10815229B1/en#description) · [Additional flux assay](https://patents.google.com/patent/US11174268B2/en#description) |
| CDK9–Cyclin T1 | Supplied both human protein chains from the Carna 04-110 reagent. The prompt describes the tags separately. [Assay](https://patents.google.com/patent/US9073922B2/en#description) · [Supplier catalog](https://www.carnabio.com/output/pdf/news_203_pdf1_en.pdf#page=13) |
| AMPA receptor fusion | Removed the GluA1–γ8 environment because its exact cloned sequences remain unverified. [Assay](https://patents.google.com/patent/US11312712B2/en#description) |
| RSV plaque reduction | Approved as an assay-only cellular input. The corrected source gives RSV A2 plaque reduction. All 93 measurements match the source table. Eight deposited example names omit identifying suffixes, which remain a lineage caveat. [Corrected source](https://patents.google.com/patent/US20230270751A1/en#h-0132) |
| Influenza cytopathic effect | Approved as an assay-only cellular input. The prompt uses the cellular protection EC50. The source reports a separate biochemical endonuclease result. [Test Example 6](https://patents.google.com/patent/US10202379B2/en#description) |
| Influenza PA endonuclease | Removed the 72-compound environment. The deposited target names PB2, while the source describes PA and leaves the reagent strain unresolved. [PA inhibition method](https://patents.google.com/patent/US11312727B1/en#description) |
| GSK3β H350L | Removed the 249-compound environment because the supplier mutation numbering could not be mapped to the verified sequence. The reviewed potency corrections remain in the preceding experiment revision. [Patent assay](https://patents.google.com/patent/US11718603B2/en#description) · [Supplier](https://www.sigmaaldrich.com/US/en/product/mm/14306m) |

## Recorded source issues

| Assay or dataset | Finding and next resolution |
|---|---|
| PRMT5 assay condition | The selected 181-compound PRMT5 view omits MTA from its short label. The checked measurements match its MTA-supplemented assay. [Assay](https://patents.google.com/patent/US11492351B2/en#description) |
| p38α and MK2 catalog entry | The source annotation lists ERK2 as the partner. The measured column is the p38α–MK2 assay. The prepared prompt already uses that assay description. [Assay table](https://patents.google.com/patent/US20250051309A1/en#TABLE-US-00020) |
| Orexin | The familiar OX2 binding dataset merges measurements from distinct stereochemical or isotopic forms across six compound entries, all outside the current starts and elite group. The OX1 calcium dataset pools 10- and 120-minute measurements. Both OX2 calcium environments use the intended column. The earlier receptor-column reversal is documented in a patent outside the roster. [OX2 binding table](https://patents.google.com/patent/US9611277B2/en#description) · [OX1 calcium table](https://patents.google.com/patent/US9242970B2/en#description) · [OX2 calcium table](https://patents.google.com/patent/US9732075B2/en#description) · [Earlier reversal](https://patents.google.com/patent/US9586962B2/en#description) |

## Validation and run status

The four corrected potency inputs retained gap95 eligibility and passed an offline action through the existing benchmark environment. The roster and all 120 prepared input references were checked by hash. The original run was paused during seed 1 after nine completed rollouts, three each for Astra low, Astra high and Luna low. Eleven requests had been sent at pause time, eight for Luna low and three for Inkling. Treat those results and requests as evidence from the original inputs.

<details>
<summary>Exact roster references</summary>

The internal manifest has SHA-256 `a2a14ec205521dfde77af30611e989a457dc3ddf11657e647315c03a2d0b0108`.

| Roster choice | Exact environment identifier |
|---|---|
| Kept representative | `bindingdb_patents_370b07345ce3937e__98e495200f83` |
| Omitted overlapping environment | `bindingdb_patents_1f478f191dd6df5f__1b7febc66680` |
| Omitted overlapping environment | `bindingdb_patents_490e81e530b2dc42__4592c5a1bd72` |
| Omitted overlapping environment | `bindingdb_patents_1f5ed2867a4cd812__2ad86e890ca7` |
| Kept representative | `bindingdb_patents_14874d412d1c2b69__24b2fc78b96a` |
| Omitted overlapping environment | `bindingdb_patents_54d3b0d66615e7e5__c5df3a76b3c1` |
| Kept representative | `bindingdb_patents_0b3b90c0db5d18aa__57ee0ec76797` |
| Omitted overlapping environment | `bindingdb_patents_5c3d72700040ea9d__673a11e9b23c` |
| Kept representative | `bindingdb_patents_495c736f1aa39a25__d3affc07c7e6` |
| Omitted overlapping environment | `bindingdb_patents_2bc79d45da7518bb__d2bb128534a5` |
| Kept representative | `bindingdb_patents_660837729591dcbd__b575393ab92e` |
| Omitted overlapping environment | `bindingdb_patents_04a9bdb907adee2f__1dde38949ad3` |
| Kept representative | `bindingdb_patents_502f8e78654efc4d__5b804b2dcf9c` |
| Omitted overlapping environment | `bindingdb_patents_1e866b21e0d84112__ee3bd7f40da5` |
| Kept representative | `bindingdb_patents_2d94a70cec9e2abd__0f655717c59f` |
| Omitted overlapping environment | `bindingdb_patents_5d6d5d51ff2f39f0__812b73425466` |
| Omitted overlapping environment | `bindingdb_patents_fc6d2e14e8df6f96__ef411e440976` |
| Kept representative | `bindingdb_patents_99fa3e1f84962929__128e68e5b911` |
| Omitted overlapping environment | `bindingdb_patents_9388c97b0ef68ebf__2a68beb2213c` |
| Omitted overlapping environment | `bindingdb_patents_21fcb543841e5b2e__db5ec7259474` |
| Kept representative | `bindingdb_patents_5193ad7a851c5a33__5ee7629f5b6a` |
| Omitted overlapping environment | `bindingdb_patents_81a5a17683547ceb__fc1f8f2c88ae` |
| Removed PRC2 complex activity | `bindingdb_patents_5d9c30b6db5ba0f6__a0b1666a2684` |
| Removed PDE10A structural-validation set | `validation_4PHW-2W1_9d5a3444e5bb__d8772c0abeb4` |
| Prior sequence exclusion | `bindingdb_patents_b3d4788c46a5ee6a__6cb378350f3d` |
| Prior sequence exclusion | `bindingdb_patents_b3d4788c46a5ee6a__b5c5afa60593` |
| Prior sequence exclusion | `bindingdb_patents_b3d4788c46a5ee6a__d706f6a65a43` |
| Prior sequence exclusion | `validation_4OBZ-2S4_d1c95b590a60__9d887055cbb7` |

</details>
