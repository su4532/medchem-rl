Hyak code and input deployment — November 18, 2026

This updates active project code and selection catalogs, reuses the existing
BindingDB corpus, and creates fresh input-only copies of the current manifests.
No historical experiment is resumed or moved. Original Mac run configurations,
SDK state, provider receipts, responses and result directories are not included.

Current graph input:
  harness/decile-start-under100um-20261116/manifest.private.json
  100 environments, schema 1.0, weakest-decile starts below 100 uM.
  Input preparation verifies parent corpus hashes and reconstructs only starts.
  The regenerated environment bytes must match the local derived-input hashes.
  Target/assay corrections, ID keys, seeds and reference definitions are retained.

Structural input:
  runtime-data/hyak-20261118/pose-contacts
  113 provisionally retained tasks with existing predicted structures.
  Two retained tasks lack folds; held/excluded tasks are not active inputs.
  selection.json records these distinctions. Crystal-derived evaluator labels
  must remain inaccessible to agents. No new folds or model calls are made.

The existing Pocket Explorer shell sandbox requires macOS. On Linux it fails
closed. Structure preparation and trusted scoring can run on Hyak, but agent
shell rollouts require a separately validated Linux sandbox backend.

Three ChEMBL/PubChem drafts are transferred separately; they are not promoted
into the production catalog or the current 100-environment panel.

Runtime:
  .venv-hyak/bin/python
  Dependencies are pinned in deploy/hyak-20261118/requirements.txt.
  Run prepare_inputs.py and validate_runtime.py only inside Slurm.
  Run native SDK wire audits again on the Linux runtime before future inference.
  No credentials are copied. SDK calls require an existing remote sign-in and
  harness/isolated_codex.py --exclude-instructions with private durable state.
  Every new model experiment must use its own new output/configuration directory.

Older analysis scripts may refer to experiment results deliberately omitted from
this code/input transfer. Those results remain local. AWS launch scripts remain
historical recipes and are not Hyak launch instructions.

installation.json and installed-files.json record the actual deployment.
Changed existing files are retained under replaced-files/; unrelated files and
all original corpus files are preserved. preparation.json and compatibility.json
record the bounded CPU validation. No local files are deleted by this deployment.
