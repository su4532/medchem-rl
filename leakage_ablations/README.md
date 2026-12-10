# Leakage and ablation controls

This directory contains new, model-independent components for the LeadOptBench
leakage and ablation work. It does not modify or resume any frozen experiment.

`worlds.py` implements the evaluator-owned assay worlds for the two Figure 7
controls:

- `shuffled_world`: the agent observes a fixed permutation of complete non-start
  assay records and elite recall is evaluated in that permuted world.
- `misleading_feedback`: the agent observes that identical permutation, while
  selected compound identities are evaluated against the original elite set.

The start record, structures, graph, and public context remain unchanged. Exact
and censored fields move together as complete records. A runner must expose only
`observation_data`; `evaluation_data` remains private.

Run the offline tests from the repository root:

```text
uv --cache-dir tmp/uv-cache run python -m unittest leakage_ablations.test_worlds -v
```

The historical 120-view development panel is `rl_elite_recall_20261201/panel`
at commit `1876dd2966f00e7a08c66dac9960080a79791e31`. The 139-view paper roster
uses a 10% assay allowance, including the starting measurement. See the panel
restoration instructions below.

## Figure 4 offline preparation and scoring

Run these from the repository root with Python 3.9 or newer. Point `--panel`
at the extracted pinned panel directory containing `manifest.json`.

```text
python -m leakage_ablations.assay_recall prepare --panel PATH_TO_PANEL --seed 20261204 --output sample.private.json
python -m leakage_ablations.assay_recall score --sample-private sample.private.json --predictions predictions.json --output scores.private.json
python -m unittest leakage_ablations.test_assay_recall leakage_ablations.test_worlds -v
```

The sampler checks each archived environment hash and selects 10 records per
view by a seeded hash of view and compound IDs. Every model should use the
same sample IDs. Keep the sample, labels, and scores on the evaluator side.
The prediction file is a JSON object mapping sample IDs to numeric pActivity
values. Omit missing predictions. Non-numeric predictions are counted as
invalid. Unknown or duplicate IDs are rejected. Outputs use fresh paths.

The scorer averages absolute error within each view with a scored exact
prediction, then averages those views equally. It reports censored bound
compatibility separately, including strict inequalities, and retains row
statuses for coverage and later grouped analysis.

### Request and response pilot

The development pilot selects five views from the pinned 120-view panel by
target label. With seed 20261204 it prepares 50 requests. Each request supplies
the target, endpoint, and structure. Use only the individual `messages` array
from the request bundle for a provider call. The sample digest, sample IDs,
and scoring artifacts are for the runner and evaluator.

```text
python -m leakage_ablations.assay_requests prepare --panel PATH_TO_PANEL --sample-private sample.private.json --output requests.json
python -m leakage_ablations.assay_requests capture --requests requests.json --responses raw-text.json --sample-private sample.private.json --output capture.private.json
python -m unittest discover -s leakage_ablations -v
```

Supply `raw-text.json` as an object mapping each requested sample ID to the
exact assistant text. Each answer should be a JSON object with one numeric
`p_activity` field. Capture preserves the submitted text, records malformed
answers as invalid, and counts missing replies within the pilot roster.
Run capture separately for each model using the same requests and sample.

### One-question live smoke tests

On a configured host, set `QWEN_MODEL`, `QWEN_ENDPOINT` (the full HTTPS
chat-completions URL), and `QWEN_API_KEY` for the approved Qwen service.
Inkling uses `TINKER_API_KEY` and the historical free Inkling 2 Mini model
identifier. For Inkling, use a Linux environment with the reference dependency
versions `tinker==0.40.1` and `tml-renderers==0.5.0`. The pinned renderer
does not have a Windows wheel. The renderer imports PyTorch. On a Linux CPU
node, install the CPU wheel and tokenizer dependency from the repo's
reference environment:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0'
python -m pip install 'transformers==5.24.1'
python -c 'import torch; from tml_renderers import chat, renderers; print("Inkling renderer imports OK")'
```

```text
python -m leakage_ablations.assay_run --provider qwen --requests requests.json --audit-only --output qwen.audit.json
python -m leakage_ablations.assay_run --provider inkling --requests requests.json --audit-only --output inkling.audit.json
python -m leakage_ablations.assay_run --provider qwen --requests requests.json --limit 1 --output qwen-smoke
python -m leakage_ablations.assay_run --provider inkling --requests requests.json --limit 1 --output inkling-smoke
```

Audit mode prepares the outgoing input without submitting inference. The live
commands save the per-question request, provider response evidence, and
`raw-text-1.json` for the capture command. Comparing the two smoke runs with
the full request bundle will report one returned reply and 49 missing replies
per model. A completed request is reused when rerunning with the same
settings and output directory. A submitted request with no saved receipt
must be reviewed before retrying.

If Qwen finishes with `length` before returning final text, preserve that
receipt. To test a larger completion allowance for the same question, use
`--qwen-max-tokens 16384 --limit 1` with a fresh output directory. Use the
same token cap in audit mode and when resuming that run.

### Hyak setup for the course Qwen endpoint

From Windows PowerShell, open an SSH session with
`ssh -o ServerAliveInterval=30 UWNETID@klone.hyak.uw.edu`. From the Hyak login
node, request a CPU session:

```bash
salloc --account=stf --partition=ckpt --cpus-per-task=1 --mem=4G --time=02:00:00
```

From the **compute node**, use the pilot folder containing this package and
the transferred panel archive. The course Qwen service needs the Allen School
course API key with permission to use the internal model. The Hyak allocation
only runs the client. If a working Python 3.12 environment already exists,
activate it and skip the create command.

```bash
cd ~/leadoptbench-pilot
umask 077
module load conda
conda create --yes --prefix "$PWD/.conda-pilot" python=3.12
conda activate "$PWD/.conda-pilot"
python --version
python -m unittest discover -s leakage_ablations -q
tar -xzf leadoptbench-panel-1876dd2.tar.gz
panel=rl_elite_recall_20261201/panel
python -m leakage_ablations.assay_recall prepare --panel "$panel" --seed 20261204 --output sample.private.json
python -m leakage_ablations.assay_requests prepare --panel "$panel" --sample-private sample.private.json --output requests.json
```

Expect Python 3.12, a passing test suite, and two JSON files. Reuse the JSON
files if either preparation command has already succeeded.

```bash
export QWEN_MODEL=internal/Qwen3.6-35B-A3B
export QWEN_ENDPOINT=https://llmproxy.cs.washington.edu/v1/chat/completions
read -rsp 'Allen School llmproxy key: ' QWEN_API_KEY; echo
export QWEN_API_KEY
curl -fsS --max-time 20 -H "Authorization: Bearer $QWEN_API_KEY" https://llmproxy.cs.washington.edu/v1/models | grep -oF "$QWEN_MODEL"
python -m leakage_ablations.assay_run --provider qwen --requests requests.json --audit-only --output qwen.audit.json
```

Expect the model ID and an audit JSON file. HTTP 401 or 403 indicates a key
or entitlement issue. Contact the course staff for a key or model access. Keep
the key out of messages, logs and shared shell configuration.

```bash
python -m leakage_ablations.assay_run --provider qwen --requests requests.json --limit 1 --output qwen-smoke
python -m leakage_ablations.assay_requests capture --requests requests.json --responses qwen-smoke/raw-text-1.json --sample-private sample.private.json --output qwen-smoke/capture.private.json
ls -1 qwen-smoke
```

Expect one request, one receipt, a raw-text export, and a capture file. The
capture should report one scored response when the model returns valid JSON.

### Offline Figure 4 and Figure 7 results

```bash
python -m leakage_ablations.offline_experiments --panel PATH_TO_PANEL --output NEW_RESULTS_DIR --seed 20261204 --repeats 8
python -m leakage_ablations.plot_offline --results NEW_RESULTS_DIR
```

The plot command uses Matplotlib. Figure 4 compares training-split median
predictors on the frozen test split. Figure 7 runs legal random and
highest-observed-branch policies with matched permutations and seeds, and uses
the frozen 5% assay budget including the start. The plots and JSON summarize
offline policies operating on archived data.

### Paper Figure 7 panel at 10%

The archived gap95 candidate screen identifies 139 qualifying views in 112
provenance groups with 34,604 compound–view entries. Restore the evaluator
panel from the GitHub snapshot with an authenticated repository credential.
The restore streams the required archive chunks, checks each source graph
against its pinned hash, and writes a local copy containing only graph and
assay fields. Starting compounds use the archived weakest-exact-decile rule.
The supplied start counts toward the integer budget `floor(0.10*N)`.

```bash
python -m leakage_ablations.restore_figure7_panel --output output/figure7-139-20261205.private
python -m leakage_ablations.offline_experiments --panel output/figure7-139-20261205.private --output NEW_RESULTS_DIR --figure 7 --seed 20261204 --repeats 8
python -m leakage_ablations.plot_offline --results NEW_RESULTS_DIR --figure 7
```

Use a new output directory for the 139-view results. Figure 7's offline
policies fit no parameters and can use all 139 views without a train/test
split. Figures 4 and 5 continue to use their own panel and scoring commands.

### Qwen Figure 7 live smoke test

The live smoke runner is pinned to one 129-compound view from the paper's
139-view roster. Its 12-assay budget includes the starting measurement.
Prepare the private bundle locally with the GitHub archive credential:

```bash
python -m leakage_ablations.prepare_figure7_smoke --panel output/figure7-139-20261205.private --output output/figure7-139-20261205.private/qwen-smoke-bundle.json
```

The portable ZIP contains the runner and its private evaluator bundle.
After transferring it to Hyak, extract it into a fresh directory with
`python -m zipfile -e figure7-qwen-smoke.zip figure7-qwen-code` and run from
inside `figure7-qwen-code`. Use the authorized Allen School key as
`QWEN_API_KEY` in that shell.

```bash
python -m leakage_ablations.figure7_live audit --bundle qwen-smoke-bundle.json --output audit
python -m leakage_ablations.figure7_live run --bundle qwen-smoke-bundle.json --output qwen-live --pause-after-new-assays 2
```

Audit mode exercises both trajectories offline and prints
`offline_audit_passed` with zero model calls. The live command pauses after
two new assays in each feedback condition. It preserves the full visible
assay budget and reports the pause without a terminal recall score. To
finish both rollouts, rerun with the same output directory and seed and omit
`--pause-after-new-assays`. The runner replays committed receipts and stops
on an unresolved provider attempt for review. One completed shuffled
trajectory yields both 7A and 7B scores.

### Four additional views in the five-view Qwen pilot

Keep the original CDK9 run in its original output directory. The second ZIP,
`figure7-qwen-five-views.zip`, contains the four additional pinned views.
Extract it separately on Hyak. From the extracted directory:

```bash
python -m leakage_ablations.figure7_live audit --bundle-dir bundles --output audit
python -m leakage_ablations.figure7_live run --bundle-dir bundles --output qwen-live --parallel
```

The second command handles one view at a time, with at most two concurrent
requests by pairing its real and shuffled feedback conditions. Planned call
counts for the four extra views are 44, 44, 16, and 84 before corrections.
The output contains one subfolder per view with `real` and `shuffled`
receipts and final score files.

To compare a saved Qwen pilot with the same two reference predictors:

```bash
python -m leakage_ablations.compare_assay_pilot --panel PATH_TO_PANEL --capture capture-49.private.json --output NEW_RESULTS_DIR/figure4-qwen-pilot.json --plot
```

The command replays the saved answers against the pinned panel, scores all
three methods on the same usable replies, and keeps missing and invalid
counts for the full 50-question roster. The baseline fitting data excludes
all pilot views and their linked groups. The plot uses valid exact
measurements. Omit `--plot` for JSON-only output without Matplotlib.

## Figure 5 five-environment target-only recall

The five environments are the ones used for the current Qwen and Inkling
Figure 4. The Figure 5 prompt uses only the target name and three independent
calls per target. This is a reconstruction of the protocol described in the
Astra figure. The frozen prompt allows up to 20 names per call, with optional
structures. The previous structure-required pilot is documented below.

```text
python -m leakage_ablations.prepare_figure5 --output figure5-paper-five.zip
bash run_figure5_hyak.sh qwen
bash run_figure5_hyak.sh inkling
```

Run each Bash command on a Hyak compute node from the extracted ZIP with the
Figure 4 Python environment and the appropriate exported provider key. The
launcher audits all 15 payloads, sends one question as a smoke test, and reuses
that receipt when continuing. An empty, well-formed recall list is valid.

After transferring the `results` directory back, inventory proposed names
before reviewing them against independent sources:

```text
python -m leakage_ablations.report_figure5 --results results --output candidates.private.json
python -m leakage_ablations.report_figure5 --results results --review review.private.json --output figure5.json
```

The reviewed file contains a `supported` list. Each record represents one
reviewed identity for one target. Use the exact target label from the inventory
and enter only aliases observed in the replies. The `source` URL should link to
the primary assay paper or database record. Record the matching target, variant
or species, and assay conditions in `assay_context`. Preserve the distinction
between binding (Ki/Kd) and functional activity (IC50/EC50 as appropriate).
Leave unresolved names out of the supported list. The report counts them
separately and labels the verified totals as lower bounds.

Each record uses these fields:

- `target`, `identity`, `aliases`, `source`, `assay_context`
- `endpoint` (Ki, Kd, IC50 or EC50), `relation` (`=`, `<` or `<=`),
  `value`, and `unit` (for example, nM)
- Optional `reference_smiles` obtained from a reviewed independent source.
  To measure exact normalized structure overlap, pass `--panel-sources`
  pointing to the local archived source directory from Figure 4 and
  `--figure4-sample` pointing to its `evaluation/sample.private.json`.
  This optional check uses RDKit. It reports verified matches and the number
  of identities with usable reference structures.

## Figure 5 structure-required development pilot

The request file contains four distinct target labels from the five Figure 4
pilot views. Each prompt asks for up to five previously reported compounds and
their isomeric SMILES. The model receives the target label as its only
case-specific input. To prepare and audit a bundle from the frozen panel:

```bash
python -m leakage_ablations.compound_recall prepare --panel PATH_TO_PANEL --output figure5-requests.json
python -m leakage_ablations.assay_run --provider qwen --requests figure5-requests.json --limit 1 --qwen-max-tokens 16384 --audit-only --output figure5-qwen.audit.json
```

After inspecting the target-only audit, make a single smoke request. The
same output path can resume through all four requests after review.

```bash
python -m leakage_ablations.assay_run --provider qwen --requests figure5-requests.json --limit 1 --qwen-max-tokens 16384 --qwen-timeout 300 --output figure5-qwen
python -m leakage_ablations.compound_recall score --panel PATH_TO_PANEL --responses figure5-qwen/raw-text-1.json --output figure5-qwen-scores.json
```

Scoring requires RDKit and NetworkX for the benchmark structure normalizer.
The score counts exact normalized stereochemical overlap with archived
structures in views bearing the requested target label. It reports duplicate,
invalid, ambiguous, and unmatched structures separately. A panel match checks
the supplied structure. Verification that a supplied compound name refers to
that structure and independent literature verification are separate tasks.
