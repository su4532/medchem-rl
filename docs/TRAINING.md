# Training infrastructure and experiment lineage

The training implementation is included directly in Git. Large results,
token-level traces, optimizer states and adapter weights are in the private
[snapshot release](../SNAPSHOT_20261201.md), alongside the latest multienv traces
that are also checked into `output/`.

Read the chosen run's README and configuration before executing anything.
Trainer source copies are intentionally frozen per experiment. The
[training source index](training-source-index.json) records the project-relative
paths, sizes and original SHA-256 digests for the copied sources, panels and
configuration files. This is provenance, not evidence that a new machine is
configured or that an archived remote resource is still available.

The [December 2 source update](TRAINING_UPDATE_20261202.md) adds the latest
elite-recall GEPA variants and per-assay reward-to-go RL implementations, with
compact execution records and separately labeled in-progress runs.

## Families and starting points

| Family | Main implementation | What it tests / how it differs |
| --- | --- | --- |
| Early local LoRA | [rl_smoke/train.py](../rl_smoke/train.py), [requirements](../rl_smoke/requirements.txt) | Historical traversal/contact experiments with their own protocols |
| Five-target elite RL | [rl_elite/train.py](../rl_elite/train.py), [environment](../rl_elite/environment.py), [README](../rl_elite/README.txt) | Qwen3-8B LoRA, binary elite-hit reward, fixed 5% allowance, same-environment evaluation |
| Batched / precision revisions | [rl_elite_batched](../rl_elite_batched), [rl_elite_precision](../rl_elite_precision), [matched comparison](../rl_precision_pair_20261130/source) | Batched sampling and audited sampling-versus-training likelihood/precision changes; preserve their distinct lineage |
| Shaped RL and worker RPC | [rl_followup/source](../rl_followup/source), [rl_recovery_followup/source](../rl_recovery_followup/source), [resumed worker](../rl_recovery_resume/source) | GPU worker/trainer and coordinator/reviewer/RPC machinery; read each frozen objective and parent config |
| GEPA strategy search | [controller](../gepa_strategy_20261127/controller.py), [worker](../gepa_strategy_20261127/source/worker.py), [README](../gepa_strategy_20261127/README.txt) | Prompt/strategy search with frozen model weights; it is not a weight-training result |
| Endpoint GEPA follow-ups | [gepa_endpoint_20261128](../gepa_endpoint_20261128), [gepa_endpoint10_20261128](../gepa_endpoint10_20261128) | Separate prompt-search protocols and budgets; inspect frozen configuration and reporting |
| Tinker pilot | [low-effort runner](../rl_tinker_pilot_20261127_low/source/run.py), [pinned dependencies](../rl_tinker_pilot_20261127_low/requirements.lock.txt) | One-environment Inkling pilot, renderer/token alignment, shaped reward and explicit likelihood guard |
| Tinker continuation | [continuation.py](../rl_tinker_continue_20261128/source/continuation.py), [README](../rl_tinker_continue_20261128/README.txt) | Restores the pilot's weights and optimizer; advances to 100 actual total updates |
| Tinker budget/curriculum controls | [budget probe](../rl_tinker_budget_probe_20261128/source), [curriculum/control](../rl_tinker_curriculum_20261128/source) | Separates budget effects, curriculum conditions and actual optimizer updates |
| Fixed 10% continuation | [fixed_budget.py](../rl_tinker_fixed10pct_20261128/source/fixed_budget.py), [configuration](../rl_tinker_fixed10pct_20261128/configuration.json) | For N=80, 8 total potency measurements including the start; resumes parent update 100 |
| Fixed 20% continuation | [fixed_budget.py](../rl_tinker_fixed20pct_20261129/source/fixed_budget.py), [configuration](../rl_tinker_fixed20pct_20261129/configuration.json) | For N=80, 16 total measurements including the start; restores fixed-10% update-200 weights and optimizer |
| New elite-recall multi-campaign pilot | [handoff and commands](../rl_elite_recall_20261201/README.txt), [coordinator](../rl_elite_recall_20261201/source/train.py), [bounded configuration](../rl_elite_recall_20261201/multicampaign.json) | Prepared only: fresh Inkling LoRA; newly discovered exact elite fraction; frozen 100/10/10 split; validation selection and explicit final test; offline checks require no model calls |

The Tinker budget continuations retain the parent's potency-gain-plus-five-times
elite-hit reward; they are not joint multienv training or elite-recall training.
Their initial evaluations at the new budget measure the budget change before
additional training. Subsequent learning comparisons must hold that budget
fixed. Count actual optimizer updates separately from sampled groups.

## What lives in a run directory

- `source/`: frozen runner, environment, helpers, tests and often a copied panel.
  In several earlier families, these files instead sit at the run's top level.
- `configuration.json`, `experiment.json`, `lineage.json`: settings, parentage,
  model/budget/sampling/reward, source hashes and checkpoint lineage where present.
- `panel/` or `source/panel/`: pinned environment inputs and selection/baseline
  records. These include evaluator labels and are not agent-visible files.
- `results/`: sampled episodes, original per-turn inputs/outputs, gradient and
  optimizer attempts, evaluations and intermediate evidence.
- `progress.json`, `status.json`, journals and event logs: committed resume and
  observed execution state. A status/log line alone does not prove completion.
- `storage/`, `sessions/`, `samplers/`, checkpoint directories and recorded remote
  IDs: provider and optimizer lineage; authenticate independently before any
  newly authorized use, and do not assume recorded checkpoints still exist.
- Per-run `requirements*.txt`, launch `.sh` scripts and deployment `.slurm`
  files: the recorded dependencies and historical execution recipes.

## Training contract to preserve

An episode contains multiple model decisions. Each turn's generated tokens are
scored under that turn's original input and attention sequence. Prompt, ledger
and copied-rationale tokens are masked. Terminal credit can reach both the
branch choice and compound choice without concatenating independent turns into
one artificial attention sequence. Follow the selected run's exact loss,
advantage normalization, clipping, divisor, generation settings and invalid-
attempt handling; similar file names do not imply identical settings.

The implementations retain sampling log probabilities and compare them with
training-time likelihoods. A failed numerical guard is an interruption to
investigate, not a reason to silently widen thresholds. Precision revisions
have their own source and lineage. Checkpoint/resume restores optimizer state
as specified, journals uncertain operations and avoids duplicating a committed
update or assay. Zero-advantage groups and failed infrastructure operations are
handled according to that particular frozen implementation.

The Tinker runner uses the official `tinker` SDK and a renderer that verifies
public messages survive tokenization. Codex-based reviewers/controllers use
the official `openai_codex` SDK and the isolated wrapper in
[harness/isolated_codex.py](../harness/isolated_codex.py). The Codex wrapper's
private state/sign-in material is intentionally excluded from Git and release
assets. Historical transports remain frozen.

## Using this infrastructure on another machine

Create a separate environment for the selected family and inspect its recorded
requirements/lock file. The captured environments can be platform-specific;
record dependency changes for a new experiment rather than overwriting a past
lock. Installed virtual environments are not shipped. Restore only the release
groups needed for the desired inputs/checkpoints and verify checksums first.

Many frozen configurations retain Douglas's original absolute paths or remote
checkpoint IDs. A copied path/ID is provenance, not a portable launch command.
For a new run, create a new run/config directory, resolve inputs and output
storage explicitly, preserve the model and objective choices being compared,
and record parent hashes/checkpoint lineage. Do not point a new worker at an
archived run directory merely to make its hard-coded path resolve.

Review tests before running a whole historical test suite: some renderer or
continuation checks load model assets, inspect parent checkpoints, or write
preflight artifacts into their run directory. The standard-library multienv
tests in [onboarding](ONBOARDING.md) are the simple offline entry point.
Training source in this import is byte-verified and syntax-checked; this import
does not claim every trainer has been rerun on the current machine.

Compute/account access, API billing, provider model availability and storage
retention must be checked for a separately authorized workload. Historical
prices, free-tier checks, instance IDs and launch commands are not live access
or a new spending authorization. Keep existing authentication out of source
and artifacts. IPD use requires an explicit request; otherwise follow the
current owner/provider compute guides before connecting or launching jobs.
This documentation and archive push launches no training or remote compute.
