# Inkling training handoff

Start with the [results and lessons](../../docs/INKLING_RL.md). This directory covers the single-hop, protein-conditioned Inkling 2 Mini work. The paper's staged GRPO and SFT experiments have [their own training guide](../../docs/TRAINING.md).

## First five minutes

From the repository root, run the standard-library checks with Python 3.10 or newer.

```sh
python3 experiments/inkling/panel.py
scripts/inkling-smoke.sh
```

The first command resolves all 18 cases from the existing canonical bundle by identity and checksum. It checks the exact split, target sequences, source groups and ligand overlap, then legally replays a route to every elite at 20% budget. A route establishes feasibility. Its length need not be optimal. The second command tests the observation boundary and reward math, checks the pairing, and rebuilds the result table from [numeric records](evidence/heldout.csv). Both commands work without credentials.

For the actual renderer, PPO data structures, asynchronous learner, checkpoint and replay tests, use Python 3.11 on Linux or macOS. Install from the repository root.

```sh
python3.11 -m venv .venv-inkling
.venv-inkling/bin/python -m pip install -r experiments/inkling/requirements.txt
PYTHON=.venv-inkling/bin/python scripts/inkling-smoke.sh --sdk
```

These checks use CPU and a fake provider. They compare all 18 first prompts to the recorded hashes, simulate training across an interruption, verify the restored state, reject a likelihood mismatch before the optimizer, and replay 64 held-out trajectories. Synthetic replies exercise the repetition mask. Their scores have no scientific meaning. The fake optimizer checks ordering and data flow. It cannot validate numerical behavior on Tinker's GPUs. The two test commands above never create a service client.

## Entry points for new experiments

| Task | Code |
|---|---|
| Inspect the panel, split, seeds and hyperparameters | [panel.py](panel.py) and [panel.json](panel.json) |
| Inspect the reward and original group baseline | [transition](runs/rl_rorgamma_three_assay_dense_20261209/source/provider.py), [credit](runs/rl_rorgamma_three_assay_dense_20261209/source/credit.py), [length](runs/rl_length_from400_20261226/length_cost.py), [repetition](runs/rl_repeat40_450_20261227/repeat_cost.py) |
| Change scheduling or test a guard | [learner](runs/rl_repeat40_450_20261227/pilot.py), [PPO and drift](runs/rl_repeat40_450_20261227/drift.py), [replay](runs/rl_repeat40_450_20261227/verify.py), [lifecycle test](test_loop.py) |
| Check fixed-snapshot throughput | [sweep](runs/rl_async_450_20261226/sweep.py), [validation](runs/rl_async_450_20261226/validate_sweep.py), [measured rates](evidence/sampling.csv) |
| Recompute paired recall from counts | [results.py](results.py) and [score export](export_scores.py) |
| Locate a specific historical experiment or ablation | [Research source index](runs/README.md) |

### Optional live use

The commands below make remote calls. Use them only with authorization, an eligible free route, and sufficient checkpoint storage. Check the current account, pricing, model availability and storage in Tinker first. Use the SDK credential store. Do not put credentials or results in the checkout. Keep models and tools away from the evaluator's files. Run one trainer per experiment, with ordinary Python assertions enabled.

```sh
tinker auth status
tinker auth whoami
PY=.venv-inkling/bin/python
RUNS="$HOME/leadopt-private"
"$PY" experiments/inkling/run_panel.py check
# Start a new bounded pilot from base. Leave INKLING_START_STATE unset.
"$PY" experiments/inkling/run_panel.py train --live --out "$RUNS/pilot"
# Run all eight held-out targets against the base policy.
"$PY" experiments/inkling/run_panel.py evaluate --live --out "$RUNS/base"
# Use the pilot's verified state for the matched evaluation.
INKLING_START_STATE="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$RUNS/pilot/verified.json")" \
  "$PY" experiments/inkling/run_panel.py evaluate --live --out "$RUNS/after"
```

[run_panel.py](run_panel.py) starts a **new 64-rollout pilot** on the eight previously selected training targets. It runs four pairs of groups, at most four optimizer updates, and stops for review. A group pair with no credit can yield fewer updates. For a different initialization, set `INKLING_START_STATE` to an accessible rank-8 training checkpoint with optimizer state on the same free model. Update numbering for a new pilot starts at zero. The runner applies the current length and repeat costs and the experimental drift bounds calibrated at 450. Recalibrate for a different model or objective before relying on those bounds. The historical 450 adapter and live provider sessions are private.

Evaluation defaults to two waves of 32 trajectories at frozen weights. The optional `--width 64` schedules all eight targets together. Use a new output directory for each condition. Width 64 is a proposed full-rollout benchmark. It has no effect on the historical evaluation. An evaluation without `INKLING_START_STATE` samples base. The after-run comparison requires a saved training state, never a sampler-only path.

Each directory owns its plan, runtime, seeds, per-turn request and response evidence, ledger, and verification record. To check results, compare `verified.json` and `evaluation/heldout/summary.json` across the two evaluation folders. The [paired comparison](runs/rl_multitarget20_ppo400_20261223/multienv_train.py) aligns the eight seeds within each target and enumerates 256 sign assignments. The public [results script](results.py) does the same from the released count table.

### Operation and recovery

- Place a file named `STOP` in the run's output directory to request a stop. Allow outstanding requests to settle. Keep the directory private, including backups. The portable entry point has no automatic upload or checkpoint deletion.
- For a confirmed transport interruption, repeat the same command with the same directory, original starting-state setting and versions. The lock prevents a second writer in that directory. Training restores the last durable state and optimizer. Uncommitted groups can be sampled again. A restart can reset lag to zero. An evaluation reuses saved responses. Record interrupted work in compute totals.
- A rejection, changed source or plan, missing state, storage refusal, or replay mismatch needs investigation. Preserve the evidence. Never remove a rejection to force continuation. Do not interpret missing rollouts as failures of the model.
- Verify a real optimizer step, saved state and successor activity before calling a launch healthy. Check the provider's expiration timestamp when changing retention. The original 900-second expiry request failed after update 452 had committed. The provider accepted 3,600 seconds on superseded states. The portable pilot keeps its own saves for seven days and never changes its starting checkpoint's lifetime.
- Use the training `resume.json`, committed pair metrics and optimizer receipts to track actual progress. A running process or a sampling request alone does not establish learning. `verified.json` is written after replay. Check replay, cutoff count, repeated tails, valid assay throughput and held-out recall separately.

## Evidence boundaries

The CSV files contain numeric measurements, seed IDs and target labels. They omit private model identifiers, free text, token streams and action histories. The experiment directories contain source, including some historical tools that require locally retained artifacts. Neither launch credentials nor the complete historical run directories ship here. A fresh pilot tests the implementation and cannot reproduce a private checkpoint from its update number alone.
