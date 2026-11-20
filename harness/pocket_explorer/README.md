# Pocket Explorer v1

A separate environment for refining protein–ligand contact distances through
structural exploration. It consumes the frozen `pose-contacts-20261115` inputs;
it does not change that experiment, refold structures, or train a model.

The agent gets the **predicted full complex** and full modeled protein construct
sequences. It can run shell commands and Python, inspect any residue, calculate
distances, and write analysis scripts. There is no fixed pocket boundary. The
helper's default pocket view uses 10 Å; submitted contacts still use the original
5 Å definition. Crystal structures, masks and scores stay in the evaluator.

## Layout

```text
episode/
  input/                       read-only agent input
    TASK.txt, task.json         objective, action limits, output/reward contract
    predicted.cif              full predicted complex, neutral identifiers
    structure.json             same heavy atoms, coordinates, atom/group IDs
    protein.fasta              full construct sequences by chain
    sequences.json             same sequences in JSON
    ligand.json                chemistry, charges, bonds, stereochemistry, atom IDs
    ligand.sdf                 predicted ligand coordinates and chemical graph
    initial_contacts.json      original predicted contacts
    assays.json                selected nested 0, 1, 10 or 100 measurements
    geometry.py                public distance/contact/pocket helpers
  work/                        writable persistent agent workspace
  evaluator/                   inaccessible to agent code
    task.json                  native contacts, masks, symmetry mappings
    baseline.json              frozen baseline evidence
    provenance.json            input, fold and scorer hashes
    score.json                 terminal metrics and reward
  actions/                     private action receipts and public results
  state.json                   controller-owned budget and terminal state
  submission.json              immutable-to-agent accepted snapshot
  sdk/                         raw SDK requests, events, feedback and receipts
  sdk-runtime/                 tool-disabled SDK configuration
```

`prepare.py` exports an explicit allowlist of public fields, rebuilding the mmCIF
from predicted atom coordinates. Raw source headers, PDB/CCD identifiers, native
coordinates, crystal masks, assay-source IDs and extra assays are not copied into
the input. Predicted coordinates and recomputed contacts must match the frozen
input hash and contact list. The ligand mmCIF atom names are changed to the public
SMILES-index IDs; `ligand.json` maps those names and preserves the chemical graph.
Its SMILES/stereochemistry is the chemical specification; the coordinates remain
a fallible prediction. Normalized mmCIF occupancy/B factors are placeholders (1/0),
not confidence scores. Sequence indices refer to the modeled construct, not UniProt.

## Actions and termination

The Python interface is `Episode(path).action(action_id, action)`:

```json
{"type": "shell", "command": "python \"$POCKET_INPUT/geometry.py\" pocket --radius 12"}
{"type": "submit", "path": "answer.json"}
{"type": "stop"}
```

Each shell call starts in `POCKET_WORK`. Files persist; shell variables do not.
NumPy, RDKit and Gemmi are available through the project's Python environment.
The agent may inspect all coordinates, compute additional features and create
alternative coordinate files. Only the submitted contact list is scored in v1.

Default limits are **32 actions**, **30 seconds per shell command**, **64 KiB of
combined command output**, and **32 MiB per written file**. Oversized output or
the wall limit kills the command process group. Invalid submissions consume an
action and return a format error; they can be repaired while actions remain.
Submission paths must be regular files within `work`, with no symlink components.
The host snapshots and validates JSON before accepting it.

A valid submission terminates. `stop` or action-budget exhaustion retains the
initial prediction. Infrastructure failures leave an unresolved receipt and
block automatic continuation: they are not scored as failed scientific answers.
Completed action IDs return their saved results without running or charging again.
Reusing an ID for different arguments is rejected. To reset, prepare a **fresh**
episode directory; preparation refuses overwrites. Independent RL rollouts need
distinct directories and SDK threads.

## Isolation

The implemented execution backend is **macOS Seatbelt (`sandbox-exec`)**. It denies
file access by default, permits reading input and installed Python/system runtime
files, permits writing only work, and denies network access. Child commands inherit
the restrictions. The subprocess receives a small explicit environment without
provider credentials, host HOME, user Python paths or model state.

This is a filesystem/network sandbox, not just an SDK read-only setting or cwd.
The SDK itself has all built-in tools disabled and cannot directly access the host
filesystem. The controller routes model actions through the sandbox. No unsafe
fallback runs when the backend is unavailable. This backend currently requires
macOS; a Linux worker/container backend is not implemented. CPU time is limited
per process; there is no aggregate memory or total workspace-size quota. These
limits should be added for large concurrent training jobs. The runtime dependency
directories are treated as trusted installations and must contain no benchmark
labels or credentials.

## Evaluation and RL use

The trusted `evaluate` command is separate from agent actions. It uses the existing
symmetry-aware scorer, native incomplete-group masks, 5 Å cutoff, and 0.5 Å distance
tolerance. Unknown identities count as false positives; the public validator
does not expose private masks. Scores and reward are available only after termination.

```text
quality = (contact_F1 + distance_tolerant_F1) / 2
reward  = quality(submitted_contacts) - quality(initial_contacts)
```

This new reward combines contact membership and distance accuracy, with range
[-1, 1]. Copying the initial list yields zero. Correct additions/removals can improve
it; unnecessary edits have no independent bonus. The two metric deltas are also
saved separately. This remains contact prediction: an output list is not required
to correspond to a physically realizable pose. RL training/optimizer updates are
not implemented here; a trainer can sample separate episodes, collect their action
traces and terminal rewards, and compute relative advantages.

## Operator commands

Run from the project root. These commands create a new example with 100 assays:

```sh
PYTHONPATH=harness pilot/.venv/bin/python -m pocket_explorer prepare \
  --source harness/pose-contacts-20261115 \
  --task pose_b0b5513848deff66 \
  --episode harness/pocket-explorer-runs/example --assays 100

PYTHONPATH=harness pilot/.venv/bin/python -m pocket_explorer act \
  --episode harness/pocket-explorer-runs/example --id inspect-1 \
  --json '{"type":"shell","command":"python \"$POCKET_INPUT/geometry.py\" pocket --radius 10"}'

PYTHONPATH=harness pilot/.venv/bin/python -m pocket_explorer act \
  --episode harness/pocket-explorer-runs/example --id submit-1 \
  --json '{"type":"submit","path":"answer.json"}'

PYTHONPATH=harness pilot/.venv/bin/python -m pocket_explorer evaluate \
  --episode harness/pocket-explorer-runs/example
```

The submission command requires the agent to have written `work/answer.json`.
For an unchanged baseline, a shell action can copy
`"$POCKET_INPUT/initial_contacts.json"` to `answer.json`.

## Codex adapter and offline audit

`codex_runner.py` uses official `openai_codex.AsyncCodex`, with one persistent
thread per episode. Each turn returns a schema-constrained environment action;
the controller executes it and supplies public feedback on the next turn. These
are explicit JSON actions, not native Codex shell tool invocations. No host tools
are exposed. Raw requests, events, usage when reported, thread/turn IDs and action
receipts are preserved. Completed turns can be replayed from disk; uncertain
in-flight calls require evidence review and are never silently resubmitted.

First prepare a fresh audit episode, then run the offline audit through the
existing instruction-excluding wrapper:

```sh
PYTHONPATH=harness pilot/.venv/bin/python harness/isolated_codex.py \
  --state-dir .benchmark-codex-state/pocket-explorer-audit --exclude-instructions \
  -- pilot/.venv/bin/python -m pocket_explorer.codex_runner audit \
  --episode PATH_TO_FRESH_AUDIT_EPISODE
```

The audit sends actual SDK requests to a **loopback mock server**, executes a real
sandbox shell action, then submits and terminates. It checks instruction exclusion,
absence of built-in tools, structured actions, model/effort and persistent history.
It makes no model inference calls. Its report records implementation hashes.

An authorized model run uses a fresh episode and the same wrapper:

```sh
PYTHONPATH=harness pilot/.venv/bin/python harness/isolated_codex.py \
  --state-dir .benchmark-codex-state/pocket-explorer-runs --exclude-instructions \
  -- pilot/.venv/bin/python -m pocket_explorer.codex_runner run \
  --episode PATH_TO_EPISODE \
  --audit-report PATH_TO_FRESH_AUDIT_EPISODE/audit/result.json
```

The adapter defaults to the audited `gpt-6-astra` / `high`. It refuses stale audit
hashes, unaudited model settings, shared interactive Codex state, and changed
rollout settings. Keep the same private state directory for continuation. Agent
tool execution is local CPU work; no GPU, JapanFold call or refolding is needed.

## Checks

```sh
PYTHONPATH=harness pilot/.venv/bin/python -m unittest pocket_explorer.test_environment -v
```

Checks cover coordinate/atom mapping and frozen contact reproduction, mmCIF/SDF
loading, nested assay visibility, private-file/network/write denial, live geometry
execution, idempotency, malformed submissions, symlink/traversal rejection, timeout,
budget termination, unresolved receipts, and distinct oracle/baseline/empty rewards.
Oracle data is inserted only by a trusted test fixture in a temporary test directory.
No successful model refinement or training result is implied by these checks.
