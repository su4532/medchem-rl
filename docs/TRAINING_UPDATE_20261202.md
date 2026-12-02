# GEPA and per-turn reward update, December 2, 2026

This update preserves the current experiment implementations, tests, pinned
inputs, configurations and compact execution records. Original frozen sources
and running experiments are unchanged. The accompanying
[verification record](training-update-20261202/verification.json) records the
offline tests and the hashes of copied workspace files.

| Implementation | Entry point | Scope |
| --- | --- | --- |
| Initial elite-recall GEPA preparation | [README](../gepa_elite_recall_20261202/README.md) | Frozen free Inkling policy, Astra reviewer, 20/10/20 train/validation/test environments and 10% assay allowance |
| Five-proposal GEPA | [README](../gepa_elite_recall5_20261202/README.md) | Bounded strategy search and separate paired evaluation |
| GEPA transport revision | [README](../gepa_elite_recall5_20261202_v2/README.md) | Preserves scientific settings while fixing raw SDK serialization and worker transport; retains the interrupted parent |
| Privileged oracle overfit control | [README](../gepa_oracle_overfit_20261202/README.md) | Separate one-environment diagnostic with an explicitly privileged reviewer; not transferable-strategy evidence |
| Initial per-assay reward pilot | [README](../rl_tinker_rtg_20261202/README.txt) | One-hop interface; stopped run retained separately |
| Three-hop revision | [README](../rl_tinker_rtg_3hop_20261202/README.txt) | Restores measured-branch/exact-distance selection; stopped run retained separately |
| Completed ROCK2 5% pilot | [Report](../rl_tinker_rtg_example_20261202/REPORT.txt) | Eight training groups, three optimizer updates and paired eight-seed evaluation on one target/start |
| ROCK2 20% budget continuation | [README](../rl_tinker_rtg20_20261202/README.txt) | Restores the 5% pilot's exact step-zero weights and optimizer into a new session; 16 total measurements including the supplied start |

The per-turn RL implementation assigns reward 1 to each newly assayed distinct
exact elite and 0 otherwise. Each turn receives the chronological return from
its assay decision, with gamma 1 and a leave-one-out baseline at the same assay
index. The branch and selection calls for an assay share its return. The saved
tests also exercise discounting, correction calls, terminated rollouts, prompt
masking and token-gradient behavior. These new rewards do not change historical
training objectives.

Primary evaluation remains elite recall: distinct measured exact elites divided
by every exact elite in the full environment, at the stated assay allowance.
The completed 5% pilot had 0% initial and 0% final mean elite recall on its eight
paired evaluation seeds, a change of +0 percentage points. It is a same-target
pilot, without a matched terminal-credit control or held-out generalization
claim. Its training discoveries are reported separately from evaluation.

Compact GEPA records are under [gepa-elite-recall-runs](../gepa-elite-recall-runs).
The five-proposal transport revision completed search but its final test was
interrupted. The oracle control was still in final evaluation when copied.
The 20% RL continuation was still sampling, with two committed optimizer
updates. These are point-in-time records, not final results.

Git includes RL checkpoint receipts, evaluation summaries, per-group returns
and advantages, optimizer-update summaries and per-training-rollout results.
Full prompt/response/token traces, backward payloads, provider sessions and GEPA
binary resume state remain in the original workspace directories; they are not
included in this source update or in the older December 1 archive. The copies
are for review, not resumable run directories. Existing absolute paths and
checkpoint IDs remain provenance and require deliberate setup on another
machine. No provider calls, training or remote compute were launched for this
push.

Validation: all 107 tests in 13 offline contract, renderer and oracle suites
passed. The existing repository credential scanner found no credential patterns
in the 555 added source/input/evidence files screened before documentation was
added. Runtime authentication, free-tier availability and remote checkpoints
were not checked by this push.
