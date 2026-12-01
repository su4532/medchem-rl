GEPA strategy follow-up, November 27, 2026

The first GEPA experiment is preserved in rl_recovery_resume. Its lexical guard
rejected 14/15 proposed prompts, often for benign assay-budget language. This is a
new experiment and does not modify the FP32 RL worker or use its live adapter.

Qwen3-8B is frozen, evaluated in BF16 with the original revision and sampler.
Astra low proposes only a chemical selection strategy. Fixed task instructions
are appended authoritatively to each system prompt and remain in the observation.
The evaluator and action/history rules are copied byte-for-byte from the parent.
A proposal is rejected only for empty/non-text/overlength format; ordinary words
such as costs, loss, and penalties are not semantic validators. The reviewer is
explicitly instructed not to introduce assay losses or rewrite the objective.

Upstream GEPA 0.1.4 owns mutation, Pareto selection, acceptance, caching, and disk
resume. Nominal search budget: 300 episode metric calls, at most 60 proposals,
and the upstream timeout before the GPU deadline. An iteration may overshoot
300 slightly. Final evaluation: 50 fresh matched episodes for the seed strategy
and selected strategy. Fresh seeds on the same five environments do not measure
new-target or scaffold generalization. The final seed strategy and fixed wrapper
are evaluated anew; do not compare silently against the older prompt protocol.

Reward: best exact measured pActivity gain plus 5 for any elite hit. Binary hit
rate is reported alongside reward. The elite definition is within 3-fold of the
entire-pool optimum. No assay-use deduction exists. Prior decisions retain only
one-sentence rationales, while private raw per-call responses are saved.

Controller: official Codex Python SDK through harness/isolated_codex.py with
--exclude-instructions and private .benchmark-codex-state/gepa-strategy-20261127.
Offline wire audit confirms Astra low, independent persistent threads, no tools,
and no inherited AGENTS instructions. Original and follow-up histories stay separate.

Independent g6e.xlarge on-demand worker: 48 GB L40S; eight-hour bounded allocation,
quoted $1.861/hour, approximately $14.89 compute ceiling excluding disk/storage.
The Spot quota remains occupied by RL. Remote trap syncs all evidence and verifies
an archive readback, then powers down; the task-specific finalizer explicitly
terminates the instance and verifies volume deletion. No recurring automation.
