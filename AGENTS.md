# Benchmark and model-call implementations

Douglas requested on November 12, 2026 that future benchmarks and Codex model
calls use the official Codex Python SDK: package `openai-codex`, imported as
`openai_codex`. Prefer `AsyncCodex` for concurrent calls.

Preserve the experiment's requested model, reasoning effort, authentication,
tool isolation, independent-call boundaries, raw evidence, and resume behavior
when implementing the SDK transport. This preference applies to future
implementations; retain the frozen transport of experiments already running.

Official documentation: https://learn.chatgpt.com/docs/codex-sdk#python-library

# Keep automated calls out of desktop chat history

Douglas requested on November 13, 2026 that benchmark/test calls stop filling
his Codex UI history. Launch NEW SDK experiments and offline audits through
`harness/isolated_codex.py`, using `pilot/.venv/bin/python` and a stable private
`--state-dir` outside the interactive `~/.codex` directory. See the launch
example in `harness/README.md`. Keep that same directory for continuation and
disk resume. The wrapper preserves persistent threads and links the existing
sign-in/configuration/instructions; it does not copy credentials or change
model calls. Do not run login/logout or configuration-editing commands through it.

Use the official Python SDK inside the launched benchmark. Do not switch a
resumable experiment to ephemeral threads just to hide its chats. Do not migrate
an existing experiment to a different Codex home or edit its frozen source,
settings, hashes, or evidence; resume it with its original storage. Previously
created chats can be archived separately after their work has completed.

# Benchmark prompt isolation and action space

Douglas clarified on November 13, 2026 that benchmark inputs must exclude
global/project AGENTS instructions. For NEW benchmark states use
`harness/isolated_codex.py --exclude-instructions`, disable project instruction
discovery, and verify the actual request messages in an offline SDK wire audit.
Do not modify the user's shared AGENTS files or migrate frozen experiments.

New reference prompts omit `source`, `background_activity`, and
`context_limitation`; keep verification provenance in private artifacts.
The intended action space is every unmeasured graph neighbor of the starting
compound or any previously assayed compound, without an eight-candidate cap.
Displaying an unmeasured candidate does not unlock its neighbors. Preserve
historical sampled-menu results and label the new protocol separately.

# RL environment design and validation

Douglas requested on November 13, 2026 that lessons from other RL environments
carry into this benchmark. For future environment/harness changes, read
`harness/RL_ENVIRONMENT_LESSONS.md`. It records the inspected MiMo task, practical
contract/visibility/replay/verifier controls, and limits of the research. Keep
evaluator-owned outcomes separate from actual agent observations; test both
valid solutions and adversarial failures; distinguish task termination from
infrastructure interruption. Do not infer that a released benchmark or a passing
partial verifier is correct. Preserve frozen experiment definitions and evidence.

# Report starting and final F1 together

Douglas requested on November 18, 2026 that F1 reports always show the starting
prediction's F1 alongside the model's final F1 and the signed change
(final minus starting). Include this comparison in each condition's results row
for both contact F1 and distance-tolerant F1; a separate baseline row alone is
not sufficient.
