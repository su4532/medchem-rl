Revised five-target RL + GEPA follow-up, November 26, 2026

Requested prompt changes were read from the chat “Run elite compound benchmark”
and frozen in references/other-chat-recovery_v2_protocol.py. The local Qwen JSON
interface retains the existing 40-word/400-character single-sentence rationale.

The model receives explicit branch/selection stage instructions with the actual
field names and numeric branch choice. The elite threshold refers to the best
exact activity in the entire pool, including unmeasured compounds. The best
observed compound does not establish the global optimum. There is no voluntary
STOP action: the episode runs to its fixed assay cap or exhaustion of candidates.
The model-facing task/system/stage instructions contain no assay-loss, pricing,
cost, or penalty language. Assay use consumes a budget unit, not reward.

RL reward, explicitly requested in this chat: best exact assayed pActivity gain
over the starting compound + 5 * any elite hit. Report binary elite recovery
separately. This deliberate RL shaping differs from the other chat’s strictly
binary benchmark; its old assay-use deduction is not present here.

Continue the original five-update adapter to 100 additional actual updates,
bounded by 200 additional groups of eight trajectories. Evaluate after 20, 50,
and 100 added updates. Every generated decision token, including its reasoning,
receives terminal credit; only the ledger and single-sentence rationales enter
later prompts. Parent AdamW state, LR 1e-5, and numerical guards are preserved.

Fresh matched original-adapter off/on comparison: 100 episodes per arm. Shaped
contract base/old-adapter/GEPA/new-RL comparisons: 50 paired episodes per condition.
All five environments and starts are shared with training; this is an in-sample
learning check, not a new-target generalization result. Historical rollouts from
rl_followup are superseded and excluded. No new training updates occurred there.

GEPA 0.1.4 optimize() owns search, reflection mutation, Pareto selection, caching,
and checkpoint resume; custom code supplies environment evaluation and the
official Codex SDK transport. Reviewer: gpt-6.2-astra, low reasoning. New isolated
state: .benchmark-codex-state/elite-gepa-recovery-20261126; no inherited AGENTS or
tools, fresh persistent reviewer threads. Use 100 metric calls, with any upstream
atomic-batch overshoot recorded. Reviewer optimization seeds differ from final
paired evaluation seeds. Candidate strategy validation rejects pricing/loss
language before calling the student.

Use one g7e.2xlarge on demand at the verified quote of $3.36312/hour.
The replacement launch is capped at 33 hours, within the original spending bound.
New S3 prefix and local/remote output directories keep the changed protocol
separate. Save completed groups and batches durably; verify the final archive,
explicitly terminate this task’s instance, and verify EBS deletion.

The active GPU implementation is source_v2/. Validation attempt 1 failed because
a legacy synthetic test used the removed STOP action. That evidence is preserved;
no student inference or training ran. The updated test uses an output-limit
ending to exercise divergent batch lifetimes. All environment, gradient, and
precision tests passed locally with the pinned dependencies before relaunch.
