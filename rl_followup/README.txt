Elite recovery follow-up, November 26, 2026

Reward: best exact assayed pActivity minus starting pActivity, plus 5 for any
elite hit. Elite means within threefold of the hidden global optimum. Keep the
original 5% compound budget, one-/two-/three-edge selection, and single-sentence
cross-turn rationale. All generated decision tokens, including that turn's
reasoning, receive the terminal advantage; reasoning is absent from future input.

Continue the original five-update LoRA to 100 additional actual optimizer
updates (105 total), bounded by 200 additional rollout groups. Group size eight.
Evaluate milestones after 20, 50, and 100 added updates. The original binary
experiment and its evidence are preserved. Learning rate and numerical gradient
guards remain as in the parent. AdamW state is inherited, not reset.

Matched original adapter off/on: 100 episodes per arm with identical initial
states and per-episode, per-decision categorical RNG seeds. A base/off repeat
probe and enable/disable probe precede evaluation. Batched arithmetic can still
differ after trajectories change and active batch composition diverges.

New shaped-contract comparisons: 50 episodes each for base, original LoRA,
GEPA-optimized base, and each trained milestone; all use the same five targets
and paired evaluation seeds. GEPA optimization uses separate seeds, 20 training
instances and 10 validation instances, with a 100 metric-call budget (upstream
may finish the current atomic batch beyond that bound). These are new seeds on
the SAME targets/starts, not an independent target-generalization test.

GEPA 0.1.4 upstream optimize() owns mutation, Pareto candidate selection,
epoch-shuffled minibatches, full validation, caching and checkpoint resume.
Only the task adapter and model transport are custom. Reflection is gpt-6.2-astra
at low reasoning via official openai-codex SDK, isolated persistent fresh threads,
no tools or inherited AGENTS instructions. Offline wire audit and upstream engine
integration/resume tests passed before live calls. Reviewer sees only public
trajectories and terminal reward feedback, never unassayed activity labels.

AWS: one task-scoped on-demand g7e.2xlarge (96 GB GPU), $3.36312/hour, with
a 36-hour termination timer. Spot attempts in d/b/c failed without resources.
Save every committed training group and evaluation batch to S3. Save and verify
a full archive on worker exit. Explicit instance/volume/Spot cleanup remains
required even with the shutdown timer and exit shutdown fallback.

The active GPU implementation is source_v2/. The first source/ implementation
failed its tokenizer preflight before any rollout; its logs and complete archive
remain preserved. Version 2 normalizes the tokenizer BatchEncoding to input_ids,
matching the parent trainer. The same reward, sampler, and model settings apply.
