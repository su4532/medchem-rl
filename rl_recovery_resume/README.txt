Numerical repair and continuation, November 27, 2026

The failed BF16 run is preserved at ../rl_recovery_followup and its original S3 prefix.
This continuation resumes the checkpoint after group 28: 3 shaped updates and 5 original binary updates.
The 300 completed control evaluations are copied unchanged; hashes and original paths are in aws-run.json.
The failed group 29 is regenerated under the new precision; original records remain in diagnosis/.

The exact saved inputs reconstructed for all 49 decisions, including rationale-only history.
Cached BF16 replay reproduced every stored probability exactly across all 8 lanes.
The original training forward reproduced the 1.973749 worst log-probability discrepancy.
Matched FP32 generation and training reduced the worst error across the 8 replayed responses to 0.00103045.
This identifies an execution-path numerical mismatch, not a lost prompt or context-reset mismatch.
It does not isolate the individual CUDA operation responsible for the original discrepancy.

The trainer now uses FP32 for cached generation and full-prefix teacher forcing, with TF32 disabled.
The original mean <= 0.05 and max <= 1.0 checks remain mandatory; corrupt records still raise before backward.
Prompt, environment, reward, optimizer, and reasoning-history semantics are unchanged.
The inference/evaluation worker remains BF16 to preserve comparison with the completed controls.
All generated completion tokens remain in the training objective, including per-decision reasoning.

Schedule: verify the fourth shaped update, then run upstream GEPA 0.1.4 with Astra low via the isolated
Codex Python SDK, then continue to shaped-update milestones 20, 50, and 100 (including the inherited 3).
The group cap remains 200 total shaped groups. All evaluations use the same five training targets.
This is an in-sample learning check, not a target-generalization result.

The Spot instance has a verified 27-hour shutdown deadline. Every committed group is checkpointed to S3.
A task-specific finalizer preserves results and explicitly terminates the instance, deletes its root volume,
and closes its Spot request. See aws-run.json and operations/ for live provenance and cleanup state.

References for the engineering approach:
https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html
https://huggingface.co/docs/trl/grpo_trainer

Acceptance: the first fresh FP32 group completed and committed the fourth shaped update (9 total).
All 49 decision records and 31712 completion tokens were included. Worst fresh-group error was 0.0001423358917236328; no precision retries occurred.
The new checkpoint is durable in S3. GEPA baseline rollouts are now running.
