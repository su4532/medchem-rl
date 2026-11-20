TRL smoke experiment: Qwen/Qwen3-4B on AWS

Model-size comparison (October 31): rollout_size_check.py runs four frozen CDK9
rollouts per model, using pinned Qwen3-32B and Qwen3-4B published weights in BF16.
Neither model gets the earlier RL adapters. Both use explicit-v3 Unicode inputs,
seed-1 campaign starts, three assays, STOP, thinking, 4,096 output tokens per
response and the existing temperature=1/top_p=1/top_k=0 sampling configuration.
No optimizer is constructed. This is a small chemical-reasoning comparison, not
a statistically established model ranking. Check correct interpretation of the
structures/edits, use of observed SAR, separation of measured and hypothetical
claims, budget/identity tracking, and the final action separately from reward.
aws-size-check-run.json records the specific GPU and cleanup state. The bounded
launcher is run_size_check_aws.sh; use only within an authorized compute run.
The 32B launcher requires the DLAMI instance-local SSD mount at /opt/dlami/nvme
for the model cache. The first setup attempt was IOPS-bound on the root gp3
volume; downloading directly to NVMe avoids that checkpoint-loading bottleneck.
audit_size_check.py replays scores/actions, audit_token_traces.py verifies exact
model inputs, and build_size_review.py prepares the existing transcript viewer.

Explicit-prompt comparison: aws-explicit-prompt-run.json records the live job.
rollout_prompt_check.py runs 16 inference-only trajectories with explicit-v3
system instructions; no optimizer is constructed. Each group uses the policy
that generated its thinking-stop-v2 counterpart: base/zero LoRA for PIM1,
traversal checkpoint-1 for CDK9, checkpoint-2 for P2X3, and the final traversal
adapter for PIM1 contacts. Starts, observations, menu rules, rewards, STOP and
token limits are unchanged. Sampling streams are independent, not paired RNG.
The prompt is in prompts/explicit-v3.txt. train.py now defaults to that prompt;
use --prompt-version legacy to reproduce the previous instruction format.
New runs serialize model-visible JSON with literal Unicode symbols (for example
− and µ), including assay feedback and contact prompts. The experiment args
record prompt_json_encoding. Use --prompt-json-encoding ascii to reproduce the
older escaped inputs; audits interpret a missing setting as ascii. Saved runs
and the viewer's exact historical transcripts retain their original encoding.
Historical thinking-stop-v2 source is preserved in archive/thinking-stop-v2-source/.
Run the comparison with run_prompt_check_aws.sh only on its authorized instance.
audit_prompt_check.py verifies frozen parameters and controller replay;
audit_token_traces.py verifies exact prompt/feedback tokens and response masks.
The viewer uses /rl?rlrun=v2 for historical results and /rl?rlrun=v3 for this
comparison. Any displayed advantages for v3 are hypothetical; no RL update
was performed. compare_prompt_runs.py also reports potency at fixed assay counts.

Reasoning/STOP run state and live identifiers: aws-reasoning-run.json.
The earlier nonthinking run is recorded separately in aws-run.json.
Do not duplicate an active job.
The GPU instance must be terminated after artifacts are saved and verified.

prepare_data.py freezes current human-curated patent data and checks every
attached source row against the current export. Four alias-ambiguous PIM1 nodes
are excluded. The original environments and harness are not modified.
Human curation is not experimental replication or an independent human check
of every original molecular drawing.

prepare_contacts.py maps exact ligand matches in PIM1 complexes 5DIA and 5V80.
The initial complex supplies geometry; the second complex supplies private
labels for 25 residue-level heavy-atom contacts at a 4-Angstrom threshold.
This tests contact-hypothesis refinement, not coordinate or free-energy accuracy.

train.py uses TRL GRPO with a custom multi-turn rollout function. At each turn
Qwen reasons, then returns a JSON menu letter or STOP. Only the final answer
after </think> can execute an action. The existing controller measures a selected
candidate and appends the next public observation. Generated reasoning, final
answer, and EOS carry loss; injected feedback and assistant prefixes are masked.
The model has no tools. Raw tokens and masks are saved in tokens.jsonl.

Current defaults: thinking enabled, 4096 new tokens per response, 32768 total
context tokens, one seed (1) for each of three environments, four trajectories
per group, at most three assays per trajectory, three optimizer updates.
The bounded follow-up contact check makes one optimizer update from that adapter.
Input is never silently truncated: the context guard fails before generation.
An output-token-limit hit is logged and terminates that trajectory as invalid;
partial reasoning/JSON cannot execute an action.

STOP is available before any assay and after results: {"action":"STOP"}.
It ends the rollout immediately without another model call or assay cost,
retaining potency gain already earned. There is no bonus or penalty for unused
assay budget. In contact mode STOP may include the final probabilities vector;
when omitted, the initial hypothesis is retained (zero contact improvement).
This reward does not incentivize saving assays, so early stopping is an option,
not an optimal-stopping benchmark. stop_probe.py explicitly requests STOP in
both modes; that protocol test is separate from naturally sampled trajectories.
Only a LoRA adapter is trained (rank 8, all linear layers); base weights are fixed.

Reward = best exact pActivity improvement. Contact mode adds the reduction in
Brier loss relative to a fixed initial contact hypothesis. Invalid output has a
separate -1 penalty. Bounds remain intervals and never become point labels.

Evidence files after the run: per-trajectory rollouts.jsonl, groups.json,
gradient-evidence.json, experiment.json, summary.json, trainer checkpoints,
and final adapter. Gradient evidence includes finite gradient norms and actual
parameter deltas; a loss of zero by itself does not imply zero policy gradients.

Local controller checks:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    pilot/.venv/bin/python -B rl_smoke/test_environment.py

Current AWS startup: run_reasoning_aws.sh, with requirements.txt. Model revision
is frozen in model.json. Only explicitly listed code and data are staged in
reasoning-stop-v2.tar.gz; no credentials or unrelated project files are copied.
Archived nonthinking source is in archive/nonthinking-v1/. The old run_aws.sh
recipe was for that archived version and should not be used with current defaults.

This is a bounded plumbing experiment, not evidence of benchmark performance,
statistical significance, generalization, or absence of pretraining contamination.

Completed experiment (2026-10-30)

RESULTS.txt summarizes the actual run. The successful outputs are under
results/traversal-v4 and results/contacts-v4. Earlier attempt logs are retained;
they stopped during startup, before any optimizer update.

The traversal run performed 24 trajectories / 72 assays / 6 optimizer steps.
One group had variable experimental rewards and a nonzero gradient. Five groups
had equal within-group rewards and zero gradient. A subsequent parameter change
from Adam momentum is reported separately from new gradient evidence.

The contact run performed 8 trajectories / 24 assays / 2 optimizer steps. All
eight contact vectors were valid. Both updates had nonzero gradients; in the
second group, potency and format terms were constant, so only contact rewards
could contribute to the centered advantage. All sampled contact Brier scores
were worse than the fixed 0.17 starting hypothesis. No accuracy gain is claimed.

Both final adapters are available locally in each result directory's adapter/
subdirectory and on S3 at the prefix recorded in aws-run.json. Base model weights
remain Qwen/Qwen3-4B; only 16,515,072 LoRA parameters were trainable.

Replay verification, requiring only the existing pilot virtual environment:
  pilot/.venv/bin/python -B rl_smoke/audit_results.py \
    rl_smoke/results/traversal-v4 rl_smoke/results/contacts-v4 \
    --output rl_smoke/evidence/rollout-replay-audit.json

Actual tensor comparisons are in results/verification/adapter-comparison.json.
The comparison used the first zero-update checkpoint as the initial adapter,
the final traversal adapter, and the final contact adapter. All saved tensors
were finite, and the SHA-256 hashes agree after the S3 download.

To repeat training on a configured AWS instance, use a new output directory:
  python -B rl_smoke/train.py --output results/traversal-new --steps 3 --seeds 1
  python -B rl_smoke/train.py --output results/contacts-new --mode contacts \
    --steps 1 --seeds 1 --adapter results/traversal-new/adapter

Use the pinned requirements/model revision and the existing data manifest.
Restarting from an adapter is supported by the tested second command; resuming
an interrupted optimizer run with --resume has not been validated in this smoke
experiment and should not be assumed to preserve all audit history.

Reasoning/STOP follow-up (2026-10-30)

REASONING-STOP-RESULTS.txt records the follow-up: 16 trajectories, 35 queries,
11 voluntary STOPs, 46 reasoning responses, 4 nonzero gradient/update steps,
and zero input truncation or output-limit hits. Exact token and saved-adapter
audits passed. All contact rollouts retained the initial vector; no contact
prediction improvement was demonstrated. Results are under results/thinking-stop-v2/.

Reading reasoning and trajectories

Open http://127.0.0.1:8781/rl on the existing results server. The Qwen RL traces
link on the Luna page opens this view. Select a trajectory and decision, or
Jump to STOP; read the exact reasoning, final action, menu, and assay feedback.
Sample numbers in the UI are one-based, while the JSON sample field is zero-based.
The path diagram shows measured parent-to-analog edges, not the full private pool.
Downloads retain the original rollouts.jsonl format. Reasoning-review.json adds
reviewer annotations and approximate reconstructed GRPO advantages. Retrospective
STOP-menu labels are operator-only and are not added to any model prompt.
Regenerate the analysis with pilot/.venv/bin/python -B rl_smoke/analyze_reasoning.py.
The seed-1 comparison shows more diverse paths but does not isolate reasoning
from STOP availability, output budgets, or changes in training history.

Prompt inspection

The Qwen viewer now displays the historical system-message status (none), task
instructions sent in the user role, the message-role sequence, and the exact
serialized model input for each decision. build_prompt_display.py decodes all
46 saved inputs using the run tokenizer and verifies their initial text and
recorded token lengths. No system or developer message occurred. Assay feedback
arrived as user messages; previous generated reasoning remained in history.
Display artifact: results/thinking-stop-v2/prompt-display.json. No experiment
prompts, training code, or recorded outcomes were changed by this display update.
