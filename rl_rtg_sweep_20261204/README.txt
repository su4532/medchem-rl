Dec 4: diagnostic training sweep (free Inkling only)

Problem and evidence
--------------------
The first 98-campaign run made 58 updates; 40 campaigns gave zero elite reward.
Likelihood guards passed (sampling/training log probabilities agreed), and
observed gradients were finite, not exploding. A five-rollout-seed check of the
validation-selected checkpoint gave +2.85 percentage points on validation and
+0.88 pp on the old test; both descriptive 95% paired bootstrap intervals crossed
zero. These results do not establish an improvement. Sparse rewards, noisy
checkpoint selection and policy drift/negative transfer are hypotheses, not
proven causes. Increasing assay allowance alone is not a learning result.

Experiments
-----------
All seven screens use the same 16 campaign prefix, 8 independent attempts per
campaign, sampling temperature 1, rank 16, effort .05, exact 1/2/3-edge jumps,
4096 completion limit and the same optimizer/loss implementation unless listed.

name                     allowance  learning rate  credit/scaling change
10pct_low_lr             10%        3e-6           RTG, raw LOO advantages
10pct_progress_bonus     10%        3e-6           RTG + bounded potency bonus
10pct_original_lr        10%        1e-5           RTG, original learning rate
5pct_low_lr               5%        3e-6           RTG, smaller allowance
10pct_terminal           10%        3e-6           final return at every call
10pct_standardized       10%        3e-6           divide per-assay LOO advantage
                                                   by group population SD
10pct_exploration        10%        3e-6           public exploration guidance

RTG = undiscounted reward-to-go; LOO = leave-one-out baseline. Identical zero
advantages skip the update. Branch/selection/correction calls share their assay
index. Sampling settings stay at the actual policy distribution so likelihood
checks remain valid. Gamma=1. No KL term has been added; the low-rate control
checks update sensitivity without claiming it diagnoses drift on its own.

Main immediate reward: each newly assayed exact elite / full-pool elite count.
The progress-bonus arm deliberately changes the TRAINING objective. Its bonus
is .05 times improvement in best exact measured potency, divided by the gap
between supplied starting potency and the full-pool best exact potency. The
episode bonus telescopes and is bounded by .05; zero-gap campaigns receive zero
bonus. Private denominator/labels never enter model messages. The headline
EVALUATION remains unshaped elite recall, and bonus components are logged.

All allowances include the supplied starting measurement, round DOWN on the
full pool size, and are overridden on copied rows at runtime. The shared frozen
manifest still contains original 5% row budgets; experiment configuration is
authoritative for active 5% or 10%. Reachability is recomputed at active budget.
All panels/old source families remain unchanged.

Controls and split
------------------
Every screen starts at the original zero-update weights AND optimizer:
tinker://3cfff649-4160-5db0-92ee-799caea7374c:train:0/weights/initial

Before starting new candidates, ten campaigns were reserved from old training,
with target/provenance/identical-recorded-SMILES atomic groups kept together.
The new split is 90 training / existing 10 validation / 10 new holdout. The
already reported original test is excluded entirely. This is a new holdout for
these newly initialized candidates, not a new data source or a claim of unseen
chemistry/pretraining. The old trained checkpoint SAW these campaigns, so it
is NOT a possible initializer or an eligible new-holdout candidate.

Each screen compares against its own untrained policy under matched allowance,
prompt, effort and seeds. Shared baseline scores are reused only after checking
campaign/seed pairs, budgets, snapshots, and inference settings. Cross-family
reuse also verifies initial wire messages, rendered prompt token IDs and
sampling settings against the new condition. The guidance arm needs its own
untrained guidance baseline. Auxiliary training labels are recomputed on
cached base scores without changing elite recall or model outputs.

Separate budget-only control: control_10pct.py uses the frozen OLD source to
compare base vs old selected weights at 10% on VALIDATION ONLY (40 episodes).
It is already running separately and its results do not select the new model.
Its original queue-plan.json and multicampaign.json remain unchanged; the
training queue uses independent sweep-plan.json and configs/*.json instead.
Do not edit live/frozen sources, inputs, receipts or configurations.

Selection and automatic progression
-----------------------------------
Screening: all ten validation campaigns, two fixed paired seeds 22261204/5,
before training, at group 8 and at group 16. Cheap 3-campaign probes at groups
4 and 12 are diagnostic only. Each candidate samples the same 16 campaigns.

The supervisor compares BEST full-validation gain vs that candidate's MATCHED
untrained baseline, and promotes the largest strictly positive gain after all
screens. Checkpoint selection over many variants is exploratory and optimistic.
It restores weights AND optimizer at the selected screen point; it discards
later screen rollouts and completes one pass through remaining eligible new
training campaigns. New full validation occurs every ten groups and at end.

Then freeze the validation-selected full-run checkpoint and compare it against
matched untrained weights with five fresh rollout seeds 22261207..22261211.
A strictly positive fresh-seed point difference gates the NEW holdout once,
using five paired seeds 24261211..24261215. This gate is not a significance
test. All errors/output-limit terminations remain in episode means. Ten
campaigns and one training seed cannot establish robust general improvement.
If none of the screens beats its matched baseline, no full-pass job or holdout
runs automatically. If confirmation is nonpositive, holdout stays unused.

Runtime and monitoring
----------------------
Python: /home/adityashah/.cache/medchem-recall-sdk-venv/bin/python
Model: thinkingmachines/Inkling-2-Mini:peft:65536:free
Credentials: read only from ~/.config/tinker/api-key; never stored in outputs.
No paid fallback. Per-operation timeouts and free-model/storage guards remain;
no old 4-hour/2M-completion-token pilot cap. Jobs are serial, each max 8 sampling
calls at once. Supervisor waits for the already-running allowance control, then
starts each screen. Source/config drift is rejected. Transient failures retry
up to three times, restoring a fresh client from the last committed checkpoint;
uncertain optimizer attempts replay saved rollouts, not an uncertain client.

Output (existing results hierarchy, not copied to Mac):
/home/adityashah/cluster-results/local/medchem-rl/rtg-sweep-20261204
  monitor.json          current job, worker PID, usage, progress every 15 seconds
  queue.json            frozen candidate plan
  ranking.json          completed screens and matched-baseline deltas
  diagnostics.json      reward sparsity, update counts, gradients, curves
  comparison.png        learning curves with rollout-seed SD and signal counts
  allowance-control/    separate validation-only frozen-weight 10% diagnostic
  screens/<name>/       per-job receipts, metrics, checkpoints, evidence
  promotion/<name>/     full pass resumed at selected screen optimizer state
  confirmation/         locked five-fresh-seed validation
  new-holdout/          gated once-only new holdout comparison

Cloud retention deletes only newly registered OWN checkpoints, protects best
and initial, and retains latest two during live training. At phase completion,
only best states/samplers are kept. Original inherited checkpoints are untouched.
Local completed-screen raw/request/turn JSON is losslessly archived by group or
evaluation into wire-evidence.tar.gz; each SHA256 is indexed and verified by
reading the archive before removing individual bulky files. Metrics/results stay
plain JSON. This preserves evidence while reducing disk use. Active/incomplete
jobs are never compressed. New jobs stop if local free space falls below 3 GiB.

Launch (one supervisor; duplicate launches are locked out):
  python -u rl_rtg_sweep_20261204/sweep.py --output OUTPUT_DIR
Run this detached with output in the existing output hierarchy and a supervisor
log. The supervisor reads the protected key; do not put keys in command lines.

Offline validation:
  /home/adityashah/.cache/medchem-recall-sdk-venv/bin/python -m unittest discover -s rl_rtg_sweep_20261204/source -q
41 tests: credit flow/scaling, budget rounding/public contract, grouped splits,
reward/hidden-label isolation, renderer/replay/concurrency, likelihood guard,
CPU update, uncertain-update recovery, checkpoint ownership, archive byte
integrity and rewinding promotion to selected optimizer state. No model-call
results are implied by offline tests.
