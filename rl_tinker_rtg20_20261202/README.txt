ROCK2 elite reward-to-go at a20% total-measurement cap — December2,2026

User requested a20% cap after the5% pilot. Same80-compound ROCK2 environment,
original starting compound, IDs, graph, three-hop staged interface and exact
elite set. Total16 measurements INCLUDING supplied start means15 new assays per
rollout. Every model-visible task and ledger uses this actual allowance; no
legacy5% instruction remains in model requests. All4 full-pool exact elites form
the denominator; an evaluator-only witness reaches all4 within5 new assays.
The simulator replays existing assay labels, not new physical experiments.

Reward and credit stay unchanged: private r_t=1 for a newly assayed distinct
exact elite,0 otherwise; chronological G_t=sum_{k>=t}r_k with gamma1. Branch and
selection calls leading to one assay share its return. Other seven independent
rollouts give the leave-one-out baseline at the same assay index; no std scaling
or learned critic. A gamma<1 condition is not part of this budget comparison.
No potency-gain reward, assay penalty, early-stopping bonus or format bonus.
Elite threshold is full-pool best exact pActivity-log10(3), inclusive at1e-10
numerical tolerance. Censored measurements do not establish exact membership.

Original two stages: choose ANY measured branch and exact graph distance1/2/3,
then ANY unmeasured endpoint in that shell. All endpoints are available without
an eight-candidate cap. A jump costs one assay; intermediates remain unmeasured.
The original fixed-budget interface has no STOP and uses the assay allowance.
No prior detailed reasoning is replayed; only measured ledger and short rationales.

Initialization restores the5% ROCK2 run's exact STEP-ZERO weights AND optimizer
into a NEW Tinker session. This isolates the budget comparison from earlier
training. The three-update trained state is not used. Parent state and experiment
hashes, data and starting-compound identity are recorded in lineage.json. All
older sources, prompts, checkpoints and results remain frozen and separate.

Free Inkling2Mini, rank16, effort0.05, LR1e-5, temperature1, group8. Token PPO
clip[0.8,1.2], fixed divisor8*2048; every sampled reasoning and answer token trains
with its turn advantage, while prompt tokens are masked. Sampling/replay likelihood
mean error<=0.05 and maximum<=1.0; nonfinite values or failures block the update.

Target5 ACTUAL optimizer updates. Allow up to20 rollout groups or2 hours between
training groups so zero-advantage groups have more headroom than the older8-group
pilot. Only groups whose every turn advantage is0 are skipped. Initial and final
evaluations have8 paired seeds, disjoint from training. Evaluation and initialization
are outside the training time cap; calls already in flight may finish afterward.
A new group is never started after a limit. Evaluation is on one training target
and start, so this is a budget/training pilot with limited statistical precision.

Primary result: per-rollout distinct recovered/full-pool elite count, averaged
across evaluation rollouts, showing initial, final and signed change with the
assay allowance. Binary any-hit rate, assay use and potency gain stay separate.
The20% step-zero result versus5% step-zero result is a separately labeled budget
comparison, not an RL improvement. The20% initial-to-final comparison measures
observed training change. There is no matched terminal-credit training control.

Retain actual requests, raw provider outputs, tokens/logprobs, transitions,
returns, advantages, gradients, optimizer/checkpoint receipts and failure records.
Explicit two-message Tinker inputs have no tools or AGENTS discovery. Hidden
labels, source provenance, elite counters and control solutions never enter the
model prompt. Source/configuration/environment/selection/lineage hashes freeze
on first launch. Interrupted provider/context work is not scored as policy0;
resume restores last committed weights AND optimizer and replays disk evidence.

Live-check the exact free model and free checkpoint-storage headroom before use.
Reserve3GiB before each own checkpoint; keep all at most6 own states and ephemeral
sampling snapshots. Never delete historical checkpoints or alter billing plans.
Finish the remote session and confirm its terminal status after the run.

From /Users/linair23/Desktop/projects/medchem-llm:
  PYTHONPATH=rl_tinker_rtg20_20261202/source .venv-tinker/bin/python -m unittest discover -s rl_tinker_rtg20_20261202/source -p 'test_*.py' -v
  .venv-tinker/bin/python rl_tinker_rtg20_20261202/source/audit.py
  .venv-tinker/bin/python -u rl_tinker_rtg20_20261202/source/run.py
  .venv-tinker/bin/python rl_tinker_rtg20_20261202/source/audit.py --postrun
