Chronological per-assay elite reward-to-go pilot — December 2, 2026

Fresh free Inkling 2 Mini LoRA, rank16, effort0.05, LR1e-5; eight independently
seeded rollouts from the same policy snapshot per group. At most five informative
updates or eight training groups or 30 minutes between training groups, then
eight paired final evaluations. Provider calls already in flight may finish
after the training time limit. Evaluation and initialization are outside that
training limit. Training and evaluation seeds are disjoint.

Target: ROCK2, first target in the existing five-target panel whose supplied
start can reach an elite under the CURRENT one-hop action space and the original
5% measurement allowance. No model outcomes were used for this choice. Pool has
80 compounds; total budget4 INCLUDES supplied start, allowing3 new assays.
The earlier RORgamma start has nearest elite distance5, so cannot produce a hit
with this budget. This pilot does not reuse the historical three-hop menus.

All unmeasured one-hop neighbors of ANY measured compound are legal and visible;
no menu cap. One assay action per model turn, plus STOP. Merely displaying a
candidate does not unlock its neighbors. Exact source activities are replayed by
the benchmark; no new physical assays or invented measurements are performed.

Immediate private reward: 1 for each newly assayed distinct elite, otherwise0.
Elite set: full-pool exact pActivity >= best exact pActivity - log10(3) -1e-10.
Censored measurements never establish elite membership. The supplied start is
not an action, and earns no training reward. No potency, assay-use, stopping,
graph-distance, or format bonus. STOP/failure ends with no further discoveries.

Return G_t = sum_{k>=t} gamma^(k-t) r_k. This initial pilot uses gamma=1 so the
primary elite-recall objective values every hit equally. Discount time advances
only on a committed assay; correction calls share the upcoming assay index.
Returns are chronological, including later discoveries on other graph branches.
The implementation tests gamma0/0.5/0.9/0.99/1; a discounted run would be a NEW
protocol, not a mutation of this frozen experiment.

Each turn's advantage is G_i,t minus the mean G_j,t of the other seven independent
rollouts at the same assay index. Returns after an ended rollout are0. This is
an action-independent leave-one-out baseline, without std normalization or a
learned critic. All sampled reasoning/answer tokens get that turn's advantage;
prompt tokens get0. The token PPO ratio clip is[0.8,1.2], with fixed divisor
8*2048, one update per informative group. Equal terminal elite counts do NOT
imply a group is skipped: different per-turn returns can still give gradients.
Only groups whose every turn advantage is0 are skipped.

Hidden labels and rewards remain evaluator-owned. Prompts contain only the task,
public assay context, measured ledger, current legal structures, short rationales
and correction feedback. No AGENTS discovery, tools, source identifiers, future
outcomes or prior detailed reasoning are provided. Actual rendered requests,
raw provider responses, tokens/logprobs, transitions, returns, advantages,
likelihood audits, gradients, optimizer receipts and checkpoints are retained.

Sampling/training logprob guard: per-record mean error<=0.05 and max<=1.0;
nonfinite values or guard failures prevent backward/optimizer. Provider and
context errors interrupt; they do not become policy reward0. Disk replay checks
the original public input, seed, behavior version and exact committed transition.
Resume restores the last committed weights AND optimizer. Checkpoints saved
before an interrupted atomic progress write may be orphaned; they are never
silently treated as committed. All at most six own training checkpoints remain;
sampler snapshots are ephemeral. Historical experiments/checkpoints stay intact.
Free model and free checkpoint-storage headroom are checked live. No paid model
fallback, top-up or storage-plan changes are authorized by this pilot.

Primary report: mean per-rollout elite recall, distinct recovered/ALL exact
elites in this environment, with recovered counts and assay budget. Also report
starting compound recall, mean assay use, binary any-hit rate and potency gain
as separate supporting metrics. Initial and final policy evaluations share eight
seeds; paired recall changes and a descriptive bootstrap interval are retained.
This one-target small pilot cannot establish generalization or superiority to
terminal-credit RL; there is no matched training-control arm.

From /Users/linair23/Desktop/projects/medchem-llm:
  PYTHONPATH=rl_tinker_rtg_20261202/source .venv-tinker/bin/python -m unittest discover -s rl_tinker_rtg_20261202/source -p 'test_*.py' -v
  .venv-tinker/bin/python rl_tinker_rtg_20261202/source/audit.py
  .venv-tinker/bin/python -u rl_tinker_rtg_20261202/source/run.py
  .venv-tinker/bin/python rl_tinker_rtg_20261202/source/audit.py --postrun

Once experiment.json exists, source/configuration/data hashes are frozen.
