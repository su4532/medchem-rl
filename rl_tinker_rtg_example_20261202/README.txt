Chronological per-assay elite rewards with preserved three-hop branching
December 2, 2026

User explicitly requested retaining the original three-hop interface. The
separate one-hop attempt and the later sparse RORgamma three-hop pilot were
stopped before any optimizer update, their remote sessions closed, and their
evidence preserved/excluded from this new experiment.

ROCK2 environment and its original weak-decile start:80 compounds,
4 full-pool exact elites. Selected after the user requested a different example,
using exact offline random-policy controls before any new model sampling.
Random any-elite probability is14.53%, compared with0.23% for RORgamma.
At most3 of4 elites can be recovered within3 assays (75% recall ceiling). Original5% allowance:4 total measurements INCLUDING
supplied start, so3 new assays. Original interface is copied byte-for-byte to
source/legacy_environment.py from rl_tinker_pilot_20261127_v2/source/environment.py.
A subclass changes only objective text, elite accounting and reward logging.

Branch stage: choose any measured branch_compound_id and exact_jumps1,2,3.
Selection stage: assay any unmeasured endpoint in that exact shortest-path shell.
All endpoints in the chosen shell are shown; no eight-candidate cap. An endpoint
costs one assay, regardless of hop count; intermediates remain unmeasured.
Displaying candidates does not unlock their neighbors. The original fixed-budget
protocol has no STOP action and continues until allowance exhaustion or no
legal choices. The original validators, stage transitions, ID mapping, measured
ledger and brief-rationale history remain. Historical source/checkpoints stay
intact. This simulator replays historical assay labels, not new physical assays.

Private immediate reward r_t=1 for each newly assayed distinct exact elite,
otherwise0. Elite set is full-pool exact pActivity >= best exact-log10(3)-1e-10;
censored measurements do not establish elite membership. Every additional elite
counts. No potency gain, assay-use penalty or early-stopping bonus. Supplied
start receives no policy reward. Primary metric is distinct recovered/all elites,
not binary any-hit rate or pass@8.

Chronological return G_t=sum_{k>=t} gamma^(k-t)r_k, including later discoveries on
other graph branches. This first pilot uses gamma1 as discussed to keep all elite
recoveries equally valuable. Discount advances once per committed assay; branch,
selection and correction calls leading to that assay share the same return.
A later discounted run must be a separately labeled new experiment.

Fresh free Inkling2Mini LoRA, rank16, effort0.05, LR1e-5; eight independently
seeded rollouts from the same snapshot per group. Turn advantage is G_i,t minus
the mean G_j,t of the OTHER seven rollouts at the same assay index, with zero
returns after termination. No std normalization or learned critic. Every sampled
reasoning/answer token gets its turn advantage; prompt positions are masked.
Token PPO clip[0.8,1.2], fixed loss divisor8*2048, one update per informative group.
Equal terminal elite counts can still produce distinct per-turn returns and
learning. Skip only if ALL turn advantages are zero.

Bound:5 informative optimizer updates,8 groups, or30 minutes between training
groups, then final evaluation. Calls already in flight may finish past the time
limit. Initialization and evaluation are outside the training limit. Eight paired
initial/final evaluation seeds are disjoint from training. One target/start and
small sample: no target-generalization or superiority-to-terminal-RL claim.

No AGENTS discovery or tools in model calls. Only explicit public task, assay
context, measured ledger, stage/candidate state, short rationales and corrections
are rendered. Labels, reward flags and score denominators stay evaluator-owned.
Retain original requests/responses, tokens/logprobs, private assay transitions,
returns/advantages, gradients, optimizer receipts and checkpoints. Check actual
rendered prompt content, not only reconstructed transcripts. Likelihood replay
mean error<=0.05 and maximum<=1.0; failures/nonfinite values block the update.
Provider/context errors interrupt; they do not become policy reward0.

Resume replays original requests/committed transitions and restores last committed
weights AND optimizer. Keep all at most6 own state checkpoints, use ephemeral
sampling snapshots. Live-check free model availability and free storage headroom;
no paid fallback, top-up, plan change or historical checkpoint deletion.

Run from /Users/linair23/Desktop/projects/medchem-llm:
  PYTHONPATH=rl_tinker_rtg_example_20261202/source .venv-tinker/bin/python -m unittest discover -s rl_tinker_rtg_example_20261202/source -p 'test_*.py' -v
  .venv-tinker/bin/python rl_tinker_rtg_example_20261202/source/audit.py
  .venv-tinker/bin/python -u rl_tinker_rtg_example_20261202/source/run.py
  .venv-tinker/bin/python rl_tinker_rtg_example_20261202/source/audit.py --postrun

Source/configuration/data hashes freeze when experiment.json is written.
