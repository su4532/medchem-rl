# Filtered self-imitation SFT (Dec 7, 2026)

Motivation: RL screens' validation "gains" did not survive fresh rollout seeds
(selection noise; e.g. the +6.15 pp standardized-reward checkpoint is driven by
one 2-elite campaign). Training rewards show no upward trend and ~1/4 of groups
have zero signal. SFT on the model's own better trajectories should (a) raise
hit rate and RL signal, and (b) cut `output_limit` early terminations (~30% of
validation episodes on large-budget campaigns).

- `build_data.py`: from saved rollouts on the 90 **train** campaigns only, keep
  budget-exhausted episodes whose recall beats their 8-rollout group mean;
  keep elite-hit assay turns (+ preceding branch turn) and subsample others;
  drop turns with >2048 output tokens. Six train campaigns held out for SFT loss.
  Validation/test/retired-test campaigns are never read.
- `train_sft.py`: Tinker LoRA r16 on `Inkling-2-Mini` (free route), cross-entropy
  on output tokens only, linear-decay LR, saves state+sampler each epoch.
  Final epoch is the pre-declared evaluation checkpoint.

Evaluation plan: base vs SFT (vs RL) on 10 validation campaigns x 10 fresh
matched rollout seeds at 10%, reporting per-campaign recall, leave-5028c-out,
elites recovered and output-limit rate. Results live under
`~/cluster-results/local/medchem-rl/sft-20261207/` on labpc.
