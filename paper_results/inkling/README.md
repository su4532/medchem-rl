# Inkling adaptation results

The paired summaries below are saved evaluator outputs. Recall is averaged
within campaign and then across campaigns. The SFT, RAFT, and SFT-plus-RL
comparisons use the same ten validation campaigns, 10% assay budget, and five
matched rollout seeds per campaign. The SFT-plus-RL comparison uses SFT epoch 2
as its baseline. It uses a 15% budget during RL training.
Each reported comparison is conditional on the trained checkpoints.

| Comparison | Saved summary |
| --- | --- |
| Base vs. SFT epoch 1 | [sft-epoch1.json](sft-epoch1.json) |
| Base vs. SFT epoch 2 | [sft-epoch2.json](sft-epoch2.json) |
| Base vs. RAFT round 2 | [raft-round2.json](raft-round2.json) |
| SFT epoch 2 vs. RL continuation | [rl-after-sft.json](rl-after-sft.json), [training config](rl-after-sft-config.json) |
| Direct reward-scaled RL on ten fresh evaluation seeds | [rl-reward-scaling.json](rl-reward-scaling.json) |
| Direct RL with a potency bonus on fresh evaluation seeds | [rl-potency-bonus.json](rl-potency-bonus.json) |

The direct reward-scaling screen and the fresh-seed follow-up are described in
the [training log](../../rl_sft_20261207/RESULTS.md). Its first follow-up
reports five seeds. The ten-seed summary above combines 100 matched pairs from the original run and the five-seed extension.
[The headroom calculation](../../analysis/headroom_20261207/README.md) uses
the same ten validation campaigns and remains separate from the canonical
117-environment benchmark.
