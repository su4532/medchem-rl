# Research source index

Use [the runbook](../README.md) to launch a **new** experiment. The [findings](../../../docs/INKLING_RL.md) describe the evidence behind the current choices. Directory names retain the original dates so saved summaries can be matched to their implementation.

## Current stack

| Area | Start here |
|---|---|
| Model input, legal actions, rewards and credit | [Single-hop environment and provider](rl_rorgamma_three_assay_dense_20261209/source/), [multi-target runner](rl_multitarget20_ppo400_20261223/multienv_train.py) |
| Length and repetition | [First ramp](rl_length_pilot_20261225/tail_cost.py), [stronger cost](rl_length_from400_20261226/length_cost.py), [token mask](rl_repeat40_450_20261227/repeat_cost.py), [mask tests](rl_repeat40_450_20261227/test_repeat.py) |
| Asynchronous learner | [Training loop](rl_repeat40_450_20261227/pilot.py), [PPO diagnostics](rl_repeat40_450_20261227/drift.py), [continuation checks](rl_repeat40_450_20261227/gate.py), [replay](rl_repeat40_450_20261227/verify.py), [offline lifecycle tests](../test_loop.py) |
| Public evidence | [Scoring and statistics](../results.py), [paired counts](../evidence/heldout.csv), [sampling](../evidence/sampling.csv), [optimizer updates](../evidence/updates.csv) |
| Reusable standalone utilities | [Tinker PPO](../../../harness/tinker_ppo.py), [rollout queue](../../../harness/tinker_rollout_queue.py) |

The bounded public runner imports a specific historical stack. Changes to a similarly named copy in another directory may have no effect. Run [the SDK checks](../../../scripts/inkling-smoke.sh) to exercise the imported code. The portable runner disables retirement of superseded states. The historical retention helper includes the one-hour correction.

## Historical experiments and counterexamples

| Question | Source |
|---|---|
| How did we validate PPO? | [Saved-batch benchmark](tinker_optimizations_20261206/source/), [noise analysis](tinker_noise_audit_20261206/), [experimental post-step probe](post_step_probe/) |
| What preceded the single-hop panel? | [P2X3 potency bonus](rl_overfit_p2x3_bonus30_20261206_50updates/), [fresh-pair analysis and tests](rl_eval_p2x3_checkpoint25_confirm80_20261207/source/), [RORγ single-hop](rl_overfit_rorgamma_singlehop28assays_20261208/), [paired evaluation](rl_eval_rorgamma_update25_paired10_20261208/) |
| Did position or formatting drive the choice? | [Reward reversal](rl_rorgamma_reward_reversal_20261208/), [structural alternatives](rl_rorgamma_structural_reversal_20261208/), [fixed order](rl_rorgamma_ring_contraction_fixed_order_20261208/), [coin](rl_synthetic_coin_positive_control_20261208/), [ABA](rl_synthetic_aba_positive_control_20261209/), [XML](rl_synthetic_xml_copy_20261209/) |
| Can we teach a route? | [Reverse curriculum](rl_rorgamma_reverse_curriculum24_20261208/), [one decision](rl_rorgamma_late_prefix_one_assay_20261209/), [action then thinking SFT](rl_rorgamma_late_prefix_sft_20261209/train_route_action_then_thinking.py), [route confirmation](rl_rorgamma_late_prefix_sft_20261209/route_confirm_perfect.py), [JESSE evaluations](output/) |
| Does a longer horizon help? | [Six assays](rl_rorgamma_six_assay_ppo100_20261209/), [terminal vs return-to-go](rl_rorgamma_six_assay_rtg_ablation_20261210/), [from the start](rl_rorgamma_start_ppo260_20261210/), [48-pair check](rl_rorgamma_start_confirm48_20261210/), [OX2R](rl_ox2r142_start20_ppo400_20261221/) |
| How stable is transfer? | [Training from base](rl_cross_target_base100_20261210/), [budget changes](rl_cross_target_budgets_20261211/), [synthetic acquisition](synthetic_acquisition_20261225.M1ovW0/), [synthetic transfer](synthetic_transfer_rl_20261225.anfZmm/), [AssayBench retries](assaybench_retry.LQvvfe/), [AssayBench scale-up](assaybench_scale.CyASF1/), [MINOS](minos_pilot.Sn5Jk2/) |
| Can more reasoning explain the gains? | [Full-context update 300](rl_update300_full_context_20261224/), [effort pilot](rl_effort_match_20261225/), [full-context base](rl_effort_full_20261225/), [compute comparison](rl_compute_comparison_20261226/) |
| Where do we lose throughput or stability? | [Group subsets](rl_group_diversity_20261226/), [timings](rl_throughput_450_20261226/), [sampling sweep](rl_async_450_20261226/), [lag calibration](rl_async_guard_450_20261226/), [original async continuation](rl_async32_450_20261227/), [repetition audit](rl_length_audit500_20261227/) |

## Scope of the archive

These directories preserve research source, including alternative implementations, failed probes and replay tools. Some scripts execute on import, issue remote requests, compact files or change checkpoint lifetimes. Inspect them before use. Historical modules share short names, so run their tests in separate processes. The post-step probe was diagnostic only.

Private inputs, raw completions, credential stores, deployments, backups and model identifiers are excluded. Some paths have been replaced by `PRIVATE` or explicit environment variables. Older scripts can require those inputs, neighboring historical folders and original source hashes. Preserve their checks if recovering a private run. Use the public runner for an independent pilot. The smoke suite uses fixtures where available and declares skips for tests that require private P2X3 evidence.
