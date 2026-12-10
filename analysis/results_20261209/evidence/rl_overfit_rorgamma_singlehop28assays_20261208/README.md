# RORγ single-hop overfit check

Use the canonical RORγ graph and supplied starting compound, with 28 new assays in the 406-compound pool, plus the supplied starting measurement. The model sees the full single-hop frontier at every assay. The model starts from a fresh Inkling 2 Mini adapter on the free Tinker route. The fixed prompt includes the canonical 518-residue sequence. Its exact assay construct remains unverified.

Train on immediate elite recall increments plus the potency bonus capped at 0.05. Use undiscounted reward-to-go, the same-index leave-one-out baseline, and no advantage standardization. Run native PPO with pipeline depth 4, one optimizer step per eligible group of eight, and the previous clipping, loss divisor, and optimizer settings. Start with eight untrained baseline rollouts and evaluate paired selection seeds every five optimizer updates. The target is 50 updates, subject to the inherited stopping rules and the 100-group limit. Evaluate the selected checkpoint against the untrained policy on 16 fresh paired seeds.

The local preflight verifies single-hop legality, complete elite recovery in 24 measurements, the random control at the actual 28-new-assay budget, reward accounting, and the rendered prompt. The supervisor can retry up to three transient failures, including expired heartbeats. Recovery restores the last committed policy and optimizer and replays saved rollouts.

Progress is in results/progress.json, results/operation.json, and results/supervisor.json. The baseline and checkpoints write summaries beneath results/evaluations. Only this run's owned checkpoints can be pruned.

This replaces the earlier 39-new-assay launch. Start a fresh adapter and resample baseline and training with the revised allowance in every observation.
