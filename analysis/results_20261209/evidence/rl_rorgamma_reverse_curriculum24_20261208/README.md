# RORγ reverse curriculum

Compare a start-state curriculum against fixed-start training with 24 new assays plus one supplied measurement, full single-hop frontier, and an 8,192-token completion cap in both sampling and the prompt. The same canonical 518-residue target sequence is used, with its assay construct labeled unverified. The private preflight verifies a legal 16-elite route in 24 total measurements from each start. There is one measurement of slack.

The curriculum runs five committed updates from the near start, five from the intermediate start, then ten from the canonical start. The control runs twenty committed updates at the canonical start. Groups contain eight rollouts from the same starting compound. The arms share the exact initial checkpoint and optimizer state and run serially. Both use free Inkling 2 Mini, native PPO at pipeline depth four, raw leave-one-out reward-to-go, and the previous potency bonus. They use the same per-group training seed schedule.

After both fixed 20-update endpoints are saved, evaluate them on 64 fresh paired seeds at the canonical start. Report the difference in final elite recall and the difference in first elite by assay five. Include output-limit terminations and actual assay use. Paired intervals describe rollout uncertainty on this one environment with one training replicate per arm.

Read results/progress.json for the active stage, results/supervisor.json for the worker, and results/report.json after evaluation. Per-arm group artifacts are under results/curriculum and results/fixed_start. The previous 28-assay run stays stopped.
