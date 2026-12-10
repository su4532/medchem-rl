# RORγ update 25 paired evaluation

Compare the untrained policy with the policy after optimizer update 25 on ten paired seeds. Keep the eight original selection seeds and add two fixed seeds, 821100008 and 821100009. Reuse both added baseline rollouts originally started for update 15. If that worker stops early, resume its saved baseline rollouts in this folder. Each rollout uses the existing 28-new-assay protocol.

The baseline report is results/baseline-10.json. The update 25 report is results/checkpoint25-10.json. Each report lists the ten outcomes with their source paths and digests. The paired comparison is results/report.json. The main run keeps its eight-seed checkpoint selection schedule.

The extra worker creates sampling clients only. It waits for the exact update 25 sampler and copies it with a one-day expiry so main-run checkpoint pruning cannot interrupt the two added evaluations. It then combines the extra results with the original eight checkpoint 25 rollouts.
