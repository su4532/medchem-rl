# RORγ update 15 paired evaluation

Extend the eight original selection pairs to ten using fixed seeds 821100008 and 821100009. Evaluate both added seeds at the initial policy and the exact policy after optimizer update 15. Use the original 28-new-assay single-hop protocol, prompt, protein sequence, and sampling settings. The extra worker creates sampling clients only.

The baseline evaluation is saved in results/baseline-10.json. The update 15 evaluation is saved in results/checkpoint15-10.json. Each report lists the ten individual outcomes and links them to the original or added rollout artifacts. The paired comparison is in results/report.json. The 10-pair result extends checkpoint 15 for reporting. It is separate from the main run's eight-seed selection schedule.

The worker pins a time-limited sampling copy of the precise update 15 policy as soon as the main run publishes it. Its Tinker session closes between conditions. Results and progress are saved locally, with bounded retries for transient interruptions.
