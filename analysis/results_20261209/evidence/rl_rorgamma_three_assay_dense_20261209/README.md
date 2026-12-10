# RORγ three-assay PPO on earlier histories

The first feasibility panel used late starts with 143–171 legal compounds. This follow-up starts from three earlier recorded histories with 40, 58 and 57 legal compounds and five, five and four directly available elites, respectively. Each start allows exactly three additional assays and has a verified legal three-hit route. The evaluation-only history comes from the original panel and has 171 choices and three unrecovered elites. Full one-hop frontiers, the original assay histories and the canonical RORγ sequence stay in the prompt. The exact assay construct remains unverified.

Train from base Inkling 2 Mini with a fresh rank-8 LoRA adapter on Tinker's free route. Use groups of eight from one history per update, rotating among the three training histories. Each new elite earns 1/16, with undiscounted return-to-go and same-assay leave-one-out advantages. Use native PPO and pipeline depth four. Compare the base model and updates 10, 20 and 30 with eight matched evaluation seeds per history. This is a fixed-pool learning check. Report the separate evaluation-only history alongside the three training histories.

Monitor `results/progress.json`. See `results/evaluation` for the matched checkpoint scores and `results/report.json` for the final curve. Every sampled request, response, action and reward is retained in compressed JSON.
