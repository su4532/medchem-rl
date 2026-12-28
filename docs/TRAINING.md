# Training on LeadOptBench

## Single-hop Inkling experiments

The [RL handoff](../experiments/inkling/README.md) covers the 20% panel,
async PPO, repetition and length costs, and offline verification.
[Results and lessons](INKLING_RL.md) records the comparisons and limitations.
Keep these runs separate from the paper protocol below.

## Paper training code

The paper's direct Inkling GRPO and SFT comparisons use a separate staged
graph protocol and 10% validation allowance. The [return-to-go implementation](../rl_rtg_sweep_20261204/source/credit.py)
assigns credit at each assay index. The [trainer](../rl_rtg_sweep_20261204/source/train.py)
loads the preserved training split and panel. The [follow-up configuration](../rl_followup_20261206/sweep-plan.json)
references the same source and evaluator. The shared 110-pool panel was
restored from the original local inputs and checked against the frozen
manifest before being added to this checkout.

The [SFT scripts](../rl_sft_20261207) include candidate sampling, oracle filtering,
training, and paired evaluation. The [paired results](../paper_results/inkling/README.md)
identify each baseline, comparison, and evaluation budget.

Frozen launch commands require their original provider access and run
artifacts. To restore older experiments and operational tooling, use the
[Inkling research archive](https://github.com/su4532/medchem-rl/tree/archive/inkling-research-20261210)
and the [full workspace archive](https://github.com/su4532/medchem-rl/tree/archive/pre-presentation-main-20261210).
