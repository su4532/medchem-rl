POLO is relevant related work, with a transferable dense-feedback idea.

Sources inspected: [paper, v1](https://arxiv.org/html/2509.21737v1), especially Sections 2.3–2.4 and Appendix A, and the [official implementation](https://github.com/REAL-Lab-NU/POLO), especially [environment reward code](https://github.com/REAL-Lab-NU/POLO/blob/main/ragen/env/molecule_opt/env.py).

POLO generates molecular structures and scores them with computational property oracles. Our model selects archived compounds through a constrained graph and purchases their recorded experimental measurements. Both are sequential, budgeted optimization problems, but their action spaces and success metrics differ. Their reported success rate is not our elite recall.

For valid, sufficiently similar modifications, Appendix A gives a per-turn property reward: 5 times positive property change, or a negative reward equal to the magnitude of deterioration. Invalid structures, repeated molecules and similarity violations have additional penalties. Its PGPO algorithm adds reference-policy preference comparisons between intermediate turns to trajectory-level PPO; copying its scalar reward alone is not implementing PGPO.

The current official code has additional task-specific details: single-property QED early success, direction handling for minimized properties, and a multi-property path that uses improvements relative to the original lead and an all-properties-success bonus. Pin the implementation revision and specific task before reproducing it; the simplified equation is not the entire code path.

For us, a plausible separately labeled ablation would combine elite-recall reward with a small, scaled property-improvement term, optionally allowing a modest negative term for poor assays. The current capped best-so-far bonus already tests an intermediate-feedback idea, but it differs from POLO's signed change relative to the current molecule. Reference-policy preference learning would also require additional likelihood scoring, a new loss and validation of token masks and context comparisons.

A direct replacement is not justified: maximizing potency is different from recovering many elites; penalizing every worse assay may discourage useful exploration. Repeated up/down improvements can also earn asymmetric reward without sustained progress, so the comparison reference and best-state handling must be explicit. Keep the main evaluation as elite recall, retain the fixed assay accounting, and compare matched training budgets/initializations. No POLO reward has been inserted into any live run.

Implementation caution: our current `reward_to_go` helper rejects negative immediate rewards. A signed POLO-style reward therefore needs a separate tested reward/credit implementation; it cannot simply be substituted into the frozen runner.
