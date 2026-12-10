# RORγ first-choice RL with the original prompt

The independent one-assay wording produced uniform choices for compound 14 in
its first 56 rollouts. This follow-up restores the exact original three-assay
prompt that gave compound 106 the first assay in 17 of 32 untrained rollouts
when it was displayed first. Here the experiment records and rewards only
that first assay. The model sees the original context, including the
three-assay allowance, and receives no second prompt after its first valid
choice. Compound 106 appears first and 14 second throughout.

Reward is +1 for assaying compound 106 and zero for any other result. The
trained and untrained samplers use identical inputs in evaluation, including
the original source-recorded, unverified human RORγ sequence and both
candidate structures. The PPO and optimizer settings carry over from the
previous fixed-order experiment. Ten optimizer updates can use up to 18
eight-sample groups. In a group with equal rewards, the centered advantages
are zero and the run skips the optimizer step.

The primary endpoint is the change in the chance of choosing 106 on the
first assay, measured on 64 fresh seeds paired across checkpoints. A
20-percentage-point increase is the sanity-check target. Report both counts,
missing choices, switches in both directions, and the exact matched-pair
p-value. Conclusions are specific to the decision with this display order.
