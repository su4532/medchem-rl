# Synthetic coin reward flip

The model chooses which side of a coin to show. The prompt contains heads
(A), tails (B), and a request for one letter. The native assistant answer
prefix is prefilled, so exactly one decision token is generated. The coin
does not randomly determine the payoff. Each arm rewards one chosen side
and gives the other zero.

The shared zero-update Inkling 2 Mini sampler provides four mixed groups of
eight from at most 12 sampling groups. Use the identical 32 rollouts in both
arms. Restore the same initial LoRA weights and optimizer state for each arm,
derive credit through the original leave-one-out routine, then run one native
PPO update with the original optimizer and loss scaling. Save and publish both
checkpoints. Score the two labels directly on the same prompt with-replacement
from the saved starting sampler and each saved post-update sampler.

The control passes if the reward-heads arm increases the heads log odds and
the reward-tails arm decreases it, both by more than the larger of 0.001 or
three times the repeated baseline log-odds range. All samples and scores
are saved in results. The scope is the one-step PPO path, including reward
credit, token masks, sampler likelihood, the guarded optimizer call, and
checkpoint publication.

The original untrained prompt assigned 96.6% of the mass between the labels to
heads. This revision screens 16 fixed wordings with the untrained sampler.
Eligibility requires at least 90% of total next-token mass on the two labels
and conditional heads probability strictly between 15% and 85%. Select the
eligible wording closest to equal odds before drawing the training batch.
