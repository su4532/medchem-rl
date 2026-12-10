# RORγ structural reward reversal

Start from measured compound 332 with three new assays. The model sees both
real first-choice structures. Half of each training group sees each display
order, using episode-seed parity. The layout alternates equally in the
64-rollout untrained baseline and in both trained evaluations.

| Route | First assay | Edit | Second assay | Third assay |
|---|---:|---|---:|---:|
| A | 106 | Cyclohexyl to cyclopentyl | 177 | 283 |
| B | 14 | Difluoromethyl to trifluoromethyl | 60 | 68 |

Every route edge is a real recorded one-hop edge. The second and third pActivity
values match between routes. After the first assay, the diagnostic exposes only
the next compound on its chosen route. The reward is artificial and hidden
from the model. In reward-A training, the terminal reward is 1 only for a
finished route A. Reward-B training reverses that assignment. Incomplete
routes pay zero. The real potency observations do not enter the reward.

First evaluate the pinned untrained sampler on 64 new seeds, 32 per order.
Within each order, at least 30 choices must be valid and each route must have
at least 30% of valid choices. At least 61 valid choices are required overall.
The gate rejects a policy that mechanically picks the first displayed option,
even when its pooled result looks balanced.

If the gate passes, run two serial ten-update native PPO arms from the exact
same archived untrained weights and optimizer. The final 64 paired evaluations
measure the shift in first structural choice against the untrained sampler.
The target is at least 20 percentage points toward the rewarded route in each
arm. Report the shifts by order as well. This is a local structural test on one
starting compound.

The runner and public observations were checked offline before launch. Read
results/progress.json, results/baseline.json, and results/report.json for live
status, the gate readout, and the final outcome.
