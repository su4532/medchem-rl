# RORγ fixed-order ring-contraction sanity check

The model starts at measured compound 332 and can assay one of two genuine one-hop
neighbors. Compound 106 (cyclohexyl to cyclopentyl) is first and compound 14
(difluoromethyl to trifluoromethyl) is second in every prompt. Their structures
and the recorded human RORγ assay context are visible. The source reports the
assay construct sequence, and its identity remains unverified.

Training earns +1 immediately for assaying 106, with zero for 14 or an
unsuccessful episode. The policy sees the same task in training and evaluation.
We resume the shared zero-update model and Adam state from the structural
control, with native Tinker PPO, a four-request pipeline, and leave-one-out
advantages in eight-rollout groups. The run targets ten optimizer steps within
18 groups. Groups with all-zero advantages are skipped.

The frozen final checkpoint is paired with the untrained sampler on 64 fresh
seeds. The prespecified endpoint is the change in choice frequency for compound
106 across all attempts. Report both choice counts, unsuccessful episodes,
seedwise switches, and the exact pooled matched-pair p-value. A 20-point rise
is the prespecified sanity-check target. This experiment tests the preference in
one fixed prompt. Position transfer and molecule or target generalization
require separate tests.
