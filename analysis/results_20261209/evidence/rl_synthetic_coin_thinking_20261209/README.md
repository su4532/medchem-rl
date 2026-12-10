# Coin choices with generated thinking

Requested December 9, 2026: test whether allowing thinking improves RL on
the coin-choice toy task. Historical experiments remain unchanged.

The initial eight-sample probe used the original balanced coin prompt and
the same effort 0.05. All eight completions contained reasoning and chose A.
This probe verifies the treatment but does not establish learnability.

## Prespecified comparison

Screen the original 16 wordings with the untrained starting checkpoint.
Each receives eight reasoning-enabled samples and direct A/B likelihoods.
Eligibility requires at least two samples of each letter, no invalid answers,
reasoning in at least 75% of samples, direct conditional heads probability
between 15% and 85%, and at least 90% direct token mass on A/B. Choose the
eligible prompt closest to balanced in both modes. This selection uses no
trained results. Screen samples are excluded from training and evaluation.

For the selected prompt, compare direct one-token generation with the native
completion path, which can generate thinking and then its final answer.
Keep the same effort conditioning, public messages, initial LoRA weights,
Adam state, temperature 1, native PPO, learning rate 3e-5, fixed divisor
16,384, clipping [0.8, 1.2], 24-record backward chunk limit, and native
request pipeline depth four.

Each mode collects four mixed, all-valid groups of eight from at most twelve
groups, matching the original control's selection rule. Reuse its exact 32
completions for separate reward-A and reward-B arms, restoring the shared
initial weights and optimizer for each arm. The target is evaluator-owned.
One leave-one-out advantage is applied to every generated token, including
thinking in that condition; prompt tokens have zero weight. One optimizer
step is taken per arm, regardless of whether it improves the policy.

Evaluate the untrained policy and each trained arm on the same 128 separate
seeds within each mode. Report rewarded-choice frequency before and after,
signed percentage-point change, paired discordant counts, exact McNemar p,
invalid outputs, and observed thinking lengths. Evaluation is unfiltered.
Token-cap endings are reported separately; they never count as valid choices.
For the direct condition, also score exact A/B probabilities.

This tests the combined effect of allowing and training on thinking; it does
not separate reasoning content from extra tokens or different gradient
contributions. There is one optimizer realization per cell, so paired
evaluation uncertainty does not estimate variation across training runs.

## Storage and execution

At preflight the free account had 100 saved checkpoints. Use the SDK's
ephemeral immutable sampler snapshots for evaluation. No historical
checkpoint is deleted or changed and no paid storage is enabled. Save a
seven-day optimizer checkpoint only if sufficient space becomes available;
otherwise retain raw samples, likelihoods, gradients/optimizer receipts,
session IDs and sampler handles locally, documenting the lack of persistent
post-update weights. Do not replay an interrupted optimizer arm automatically.

Run from the project root using `.venv-tinker/bin/python`:

```sh
.venv-tinker/bin/python rl_synthetic_coin_thinking_20261209/run.py
.venv-tinker/bin/python rl_synthetic_coin_thinking_20261209/run.py --screen
.venv-tinker/bin/python rl_synthetic_coin_thinking_20261209/run.py --run
```

The first command verifies valid answers, rejects malformed/truncated
completions, and checks exact token/advantage alignment without model calls.
All public prompts contain only the two task messages plus renderer effort
conditioning. No global/project instructions are supplied to the model.

Provider references checked December 9, 2026:
[free model pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/),
[thinking effort](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/),
[checkpoint storage](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/).

## Execution amendment

The first attempt reached backward computation but failed while serializing
its response: `ForwardBackwardOutput` is a dataclass, not a Pydantic model.
The exception occurred inside the first backward-result callback, before
`native.guarded_update` could call the optimizer. Its source, log and receipts
remain under the original paths.

`execution_v2/run.py` changes only result serialization to use the existing
provider `json_value` helper and uses a new output directory. It restores
the same initial weights and Adam and links to the exact saved training and
baseline records. Its amendment receipt records both source hashes and the
basis for retrying. A local dataclass/tensor serialization check passed.
Continue with `execution_v2/run.py --run`, then recompute raw-outcome results
using `analyze.py`. The completed report will be under `execution_v2/results`.

## One-step result

All four optimizer updates completed. In each case the returned training
log-probabilities matched the saved sampling probabilities exactly (maximum
absolute difference zero). All 128 thinking-enabled baseline and evaluation
responses contained reasoning and a valid final letter. Direct generation
had five invalid baseline outputs, two after reward-A, and three after
reward-B. Rewarded-choice rates below include invalid outputs as failures.

| Mode | Rewarded choice | Starting successes / 128 | Final successes / 128 | Change, percentage points | Paired exact p |
| --- | --- | ---: | ---: | ---: | ---: |
| Thinking | Heads | 88 | 80 | -6.25 | 0.322 |
| Thinking | Tails | 40 | 52 | +9.375 | 0.141 |
| Direct | Heads | 82 | 85 | +2.344 | 0.250 |
| Direct | Tails | 41 | 41 | 0 | 1.000 |

These one-step results do not establish a benefit from thinking. Douglas
requested a longer training comparison before interpreting them; see the
separate `rl_synthetic_coin_thinking_multistep_20261209` follow-up. Exact raw
outcome checks, Wilson intervals and source hashes are in
`execution_v2/results/analysis.json`. No persistent trained checkpoints were
created because free storage remained at its checkpoint-count limit.
