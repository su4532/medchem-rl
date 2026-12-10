# Fixed-batch coin PPO step-size probe

Each trial restores the same weights and Adam state, reuses the same 24 saved
one-token decisions with the heads reward, and runs one native PPO backward
request and one optimizer step. The only varied optimizer setting is the
learning rate: 3e-6, 3e-7, or 3e-8. The model is the existing free Inkling 2
Mini route.

The training client scores the exact heads and tails tokens on the same
24-record shape before and after the step. The second score is recorded before
the sampler export. Two independent requests score the exported sampler.
Report heads log-odds as log P(A) minus log P(B), along with the corresponding
probability conditional on those two tokens.

A reversal already on the training client places it before sampler export.
Agreement with the exported sampler checks the export-and-scoring path for
these trials. A smaller step moving in the expected direction is consistent
with overshoot. Because trials use separate training clients, any change in
direction across step sizes also needs a repeatability control.

The follow-up controls score the training client after backward and again
after Adam. The zero-learning-rate trial checks whether either operation
changes the policy when the parameter step should be zero. The fresh-Adam
trial loads the same weights without the stored Adam state. The signed
cross-entropy trial uses the same Adam state and the exact on-policy
log-probability gradient as PPO at ratio one. It removes the PPO-specific
loss calculation while preserving the batch shape and signed token weights.
The two nonzero controls use 3e-7 if that sweep arm lost more than 0.01
heads log-odds, with 3e-6 as the fallback.

Run the offline input check with `run.py` and the live probe with
`run.py --run` using the existing project Tinker environment. The runner
checks frozen source hashes and writes trials under `results/`.

## Step-size results

The common starting probability was 62.89%. Each training-side value
matched the exported sampler's value exactly.

| Adam learning rate | Heads after one step | Change in heads log-odds |
| --- | --- | --- |
| 3e-6 | 31.04% | -1.32548 |
| 3e-7 | 17.79% | -2.05782 |
| 3e-8 | 70.40% | +0.33890 |

The zero-rate control returned 62.89% before backward, after backward,
and after the optimizer call. The complete per-trial evidence is in
`results/report.json` and `results/controls/`. The offline wire audit
checked the serialized token IDs, behavior log probabilities, signed
advantages, clipping thresholds, and Adam learning rates.

At 3e-7, fresh Adam with native PPO moved heads from 62.89% to 30.51%.
Restored Adam with signed cross-entropy moved heads to 28.91%.
Both controls preserved the starting score until the optimizer step.
The signed cross-entropy loss reported by Tinker was -0.00021150828,
matching the analytical value of -0.00021150827.

## Adapter comparison

A separate fresh-Adam step at 3e-7 moved heads from 62.89% to 59.41%.
Of 91,152,384 exported FP32 adapter values, 40,736,796 changed. The
largest individual change was 2.99997e-7. Every coordinate was within
the first-step AdamW bound with zero weight decay.

Inverting the first-step AdamW formula for the changed weights recovered
a gradient norm of 0.0388074, within 0.017% of the reported 0.0388139.
If that gradient were the derivative of the scored policy, its first-order
prediction for the measured step would be +0.04492 heads log-odds.
The forward pass measured -0.14640. This comparison checks the consistency
of the optimizer arithmetic and local linear prediction. It leaves open
whether the discrepancy comes from an approximate backward gradient or
from the forward response over the finite step.

The adapter report and raw before/after tensors are in
`results/weight_probe/`. Its temporary Tinker exports expire after two hours.
