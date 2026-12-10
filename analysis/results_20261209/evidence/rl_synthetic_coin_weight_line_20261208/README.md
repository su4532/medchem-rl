# Frozen direction through the Inkling adapter

The endpoints are the FP32 adapters exported immediately before and after one
fresh AdamW step at learning rate 3e-7. Let `B0` be the starting adapter and
`D` the measured parameter difference. Every LoRA A factor stays fixed, so
the change to each effective weight matrix scales linearly with the chosen
fraction of `D`.

The diagnostic scores the original adapter, the full update, and the
original adapter again. It then scores `B0 + a*D` at signed fractions
of 1/16 and 1/4 and a positive fraction of 1/2. Signed pairs estimate the
slope near the original adapter. Reproducing both original endpoint scores
checks the export/import round trip.

The run uses a fresh Tinker training client for each point on the same free
Inkling 2 Mini route. Each client runs forward-only scoring of the exact same
prompt and output token IDs. The full scoring batch contains all 24 original
records and a second request contains one copy of each of the two actions.
No gradients, optimizer steps, or generated samples enter this measurement.

The two original endpoints are loaded from existing external checkpoint
paths. Each intermediate adapter is uploaded to the same Tinker project
with a two-hour expiry. The local manifest records the upload, score, and
adapter hash for each point.

## Measured forward response

| Scale of the measured update | Conditional heads probability |
| ---: | ---: |
| −1/4 | 73.48% |
| −1/16 | 64.50% |
| 0 | 62.89% |
| +1/16 | 70.40% |
| +1/4 | 30.33% |
| +1/2 | 58.57% |
| +1 | 59.41% |

The two scoring batch sizes returned identical log-odds at every point.
Reimporting the original endpoints reproduced their recorded log-odds
exactly. The central difference of heads log-odds per unit of the
measured adapter delta was +2.153 at the 1/16 radius and −3.701 at the
1/4 radius. The linear prediction from the Adam-inferred backward
gradient was +0.04492. These are finite differences. They establish
the size and direction of the score changes on this interval, without
measuring a derivative as the interval tends to zero.

## Attention and expert changes

Keeping only the measured attention update gave **16.56% heads**
(−2.144 heads log-odds). Keeping only the measured expert MLP update gave
**71.60% heads** (+0.397 log-odds). The full update gave 59.41%
(−0.146 log-odds). The full change exceeded the sum of the two separate
log-odds changes by 1.601, so the component effects were strongly
non-additive on this prompt.

The adapters differ only in which subset of the same measured delta is
applied. Their changed coordinate counts sum to the original update's
40,736,796 changed values. The 2-record and 24-record scoring passes
agreed exactly for both components. The attention changes were sufficient
to cause the reversal on this prompt. The experiment does not expose
per-token routing or intermediate activations, so it cannot attribute
the response to a particular kernel or layer operation.
