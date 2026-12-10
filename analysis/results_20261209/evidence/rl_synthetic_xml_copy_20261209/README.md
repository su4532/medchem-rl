# XML integer copy positive control

This run adapts Berkeley CS 185/285's `format_copy` exercise to the
project's free Inkling 2 Mini native PPO trainer. The model copies a
given integer into an XML answer. The reward is +1 for the correct
number parsed from the answer, +0.2 for an answer block, and +0.1 for
strict answer-only formatting. The upstream parser and license are
recorded with a pinned source digest in `reward-provenance.json`.

The run first screens the original Berkeley wording. If starting
performance is near a ceiling or floor, it screens equivalent prompts
that allow two formats and chooses one with a mix of reward outcomes.
The full prompt and its calibration are stored in `results/selection.json`.
The calibration integers, training integers and 64 held-out test
integers are sampled without overlap.

The initial screening pass included Inkling's end-of-message and
end-of-sampling markers in the decoded strings. The corrected scorer
strips only those terminal token IDs from the visible response.
Training uses the original sampled IDs and log probabilities. The
original records are in `results/raw-suffix-screen/`, and the corrected
screen was computed from those same samples before training.

The target is 12 optimizer updates. Each batch draws eight rollouts for
each of four separate integer prompts. Group rewards use the existing
leave-one-out baseline. Nonzero group gradients use the existing
16,384 divisor and are averaged over mixed groups. The experiment uses
the normal rank-8 attention and expert adapters, native PPO with
0.8–1.2 clipping and AdamW at 1e-5. The answer marker is prefilled,
as in the three-letter control. Rollout groups come from fixed,
ephemeral sampling snapshots. Periodic saved state includes Adam.

The primary metric is a correct number in strict answer-only XML.
Before and after training, the evaluator scores the same 64 held-out
integers and sampling seeds, together with number and format metrics.

## Mixed-reward follow-up

The first run completed two updates, then drew two batches with no
within-group reward variation. It went from 6/64 to 10/64 exact XML
copies on held-out integers. All exact XML copies in both evaluations
were for negative integers.

`mixed_run.py` starts a separate run from the same initial weights and
Adam state. It uses five negative integers whose untrained traces
contained at least two XML successes and two other outputs in a group
of eight. It samples four of those integers per batch and uses the
same selected prompt, reward and PPO code. The follow-up targets eight
updates at 3e-6 and pairs its final evaluation with the exact same
64 held-out baseline samples. None of its training integers are in
that held-out set.

Tinker closed the first follow-up client after its checkpoint at update
four. The second client restored that checkpoint with Adam and completed
updates five through eight. The free-storage preflight at 99 checkpoints
stopped the final save, which would have required a trainer state and a
sampler snapshot. Tinker rejected reopening the temporary update-seven
sampler after session closure. Logs and checkpoints are recorded under
`results/mixed-training/`.

The read-only forward evaluation scores the canonical XML answer and
the canonical plain integer on the same 64 held-out prompts. At the
saved update-four state, the mean exact XML sequence probability rose
from **10.36% to 23.39%**. For the 33 negative integers it rose from
20.01% to 45.22%. For the 31 positive integers it remained below 0.2%.
This metric uses teacher-forced log probabilities, including the
normal end markers. It is distinct from sampled exact-match frequency.

The answer prefix starts in visible-answer mode. The generated trace
audit found one thinking block in the original run's final evaluation,
after the model gave a plain integer and closed the answer. There were
no thinking markers in the 320 recorded follow-up samples. See
`results/reasoning-audit.json`.
