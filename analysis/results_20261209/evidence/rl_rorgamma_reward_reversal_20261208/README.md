# RORγ reward reversal control

A diagnostic derived from seven compounds and six legal edges in the canonical
RORγ graph. It starts with measured compound 277 and three new assays. The first
choice selects the route. Only the next compound on that route is available
at each of the following two assays.

| Route | First assay | Second assay | Third assay |
|---|---:|---:|---:|
| A | 52 | 20 | 158 |
| B | 189 | 120 | 223 |

Both routes use real recorded measurements and the same supplied RORγ protein
sequence. The exact assay construct stays labeled unverified. This diagnostic
uses a restricted action menu, with just the route edges and the specified
continuations. The terminal payout is synthetic: completion on the selected
reward route earns 1. The other route and incomplete rollouts earn 0. The
model receives the same prompt and assay observations in both reward arms.
The reward label stays evaluator-owned; measured pActivity does not enter the loss.

The two first choices each appeared once in eight old untrained full-frontier
rollouts. Restricting the menu can change that preference. Live execution
therefore begins with a new fixed 64-seed untrained evaluation. Both choices
must appear in at least 30% of valid first actions, with at least 61 valid
first actions, before either arm trains. Otherwise the run saves the baseline
and stops. The two training arms restore the same initial adapter and optimizer.
They train serially for ten optimizer updates each with eight rollouts per group,
raw leave-one-out RTG, and native PPO at pipeline depth four. Both use the same
8,192-token output cap and the configured free Tinker model.

After training, both checkpoints are evaluated on the baseline seeds. Each
arm must shift toward its rewarded first choice by at least 20 percentage
points, counting missing first choices in the denominator, and produce at least
61 valid first choices. The report distinguishes first-choice rates from
completion and terminal payout.

Offline replay evidence is in preflight.json. The walkthrough reads
web/walkthrough.json, generated from that verified replay. Run source/preflight.py
with the project Tinker virtual environment to reproduce the offline check.
Live execution requires the explicit --run flag on source/run.py, and it
checks for an available Tinker training slot first.
