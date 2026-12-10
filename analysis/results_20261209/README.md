# Results update — December 9, 2026

This compact snapshot publishes benchmark results, assay-value recall probes,
RORγ/P2X3 training evaluations, transfer checks, and synthetic optimizer
diagnostics that were still local. It preserves recorded evidence from 108
experiment/analysis directories, including explicitly unfinished work. It is
not a claim that 108 experiments completed, a full trace backup, or a live dashboard.

Start with the [complete canonical 50-environment comparison](CANONICAL50.md),
the [experiment inventory](INDEX.md), and [offline verification](verification.json).
The canonical comparison contains 600 episodes: four model conditions, three
rollout seeds, and 50 environments, with a 30% assay allowance including the start.
Mean elite recall is 74.99% for Astra high, 73.87% for Astra low, 48.17% for
Inkling, and 35.56% for Luna low. Every condition starts at 0% recall. The report
shows termination counts and retains acquired-compound scores for protocol
failures and output-limit outcomes. These are descriptive comparisons.

## Training and transfer findings

The metric below is final elite recall: distinct measured exact-valued elites
divided by the full-pool elite set. An elite is within `log10(3)` pActivity units
of the best exact activity, inclusive with the frozen numerical tolerance;
censored values are not exact elite labels. The starting prediction, untrained
policy performance, and trained policy performance are separate quantities.

| Evaluation | Assay allowance | Rollout design | Untrained final recall | Trained final recall | Trained minus untrained | Scope |
| --- | --- | --- | ---: | ---: | ---: | --- |
| [P2X3 checkpoint 25 selection](evidence/output/p2x3-training-curves-20261207/REPORT.txt) | 58 total, including start | 8 selection seeds; 24 elites | 54.17% | 65.63% | +11.46 pp | Selected checkpoint on the training environment; confirmation unfinished |
| [RORγ checkpoint 25](evidence/rl_eval_rorgamma_update25_paired10_20261208/results/report.json) | 29 total, including start | 10 paired seeds; 16 elites | 30.00% | 31.88% | +1.88 pp | 8 selection pairs reused plus 2 added pairs; descriptive 95% interval −8.13 to +10.63 pp |
| [RORγ fixed-history three-assay training](evidence/rl_rorgamma_three_assay_dense_20261209/results/report.json) | 3 new assays after supplied histories | 32 evaluations at each checkpoint, 4 histories | 48.63% | 49.02% | +0.39 pp | 30 updates, one training replicate; same pool, one history reserved for evaluation |
| [Transfer outside the training environment](evidence/output/jesse-2-mini-benchmark50/evaluation-summary.json) | 30% total allowance, including start; per-environment counts retained | 48 paired environments with recorded terminal results, one rollout each | 45.37% | 37.08% | −8.29 pp | Archived untrained baseline; one additional environment context-limited and excluded from this mean |

The transfer evaluation has 49/50 recorded terminal pairs including the training
environment. Of the 48 pairs outside training, 11 improve, 11 tie, and 26 decline.
The trained model has 8 protocol failures and 1 output-limit outcome in this
subset. A separate TLR9 environment reached 65,937 input tokens against a 65,536
context limit after 127 new assays; its partial score remains separate. This
does not support a broad transfer improvement. The small [held-out RORγ](evidence/output/jesse-2-mini-rorgamma-heldout/report.json)
and [CatS/PDE10A probes](evidence/output/jesse-2-mini-unrelated-targets/report.json)
are also preserved with their budgets and termination details.

For the three-assay experiment, the supplied histories already contain elites:
their mean starting recall is 46.875%, so the two policies add approximately
1.76 and 2.15 percentage points within the episode. That comparison must not be
pooled with fresh-start rollouts. The completed [six-assay base-policy pilot](evidence/rl_rorgamma_six_assay_pilot_20261209/results/report.json)
reports 46.875% starting and 50.0% final recall over 64 episodes (+3.125 pp),
with no optimizer updates. The separate 100-update PPO continuation is unfinished.

## Additional completed evidence

- [Astra high versus low at 50% budget](evidence/medchem-rl/output/astra-multihop50-r5to8-comparison-20261207/REPORT.txt):
  20 targets and 8 repeats each; low reaches 78.88% and high 83.07% elite recall,
  both from 0%. This is the historical staged multihop protocol.
- [Rationale-length comparison](evidence/medchem-rl/output/astra-legacy20-rationale1000-20261208/COMPARISON.txt):
  20 matched environments, 4 repeats, 30% allowance; Astra low changes from
  59.93% to 60.14% final recall (+0.21 pp; paired 95% interval −2.12 to +2.43).
  This deliberately reproduces legacy context without protein sequences.
- [Batched assay-value recall audit](evidence/medchem-rl/output/assay-batches-astra-inkling-20261209/analysis/REPORT.txt):
  117 environments, 1,404 completed calls and 14,040 predictions. At ±0.05
  pActivity, sample-weighted structure-conditioned accuracy is 2.76% for Astra
  low and 2.28% for Inkling, versus shuffled controls of 2.56% and 2.01%.
  This probes numeric assay-value recall, not benchmark elite recall, and does
  not establish absence of memorization. The source report retains the
  dependence-aware uncertainty estimates and limitations.
- [Synthetic and route-choice diagnostics](INDEX.md): coin, ABA, XML-copy,
  callback/optimizer, weight-scaling, reward-reversal, structural-reversal,
  ring-contraction and late-prefix experiments. Their task-specific scores
  remain separate from medicinal chemistry elite recall.

## Completion boundaries and provenance

The 50-environment, three-seed canonical subset above is complete. The larger
117-environment roster has uneven third-seed coverage in the captured records;
it must not silently expand the complete-panel denominator. The P2X3 80-pair
confirmation records only 4 completed pairs and 9 completed rollouts. The
optimal/control 20-environment 10% comparison and six-assay PPO continuation
have no final result in this snapshot. Superseded and interrupted runs retain
their original labels. Recorded status files may be stale and are not evidence
that a process is currently running.

The [manifest](manifest.json) maps every copied file to its original workspace
path, byte size, and SHA-256. Evidence bytes are unchanged. Local absolute paths
and links inside copied files remain historical provenance; use the inventory
to navigate the included copies. Frozen run definitions and live state were
not changed. Full source graphs and prepared canonical inputs are already on
`main` via [PR #7](https://github.com/su4532/medchem-rl/pull/7). Other training
results already on the separate [RTG branch](https://github.com/su4532/medchem-rl/tree/codex/rtg-multicampaign-20261202/analysis/rtg_results_20261204)
are not represented as newly discovered results here.

The exporter excludes credentials, model weights, optimizer state, raw model
I/O, token arrays, and live Codex state. Full raw evidence remains in its original
local/archive locations; this snapshot alone is not a standalone raw-action
replay package. The verifier checks all copied hashes, stored elite-count
arithmetic, 600 canonical receipt hashes, historical per-environment macro
averages, and transfer-pair means. It does not reassign original assay labels or
rerun models. No new model calls, training jobs, or remote compute were used.

```sh
python3 analysis/results_20261209/verify.py
```

`export.py /path/to/medchem-llm` documents the evidence selection and refuses to
overwrite an existing manifest. Future results belong in a separately dated
snapshot.
