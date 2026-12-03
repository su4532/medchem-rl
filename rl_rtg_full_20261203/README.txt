Full first-epoch Inkling reward-to-go continuation, December 3, 2026

User authorized full training and removed the small-pilot restriction. This
completes one pass through all 98 eligible training campaigns, eight attempts
per campaign (784 total), including the five groups already committed. It is
not a claim of convergence or an indefinite run. No global wall-time, token,
sample-call, or zero-reward early-stop cap remains. Individual API operations
have a one-hour watchdog and up to three safe restart attempts. The only model
route is free Inkling; nonfree storage or insufficient headroom stops execution.

The previous four-hour pilot saved five verified updates. Its sixth attempt
has no completion receipt. Bootstrap checks frozen source/data/config lineage,
then the coordinator restores the immutable five-update weights AND optimizer
into a fresh client. Uncommitted remote state is discarded. Cached rollouts can
be replayed against that same policy once; this does not apply an update twice
to the restored model. Parent source and artifacts remain intact.

Reward and policy contract are unchanged: per-new-elite reward 1/E, gamma=1,
per-assay chronological return-to-go, leave-one-out baseline, fixed 5% allowance
including start, no STOP, rank16 LoRA, effort0.05, LR1e-5, group size8. Shared
panel remains ../rl_elite_recall_20261201/panel; no test policy calls are automatic.

Runtime improvements:
- Full validation of the saved model BEFORE continuing training.
- Full ten-campaign validation every ten groups and at epoch end; only these
  full scores select the best checkpoint. Three shortest-budget validation
  campaigns are diagnostic probes every two groups, not selection scores.
- Validation campaigns run concurrently under the SAME global eight-call
  semaphore. Each episode has local campaign state; tests check isolation.
- Gradient requests use up to32 active records /262144 input+output tokens.
  Zero-advantage terms are skipped. Every chunk retains the same group loss
  divisor. Gradients accumulate with exactly ONE optimizer step per group,
  only after every likelihood guard passes. CPU equivalence test passes.
  Smaller requests may improve latency, but total speedup is not guaranteed.
- Progress exposes backward chunk and optimizer phases.
- Rolling retention deletes ONLY checkpoints created and registered by THIS
  continuation. It preserves the initial, current, best, and latest two states
  plus corresponding sampling snapshots. Inherited/other-run checkpoints are
  never deleted. This avoids the organization-wide free storage/checkpoint cap.

Dependencies: use ../rl_elite_recall_20261201/README.txt and requirements.live.txt.
On labpc, the tested interpreter is
/home/adityashah/.cache/medchem-recall-sdk-venv/bin/python

Offline checks:
  python -B -m unittest discover -s rl_rtg_full_20261203/source -p 'test_*.py' -v

Prepare a NEW continuation directory on the SAME filesystem (uses hardlinks for
large immutable records, atomic replacements for new writes):
  python -B rl_rtg_full_20261203/source/bootstrap.py --parent /path/to/old/pilot --output /path/to/new/full

Launch detached supervisor with its parent directory:
  python -u rl_rtg_full_20261203/source/monitor.py --output /path/to/new

The monitor loads ~/.config/tinker/api-key without printing it. It writes
monitor.json every15seconds and full/runner.log. It may retry transient service
failures by restoring the last committed optimizer checkpoint into a new
client. Uncommitted attempt receipts are archived before replay. It never
changes source/configs during a live run or switches to a paid model.

Key records: continuation.json, experiment.json, progress.json, usage.json,
operation.json, training/*/credit.json, backward-chunks/, likelihood-audit.json,
owned-checkpoints.json, evaluations/, best.json, report.json, monitor.json.

Timing depends on the free-tier queue, campaign lengths, and request sizes.
One prior large group spent~13minutes sampling and~111minutes on gradient work.
Full epoch has~13408 normal training calls before corrections/failures, plus
validation. Estimate order-of-days until measured chunked throughput is known.
No claim is made that a 5090 or Hyak port would be faster without benchmarking.
