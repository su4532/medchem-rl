#!/bin/sh
# Tests use synthetic responses and local scores. No Tinker account is needed.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python=${PYTHON:-python3}
# Resolve a relative interpreter before changing folders.
python=$("$python" -c 'import sys;print(sys.executable)')
(
  cd experiments/inkling
  "$python" -m unittest -q test_panel test_results
  "$python" results.py
)
case "${1:-}" in
  "") exit 0 ;;
  --sdk) ;;
  *) echo "usage: scripts/inkling-smoke.sh [--sdk]" >&2; exit 2 ;;
esac
"$python" -m unittest -q harness.tests.test_tinker_ppo harness.tests.test_tinker_rollout_queue
cd experiments/inkling
(cd runs/rl_overfit_p2x3_bonus30_20261206_50updates/operations && "$python" -m unittest -q test_compaction)
(cd runs/rl_eval_p2x3_checkpoint25_confirm80_20261207/source && "$python" -m unittest -q test_confirmation)
(cd runs/post_step_probe && "$python" -m unittest discover -s tests -q)
"$python" run_panel.py check
# Each frozen family has modules with the same names. Keep import paths independent.
for suite in rl_length_pilot_20261225 rl_length_from365_20261225 rl_length_from400_20261226; do
  (cd "runs/$suite" && "$python" -m unittest -q test_cost)
done
(cd runs/research/inkling-repetition-3rlRe3 && "$python" -c 'import test_guard; test_guard.test_guard()')
(cd runs/rl_async_guard_450_20261226 && "$python" -m unittest -q test_drift)
(cd runs/rl_async32_450_20261227 && "$python" -m unittest -q test_drift test_gate)
(cd runs/rl_repeat40_450_20261227 && "$python" -m unittest -q test_drift test_gate test_repeat)
"$python" -m unittest -q test_loop
