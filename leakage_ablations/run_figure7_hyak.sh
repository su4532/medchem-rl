#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"

provider=${1:-}
shift || true
case "$provider" in
    qwen) : "${QWEN_API_KEY:?Read and export your Allen School API key first}" ;;
    inkling) : "${TINKER_API_KEY:?Read and export your Tinker API key first}" ;;
    *) echo "Usage: bash run_figure7_hyak.sh {qwen|inkling} [--retry-interrupted]" >&2; exit 2 ;;
esac

python -c 'import sys; assert sys.version_info[:2] == (3, 12), "Activate Python 3.12"'
sha256sum -c bundles.sha256
output="results/$provider"
mkdir -p "$output"
exec 9>"$output/.lock"
flock -n 9 || { echo "$provider already has a run in progress" >&2; exit 1; }

base=(python -u -m leakage_ablations.figure7_batch)
args=(--bundles bundles --provider "$provider" --output "$output")
if [[ ! -f "$output/audit.json" ]]; then
    "${base[@]}" audit "${args[@]}"
fi
"${base[@]}" run "${args[@]}" "$@"
