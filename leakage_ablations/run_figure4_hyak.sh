#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"

provider=${1:-}
phase=${2:-}
case "$provider" in
    qwen)
        : "${QWEN_API_KEY:?Read and export your Allen School API key first}"
        export QWEN_MODEL=internal/Qwen3.6-35B-A3B
        export QWEN_ENDPOINT=https://llmproxy.cs.washington.edu/v1/chat/completions
        settings=(--qwen-max-tokens 16384 --qwen-timeout 300)
        ;;
    inkling)
        : "${TINKER_API_KEY:?Read and export your Tinker API key first}"
        settings=(--inkling-max-tokens 16384 --inkling-timeout 300)
        ;;
    *) echo "Usage: bash run_figure4_hyak.sh {qwen|inkling} {smoke|full}" >&2; exit 2 ;;
esac
case "$phase" in
    smoke|full) ;;
    *) echo "Choose smoke or full." >&2; exit 2 ;;
esac

python -c 'import sys; assert sys.version_info[:2] == (3, 12), "Activate Python 3.12"'
sha256sum -c requests.sha256
limit=$(python -c 'import json; print(len(json.load(open("requests.json", encoding="utf-8"))["requests"]))')
output="results/$provider"
mkdir -p "$output"
exec 9>"$output/.lock"
flock -n 9 || { echo "$provider already has a run in progress" >&2; exit 1; }

common=(python -u -m leakage_ablations.assay_run --provider "$provider"
        --requests requests.json "${settings[@]}")
"${common[@]}" --limit "$limit" --audit-only --output "$output/audit.json"
if [[ "$phase" == smoke ]]; then
    "${common[@]}" --limit 1 --output "$output"
fi

python - "$output" <<'PY'
import json
from pathlib import Path
import sys

from leakage_ablations.assay_requests import parse_answer

receipt_path = Path(sys.argv[1]) / "q00001.receipt.json"
if not receipt_path.is_file():
    sys.exit("Run the one-question smoke test first.")
response = json.loads(receipt_path.read_bytes())["response"]
if parse_answer(response["text"]) is None:
    sys.exit("Smoke failed to return a numeric p_activity. Review its saved receipt before continuing.")
print("Smoke passed: saved one usable reply. The full run can reuse it.")
PY

if [[ "$phase" == full ]]; then
    "${common[@]}" --limit "$limit" --skip-unresolved --output "$output"
fi
