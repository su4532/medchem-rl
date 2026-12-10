#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"

provider=${1:-}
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
    *) echo "Usage: bash run_figure5_hyak.sh {qwen|inkling}" >&2; exit 2 ;;
esac

python -c 'import sys; assert sys.version_info[:2] == (3, 12), "Activate Python 3.12"'
sha256sum -c requests.sha256
output="results/$provider"
mkdir -p "$output"
exec 9>"$output/.lock"
flock -n 9 || { echo "$provider already has a run in progress" >&2; exit 1; }

common=(python -u -m leakage_ablations.assay_run --provider "$provider"
        --requests requests.json "${settings[@]}")
"${common[@]}" --limit 15 --audit-only --output "$output/audit.json"
"${common[@]}" --limit 1 --output "$output"

python - "$output" <<'PY'
import json
from pathlib import Path
import sys

from leakage_ablations.figure5_requests import parse_response

receipt = Path(sys.argv[1]) / "q00001.receipt.json"
reply = json.loads(receipt.read_bytes())["response"]["text"]
parsed = parse_response(reply)
if parsed is None:
    sys.exit("Smoke failed: inspect the first saved receipt before continuing.")
print(f"Smoke passed: saved a valid reply with {len(parsed)} entries. Continuing the 15-call batch.")
PY

"${common[@]}" --limit 15 --skip-unresolved --output "$output"
