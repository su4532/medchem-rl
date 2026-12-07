#!/bin/bash
# Wait for a named SFT epoch checkpoint, then launch its paired validation eval once.
# usage: auto_eval.sh <run-dir> <epoch> <eval-dir> [seeds]
set -u
RUN=$1; EPOCH=$2; EVAL=$3; SEEDS=${4:-23261501,23261502,23261503,23261504,23261505}
PY=$HOME/.cache/medchem-recall-sdk-venv/bin/python
[ -d "$EVAL" ] && [ -f "$EVAL/paired/plan.json" ] && { echo "eval already started"; exit 0; }
while true; do
  line=$($PY - "$RUN/log.jsonl" "$EPOCH" <<'E'
import json,sys
try: rows=[json.loads(l) for l in open(sys.argv[1])]
except Exception: rows=[]
for r in rows:
    if r.get('event')=='epoch' and str(r.get('epoch'))==sys.argv[2]:
        print(r['state'],r['sampler']); break
E
)
  [ -n "$line" ] && break
  sleep 60
done
set -- $line
echo "launching eval of $1"
mkdir -p "$EVAL"
exec $PY -u $HOME/projects/medchem-rl/rl_sft_20261207/evaluate_sft.py \
  --selected "$1" --selected-sampler "$2" --out "$EVAL" --seeds "$SEEDS" \
  >> "$EVAL/stdout.log" 2>&1
