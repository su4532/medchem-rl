#!/bin/bash
# Overnight chain: wait for the round-1 validation to finish, then start RAFT
# round 2 (resample from the round-1 checkpoint, re-filter, collect).
# Collection only samples; it does not hold a training client.
set -u
R=$HOME/cluster-results/local/medchem-rl/sft-20261207
PY=$HOME/.cache/medchem-recall-sdk-venv/bin/python
CMP=$R/eval-run3-ep1/paired/comparison.json
SAMPLER=$($PY - "$R/run3-oracle-full/log.jsonl" <<'E'
import json,sys
for l in open(sys.argv[1]):
    r=json.loads(l)
    if r.get('event')=='epoch' and r.get('epoch')==1: print(r['sampler']); break
E
)
[ -z "$SAMPLER" ] && { echo "chain: no epoch-1 sampler, aborting"; exit 1; }
while [ ! -f "$CMP" ]; do sleep 120; done
echo "chain: round-1 validation complete -> $($PY -c "import json;d=json.load(open('$CMP'));print('%.2f pp (base %.2f, sft %.2f)'%(d['change_pp'],d['base']['mean_elite_recall_percent'],d['selected']['mean_elite_recall_percent']))")"
OUT=$R/bestofn-r2
[ -f "$OUT/stats.json" ] && { echo "chain: round-2 data already collected"; exit 0; }
mkdir -p $OUT
echo "chain: starting RAFT round-2 collection from $SAMPLER"
exec $PY -u $HOME/projects/medchem-rl/rl_sft_20261207/rationalize.py \
  --mode bestofn --model-path "$SAMPLER" --out "$OUT" \
  --states 2500 --samples 8 --concurrency 24 >> $OUT/stdout.log 2>&1
