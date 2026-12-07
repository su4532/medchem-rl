#!/bin/bash
# Emit one line whenever a watched medchem job changes state.
R=$HOME/cluster-results/local/medchem-rl
prev=""
while true; do
  cur=""
  for d in $R/sft-20261207/*/; do
    [ -f "$d/log.jsonl" ] || continue
    n=$(grep -c '"event": "step"' "$d/log.jsonl" 2>/dev/null)
    ep=$(grep '"event": "epoch"' "$d/log.jsonl" 2>/dev/null | tail -1 | python3 -c 'import sys,json;l=sys.stdin.read().strip();print("" if not l else "epoch%s nll=%.4f"%(json.loads(l)["epoch"],json.loads(l)["heldout_nll"]))' 2>/dev/null)
    done_=$(grep -c '"event": "done"' "$d/log.jsonl" 2>/dev/null)
    err=$(grep -ciE "traceback|error|killed" "$d/stdout.log" 2>/dev/null)
    cur="$cur SFT:$(basename $d) steps=$n $ep done=$done_ err=$err;"
  done
  for d in $R/rtg-followup-20261206 $R/rtg-followup-20261206/early-scaling-check $R/rtg-followup-20261206/early-scaling-check/extension $R/rtg-followup-20261206/scaling-30pct $R/sft-20261207/eval-*; do
    [ -f "$d/monitor.json" ] || continue
    s=$(python3 -c "import json;d=json.load(open('$d/monitor.json'));print(d.get('status'),d.get('phase',''),d.get('completed_episodes',''))" 2>/dev/null)
    cur="$cur $(basename $d):[$s];"
  done
  for f in $R/sft-20261207/eval-*/paired/comparison.json $R/rtg-followup-20261206/*/paired/comparison.json $R/rtg-followup-20261206/*/extension/combined-comparison.json; do
    [ -f "$f" ] || continue
    cur="$cur RESULT:$f=$(python3 -c "import json;print(round(json.load(open('$f'))['change_pp'],2))" 2>/dev/null);"
  done
  if [ "$cur" != "$prev" ]; then echo "$(date +%H:%M) $cur"; prev="$cur"; fi
  sleep 60
done
