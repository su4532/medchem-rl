#!/bin/bash
# Emit a line only on meaningful medchem job state changes (not every episode tick).
R=$HOME/cluster-results/local/medchem-rl
prev=""
while true; do
  cur=""
  for d in $R/sft-20261207/*/; do
    b=$(basename "$d")
    if [ -f "$d/log.jsonl" ]; then
      n=$(grep -c '"event": "step"' "$d/log.jsonl" 2>/dev/null)
      ep=$(grep '"event": "epoch"' "$d/log.jsonl" 2>/dev/null | tail -1 | python3 -c 'import sys,json;l=sys.stdin.read().strip();print("" if not l else "ep%s/nll=%.4f"%(json.loads(l)["epoch"],json.loads(l)["heldout_nll"]))' 2>/dev/null)
      fin=$(grep -c '"event": "done"' "$d/log.jsonl" 2>/dev/null)
      cur="$cur SFT:$b~$((n/10))0steps $ep $([ "$fin" -gt 0 ] && echo DONE);"
    fi
    if [ -f "$d/examples.jsonl" ]; then
      k=$(grep -c . "$d/examples.jsonl" 2>/dev/null)
      cur="$cur DATA:$b~$((k/100))00ex $([ -f "$d/stats.json" ] && echo COLLECTED);"
    fi
    e=$(grep -ciE "traceback|killed|No such file|RuntimeError" "$d/stdout.log" 2>/dev/null)
    [ "${e:-0}" -gt 0 ] && cur="$cur ERR:$b;"
  done
  for d in $R/rtg-followup-20261206 $R/rtg-followup-20261206/early-scaling-check $R/rtg-followup-20261206/early-scaling-check/extension $R/rtg-followup-20261206/scaling-30pct $R/sft-20261207/eval-*; do
    [ -f "$d/monitor.json" ] || continue
    s=$(python3 -c "import json;d=json.load(open('$d/monitor.json'));print(d.get('status'),d.get('phase',''))" 2>/dev/null)
    cur="$cur $(basename $d):[$s];"
  done
  for f in $R/sft-20261207/eval-*/paired/comparison.json $R/rtg-followup-20261206/*/paired/comparison.json $R/rtg-followup-20261206/*/extension/combined-comparison.json; do
    [ -f "$f" ] || continue
    cur="$cur RESULT $(echo $f | sed "s|$R/||")=$(python3 -c "import json;print(round(json.load(open('$f'))['change_pp'],2))" 2>/dev/null)pp;"
  done
  # Hyak jobs (state only; log markers for completion/failure)
  hj=$(timeout 25 $HOME/bin/cluster run hyak 'squeue -h -u adshah -n medchem-prep,medchem-vllm -o "%j:%T"; for f in /gscratch/scrubbed/adshah/medchem-vllm/logs/*.out; do [ -f "$f" ] || continue; b=$(basename $f .out); grep -q PREP_DONE $f && echo "$b:DONE"; grep -q PARITY_DONE $f && echo "$b:PARITY_DONE"; grep -qiE "Traceback|error:|FATAL|CANCELLED|OOM" $f && echo "$b:ERR"; done' 2>/dev/null | tr '\n' ' ')
  [ -n "$hj" ] && cur="$cur HYAK:[$hj];"
  ex=$(ls $R/sft-20261207/exports/*/export.json 2>/dev/null | wc -l)
  cur="$cur EXPORTS:$ex;"
  ch=$(tail -1 $R/sft-20261207/round2-chain.log 2>/dev/null | cut -c1-90)
  [ -n "$ch" ] && cur="$cur CHAIN:$ch;"
  if [ "$cur" != "$prev" ]; then echo "$(date +%H:%M) $cur"; prev="$cur"; fi
  sleep 60
done
