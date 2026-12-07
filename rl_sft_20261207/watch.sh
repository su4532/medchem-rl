#!/bin/bash
# One line per meaningful change across all live medchem work. Live items first;
# finished data collections, finished SFT runs and parked runs are omitted.
R=$HOME/cluster-results/local/medchem-rl
prev=""
while true; do
  cur=""
  for d in $R/sft-20261207/eval-*; do
    [ -f "$d/monitor.json" ] || continue
    s=$(python3 -c "import json;d=json.load(open('$d/monitor.json'));e=d.get('completed_episodes') or 0;print(d.get('status'),str(e//10*10)+'+ep')" 2>/dev/null)
    cur="$cur $(basename $d):[$s];"
  done
  for f in $R/sft-20261207/eval-*/paired/comparison.json; do
    [ -f "$f" ] && cur="$cur RESULT $(basename $(dirname $(dirname $f)))=$(python3 -c "import json;print(round(json.load(open('$f'))['change_pp'],2))")pp;"
  done
  s30=$(python3 -c "import json;d=json.load(open('$R/rtg-followup-20261206/scaling-30pct/monitor.json'));e=d.get('completed_episodes') or 0;print(d.get('status'),str(e//10*10)+'+')" 2>/dev/null)
  [ -f $R/rtg-followup-20261206/scaling-30pct/paired/interruption.json ] && s30="STOPPED:context-overflow"
  cur="$cur 30pct:[$s30];"
  for d in $R/sft-20261207/*/; do
    [ -f "$d/log.jsonl" ] || continue; grep -q '"event": "done"' $d/log.jsonl && continue; [ "$(basename $d)" = run2-oracle-lr3e-5 ] && continue
    n=$(grep -c '"event": "step"' $d/log.jsonl); cur="$cur SFT:$(basename $d)~$((n/10))0st;"
  done
  for d in $R/sft-20261207/*/; do
    [ -f "$d/examples.jsonl" ] && [ ! -f "$d/stats.json" ] && cur="$cur DATA:$(basename $d)~$(( $(grep -c . $d/examples.jsonl)/100 ))00ex;"
  done
  for d in $R/rl-from-sft-20261207/*/; do
    [ -f "$d/progress.json" ] || continue
    s=$(python3 -c "import json;p=json.load(open('$d/progress.json'));b=p.get('best') or {};print(p.get('status'),'g%s'%p.get('completed_groups'),'u%s'%p.get('updates'),'best=%s'%(round(b['validation_recall_percent'],2) if 'validation_recall_percent' in b else '-'))" 2>/dev/null)
    cur="$cur RL:$(basename $d):[$s];"
    [ -f "$d/interruption.json" ] && cur="$cur RL:$(basename $d):INTERRUPTED;"
  done
  hj=$(timeout 25 $HOME/bin/cluster run hyak 'squeue -h -u adshah -n medchem-prep,medchem-vllm -o "%j:%T"; for f in /gscratch/scrubbed/adshah/medchem-vllm/logs/*.out; do [ -f "$f" ] || continue; b=$(basename $f .out); grep -q PREP_DONE $f && echo "$b:DONE"; grep -q PARITY_DONE $f && echo "$b:PARITY_DONE"; grep -qiE "Traceback|error:|FATAL|CANCELLED|OOM" $f && echo "$b:ERR"; done' 2>/dev/null | tr '\n' ' ')
  cur="$cur HYAK:[${hj:-none}];"
  cur="$cur EXPORTS:$(ls $R/sft-20261207/exports/*/export.json 2>/dev/null | wc -l);"
  ch=$(tail -1 $R/sft-20261207/round2-chain.log 2>/dev/null | cut -c1-80)
  [ -n "$ch" ] && cur="$cur CHAIN:$ch;"
  for p in evaluate_sft rl_from_checkpoint "rationalize.py --mode bestofn"; do pgrep -f "$p" >/dev/null || cur="$cur ${p%% *}:gone;"; done
  if [ "$cur" != "$prev" ]; then echo "$(date +%H:%M)$cur"; prev="$cur"; fi
  sleep 60
done
