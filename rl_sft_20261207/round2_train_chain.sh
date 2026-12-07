#!/bin/bash
# When RAFT round-2 collection finishes: merge its data and continue SFT from the
# round-1 (epoch-1) checkpoint for one epoch, then auto-launch nothing else.
set -u
R=$HOME/cluster-results/local/medchem-rl/sft-20261207
PY=$HOME/.cache/medchem-recall-sdk-venv/bin/python
cd $HOME/projects/medchem-rl
while [ ! -f $R/bestofn-r2/stats.json ]; do
  pgrep -f "rationalize.py --mode bestofn" >/dev/null || { echo "r2 collector died without stats.json"; exit 1; }
  sleep 60
done
echo "r2 collected: $(cat $R/bestofn-r2/stats.json | head -c 300)"
: > $R/empty.jsonl
$PY rl_sft_20261207/merge_data.py --drop-self-imitation --rejection $R/empty.jsonl --bestofn $R/bestofn-r2/examples.jsonl --out $R/oracle-data-r2 | tail -12
OUT=$R/run4-raft-r2; mkdir -p $OUT
echo "training round 2 from epoch-1 state"
exec $PY -u rl_sft_20261207/train_sft.py --data $R/oracle-data-r2 --out $OUT \
  --init-state tinker://0da2f171-f0e7-5c38-b9e9-7a4fb87fdc4a:train:0/weights/sft-epoch1 \
  --lr 2e-5 --epochs 1 --batch 24 --token-budget 60000 >> $OUT/stdout.log 2>&1
