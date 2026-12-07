#!/bin/bash
#SBATCH -J medchem-vllm
#SBATCH -A cse
#SBATCH -p ckpt-all
#SBATCH --gres=gpu:h200:1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 02:00:00
#SBATCH -o /gscratch/scrubbed/adshah/medchem-vllm/logs/spike-%j.out
# Feasibility: serve base Inkling-2-Mini + our LoRA on one H200, then check
# logprob parity against Tinker on identical token sequences.
set -uo pipefail
W=/gscratch/scrubbed/adshah/medchem-vllm
SIF=$W/containers/vllm-nightly.sif
export HF_HOME=$W/hf VLLM_CACHE_ROOT=$W/vllm-cache XDG_CACHE_HOME=$W/xdg-cache
mkdir -p $VLLM_CACHE_ROOT $XDG_CACHE_HOME
nvidia-smi --query-gpu=name,memory.total --format=csv
RUN="apptainer exec --nv -B /gscratch $SIF"
start() {  # $@ extra args
  $RUN vllm serve $W/hf/Inkling-2-Mini --served-model-name base --port 8000 \
     --max-model-len 32768 --gpu-memory-utilization 0.9 "$@" > $W/logs/server-$SLURM_JOB_ID.log 2>&1 &
  SPID=$!
  for i in $(seq 1 180); do
    curl -sf localhost:8000/health >/dev/null && return 0
    kill -0 $SPID 2>/dev/null || return 1
    sleep 10
  done; return 1
}
if start --enable-lora --max-lora-rank 16 --lora-modules sft_epoch1=$W/adapters/oracle-sft-epoch1; then
  echo "LORA_SERVE_OK"; MODELS="base=base,sft_epoch1=sft_epoch1"
else
  echo "LORA_SERVE_FAILED"; tail -40 $W/logs/server-$SLURM_JOB_ID.log
  kill $SPID 2>/dev/null; sleep 5
  if start; then echo "BASE_SERVE_OK"; MODELS="base=base"; else echo "BASE_SERVE_FAILED"; tail -60 $W/logs/server-$SLURM_JOB_ID.log; exit 1; fi
fi
$RUN python3 $W/parity_client.py $W/tinker_reference.json http://localhost:8000 $W/logs/parity-$SLURM_JOB_ID.json "$MODELS"
echo PARITY_DONE
kill $SPID 2>/dev/null
