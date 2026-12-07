#!/bin/bash
# labpc-side waiter: submit the H200 spike once container + weights exist on Hyak.
# Re-submits the container pull if the original prep job ended without a .sif.
W=/gscratch/scrubbed/adshah/medchem-vllm
H="$HOME/bin/cluster run hyak"
repulled=0
while true; do
  st=$(timeout 60 $H "test -f $W/containers/vllm-nightly.sif && echo SIF; test -f $W/hf/Inkling-2-Mini/config.json && grep -q PREP_DONE $W/logs/download-*.out && echo WEIGHTS; squeue -h -u adshah -n medchem-prep -o %i | wc -l" 2>/dev/null)
  echo "$(date +%H:%M) $(echo $st | tr '\n' ' ')"
  if echo "$st" | grep -q SIF && echo "$st" | grep -q WEIGHTS; then
    timeout 60 $H "cd $W && sbatch spike.slurm" && exit 0
  fi
  jobs_left=$(echo "$st" | tail -1)
  if ! echo "$st" | grep -q SIF && [ "$jobs_left" = "0" -o "$jobs_left" = "1" ] && [ $repulled -eq 0 ]; then
    if ! timeout 60 $H "squeue -h -j 43910461 -o %T" 2>/dev/null | grep -q RUNNING; then
      echo "prep job gone without .sif -> resubmitting pull"
      timeout 60 $H "cd $W && sed -e 's/^python3 -m venv.*//' -e 's/^HF_HOME=.*hf download.*//' prep.slurm > pull.slurm && sbatch pull.slurm"
      repulled=1
    fi
  fi
  sleep 120
done
