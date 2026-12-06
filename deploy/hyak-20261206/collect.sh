#!/usr/bin/env bash
set -eu
job=43900548
cluster="$HOME/bin/cluster"
remote=/gscratch/scrubbed/adshah/medchem-rl/hyak-timing-20261206
local_dir="$HOME/cluster-results/hyak/medchem-rl/hyak-timing-20261206"
while true; do
    if state=$("$cluster" run hyak "sacct -X -n -P -j $job -o State" 2>>"$local_dir/monitor.log"); then
        state=${state%%$'\n'*}
        printf '%s %s\n' "$(date -Is)" "$state"
        case "$state" in
            COMPLETED*|FAILED*|TIMEOUT*|CANCELLED*|OUT_OF_MEMORY*|PREEMPTED*|NODE_FAIL*)
                "$cluster" pull hyak "$remote/slurm-$job.log" "$local_dir" || true
                "$cluster" pull hyak "$remote/timing/benchmark.json" "$local_dir" || true
                test "$state" != COMPLETED || test -s "$local_dir/benchmark.json"
                exit
                ;;
        esac
    fi
    sleep 30
done
