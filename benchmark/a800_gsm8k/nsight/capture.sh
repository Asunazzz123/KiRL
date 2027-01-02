#!/bin/bash
# Start this file from a new sampling directory directly under rlbench.
set -euo pipefail
cd "$(dirname "$0")"
export BASE="$(dirname "$PWD")"
export NSYS_NVTX_PROFILER_REGISTER_ONLY=0
export STEPS=3
name=${1:?pass framework_algorithm}
out="$PWD/$name"
mkdir "$out"
algo=${name#*_}
case "$name" in
    kirl_grpo|kirl_ppo)
        cmd=(bash kirl.sh "$algo" "$out" --steps 3)
        if [[ "${RECOMPUTE_OLD_LOG_PROBS:-0}" == 1 ]]; then cmd+=(--recompute-old-log-probs); fi;;
    verl_grpo|verl_ppo) cmd=(bash verl/run.sh "$algo" "$out");;
    slime_grpo) cmd=(bash slime/run.sh grpo "$out" 3);;
    slime_ppo) cmd=(bash mega/run.sh "$out" 3);;
    *) exit 2;;
esac
nvidia-smi --query-gpu=timestamp,index,uuid,name,memory.used --format=csv > "$out/devices.csv"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>256{busy=1} END {exit (NR!=2 || busy)}'
date -Is
nsys --version
echo "$name"
nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,process_name,used_memory --format=csv,nounits -lms 500 > "$out/processes.csv" &
watcher=$!
trap 'kill "$watcher" 2>/dev/null || true' EXIT
bash "$BASE/measure.sh" "$out" nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=nvtx --nvtx-capture='GSM8K_CAPTURE@*' --capture-range-end=stop --kill=none \
  --wait=primary --output="$out/$name" "${cmd[@]}"
test -s "$out/$name.nsys-rep"
date -Is
