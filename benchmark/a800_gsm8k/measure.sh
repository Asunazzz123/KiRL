#!/usr/bin/env bash
# Usage: bash measure.sh OUTDIR command [arguments...]
set -eu
out=$1
shift
mkdir -p "$out"
test ! -e "$out/gpu.csv"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,nounits -lms 150 > "$out/gpu.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
date +%s.%N > "$out/start"
rc=0
"$@" > "$out/console.log" 2>&1 || rc=$?
date +%s.%N > "$out/stop"
echo "$rc" > "$out/exit"
exit "$rc"
