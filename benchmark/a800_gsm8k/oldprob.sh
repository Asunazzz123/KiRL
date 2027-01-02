#!/usr/bin/env bash
# Run in a disposable copy of the benchmark and its KiRL training tree.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c <<<"95867fffcc5474fc172ca6eb9eed3be790be42cc1b7e077af741fe62815481d4  train.jsonl"
run_pair_member() {
    local algo=$1 mode=$2 dir="$PWD/$2/kirl_$1"
    local -a flags=()
    [[ "$mode" == on ]] && flags+=(--recompute-old-log-probs)
    test ! -e "$dir"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
        awk '$1>256{busy=1} END{exit (NR!=2 || busy)}'
    echo "$(date -Is) start $algo $mode"
    bash measure.sh "$dir" bash kirl.sh "$algo" "$dir" "${flags[@]}"
    echo "$(date -Is) complete $algo $mode"
}
run_pair_member grpo on
run_pair_member grpo off
run_pair_member ppo off
run_pair_member ppo on
