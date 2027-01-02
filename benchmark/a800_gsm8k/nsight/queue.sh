#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec 9>queue.lock
flock -n 9
for name in "$@"; do
    if [[ -e "$name" ]]; then echo "$name already exists"; exit 1; fi
    until nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
        awk '$1>256{busy=1} END{exit (NR!=2 || busy)}'; do sleep 3; done
    bash capture.sh "$name" > "$name.launch" 2>&1 || { echo "$name failed"; exit 1; }
    echo "completed $name"
done
