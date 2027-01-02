#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
py=/root/autodl-tmp/KiRL/.venv-gpu/bin/python
for name in "$@"; do
    test "$(cat "$name/exit")" = 0
    if [[ ! -s "$name/trace.sqlite" ]]; then
        nsys export --type sqlite --output "$name/trace.sqlite" "$name/$name.nsys-rep" >"$name/export.log" 2>&1
    fi
    "$py" verify_trace.py "$name"
done
