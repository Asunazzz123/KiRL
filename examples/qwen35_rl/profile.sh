#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${KIRL_RUN:-/root/autodl-tmp/qwen35-4b}
mkdir -p "$root"
output=$(mktemp -d "$root/profile-XXXXXX")
checkpoint_dir=$(mktemp -d /dev/shm/kirl-qwen35-ckpt-XXXXXX)
echo "Profile output: $output"
echo "Checkpoint directory: $checkpoint_dir"
status=0
bash "$here/run.sh" --output "$output" --profile --steps 6 "$@" --checkpoint-dir "$checkpoint_dir" || status=$?
/root/.local/bin/uv run --no-project --python "${KIRL_PROJECT:-/root/autodl-tmp/KiRL}/.venv-gpu/bin/python" \
    python "$here/profile_summary.py" "$output" | tee "$output/summary.csv"
exit "$status"
