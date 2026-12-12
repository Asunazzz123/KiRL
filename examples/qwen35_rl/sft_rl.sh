#!/usr/bin/env bash
# Run each optimizer's SFT and RL in order on the same pair of GPUs.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${KIRL_RUN:-/root/autodl-tmp/qwen35-4b}
model=${KIRL_MODEL:-/root/models/qwen35-4b-base}
uv=${KIRL_UV:-/root/.local/bin/uv}
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export UV_CACHE_DIR=/root/autodl-tmp/uv-cache
export HF_HOME="$root/hf-cache" HF_HUB_OFFLINE=1
mkdir -p "$root"
log=$(mktemp -d "$root/sft-rl-XXXXXX")
ckpt=$(mktemp -d /dev/shm/kirl-sft-rl-XXXXXX)
run_id=${log##*/}
echo "Logs: $log"
echo "Model exports: $ckpt"
launch=("$uv" run --no-project --python .venv-gpu/bin/python python -m torch.distributed.run --standalone --nproc_per_node=2)
cpu=("$uv" run --no-project --python .venv-gpu/bin/python python)
trap 'printf "%s\n" "$?" > "$log/exitcode"' EXIT

"${cpu[@]}" - "$root/gsm8k-train.jsonl" "$log" <<'PY'
import hashlib
import json
from pathlib import Path
import random
import sys

source, output = map(Path, sys.argv[1:])
content = source.read_bytes()
rows = [json.loads(line) for line in content.splitlines() if line.strip()]
if len(rows) < 10 or len({row["question"] for row in rows}) != len(rows):
    raise ValueError("Expected a unique-question GSM8K training set")
random.Random(42).shuffle(rows)
cut = len(rows) * 4 // 5
for name, part in (("sft", rows[:cut]), ("rl", rows[cut:])):
    (output / f"{name}.json").write_text(json.dumps(part))
(output / "data-manifest.json").write_text(json.dumps(
    {"source_sha256": hashlib.sha256(content).hexdigest(), "seed": 42,
     "sft_rows": cut, "rl_rows": len(rows) - cut}, indent=2))
PY

wait_for_rollout() {
    local deadline=$((SECONDS + 10800))
    until "$uv" run --no-project --python .venv-rollout/bin/python python \
        -c 'from vllm import LLM; import torch; assert torch.cuda.device_count() == 2' \
        > "$log/rollout-import.log" 2>&1; do
        if (( SECONDS >= deadline )) || ! pgrep -f '/uv pip install.*[.]venv-rollout' >/dev/null; then
            cat "$log/rollout-import.log" >&2
            return 1
        fi
        sleep 20
    done
}

failures=0
for mode in fullgpu cpu-offload; do
    mkdir -p "$log/$mode/sft" "$log/$mode/rl" "$ckpt/$mode/sft" "$ckpt/$mode/rl"
    echo "Starting $mode SFT"
    if ! "${launch[@]}" -m examples.qwen35_rl.sft --model "$model" --data "$log/sft.json" \
        --output "$log/$mode/sft" --checkpoint "$ckpt/$mode/sft" --run-id "$run_id" \
        --optimizer "$mode" --steps "${SFT_STEPS:--1}" > "$log/$mode/sft/train.log" 2>&1; then
        echo "$mode SFT failed. See $log/$mode/sft/train.log" >&2
        failures=1
        continue
    fi
    echo "Waiting for $mode rollout runtime"
    if ! wait_for_rollout; then
        failures=1
        continue
    fi
    echo "Starting $mode RL"
    if ! "${launch[@]}" examples/train_grpo_qwen35_4b.py --model "$ckpt/$mode/sft" \
        --data "$log/rl.json" --output "$log/$mode/rl" --checkpoint-dir "$ckpt/$mode/rl" \
        --sft-run-id "$run_id" --optimizer "$mode" --steps "${RL_STEPS:--1}" \
        --completion-tokens "${COMPLETION_TOKENS:-256}" --rollout-python "$PWD/.venv-rollout/bin/python" \
        --profile > "$log/$mode/rl/train.log" 2>&1; then
        echo "$mode RL failed. See $log/$mode/rl/train.log" >&2
        failures=1
    fi
    if ! "${cpu[@]}" examples/qwen35_rl/profile_summary.py "$log/$mode/rl" > "$log/$mode/rl/summary.csv"; then
        failures=1
    fi
done
exit "$failures"
