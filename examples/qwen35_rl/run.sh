#!/usr/bin/env bash
set -euo pipefail
PROJECT=${KIRL_PROJECT:-/root/autodl-tmp/KiRL}
RUN=${KIRL_RUN:-/root/autodl-tmp/qwen35-4b}
MODEL=${KIRL_MODEL:-/root/models/qwen35-4b-base}
export HF_HOME=/root/models/hf-cache
export HF_DATASETS_CACHE="$RUN/datasets"
export HF_XET_CACHE="$RUN/xet-cache"
export UV_CACHE_DIR=/root/autodl-tmp/uv-cache
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
cd "$PROJECT"
mkdir -p "$RUN/run"
# No model/optimizer checkpoints; all large temporary tensors live in /dev/shm.
/root/.local/bin/uv run --no-project --python "$PROJECT/.venv-gpu/bin/python" \
python -m torch.distributed.run --standalone --nproc_per_node=2 \
    examples/train_grpo_qwen35_4b.py --model "$MODEL" --data "$RUN/train.json" \
    --output "$RUN/run" --rollout-python "$PROJECT/.venv-rollout/bin/python" "$@"
