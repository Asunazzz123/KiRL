#!/usr/bin/env bash
# From the KiRL root, pass a mode and an empty output root shared by all arms.
set -euo pipefail
mode=$1
root=$2
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 PYTHONUNBUFFERED=1
trainer=${TRAINER_PYTHON:-/root/autodl-tmp/KiRL/.venv-gpu/bin/python}
mkdir -p "$root"
mkdir "$root/$mode"
shift 2
exec "$trainer" -m torch.distributed.run --standalone --nproc-per-node=2 \
    benchmark/ppo_critic/run.py "$mode" "$root/$mode" --probes "$root/probes" "$@"
