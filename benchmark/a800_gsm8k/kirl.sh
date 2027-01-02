#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/kirl"
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
trainer=/root/autodl-tmp/KiRL/.venv-gpu/bin/python
# Only run on a benchmark copy. Avoid using cached KV from the previous policy.
sed -i 's/"enable_prefix_caching": True/"enable_prefix_caching": False/' kirl/engine/inference/vllm_ipc.py
exec "$trainer" -m torch.distributed.run --standalone --nproc_per_node=2 ../run_kirl.py "$@"
