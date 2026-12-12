#!/bin/bash
# run_sft_rl.sh
# 在 AutoDL 上自动执行 SFT → GRPO 两阶段训练
# 使用方式:
#   chmod +x scripts/run_sft_rl.sh
#   nohup bash scripts/run_sft_rl.sh > /root/KiRL/outputs/pipeline.log 2>&1 &
#   echo "PID: $!"

set -euo pipefail

export PATH=/root/miniconda3/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONPATH=/root/KiRL

cd /root/KiRL

mkdir -p outputs/sft outputs/grpo

echo "=========================================="
echo "Phase 1: SFT  $(date)"
echo "=========================================="
python examples/train_sft_gsm8k.py

# 找最新 SFT checkpoint
SFT_CKPT=$(find outputs/sft -name "config.json" -path "*/checkpoints/best/*" \
           | xargs -I{} dirname {} | sort | tail -1)

if [ -z "$SFT_CKPT" ]; then
    echo "ERROR: SFT checkpoint not found under outputs/sft" >&2
    exit 1
fi

echo "SFT checkpoint: $SFT_CKPT"
echo ""
echo "=========================================="
echo "Phase 2: GRPO  $(date)"
echo "=========================================="
python examples/train_grpo_gsm8k_rl.py "sft_checkpoint=${SFT_CKPT}"

echo ""
echo "=========================================="
echo "All done.  $(date)"
# Stage 5: the shared GRPO entry exports the final model; best selection is external.
echo "GRPO final model: $(find outputs/grpo -name 'config.json' \
       -path '*/final-model/*' | xargs -I{} dirname {} | sort | tail -1)"
echo "=========================================="
