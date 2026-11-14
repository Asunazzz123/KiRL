#!/bin/bash
# launch_pipeline.sh — fully detached launcher for AutoDL
# Usage: ssh autodl-bjb1 'bash /root/KiRL/scripts/launch_pipeline.sh'
# Then immediately disconnect; the process survives via setsid.
export PATH=/root/miniconda3/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONPATH=/root/KiRL
cd /root/KiRL
mkdir -p outputs
setsid bash scripts/run_sft_rl.sh > outputs/pipeline.log 2>&1 < /dev/null &
echo "Launched PID: $!"
