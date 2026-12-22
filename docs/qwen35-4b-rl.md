# Qwen3.5-4B-Base on two A800 80GB GPUs

This branch runs full text-policy GRPO from the Base checkpoint, with frozen
vision parameters. It uses the tested KiRL GRPOTrainer on two FSDP2 ranks,
BF16 computation with FP32 master parameters, activation checkpointing and GPU AdamW. CPU offload is disabled. Every rank has an isolated
single-GPU vLLM worker. Rollout workers stay resident with a 25% GPU memory budget each; sleep mode and CPU weight backup are disabled.
Workers use a separate uv environment because vLLM pins its own Torch build.

Defaults: 20 optimizer steps, one prompt/rank, four completions/prompt,
256 completion tokens, at most 512 prompt tokens, learning rate 1e-6,
KL beta 0.01, temperature/top-p 1.0, seed 42. Data is the first 128 original
GSM8K training examples, filtered by the prompt-token cap. Reward is exact
numeric-answer accuracy. No synthetic reward or forced reward differences.

## Rollout execution

Both standard and slot rollouts use vLLM's native compilation and CUDA Graph
policy by default. Pass `--enforce-eager` to `examples/train_grpo_qwen35_4b.py`
or `examples/qwen35_rl/run.sh` for the eager baseline. This switch only affects
inference. Inspect `vllm.execution_settings` in each `vllm-rank*.log` for the
resolved modes and capture sizes. Check `cudaGraphLaunch` during steady-state
decode in Nsight to confirm replay for the measured workload.

## Storage and preparation

- `/root/models/qwen35-4b-base`: one copy of the official ModelScope weights.
  Downloaded files are pinned by per-file revision and checked against SHA256.
- `/root/autodl-tmp/KiRL/.venv-gpu`: existing Trainer environment.
- `/root/autodl-tmp/KiRL/.venv-rollout`: uv environment with vLLM 0.26.0.
- `/root/autodl-tmp/qwen35-4b`: configuration, data, manifest, logs and metrics.
- `/dev/shm/kirl-<pid>-weight.pt`: one weight tensor per rank at a time; removed
  only after the receiving vLLM worker acknowledges loading it.

No periodic/final model or optimizer checkpoint is written. This experiment
cannot be resumed as a training checkpoint; logs allow an exact fresh rerun.
Do not treat process exit or zero-loss updates as evidence of learning.

Prepare using the Trainer interpreter via `uv run --no-project --python ...`:

```sh
python examples/qwen35_rl/prepare.py \
  --model-dir /root/models/qwen35-4b-base \
  --output /root/autodl-tmp/qwen35-4b
```

Run after preparation and inference dependency installation complete:

```sh
bash examples/qwen35_rl/run.sh
```

The shell launcher invokes `uv run` and two-rank `torch.distributed.run`.
Pass `--steps N --group-size N --completion-tokens N` to override defaults.
Preserve the model manifest, both environment freezes and git revision with
experiment logs. A second run should use a fresh `KIRL_RUN` output directory.

## Evidence

`metrics-rank*.jsonl` records reward/learning-signal counts, Trainer metrics,
GPU peaks, container memory and bounded local parameter-change samples.
`rollouts-rank*.jsonl` contains generated text, token IDs, rollout log-probs and
policy version. `sync-rank*.jsonl` records fully acknowledged policy versions.
A failed/empty weight load aborts the run. Every FSDP rank consumes the same
policy parameter iterator. Inference never reads incomplete transfer files.

A valid run must have finite losses, a frozen reference, acknowledged weight
updates on both workers, and subsequent rollouts using updated policy versions.
Report the number of groups with reward variation and actual parameter changes;
a completed run alone does not demonstrate improved math accuracy.
