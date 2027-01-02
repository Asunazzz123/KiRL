<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/asset/readme/kirl-violet-dark.png">
    <img src="docs/asset/readme/kirl-violet.png" width="270" alt="KiRL">
  </picture>
</h1>

<p align="center">
  KiRL is a lightweight framework for studying reinforcement learning in language models, from rollout to policy update.
</p>

<div align="center">
  <p>
    <em><strong>K</strong>nown or unknown, every path I explore bends toward one point.</em><br>
    <em><strong>I</strong>f the reward is ever in doubt, I'll keep running for it anyway.</em>
  </p>
</div>

## Design Goals

- **Educational Focus**: Learn how RL training engines work under the hood
- **Clean Architecture**: Decouple algorithm, data, and infrastructure layers
- **Multi-Algorithm Support**: Easily switch between PPO, GRPO, DPO through configuration
- **Multi-GPU Training**: FSDP/DDP support with minimal boilerplate

## Project Structure

```
KiRL/
├── kirl/
│   ├── algorithms/              # Pluggable RL algorithms
│   │   ├── base.py             # _BaseTrainer: shared Trainer infrastructure
│   │   ├── core_algo.py        # Loss kernels: GRPO, PPO, DPO, Dr.GRPO
│   │   ├── grpo.py             # GRPOTrainer: rollout, rewards, advantages and policy loss
│   │   ├── ppo.py              # PPOAlgorithm and PPOTrainer
│   │   ├── dpo.py              # DPOTrainer (stub)
│   │   ├── sft.py              # SFTTrainer
│   │   └── reward.py           # Compatibility import for math_accuracy_reward
│   ├── ops/                    # PPO/GRPO and Qwen3.5 operator APIs, PyTorch references and Triton
│   ├── csrc/                   # Optional CMake torch.ops extension, SM80/SM90 CUDA kernels
│   ├── reward/                  # Scoring and aggregation
│   │   ├── controller.py        # Unified scoring interface
│   │   ├── manager.py           # Function scoring and aggregation
│   │   ├── model_manager.py     # Reserved model lifecycle interface
│   │   ├── protocol.py          # RewardInput, RewardTerm, RewardOutput
│   │   ├── registry.py          # Built-in and custom scorers
│   │   ├── model/               # HTTP model adapter
│   │   └── reward/              # GSM8K, math, format, length
│   ├── config/                  # Hydra schema + config adapter
│   │   ├── schema.py           # TrainSchema dataclass (OmegaConf structured)
│   │   ├── adapters.py         # resolve_train_config: validate + build TrainConfig
│   │   └── registry.yaml       # Pluggable name whitelists (algo/engine/dataset/…)
│   ├── datasets/                # Pluggable datasets
│   │   ├── base.py             # BaseDataset (torch.utils.data.Dataset)
│   │   ├── factory.py          # DatasetFactory registry
│   │   ├── gsm8k.py            # GSM8K JSONL loader (raw text; no tokenization yet)
│   │   ├── math.py             # MATH dataset (stub)
│   │   └── custom.py           # Custom dataset loader
│   ├── distributed/             # Distributed utilities
│   │   ├── context.py          # DistributedContext: torchrun, barrier, all_reduce…
│   │   ├── fsdp_config.py      # FSDPConfig dataclass
│   │   ├── fsdp_backend.py     # FSDPBackend: FSDP1/FSDP2 wrapping + probe hooks
│   │   └── ref_policy.py       # create_reference_policy / prepare_reference_policy
│   ├── engine/                  # Engine core
│   │   ├── checkpoint.py       # Trainer checkpoint integration and RL metadata
│   │   ├── optim.py            # HybridDeviceOptimizer: synchronous CPU/device updates
│   │   └── inference/
│   │       ├── base.py         # GenerationBackend ABC, GenerationConfig, GenerationOutput
│   │       ├── vllm_config.py  # VLLMBackendConfig dataclass
│   │       ├── vllm_engine.py  # vLLMEngine: generate, weight_sync, server mode
│   │       ├── cuda_ipc.py     # CUDA IPC weight buffer packing and export/import
│   │       ├── vllm_ipc.py     # VLLMIPCBackend: rank-local vLLM subprocess + CUDA IPC sync
│   │       └── vllm_ipc_worker.py  # Isolated worker process launched by VLLMIPCBackend
│   ├── pipeline/                # Training/inference pipeline
│   │   ├── train.py            # Task execution, stage handoff and artifacts
│   │   ├── evaluate.py         # Evaluation loop
│   │   └── rewards.py          # Reward function exports
│   ├── profiler/                # Non-blocking observation layer
│   │   ├── basic_profiler.py   # ProfilerConfig (off/basic/sampled/trace)
│   │   ├── fsdp_profiler.py    # TorchProfilerAdapter → chrome trace
│   │   ├── nsight_profiler.py  # Nsight Systems capture control + NVTX
│   │   ├── vllm_profiler.py    # VLLMProfilerAdapter → vLLM start/stop_profile
│   │   ├── probe.py            # Probe / NullProbe / create_probe
│   │   ├── records.py          # MetricRecord, StageRecord, TraceArtifact
│   │   ├── sink.py             # JsonlSink: bounded queue + background writer
│   │   ├── report.py           # build_report: offline RunReport from JSONL
│   │   └── settings.py         # ProfilerSettings.from_mapping (Hydra adapter)
│   └── utils/                   # Logging, helpers, determinism
├── configs/                     # Hydra configurations
│   ├── algo/                   # Algorithm configs (grpo.yaml, …)
│   ├── dataset/                # Dataset configs
│   ├── engine/                 # Engine configs (fsdp.yaml, ddp.yaml)
│   ├── optimizer/              # Optimizer placement (native, hybrid)
│   ├── rollout/                # Rollout configs (vllm.yaml)
│   └── train.yaml              # Main training config (defaults list)
├── examples/                    # Example training scripts
├── tests/                       # Unit tests
├── docs/                        # Public guides and figures in asset/
├── ARCHITECTURE.md              # Detailed architecture documentation
└── TODO.md                      # Implementation roadmap
```

## Quick Start

### Installation

```bash
# Install dependencies with uv
uv sync
```

### Task recipes

KiRL composes a task YAML and runs its SFT, GRPO, PPO and evaluation stages in the specified order.
Run the Qwen3.5 GSM8K recipe on two GPUs from the repository root:

```bash
uv run torchrun --standalone --nproc-per-node=2 -m kirl.pipeline run configs/task_gsm8k.yaml \
  shared.dataset.train_path=/data/train.jsonl shared.dataset.eval_path=/data/test.jsonl \
  +stages.grpo.config.ipc.worker_python=/opt/vllm/bin/python
uv run python -m kirl.pipeline report "outputs/qwen35_gsm8k_grpo/$RUN_ID"
```

Set `RUN_ID` to the directory name printed by the training command. The input files contain one GSM8K question and answer per line. Set `shared.engine.model_id`
to a Hub ID or local weights directory. For a single process use `python -m kirl.pipeline run`.
Put common settings under `shared` and stage-specific overrides under `stages.<name>.config`.
The training stages accept the existing engine, optimizer, algorithm, generation and rollout
config groups. `batch_size` counts prompts per rank per GRPO microbatch. Each prompt generates
`algo.group_size` completions. Evaluation has its own generation settings.

For SFT followed by GRPO, set `order: [sft, grpo]`, define both stages, and set
`stages.grpo.config.engine.model_id` to `artifact:sft/final` or `artifact:sft/best`.
Task SFT supervises the full GSM8K answer. The evaluator scores the final number after
`####`. A stage with `kind: evaluate` can also evaluate an existing model independently.

Each run writes `task.yaml`, resolved stage configs and a `manifest.json` under
`output.root/<task>/<run_id>/`. Each stage has `checkpoints/` for stage-specific resume state,
`models/` for loadable exports, `metrics/` for step histories, `profile/` for traces
and `logs/` for rank logs. To use another disk, set e.g. `output.roots.checkpoints`
or `output.roots.models`. The override retains task, run and stage directories.
Input paths and relative output roots resolve from the launch directory.

`evaluation.every_steps` exports candidate weights at that interval and includes the final
model. After training releases its workers, the evaluator scores those exports with the
configured generation settings. The manifest records every score and points `best` at the
highest accuracy export, choosing the earliest step on ties. Set `save_interval` separately
for resumable checkpoints. The offline report command reads metrics and profiles without
loading model weights.

### One CPU controller per training job

For single-host GRPO or PPO, append `stages.grpo.config.controller_mode=managed`
to the task above. The direct Hydra recipe accepts `controller_mode=managed`.
Both Qwen3.5 online scripts accept `--controller-mode managed`. The default
`local` keeps the original loop on each rank.

In managed mode `torchrun` still launches one worker per training device.
Rank 0 starts one additional CPU process outside the training group. This
process runs [RLController.fit_group](kirl/runtime/controller.py) and issues
one update command for a whole accumulation window. Each training rank keeps
its own data, model, optimizer and inference backend. The rank logs show the
same controller PID. Slot scheduling can be enabled independently.

See [managed execution](ARCHITECTURE.md#managed-execution) for the protocol,
failure handling and a two-rank CPU test.

### Single-node slot rollout

To enable centralized scheduling for the GSM8K task, append these overrides to the
task command above.

```bash
shared.gradient_accumulation_steps=4 stages.grpo.config.ipc.slots_per_worker=4
```

The direct Qwen example accepts `--gradient-accumulation-steps 4 --slots-per-worker 4`.
The default `null` keeps rank-local generation. Use one TP=1 vLLM worker per GPU, a
shared local filesystem for Unix sockets, and the same slot mode on every rank.
Capacity must fit `rollout.max_num_seqs`. An unset sequence limit defaults to the
slot count in this mode.

Rank 0 collects prompts for one optimizer update over Gloo. For two GPUs, one
prompt per microbatch, four accumulation steps and four samples per prompt,
the queue holds 32 completions for eight concurrent slots. Rank 0 stripes the initial
requests across workers and refills each freed slot until the queue drains. It
returns groups to their original training ranks in prompt and sample order. Each
rank scores and trains its original microbatches before publishing the next policy.
The last running request still determines when training can start.

For comparisons, hold the batch size, accumulation and sampling budget fixed.
Rank 0 records `rollout.worker_completions`, `rollout.worker_tokens`,
`rollout.worker_elapsed_seconds` and `rollout.worker_tail_wait_seconds` in the
profiler with a `worker` label. Tail wait measures the time between the worker's
last completion and the last completion across all workers, as observed by the
scheduler. The Trainer barrier timer starts after group redistribution.

### Inspect the GRPO configuration

```bash
uv run python -m examples.train_grpo_gsm8k --cfg job engine=fsdp optimizer=hybrid engine.optimizer=adamw
```

This command prints the Hydra configuration. Omit `--cfg job` to run the GSM8K training recipe with the configured model and dataset.

### Choosing the old policy scores

GRPO and PPO use the rollout engine's sampled-token log probabilities by default.
Set `algo.recompute_old_log_probs=true` to obtain them from the training actor before the update.
The actor scores fixed completions in evaluation mode without gradients. The rollout engine can then
omit log probabilities. PPO uses the same old log probabilities for KL shaping and the policy ratio.

```bash
uv run python -m examples.train_grpo_gsm8k algo=grpo algo.recompute_old_log_probs=true --cfg job
uv run python -m examples.train_grpo_gsm8k algo=ppo algo.recompute_old_log_probs=true --cfg job
```

For the task recipe, use `stages.grpo.config.algo.recompute_old_log_probs=true`. The Qwen3.5
GRPO and PPO scripts accept `--recompute-old-log-probs`. Keep the same setting when resuming.
See [scoring semantics](docs/hydra_config.md#旧策略概率来源) and the
[A800 comparison procedure](benchmark/a800_gsm8k/README.md#复跑-kirl-旧概率开关).

### PPO

[Operator selection and benchmarks](docs/ops.md) covers the fused token statistics,
terminal GAE, and optional Qwen3.5 Gated DeltaNet training kernels.

`PPOTrainer` and `GRPOTrainer` each inherit directly from `_BaseTrainer`. Use
`from kirl.pipeline.train import train_ppo` with a resolved PPO config, or
inspect the existing GSM8K recipe with the PPO override.

```bash
uv run python -m examples.train_grpo_gsm8k algo=ppo --cfg job
```

PPO defaults to `algo.critic_backbone=independent`. The Critic starts from a
private copy of the Actor's backbone and has a zero-initialized scalar head.
Budget memory for a second trainable backbone and its optimizer state.
For the original shared model, including pre-switch PPO checkpoints, use
`algo=ppo algo.critic_backbone=shared`. The Qwen3.5 script accepts
`--critic-backbone shared` for the original two-GPU experiment.

Each round updates both roles once. Full checkpoints include the Critic.
Rollout publication and model exports contain only the Actor.
See [PPO training](ARCHITECTURE.md#ppotrainer) for the estimator and boundaries.
See the [two-A800 PPO timeline](docs/asset/a800-ppo/schedule.svg) and
[TP=1 training example](examples/train_ppo_qwen35_4b.py).

## Architecture Highlights

GRPO and PPO use KiRL’s [RLController](kirl/runtime/controller.py) and [TrainingRuntime](kirl/runtime/training.py).
Each round collects fixed experience, accumulates gradients through Accelerate and publishes weights after a successful optimizer step.
SFT continues to use Transformers Trainer. The online pipelines resume native Accelerate checkpoints (schema 2).
Earlier HF Trainer checkpoints require the previous code path. Model-only exports retain the Hugging Face format.


### Configuration Layer

`resolve_train_config` validates Hydra settings and prepares Trainer arguments, generation settings and the vLLM configuration. With `optimizer=hybrid`, it also returns `optimizer_cls_and_kwargs` for the trainer. See the [Hydra field guide](docs/hydra_config.md).

### Profiler

A five-layer, non-blocking observation system:

```
ProfilerSettings (Hydra adapter)
    ├── ProfilerConfig      →  Probe / NullProbe
    ├── TorchProfilerConfig →  TorchProfilerAdapter  (chrome trace)
    ├── NsightProfilerConfig → NsightProfilerAdapter (external nsys session)
    └── VLLMProfilerConfig  →  VLLMProfilerAdapter   (injected engine)
                                     ↓
                              Probe.iteration() / .stage() / .metric()
                                     ↓
                              JsonlSink  (bounded queue, background writer)
                                     ↓
                              records.jsonl + status.json
                                     ↓
                              build_report() → RunReport (JSON)
```

`create_probe()` returns `NullProbe` for unselected ranks. Pass the full `ProfilerSettings` to mount global adapters. SFT and GRPO drive one window per Trainer update, including gradient accumulation and GRPO weight publication. See [Nsight Systems profiling](docs/kirl_profiler.md#nsight-systems) for a single-node `nsys profile` command and rank selection.

### Distributed

`DistributedContext` wraps torchrun process group primitives (`barrier`, `all_reduce`, `all_gather`, `broadcast`, `root_call`). `FSDPBackend` supports both FSDP1 (`FullyShardedDataParallel` + `transformer_auto_wrap_policy`) and FSDP2 (`fully_shard` + `init_device_mesh`), selected via `FSDPConfig.mode`.

### Inference

`vLLMEngine` runs in two modes: embedded (`from_config` → `LLM(...)`) or server (`start_client` launches `vllm.entrypoints.openai.api_server` as a subprocess and connects an OpenAI-compatible client). `generate()` returns `list[GenerationOutput]` with per-token log probabilities when requested. `update_weight()` loads updated policy weights into the embedded engine.

`VLLMIPCBackend` (in `kirl/engine/inference/vllm_ipc.py`) launches one TP=1 vLLM worker subprocess per trainer rank on the rank's own CUDA device. After each successful optimizer update, `cuda_ipc.py` packs the sharded parameters into bounded chunk buffers, exports them with CUDA IPC handles, and the worker reconstructs the tensors in place — a rank-local, zero-copy weight publication path measured at ~0.39 s mean for a 4B model (see the [H20 runtime profile](docs/asset/qwen35-4b-grpo-h20/runtime_profile.png)).

### Reference Policy

`kirl/distributed/ref_policy.py` provides `create_reference_policy` (deep-copy and freeze an unwrapped, materialized model, with validation rejecting DDP/FSDP-wrapped, DTensor, or meta-device inputs) and `prepare_reference_policy` (placement through Accelerate). The frozen reference feeds the KL term in the GRPO loss.

### Algorithm Loss Kernels

`core_algo.py` contains standalone, unit-testable loss functions that have no dependency on `Trainer` or distributed state:

- `compute_grpo_policy_loss` — PPO-clip with per-sequence or per-token normalization
- `compute_dr_grpo_policy_loss` — Dr. GRPO variant (length-normalized denominator)
- `compute_ppo_policy_loss` / `compute_ppo_value_loss` — PPO actor + critic losses
- `compute_dpo_loss` — sigmoid DPO over preference pairs

## Key Features

### Multi-GPU Support
- **FSDP** (Fully Sharded Data Parallel): Shard model parameters across GPUs
- **DDP** (Distributed Data Parallel): Replicate model on each GPU
- Switch via config: `engine: fsdp` or `engine: ddp`

### Flexible Configuration
All hyperparameters managed through Hydra configs:
```yaml
# configs/train.yaml
defaults:
  - algo: grpo
  - dataset: gsm8k
  - engine: fsdp

num_steps: 1000
batch_size: 8
learning_rate: 1.0e-5
```

### Deterministic Training
Set seed for reproducible results:
```yaml
seed: 42
deterministic: true
```

## Adding New Components

The YAML registry covers algorithms, engines, datasets and generation backends.
Reward functions use a [Python registry](kirl/reward/registry.py) with explicit calling conventions.

```yaml
# kirl/config/registry.yaml
algo:    [grpo, ppo, dpo]       # add your new algo name here
engine:  [ddp, fsdp]
dataset: [gsm8k, math]          # add your new dataset name here
rollout: [vllm]
```

### Reward functions

Pass an existing callable or a list of callables as `reward_fn`, or omit it to use the
resolved reward configuration. The default preserves the mean of available scores.
For a weighted combination, configure the individual components explicitly.

```yaml
reward:
  aggregation: weighted_sum
  functions:
    - name: gsm8k_reward
    - name: format_reward
      weight: 0.1
    - name: length_reward
      weight: 0.05
      kwargs: {budget: 192, decay: 64}
```

See the [reward guide](docs/rewards.md) for custom group scorers, per-function
metrics, concurrent execution and the remote scoring protocol.

### New Algorithm

1. Add the algorithm name to `registry.yaml` under `algo`.
2. Implement the objective and experience preparation in `kirl/algorithms/your_algo.py`.
   For online RL, follow `GRPOAlgorithm` and connect the batch adapter to `TrainingRuntime`.
3. Add a Hydra config to `configs/algo/your_algo.yaml` and reference it in the
   experiment defaults.

### New Dataset

1. Add the dataset name to `registry.yaml` under `dataset`.
2. Create `kirl/datasets/your_dataset.py` and implement the dataset class.
3. Add a Hydra config to `configs/dataset/your_dataset.yaml`.

## Implementation Status

| Module | Status |
|---|---|
| Config schema + `resolve_train_config` | ✅ Complete |
| `DistributedContext` | ✅ Complete |
| `FSDPBackend` (FSDP1 + FSDP2) | ✅ Complete |
| `vLLMEngine` (embedded + server mode) | ✅ Complete |
| `VLLMIPCBackend` + `cuda_ipc.py` (rank-local CUDA IPC weight sync) | ✅ Complete |
| `create_reference_policy` / `prepare_reference_policy` | ✅ Complete |
| Profiler (`Probe`, `JsonlSink`, `build_report`) | ✅ Complete |
| Loss kernels (`core_algo.py`) | ✅ Complete |
| `math_accuracy_reward` | ✅ Complete |
| `HybridDeviceOptimizer` (synchronous CPU/GPU optimizer placement) | ✅ Complete |
| `GRPOTrainer` | ✅ Online rollout, policy loss, KL ref, post-update weight sync |
| Checkpoint management | ✅ Trainer integration and RL metadata |
| GSM8K dataset (raw text loader) | 🟡 Partial — tokenization / collate_fn missing |
| `SFTTrainer` | 🟡 In progress |
| Training loop (`pipeline/train.py`) | 🔴 Stub |
| MATH dataset | 🔴 Stub |
| PPOTrainer | Synchronous PPO with a shared value head and masked GAE |
| DPO trainer | 🔴 Stub |

See [TODO.md](TODO.md) for the full milestone roadmap.

## Experiment Results

### Qwen3.5-4B-Base GRPO on GSM8K (2× H20)

Direct GRPO from Base raised greedy test accuracy from **75.06% → 88.48%** in 300 optimizer updates using FSDP2, GPU AdamW, and CUDA IPC weight publication to two rank-local vLLM replicas. Total trainer wall time: **1 h 39 min 35 s**; mean update time: **19.46 s** (rollout: 87.8% of that). CUDA IPC weight publication took **~0.39 s** mean per update.

[Evaluation accuracy and response length](docs/asset/qwen35-4b-grpo-h20/evaluation_curves.png) ·
[Training reward, loss and gradient norm](docs/asset/qwen35-4b-grpo-h20/training_curves.png) ·
[Runtime breakdown](docs/asset/qwen35-4b-grpo-h20/runtime_profile.png)

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) - Detailed architecture design
- [TODO.md](TODO.md) - Implementation roadmap with milestones
- [docs/hydra_config.md](docs/hydra_config.md) - Hydra field guide for training configuration
- [docs/kirl_profiler.md](docs/kirl_profiler.md) - Profiler usage and report format
- [docs/rewards.md](docs/rewards.md) - Reward functions, aggregation and scoring services
- [docs/ops.md](docs/ops.md) - PyTorch, Triton and CUDA backends for training

## References

- **verl**: Reference for algorithm implementations
- **PyTorch FSDP**: Distributed training patterns
- **Transformers**: Checkpoint management

## License

MIT License - Educational project for learning RL systems design.
