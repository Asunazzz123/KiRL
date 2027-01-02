# KiRL Architecture

## Design Intent

KiRL is an educational RL training engine with a synchronous controller and Accelerate runtime. It explores the following questions.
- How to decouple algorithm logic (GRPO/PPO/DPO policy losses) from training infrastructure
- How to separate online rollout generation (vLLM) from gradient-based policy updates
- How FSDP/DDP sharding interacts with weight synchronization to an inference backend

**Goals:**
- Clean separation between algorithm, data, config, and inference layers
- Pluggable algorithms and datasets via a name-based registry (no decorators, just a YAML whitelist + factory)
- Multi-GPU training (FSDP/DDP via Accelerate) with TP-based inference (vLLM)

**Non-goals:**
- Production-scale performance optimization (verl already does this)
- Reimplementing distributed primitives or the supervised Trainer loop
- Complex distributed strategies beyond FSDP/DDP for training and TP for inference

**Anti-goals:**
- Monolithic design where adding a new algorithm requires modifying engine core
- Hard-coded dataset loading logic in training scripts

---

## Architecture Overview

```
Hydra CLI / YAML config
        │
        ▼
┌─────────────────────────────────────────────────────┐
│  config/   resolve_train_config(cfg) → TrainConfig  │
│  schema.py + adapters.py + registry.yaml            │
└───────────┬─────────────────────────────────────────┘
            │ TrainConfig { resolved, training_args,
            │               algo_config, generation, rollout, ... }
   ┌────────┼────────────────────────────────────────┐
   │        │                                        │
   ▼        ▼                                        ▼
┌──────────────┐  ┌──────────────────────┐  ┌────────────────────┐
│ datasets/    │  │ algorithms/          │  │ engine/inference/  │
│ BaseDataset  │  │ _BaseTrainer         │  │ vLLMEngine         │
│ RLDataCollator│ │ GRPOTrainer/PPOTrainer│  │ GenerationBackend  │
│ build_dataset│  │ core_algo.py (losses)│  │ (ABC)              │
└──────────────┘  └──────────────────────┘  └────────────────────┘
                         │                          ▲
                         │  generation_backend ─────┘
                         │  update_weight ──────────►
                         ▼
┌─────────────────────────────────────────────────────┐
│  distributed/  FSDPBackend + FSDPConfig (FSDP/FSDP2)│
│  profiler/     Probe + Torch / vLLM / Nsight adapters│
│  utils/logging Log                                  │
└─────────────────────────────────────────────────────┘
```

KiRL runs PPO and GRPO through `RLController.fit` (local) or
`RLController.fit_group` (managed). Both entry points accept
Transformers `TrainingArguments` and experiment callbacks. Supervised fine-tuning
continues to subclass Transformers `Trainer`.

---

## Layer 1: Config (`kirl/config/`)

```
schema.py          Hydra-compatible dataclasses (AlgoSchema, DatasetSchema, …)
adapters.py        resolve_train_config() — validates + normalizes → TrainConfig
registry.yaml      whitelist of allowed names per dimension
```

`resolve_train_config(cfg)` merges YAML into the structured schema, validates
all numeric/enum constraints, resolves all paths to absolute, and returns a
`TrainConfig` dataclass that the pipeline uses to construct runtime objects.
No model or device is initialized here.

`TrainConfig` fields:

| Field | Type | Contents |
|---|---|---|
| `resolved` | `dict` | Full merged config including `dataset`, `reward`, etc. |
| `training_args` | `dict` | kwargs for `TrainingArguments` constructor |
| `algo_config` | `dict` | GRPO/PPO/DPO hyperparameters |
| `generation_config` | `dict` | Raw generation params dict |
| `generation` | `GenerationConfig` | Typed backend-agnostic sampling params |
| `rollout` | `VLLMBackendConfig` | vLLM engine constructor args |
| `profiler` | `ProfilerSettings` | Profiler config |

Adding a new pluggable name: add it to `registry.yaml` only. `adapters.py`
reads the YAML at import time; no Python changes are needed.

---

## Layer 2: Dataset (`kirl/datasets/`)

```
base.py        BaseDataset(torch.Dataset) + RLDataCollator
factory.py     build_dataset(cfg, split) — name → loader
gsm8k.py       load_gsm8k(path, prompt_template_path)
math.py        (stub)
custom.py      (stub)
```

**`BaseDataset`** stores samples as `list[dict]` and exposes the standard
`__len__` / `__getitem__` interface. Each sample must be a `{str: Any}` dict.

**`RLDataCollator`** replaces the HF default collator, which would try to
stack string fields into tensors. It groups each field across the batch into a
plain `list`; tensor-valued fields are `torch.stack`-ed normally.

**`build_dataset(cfg, split)`** maps `cfg["name"]` through `_LOADERS` to the
appropriate loader, then applies cross-cutting options (`max_samples`, `seed`).
Returns `None` when the split path is not configured (eval split is optional).

Standard sample keys produced by all loaders:

| Key | Type | Description |
|---|---|---|
| `sample_id` | `str` | Unique sample identifier |
| `prompt` | `str` | Input prompt (with optional template applied) |
| `solution` | `str` | Reference answer for reward computation |

---

## Layer 3: Algorithm (`kirl/algorithms/`)

```
base.py        _BaseTrainer for RL and _SupervisedTrainer for SFT
grpo.py        GRPOAlgorithm and GRPOTrainer(_BaseTrainer)
ppo.py         PPOAlgorithm and PPOTrainer(_BaseTrainer)
core_algo.py   compute_grpo_policy_loss, compute_ppo_policy_loss, compute_dpo_loss
reward.py      compatibility import for math_accuracy_reward
```

### `_TrainingSupport`

Shared utilities for supervised and RL training

| Method | Role |
|---|---|
| `_resolve_model` | `str \| PreTrainedModel → PreTrainedModel` |
| `_resolve_tokenizer` | Load + configure padding |
| `_prepare_reference_policy` | Prepare the frozen KL reference through Accelerate (single device, DDP or FSDP); DeepSpeed reference preparation is unsupported |
| `_validate_dataset` | type check |
| `_validate_config` | validate `TrainingArguments` |
| `_iter_policy_params` | `yield (name, tensor)` FSDP-aware |
| `store_metrics` | weighted accumulation buffer |
| `log` | merge + cross-rank gather into Trainer pipeline |

Profiling is separate from resource scheduling. The launcher owns the Nsight Systems session, the training loop supplies update boundaries, and `Probe` selects ranks and iterations. Only `NsightProfilerAdapter` calls the CUDA profiler and emits NVTX ranges. A future actor runtime can launch sessions per worker and reuse these boundaries without moving training collectives or profiling policy into the scheduler.

Policy export keeps each gathered tensor alive until the inference backend consumes it. FSDP1 uses `summon_full_params`, FSDP2 calls `DTensor.full_tensor()` per parameter, and ZeRO-3 uses `GatheredParameters`. DDP and single-device training yield the unwrapped parameters directly.

### Managed execution

`controller_mode=managed` selects a single CPU driver for one online stage on
one host. The launcher and Accelerate still initialize the training ranks and
their models. After preparation and optional restore, rank 0 starts a fresh
Python interpreter with CUDA hidden. All ranks connect directly to the driver
through a private Unix socket. The driver imports only the standard library
and the controller module. It stays outside the PyTorch process group.

```text
                   CPU process · RLController.fit_group
                           WorkerGroup
                commands ↓              ↑ status, counts
          ┌──────────────┴──────────────┴──────────────┐
    training rank 0                              training rank 1
    TrainingRuntime  ←────── DDP / FSDP ──────→  TrainingRuntime
           ↕ CUDA IPC                                   ↕ CUDA IPC
    local vLLM worker                            local vLLM worker
```

[WorkerGroup](kirl/runtime/managed.py) sends each command to all ranks before
waiting. [Training workers](kirl/runtime/worker.py) retain the local loader
cursor, experience, loss tensors, callbacks and inference backend.

| Driver command | Worker operation | Decision before the next stage |
|---|---|---|
| `start` | Bind the policy, perform any initial publication and prepare the reference | Check the restored state and layout across ranks before starting |
| `prepare` | Fetch the next local accumulation window | Check window lengths and honor epoch-start stop requests before sampling |
| `collect` | Prepare experience with the existing PPO or GRPO code | Confirm matching microbatch counts and global sample counts |
| `update` | Drain the window, including gradient accumulation, clipping and one optimizer attempt | Require all ranks to agree on whether the update was skipped |
| `publish` | Export actor weights to the local inference backend | Wait for all acknowledgements before advancing the logical policy version |
| `commit` | Install the committed state and run step/epoch hooks | Merge requests across ranks and dispatch logging, evaluation or saving as needed |
| `end` | Reduce final metrics and run training-end callbacks | Wait for all ranks before export and cleanup |

Only control messages and metadata travel over this socket. Each training
process exposes a frozen `trainer.controller` snapshot for callbacks, metrics
and checkpointing. The CPU controller owns the committed counters. A skipped
update consumes samples and completes a round without publishing. A failed
publication blocks the commit. Recover from a completed checkpoint with the
original data and rank layout. The controller mode can change on resume.

The channel uses `training_args.ddp_timeout` in seconds for stage waits. A
worker exception aborts the group. The launcher and process-group timeout
still handle ranks blocked inside a collective. This mode retains synchronous
rounds and the default one-TP=1-worker-per-rank topology. The optional
`ipc.slots_per_worker` scheduler still assigns requests within one window.

Run a two-rank CPU check with real DDP and synthetic rollout. On macOS set
`GLOO_SOCKET_IFNAME=lo0` and use a free local master port.

```bash
uv run torchrun --master-addr=127.0.0.1 --master-port=29601 --nproc-per-node=2 \
  -m pytest -q tests/test_managed_distributed.py
```

### `GRPOTrainer`

In local mode each training rank runs the same synchronous controller. A round covers one
gradient accumulation window, including the short window at an epoch boundary.

```
GRPOTrainer.train → TrainingRuntime.train
  prepare model, optimizer, scheduler and data loader through Accelerate
  restore checkpoint if supplied
  RLController.fit
    start → initial policy publication in train_grpo, prepare frozen reference
    RLController.run_round
      collect → RolloutRuntime.generate → RewardController → optional actor scoring → GRPOAlgorithm.advantages
      microbatch → policy/reference forward → GRPOAlgorithm.compute_loss
                 → Accelerator.backward(loss / actual_window_size)
      optimizer_step → clip, step, advance scheduler on success, zero gradients
      finish → PolicyPublisher.publish on success → commit round
    after_round → logging, evaluation and checkpoint events
```

Generation runs on the inference backend. Prepared batches stay on CPU until
consumed. Slot mode issues one generation request for the window. Other backends
retain one call per microbatch. Padding and group normalization remain local to
each microbatch. Evaluation prepares separate experience and reports loss only.

With `algo.recompute_old_log_probs=false` the generation backend must supply one
log probability per action. With the option enabled, the trainer requests only
tokens, sends the fixed sequence through the wrapped actor in eval mode with
gradients disabled, and saves the selected scores on CPU before any backward
pass. Padding is masked. The loss keeps this denominator fixed for the full
window. A schema-2 checkpoint without this field selects the rollout default.

`trainer.controller.state` and `GRPOTrainResult.rl_state` expose four counters,
also logged under `rl/`. The zero-based `round_id` advances after every completed
attempt, including overflow. `optimizer_step` counts successful updates.
`policy_version` advances after synchronous publication returns. The initial
load of a fresh or restored policy leaves this logical version unchanged.
`GRPOTrainResult.policy_version` remains the backend's session-local version.
`consumed_samples` counts completions after backward across equally sized
data-parallel ranks, including sampler padding and skipped optimizer attempts.

At idle boundaries Accelerate saves policy, optimizer, scheduler, scaler (when
present) and per-rank RNG state. KiRL records `rl_state.json`, `trainer_state.json`
and `cursor.json`. Resume reconstructs the deterministic epoch sampler and skips
consumed microbatches. Use the same ordered dataset and rank layout. The pipeline
also validates the original reference and configuration in `kirl_resume.json`
(schema 2). HF Trainer checkpoints from schema 1 require the previous training
path. Model-only exports remain loadable through Transformers. An interrupted
publication blocks the next collection until recovery from a completed checkpoint.

`_run_rollout` returns padded model inputs alongside one unpadded `RewardInput`
per completion. The collection window submits batches to `RewardController` and
joins them in order before any gradient update. Raw components stay on the CPU
in `rollout.reward_output`. Only `GRPOAlgorithm.advantages` normalizes the
aggregated scores within each group.

`RewardController.score` and `session` delegate to a single manager. The function
path uses `RewardManager`, including the existing HTTP scorer. The managed model
path reserves `RewardModelManager` and `kirl.engine.reward.RewardModelBackend`
for future execution. These placeholders raise `NotImplementedError`.
See [reward contracts](docs/rewards.md).

**`GRPOAlgorithm.compute_loss`** delegates clipped surrogate to `compute_grpo_policy_loss` in
`core_algo.py` and adds the KL term when `beta > 0`:

```
reduction  =  "token_mean" | "sequence_mean"   (from loss_normalization)
loss       =  clip_surrogate + beta * mean(KL per sequence)
```

### `PPOTrainer`

`PPOTrainer` and `GRPOTrainer` own separate experience collection and loss
methods. Both inherit only `_BaseTrainer`, which supplies the native
`TrainingRuntime` and shared support methods. The pipelines share resource
setup, resume checks and cleanup in `pipeline/online.py`.

PPO uses a causal LM and a zero-initialized scalar value head. By default
(`algo.critic_backbone=independent`), KiRL copies the loaded Hugging Face
`base_model` before sharding. The Critic has its own embeddings and decoder,
without a second vocabulary head. The optional frozen KL reference is copied
from the Actor alone. With `shared`, the value head reads the Actor's final
hidden state, preserving the original parameter names and checkpoint layout.

The last prompt position predicts the first action and its baseline. A no-grad
pass captures the old values before any microbatch update. An independent Critic
can score these values without running the Actor when rollout supplies the old
log probabilities. With `recompute_old_log_probs` enabled, the same wrapper
call also computes Actor logits. PPO
uses the selected old probabilities for both reward shaping and the fixed
denominator of the policy ratio. The final valid action receives
the sequence score. With positive beta each action also receives
`-beta * (old_log_prob - reference_log_prob)`.

GAE runs backwards over valid actions. Both EOS and length caps terminate the
trajectory with zero bootstrap. Critic targets use the raw advantage plus the
old value. Advantage normalization applies only to the policy loss. Global
statistics cover all valid actions in the current accumulation window across
training ranks. Batch mode uses each local microbatch independently.

The objective combines clipped policy loss, weighted clipped value loss and
a subtracted entropy bonus. Independent backbones have disjoint gradient paths,
optimizer groups and per-role gradient clipping. Shared mode uses one joint
gradient norm. Both modes keep a single Accelerate optimizer, scheduler and
round counter. This adopts the separate backbones from
[slime Megatron PPO](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/ray/placement_group.py#L180-L225)
within KiRL's existing training ranks.

Only the Actor is published to inference and exported to Hugging Face.
FSDP2 gathers Actor parameters directly. FSDP1 requires the full wrapper's
summon context. Full Accelerate checkpoints include both roles and the
optimizer state. Schema-2 PPO checkpoints without `critic_backbone` resume
in `shared` mode.

### `core_algo.py`

Pure tensor functions with no trainer state:

| Function | Use |
|---|---|
| `compute_grpo_policy_loss` | GRPO clipped surrogate, returns `(loss, metadata)` |
| `compute_dr_grpo_policy_loss` | Dr.GRPO variant (length-normalised, no KL) |
| `compute_ppo_policy_loss` | PPO-Clip actor loss |
| `compute_ppo_value_loss` | PPO clipped critic loss |
| `compute_dpo_loss` | Sigmoid DPO loss |

---

## Layer 4: Inference Backend (`kirl/engine/inference/`)

```
base.py         GenerationConfig, GenerationOutput, GenerationBackend(ABC)
vllm_engine.py  vLLMEngine(GenerationBackend)
vllm_config.py  VLLMBackendConfig
```

**`GenerationBackend`** ABC exposes a single method:

```python
def generate(
    self,
    prompt_token_ids: Sequence[Sequence[int]],
    config: GenerationConfig,
) -> list[GenerationOutput]:
```

**`vLLMEngine`** wraps a `vllm.LLM` instance. Key methods:

| Method | Role |
|---|---|
| `from_config(config)` | `VLLMBackendConfig → vLLMEngine` |
| `generate(...)` | Batched rollout, extracts per-token logprobs |
| `update_weight(named_params)` | In-place weight sync via `model_runner.load_weights` |
| `start_client(config, host, port)` | Launch vLLM OpenAI server subprocess, poll `/health` |
| `client()` | Return active `openai.OpenAI` handle |
| `close_client()` | Terminate server, release handle |

Two deployment modes:

```
Embedded (default)        Server (client mode)
────────────────          ────────────────────
LLM + Trainer             vLLM subprocess  ◄──► Trainer via OpenAI API
same process              separate process
update_weight → direct    update_weight → HTTP (not yet implemented)
from_config               start_client
```

---

## Layer 5: Distributed (`kirl/distributed/`)

```
fsdp_config.py    FSDPConfig — FSDP/FSDP2 hyperparameters + validation
fsdp_backend.py   FSDPBackend — model wrapping, broadcast, optimizer offload
```

**`FSDPBackend.prepare_mode(model, transformer_layer_cls)`** wraps the model:

- **FSDP1**: `transformer_auto_wrap_policy` + `ShardingStrategy` + `MixedPrecision`;
  `use_orig_params=True` preserves parameter names through `summon_full_params`.
- **FSDP2**: Manual `fully_shard` per transformer block (reversed order, innermost first),
  then root; uses `MixedPrecisionPolicy`.

Sharding unit is determined by `transformer_layer_cls` (e.g. `LlamaDecoderLayer`);
the backend validates that at least one child module matches before wrapping.

FSDP can offload model and gradient shards through its CPU offload policy. Separately, `HybridDeviceOptimizer` in `kirl/engine/optim.py` places optimizer subgroups on CPU or the parameter device and delegates updates to the selected algorithm. KiRL prepares sharded models before optimizer construction and uses Accelerate for distributed execution.

## Training and rollout placement

Today each participating training rank enters policy publication in the same order. The embedded vLLM backend synchronously loads the resulting parameter stream into its driver model. Configuring inference TP alone does not establish weight delivery to every worker of a separately placed replica.

The planned thin runtime will schedule a training group and a pool of rollout replicas independently. A completed update will publish a policy version; each replica will acknowledge it before serving requests for that version. A replayable trajectory will carry token IDs, action masks, behavior logprobs and that version. OPD will score student actions with a frozen teacher, while an agent sandbox will supply tool observations between actions. See the [roadmap](TODO.md) for implementation and acceptance tasks.

---

## Configuration Flow

```
configs/train.yaml + selected config groups
        │
        ▼ (Hydra compose)
resolve_train_config(cfg)
        │
        ├─ TrainConfig.training_args  → TrainingArguments(...)
        ├─ TrainConfig.algo_config    → GRPOTrainer(algo_config=...)
        ├─ TrainConfig.optimizer_cls_and_kwargs → Trainer optimizer selection
        ├─ TrainConfig.generation     → generation backend sampling settings
        ├─ TrainConfig.rollout        → vLLMEngine.from_config(...)
        └─ TrainConfig.resolved["dataset"] → build_dataset(cfg, split)
```

---

## Extending KiRL

### Add a new algorithm
1. Add name to `registry.yaml` under `algo:`
2. Implement pure loss function in `core_algo.py`
3. For online RL, implement experience preparation and loss as in `GRPOAlgorithm`, then adapt `TrainingRuntime` to the new batches.

### Add a new dataset
1. Add name to `registry.yaml` under `dataset:`
2. Write a loader function `load_<name>(path, **kwargs) → BaseDataset`
3. Add a `lambda cfg, split: ...` entry to `_LOADERS` in `factory.py`

### Add a new reward function
1. Implement a batch, sample or group scorer and register it with `register_reward` before config resolution.
2. Select the registered name in `reward.functions` or pass a `RewardManager` directly to the pipeline.

---

## Constraints

1. **Python 3.11+** (union types, `typing.Self`)
2. **PyTorch 2.2+** (FSDP2 `fully_shard`, `torch.compile` support)
3. **Single-node multi-GPU focus** for initial validation
4. **Hydra for configuration** — `register_configs()` must be called before compose
5. **No custom CUDA kernels** — keep implementation readable
6. **KiRL owns RL scheduling** — Accelerate handles distributed execution and Transformers Trainer drives SFT.

---

## References

- **verl**: Main reference for algorithm implementations and distributed patterns
- **HuggingFace TRL**: Reference for `compute_loss` integration and reward shaping
- **PyTorch FSDP docs**: https://pytorch.org/docs/stable/fsdp.html
- **vLLM docs**: https://docs.vllm.ai/en/stable/

