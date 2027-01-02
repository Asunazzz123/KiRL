# KiRL 的 Hydra 训练配置

从 KiRL 根目录使用项目的 uv 环境运行示例。加上 `--cfg job` 可只检查组合结果。去掉该参数会加载模型、保存配置并执行训练。[入口](../examples/train_grpo_gsm8k.py) · [配置适配器](../kirl/config/adapters.py)

## 选择配置组与覆盖字段

`configs/train.yaml` 的 `defaults` 先加载 `train_schema`，再加载各组 YAML。末尾的 `_self_` 表示最后合入 `train.yaml` 本身，命令行可以进一步覆盖。以 `optimizer=hybrid` 为例，这会选择 `configs/optimizer/hybrid.yaml`；`engine.optimizer=adam` 则修改已选 engine 配置里的一个字段。字典中新加的键使用 `+`，例如 `+optimizer.kwargs.eps=1e-7`。[训练入口 YAML](../configs/train.yaml) · [结构化字段定义](../kirl/config/schema.py)

| 配置组 | 默认选择 | 如何使用 |
| --- | --- | --- |
| algo | grpo | 使用 algo=ppo 切换到独立的 PPOTrainer。两者分别配置采样与优势估计 |
| dataset | gsm8k | 可切换 math，同时按数据集调整路径和筛选条件 |
| engine | fsdp | 可切换 ddp，影响 Trainer 分布式参数 |
| optimizer | native | 可切换 hybrid，使适配器生成可注入 Trainer 的混合设备优化器 |
| rollout | vllm | 控制推理引擎资源和并行设置 |
| profiler | default | 默认关闭。`profiler=nsight` 对所有 rank 启用第 3 次更新的 NVTX 标记，默认由 rank 0 触发外部 [Nsight Systems 采集](kirl_profiler.md#nsight-systems) |

查看组合后的字段和值（只执行 Hydra 组合）：

```bash
uv run --no-sync python -m examples.train_grpo_gsm8k --cfg job --resolve
```

验证一组 FSDP + 混合 Adam 配置并生成快照：

```bash
uv run --no-sync python -m examples.train_grpo_gsm8k \
  engine=fsdp optimizer=hybrid engine.optimizer=adam \
  engine.cpu_offload=false optimizer.cpu_ratio=0.5 \
  optimizer.sub_group_size=1000000 +optimizer.kwargs.eps=1e-7
```

## 旧策略概率来源

GRPO 与 PPO 都支持布尔开关 `algo.recompute_old_log_probs`，默认值为 `false`。

| 配置 | 旧策略 log π 来源 | vLLM 返回内容 |
| --- | --- | --- |
| `false` | 采样时返回的逐 token log π | 回答和对应的 log π |
| `true` | 更新前的训练 Actor 对固定回答的无梯度前向 | 只需回答 |

在 Hydra 入口加 `algo.recompute_old_log_probs=true`。使用 `configs/task_gsm8k.yaml` 时，覆盖 `stages.grpo.config.algo.recompute_old_log_probs=true`。直接构造 Trainer 时传入 `algo_config={"recompute_old_log_probs": True}`。恢复检查点时不得切换来源，缺少该键的历史检查点按关闭处理。

重算时使用与训练前向相同的原始模型分布，不重复采样。非单位温度或 top-k、top-p 截断会使实际采样分布与原始分布不同。这个开关不会额外做重要性采样修正。PPO 先固定旧概率再算 KL 奖励和 GAE。独立主干在重算时同时运行 Actor 和 Critic，由 rollout 提供旧概率时仅运行 Critic 估值。共享模式可直接利用估值时的 Actor logits。参考模型的前向由 `algo.beta` 控制，不受此开关影响。

## PPO

用 `uv run python -m examples.train_grpo_gsm8k algo=ppo --cfg job` 检查组合结果。
PPO 默认从 Actor 的初始权重复制独立 Critic 主干，两边各自裁剪梯度。两组参数由同一优化器管理，每轮同步更新一次。独立模式需要额外的主干权重、梯度和优化器状态。

在 [PPO 配置](../configs/algo/ppo.yaml) 里设置 `critic_backbone`。命令行可用 `algo=ppo algo.critic_backbone=shared` 恢复旧的共享模式。任务 YAML 的阶段配置如下，其他训练字段沿用任务设置。

```yaml
stages:
  ppo:
    kind: ppo
    config:
      algo:
        critic_backbone: independent  # 改为 shared 复用 Actor 主干
```

完整检查点保存 Critic 及其优化器状态。恢复训练时主干模式必须一致，缺少该字段的旧 PPO 检查点使用 `shared`。推理权重同步和 HF 模型导出只包含 Actor。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| critic_backbone | independent | `independent` 使用两套主干，`shared` 让价值头读取 Actor 的最后一层隐藏状态 |
| group_size / beta | 1 / 0 | 每个 prompt 的回答数，允许单条。beta 大于 0 时启用参考策略 KL 奖励 |
| gamma / gae_lambda | 0.99 / 0.95 | 折扣因子和 GAE 系数 |
| clip_ratio / value_clip_ratio | 0.2 / 0.2 | 分别裁剪策略比率和价值变化。cliprange 仅用于 GRPO |
| value_loss_coef / entropy_coef | 0.5 / 0.01 | 价值损失系数和熵奖励系数 |
| advantage_normalization | global | global 使用本轮跨 rank 的有效 token，batch 使用本地 microbatch，none 关闭归一化 |

## CPU 集中管理模式

GRPO 和 PPO 支持顶层字段 `controller_mode`。默认值 `local` 保留每个训练 rank 各自执行主循环的方式。
选择 `managed` 时，rank 0 在单机上启动一个独立 CPU 进程，所有训练 rank 连接同一个 `RLController`。
训练进程数仍等于训练设备数。主控不占用训练 GPU，也不加入训练通信组。

| 入口 | 启用方式 |
| --- | --- |
| `configs/task_gsm8k.yaml` | `stages.grpo.config.controller_mode=managed` |
| `examples.train_grpo_gsm8k` | `controller_mode=managed`，PPO 另加 `algo=ppo` |
| Qwen3.5 GRPO / PPO 脚本 | `--controller-mode managed` |
| Python | 向 `resolve_train_config` 的输入添加 `"controller_mode": "managed"`，或直接给 Trainer 传 `controller_mode="managed"` |

所有 rank 使用相同配置。主控每轮统一下发采样、更新和发布命令，等待各 rank 确认后提交策略版本。
梯度累积、模型前后向、参数同步和数据加载留在训练进程。各 rank 日志中的 `CPU RLController pid` 应一致。
可单独设置 `ipc.slots_per_worker` 控制单机请求补位。两种调度开关互相独立。
控制通道的阶段等待时间沿用 `training_args.ddp_timeout`，单位为秒。详见[执行协议](../ARCHITECTURE.md#managed-execution)。

## 训练、数据与生成

下表默认值来自组合后的 GRPO + GSM8K 配置。更新步、训练序列和 rollout prompt 使用不同的计数单位。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| num_steps / batch_size / gradient_accumulation_steps | 1000 / 8 / 4 | 最大优化器更新步数、每设备每个 microbatch 的训练序列数、每次更新累积的 microbatch 数 |
| prompts_per_batch / algo.group_size | 32 / 4 | 前者是配置预留的全局 rollout prompt 数；后者实际传入生成配置，每个 prompt 返回多少条回答，至少为 2 |
| algo.beta / algo.cliprange | 0.1 / 0.2 | KL 系数和策略比率裁剪范围。beta 为 0 时跳过 reference KL，cliprange 在 [0, 1) 内 |
| algo.loss_normalization / algo.advantage_normalization | token / group | 损失可按 token 或 sequence 归一化，优势支持 group |
| dataset.train_path / eval_path / prompt_template_path | 见 GSM8K YAML | 数据和模板位置。相对路径基于启动目录解析，模板与评估路径可为 null |
| dataset.max_samples / shuffle / seed | null / true / 42 | 样本上限、打乱开关、数据随机种子。MATH 另有 difficulty_filter（1–5）和 subject_filter |
| generation.max_new_tokens / temperature / top_p / top_k | 256 / 1.0 / 0.9 / -1 | 每条回答的新 token 上限、温度与采样截断。top_p 在 (0, 1] 内，top_k 为 -1 或正整数 |
| generation.do_sample / stop / stop_token_ids / ignore_eos | true / [] / [] / false | 是否采样、停止字符串、停止 token、是否忽略 EOS |
| reward.functions / reward.aggregation | [] / mean | 非空列表优先于 type，支持 mean 和 weighted_sum，见[评分配置](rewards.md) |
| reward.workers | 0 | 每个训练进程的评分线程数，0 表示主线程同步评分 |
| reward.type / reward.format_weight | gsm8k_reward / 0.1 | 单项奖励选择与可供插值的格式权重。只有显式配置 format_reward 才会加入格式分 |

[训练与采样默认值](../configs/train.yaml) · [GRPO 默认值](../configs/algo/grpo.yaml) · [GSM8K 配置](../configs/dataset/gsm8k.yaml) · [MATH 配置](../configs/dataset/math.yaml)

## 分布式引擎与优化器

| 字段 | 默认值 | 设置依据 |
| --- | --- | --- |
| engine.model_id | meta-llama/Llama-2-7b-hf | 模型 ID 或本地路径，也传入 rollout 配置 |
| engine.compute_dtype / param_dtype | bfloat16 / float32 | 均接受 float16、bfloat16、float32。适配器将 compute_dtype 转成 Trainer 的 bf16/fp16 标志；param_dtype 当前保留在解析配置里 |
| engine.sharding_strategy / cpu_offload | FULL_SHARD / false（FSDP） | 可选 FULL_SHARD、SHARD_GRAD_OP、NO_SHARD。cpu_offload 控制 FSDP 参数卸载；DDP 要求分片策略为 null 且此开关关闭 |
| engine.gradient_checkpointing / find_unused_parameters | false / false | 前者控制激活重计算，后者传给 DDP |
| engine.learning_rate / weight_decay / max_grad_norm | 1e-5 / 0 / 1 | 学习率、权重衰减、梯度裁剪阈值 |
| engine.lr_scheduler / warmup_steps | cosine / 100 | 调度器可选 cosine、linear、constant，预热按更新步计 |
| engine.optimizer | adamw | native 可选 adamw、sgd；hybrid 可选 adam、adamw、sgd、muon |
| optimizer.cpu_ratio / sub_group_size | 1.0 / 1000000000 | hybrid 使用。本地元素数达到阈值后封组，再按子组数量分配设备；CPU 实际更新的元素占比可能偏离配置比例 |
| optimizer.kwargs | {} | hybrid 透传给底层算法的额外参数，如 eps。学习率和权重衰减统一使用 engine 字段 |

对 GPU 上的参数，hybrid 的 cpu_ratio 为 0、1 时分别在 GPU、CPU 更新，介于两者之间时按组分配。做混合更新实验时保持 engine.cpu_offload=false，使分配到 GPU 的组有 GPU 参数分片可用。Muon 需要适用的二维参数；当前包装层会拒绝对普通 Muon 传入分片矩阵。配置适配器不会自动为向量和矩阵选择两套算法。[混合优化器配置](../configs/optimizer/hybrid.yaml) · [实际更新逻辑](../kirl/engine/optim.py)

接入训练时，`resolved = resolve_train_config(cfg)` 的 `resolved.training_args` 用于构造 `TrainingArguments(**resolved.training_args)`。将这个对象作为 Trainer 的 `args`，并将 `resolved.optimizer_cls_and_kwargs` 作为 Trainer 的同名参数传入。只传 training_args 会漏掉 hybrid 的优化器选择。[适配器](../kirl/config/adapters.py) · [GRPOTrainer](../kirl/algorithms/grpo.py)

## Rollout、观测与输出

- **推理资源**：rollout.gpu_memory_utilization 默认为 0.4，tensor_parallel_size 为 1。max_model_len、max_num_seqs、max_num_batched_tokens 默认为 null。显式设置 max_model_len 时必须大于 generation.max_new_tokens，给 prompt 留出空间。enable_sleep_mode、enforce_eager、trust_remote_code 默认关闭。[vLLM 默认配置](../configs/rollout/vllm.yaml)
- **日志和评估**：log_interval、eval_interval、save_interval 分别默认 10、100、500 个更新步，适配器将它们映射为 logging_steps、eval_steps、save_steps。eval_examples 默认为 500，留给评估流程消费。设置 eval_steps 本身不会启动评估。[适配器](../kirl/config/adapters.py)
- **输出路径**：output_dir 默认 ./outputs。Hydra 在其下创建按日期和时间区分的运行目录，示例将其作为本次 output_dir 并写入 resolved_config.yaml。best_checkpoint_dir 默认相对此运行目录的 checkpoints/best。resume_from_checkpoint 默认 null，相对恢复路径从启动目录解析。[训练配置](../configs/train.yaml)
- **随机性与分析**：seed 默认 42，deterministic 默认 true。profiler.global.mode 默认 off，global.ranks、sample_every_steps、trace_iterations 控制采集范围，global.output_dir 默认是本次运行目录下的 profile。profiler.torch 控制活动类型和内存跟踪，profiler.vllm 控制推理侧跟踪。[Profiler 字段](../configs/profiler/default.yaml) · [KiRL Profiler 说明](kirl_profiler.md)

## 给项目增加配置

新增已有组的预设时，在 configs 对应子目录增加 YAML，然后通过命令行选择，或修改 train.yaml 的 defaults 设为默认。新增结构化字段时，还要在对应 schema 声明类型和默认值，并在适配器或实际使用方消费它。对于 engine、algo、dataset 等有名称白名单的组件，还要更新 registry.yaml。优化器算法的允许值和类映射目前维护在 adapters.py。验证时先用 `--cfg job --resolve` 核对组合结果，再运行去掉该选项的入口检查 KiRL 的约束和路径解析。[Schema](../kirl/config/schema.py) · [名称注册表](../kirl/config/registry.yaml) · [适配器](../kirl/config/adapters.py)
