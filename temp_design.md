**GRPO 公共训练入口与分布式模型导出：可行性评审及实施计划**

评审日期：2026-11-30。

这个方向可行，模块边界也合理。但实施不能只是搬走两段代码：需要先对齐 develop 的基础能力，再处理已有入口、配置覆盖和资源生命周期。

本次核对的是 `feat/qwen-3.5-4b-base-rl`（`8265159`）与本地 `origin/develop`（`f6e590b`）。H20 部分能看到 develop 中的实验报告，完整运行快照不在当前工作区；以下是源码评审结论，尚未进行双卡运行验证。

**现有代码里，需要修正或补充的判断**

| 核对结果 | 对实施的影响 |
|---|---|
| 当前分支已经有 [`run_grpo()`](kirl/pipeline/train_grpo.py#L19)，其中绑定了数据集工厂、GSM8K reward、模型路径加载和 `vLLMEngine`。 | 新入口需要替代这套装配逻辑，不能再增加一条并行训练路径。另外，现有函数把最终模型保存到 `best` 目录，并没有实际进行 best 选择。 |
| Qwen 仍通过 [`IsolatedVLLMBackend`](examples/qwen35_rl/backend.py#L73) 逐参数写 CPU 临时文件；`VLLMIPCBackend` 在本地 develop 引用中。 | 应复用 develop 的 IPC 实现。第一版默认部署范围明确为 **Linux/CUDA、每 rank 一个 TP=1 worker**。 |
| [`TrainConfig` 适配器](kirl/config/adapters.py#L158) 尚不能完整表达 Qwen 实验的 FSDP2 配置；develop 已增加 optimizer placement 配置。 | “复用配置”需要补齐适配。尤其不能把优化器 CPU 放置与 FSDP 参数 CPU offload 混为一谈。 |
| 实验 [`export_model()`](examples/qwen35_rl/training.py#L48) 未恢复 FSDP 设置；[`CheckpointManager.save()`](kirl/engine/checkpoint.py#L86) 只保存模型和元数据，元数据写入也没有主 rank 限制。 | 导出必须单独定义分布式行为和异常处理，不能沿用“调用 save 就得到完整续训 checkpoint”的理解。 |
| 当前权重同步发生在优化器更新之后；[reference policy](kirl/distributed/ref_policy.py#L56) 明确不进入自动 checkpoint。 | 公共入口还要处理**首次 rollout 前的权重一致性**。续训时既要同步恢复后的 policy，也必须重建原始 reference。 |

建议最终形成两个公共入口：

- `kirl.pipeline.train.train_grpo(...)`：接收已解析配置，以及调用方提供的模型、tokenizer、数据和 reward，负责装配与执行。
- `kirl.engine.checkpoint.export_hf_model(...)`：从活动 Trainer 导出可重新加载的 HF 模型，供 GRPO、SFT 和实验回调共同使用。

模型加载、prompt、评分、SFT→RL 约束、审计计时和报表继续留在实验侧。第一版沿用现有 HF 模型和 `BaseDataset` 的 `prompt/solution` 数据契约，不同时扩展成任意模型、任意数据格式框架。

**阶段 1：对齐 develop 依赖，确定迁移基线**

**做什么：** 整合 develop 的 IPC 后端、CUDA buffer/worker、优化器配置，以及实际依赖的 Trainer/FSDP 变更。逐项处理与 Qwen 分支的差异，保留当前分支的 SFT 配置及 `remove_unused_columns=False` 等必要行为。

**为了什么：** 后续提炼建立在同一套底层实现上，避免把旧文件传权重方案带进公共入口。

**验收标准：**

- IPC worker 能从指定独立 Python 环境启动，并确认绑定正确的物理 GPU。
- 已有 reference、参数 gather、优化器和 IPC buffer 测试通过。
- 记录验证使用的 PyTorch、Transformers、Accelerate、vLLM 版本及代码提交；不依赖宽泛版本声明推断兼容性。

**阶段 2：补齐配置与公共接口契约**

**做什么：** 扩展现有 `kirl.config`，表达 FSDP 版本、wrap 层、activation checkpointing、优化器放置及 IPC 启动参数。实验标签映射到配置：`fullgpu` 对应现有原生优化器路径，`cpu-offload` 对应 hybrid optimizer 的 CPU 放置。

调用方已经提供数据和 reward 时，公共路径不再要求它们注册为 GSM8K/MATH，也不强制提供无用的数据文件路径。明确返回结果包含训练指标、步数和可选导出路径，不默认称为“best”。

**为了什么：** 下一组实验真正能通过替换输入对象和配置复用训练，而不用绕过校验或修改库代码。

**验收标准：**

- 非 Qwen 模型、自定义数据和 reward 能完成配置解析。
- 解析配置不启动 worker、不初始化训练设备。
- FSDP、优化器、采样参数实际传到执行层；例如当前 `_setup_generation()` 未透传的 `stop/top_k` 等字段得到处理或明确拒绝。
- IPC 不支持的 TP 配置在启动资源前报错。

**阶段 3：提炼分布式 HF 导出**

**做什么：** 实现 `export_hf_model()`。所有参与 gather 的 rank 都调用；主 rank 写导出元数据；临时改变的 FSDP state-dict 类型及相关配置在 `finally` 中恢复。补齐非 FSDP 分支、导出完整性检查和可捕获写入失败的跨 rank 通知。

区分两类产物：

| 产物 | 契约 |
|---|---|
| HF 模型导出 | 权重、模型配置、tokenizer 等，可评估或作为新训练阶段的初始模型。 |
| Trainer 续训 checkpoint | 恢复 policy、optimizer、scheduler、训练进度和 RNG；reference 的原始来源另有明确约定。 |

`run_id/optimizer/stage` 的实验校验仍由实验侧解释，公共导出器不理解这些业务规则。

**为了什么：** 让“可加载模型”和“可继续训练”成为明确、可测试的两种能力。

**验收标准：**

- 单进程、DDP、FSDP1/FSDP2 的声明支持范围分别通过测试。
- 导出模型可重新加载；小模型权重或固定输入输出与导出前一致。
- 成功和可捕获失败后，FSDP 设置均恢复；训练中途导出后仍能继续更新。
- 主 rank 写入失败不会让其他 rank 永久停在末尾 barrier；失败产物不会被标记为成功导出。

**阶段 4：实现统一 GRPO 调用入口**

**做什么：** 装配 TrainingArguments、默认 IPC backend、Probe 和 GRPOTrainer，执行训练及可选最终导出。允许注入 backend、probe，以及 Trainer 工厂，让实验仍能使用 `AuditedGRPOTrainer` 和自定义回调。

生命周期遵循“谁创建、谁清理”：入口关闭自己创建的 worker/probe；调用方提供的资源由调用方管理，已有进程组不能无条件销毁。

首次 rollout 前发布已准备好的 policy；续训则在恢复权重后发布。后续沿用“成功优化器更新后发布”的现有回调。

**为了什么：** 把稳定的装配和生命周期变成可调用能力，同时保留实验扩展位置。

**验收标准：**

- 小模型通过公共入口完成真实 Trainer 更新，指标和训练结果能够返回。
- 首次生成使用传入或恢复后的 policy；梯度累积不会导致重复发布，跳过更新时不会发布新版本。
- 发布版本表示成功发布次数，不要求等于 `global_step`。
- 初始化、训练、导出失败均能清理本次创建的资源，且不掩盖原始异常。
- 续训测试验证 optimizer/scheduler/步数及原 reference；不能把 HF 导出目录误当作完整续训输入。

**阶段 5：迁移 Qwen 与 Hydra 调用方**

**做什么：** Qwen 脚本保留模型加载、样本构造、数值 reward、审计和阶段编排，改为调用公共训练入口。SFT 配方只复用公共导出能力，不新增一套 SFT 装配抽象。

更新现有 `run_grpo()` 的仓库内调用方，让 Hydra 示例也使用同一训练实现。Qwen 旧文件传输 backend 退出默认路径；需要保留的 rollout/sync 审计日志由实验包装层记录。

**为了什么：** 用真实调用方证明边界成立，消除重复装配代码。

**验收标准：**

- Qwen、Hydra 示例均进入同一个 `train_grpo()`。
- 公共入口不导入 Qwen 模块，也不写死 GSM8K reward。
- 原有 prompt、过滤、评分、优化器分组及 `require_sft_export()` 校验保持原语义。
- `ExperimentLog`、`PhaseTiming`、best 选择和报表仍在实验侧；回调顺序保持正确。

**阶段 6：完成复用与双卡验收**

**做什么：** 分三层验证，并补齐调用文档：

| 验证层 | 验收内容 |
|---|---|
| CPU 小模型 | 使用现有 tiny Llama 类测试资源和自定义 reward，验证公共入口、异常清理、配置传递、导出与续训契约。 |
| Linux 双卡 | 验证真实 IPC、分布式 gather、导出后继续训练、导出重载及 worker 退出。 |
| Qwen 实验 | `fullgpu`、`cpu-offload` 各执行短程训练；验证 policy 更新、reference 冻结、reward 有效和 SFT→RL 交接。 |

**为了什么：** 同时证明“现有实验可迁移”和“下一组实验可复用”。

**验收标准：**

- 第二个模型和自定义任务只替换输入对象及配置，无须修改 `kirl/`。
- Qwen 短程运行无非有限 loss、无陈旧 policy、无遗留 worker/socket。
- 性能对比使用同机器、同配置的 IPC 基线和相同计时口径；300 步完整实验及准确率提升不作为这次结构提炼的必要门槛。

**实施状态（2026-11-30）**

六个阶段的代码、示例迁移、测试和调用文档已写入当前工作区。关键实现以 `# Stage N: 职责说明` 注释标明归属。未执行真实 Linux 双卡训练，因此硬件相关验收仍待完成。

| 阶段 | 已实现内容 | 验证状态 |
|---|---|---|
| Stage 1 | develop 的 CUDA IPC、Trainer/FSDP 准备逻辑与优化器配置接入。 | CPU buffer、reference 与优化器回归通过；真实 worker/GPU 待验收。 |
| Stage 2 | 外部数据/reward 输入、FSDP2、优化器放置、IPC 参数及采样配置。 | 配置测试通过；不支持组合在启动资源前拒绝。 |
| Stage 3 | `export_hf_model()`、主 rank 写入/错误广播、临时 FSDP 设置恢复和完成标记。 | CPU 导出重载及故障测试通过；DDP/FSDP1/FSDP2 双卡测试已编写，未运行。 |
| Stage 4 | `train_grpo()`、首次权重发布、资源所有权、Trainer 续训及原 reference 指纹校验。 | 小模型训练、梯度累积、异常清理、导出与续训一致性测试通过。 |
| Stage 5 | Qwen/Hydra 共用入口，SFT 复用导出，实验审计和评分保留在 examples。 | 配方与 CLI 检查通过；Qwen 两组短程训练待验收。 |
| Stage 6 | CPU 回归及真实双卡验收测试，运行版本记录和使用文档。 | 当前环境完整 pytest 结果：128 passed、30 skipped。跳过包含分布式/GPU 条件和可选依赖。 |

验证环境：Python 3.12.10、PyTorch 2.15.0+cpu、Transformers 5.20.2、Accelerate 1.15.0。

执行命令：

```powershell
.venv/Scripts/python.exe -m pytest -q --basetemp=.venv/test-runs/final-all-1
.venv/Scripts/python.exe -m compileall -q kirl examples tests
git diff --check
```

第一版边界：在线 Trainer 评估与 best 选择留在实验侧；模型单独导出使用 `export_dir`，不允许 `save_only_model` 生成不完整续训产物。默认 IPC 暂不支持 FSDP 参数 CPU offload，优化器 CPU 放置继续支持。导出使用新目录，不覆盖已有模型导出。

接口示例、续训契约与 Linux 双卡验收命令见 [调用与验收文档](docs/grpo-pipeline.md)。
