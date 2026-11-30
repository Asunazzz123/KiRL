**可调用 GRPO 训练与分布式模型导出**

实现对应根目录 `temp_design.md` 的 Stage 1–6。关键代码注释标出所属阶段和职责。

| 阶段 | 实现位置 | 职责 |
|---|---|---|
| Stage 1 | `kirl/engine/inference/{cuda_ipc,vllm_ipc,vllm_ipc_worker}.py`，Trainer/FSDP 接口 | 每个训练 rank 使用同 GPU 的独立 vLLM worker，以 CUDA IPC 同步权重。 |
| Stage 2 | `kirl/config/{schema,adapters}.py` | 解析 FSDP、优化器放置、采样及 worker 配置，不启动模型或设备。 |
| Stage 3 | `kirl/engine/checkpoint.py` | 所有 rank 参与模型导出，主 rank 写产物，恢复临时 FSDP 设置。 |
| Stage 4 | `kirl/pipeline/train.py` | 装配 Trainer、backend、Probe，发布初始权重，训练、可选导出及清理。 |
| Stage 5 | `examples/gsm8k_grpo.py`、`examples/qwen35_rl/` | 模型加载、数据及 reward、实验审计和 SFT→RL 约束。 |
| Stage 6 | `tests/test_grpo_pipeline.py`、配置/导出/实验测试及双卡验收模块 | 验证可复用接口、异常生命周期和真实分布式路径。 |

**Python 调用**

以下代码放在自己的配方入口中。模型与 tokenizer 已由调用方加载；数据使用 `BaseDataset`，每个样本包含 `prompt` 和 `solution`。模型必须是完整加载、尚未分布式包装的 HF `PreTrainedModel`。

```python
from kirl.config import resolve_train_config
from kirl.datasets import BaseDataset
from kirl.pipeline.train import train_grpo

config = resolve_train_config({
    "output_dir": "outputs/my-run",
    "num_steps": 20,
    "batch_size": 1,
    "gradient_accumulation_steps": 1,
    "engine": {
        "name": "ddp",
        "model_id": "/models/my-model",
        "compute_dtype": "bfloat16",
        "learning_rate": 1e-6,
        "warmup_steps": 0,
    },
    "algo": {"group_size": 4, "beta": 0.01},
    "rollout": {"gpu_memory_utilization": 0.25, "tensor_parallel_size": 1},
    "ipc": {"worker_python": "/envs/vllm/bin/python"},
    "training_args": {"report_to": "none"},
}, external_inputs=True)

result = train_grpo(
    config,
    model=model,
    tokenizer=tokenizer,
    train_dataset=BaseDataset(samples),
    reward_fn=reward,
    export_dir="outputs/my-run/final-model",
)
print(result.global_step, result.metrics, result.export_dir)
```

`reward(completions, solutions)` 返回按样本对齐的分数列表。模型架构和 tokenizer 必须与 `engine.model_id` 所指定的 rollout 初始模型兼容；入口在首次生成前发布调用方的实际权重。

默认 backend 限于 Linux/CUDA、每 rank 一个 TP=1 worker。CPU 测试或其他后端可通过 `generation_backend=` 注入，实现 `generate()` 和同步消费参数的 `update_weight()`。传入 backend/probe 由调用方关闭；入口只关闭自己创建的 backend/probe。进程组由 launcher/调用方管理。

默认 IPC 路径不支持 `engine.cpu_offload=True` 的 FSDP 参数 CPU offload，会在启动 worker 前拒绝该配置；优化器 `optimizer.mode=hybrid` 的 CPU 放置仍受支持。

`trainer_factory=` 接收与 `GRPOTrainer` 相同的构造参数，返回 Trainer 实例；配方可在工厂中使用审计子类、绑定回调。普通回调也可通过 `callbacks=` 传入。reference 准备、初始发布和更新发布先于实验观察回调。

**配置和发布语义**

- 已提供模型、数据和 reward 时使用 `external_inputs=True`；无需注册自定义数据或伪造数据文件路径。
- FSDP 使用 `engine.fsdp_version`、`engine.transformer_layer_cls_to_wrap`、`engine.activation_checkpointing`。`engine.param_dtype` 明确控制参数存储精度。
- `optimizer.mode=native` 使用原生优化器；`optimizer.mode=hybrid` 配合 `cpu_ratio/sub_group_size` 控制优化器放置。`engine.cpu_offload` 是另一项 FSDP 参数放置设置。
- `training_args` 只补充 Trainer 选项；学习率、步数、FSDP 等派生参数通过专门字段设置，避免两个来源冲突。
- `num_steps=-1` 配合 `training_args.num_train_epochs` 使用按 epoch 训练，保留 Qwen SFT→RL 脚本原来的行为。
- 发布版本统计已收到确认的发布次数，包含初始发布。梯度累积中的 microstep 不增加版本；跳过的优化器更新也不增加版本，因此版本不等于 `global_step`。

**导出和续训**

```python
from kirl.engine.checkpoint import export_hf_model

# 所有训练 rank 都调用；destination 必须是共享路径。
export_hf_model(trainer, "outputs/run/export-step-50", metadata={"label": "evaluation"})
```

导出包含 HF 权重、模型配置和已注册 tokenizer。`kirl_metadata.json` 标记 `artifact_type=hf_model_export` 与完成状态。每次导出使用新目录；已有模型导出不会被覆盖。导出过程中临时切换的 FSDP state-dict 类型及相关配置随后恢复。

这不是完整续训 checkpoint。续训使用 Trainer 的 `checkpoint-N/`，包含 optimizer、scheduler、训练状态、RNG，以及本入口保存的 `kirl_resume.json`。通过 `resume_from_checkpoint` 指向该目录，同时重新加载**最初的模型权重**传入入口；入口先从它重建 frozen reference，再让 Trainer 恢复 policy。reference 指纹及算法/采样/优化器配置不一致时拒绝恢复。只加载最终 policy 并作为 reference，会改变 KL 目标。

主 rank 可捕获的序列化错误会通知其他 rank。进程被杀死、设备故障或 collective 失效仍依赖分布式超时和 launcher 结束任务。

**示例迁移**

两份 Hydra CLI 都调用 `examples/gsm8k_grpo.py` 的配方，再进入同一个公共训练入口：

```bash
python examples/train_grpo_gsm8k.py engine.model_id=/models/model dataset.train_path=/data/gsm8k.jsonl ipc.worker_python=/envs/vllm/bin/python
python examples/train_grpo_gsm8k_rl.py sft_checkpoint=/exports/sft dataset.train_path=/data/gsm8k.jsonl ipc.worker_python=/envs/vllm/bin/python
```

最终模型写到运行目录的 `final-model/`，没有自动 best 选择。多 rank 运行 Hydra 时指定同一个 `hydra.run.dir`，避免每个进程生成不同的时间戳目录。

公共入口暂不支持 Trainer 在线评估，拒绝启用在线评估策略、`load_best_model_at_end`、`save_strategy=best` 或 `save_only_model`。评估和 best 选择由实验侧针对 HF 导出进行；Trainer 定期保存完整续训 checkpoint，模型单独导出使用 `export_hf_model()`。

Qwen 配方保留视觉参数冻结、cache 设置、prompt、长度过滤、数值判分和审计 JSONL。`examples/qwen35_rl/backend.py` 只包装公共 IPC 后端记录实验日志，不再逐参数写 CPU 临时文件。`kirl-stage.json` 仍由配方写入并校验 run、优化器组和阶段。

**Stage 6 验证**

本次 CPU 验证环境：Python 3.12.10、PyTorch 2.15.0+cpu、Transformers 5.20.2、Accelerate 1.15.0。此版本记录不代表已验证 CUDA/vLLM 环境。

完整 CPU 测试阶段已取得 **128 passed、30 skipped**；其中 skip 包含需要 CUDA/分布式环境或可选依赖的测试。新增检查后的最终计数以本次交付的测试报告为准。

CPU 单元与小模型训练测试：

```bash
python -m pytest -q tests/test_train_config.py tests/test_cuda_ipc.py tests/test_grpo_pipeline.py tests/test_qwen_recipe.py tests/test_reference_lifecycle.py
```

真实 IPC/FSDP2 验收独立运行，避免多个测试的 Accelerate 全局状态互相干扰。它在共享目录内创建 tiny Llama 和 tokenizer，无需下载模型；验证初始同步、两次更新、训练中途导出后继续训练、FSDP 设置恢复、最终模型重载、reference 冻结和 worker 退出：

```bash
export KIRL_VLLM_PYTHON=/envs/vllm/bin/python
export KIRL_IPC_TEST_DIR="$(mktemp -d /tmp/kirl-ipc-acceptance-XXXXXX)"
torchrun --standalone --nproc_per_node=2 -m pytest -q tests/test_grpo_ipc_distributed.py
```

已有 FSDP1/FSDP2 reference 和参数发布检查：

```bash
torchrun --standalone --nproc_per_node=2 -m pytest -q tests/test_fsdp_reference.py
```

分布式导出单独验证 DDP、FSDP1 和 FSDP2 三种模式：

```bash
torchrun --standalone --nproc_per_node=2 -m pytest -q tests/test_checkpoint_export_distributed.py
```

Qwen 的两组短程训练在准备好本地模型、JSON 数组格式的训练数据和独立 worker 环境后运行；每个命令使用新的输出目录：

```bash
for mode in fullgpu cpu-offload; do
  torchrun --standalone --nproc_per_node=2 examples/train_grpo_qwen35_4b.py \
    --model /models/qwen35-4b-base --data /data/qwen-train.json \
    --output "outputs/acceptance-${mode}" --optimizer "$mode" \
    --steps 10 --rollout-python /envs/vllm/bin/python --profile
done
```

SFT→RL 交接仍使用 `examples/qwen35_rl/sft_rl.sh`；通过 `SFT_STEPS=2 RL_STEPS=2` 先执行短程检查。该脚本中的环境路径和数据路径属于实验配置，运行前按目标机器设置。

Windows 环境只验证 CPU 路径；真实 CUDA IPC、双卡 FSDP 和 Qwen 吞吐必须在上述 Linux 环境运行后才算通过。CPU 测试通过和 GPU 测试 skip 不等价于双卡验收完成。训练进程版本写入输出目录的 `runtime_versions.json`；worker 环境版本记录在每个 rank 的 vLLM 日志中。
