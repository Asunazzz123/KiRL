# KiRL Profiling

## 结构与职责

```text
ProfilerSettings
├── global: ProfilerConfig       开关、rank、采样频率、trace 窗口、输出目录
├── nsight: NsightProfilerConfig 进程树采集控制、NVTX 标记、外部报告目录
├── torch: TorchProfilerConfig   CPU/CUDA activity、shape、stack、memory
└── vllm: VLLMProfilerConfig     vLLM 引擎侧 trace 配置
                 ↓
create_probe(...) → Probe / NullProbe
├── step(update_step)            设置 optimizer update 编号
├── iteration(id)                管理一次迭代及其 trace 采集窗口
├── stage(name)                  记录阶段 host wall time 与嵌套关系
├── metric(...)                 写入 CPU 标量或有界结构化指标
├── collect_backend_metrics()   显式读取后端指标
└── close()                     排空输出队列并写入最终状态
        ├── JsonlSink → records.jsonl / status.json
        └── adapters
            ├── TorchProfilerAdapter → Chrome trace JSON
            ├── NsightProfilerAdapter → CUDA Profiler API + NVTX
            └── VLLMProfilerAdapter → vLLM worker trace 目录引用

build_report(run_directory) → RunReport → export(report_path)
```

源文件位于 `kirl/profiler/`。配置示例为 `configs/profiler/default.yaml`。
`Probe` 不持有训练模型，不执行 GPU/rank 同步；创建者负责关闭它。
同一 worker 的阶段、指标与采集窗口应共享其 Probe。不同 worker 各自创建
Probe，并通过相同 `run_id` 关联。

| mode | 行为 |
| --- | --- |
| `off` | 返回 `NullProbe`，不生成 profiling 文件 |
| `basic` | 记录调用方提供的阶段和指标 |
| `sampled` | 仅在 `update_step % sample_every_steps == 0` 时记录 |
| `trace` | 记录阶段和指标，在指定 `trace_iterations` 中启动已挂载的 adapter |

`step()` 只设置编号，不会启动 trace；trace 由 `iteration()` 控制。
未选中的 rank 返回 `NullProbe`。默认配置为 `mode: off`、仅选 rank 0。

## Nsight Systems

KiRL 的全局采集单位是**一个外部 `nsys` 会话下的进程树**。在单机上将
`nsys profile` 放在 `torchrun` 外面，避免每个 rank 各自启动一个采集器。
先在有 NVIDIA GPU、CUDA 版 PyTorch 和 `nsys` 的机器上运行 SFT 示例：

```bash
MODEL=/path/to/local-causal-lm
OUT=outputs/nsight-sft
mkdir -p "$OUT"
uv run --no-sync nsys profile --trace=cuda,nvtx,osrt --cuda-trace-scope=process-tree \
  --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=repeat \
  --output="$OUT/kirl-%h-%p" \
  torchrun --standalone --nproc-per-node=2 -m examples.bench_sft_offload \
  --model "$MODEL" --output-dir "$OUT" --steps 6 --nsight-steps 2 4
```

`2 4` 表示第 3、5 次更新。`repeat` 让同一会话响应多次启停。训练退出后在
`$OUT` 中检查 `.nsys-rep`，用 Nsight Systems 打开，在 NVTX 行搜索
`kirl/sft/train/rank-0/iteration-2-capture-1`。KiRL 记录在 `$OUT/profile/sft/`。
单卡改为 `--nproc-per-node=1`。不传 `--nsight-steps` 时此示例不启用 Probe。

### 在自己的训练入口中使用

Hydra 选择 `profiler=nsight` 会继承默认配置，打开 `trace`，选中所有 rank 和
编号 `2` 的更新。可覆盖 `'profiler.global.trace_iterations=[2,4]'` 和
`profiler.nsight.report_dir=outputs/nsight-grpo`。把 `resolve_train_config()`
返回的完整 `config.profiler` 交给工厂，而非只传 `global_config`：

```python
from kirl.algorithms import GRPOTrainer
from kirl.profiler import create_probe

with create_probe(config.profiler, run_id=run_id, rank=training_args.process_index, algorithm="grpo") as probe:
    trainer = GRPOTrainer(args=training_args, probe=probe, **trainer_kwargs)
    trainer.train()
```

所有进程使用同一个 `run_id` 和输出根目录；需要观察 RPC 或 IPC 时，也把这个
`probe` 传给所在进程的 rollout backend。Torch 和 vLLM adapter 仍由调用方显式注入。
不要在同一个 Nsight 会话中启用 Torch CUDA 或 vLLM Torch 采集。

| 配置 | 语义 |
| --- | --- |
| `nsight.enabled` | 仅在 `global.mode=trace` 且命中窗口时启用；不自动执行 `nsys` |
| `nsight.capture_rank` | 默认全局 rank 0，必须被选中。只有该 rank 调用 CUDA profiler start/stop。设为 `null` 时只发 NVTX，外部采集不要等待 `cudaProfilerApi` 触发 |
| `nsight.report_dir` | 可选，填写 `nsys --output` 的父目录。相对路径以启动目录为基准。未设置时不记录报告引用 |

`global.ranks` / `all_ranks` 只控制哪些进程写 KiRL 记录和 NVTX，不过滤 `nsys`
采集的 CUDA 事件。每个选中的 rank 都会标记自己的阶段，但窗口边界由控制 rank
决定。不会额外等待其他 rank 或 GPU，边缘处可能截断异步 kernel 或较慢 rank 的工作。
如需检查完整重叠关系，设 `capture_rank=null` 并从启动命令中去掉两个 `--capture-range*` 参数，
短跑一次全程采集。独立启动的远端 worker 不在这棵进程树中。

报告由 `nsys` 写出。配置目录后，每个成功结束的本地窗口只记一条 `pending`
目录引用；多个 rank 可以指向同一目录，不等于生成了多份报告。未挂载外部采集器时，
即使 CUDA API 调用成功也不能据此确认存在报告。后端异常记录为 `failed`，不重跑训练。

## 输出形式与目录

通过当前 Hydra 入口解析配置时，`global.output_dir: profile` 相对于本次
Hydra run 输出目录解析。以项目根目录启动、使用默认输出配置为例：

```text
outputs/<日期>/<时间>/
├── resolved_config.yaml
└── profile/
    └── <run_id>/
        ├── <role>-r0-p<pid>-<随机ID>/
        │   ├── records.jsonl
        │   ├── status.json
        │   └── iteration-<id>-capture-<次数>/
        │       └── torch/
        │           └── trace.json
        ├── <role>-r1-p<pid>-<随机ID>/
        │   ├── records.jsonl
        │   └── status.json
        └── profile_report.json          手动生成的每 run 汇总
```

直接使用 `ProfilerConfig()` 时，其默认输出根目录为 `./outputs/profile`；
最终目录始终是 `<config.output_dir>/<run_id>/<session_id>/`。
可从 `probe.session_dir` 和 `probe.record_path` 获取实际路径。

| 文件 | 内容与生成时机 |
| --- | --- |
| `records.jsonl` | 每行一条 `stage`、`metric` 或 `artifact` 记录；后台线程缓冲写入，默认每 64 条或 5 秒刷新 |
| `status.json` | `close()` 时保存配置、adapter、运行时长、写入/丢弃/待写数量和错误 |
| `torch/trace.json` | 选定窗口结束时导出；包含已启用 activity 的事件，可用 Perfetto 等工具查看 |
| `profile_report.json` | 调用 `build_report()` 后显式 `export()` 生成，不会自动产生 |

JSONL 的公共字段包含 `run_id`、`session_id`、`role`、`rank`、`host`、
`pid`、`iteration_id`、`update_step`、`policy_version`、`capture_id`、
`timestamp_ns` 和 `data`。阶段数据包含名称、父子 span、耗时及失败标记；
指标数据包含名称、值、单位、类型、backend 和 labels。

vLLM 的实际 trace 由 worker 写入 `vllm.torch_profiler_dir`，不会自动跟随
上述 Torch trace 目录。该目录应对 worker 可访问；JSONL 中仅保存目录引用，
状态为 `pending`，不代表文件已经刷新或下载到本机。

## 每次 run 构建报告

在所有 worker 退出采集窗口并关闭各自 Probe 后，由一个汇总进程执行。
分布式运行时先收集各 worker 的完整 session 目录（含 JSONL 和状态文件），
放到同一 run 目录下。仅关闭 rank 0 的 Probe 不足以保证其他 rank 写入完成。



`build_report()` 递归查找目录内的 `records.jsonl`，也接受单个 JSONL 路径或
路径列表。每 run 汇总应传入对应的 `<run_id>` 目录，避免混入其他实验。
对已经关闭的同一批记录重复执行，会覆盖指定报告文件，不修改原始记录。

调用方式:

```python
from pathlib import Path
from kirl.profiler import build_report

# 所有 worker 已关闭 Probe，日志也已收集到 run_dir。
run_dir = Path(profile_output_dir) / run_id
report = build_report(run_dir)
report.export(run_dir / "profile_report.json")
```

报告字段如下：

| 字段 | 含义 |
| --- | --- |
| `runs` | 输入记录中的 run ID |
| `stages` | 按 session、阶段、计时类型和是否处于 trace 窗口分组的次数、总时长、最小/最大/平均时长、失败次数 |
| `metrics` | 按 session、backend、名称、单位、类型、labels、trace 窗口分组的观测次数和最后读取的指标值 |
| `artifacts` | trace 文件或目录引用及状态 |
| `sessions` | 各 session 的最终 `status.json` |
| `warnings` | 缺少最终状态、丢记录、未排空、损坏记录等提示 |

指标不会自动取平均或累加 counter；多个文件的遍历顺序也不等同于全局时间顺序。
阶段计时为无设备同步的 host wall time，嵌套阶段及各 rank 时长不能直接相加
作为端到端耗时。报告始终包含这条计时解释，不表示采集本身失败。

## 当前接入状态

`SFTTrainer.train()` 和 `GRPOTrainer.train()` 使用 `on_step_begin` 时的
`state.global_step` 作为从 0 开始的窗口编号。一次窗口包含所有 `train.microstep`、
`train.optimizer` 和实际执行的 `weight_sync`。GRPO 还标记 `grpo.rollout`、
其中的 `grpo.reward`、`grpo.policy_forward` 及启用 KL 时的 `grpo.reference_forward`。
当 `algo.recompute_old_log_probs=true` 时，`grpo.old_log_prob` 包含无梯度策略前向和逐 token 取分。
PPO 的 `ppo.old_values` 记录 Critic 估值。独立模式开启重算时该区间也包含 Actor 前向，共享模式始终包含共享主干前向。`ppo.old_log_prob` 只记录随后提取旧概率的耗时。
关闭开关时不会产生这两个旧概率区间。
若调用者已经打开 `probe.iteration()`，Trainer 不再嵌套窗口。调用者仍负责关闭 Probe、
轮询后端指标和汇总报告。`examples/train_grpo_gsm8k.py` 加上 `--cfg job` 时只打印配置。
