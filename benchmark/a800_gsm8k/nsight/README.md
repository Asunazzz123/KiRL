# 双 A800 单步 Nsight Systems 复采

本目录适用于上一轮 [GSM8K 20 步实验](../README.md) 的部署环境。目标是获取每个组合的单步 `.nsys-rep`。三步运行从 Qwen3.5-4B-Base 初始权重开始，第 1、2 步预热，只对第 3 步打开采集。每步全局 4 题 × 4 答，第 3 步对应从 0 开始编号的 8–11 题。slime PPO 单独使用 Megatron。输出不包含训练后权重。

## 复采

需要先保留上一次实验的四套部署和样本，原始目录分别是 `/root/autodl-tmp/rlbench/{kirl,verl,slime}` 和 `/root/rlbench-mega`。复采使用独立源码副本，复用原虚拟环境、模型、数据和编译缓存。原来的 20 步结果目录不参与写入。将本目录下的 .py 和 .sh 文件放到实验根目录下一个新的子目录，在该子目录运行以下命令。

```bash
set -euo pipefail
repo=${KIRL_PROJECT:-/root/autodl-tmp/KiRL}
py="$repo/.venv-gpu/bin/python"
sha256sum -c <<<"95867fffcc5474fc172ca6eb9eed3be790be42cc1b7e077af741fe62815481d4  ../train.jsonl"
"$py" prepare_kirl.py
"$py" prepare_ray.py
runs=(kirl_grpo kirl_ppo verl_grpo verl_ppo slime_grpo slime_ppo)
bash queue.sh "${runs[@]}"
bash export.sh "${runs[@]}"
"$py" megatron_switches.py slime_ppo
"$py" summarize.py .
"$py" preview.py . "$repo/docs/other/a800-gsm8k/nsight.html"
```

也可在准备好副本后单独执行 `bash capture.sh verl_grpo` 和 `bash export.sh verl_grpo`。每个组合使用空目录，启动前检查 GPU 占用。Megatron 会在主机内存和 GPU 之间装卸两套训练模型，CPU 内存需求与原实验相同。远端的 Nsight Systems 版本为 2025.3.1.0，CUDA 13.0。

## 采集边界与核验

- `capture.sh` 用 Nsight Systems 追踪整个进程树的 CUDA 和 NVTX，不采集 CPU 采样栈和线程上下文切换。驱动端在生成前开启 `GSM8K_CAPTURE`，在策略更新发布完成后关闭。预留的采集准备时间在 `bench/…/step3` 之外。KiRL 的触发器只在 rank 0 启用，两个 rank 在采集边界同步。verl 和 slime 的 Ray 作业在本地进程树中启动。为兼容当前 nvtx 包，verl 采样副本把三个需要 matplotlib 的颜色名改为相同的数值颜色。
- 在 Nsight Systems GUI 的 NVTX 轨道定位 `bench/`、`stage/`、`worker/`。KiRL 训练 rank 各有阶段标签，GRPO 的 Ref 在训练微步内部。verl 的阶段位于 TaskRunner，内核分布在训练与 vLLM 子进程。slime 的外层标记位于驱动端，内部模型前向与训练标记位于对应 worker。Megatron 还标记 sleep、wake_up 和进程组的销毁与恢复。
- `verify_steps.py` 逐组读取训练日志，检查退出状态、题号、16 条回答和训练更新。`verify_trace.py` 读取 Nsight 的 SQLite 导出，用 PROCESSES 表将活动对应到 PID，结合 nvidia-smi 的 GPU UUID 还原物理卡。推理实例的进程内设备号可能都为 0。结果存入 `verification.json`，包含诊断、NVTX、进程、前 20 个累计耗时较大的内核、显存拷贝和报告 SHA-256。未随包分发体积较大的 SQLite，可用 `export.sh` 再生成。
- `preview.py` 将第 3 步按时间等分成 480 格，对每张物理卡的同类事件取时间区间并集。NCCL 通过内核短名包含 nccl 筛选，它是内核时间的一部分。拷贝可与内核重叠。线程级累计时长、分卡覆盖时间和训练墙钟时长各有不同含义。标记和内核可能嵌套，不能相加。
- 采集增加运行开销。只用这些报告定位阶段顺序、计算、搬移和等待。速度结论仍取未采集时的 20 步数据。保留 Nsight 自身的事件可能未完整记录的警告。GPU 轨道和关键阶段通过核验，不保证每次 API 调用或每个极短事件都已收录。

## Megatron 角色切换

`megatron_switches.py` 只统计各训练进程自己标记的 sleep 和 wake_up 区间。按 PID 与时间窗口关联 CUDA API 和 H2D、D2H 事件，再按物理卡分别求区间并集。`switches.csv` 中的 pinned_s 是 cudaMallocHost 和 cudaFreeHost 在主机侧的调用耗时，dma_s 是采集到的 H2D 和 D2H 设备侧活动时长。它们可能重叠，主机调用内部也可能包含等待。这个测量只能指出值得优先分析的调用，无法单独证明内存分配器本身或某种优化的效果。
