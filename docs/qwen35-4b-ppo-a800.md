# 双 A800 上的 KiRL PPO 调度与显存实测

2027-01-01 · `feat/ppo-tree-attention` · 基于 `95b89e8`，新增实验入口与观测代码。核心训练和 IPC 实现未改动。

**Qwen3.5-4B-Base 在两张 A800 80 GB 上能完成同步 PPO 闭环。** 对于每卡 2 条短序列，首选保留 GPU AdamW，把每个 TP=1 vLLM 实例的 `gpu_memory_utilization` 从 0.25 收至 0.12。两卡分别省下 10.30 和 10.31 GiB 的整卡采样峰值，冻结参考模型和 KL 项照常工作。

![同步 PPO 的角色、执行顺序与两卡实测时间线](asset/a800-ppo/schedule.svg)

## 一轮里谁在工作

每卡运行一个训练 rank、一个独立 vLLM 推理副本。训练与参考各自在两张卡上分片。TP=1 只描述推理副本如何放置，两张卡可以同时生成不同问题的回答。

1. **Actor 生成。** 开始训练前先发布初始 Actor。vLLM 返回动作 token、响应掩码所需的长度与采样时的旧 log π。旧策略的数据随轨迹保留，无需再复制一份旧 Actor。
2. **Reward 评分。** 两个 rank 在 CPU 上各自用 GSM8K 规则提取最后一个 `####` 后的数字，与标准答案精确比较，得到 0 或 1。这里 `workers=0`。KiRL 的 [托管神经奖励模型](../kirl/reward/model_manager.py) 仍是占位接口，外部评分服务本次也未启用。图中的奖励耗时不可外推给神经 RM。
3. **Critic 与 Static 依次前向。** 训练模型在无梯度模式下计算旧 V。Static 指初始策略的冻结副本 Ref，在 β 大于 0 时才创建，用于计算参考 log π。末端得分和逐 token 的采样 KL 惩罚共同进入 GAE，再跨 rank 归一化优势。β 设为 0 可去掉 Ref，同时会改变训练目标。
4. **Actor 与 Critic 一起训练。** 两者共享 Transformer，Critic 只增加一个从 2,560 维到标量的线性头，共 2,561 个 BF16 参数。一次带梯度的前向给出新 log π 和 V，策略损失、0.5 倍价值损失与 0.01 熵奖励合并后反传，经梯度裁剪后只执行一次 AdamW。
5. **同步版本。** 更新成功后，FSDP2 逐张量恢复 Actor，按块经本卡 CUDA IPC 发布，两个 rank 等待本卡 ACK 和跨卡同步。Critic 头与 Ref 均不发布。单次每卡记录 723 个张量、34 块、8.46 GiB，包含冻结视觉参数。推理侧只运行文本模型。每组 5 次更新对应控制器版本 5、含初始发布的推理版本 6。

[训练控制器](../kirl/runtime/controller.py) · [PPO 采集和损失](../kirl/algorithms/ppo.py) · [Ref 准备](../kirl/distributed/ref_policy.py) · [发布端](../kirl/engine/inference/vllm_ipc.py) · [接收端](../kirl/engine/inference/vllm_ipc_worker.py)

## 四组实测

每组从同一权重独立启动，均完成 5 次优化、20 条回答和每卡 6 次权重发布。B 只缩小 A 的 vLLM 预算。C、D 分别从 B 出发，分开测试 CPU 优化器和 Ref 重新分片，未将两者叠加。

| 方案 | 卡 0 / 卡 1 整卡峰值 GiB | vLLM 进程 GiB | 训练张量峰值 GiB | 步末活跃 / 预留 GiB | 步时中位数 | 生成 tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| A · 25% + GPU AdamW | 58.39 / 59.07 | 20.19 | 27.92 | 18.81 / 37.94 | 5.83 s | 75.6 |
| B · 12% + GPU AdamW | 48.09 / 48.76 | 9.88 | 27.92 | 18.81 / 37.94 | 5.76 s | 73.4 |
| C · 12% + CPU 优化器 | 42.03 / 42.62 | 9.88 | 20.03 | 10.92 / 31.81 | 11.80 s | 37.0 |
| D · 12% + GPU AdamW + Ref 重新分片 | 46.02 / 46.61 | 9.88 | 26.12 | 17.00 / 35.79 | 5.93 s | 76.8 |

**测量口径。** [两卡逐步数据](asset/a800-ppo/results.tsv) 共 40 行。整卡峰值取全程 `nvidia-smi` 每 150 ms 采样的最大值，可能漏过极短峰值。vLLM 列为 EngineCore 进程每 500 ms 采样的典型占用，包含推理权重、缓存和运行时。训练列取两卡中较高值，峰值取已打点阶段的 PyTorch `max_memory_allocated`，步末为第 5 步的 `allocated / reserved`。预留已包含活跃张量，不能相加。整卡数字还包含 CUDA 上下文等。

步时取第 2–5 步每步两个 rank 耗时的较大值，再取中位数。吞吐为这四步的全局有效回答 token 数除以四步耗时之和，包含训练和同步。各阶段用 CUDA 同步划界，包含等待和观测开销。各 rank 的慢阶段可重叠，不能把逐阶段最大值相加当作步时。生成长度有变化，B 与 D 的小幅速度差不足以说明谁更快。

**更新验证。** 四组每步损失均有限，策略概率比均值范围约为 0.9977–1.0019。每张卡逐张量抽取本地分片前 64 个元素，A/B/C/D 分别发现 449、447、512、447 个 Actor 分片样本改变。价值头的权重和偏置样本均改变，两个 rank 各自的 723 份 Ref 参数抽样均未改变。价值头按首维切分后，卡 1 本地分片为空，检查按两卡汇总。抽样不能替代全量一致性校验。

四组分别生成 2,244、2,171、2,224、2,302 个有效 token，其中 12、11、13、13 条回答达到 128 token 上限，分别有 3、4、4、5 条得分为 1。KiRL 在长度上限处按终止处理。奖励有真实信号，样本量与截断比例不支持比较模型质量。

## TP=1 显存该优先省在哪里

**第一步，按并发和上下文给 KV 留空间。** 每卡的 Actor 分片约 4.23 GiB，Ref 分片也约 4.23 GiB，价值头总共只有 5,122 字节。每个 TP1 worker 另外加载约 7.99 GiB 的文本模型。IPC 让本卡 worker 读取训练进程的临时缓冲，加载后 worker 仍持有自己的模型权重。A 的 KV 预算为 11.62 GiB，vLLM 报告可容纳 92,288 tokens。B 的 KV 预算为 1.32 GiB，容量为 10,368 tokens。这仍覆盖本次每卡 2 × 1,024 的上界。更长序列、更多并发或启用 CUDA Graph 后要重新测容量、抢占和吞吐，不能直接沿用 12%。

**第二步，保留 KL 时缩短 Ref 完整权重的存活期。** D 的实验开关 `--reshard-reference` 在收集完当前窗口、进入联合反传之前，对冻结模型的 FSDP2 模块显式调用 `reshard()`。下一轮前向再按需聚合。每次调用前后，活跃张量下降约 1.81 GiB，当下预留量未变。相比 B，D 的整卡高点低约 2.14 GiB，其中也有分配器预留变化。D 相比 A 整卡高点低 12.46 GiB（21.1%）。重新分片本身耗时中位数约 1.82 ms，参考前向从约 110 ms 变为 125 ms。此开关仅用于实验入口，未修改训练器默认策略。

**第三步，显存仍不够时再考虑 CPU。** B 的 GPU AdamW 每卡约有 7.83 GiB BF16 矩张量。C 把 FP32 主权重和优化器状态放在 CPU，每个 rank 约占 23.50 GiB 主存。较慢 rank 的优化器阶段中位数从 0.10 s 增至 6.05 s，步时约翻倍。优先尝试部分卸载并重新测量。默认 IPC 不支持直接打开 FSDP 参数 CPU offload。

### 仍未验证的改动

- **进一步减少常驻副本。** 可给 worker 增加分阶段休眠协议，在采样结束后让出推理内存，发布前恢复权重缓冲区，完成所有块的加载、版本确认与旧前缀缓存失效后再生成。跳过优化时必须能恢复原版本。当前 IPC 没有 sleep/wake 调度，单独打开 `enable_sleep_mode` 无法实现这一流程。还需对重复长前缀做跨版本正确性测试。
- **减少长序列训练峰值。** 旧 V 现在也会生成全序列 logits，并请求所有层的隐藏状态。可以在 FSDP 根包装内增加仅输出价值的前向，训练和参考只投影必要位置，分块计算 log-softmax 与熵。以词表 248,320、2 条回答、每条 1,024 tokens 为例，单个 FP32 概率张量约 1.89 GiB。这是尺寸估算，不能当作本次测得的节省量。
- **降低发布开销。** 排除推理端不用的冻结视觉权重，验证文本权重映射与覆盖范围。大张量在 [IPC 打包](../kirl/engine/inference/cuda_ipc.py) 时会单独分配，配置的 256 MiB 块上限没有限制住实测 1.18 GiB 的最大临时缓冲。若要降低此峰值，需要支持按行分块加载和完整性检查。
- **改善跨卡等待。** 图中卡 0 与卡 1 的旧 V 阶段分别约 2.08 s 和 0.14 s，差值与生成时差相近。可先试按预测长度分桶或窗口内动态分配。若引入神经 RM，可让独立打分服务与估值、参考前向并行，在 GAE 前汇合，另测服务显存和队列延迟。

## 复现实验

- 硬件为两张 NVIDIA A800-SXM4-80GB，拓扑 NV8。训练环境 Python 3.12.3、PyTorch 2.12.1+cu130、Transformers 5.22.2、Accelerate 1.15.0。推理环境 vLLM 0.26.0、PyTorch 2.11.0+cu130。驱动 580.126.09。
- 训练使用 FSDP2 FULL_SHARD、BF16 参数与计算、激活检查点、冻结视觉模块。恒定学习率 1e-6，无预热，梯度累积 1。γ=0.99，λ=0.95，β=0.01。原生 AdamW 的矩张量实测是 BF16。CPU 方案同时改变优化精度与设备位置。
- 每组重新加载相同的 Base 权重和 128 题 GSM8K 文件。每卡每步 1 题，每题 2 条回答，提示不超过 512 tokens，回答最多 128 tokens。vLLM eager，最长上下文 1,024，最多 2 条并发，温度与 top-p 都为 1，种子 42。数据文件 SHA-256 为 `43d4be31d64296c93d9b07b8f5cb36ea115bacabd0e519434d2689f022c304d1`。
- 训练环境未安装可选的 causal-conv1d 和 flash-linear-attention，日志显示相应算子回退到 PyTorch 实现。没有开启 CUDA Graph。以下命令在仓库根目录、使用远端现有 KiRL 环境运行，每次使用新的输出目录。

```bash
set -euo pipefail
env_root=/root/autodl-tmp/KiRL
trainer="$env_root/.venv-gpu/bin/python"
worker="$env_root/.venv-rollout/bin/python"
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
out=$(mktemp -d /root/autodl-tmp/kirl-runs/ppo-XXXXXXXX)
run_ppo() (
    dir="$out/$1"
    shift
    mkdir "$dir"
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
        --format=csv,nounits -lms 150 > "$dir/gpu.csv" &
    gpu=$!
    nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,process_name,used_gpu_memory \
        --format=csv,nounits -lms 500 > "$dir/process.csv" &
    proc=$!
    trap 'kill "$gpu" "$proc" 2>/dev/null || true' EXIT
    "$trainer" -m torch.distributed.run --standalone --nproc_per_node=2 \
        --module examples.train_ppo_qwen35_4b \
        --critic-backbone shared \
        --model /root/models/qwen35-4b-base \
        --data /root/autodl-tmp/qwen35-4b/train.json \
        --rollout-python "$worker" --output "$dir" "$@" > "$dir/console.log" 2>&1
)
run_ppo a25 --budget 0.25
run_ppo b12 --budget 0.12
run_ppo c12 --budget 0.12 --optimizer cpu-offload
run_ppo d12 --budget 0.12 --reshard-reference
```

[实验入口](../examples/train_ppo_qwen35_4b.py) 在各 rank 写入 `audit-rank*.jsonl`，记录版本、响应长度、得分、阶段耗时、显存和参数抽查结果。实验关闭模型保存与自动评估。每组只观察 5 次更新，无法判断收敛、长期稳定性、长上下文容量或独立大 Critic 和神经 RM 的可行性。
