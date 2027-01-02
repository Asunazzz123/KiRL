# PPO 的共享梯度正交化与独立 Critic

[10 步对照报告](../../docs/ppo-critic-10step.html) · [四项指标趋势](../../docs/asset/ppo-critic/critic.svg)

四个模式都显式设置 `algo.critic_backbone=shared` 来复现实验的初始模型结构。`independent` 组随后由实验脚本复制独立主干，分别裁剪并使用两个 AdamW。正式 PPO 默认使用独立主干，两个主干由同一个优化器更新。

## 四组 30 步对照

[30 步交互报告](../../docs/ppo-critic-30step.html) · [30 步指标趋势](../../docs/asset/ppo-critic-30step/critic.svg)

第四组 `reverse` 使用共享主干。先把 Actor 梯度沿 Critic 梯度的分量去掉，再加回 0.5 倍未投影的 Critic 梯度。
令 `c = (gA · gV) / ||gV||²`，全局合成方向是 `(gA - c gV) + 0.5 gV`。
首步价值头为零，主干 gV 为零，令 c 为零。投影不区分内积正负。单独价值头的梯度仍乘以 0.5。
反向组和正向组都在跨卡投影后做联合裁剪，再执行一次 AdamW 更新。这里的正交性只针对写回前的梯度。

反向组从同一初始模型开始在线采样 30 步。其余三组使用上次的完整 30 步记录。四组共享同一题序及冻结评估，在线训练轨迹并不相同。
如果已有原来的三组结果，请将其复制到独立的 `$next/results`，复用原有的 136 行训练题序和 `results/probes`，只运行下方的反向组及分析命令。

- `separation.csv` 按有效 token 计算正负预测差，并将其分别除以总体 V 标准差、价值头权重范数（去掉偏置）。分母为零时留空。
- `separation-prompts.csv` 比较 12 道正负回答兼有的题目。每条回答先按有效 token 平均 V，各题计算正负回答的均值差，然后 12 道题等权平均。每题的所有正负配对合计 41 对，分别统计正样本 V 较高、相同和较低的对数。
- `separation-pairs.csv` 对同题分差按题配对重采样 10,000 次，给出六组两两比较的逐点区间。

## 原三组从第 10 步延长至第 30 步

原实验没有保存可恢复的训练检查点。续测使用 `--replay` 指定旧结果目录，按方法、rank 和步号读取原始动作 token。
仅在回放阶段复用生成结果，重新计算奖励、旧概率、旧价值、参考分数、GAE、反向梯度和 AdamW 更新。每步仍向 vLLM 发布权重。
第 11 步起由当前策略在线采样。记录的输出可以逐项比较，未保存的模型参数、优化器内部张量和推理随机数状态无法直接比对。

原始 80 行文件不足以进行这次续测。使用与初始实验同一顺序的 GSM8K 训练集前 136 行，核对原 80 行文件前缀。
题号 0–39 对应前 10 步，题号 40–55 只用于固定评估，新增训练题依次为 56–135。
每组新增 80 道题、320 条回答。新文件 SHA-256 为 `5111c3890b47eb2f8494f701e18da293e48d2ca5b5b4ed6e23621d7fdf57a886`。

以下命令在下文介绍的隔离副本中执行。保留关闭前缀缓存的设置。旧实验原始日志和固定题文件位于 `$old/results`，
旧题序在 `$old/repro/train.jsonl`。如果使用本次续测归档内的 136 行题序，直接复制 `repro/train.jsonl` 即可跳过题序重建。

```bash
set -euo pipefail
old=/path/to/ppo-critic-20270102
next=$(mktemp -d /root/autodl-tmp/kirl-runs/ppo-30step-XXXXXXXX)
trainer=/root/autodl-tmp/KiRL/.venv-gpu/bin/python
mkdir "$next/results"
cp -r "$old/results/probes" "$next/results/"
"$trainer" benchmark/ppo_critic/prepare_extension.py /path/to/gsm8k-train.jsonl \
  "$old/repro/train.jsonl" "$next/train.jsonl" --steps 30
for mode in joint orthogonal independent; do
    bash benchmark/ppo_critic/launch.sh "$mode" "$next/results" \
        --data "$next/train.jsonl" --steps 30 --replay "$old/results"
done
bash benchmark/ppo_critic/launch.sh reverse "$next/results" --data "$next/train.jsonl" --steps 30
"$trainer" benchmark/ppo_critic/verify_replay.py "$old/results" "$next/results" "$next/tables/replay.csv" \
    --drift "$next/tables/replay-drift.csv"
"$trainer" benchmark/ppo_critic/analyze.py "$next/results" "$next/tables"
"$trainer" benchmark/ppo_critic/extension_summary.py "$next/tables"
"$trainer" benchmark/ppo_critic/separation.py "$next/results" "$next/tables"
"$trainer" benchmark/ppo_critic/plot.py "$next/tables/steps.csv" "$next/tables/critic.svg"
```

- `replay.csv` 逐步核对两个 rank 的题号、动作、分数、价值目标、预测、价值头参数、梯度摘要和全局日志。全局指标仅在 rank 0 行比较。
- `replay-drift.csv` 逐步记录原始和回放的固定集 MSE、逐 token 预测偏差、相关系数和完全相同的 token 数。本次三组的动作和奖励均一致。原生联合与正交组的可比记录完全相同，独立组从第 6 步出现数值差异。独立组第 10 步固定集 MSE 从 0.017518108 变为 0.017518169，后续对比使用回放值。
- `windows.csv` 按区间统计。起点是更新前的状态，例如 10 到 30 表示第 11–30 步的增量。均值偏差与残差方差两项贡献之和等于固定集 MSE 的净降幅。
- `paired-steps.csv` 给出每步配对误差差值和逐点区间。`continuation-pairs.csv` 在两种方法和两个端点上同步重采样题号，统计差值从第 10 步到第 30 步的变化。所有区间只覆盖这批固定题目的抽样不确定性。

## 初始 10 步实验

该实验使用 KiRL 的 CPU 主控、两张 A800、FSDP2、真实 vLLM CUDA IPC 和 GSM8K。每组从同一 Qwen3.5-4B-Base 权重重新启动，执行 10 次在线更新。先执行 joint，在初始策略下生成一次固定评估集，供后续所有步骤和方案使用。

| 模式 | 参数与更新方式 |
|---|---|
| joint | KiRL 原生共享主干，一次反向传播，联合裁剪，再由 AdamW 更新。 |
| orthogonal | 同一主干分别计算含熵项的 Actor 梯度和未加权的 Critic 梯度。在 FSDP2 分片上对所有共享参数做一次全局 Gram–Schmidt 投影。合成后联合裁剪，使用一个 AdamW。 |
| independent | 从相同权重复制完整的 Critic 主干，价值头和 Actor 解耦。对两组互不重叠的参数分别裁剪，使用两个 AdamW。仅发布 Actor。 |

联合损失为 `Lπ - 0.01 H + 0.5 LV`。三组都保留价值损失系数。独立组中价值项的偏导只进入 Critic。它仍使用一个联合标量和一次 backward，两个优化器的参数与状态互不相交。正交组通过额外的前向与反向取得两路梯度，不复用已释放的 FSDP 计算图。当前实现限定每个更新只有一个训练微批次，且 Qwen 的词表头与输入嵌入绑定。

投影先对本地分片以 FP32 分块点积，按 FP64 汇总并跨 rank 求和，得到单个系数 `c = (gV · gA) / ||gA||²`。对所有正负内积均使用 `gA + 0.5 (gV - c gA)`，单独的价值头只乘 0.5。Actor 范数为零时直接保留 Critic 梯度。第一步价值头全零，Critic 主干梯度为零，此时余弦和移除比例留空。投影前后余弦基于合成和写回 BF16 之前的梯度。它不能代表 AdamW 实际参数位移的夹角。

## 在原实验环境复跑

从仓库根目录运行，需已有训练与推理环境、本地权重和数据文件。复用 [A800 题序脚本](../a800_gsm8k/prepare.py) 的 80 条训练题文件。SHA-256 为 `95867fffcc5474fc172ca6eb9eed3be790be42cc1b7e077af741fe62815481d4`。使用隔离副本关闭跨版本前缀缓存，避免影响原仓库。三组共用一个新的结果目录。

```bash
set -euo pipefail
job=$(mktemp -d /root/autodl-tmp/kirl-runs/ppo-critic-XXXXXXXX)
mkdir -p "$job/source/benchmark"
cp -r kirl examples "$job/source/"
cp -r benchmark/ppo_critic "$job/source/benchmark/"
cd "$job/source"
sed -i 's/"enable_prefix_caching": True/"enable_prefix_caching": False/' kirl/engine/inference/vllm_ipc.py
export TRAINER_PYTHON=/root/autodl-tmp/KiRL/.venv-gpu/bin/python
for mode in joint orthogonal independent; do
    bash benchmark/ppo_critic/launch.sh "$mode" "$job/results" \
        --model /root/models/qwen35-4b-base \
        --data /root/autodl-tmp/rlbench/train.jsonl \
        --worker /root/autodl-tmp/KiRL/.venv-rollout/bin/python
done
"$TRAINER_PYTHON" benchmark/ppo_critic/analyze.py "$job/results" "$job/tables"
"$TRAINER_PYTHON" benchmark/ppo_critic/plot.py "$job/tables/steps.csv" "$job/tables/critic.svg"
```

在本地已配置的仓库环境中，可用 `.venv/bin/python -m pytest -q benchmark/ppo_critic/test_variants.py` 验证梯度投影及独立优化器。分析仅依赖 NumPy，绘图仅使用标准库。

## 数据与统计口径

- 每步按固定题号取 4 题，每卡 2 题，每题在线采样 4 条，长度上限 128。脚本根据实际题号逐步断言。底层配置快照中的 `prompts_per_batch` 是预留字段，由该入口的有序 DataLoader 决定实际批量。
- 训练使用题号 0–39。训练批上的 MSE 对每步实际采到的回答计算，比较同一批、同一个更新前冻结的价值目标在更新前后的误差。各步目标会随策略和 Critic 改变。表中 MSE 在两卡所有有效 token 上加权，KiRL 训练日志中的 value/loss 采用各卡局部有效 token 均值再跨卡平均并带 1/2 系数，两者口径不同。
- 固定评估使用其余题号 40–55 的初始策略生成结果，不参加反传。初始 V 为零，初始 KL 为零，固定目标为终端奖励乘以 `(0.99 × 0.95)^距最后动作的步数`。脚本独立检查每个位置的目标值、所有轮次和组间的 token、标签、长度与目标一致性。固定集衡量对同一组初始 λ 回报的拟合，不能等同于每步新策略的真实价值或泛化能力。
- `probe_ev = 1 - Var(target - V) / Var(target)`。正负样本预测差对正奖励和零奖励两组分别取所有有效 token 的平均 V。由于回答长度不同，不能把它当作回答级分类准确率。
- `paired.csv` 的 MSE 差按列出的左组减右组计算。用同一批 16 道保留题为单位，配对重采样一万次，每次按有效 token 重新加权。区间只描述固定评估样本带来的不确定性，未覆盖训练随机性。长度触及上限只记为 at_cap。
- 记录每一步各卡分片的价值头权重及偏置，拼接 2,561 个元素求 L2 范数。记录的步时与显存含固定评估、监测和额外反向开销，不用于比较原生 PPO 的吞吐。
- `probe_mean_bias_share` 将固定集 MSE 拆成残差方差与均值偏差平方，计算后者下降量占第 0 步以来总降幅的比例。`probe_constant_oracle_mse` 用全部评估目标均值回填同一批评估数据，仅作数值参照。

## 复测注意事项

本轮 rank 1 的价值头权重和偏置都是空分片。按本地存储指针构建优化器映射时，它们的指针均为零。独立组首次启动在参数归属检查处停止，没有执行训练更新。独立组脚本现在保留参数全名，在拆分两个 AdamW 前重新绑定参数，并要求所有发生重映射的分片新旧元素数均为零。若有非空参数发生意外重映射，实验会中止。

正式训练只用题号 0–39。独立组恢复参数映射后从头启动，没有读取首次启动的训练状态。原生组和正交组的首次训练均完成 10 步。固定集复跑请使用全新的任务目录，避免复用其他实验的 probe 文件。
