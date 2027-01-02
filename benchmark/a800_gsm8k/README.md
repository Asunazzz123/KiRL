# 双 A800 的 GSM8K 实验

这套脚本用于 Qwen3.5-4B-Base、单机双 A800 80 GB、20 次同步策略更新。见[五组 FSDP2 平均步时分解](../../docs/asset/a800-gsm8k/stages.svg)。本目录保留 KiRL 入口和统一统计程序。第三方源码的版本、补丁及环境重装脚本随实验归档（本地 `artifacts/a800-gsm8k-20270101/`）保存。

## 复跑 KiRL

为复现原有计时和显存数据，本目录的 PPO 入口默认显式设置 `algo.critic_backbone=shared`。正式 PPO 的默认值为 `independent`。下方另列独立主干的双卡对照命令。

以下命令从包含本次工作树文件的仓库根目录执行。需要本机已有训练环境、推理环境、Base 权重和 GSM8K train.json。训练使用 [PPO 审计工具](../../examples/train_ppo_qwen35_4b.py) 的计时和抽样辅助函数。两个训练器共用 [Qwen3.5 配置](../../examples/qwen35_rl/training.py)。

```bash
set -euo pipefail
bench=$(mktemp -d /root/autodl-tmp/gsm8k-XXXXXXXX)
mkdir "$bench/kirl"
cp -r kirl configs examples pyproject.toml "$bench/kirl/"
cp benchmark/a800_gsm8k/{kirl.sh,measure.sh,run_kirl.py,prepare.py,scoring.py} "$bench/"
cd "$bench"
/root/autodl-tmp/KiRL/.venv-gpu/bin/python prepare.py \
  /root/autodl-tmp/qwen35-4b/train.json . /root/models/qwen35-4b-base
sha256sum train.jsonl
for algo in grpo ppo; do
  out="$bench/runs/kirl_${algo}"
  bash measure.sh "$out" bash kirl.sh "$algo" "$out"
done
```

`kirl.sh` 只在上面新建的实验副本使用。它在该副本关闭 vLLM 的前缀缓存，以免跨权重版本复用缓存。入口在 DataLoader 上显式关闭随机打乱，逐步断言各卡实际题号。原训练配置序列化后的 dataset.shuffle 字段不控制这个自定义 DataLoader。实际每卡 2 题、每题 4 答。数据脚本只取文件前 80 题，输出应为 `95867fffcc5474fc172ca6eb9eed3be790be42cc1b7e077af741fe62815481d4`。

## 独立主干 PPO 与 slime 的对照

[双 A800 训练耗时分解](../../docs/asset/a800-backbone-ppo/time-breakdown.png) · 本次运行归档（本地 `artifacts/a800-backbone-ppo-U5xMajwd/`）

使用上方命令建立新的实验目录并准备题序，跳过原有训练循环。两套框架依次独占两张 GPU。下面假定已配置归档中的 slime Megatron 环境，训练和推理均使用各自的虚拟环境。

```bash
set -euo pipefail
cd "$bench"
cmp train.jsonl /root/autodl-tmp/rlbench/train.jsonl
out="$bench/runs/kirl_ppo"
bash measure.sh "$out" bash kirl.sh ppo "$out" --steps 20 \
    --critic-backbone independent --controller-mode managed --recompute-old-log-probs
out="$bench/runs/slime_ppo"
bash measure.sh "$out" bash /root/rlbench-mega/run.sh "$out" 20
```

在仓库根目录，使用实际实验目录替换 `$bench`。

```bash
.venv/bin/python benchmark/a800_gsm8k/compare_independent.py --raw "$bench" --out "$bench/tables"
```

统计程序校验两个进程的起止时间、实际题序、每步回答数、策略版本及两套主干的更新。对比周期吞吐时使用 `summary.csv` 中 `2-20` 窗口的 `cycle_tok_s`，它包括步间等待。`tok_s` 使用各步计时之和。`breakdown.csv` 中只有 `additive=1` 的项目可相加，其他行为嵌套明细。

## 复跑 KiRL 旧概率开关

旧概率重算对照沿用上面的模型、环境和题序。若只跑这组对照，在准备好 `train.jsonl` 后跳过上面的训练循环。回到仓库根目录，保留指向实验副本的 `bench` 变量，再执行下面的命令。四组训练按 GRPO 开、关及 PPO 关、开的顺序串行运行，使用独立的初始权重和优化器状态。

```bash
cp benchmark/a800_gsm8k/oldprob.sh "$bench/"
bash "$bench/oldprob.sh"
py=/root/autodl-tmp/KiRL/.venv-gpu/bin/python
"$py" benchmark/a800_gsm8k/compare_old_probs.py --raw "$bench" --out "$bench/tables"
```

单独跑开启组时，给 `bash kirl.sh "$algo" "$out"` 追加 `--recompute-old-log-probs`。四组的审计日志都保存了有效动作 token 与对应的旧 log π。首步逐条比较相同前缀，遇到不同 token 就停止该条比较。更新后各组权重可能不同，不再计算跨组概率差。

以下可选步骤需要 Nsight Systems。只采集开启组，用新进程再跑 3 步，在第 3 步标记 Actor 的两次实际调用。报告中 `stage/actor/no_grad` 位于 GRPO 的旧概率阶段或 PPO 的估值阶段，`stage/actor/grad` 位于训练前向。两个区间分别嵌套在上层计时中。

```bash
mkdir "$bench/traces"
cp benchmark/a800_gsm8k/nsight/{prepare_kirl.py,verify_steps.py,verify_trace.py,capture.sh,queue.sh,export.sh} "$bench/traces/"
(
  cd "$bench/traces"
  "$py" prepare_kirl.py
  RECOMPUTE_OLD_LOG_PROBS=1 bash queue.sh kirl_grpo kirl_ppo
  bash export.sh kirl_grpo kirl_ppo
)
"$py" benchmark/a800_gsm8k/nsight/preview.py "$bench/traces" docs/other/a800-oldprob/nsight.html
```

## 其他框架与环境

本机实验根目录为 `/root/autodl-tmp/rlbench`，训练副本和虚拟环境放在 kirl、verl、slime 各自目录里。Megatron 单测的启动脚本位于 `/root/rlbench-mega`，它读取同一份 train.jsonl 和 scoring.py。在同一台机器复跑时，复用已部署的环境和源码，另建一个空的输出目录。安装补丁只对干净源码应用一次。

```bash
set -euo pipefail
cd /root/autodl-tmp/rlbench
base=$(mktemp -d "$PWD/repeat-XXXXXXXX")
for algo in grpo ppo; do
  out="$base/verl_${algo}"
  bash measure.sh "$out" bash verl/run.sh "$algo" "$out"
done
out="$base/slime_grpo"
bash measure.sh "$out" bash slime/run.sh grpo "$out" 20
out="$base/slime_ppo"
bash measure.sh "$out" bash /root/rlbench-mega/run.sh "$out" 20
```

## 本地复核

默认情况下，`analyze.py` 与 `chart.py` 读写 `docs/other/a800-gsm8k/` 下的统计表和图，`compare_old_probs.py` 和 `compare_recomputed.py` 分别输出到 `docs/other/a800-oldprob/`、`docs/other/a800-verl-logp/`。这些目录仅在本地使用。

批量提取仅依赖 Python 标准库。在本地 KiRL 根目录执行以下命令。原始日志放在 `artifacts/a800-gsm8k-20270101/runs/<框架>_<算法>`，也可以用 `--raw` 指定其他同结构目录。各轮按起止时间戳与 Asia/Shanghai 时区的 GPU 采样关联。

```bash
.venv/bin/python benchmark/a800_gsm8k/analyze.py
.venv/bin/python benchmark/a800_gsm8k/chart.py
```

主对照与 Megatron 单测各自导出 summary 和 steps 两份 TSV。paired.tsv 记录相同题序下各组与 KiRL 的耗时差，正数表示耗时超过 KiRL。耗时单位为秒，原始采样显存为 MiB，汇总转换为 GiB。空值表示无此阶段或未分开测量。

- 统计第 2–20 步均值。主对照逐步分项为 rollout、reward、old_logp、ref、values、adv、critic、actor、publish 和 other。optimizer、forward、generate_max、score_mean、train_total、clear 等辅助列有包含关系。
- Megatron 单测额外分出 residency_s 和 swap。前者合计 Actor 与 Critic 的 sleep 和 wake_up，含缓存清理、装卸和通信组操作，来源是 rank 0 日志中精确到 0.1 秒的四项计时。后者为训练前后推理侧的释放和恢复等驱动操作。train_total 已包含训练端装卸，不能重复累加。
- 不同训练器的 loss 含义不同，跨框架不比较数值。启用 `--partial` 可复核已经结束的单组训练。
