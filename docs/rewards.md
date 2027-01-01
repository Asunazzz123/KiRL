# KiRL 奖励管理

## 配置

GRPO 每个训练进程通过 `RewardController` 统一调用评分。直接调用
`controller.score(samples)` 获取 `RewardOutput`，或通过 `controller.session()`
在一个采样窗口中提交多批任务。函数模式委托给 `RewardManager`。
没有配置 `functions` 时，使用
`reward.type` 选择单个函数，默认是 `gsm8k_reward`。以下配置显式组合三个分数。

```yaml
reward:
  aggregation: weighted_sum
  workers: 0
  format_weight: 0.1
  functions:
    - name: gsm8k_reward
    - name: format_reward
      weight: ${reward.format_weight}
    - name: length_reward
      weight: 0.05
      kwargs: {budget: 192, decay: 64}
```

| 名称 | 计算规则 |
|---|---|
| `gsm8k_reward` | 提取最后一个 `####` 数字，去掉逗号后与参考答案精确匹配 |
| `math_reward` | 使用可选的 math-verify 验证数学等价性，参考答案无法解析时返回 None |
| `format_reward` | 最后一个非空行完整符合 `#### 数字` 时得 1 分，与正确性独立 |
| `length_reward` | 按未填充的生成 token 数计，超过 budget 后每增加一个 token 扣 1/decay 分，最低为 -1 |
| `external_model` | 向用户配置的 HTTP 评分服务提交一批答案 |

`mean` 是默认聚合方式，要求各项权重为 1，按样本对有效分数取平均。
`weighted_sum` 将每个有效分数乘以配置的权重后求和，不再除以权重之和。
两者都跳过 `None`，全部缺失时沿用原训练逻辑返回 0。这个 0 仍会参与组内归一化。
示例中，若答案正确、格式合规、长度为 224 个 token，则总分为
`1 + 0.1 - 0.05 × (224 - 192) / 64 = 1.075`。
单独设置 `format_weight` 不会改变已有实验的奖励。

## 接口

`train_grpo` 接受旧版 `reward_fn` 函数、函数列表、`RewardManager` 或 `RewardController`。
传入这些对象时不要同时指定非空的 `reward.functions`。传入管理器时沿用其自身聚合和并发参数。
省略 `reward_fn` 时由配置构造管理器。使用自定义注册名时，在每个进程解析配置前注册。

| 模式 | 输入 | 返回 |
|---|---|---|
| batch | `completions, solution` 两个等长列表 | 按输入顺序排列的分数列表 |
| sample | 单个 `RewardInput` | 单个数值或 None |
| group | 同一 group_id 下的 `RewardInput` 列表 | 组内每个样本的分数，顺序与入参一致 |

```python
from kirl.reward import RewardController, RewardInput, register_reward

def unique_answer(group):
    answers = [item.completion.strip() for item in group]
    return [float(answers.count(answer) == 1) for answer in answers]

register_reward("unique_answer", unique_answer, mode="group")
controller = RewardController.from_config({"type": "unique_answer"})
result = controller.score([
    RewardInput("Q", "A", "A", group_id=0, sample_id=0),
    RewardInput("Q", "B", "A", group_id=0, sample_id=1),
])
assert result.scores == [1.0, 1.0]
```

GRPO 通过 prompt 在本轮本地窗口中的位置确定 group_id，重复的 prompt 文本也能分组。
sample_id 是组内下标。评分前检查每组的完成数及 token 与 logprob 的对齐关系。
`RewardOutput.components` 保留各函数原始结果，`scores` 提供聚合结果。
`GRPOAlgorithm` 负责计算 Advantage。训练日志中的 `reward/<name>/mean`
按有效分数个数加权，`reward/<name>/coverage` 记录有效比例。
评分长度不匹配、非有限数值或评分异常都会阻止本轮更新。

## 并发和远程评分

默认 `workers: 0` 在主线程运行。正整数为每个 rank 在当前收集窗口创建的最大评分线程数。
任务单位为一个 microbatch，同一任务内按顺序执行各评分函数。普通模式可在评分期间生成下一批。
Slot 模式一次性生成整窗数据，随后可并行评分多个 microbatch。所有结果按提交顺序归位后才开始训练。
开启并发时应使用线程安全的同步函数。math-verify 超时处理需要主线程，使用 `workers: 0`。
异步路径的 `grpo.reward_submit` 仅测量任务提交时间。

```yaml
reward:
  workers: 2
  functions:
    - name: external_model
      kwargs: {url: "http://127.0.0.1:8080/score", timeout: 15}
```

只在显式选择该函数时向指定服务 POST JSON。请求形如
`{"completions":["a","b"],"solutions":["x","x"]}`，响应形如
`{"scores":[0.8,null]}`。服务必须保持顺序。超时参数单位为秒，HTTP 错误直接上抛。
服务的部署、模型加载和 GPU 资源由调用方管理。配置与检查点会保存函数参数，勿将密钥写入 URL 或 kwargs。

Pipeline 恢复训练时检查评分项名称、模式、权重、参数和聚合方式。
旧的 schema 2 检查点若缺失奖励信息会告警。自定义函数的代码版本和模型服务版本由实验方保持一致。

## 奖励模型接口预留

`reward.type: model` 或非空值的 `reward.model`（包括空字典）选择托管模型路径。
目前这一路径在配置解析时抛出 `NotImplementedError`。模型配置不能与
`reward.functions` 或外部传入的 `reward_fn` 混用。

- `RewardModelManager` 预留副本准备、评分调度、休眠、唤醒和清理。
- `kirl.engine.reward.RewardModelBackend` 预留单个模型副本的执行接口。
  HF 判别模型、vLLM 生成式评审和远程副本均继承相同的占位方法。
- 已有的 `external_model` 仍按函数方式请求外部 HTTP 服务，KiRL 不接管其生命周期。
