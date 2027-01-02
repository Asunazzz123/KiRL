# KiRL 算子与 Qwen3.5 训练

## 调用方式

```python
import torch
from kirl.ops import entropy, gae, logprob, logprob_entropy

logits = torch.randn(2, 8, 256, requires_grad=True)
actions = torch.randint(256, (2, 8))
logp, h = logprob_entropy(logits, actions)
loss = -(logp + 0.01 * h).mean()
loss.backward()

rewards = torch.zeros(2, 8)
rewards[:, -1] = 1
values = torch.zeros_like(rewards)
mask = torch.ones_like(rewards, dtype=torch.bool)
advantages, returns = gae(rewards, values, mask, gamma=0.99, gae_lambda=0.95)
```

| Python 接口 | 约定 |
| --- | --- |
| `logprob(logits, actions)` | logits 的形状为 `[..., V]`，actions 为同设备的 `int32` 或 `int64`，形状为 `[...]`。每行取一个词的对数概率，词号必须在 `[0, V)` 内。 |
| `entropy(logits)` | 对词表求熵，单位为 nat。允许用负无穷屏蔽个别词，至少保留一个有限值。 |
| `logprob_entropy(logits, actions)` | 一次归约同时返回前两项。传入 `with_entropy=False` 时返回 `(logp, None)`。 |
| `gae(rewards, values, mask, gamma, gae_lambda)` | 输入三个同设备的 `[B, T]` 张量。返回两个无梯度的 FP32 张量。每个无效位的优势、回报均为零，并截断前一步的 bootstrap 和后续优势传播。 |

PPO 和 GRPO 都走同一取分接口，包括训练、参考策略和旧概率重算。PPO 在训练前向按熵系数选择是否计算熵。先依据终止奖励和 KL 项构造逐 token 奖励，训练进程在本卡执行 GAE，再把优势和回报送回原轨迹的存储设备。独立 CPU 主控不执行 GPU 算子。算法层继续负责因果位移、损失 mask、优势标准化和两套主干的更新。

## 选择后端

可向接口传入 `backend=`，或通过环境变量 `KIRL_OPS_BACKEND` 配置训练进程。显式参数优先。

| 值 | 实现 |
| --- | --- |
| `auto`（默认） | CPU 和 FP64 走 PyTorch。在 CUDA 上先使用已注册或显式指定的原生库，否则尝试 SM80 及以上设备的 Triton，最后回退到 PyTorch。 |
| `torch` | [PyTorch 参考实现](../kirl/ops/reference)，可以独立验证梯度。 |
| `triton` | [Triton 实现](../kirl/ops/triton)，按需加载。 |
| `cuda` | [原生 CUDA 扩展](../kirl/csrc)，由 torch.ops 加载，使用当前设备和 CUDA stream。 |

两条优化路径支持 FP32、BF16、FP16 logits，使用 FP32 归约，仅支持一阶反向。显式请求缺失的后端会报错。导入 `kirl.ops` 不会触发编译。原生库通过 `load_cuda_ops(path)` 或进程环境变量加载，直接调用低层 `torch.ops.kirl.*` 时没有 Python 包装中的自动微分和输入转换。

### 构建原生后端

在仓库根目录使用与训练相同的 Python 环境。需要匹配的 CUDA 工具链、CMake 3.22+、C++20 编译器和 Ninja。以下使用 PyTorch wheel 的包含目录、库路径和 ABI。也可省略两个 KIRL 构建变量并提供完整的 TorchConfig。

```bash
set -euo pipefail
py="$PWD/.venv-gpu/bin/python"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
cmake -S kirl/csrc -B build/ops -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="80;90" \
  -DKIRL_TORCH_ROOT="$("$py" -c 'import pathlib,torch; print(pathlib.Path(torch.__file__).parent)')" \
  -DKIRL_CXX11_ABI="$("$py" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
cmake --build build/ops -j4
export KIRL_OPS_LIBRARY="$PWD/build/ops/libkirl_ops.so"
```

只部署 A800 时，可以只编译 80。C++ 层根据设备计算能力、元素类型、行宽、地址及批次步幅对齐选择 SM80、SM90 或通用标量模板。带前缀的 `logits[:, P-1:-1, :]` 通过 batch stride 读取，不需要把所有回答的词表行展平复制。其他布局可能需要连续化。通用路径也需要编译覆盖对应 GPU 的目标代码。

| 取分模板 | 每块词数 | 前向 / 反向线程数 | 向量访问要求 |
| --- | ---: | ---: | --- |
| SM80 | 4096 | 128 / 128 | 词表宽度至少为 1024，首地址、行宽和批次步幅按 16 字节对齐 |
| SM90 | 8192 | 512 / 512 | 词表宽度至少为 2048，同样要求 16 字节对齐 |
| 标量 | 1024 | 128 / 128 | 支持非对齐输入 |

SM80 模板每个线程处理 32 个词。反向通过 `st.global.v4.b32` 将每组 16 字节梯度一次写回，防止编译器将 BF16 写回拆成多条窄指令。前向、反向的线程数独立设置，共用相同的分块大小。改变归约顺序可能引入浮点舍入差异。

默认使用 `expf`。可在 CMake 配置命令中添加 `-DKIRL_OPS_FAST_EXP=ON`，仅将取分与熵的分块前向及反向中的指数改为近似函数 `__expf`。行合并、GAE 和其他算子的数学选项保持不变。比较两种构建时请使用独立构建目录和 Python 进程，避免复用 CMake 缓存或进程里已经注册的算子。

### 数值与内存

对每个词表块计算局部最大值、平移后的指数和以及一阶矩，归约时把它们转换到全行最大值 $m$ 的坐标系。记 $u_i=x_i-m$，$Z=\sum_i e^{u_i}$，则

$$
\log p_a = u_a - \log Z, \qquad H = \log Z - \frac{\sum_i u_i e^{u_i}}{Z}.
$$

反向分别保存 $m$ 和 $\log Z$，重算 $p_i$。这避免了大偏置下先相加再相减造成精度损失，也无需保留整个词表的 softmax。上游梯度为 $g_p,g_H$ 时

$$
\frac{\partial L}{\partial x_i} = g_p(\mathbf{1}_{i=a}-p_i) - g_H p_i(\log p_i+H).
$$

反向仍然需要与 logits 同形的梯度。GAE 将递推写成仿射变换的后缀扫描。CUDA 每条轨迹使用一个 warp，Triton 按块扫描。与串行累加的浮点顺序不同。

## Qwen3.5 线性注意力

`KIRL_QWEN35_OPS` 独立控制由 `kirl.pipeline.models.load_model` 加载的 Qwen3.5 和 Qwen3.5 MoE。调用方自己加载模型时可在分片、编译或复制之前使用 `configure_qwen35_ops(model, backend="fla")`，返回命中的 GDN 层数。只替换所选实例的训练函数绑定，保留原有参数名和缓存解码路径。该适配依赖 Transformers 5.22 的接口，其他版本需核对。

| 值 | 训练前向 |
| --- | --- |
| `hf`（默认） | 保持 Transformers 原有分发，也可恢复本实例的原始方法。 |
| `auto` | 稠密 GDN 沿用 HF 的分发，卷积和门控归一化按设备和包可用性选择。提供累计长度时使用可重置状态的 GDN。 |
| `fla` | 显式调用 FLA 的分块 Gated Delta Rule、因果卷积和门控 RMSNorm。 |
| `torch` | 显式使用小输入的可微参考递推，适合正确性对照。 |

模型接口包括 `chunk_gated_delta_rule`、`causal_conv1d` 和 `rms_norm_gated`。GDN 输入 Q、K 为 `[B,T,H,K]`，V 为 `[B,T,HV,V]`，衰减和更新系数为 `[B,T,HV]`。可传初始状态并返回末状态。卷积输入为 `[B,C,T]`，卷积核为 `[C,W]`。在 `B=1` 时可用 `cu_seqlens` 标出各段的起止边界，卷积历史和 GDN 状态分别重置。训练 DataLoader 仍沿用原有布局，这一改动没有自动开启跨样本打包。

CUDA 加速包可选。测试环境使用 `flash-linear-attention==0.5.2`、`fla-core==0.5.2` 和 `einops==0.8.2`。独立 `causal-conv1d==1.7.0` 扩展可用时，稠密卷积的 `auto` 优先使用它，也可以显式传 `backend="causal_conv1d"`。它必须与训练进程的 PyTorch、CUDA、Python ABI 匹配。如果 vLLM 使用不同版本的 PyTorch，请避免通过继承的 `PYTHONPATH` 将训练端的二进制扩展暴露给 vLLM。所有这些依赖都无需装入 CPU 环境。

## 测试和性能验证

```bash
.venv/bin/python -m pytest -q tests/ops
"$py" -m pytest -q -rs tests/ops
"$py" -m benchmark.ops.bench_policy --device cuda --dtype bfloat16 \
  --batch 8 --length 128 --vocab 248320 --offset 64 \
  --backends eager torch cuda triton --ops logprob entropy fused gae \
  --warmup 4 --iterations 15 --output policy.json
"$py" -m benchmark.ops.bench_gdn --device cuda --dtype bfloat16 --backend fla \
  --model /root/models/qwen35-4b-base --batch 8 --length 256 \
  --warmup 60 --iterations 50 --output gdn.json
```

未设置库路径时，原生扩展测试会跳过。基准的 `eager` 为原 PPO 的稠密公式，`torch` 是包含负无穷处理的参考路径。测量包含预热后的单次同步调用和必要的输入布局转换。峰值是相对预分配输入的 PyTorch 额外分配量。GDN 脚本只读取模型配置，用同种子构造单层、输入和上游梯度。对比原始 HF 与 FLA 时分别在两个进程运行并核对两项散列，HF 是否自动使用扩展取决于其进程中已安装的包。
