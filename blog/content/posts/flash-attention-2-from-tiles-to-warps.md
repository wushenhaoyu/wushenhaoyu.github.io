+++
title = 'FlashAttention-2 的并行逻辑：从 Q 外循环到 warp 内计算'
date = '2026-12-10T16:54:59+08:00'
draft = false
categories = ['models-attention']
tags = ['FlashAttention', 'CUDA', '并行计算']
description = '沿 Q 分块、KV 循环、sliced-Q 和 warp 内计算，厘清 QK、Softmax 与 PV 的并行关系。'
+++

## 1. Q 是外循环，外循环沿 token 方向并行

FlashAttention-2 前向的一种典型组织方式，是以 **Q 分块为外循环，以 K/V 分块为内循环**：每次固定一块 Q，遍历它需要访问的 K/V，算出对应的输出。

先只看单个请求。Q 的逻辑维度可以写为：

```text
Q：[Nq, Hq, D]

Nq：本轮 Query token 的数量
Hq：Query head 的数量
D ：每个 head 的向量维度
```

不同实现的存储顺序可能不同，这里只说明逻辑维度。

**再固定一个 head**，要处理的 Q 就是一张二维矩阵：

```text
Q_head：[Nq, D]
          ↑   ↑
       token  向量维度
```

外循环沿着第一维，也就是 **Query token 方向**，每次选取连续 `BQ` 行。每行仍然包含完整的 `D` 维：

```text
Q_head：[Nq, D]

第 0 次外循环：Q_head[0:BQ, :]
第 1 次外循环：Q_head[BQ:2*BQ, :]
第 2 次外循环：Q_head[2*BQ:3*BQ, :]
……
```

这些外循环迭代可以并行，因为不同 Q 行的 Attention 输出不直接依赖彼此。计算一行输出，需要这行 Q 和它可见的 K/V，不需要先算完其他 Q 行的输出。

**映射到 CUDA 时，可以让 `blockIdx.x` 对应这个外循环的迭代编号，也就是当前 head 内的 Q 行块编号。**

```text
固定同一个请求、同一个 head：

blockIdx.x = 0 → 第 0 个 Q 行块 → 对应的 O 行块
blockIdx.x = 1 → 第 1 个 Q 行块 → 对应的 O 行块
blockIdx.x = 2 → 第 2 个 Q 行块 → 对应的 O 行块
```

因此，这里 `blockIdx.x` 划分的是 **Q 的 token 维度**，不是 head_dim，也不是 K/V 块编号。需要多少个 Q 方向的 block，由 `ceil(Nq / BQ)` 决定。

每个 block 固定自己负责的 Q 行块，再在内部循环访问所需的 K/V 块：

```text
Q 外循环 → 不同 Q 行块交给不同 block，并行执行
KV 内循环 → 每个 block 遍历自己这块 Q 所需的 K/V
```

这是本文采用的逻辑映射，不是所有 Kernel 都必须把 Q 块编号放在 grid 的 x 轴；实际实现也可能把多个维度合并索引。请求和 head 仍是额外的并行维度。下面继续固定同一个请求和 head，只看一个 block 内的计算。

## 2. K/V 是内循环，沿 KV token 方向逐块访问

固定一个 block 后，它负责的 Q 块为 `[BQ, D]`。对应 KV head 的 K、V 分别是 `[Nk, D]`，这里暂取 K、V 的向量维度相同。

**内循环沿 K/V 的 token 维度 `Nk` 展开**，每次取 `BK` 行 K 和同样位置的 `BK` 行 V：

```python
# 算法伪代码：当前 block 的 Q 块在整个循环中保持不变。
Q_block = Q[q_begin:q_begin + BQ, :]       # [BQ, D]
m = full((BQ,), -inf)                     # 每行的运行最大值
l = zeros((BQ,))                         # 每行的累计指数和
acc = zeros((BQ, D))                     # 未归一化的输出累加器

for k_begin in range(0, Nk, BK):
    K_block = K[k_begin:k_begin + BK, :]  # [BK, D]，末块可能不足 BK
    V_block = V[k_begin:k_begin + BK, :]

    scores = (Q_block @ K_block.T) * scale
    scores = apply_mask(scores, q_begin, k_begin)  # 如 causal mask

    # 逐行更新在线 Softmax，不能对每个 KV 块独立归一化。
    m_new = maximum(m, rowmax(scores))
    alpha, P_block = stable_exp_weights(scores, m, m_new)
    # alpha = exp(m - m_new), P_block = exp(scores - m_new[:, None])
    # stable_exp_weights 额外处理整行被 mask 的情况，避免 -inf - (-inf)。
    l = alpha * l + rowsum(P_block)
    acc = alpha[:, None] * acc + P_block @ V_block
    m = m_new

# 所有可见 K/V 处理完后，再逐行归一化。
O_block = acc / l[:, None]
```

这里假设每个有效 Q 至少有一个可见 K；实际 Kernel 还需处理 padding、越界和特殊 mask，并可跳过整块不可见的 K/V。
在这条普通前向路径中，不是每个 K/V 块都对应一个新的 CUDA block。**Q 方向是 block 之间的并行，KV 方向是每个 block 内部的循环。** Split-KV 是另一种分工，本文先不展开。

causal Attention 可以跳过整块都不可见的 K/V；当 tile 中只有部分位置可见时，通过 mask 排除未来位置。

## 3. warp 沿 Q 行划分，各自负责一组输出行

现在固定当前 block，再看它内部的 warp。

举例：`BQ=64`，一个 block 使用 4 个 warp，每个 warp 逻辑上负责 16 行 Q。

```text
warp 0：Q_tile[ 0:16, :]
warp 1：Q_tile[16:32, :]
warp 2：Q_tile[32:48, :]
warp 3：Q_tile[48:64, :]
```

这些行号是当前 Q tile 内部的相对行号。**warp 之间沿 Q 的行方向分工，K/V tile 由这些 warp 共同使用。** 这就是这里讨论的 sliced-Q 组织思路。

以当前 KV 块有 32 个位置、`D=64` 为例：

```text
整个 block：Q [64,64] × Kᵀ [64,32] → S [64,32]
每个 warp： Q [16,64] × Kᵀ [64,32] → S [16,32]
```

四个 warp 分别得到自己的 16 行分数，不需要把不同 warp 的结果相加，才能得到某一行的完整分数。

`64 行 / 4 warp / 每 warp 16 行` 是说明逻辑的例子，不是 FA2 的固定参数；实际配置和元素归属应以具体 Kernel 的 MMA 布局为准。

## 4. QK 在 warp 内：线程协作做矩阵乘，沿 D 累加

当前 warp 要计算：

```text
Q_warp [16,64] × Kᵀ_tile [64,32] → S_warp [16,32]
```

这里有两个层次：

- **输出位置**：16 个 Q 与 32 个 K 的组合，共有 16×32 个分数。
- **每个分数内部**：沿 D 维做内积累加。

```text
S[i,j] = Q[i,0]×K[j,0] + Q[i,1]×K[j,1] + ……
```

在典型的 FA2 Tensor Core 实现中，warp 的 32 个线程按照 MMA 指令要求的布局，协作处理矩阵片段。输出分数的累加器也分布在各线程的寄存器中。

因此不能再把它理解为“lane 0 完整计算一个 K 的分数，自己循环全部 D”。那是之前标量教学代码的安排。**这里应理解成：warp 协作完成 `[16,64] × [64,32]`，各线程持有其中的输入片段和输出累加器。**

具体哪个 lane 持有哪几个元素，取决于 MMA 指令、矩阵布局和 Kernel 的配置，不由这三个矩阵形状唯一决定。

## 5. Softmax 在 warp 内：按 Q 行分别沿 K 方向归约

QK 后，这个 warp 持有的逻辑分数块是 `[16,32]`：

```text
             当前块的 32 个 K
Q 第 0 行    S[0,0] …… S[0,31]
Q 第 1 行    S[1,0] …… S[1,31]
……
Q 第15 行    S[15,0] …… S[15,31]
```

**Softmax 的归约方向是横向的 K 维度，不是纵向的 Q 维度。** 这 16 行各自维护最大值和指数和，互不混合。

由于每行的分数分布在多个线程中，归约通常分两步：

```text
线程内：先归约自己持有的、属于同一 Q 行的分数
    ↓
线程间：相关 lane 通过 shuffle 等方式合并这行的结果
```

哪些 lane 协作、shuffle 使用什么偏移，要看实际的寄存器布局。不是必然把全部 32 个 lane 的数值混在一起做一次归约，也不是把 16 行共同求一个最大值。

每行更新过程是：

```text
本块行最大值 + 旧运行最大值 → 新运行最大值
    ↓
各线程对自己持有的分数计算指数权重
    ↓
沿当前块的 K 方向求指数和，更新这一行的累计分母
```

warp 为自己负责的各行维护 `m、l`，并使用缩放因子 `alpha` 对齐之前的累计结果。这一轮得到的是本块未归一化的指数权重，不是独立归一化完的最终概率。

**不同 warp 负责不同 Q 行块，所以不需要跨 warp 合并同一行的 Softmax 统计量。** 共享 K/V 的搬运与同步仍然存在，不能把它理解为完全没有 warp 间协作。

## 6. PV 在 warp 内：保持输出行归属，沿 BK 累加

现在这个 warp 的计算是：

```text
P_warp [16,32] × V_tile [32,64] → 输出贡献 [16,64]
```

**warp 的行归属没有改变**：刚才负责哪 16 行 Q，现在就负责对应的哪 16 行输出。

变化的是矩阵乘的归约维度：

```text
QK：沿 head_dim（D）累加
PV：沿当前 KV tile 的 token 数（BK）累加
```

每个输出元素的含义是：

```text
贡献[i,d] = P[i,0]×V[0,d] + P[i,1]×V[1,d] + …… + P[i,BK-1]×V[BK-1,d]
```

典型高性能实现仍然让 32 个线程按照 MMA 布局协作计算，输出累加器分散在各线程中。这里不再写成固定的 `d=lane、lane+32` 分配；那属于标量教学实现，不能代表实际 FA2 的线程布局。

从逻辑上看，PV 同时沿 **Q 行和输出维度**产生多个输出元素，对每个元素沿 `BK` 求和。warp 共同完成这块矩阵乘，保存自己的输出行块。

每次 KV 内循环都会更新同一份输出累加器：

```text
acc = alpha × 旧 acc + 本块 PV
```

不需要把另一个 warp 的输出加进来。全部 KV 块处理完后，再逐行用累计分母 `l` 归一化，写回 O。

## 7. 把并行方向放在一起

| 层次或计算 | 并行分工 | 循环或归约方向 |
| --- | --- | --- |
| block 之间 | 不同请求、head、Q 行块 | 每个 block 内遍历可见 KV 块 |
| warp 之间 | 当前 Q tile 中不同的行块 | 各自保持自己的统计量与输出 |
| warp 内 QK | 线程按 MMA 布局协作计算分数块 | 沿 D 做矩阵乘累加 |
| warp 内 Softmax | 不同 Q 行独立处理，相关线程协作 | 每行沿 K 方向求最大值、指数和 |
| warp 内 PV | 线程按 MMA 布局协作计算输出块 | 沿 BK 做矩阵乘累加 |
| 最后写回 | 各 warp 写自己的输出行块 | 各行除以自己的累计分母 |

先记住每一层**沿哪个维度分工**，再去读具体 Kernel 的 lane 布局，才能避免把教学代码的线程安排当成算法本身。

参考：[FlashAttention-2 论文第 3.2、3.3 节](https://arxiv.org/html/2307.08691v1#S3)。
