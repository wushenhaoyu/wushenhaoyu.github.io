+++
title = 'FlashAttention-2 的并行逻辑：从 Q 外循环到 warp 内计算'
date = '2026-12-10T16:54:59+08:00'
draft = false
categories = ['models-attention']
tags = ['FlashAttention', 'CUDA', '并行计算']
description = '按照 Q、K、Softmax、V 的计算顺序，逐层看清 block、warp 和线程分别负责什么。'
+++

**Q 外循环交给不同 block 并行，K/V 内循环由每个 block 自己跑完。** 固定一个请求、一个 head，看图中左侧的一组 Q 如何得到右侧的输出。

![手绘分块示意：Q 按行分给 block 和 warp，沿 K/V 方向分块计算并更新输出](/images/flash-attention-2/hand-drawn-parallelism.jpg)

## 1. Q 决定输出归谁

Q 的形状是 $[N_q,H_q,D]$。固定 head 后，沿 token 维每 $B_Q$ 行切一块。每行的 Softmax 只依赖自己的分数，所以不同块可以独立写回对应的 O 行。

以 $B_Q=64$、$B_K=32$、$D=64$、每个 block 4 个 warp 为例，采用 sliced-Q 分工：

| 层级 | 负责的计算 |
|---|---|
| `blockIdx.x = 1` | 读 `Q[64:128, :]`，写 `O[64:128, :]` |
| 其中的 warp 0 | 第 64～79 行，从 QK 一直算到 PV |
| 其中的 warp 1～3 | 依次负责 80～95、96～111、112～127 行 |
| warp 内 32 个 lane | 按 MMA 指令布局分持矩阵片段，协作完成乘加 |

这是一个示例布局。**沿 Q 分给 warp 的好处是同一输出行的状态始终归一个 warp，省去了跨 warp 合并。**

## 2. K/V 每轮换一块，Q 保持不动

图上方横放的是 $K^\top$。向右移动 32 列，对应右侧 V 向下移动 32 行。以从左往右扫描的第二轮为例，4 个 warp 都读 `K[32:64, :]` 和 `V[32:64, :]`，各自计算不同的 Q 行。

| 片上数据 | 加载和复用 |
|---|---|
| Q | 循环前协作加载，warp 可将自己的片段留在寄存器里，跨轮复用 |
| K/V | 每轮协作加载到当前 block 的共享内存，供 4 个 warp 共用 |
| 行最大值、分母、输出累加器 | 保存在寄存器里，跨轮更新 |

单缓冲时，读之前要等加载完成，覆盖之前要等所有 warp 读完。不同 block 各有自己的共享内存，重复读取同一段 K/V 时可能命中 L2。

单个 warp 每轮先做 $[16,64]\times[64,32]$ 的 QK 乘法，沿 $D$ 归约得到 16 行、每行 32 个分数。因果注意力可跳过整块未来的 K；跨过对角线的块要逐行屏蔽。例如 Q 第 70 行读到 K 第 64～95 行时，只保留 64～70，其余分数设为 $-\infty$。

## 3. Softmax 为什么要缩放旧结果？

固定一行 Q，记当前块缩放、掩码后的分数为 $S_j$。同一行的分数分散在多个 lane 的寄存器里。每个 lane 先求局部最大值，再用 shuffle 在持有该行的 lane 间归约。16 行各算各的。

每行初始状态为最大值 $m=-\infty$、分母 $\ell=0$、未归一化输出向量 $a=0$。跳过该行全被屏蔽的块。对每个有效块，先更新最大值：

$$
m'=\max(m,\max_j S_j)
$$

如果最大值从 3 变成 5，旧分数 $s$ 的权重也得从 $e^{s-3}$ 换成 $e^{s-5}$。所有旧权重都乘同一个 $e^{-2}$，因此只需缩放累加器，无需重读旧块。

$$
\alpha=e^{m-m'},\qquad \widetilde P_j=e^{S_j-m'}
$$

$$
\ell'=\alpha\ell+\sum_j\widetilde P_j
$$

分母可以先由各 lane 维护局部和，最后归一化前再合并。最大值则要在本轮求指数前对齐。

## 4. PV 如何跨块累加？

同一个 warp 用 $[16,32]$ 的未归一化权重乘 $[32,64]$ 的 V，得到 $[16,64]$ 的输出贡献。此时归约方向从 QK 的向量维 $D$ 换成了当前块的 32 个 KV 位置。

对一行输出的第 $d$ 个分量：

$$
a'_d=\alpha a_d+\sum_j\widetilde P_j V_{j,d}
$$

各 lane 用同一行的 $\alpha$ 缩放自己持有的输出分量，再加上本块贡献。图中的 $O_1,O_2$ 就这样依次合并。遍历完所有可见 K/V 后，只做一次归一化并写回：

$$
O_d=a_d/\ell
$$

参考：[FlashAttention-2 论文第 3.2、3.3 节](https://arxiv.org/html/2307.08691v1#S3) · [官方 Softmax 实现](https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/src/softmax.h)
