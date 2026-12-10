+++
title = 'FlashAttention：一个 Q 块如何遍历 KV'
date = '2026-12-10T08:00:00+08:00'
description = '一份学习示例：从分块和循环出发，重新串起 Attention 的计算过程。'
categories = ['models-attention']
image = '/covers/attention.svg'
tags = ['FlashAttention', 'CUDA', '学习笔记']
+++

> 这是一篇用于预览博客排版的简短学习笔记。讨论普通前向计算的基本分工，不代表完整的高性能实现。

## 先看张量形状

对于一个请求、一个 Query head，一块 Query 可以表示为 `[BQ, D]`。

每次读取一个 K/V 块，大小都是 `[BK, D]`，于是当前分数矩阵是 `[BQ, BK]`，输出累加器是 `[BQ, D]`。

## Q 固定，KV 循环

一个常见的前向组织方式，是把不同 Q 块分配给不同线程块；每个线程块固定自己的 Q，循环处理需要关注的 K/V。

```python
# 算法示意，不是可直接执行的 Kernel
Q_tile = load_query_tile()
m, l, acc = initialize_state()

for K_tile, V_tile in visible_kv_tiles:
    scores = Q_tile @ K_tile.T * scale
    # causal / 边界 mask 在这里限制可见位置
    m, l, acc = online_softmax_update(scores, V_tile, m, l, acc)

output = acc / l
```

## 循环里保留什么

| 状态 | 含义 |
| --- | --- |
| `m` | 已处理分数的逐行最大值 |
| `l` | 以当前最大值为基准的累计指数和 |
| `acc` | 使用相同基准累计的未归一化加权 V |

每块的 `PV` 会加入 `acc`。当运行最大值变化时，旧的累计量需要先按比例缩放，再加上新贡献。全部 KV 块处理完，才做最后的归一化。

## 线程分工与算法分块是两层问题

一个 tile 包含多少元素，不等于一个 CUDA block 有多少线程。教学实现可以让一个 warp 负责一个 Q；高性能实现还会结合 Tensor Core、布局和流水线选择不同分工。

## 回顾时问自己

- 为什么不同 Q 行可以独立计算？
- 为什么不能对每个 KV 块独立做完 Softmax 再相加？
- `BQ`、`BK` 与线程数分别代表什么？
