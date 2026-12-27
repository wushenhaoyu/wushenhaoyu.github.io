+++
title = '投机解码 03｜一次猜出多个词，要全部验证吗？'
date = '2026-12-28T00:24:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['投机解码', 'DSpark']
description = '从 DFlash 的并行草稿到 DSpark 的相邻词修正和验证预算。'
+++

[1 并行验证](/posts/spec-decode-principles/) · [2 EAGLE-3](/posts/spec-decode-eagle/) · **3 DFlash 与 DSpark** · [4 V2 主流程](/posts/spec-decode-vllm/) · [5 GPU 验证](/posts/spec-decode-rejection/) · [6 KV 与调度](/posts/spec-decode-state/)

**把“生成几个”和“验证几个”分开看。** DFlash 让多个草稿位置共享一次模型前向，DSpark 又给相邻位置补上依赖，并按请求决定哪些位置值得送去验证。

## DFlash 如何一次猜三个？

上轮已经确定到 90。EAGLE-3 先猜 100，才能把 100 喂回去猜 110。[DFlash](https://arxiv.org/abs/2602.06036) 则把 90 当作起点，后面摆三个待预测位置。

| 本轮草稿块 | 起点 | 位置 1 | 位置 2 | 位置 3 |
|---|---|---|---|---|
| 输入 | 90 | MASK | MASK | MASK |
| 候选 | 已知 | 100 | 110 | 120 |

三个位置一起读取上下文，在一次前向中得到各自的预测。这里的 MASK 是占住待预测位置的输入符号，和 Attention 的可见性掩码用途不同。

长历史放在哪里？Draft 把 Target 提供的特征[投影并存成上下文 K/V](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L431-L477)。上下文越长，缓存也越大。若 Target 只接受 100，随后改出 115，下一轮就从 115 出发，补入已确认位置的上下文。110、120 随着这次拒绝一起失效。

## DSpark 为什么还要从左往右走一遍？

并行预测第二个位置时，模型还不知道第一位最终选了 100 还是 101。两种开头，适合的下一个词可能完全不同。

[DSpark 的 Markov Head](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L296-L358) 把这份依赖留给较轻的采样步骤。以第二位为例，先算好整个词表的基础分数，再根据前一位实际选中的 100 给候选分数加偏置。可以把这一步简写成 `修正分数 = 基础分数 + W1[100] @ W2`。查表取出一个短向量，再投影成一整行词表偏置。若前一位改成 101，就换用 W1 的另一行。

**各位置并行跑模型，随后依次修正分数、选词。** 这样保留了相邻 token 的联系，又不用为每个位置重新执行整套草稿模型。

## 候选都生成了，为什么不全验？

因为 Target 验证每个位置都要花算力。第一个位置被拒绝，后两个位置算得再准也用不上。[置信度头](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L360-L371) 提供估计，调度时关心的是从第一位到这里能否连续通过。

假设两个请求都猜了三枚草稿，下表给出示意的**累计通过概率**。

| 请求 | 通过第 1 位 | 连过前 2 位 | 连过前 3 位 |
|---|---:|---:|---:|
| A | 95% | 85% | 75% |
| B | 90% | 35% | 10% |

如果只剩四个草稿验证位置，平均分给 A、B 各两个，期望接受 3.05 枚。给 A 三个、B 一个，期望变成 3.45 枚。这里单独数草稿，没把每个请求本来就需要的预测行算进去。

[DSpark 论文](https://arxiv.org/abs/2607.05147)还考虑引擎在不同批量下的实测耗时，决定总预算。上面的四个位置是为了说明如何分配，实际预算随负载和硬件变化。置信度只影响送验长度，最终能留下几个仍由 Target 验证。

---

下一篇 · [跟一轮 vLLM 推理，从验证到下一轮草稿](/posts/spec-decode-vllm/)
