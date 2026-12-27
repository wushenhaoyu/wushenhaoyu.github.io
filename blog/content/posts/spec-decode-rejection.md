+++
title = '投机解码 05｜三条请求挤在一起，哪行 logits 验哪个词？'
date = '2026-12-28T00:22:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['投机解码', 'Triton']
description = '把 11 行隐藏状态压成 8 行预测，跟着 RejectionSampler 找出每个请求的有效输出。'
+++

[1 并行验证](/posts/spec-decode-principles/) · [2 EAGLE-3](/posts/spec-decode-eagle/) · [3 DFlash 与 DSpark](/posts/spec-decode-dspark/) · [4 V2 主流程](/posts/spec-decode-vllm/) · **5 GPU 验证** · [6 KV 与调度](/posts/spec-decode-state/)

**读 GPU 验证代码，先问两件事。哪一行预测这个候选？这一行属于哪个请求？** 两个索引分别回答这两个问题。

## 把三个请求放在同一个 batch

A、B、C 各有 2、0、3 枚草稿。为了看出两套索引的差异，假设 B 正好完成四个 token 的 Prefill，只需最后一行预测首个输出。忽略 padding，行号从 0 开始。

| 请求 | Target 输入 | 前向隐藏状态行 | 取哪些行算 logits | 压紧后的 logits 行 |
|---|---|---|---|---|
| A | 10, 11, 12 | 0～2 | 0, 1, 2 | 0～2 |
| B | 20, 21, 22, 23 | 3～6 | 6 | 3 |
| C | 50, 60, 70, 80 | 7～10 | 7, 8, 9, 10 | 4～7 |

- `logits_indices = [0,1,2,6,7,8,9,10]`，从 11 行隐藏状态里[选出 8 行](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1765-L1766)去做词表投影。
- `cu_num_logits = [0,3,4,8]`，对每个请求的行数 3、1、4 做前缀和。C 占 `[4,8)`，B 只占 `[3,4)`。

**C 的 60 由哪行验证？** 压紧后的第 4 行（从 0 开始） 对应原始行 7，输入是 50。它预测下一个 token，正好验证 60。再往后，行 5 验 70，行 6 验 80，行 7 留给 Bonus。

## 四个 Triton Kernel 怎么接起来？

只跟标准单链路径。假设 C 接受 60，在 70 处拒绝。

| 源码入口 | 这一步做什么 |
|---|---|
| [局部统计](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L218) | 词表分块，按采样模式准备最大值或指数和等统计量 |
| [判断接受](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L520) | 找到连续接受的前缀，C 到 60 为止 |
| [重新采样](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L827) | 在断点行选替代词，全部通过时改用 Bonus 行 |
| [写入结果](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L1062-L1125) | 补上最后一个输出并把计数加一，得到 60、90 |

**贪心拒绝**时，Target 的 argmax 已经写好。最后一步加完计数就可以返回。**概率拒绝**时，需要从 Target 比 Draft 多出来的那部分概率里抽一个词。

## 为什么会看到 LSE 和 Gumbel？

两套 logits 各有自己的归一化常数。以 Target 为例，`LSE = log(sum(exp(logits)))`，每个分数减去 LSE 就得到 log p。同理得到 log q。接受条件可以写成 `log(u) ≤ log p − log q`，其中 u 是 (0,1) 的均匀随机数。

发生拒绝时，只保留 p 大于 q 的词。[残差采样代码](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L978-L1042)算出正残差的对数权重，加 Gumbel 噪声后取最大值。这样各词表块可以先找局部赢家，再比较各块赢家。全接受时最后一行没有对应的草稿，直接按 Target 分布选 Bonus。

## 从 8 行预测回到 3 个请求

假设 A 全接受，B 采到首个输出，C 仍在 70 处拒绝。忽略停止条件。

| 请求 | 有效输出 | num_sampled | num_rejected |
|---|---|---:|---:|
| A | 11、12、Bonus | 3 | 0 |
| B | 首个输出 | 1 | 0 |
| C | 60、90 | 2 | 2 |

C 的拒绝数包括 70 和随后失效的 80。对这里三个请求，[拒绝数](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/input_batch.py#L536-L542)都等于预测行数减有效输出数。B 虽然没有草稿，也能和另外两个请求共用验证入口。若 B 还没完成 Prefill，就不能用这个例子里的首个输出规则。

---

下一篇 · [草稿被拒绝，写进 KV Cache 的数据怎么办？](/posts/spec-decode-state/)
