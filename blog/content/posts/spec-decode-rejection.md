+++
title = '投机解码 05｜三条请求挤在一起，哪行 logits 验哪个词？'
date = '2026-12-28T00:22:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['投机解码', 'Triton']
description = '把 11 行隐藏状态压成 8 行预测，跟着 RejectionSampler 找出每个请求的有效输出。'
+++

[1 并行验证](/posts/spec-decode-principles/) · [2 EAGLE-3](/posts/spec-decode-eagle/) · [3 DFlash 与 DSpark](/posts/spec-decode-dspark/) · [4 V2 主流程](/posts/spec-decode-vllm/) · **5 GPU 验证** · [6 KV 与调度](/posts/spec-decode-state/)

**一行 logits 是一个位置对整个词表的打分。验证要做的第一件事，是把每个候选词放到预测它的那行分数旁边。**

## 先看单个请求，为什么要错开一格？

主模型读入「好 / ， / 适合 / 散步」，对应 ID 为 50、60、70、80。第一个词已确定，后三个是草稿。假设贪心选词。

| 行号 | 本行输入 | 这一行要验证谁 | 主模型首选 |
|---:|---|---|---|
| 0 | 好 | ， | ， |
| 1 | ， | 适合 | 我们 |
| 2 | 适合 | 散步 | 散步 |
| 3 | 散步 | 没有候选，全通过才用 | 。 |

验证 70 要看第 1 行，因为「适合」的前一个词是逗号。第 1 行首次不一致，只留下第 0 行确认的逗号，再补第 1 行选的「我们」。后面两行不参与输出。

## 换成三个请求，这个逗号在哪一行？

把上面的请求叫 C，在前面插入 A 和 B。A 有两枚草稿。B 没有草稿，刚好读完四个提示词，只需最后一行预测第一个输出。忽略填充，所有行号从 0 开始。

| 请求 | 本轮输入 | 前向输出行 | 需要打分的行 |
|---|---|---|---|
| A | 10, 11, 12 | 0～2 | 0, 1, 2 |
| B | 20, 21, 22, 23 | 3～6 | 6 |
| C | 50, 60, 70, 80 | 7～10 | 7, 8, 9, 10 |

现在有 11 行隐藏状态。B 的前 3 行不参与选词，跳过它们，就剩下 8 行。GPU 用两个数组记录这件事。

```text
                        A       B       C
logits_indices       [0,1,2,    6,    7,8,9,10]   从原张量取哪行
取出后重新编号         0 1 2     3     4 5 6  7
```

**先取行。** 用 `logits_indices` [选出 8 行](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1765-L1766)，再投影到词表。假设隐藏层宽度 H、词表大小 V，形状依次是 `[11,H] → [8,H] → [8,V]`。

**再分请求。** 三个请求分别需要 3、1、4 行。从零开始依次加起来，得到 `cu_num_logits = [0,3,4,8]`。相邻两个数字给出每个请求的起点和终点，右端不包含。

现在可以回答开头的问题。C 从第 4 行开始，预测逗号用第 4 行，**逗号自己作为输入**在第 5 行。这行在原张量中是 `logits_indices[5] = 8`，正好拿来验证「适合」。

## 从一个请求的四行，怎么变成两个输出？

看标准单链路径。把词表切成多块是为了让不同 GPU 程序并行处理同一行。判断接受时仍然要按请求找到第一处拒绝。

| Triton 阶段 | 跟着 C 的第 5 行看 |
|---|---|
| [局部统计](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L218) | 每个词表块先找局部最大值，概率路径还要统计指数和 |
| [判断接受](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L520) | 汇总信息，确定第 4 行通过、第 5 行首次拒绝 |
| [重新采样](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L827) | 贪心已有「我们」。概率路径才需要从剩余概率里抽替代词 |
| [写入结果](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L1062-L1125) | 有效计数从 1 加到 2。贪心拒绝时词已写好，只需加计数 |

如果 C 全部通过，就轮到第 7 行。这里没有对应草稿，直接用主模型选 Bonus。

## 概率路径为什么还要算 LSE？

同一个词在两个模型里的原始分数不能直接相减。比如所有分数都加 10，选词概率根本没变。每行先算 `LSE = log(sum(exp(logits)))`，再用原始分数减 LSE，才得到能比较的对数概率。

记主模型概率为 p、草稿概率为 q。抽一个 (0,1) 里的均匀随机数 u，用 `log(u) ≤ log p − log q` 判断接受。若拒绝，按第一篇推过的正残差补词。[残差采样代码](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L978-L1042)给各词的对数残差权重加 Gumbel 噪声，各块各选一个赢家，最后比较赢家。

回到 C。四行里实际输出了两个词，所以[拒绝数](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/input_batch.py#L536-L542)是 4 − 2 = 2。它包括首次猜错的「适合」和受牵连的「散步」。下一篇就用这个 2 修正 KV 长度。

---

下一篇 · [草稿被拒绝，写进 KV Cache 的数据怎么办？](/posts/spec-decode-state/)
