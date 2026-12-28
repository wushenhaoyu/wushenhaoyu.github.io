+++
title = '投机解码 04｜跟一轮 vLLM 推理，从验证到下一轮草稿'
date = '2026-12-28T00:23:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['投机解码', 'vLLM']
description = '沿着 Scheduler、Target 和 Draft 追踪 50、60、70、80 怎样变成下一轮输入。'
+++

[1 并行验证](/posts/spec-decode-principles/) · [2 EAGLE-3](/posts/spec-decode-eagle/) · [3 DFlash 与 DSpark](/posts/spec-decode-dspark/) · **4 V2 主流程** · [5 GPU 验证](/posts/spec-decode-rejection/) · [6 KV 与调度](/posts/spec-decode-state/)

**只跟一个请求走两轮。第一轮 GPU 一口气读了四个词，用户却只多看到「，我们」。第二轮 GPU 从哪个词接着读？**

先约定一套玩具分词。每格一个 token，数字只是方便跟源码对照的 ID。用单卡、同步调度、贪心采样，每轮猜三个词，先不考虑停止条件。

| 上一轮结束时 | 文本 | Token ID |
|---|---|---|
| 已经跑过主模型，有 KV | 今天 / 的 / 天气 / 很 | 10、20、30、40 |
| 刚刚生成，用户已经能看见 | 好 | 50 |
| 小模型猜的，用户还看不见 | ， / 适合 / 散步 | 60、70、80 |

## 谁在调用谁？

```text
EngineCore
├─ Scheduler.schedule()      决定谁跑、跑几个位置
├─ Executor → Worker → GPUModelRunner
│  ├─ execute_model()         主模型前向
│  └─ sample_tokens()         验证 → 更新本地状态 → 猜下一轮
└─ Scheduler.update_from_output()   结算本轮结果
```

前两步之间传的是计算计划。最后回来的才是这轮确定的词。下面顺着同一个请求走一遍。

## ① 为什么主模型还要再读一个「好」？

上一轮主模型读到「很」，根据「很」那一行的输出选出了「好」。当时它还没读过「好」，自然也没有这个词的 KV。

如果不开投机解码，这一轮只要喂「好」，看看它后面该接什么。现在手里另有三个猜测，干脆拼在「好」后面一起算。

> Scheduler 安排 **1 + 3 个位置**，Worker 从 GPU 取出 **[50, 60, 70, 80]**。前四个词的 KV 已经在显存里，无需重算。

## ② 四个位置都算了，为什么只输出两个？

在 `execute_model()` 里，主模型一次前向得到四行隐藏状态。到 `sample_tokens()`，每行都可以给**下一个词**打分。假设各行最高分如下。

| 本行读到 | 预测下一个词 | 跟草稿对照 |
|---|---|---|
| 好 | ， | 猜的也是「，」，接受 |
| ， | 我们 | 猜的是「适合」，改成「我们」 |
| 适合 | 散步 | 这行以「适合」为前提，丢弃 |
| 散步 | 。 | 这行也走错了分支，丢弃 |

第三行其实猜对了「散步」。但它回答的是「今天的天气很好，适合___」，而眼下要续写的是「今天的天气很好，我们___」。两个问题不同，不能沿用这行结果。

所以本轮交给用户的是 **[60, 90]，也就是「，我们」**。只有逗号来自草稿，「我们」来自主模型。

## ③ 现在停在断点上，应该看见什么？

在 Worker 的 [postprocess_sampled()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2418-L2424) 执行完后，先看同一个请求的三项记录。

| 变量 | 之前 | 之后 | 怎么数 |
|---|---:|---:|---|
| `total_len` | 5 | 7 | 新增「，」「我们」 |
| `num_computed_tokens` | 4 | 6 | 新写的 KV 里只有「好」「，」能留 |
| `last_sampled_tokens` | 50 | 90 | 最新确定的是「我们」 |

又出现了开头那种情况。「我们」已经选出来了，但还没被主模型读过。下一轮从它开始。

## ④ 下一轮三个候选是谁准备的？

还是在本轮 `sample_tokens()` 里，Worker 调用 [propose()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2426-L2458)。以 EAGLE-3 为例，它利用主模型刚算出的特征，结合最新的「我们」先猜「去」，再自己往后猜「公园」「吧」。这三个 ID 暂存在 GPU 的 `draft_tokens` 中。

[EngineCore](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L738-L757) 拿到本轮结果后，Scheduler 把「，我们」追加进真实序列。普通同步调度还会拿到草稿数量，知道下轮可再排三个候选。

| 下一轮开始时 | 文本 | Token ID |
|---|---|---|
| 已有有效 KV | 今天 / 的 / 天气 / 很 / 好 / ， | 10 到 60 |
| 待主模型读入 | 我们 | 90 |
| 等待验证 | 去 / 公园 / 吧 | 100、110、120 |

**下一轮输入就是 [90, 100, 110, 120]。** 想从头复述一轮，先找到那个“用户已看见、主模型还没读过”的词，再把草稿接在它后面。

## 回源码只找这三个地方

- 启动时，[SpeculativeConfig 初始化](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/config/speculative.py#L1434)解析方法，GPUModelRunner 调用[工厂函数](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/__init__.py#L18-L49)来[创建 Speculator](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L318-L330)。这一步只做一次。
- 每轮，[Scheduler 算出](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L824-L833)要处理几个位置，再[申请 KV 空间](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L897-L905)。[Worker 组装输入](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1616-L1626)后，由 [execute_model() 保存隐藏状态](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2249-L2263)。
- 进入[采样分支](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1788-L1801)，拿到有效输出后回到上面的第 ③ 步。

---

下一篇 · [三条请求挤在一起，哪行 logits 验哪个词？](/posts/spec-decode-rejection/)
