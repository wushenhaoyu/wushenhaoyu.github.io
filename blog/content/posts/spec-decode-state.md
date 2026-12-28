+++
title = '投机解码 06｜草稿被拒绝，写进 KV Cache 的数据怎么办？'
date = '2026-12-28T00:21:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['投机解码', 'KV Cache']
description = '用两轮调度对齐真实序列、有效 KV、前缀索引和 CPU 的占位数量。'
+++

[1 并行验证](/posts/spec-decode-principles/) · [2 EAGLE-3](/posts/spec-decode-eagle/) · [3 DFlash 与 DSpark](/posts/spec-decode-dspark/) · [4 V2 主流程](/posts/spec-decode-vllm/) · [5 GPU 验证](/posts/spec-decode-rejection/) · **6 KV 与调度**

**请求已经写到「今天的天气很好，我们」，为什么主模型的 KV 只到逗号？** 看这轮输入和输出各自在哪一步产生。

## 一轮结束后，有三处记录

```text
CPU  Scheduler 的 Request    已确认哪些词，还要安排几个位置
             ↓ 调度计划                       ↑ 采样结果
GPU  Worker 的请求状态       保存词、已计算长度、下一轮草稿
             ↓ 位置 + 块表
GPU  每层的 KV Cache         模型实际写下的 K、V 数值
```

为了看清 GPU 和 CPU 分别在记什么，先按同步调度走。单卡，普通全注意力，每个缓存块放四个位置。开头「今天 / 的 / 天气 / 很」的 KV 在第一块里，最新选出的「好」还没跑过前向。

## 第二块写满了，为什么只认前两个位置？

主模型把「好」和草稿「，适合散步」一起读进去。四个位置都写了 KV。贪心验证时逗号通过，主模型读到逗号后却选了「我们」。

| 第二块内的偏移 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| GPU 刚写下的 KV 属于 | 好 | ， | 适合 | 散步 |
| 确认后的文本 | 好 | ， | 我们 | 还没生成 |
| 下一轮开始前可以读吗 | 可以 | 可以 | 不可以 | 不可以 |

「我们」只在采样时出现，还没有自己的 KV。下一轮，Worker 要把「我们」放到偏移 2，重新计算 K、V，覆盖「适合」留下的值。只要控制好有效长度，就不用特地清零后两个位置。

| 谁在更新 | 原来 | 这轮怎么改 | 结果 |
|---|---:|---|---:|
| Worker 的文本长度 | 5 | 加上逗号和「我们」 | 7 |
| [GPU 写回](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/input_batch.py#L617-L635)的计算进度 | 4 | 输入 4 个，扣掉 2 个失效位置 | 6 |
| Scheduler 的计算进度 | 4 | 先安排到 8，看到拒绝结果再减 2 | 6 |

## 别的请求会把旧的「适合」读走吗？

其他请求靠前缀哈希查完整块。自己拿到一个块号可以往里写，并不意味着别人已经能靠哈希找到它。

- [调度时](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/kv_cache_manager.py#L625-L638)，上限是 `min(4+4, 5) = 5`。当时只有五个词确定，三个猜测暂不登记。
- [回收结果时](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L2494-L2517)，上限到 6。现在知道逗号也对了。没有其他在途计算时，就可以登记到逗号为止的完整块。

本例每块四个位置，5 和 6 都只够登记第一块。换成每块两个位置，逗号就刚好补齐第三块。即使请求在这轮结束，其他请求也有机会复用它。这就是两次调用会产生不同结果的情况。

## 开启异步调度，为什么可以先排下一轮？

把刚才这轮叫 A，下一轮叫 B。CPU 还没收到「，我们」，只知道 A 最多产出四个词。B 预计还会验证三个新草稿。[异步调度器记下占位](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/async_scheduler.py#L18-L51)时要分开记这两个数。

| 字段 | 数值 | 谁的事情 |
|---|---|---|
| `num_output_placeholders` | 4 | A 还没回来的输出，最多三枚接受词加一个 Bonus |
| `spec_token_ids` | [-1,-1,-1] | B 计划验证三枚新草稿，ID 还未知 |

为什么按最多四个算，结果却仍然正确？假设预算充足、请求继续生成，比较两种结局。

| A 的结果 | 确定的词数 | 有效 KV 数 | B 要喂给主模型 |
|---|---:|---:|---|
| 三枚全对，另得 Bonus | 5+4=9 | 4+4=8 | 9−8+3=4 |
| 只对一枚，另得「我们」 | 5+2=7 | 4+2=6 | 7−6+3=4 |

每少接受一个词，文本和有效 KV 就一起短一个位置。两者始终差一个。CPU 能先算出[B 的计算量](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L824-L828)，但 [GPU 组装 B](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1616-L1626) 仍要等 A 给出「我们」和新草稿。

### 如果在调试器里看到进度是 10

B 也已提交时，CPU 已经从 8 先推进到 12。A 回来[扣掉两个失效位置](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L2453-L2463)，得到 10。其中 4 个还属于 B，所以实际完成的是 6。输出占位也要从 8 减去这两个失效位置，再[结算两个真实输出](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L2955-L2958)，只剩 B 的 4 个。

还有两个容易混淆的边界。普通同步调度也可能[只回传草稿宽度](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/utils.py#L74-L121)，只有需要文法校验等场景才需要真实草稿。若 A 选出 EOS，B 可能白算，[Scheduler 跳过已结束请求的返回值](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L2415-L2424)。正常同流写入有先后次序，异步 KV 传输可能独立写显存时，还要[推迟归还可能被写入的块](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3267-L3283)。

---

回看主线 · [从验证到下一轮草稿](/posts/spec-decode-vllm/)
