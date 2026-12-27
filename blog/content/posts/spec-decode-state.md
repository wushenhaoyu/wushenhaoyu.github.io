+++
title = '投机解码 06｜草稿被拒绝，写进 KV Cache 的数据怎么办？'
date = '2026-12-28T00:21:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['投机解码', 'KV Cache']
description = '用两轮调度对齐真实序列、有效 KV、前缀索引和 CPU 的占位数量。'
+++

[1 并行验证](/posts/spec-decode-principles/) · [2 EAGLE-3](/posts/spec-decode-eagle/) · [3 DFlash 与 DSpark](/posts/spec-decode-dspark/) · [4 V2 主流程](/posts/spec-decode-vllm/) · [5 GPU 验证](/posts/spec-decode-rejection/) · **6 KV 与调度**

**为什么输出已经到 90，KV 却只到 60？** 先把“刚算过谁”和“刚预测出谁”分成两行看。以下只看单卡、普通全注意力、整块前缀缓存。

| 位置，从 0 开始 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| Target 实际读入并写了 KV | 50 | 60 | 70 | 80 |
| 验证后确定的序列 | 50 | 60 | 90 | 尚未确定 |
| 本轮结束可用的 KV | 50 | 60 | 失效 | 失效 |

90 来自 60 那行的预测。它还没作为输入跑过 Target。下一轮 `[90,100,110,120]` 从位置 6 开始，90 会覆盖 70 留下的 KV，100 会覆盖 80 留下的 KV。

## 同一条边界，GPU 和 CPU 怎么算？

原来有 5 个真实 token，前 4 个有 KV。本轮输入 4 个，输出 2 个，拒绝 2 个。先假设只有这一轮在途。

| 记录 | 更新 | 结果 |
|---|---|---|
| GPU 的真实长度 | 5 + 2 个有效输出 | 7 |
| GPU 的计算进度 | 4 + (4 个输入 − 2 个失效位置) | 6 |
| CPU 的计算进度 | 调度时先从 4 推到 8，回收结果时减 2 | 6 |

[GPU 写回](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/input_batch.py#L617-L635)后，后续 Attention 按有效进度寻址。失效位置即使留着旧字节，也不属于可读的历史。普通拒绝无需逐个清零或立刻退还整块显存。

## 别的请求会命中 70 的 KV 吗？

本请求能写某个位置，和其他请求能通过前缀哈希找到它，是两件事。假设每块 4 个 token。

- [调度时](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/kv_cache_manager.py#L625-L638)，登记上限是 `min(4+4, 5) = 5`。三个未确认的草稿都在范围外。
- [回收结果时](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L2494-L2517)，按修正后的进度扣掉仍在途的部分，上限到 6。新接受的 60 进入允许范围。

两次都只有第一块完整。第二块只有 50、60 两个有效位置，不能靠这次错误的 70、80 凑满。换个例子，如果每块只有两个位置，60 恰好补齐一块，即使请求在本轮结束，回收时也能登记它。

## A 还没回，CPU 怎么提前调度 B？

把同一请求的连续两轮叫 A、B。假设每轮验三枚草稿，预算充足，请求继续生成。A 提交后，CPU 手上有两种不同的占位。

| 字段 | 值 | 表示什么 |
|---|---|---|
| `num_output_placeholders` | 4 | A 最多返回 3 个接受词和 1 个额外输出 |
| `spec_token_ids` | [-1,-1,-1] | B 计划验证的 3 枚新草稿 |

[异步调度器记下占位](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/async_scheduler.py#L18-L51)后，[B 的计算量](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L824-L828)为 `5 个已知 + 3 个新草稿 + 4 个待定输出 − 8 个已安排位置 = 4`。若等 A 返回再算，则是 `7 + 3 − 6 = 4`。少接受两个，序列长度和有效 KV 长度一起减二，差值没变。

B 提交后，CPU 的计算进度已到 12，占位共 8。A 返回时，[扣掉两个失效位置](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L2453-L2463)，进度变 10，占位剩 6。再[结算两个真实输出](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L2955-L2958)，占位剩 4，正好属于 B。进度 10 里还有 B 的 4 个在途位置，已完成的仍是 6。

**能提前决定的是算几个。** [GPU 组装 B](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1616-L1626) 仍要用 A 产生的 90 和新草稿。普通同步调度也可能[只回传草稿宽度](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/utils.py#L74-L121)，异步调度更进一步，连这一步也能提前按计划占位。需要校验结构化输出时，CPU 才要看真实草稿内容。

若 A 命中 EOS，已提交的 B 可能白算。[Scheduler 跳过已结束请求的返回值](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L2415-L2424)。普通同流计算按顺序写显存，遇到能独立写 KV 的异步传输，vLLM 还会[推迟归还可能被写入的块](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3267-L3283)。

---

回看主线 · [从验证到下一轮草稿](/posts/spec-decode-vllm/)
