+++
title = '深入理解 vLLM 的 PD 分离架构'
date = '2026-12-24T08:02:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', 'PD 分离', 'KV Cache', 'NIXL']
description = '从 Proxy 派发到首 token 返回，跟着一条请求看两套 Scheduler 怎样交接 KV、安排计算和释放资源。'
+++

**PD 分离（Prefill–Decode Disaggregation）把一次大模型推理拆给两组独立的推理实例。** Prefill 实例（P）读完输入，留下每层 Attention 的 Key 和 Value。Decode 实例（D）接过这些 KV Cache，继续逐个生成 token。用户始终只发一次请求。

为什么值得拆开？想象你正在看一段回答逐字输出，另一位用户刚好提交了一篇长文。长文的 Prefill 能同时计算许多输入位置，已经开始生成的请求每轮通常只前进一步。如果两者排在同一批里，长文占用的计算时间就可能让你的下一个字迟迟不出现。

把两段工作放到不同的 GPU 上，D 就能按自己的节奏生成。代价是每条新请求都多了一次交接。**理解这套架构，关键是看清请求怎么走、KV 怎么走，以及两者在哪里汇合。**

## 切开的位置究竟在哪里？

如果把 Transformer 的前 18 层放到一张卡、后 18 层放到另一张卡，每个 token 都要过两张卡，中间传隐藏状态。这叫流水线并行。这里采用另一种切法。

| 单个请求 | 运行哪些层 | 算完留下什么 |
|---|---|---|
| P 读完整段提示词 | 从第 1 层到最后一层 | 各层对提示词的 K、V |
| D 继续写回答 | 每步也从第 1 层到最后一层 | 各层不断追加新位置的 K、V |

为什么只把原文发给 D 还不够？原文能恢复 token ID，但 D 的第 1 层要读历史 K、V，第 2 层又需要另一份历史 K、V。没有这些张量，D 就得自己把提示词再跑一遍。**节省一次重算，换来一次跨实例传输**，这才有了下面的交接流程。

## 整体架构

下面采用最简单的 1P1D 部署。P 和 D 各占一张 GPU，各自加载完整的 Qwen3-8B，各有一套调度器、模型执行进程和显存池。

```mermaid
%%{init: {"flowchart":{"rankSpacing":32,"nodeSpacing":30,"padding":10}}}%%
flowchart TB
    U["用户"] <--> G["Proxy · 请求路由"]
    G <-->|输入与交接参数| PS
    G <-->|输入与输出流| DS
    subgraph P["P · Prefill 实例"]
        PS["Scheduler · 管理源块"]
        PW["Worker · GPU 0 的 KV 池"]
        PS --- PW
    end
    subgraph D["D · Decode 实例"]
        DS["Scheduler · 分配目标块"]
        DW["Worker · GPU 1 的 KV 池"]
        DS --- DW
    end
    PW ==>|KV 数据| DW
```

图中省略了实例内部的 API Server 和 Executor。读图时沿两条路径看就够了。

- **请求路径经过 Proxy。** 它先把输入交给 P，再把原始输入和 P 返回的交接参数发给 D，最后把 D 的输出流转给用户。
- **数据路径连接两个 KV 池。** P 返回的参数里有地址和块号。D 根据这些信息直接读取 KV，大块张量无须经过 Proxy。

vLLM 用 **KV Connector** 把这两条路径接起来。每个实例里都有调度侧和执行侧两个角色。Scheduler 侧知道哪些请求需要交接、哪些块必须保留。Worker 侧能访问显存，负责执行传输并报告结果。

## 一次请求的完整流程

先从头到尾看一次。假设请求 A 输入 2048 个 token，要求最多输出 128 个。D 恰好已经缓存了开头 512 个 token 的系统提示词，因此只需要接收剩下的 1536 个位置。

```mermaid
%%{init: {"sequence":{"mirrorActors":false,"actorMargin":35,"width":110,"height":40,"messageMargin":19,"boxMargin":5,"noteMargin":6,"diagramMarginY":6,"showSequenceNumbers":false}}}%%
sequenceDiagram
    participant C as 用户
    participant G as Proxy
    participant P as P 实例
    participant D as D 实例
    C->>G: ① 原始请求
    G->>P: prompt，最多生成 1 个 token
    P->>P: ② 计算输入，保留 KV
    P-->>G: 交接参数
    G->>D: ③ 原始请求和交接参数
    D->>D: 查前缀，分配接收块
    D->>P: ④ 按需握手，发起读取
    P-->>D: 缺少的 1536 个位置的 KV
    par 两端分别处理完成状态
        P->>P: 收齐通知，释放源块
    and
        D->>D: 恢复调度，重算末位
    end
    D-->>G: ⑤ 首 token 和后续输出
    G-->>C: 流式返回
```

**P 回复 Proxy 时，KV 仍留在 P 上。D 读完后，P 就能释放这些块，无须等用户读完整段回答。** 这两个时刻决定了请求在两边各占用多久的显存。

## 对照源码看五个阶段

以下跟踪 vLLM `8c17e469` 的 [NIXL Pull 测试 Proxy](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L213-L244)。假设普通全注意力、每块 16 个 token、不使用投机解码。首 token 由谁返回取决于网关的交接策略，下面讲的是这个示例的选择。

### ① Proxy 派发预填充请求

Proxy 为 P 准备一份请求副本，把 [max_tokens 设为 1](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L153-L180)。这个参数限制的是输出长度，2048 个输入位置仍要全部处理。这样 P 完成 Prefill 并采样一次就能结束，原请求的 128 个输出额度留给 D。

### ② P 完成计算，交出块号

P 分配 2048 ÷ 16 = 128 个块。模型每经过一层 Attention，就把该层的 K 和 V 写进本地 KV Cache。

通常，请求结束就能归还块。这里如果立即归还，下一条请求可能覆盖 D 正要读的数据。因此 [request_finished()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L254-L301) 一边通知本地 Scheduler 延迟释放，一边返回交接参数 `kv_transfer_params`，其中记录了 P 的引擎 ID、握手地址、请求 ID 和 128 个源块号。

[Proxy 从回复里取出交接参数](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L226-L244)，随原始 prompt 发给 D。它没有把 P 采样的 token 追加到输入末尾。这一点决定了第 ⑤ 步的做法。

### ③ D 核对已有前缀，分配接收空间

D 要原始 prompt 的一个原因是能用它查自己的前缀缓存。[Scheduler.schedule()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L1144-L1164) 先得到本地命中长度，再调用 [get_num_new_matched_tokens()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L37-L70)，从 P 可提供的范围中扣除本地已缓存的部分。

| 输入位置 | D 的处理 | 块数 |
|---|---|---:|
| 0～511 | 直接复用本地前缀 | 32 |
| 512～2047 | 预留位置，等待远端数据 | 96 |

Connector 返回 `(1536, True)`，表示可以异步加载 1536 个位置。于是出现了看似矛盾的两行调度结果。

- [num_new_tokens = 0](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L1325-L1328) 表示这一轮不把该请求送进模型计算。
- [allocate_slots()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/kv_cache_manager.py#L601-L625) 仍要给它准备空间。接入已有的 32 块后，[从块池取出](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/single_type_kv_cache_manager.py#L475-L485) 128 − 32 = 96 块。这些块已经分给请求，内容还不能使用。

### ④ Worker 搬运 KV，调度器接收结果

A 此时处于 `WAITING_FOR_REMOTE_KVS`。一个常见的疑问是，A 没有进入本轮计算批次，Worker 怎么知道要替它搬数据？

**同一份 SchedulerOutput 可以同时带计算任务和传输任务。** 假设请求 B 正在生成，Worker 这一轮可以为 B 运行模型，同时推进 A 的传输。A 走的是下面这条路径。

```text
D 的 Scheduler
  update_state_after_alloc()   登记 A 的 96 个接收块
  build_connector_meta()       生成本轮传输计划
            ↓
  SchedulerOutput.kv_connector_metadata
            ↓
D 的 Worker
  start_load_kv()              首次连接时握手，随后发起 READ
  get_transfer_results()       检查在途任务
            ↓
  ModelRunnerOutput.kv_connector_output
            ↓
D 的 Scheduler                 登记 A 的接收结果
```

读源码时，顺着 [分配后的登记](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L149-L183)、[计划下发](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L500-L523) 和 [Worker 收集结果](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/kv_connector.py#L147-L166) 三个位置就能跟住 A。这条路径可能跨越多个调度轮次。

正常完成后，P 侧的 `finished_sending` 让 Scheduler 可以归还源块。D 侧的 `finished_recving` 让 Scheduler 知道数据已到，[下次检查等待队列](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3730-L3745) 时再恢复 A。能否立刻运行还取决于本轮预算。

### ⑤ D 生成首 token，Proxy 转发回答

D 已经有了 2048 个位置的 KV，为什么还要做一次模型计算？

Attention 缓存的是每层的 K、V。采样需要最后一个输入位置经过整个模型后的隐藏状态，再由 LM Head 算出词表分数。P 没有把这份隐藏状态传过来，Proxy 也没沿用 P 的采样结果。

所以在完整命中的情况下，[D 的 Scheduler](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3715-L3725) 会把计算进度回退一个位置。

```python
request.num_computed_tokens = request.num_tokens - 1
```

从 2048 回到 2047。D 以最后一个输入 token 为本轮输入，读取前 2047 个位置的历史 KV，重算末尾位置并采样。用户看到的第一个 token 就来自这里。后续走普通 Decode，Proxy 沿原连接转发输出，直到 D 遇到停止条件或达到输出上限。

## 什么时候值得分离？

回看这条请求，P 承担长输入计算，D 避开了整段 Prefill，却要为交接付出时间和显存。在读取期间，P 仍持有 128 个源块，D 同时占用了 96 个新块。若 D 排队很久，P 的显存也会跟着紧张。

我会先看混合部署中，长输入到达时，正在生成的请求是否出现明显的 **ITL（相邻 token 间隔）长尾**。再用相同的 GPU 总数和请求流量对比分离部署，看 ITL 的改善能否抵消新请求 **TTFT（首 token 延迟）** 中增加的排队与交接时间。若瓶颈一直在 D，继续增加 P 的算力还可能让更多 KV 堆在等待交接的队列里。

想进一步拆开第 ④ 步，可以看 [NixlConnector 如何把 P 的 105 号块读到 D 的 203 号块](/posts/vllm-nixl-connector/)。
