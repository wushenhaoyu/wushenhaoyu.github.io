+++
title = 'vLLM 数据并行 01｜8 张 GPU，为什么只有 4 个 Scheduler？'
date = '2026-12-28T15:03:00+08:00'
draft = false
categories = ['distributed']
tags = ['vLLM', '数据并行', '张量并行', 'KV Cache']
description = '跟一条 48 token 的请求走一遍，看看谁选副本、谁分配 Block ID，以及两张卡为什么都写 Block 5。'
+++

假设一台机器上有 8 张 GPU，启动 Qwen3-8B 时指定了 `DP=4、TP=2`。现在用户发来一条请求。它会去几张卡？如果两张卡都要保存 KV，调度器要分配几次缓存？

先记住一个数法。**每份模型副本有一个 Scheduler，每张参与计算的 GPU 对应一个 Worker。** 在这个例子里，4 个副本各自接收请求，每个副本用两张卡一起算。

## 先把 8 张卡摆好

数据并行（DP）让不同模型副本分担请求。张量并行（TP）让多张卡分担一份模型里的矩阵计算。本文用普通 Dense 模型，单机、内部负载均衡、PP=1，显式指定一个 API Server，方便跟踪请求。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
vllm serve Qwen/Qwen3-8B \
    --data-parallel-size 4 \
    --tensor-parallel-size 2 \
    --api-server-count 1
```

```mermaid
flowchart TB
    U["用户请求 A"] --> F["API Server · 选择副本"]
    F -.-> C0["EngineCore 0"]
    F -.-> C1["EngineCore 1"]
    F ==>|本次选中| C2["EngineCore 2"]
    F -.-> C3["EngineCore 3"]
    C0 --> G0["GPU 0 + 1"]
    C1 --> G1["GPU 2 + 3"]
    C2 ==> G2["GPU 4 + 5"]
    C3 --> G3["GPU 6 + 7"]
```

虚线表示其他候选副本。A 只发给 EngineCore 2，所以 GPU 4 和 5 会处理它。与此同时，GPU 0 和 1 可以给另一条请求做 Prefill，GPU 6 和 7 可以空闲。各个副本的调度步数可以不同。

如果把 TP 改为 1，仍保持 DP=4，就只需要 4 张卡。要用满 8 张卡可以改成 DP=8，此时有 8 个 Scheduler。决定单条请求通常要用几张卡的是这里的 TP 配置。

## 跟着请求 A 走一遍

假设分词后 A 有 48 个 token，未命中前缀缓存，本轮预算足够一次处理完。

1. **前端选副本。** AsyncLLM 持有的 Client 给请求填上 `client_index`，选中 EngineCore 2，通过 ZMQ 直发。Coordinator 在后台提供负载快照，用户请求不经过它。[请求发送入口](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core_client.py#L1679-L1689)
2. **Scheduler 选本轮要算的 token。** A 进入 EngineCore 2 的等待队列。调度器可以把它和其他请求一起组批，将每条请求的 token 数、分配到的块等信息写进一份 `SchedulerOutput`。
3. **Executor 让两个 Worker 算同一批请求。** EngineCore 2 里的 [MultiprocExecutor](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/executor/multiproc_executor.py#L431-L442) 将执行指令和这份调度结果[广播给两个子进程](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/executor/multiproc_executor.py#L513-L521)。两边都看见 A 的 48 个 token，各自用本卡的权重分片计算，层内按需通信。
4. **结果回到原来的前端。** 普通生成路径中，执行和采样可以分两次调用。两个 Worker 都参与计算，由指定的 [output rank](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/executor/multiproc_executor.py#L684-L699) 回报结果。Scheduler 更新 A 的进度，按 [client_index 整理输出](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L2618-L2631)，前端按请求 ID 找到对应的流，反分词后返回给用户。

这里有两次不同的选择。前端决定 **A 去哪个副本**，这个副本的 Scheduler 决定 **A 这一步和谁一起算、算多少**。后续 Decode 继续使用这个副本已经保存的状态。

## 两张卡为什么都写 Block 5？

把 EngineCore 2 放大。假设每块容纳 16 个 token，Scheduler 的 KVCacheManager 给 A 分配了三个块，编号为 `[5, 12, 23]`。两边的 ModelRunner 都把这三个编号写入各自的 [Block Table](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1357-L1359)。

Qwen3-8B 有 36 层，每层 8 个 KV Head，head_dim 为 128。按 [Qwen3 的 TP 切分逻辑](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/models/qwen3.py#L152-L177)，TP=2 时每张卡负责 4 个 KV Head。只看其中一层，按普通块布局画出来就是下表。

| A 的 token 位置 | 物理块编号 | GPU 4 存的 K、V | GPU 5 存的 K、V |
|---|---|---|---|
| 0～15 | 5 | Head 0～3 | Head 4～7 |
| 16～31 | 12 | Head 0～3 | Head 4～7 |
| 32～47 | 23 | Head 0～3 | Head 4～7 |

拿位置 17 来算。它在第二个块里，块内偏移为 1。两边都算出 `slot = 12 × 16 + 1 = 193`。GPU 4 往自己的第 193 个位置写前四个头，GPU 5 往自己的第 193 个位置写后四个头。两张卡各有一份显存，写入互不覆盖。

这就解释了初始化时一个容易忽略的细节。假设 GPU 4 能容纳 30,000 块，GPU 5 只能容纳 28,000 块，[规划代码会把块数统一到较小值](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/kv_cache_planning.py#L1575-L1591)。否则 Scheduler 一旦分配 29,000 号块，GPU 5 就找不到对应位置。**两边的 28,000 个块共同提供 28,000 个可编号的位置。** 实际可分配数量还要扣除保留块。

还有一个边界。另一份模型的 EngineCore 0 有独立的 BlockPool。它也可以分配 5 号块，里面完全可能是另一个用户的内容。块编号只有放回所属的副本里才有意义。

## 如果把机器拆成两台呢？

保留这 4 个副本，把 GPU 0～3 放到节点 0，另外四张卡放到节点 1。每台机器本地的 GPU 都从 0 开始编号。

| 节点 | 全局 DP Rank | 本机 GPU | 内部负载均衡下的前端 |
|---|---|---|---|
| 节点 0 | 0、1 | 0～1、2～3 | 提供 HTTP 入口 |
| 节点 1 | 2、3 | 0～1、2～3 | 用 `--headless` 启动 |

节点 1 [自行启动本机的 EngineCore](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/entrypoints/cli/serve.py#L234-L261)，向节点 0 的握手地址发出 [HELLO](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L1593-L1619)，取得运行期间的通信地址。这里的 headless 只省掉了本机 HTTP 入口，Scheduler 和 Worker 都在。

若 A 仍分给 Rank 2，请求和返回的 token 经过网络，两张卡的 TP 通信仍在节点 1 内部，A 的 KV 也一直留在那里。对照[以前写的 PD 分离](/posts/vllm-pd-overview/)，两者的区别就很清楚了。DP 在请求入口选副本，PD 分离还要在同一条请求的 Prefill 和 Decode 之间交接 KV。

**留下一个问题。** 上面说空闲的副本可以休息。换成专家分布在不同副本上的 MoE 模型，A 恰好需要另一张卡上的专家，那个副本还能一直休息吗？

下一篇 · [没有用户请求的 GPU，为什么还在跑？](/posts/vllm-dp-wave/)
