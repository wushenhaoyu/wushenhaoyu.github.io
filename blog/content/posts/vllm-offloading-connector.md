+++
title = 'vLLM OffloadingConnector：显存里的 KV 被淘汰后，怎么从 CPU 找回来？'
date = '2026-12-25T09:40:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', 'KV Cache', 'Offloading']
description = '两个请求共用 320 个前缀 token，GPU 只剩 128 个。沿着其中一个 Chunk，看看 vLLM 怎么把其余 192 个找回来。'
+++

同一份长文，先让模型写摘要，过一会儿再让它回答问题。两次输入的开头完全相同，但中间来了很多别的请求。等第二个问题排上队，长文的 KV 已经有一部分从显存里被淘汰了。这段还得再算一次吗？

**如果第一次计算时就把这段 KV 复制到了 CPU 内存，第二次便有机会把它读回来。** 这就是 vLLM 的 `OffloadingConnector` 在 CPU 缓存场景里做的事。GPU 和 CPU 可以同时保留一份 KV，等 GPU 上的块被复用，CPU 上的副本仍可能有效。

## 把一段 KV 从头跟到尾

先只盯住文中的位置 128～191。假设 GPU 每块容纳 16 个 token，CPU 把连续四块当一份保存，这一份就叫 Chunk。

```text
请求 A 第一次算出它     GPU 块 [41, 7, 93, 26]
                             ↓ 保存
A 结束后还能找到它      CPU 槽位 15  ← 前缀哈希查到这里
                             ↓ 读回
请求 B 再次用到它       GPU 块 [5, 38, 12, 67]
```

两次 GPU 块号全变了。能复用，是因为这段内容以及它前面的上下文一致。**哈希索引回答“有没有”，CPU 槽位回答“存在哪”，新分配的 GPU 块回答“搬到哪”。** Attention 最后仍从 GPU 读。下面看这段为什么恰好是 B 第一个要搬的 Chunk。

## 先看两个请求怎么共用一段 KV

假设单卡跑 Qwen3-8B，请求 A 和 B 各有 512 个输入 token，前 320 个相同。A 算完时，共享前缀已经成功存入 CPU。等 B 到来，GPU 只能连续命中前 128 个。

| B 的输入位置 | 长度 | 这段 KV 怎么来 |
|---|---:|---|
| 0～127 | 128 | 直接复用 GPU 上的块 |
| 128～319 | 192 | 从 CPU 读回新分配的 GPU 块 |
| 320～511 | 192 | 从这里开始两次输入不同，重新做 Prefill |

这样，B 只需新算最后 192 个位置。计算这些位置的 Attention 时，前 320 个位置的 KV 都已在 GPU 上。

```mermaid
%%{init: {"sequence":{"mirrorActors":false,"actorMargin":35,"width":110,"height":40,"messageMargin":20,"noteMargin":6}}}%%
sequenceDiagram
    participant S as Scheduler
    participant W as Worker
    participant C as CPU 缓存池
    S->>W: 下发 A 的计算和保存计划
    W->>W: 算出 KV，写入显存
    W->>C: 后续调度轮次提交保存
    W-->>S: 写入成功，CPU 副本可读
    Note over S,C: B 到来，GPU 只能连续命中前 128 个位置
    S->>S: 查 CPU，再命中 192 个位置
    S->>W: 指定目标块，下发加载计划
    C->>W: 读回这 192 个位置的 KV
    W-->>S: B 的异步加载完成
    S->>W: 再次调度 B，计算剩余部分
```

看这张图时，注意谁在查、谁在搬。[OffloadingConnector 初始化时按角色分工](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py#L82-L104)。Scheduler 侧维护索引、分配位置，每轮把保存和加载任务打包进 [Connector Metadata](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py#L1400-L1412)。Worker 侧拿到计划，才去读写真正的 KV 张量。

下面沿用 vLLM `8c17e469` 的单组 Full Attention，采用 LRU、`ON_COMPUTE` 保存策略和异步加载。数字用于说明流程，块号均为举例。

## A 怎么把 KV 存到 CPU？

### 四个 GPU Block 对应一个 CPU Chunk

假设 GPU 每个 Block 放 16 个 token。如果 CPU 也按这个粒度管理，缓存 512 个位置就要维护 32 条记录。把逻辑上相邻的 4 个 Block 合成一个 **Chunk**，只需 8 条记录。代价是按完整 Chunk 复用时，命中边界也变粗了。

这里特意把 [`blocks_per_chunk` 设为 4](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py#L107-L143)，默认值为 1。这个参数只改变卸载缓存的管理粒度，GPU 仍按 16 个 token 分配 Block。

我们只跟踪 B 需要从 CPU 读回的第一段，也就是 **位置 128～191**。从 0 开始编号，这段对应 Chunk 2。

| 位置 | 请求内的逻辑 Block | A 使用的 GPU 物理块号 |
|---|---:|---:|
| 128～143 | 8 | 41 |
| 144～159 | 9 | 7 |
| 160～175 | 10 | 93 |
| 176～191 | 11 | 26 |

这四块在请求里相邻，显存里的物理块号可以很分散。假设 CPU 给它们分配了 **15 号槽位**。等 B 来时，它怎么知道该找 15 号？

### 用前缀找到槽位

假设每 16 个 token 计算一次 Hash。请求已经有一条[链式哈希](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/kv_cache_utils.py#L697-L727)，每个 Block 的 Hash 都由前一个 Hash、当前 token 和附加信息共同决定。因此，逻辑块 11 的 Hash `H11` 标识了从开头到位置 191 的整段前缀。

Connector [取每个 Chunk 末尾的 Hash](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/offloading/state.py#L323-L335)，再拼上 KV Cache Group ID，得到 `OffloadKey`。本例只有一组，索引可以简写成下面这样。

```text
请求中的 Chunk 2  →  (H11, group 0)  →  CPU 槽位 15
```

这里有个容易忽略的细节。假如 B 只在位置 10 改了一个 token，即使位置 128～191 的文字完全一样，`H11` 也会跟着变。这一段的 KV 依赖之前的上下文，不能单看这 64 个 token 是否相同。

### 什么时候真正写入？

1. **调度时先留位置。** [保存策略](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/offloading/store_triggers/on_compute.py#L123-L158)根据本轮预计完成的进度挑选完整 Chunk。[CPU 管理器分配槽位并登记索引](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/kv_offload/cpu/manager.py#L369-L382)。此时 15 号槽位还不能读。
2. **Worker 算完再搬。** 模型先把 KV 写进 GPU 的 41、7、93、26 号块。Worker 在本轮结束时暂存保存任务，通常到[下一轮开始时才提交拷贝](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py#L256-L264)，让本轮采样相关的传输先走。
3. **写完才允许复用。** Worker 上报任务完成，Scheduler 侧调用 [`complete_store()`](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/kv_offload/cpu/manager.py#L389-L415)。成功后，15 号槽位的 `ref_cnt` 从 `-1` 变成 `0`，后续请求就能读取它。

这也解释了为什么查字典时还要检查 `is_ready`。如果 B 恰好在第二步到来，索引中已经有 15 号槽位，里面的数据却可能还没写完。

## B 怎么把 KV 读回来？

### 先查 GPU，再从缺口处查 CPU

[Scheduler.schedule()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L1144-L1164) 先查本地 GPU，随后把已命中的长度交给 `get_num_new_matched_tokens()`。这里的 **new** 很重要，调度器想知道的是 GPU 已有的 128 个位置之外，CPU 还能补多少。

每个 Chunk 覆盖 64 个位置，所以 [CPU 查询从 Chunk 2 开始](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py#L608-L625)。B 根据自己的输入算出了同一个 `H11`，用它找到 15 号槽位。接下来按顺序查找，直到第一次未命中。

```text
Chunk 0、1    GPU 已经有了，跳过
Chunk 2       CPU 命中，槽位 15
Chunk 3       CPU 命中，槽位 32
Chunk 4       CPU 命中，槽位  8
Chunk 5       前缀已分叉，未命中，停止
```

[CPU 端的查询](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/kv_offload/cpu/manager.py#L211-L217)很短。默认 LRU 策略下，`self._policy.get(key)` 最终就是[查字典](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/kv_offload/cpu/policies/lru.py#L104-L111)。

```python
chunk = self._policy.get(key)
if chunk is None:
    return LookupResult.MISS
if not chunk.is_ready:
    return LookupResult.HIT_PENDING
return LookupResult.HIT
```

本例连续命中 3 个可读的 Chunk，返回 `(192, True)`。前者是额外命中的 token 数，后者表示异步加载。**截至这里，192 个位置的 KV 还在 CPU 上。**

### 新的 GPU 块号从哪里来？

Scheduler 通过 `allocate_slots()` 给 B 安排接收空间。随后 [`update_state_after_alloc()`](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py#L1174-L1196) 拿到 B 的 GPU 块号，调用 [`prepare_load()`](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/kv_offload/cpu/manager.py#L225-L253) 确定 CPU 源槽位，并在读取期间保护这些槽位不被淘汰。

只看刚才跟踪的 Chunk 2，把两次传输连起来就很直观了。

```text
A 的 GPU 块       CPU 槽位       B 的 GPU 块
[41, 7, 93, 26]  →   15   →  [5, 38, 12, 67]
```

B 不需要找回 A 当初用过的显存地址。只要把这四块 KV 按顺序写到 B 的 Block Table 指定的位置，Attention 就能像平常一样读取它们。

### 为什么命中了还要等？

异步加载时，B 先进入 [`WAITING_FOR_REMOTE_KVS`](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L1568-L1576)。虽然名字里有 `REMOTE`，这里等的就是本机 CPU 内存里的 KV。Worker 可以在搬运期间处理其他请求。

Worker [提交加载并检查完成情况](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py#L264-L343)，成功后通过 `finished_recving` 上报 B。Scheduler [先登记完成](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3774-L3785)，再在[后续调度](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3730-L3743)中让 B 回到等待队列。等它获得计算预算，就能从位置 320 继续 Prefill。

## 和 PD 分离里的 KV 传输有什么区别？

两者都要把 KV 写入目标 GPU 的显存块，Block Table 记录这些块的编号。区别在于**谁以后要用这份 KV**。

- **CPU Offloading** 让后来的请求 B 复用 A 留下的前缀。A 保存时还不知道 B 会不会来，所以需要按前缀建立索引，并决定内存紧张时淘汰谁。
- **[PD 分离](/posts/vllm-pd-overview/)** 让同一个请求从 Prefill 实例（P）交给 Decode 实例（D）。之前看的 [NIXL Pull](/posts/vllm-nixl-connector/) 由 D 根据远端块信息发起读取。

旧版 [P2pNcclConnector](https://docs.vllm.ai/en/v0.18.2/api/vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_connector/) 也做 PD 交接。P 在 `save_kv_layer()` 里取出当前层属于该请求的 KV，通过 NCCL 点对点发送。D 在 `start_load_kv()` 里按层接收，写入自己分配的块。这里用 **请求 ID 和层名** 就能匹配一次交接，而 CPU 缓存要让不同请求也能找到同一段前缀，这正是 `OffloadKey` 的用处。这个 NCCL 实现[已从主仓库移除](https://github.com/vllm-project/vllm/pull/44854)。

回到开头的长文。B 原本要重新计算 384 个位置，现在改为读回 192 个、计算 192 个。**少算了多少可以直接数出来，首 token 能提前多久还得测。** 做对照实验时，固定 GPU 已命中的前缀长度，再比较开启和关闭 CPU Offloading 后的首 token 延迟，才能看出省下的计算时间够不够抵消加载和等待。
