+++
title = '深入理解 vLLM 的 PD 分离架构'
date = '2026-12-24T08:02:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', 'PD 分离', 'KV Cache', 'NIXL']
description = '从 Proxy 派发到首 token 返回，跟着一条请求看两套 Scheduler 怎样交接 KV、安排计算和释放资源。'
+++

一条正在生成的回答，可能因为同一批里塞进了另一个用户的长 prompt，突然停顿一下。长输入的 Prefill 一轮要处理很多位置，Decode 却只想尽快跑完这一轮，吐出下一个 token。PD 分离让两张卡分别承担这两种工作，代价是要把上下文从一张卡交给另一张卡。

## 一条请求的全程

假设用户发来请求 A，输入 2048 个 token，最多生成 128 个。P 负责 Prefill，D 负责 Decode。**沿着请求看，Proxy 先找 P，再找 D。沿着数据看，KV 从 P 直接到 D。** 两条路径在 D 的第一次模型计算前汇合。

```mermaid
sequenceDiagram
    participant U as 用户
    participant G as Proxy
    participant P as P 实例
    participant D as D 实例
    U->>G: A，输入 2048，最多输出 128
    G->>P: ① 原 prompt，最多输出 1
    P->>P: ② Prefill，保留 128 块 KV
    P-->>G: 返回交接参数
    G->>D: ③ 原请求和交接参数
    D->>D: 命中 32 块，分配 96 块
    D->>P: ④ 请求读取缺少的部分
    P-->>D: 96 块 KV
    P->>P: 收齐读完通知后释放源块
    D->>D: ⑤ 重算末尾位置，采样
    D-->>G: 首 token 和后续输出
    G-->>U: 流式返回
```

本文跟踪 vLLM `8c17e469` 的 [NIXL Pull 测试 Proxy](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L213-L244)。P、D 各一张卡，各自运行一套完整的 Qwen3-8B，使用普通全注意力、BF16 KV，关闭投机解码。两边各有自己的 Scheduler 和 KV Cache 池。每块容纳 16 个 token。下文的首 token 交接方式取决于这份 Proxy 的实现。

## 1. Proxy 把请求交给 P

Proxy 收到 A 后，保留用户原来的生成要求，另外准备一份给 P 的请求。[发给 P](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L153-L180) 时，Proxy 把这份请求的 `max_tokens` 设为 1。它只想让 P 完成预填充，尽快交接。

这个设置容易让人误以为用户会直接收到 P 生成的第一个 token。先看 P 返回时，Proxy 究竟从响应里取走了什么。

## 2. P 完成 Prefill，交出块号

P 的 Scheduler 为 A 分配 2048 ÷ 16 = 128 个块。Worker 跑完模型的所有层，每层 Attention 都把 K、V 写进本地 KV Cache。P 采样一个 token 后达到本次输出上限，计算结束。

此时若按普通请求释放这 128 个块，D 来读时它们可能已经分给了别的请求。于是 P 侧的 [request_finished()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L254-L301) 同时交出两样东西。给本地 Scheduler 的是延迟释放标记，给 Proxy 的是包含 128 个块号的交接参数。P 的计算已经结束，A 仍持有这些块。

[收到 P 的回复](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L226-L234) 后，Proxy 取出 `kv_transfer_params`。里面有 P 的引擎 ID、握手地址、请求 ID 和远端 Block ID 列表。P 采样出来的那个 token 没有追加到 prompt。[发给 D](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L236-L244) 时，Proxy 保留用户原来的生成要求。

此时，**D 有了完整的 prompt 和一份远端块号列表，KV 本身还留在 P 的显存里。**

## 3. D 查前缀，为缺少的部分留位置

D 把 A 放入自己的等待队列。假设输入开头的 512 个 token 是一段重复使用的系统提示词，D 已经缓存了它。

从 [Scheduler.schedule() 的等待队列分支](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L1144-L1164) 开始，先查本地前缀，得到 512。然后把按块对齐的命中长度交给 [get_num_new_matched_tokens()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L37-L70)。

在这条普通全注意力路径中，Connector 根据 prompt 长度确定可从 P 复用的范围，再扣除 D 已有的前缀。这里用不到一次新的远端哈希查询。

| 输入位置 | D 的处理 | 块数 |
|---|---|---:|
| 0～511 | 复用本地已有的块 | 32 |
| 512～2047 | 从 P 读取，先准备写入位置 | 96 |

返回的 `(1536, True)` 表示有 1536 个 token 可以异步加载。于是 [本轮 num_new_tokens 设为 0](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L1325-L1328)。这个 0 说的是计算量，存储空间还得照常准备。

[allocate_slots()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/kv_cache_manager.py#L601-L625) 把两部分都交给 Coordinator。跟进 [单类型 Manager](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/single_type_kv_cache_manager.py#L475-L485)，最后做的减法很直观。

```python
num_new_blocks = max(0, num_computed_blocks - len(req_blocks))
allocated_blocks = self.block_pool.get_new_blocks(num_new_blocks)
req_blocks.extend(allocated_blocks)
```

请求总共需要 128 块，前 32 块已经接入，所以从池里取 96 块。现在 D 的块表已经有 128 项，但后 96 项里的 KV 还不能读。

## 4. D 发起传输，两个调度器分别收尾

此时 A 在 D 上暂时没有模型计算任务，依然可以有传输任务。两种任务都能装进同一份 `SchedulerOutput`。这里就能看清 KV Connector 两个角色的分工。

| 角色 | 在 P 上负责什么 | 在 D 上负责什么 |
|---|---|---|
| Scheduler 侧 | 留住待交接的块，返回块号 | 算出缺多少 KV，分配接收块 |
| Worker 侧 | 提供已注册的 KV，收取读完通知 | 发起读取，报告完成状态 |

[Scheduler](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L1520-L1540) 调用 `update_state_after_alloc()` 时，传的是 `get_blocks(request_id)`，也就是 A 的全部 128 块。若前一步仍在执行，这次登记可以推迟。

[调度侧 Connector](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L149-L183) 从中挑出尚未登记缓存哈希的块。在这个例子里正好是新分配的 96 块。随后把 A 记进 `_reqs_need_recv`。

沿着 [build_connector_meta()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L500-L523) 看，Worker 能拿到 A，靠的是下面这条路径。

```text
Scheduler 侧的 _reqs_need_recv[A]
    ↓
SchedulerOutput.kv_connector_metadata
    ↓
Worker 侧的 metadata.reqs_to_recv[A]
    ↓
start_load_kv() → _read_blocks_for_req()
```

哪怕 A 还没进 `scheduled_new_reqs`，传输任务也能送到 Worker。

D 的 Worker 按这份计划从 P 拉取后 96 块。在等待期间，A 的状态是 `WAITING_FOR_REMOTE_KVS`。其他已就绪的请求仍可执行。传输完成后，两端的 Worker 分别通过本地的 `ModelRunnerOutput` 把结果交回自己的 Scheduler。

- P 收到 `finished_sending`，可以解除 A 对源块的占用。此时 D 可能连第一个输出 token 都没生成。
- D 收到 `finished_recving`，先登记完成。等 [Scheduler 再次检查等待队列](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3730-L3745)，A 才回到普通等待状态，争取本轮计算预算。

两边的收尾可以独立推进。只要 D 已经拿到本地副本，后续生成就不再依赖 P 保留这批块。

## 5. D 生成首 token，Proxy 转发输出

等所有 KV 就绪，D 还差一样东西。回想模型最后一层的输出，采样需要经过这条路径。

```text
最后一个输入位置的 hidden state
    → LM Head
    → 词表 logits
    → 采样第一个输出 token
```

KV Cache 留下了每层 Attention 要用的 K 和 V。只拿到它们，D 手上仍然没有最后一个位置经过整个模型后的 hidden state。测试 Proxy 也没有把 P 的采样结果当作第一个输出。

所以 [D 的 Scheduler](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3715-L3725) 在完整命中时会做这个调整。

```python
request.num_computed_tokens = request.num_tokens - 1
```

从 2048 回到 2047。下一轮，D 用原 prompt 的最后一个 token 作为输入，读取前 2047 个位置的历史 KV，重新算出最后一行，得到 logits。后续就进入普通的自回归生成。

D 把生成的 token 逐步送回 Proxy，Proxy 沿着用户最初建立的连接转发。直到遇到停止条件或达到用户的输出上限，D 才结束请求并释放它持有的块。

## 回看请求 A

| 时刻 | P 的进度 | D 的进度 | 用户看到什么 |
|---|---|---|---|
| P 回复 Proxy | 计算结束，保留 128 块 | 刚拿到交接参数 | 仍在等待 |
| D 开始读取 | 保留源块 | 已有 32 块，另 96 块待写入 | 仍在等待 |
| D 读取完成 | 收齐通知后可释放 | KV 齐全，等待调度末尾位置 | 仍在等待 |
| D 完成首次计算 | 已不在生成路径上 | 采样并继续 Decode | 开始收到回答 |

所以看到 Proxy 发了两次完整 prompt 时，别把两次请求的长度直接加成计算量。这个例子中，P 跑了 2048 个输入位置，D 凭已有和接收的 KV，只需重算最后一个输入位置就能开始采样。

想沿着图中的第 ④ 步继续追踪，可以看 [NixlConnector 如何把 96 个块写入 D 的显存](/posts/vllm-nixl-connector/)。
