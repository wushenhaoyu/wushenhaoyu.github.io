+++
title = '深入理解 vLLM 的 PD 分离架构'
date = '2026-12-24T08:02:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', 'PD 分离', 'KV Cache', 'NIXL']
description = '从 Proxy 派发到首 token 返回，跟着一条请求看两套 Scheduler 怎样交接 KV、安排计算和释放资源。'
+++

在 vLLM 的 PD 分离示例里，Proxy 把同一段 prompt 发了两遍。P 已经做完了 Prefill，D 又收到完整的 2048 个 token。它会再算一遍吗？

看懂这条请求，先分清两件事。**Proxy 负责把请求交给谁，Scheduler 决定这次究竟要算哪些位置。** 把它们连起来的，是两端对同一段上下文的 KV 交接。

## 1. Prefill 和 Decode 为什么要分开？

想象你正在看一条回答逐字输出，这时另一位用户提交了一篇长文。

你的请求处于 Decode，每轮只需要算一个新位置。长文刚进入 Prefill，一次可以安排很多输入位置。即使使用 chunked prefill，两者也可能进入同一批次。只要这一轮执行时间变长，你就会发现相邻两个字之间停顿了一下。看压测报告时，这种停顿体现在 ITL 上。

PD 分离把这两类工作交给不同的 GPU。代价也很具体，读完长文的那张卡，得把算好的上下文交给负责生成的那张卡。

下面固定看 vLLM `8c17e469` 的 [NIXL Pull 测试 Proxy](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L213-L244)。P、D 各一张卡，各自运行一套完整的 Qwen3-8B，使用普通全注意力、BF16 KV，关闭投机解码。两边各有自己的 Scheduler 和 KV Cache 池。这里也可以和 PP 区分开，PP 的两个 stage 各跑一部分模型层，本文的 P 和 D 都能跑完整模型。

## 2. 把请求和 KV 分两条路看

```mermaid
sequenceDiagram
    participant U as 用户
    participant G as Proxy
    participant P as P 实例
    participant D as D 实例
    U->>G: prompt，生成 128 个 token
    G->>P: 原 prompt，最多生成 1 个
    P->>P: Prefill，保留 KV
    P-->>G: 交接参数和采样结果
    G->>D: 原请求加交接参数
    D->>P: 发起 NIXL READ
    P-->>D: KV 数据
    D-->>G: 流式输出
    G-->>U: 返回回答
```

先沿着 Proxy 看三处代码。

1. [发给 P](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L153-L180) 时，Proxy 把这份请求的 `max_tokens` 设为 1。它只想让 P 完成预填充，尽快交接。
2. [收到 P 的回复](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L226-L234) 后，Proxy 取出 `kv_transfer_params`。里面有 P 的引擎 ID、握手地址、请求 ID 和远端 Block ID 列表。P 采样出来的那个 token 没有追加到 prompt。
3. [发给 D](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L236-L244) 时，Proxy 保留用户原来的生成要求。用户最终看到的是 D 的输出流。

现在再看图中间的两根箭头。D 凭交接参数找到 P，直接拉取需要的 KV。把 Proxy 的 HTTP 响应打印出来，你能看到一串块号，却看不到几百 MiB 的 KV 张量。

## 3. KV Connector 怎么接入两套引擎？

P、D 都保留了 vLLM 原来的分工。Scheduler 管块的分配和请求进度，Worker 拿着实际的 KV 张量。因而同一端的 Connector 也有两个角色。

| 角色 | 在 P 上负责什么 | 在 D 上负责什么 |
|---|---|---|
| Scheduler 侧 | 留住待交接的块，返回块号 | 算出缺多少 KV，分配接收块 |
| Worker 侧 | 提供已注册的 KV，收取读完通知 | 发起读取，报告完成状态 |

两者沿用原本的调度和回传路径。传输计划跟着 `SchedulerOutput` 下发，完成状态跟着 `ModelRunnerOutput` 返回。跨实例的数据搬运由 Worker 侧的 NIXL 完成。

以请求 A 为例，两个实例的块大小均为 16 个 token。P 算完 2048 个输入位置，共占 128 个块。

因此 P 侧 [request_finished()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L254-L301) 同时交出两样东西。给本地 Scheduler 的是延迟释放标记，给 Proxy 的是包含 128 个块号的交接参数。P 的计算已经结束，A 仍持有这些块。

## 4. D 本轮计算 0 个 token，为什么还要分配 96 个块？

D 收到原始 prompt 后，发现前 512 个 token 是本地已缓存的系统提示词。从 [Scheduler.schedule() 的等待队列分支](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L1144-L1164) 开始。先查本地前缀，得到 512。然后把按块对齐的命中长度交给 [get_num_new_matched_tokens()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L37-L70)。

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

## 5. 等待中的请求，Worker 怎么知道要替它拉 KV？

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

在等待期间，A 的状态是 `WAITING_FOR_REMOTE_KVS`。其他已就绪的请求仍可执行。等传输完成，两端各自处理一条消息。

- P 收到 `finished_sending`，可以解除 A 对源块的占用。此时 D 可能连第一个输出 token 都没生成。
- D 收到 `finished_recving`，先登记完成。等 [Scheduler 再次检查等待队列](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3730-L3745)，A 才回到普通等待状态，争取本轮计算预算。

## 6. 首 token 到底由谁生成？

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

这也解释了开头那两个数字。**请求里带着多少个 token，和这轮 forward 要算多少个位置，是两件事。** 其他 Proxy 如果选择直接转发 P 的首 token，交接流程也会随之变化。

回头看这条请求，P 计算了 2048 个位置，D 本地复用 512 个、远端加载 1536 个，再重算末尾一个位置。**计算进度、KV 所在位置、用户收到的输出**，分别由不同的环节决定。

如果想继续追踪 96 个块如何从 P 的显存写到 D 的显存，可以看 [vLLM NixlConnector 的通信实现](/posts/vllm-nixl-connector/)。
