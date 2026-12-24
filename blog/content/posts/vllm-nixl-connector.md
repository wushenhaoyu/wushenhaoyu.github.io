+++
title = '深入理解 vLLM NixlConnector 的通信实现'
date = '2026-12-24T08:01:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', 'PD 分离', 'KV Cache', 'NIXL']
description = '从显存注册、ZMQ 握手到异步 READ，看看两个独立 KV 池如何完成按块传输。'
+++

P 的 Block 105 要写到 D 的 Block 203。这两个数字由各自的 Scheduler 分配，彼此没有任何约定。D 怎么知道去哪里读、写到哪里，P 又怎么知道这块显存可以复用了？

这里看 vLLM `8c17e469` 的 NIXL Pull 路径。P、D 各一张 GPU，模型为 Qwen3-8B，直接传输 GPU 上的 KV。可以把整个实现按信息的有效期分成三层。

| 什么时候准备 | 准备什么 | 可以用多久 |
|---|---|---|
| Worker 初始化 | 本地显存注册、描述符 | 当前内存注册有效期间 |
| 首次连接某个 P | 远端 Agent 和描述符 | 对端注册信息仍有效期间 |
| 每次读取 | 本次源块、目标块与任务句柄 | 这一次传输 |

这也解释了为什么你在 P 的 [save_kv_layer()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py#L327-L335) 里只看到 `pass`。Attention 已经把 KV 写进本地显存，稍后由 D 主动 READ。

## 1. 同一块显存，为什么处理两次？

ModelRunner 初始化 KV Cache 后会得到一份字典。按层名查进去，每层都有一个 Tensor。好几层的 Tensor 可能只是同一块底层 Storage 上的不同视图。

在 [Worker 注册 KV Cache](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L1794-L1816) 时对比这两个地址，最容易理解后面的代码。

```python
cache.untyped_storage().data_ptr()  # 底层分配的起点
cache.data_ptr()                    # 当前视图第一个元素的地址
```

假设两层的数据在一块显存中前后排列。第一层和第二层的起点不同，底层分配的起点相同。

```text
Storage 起点
↓
[ Layer 0 的全部块 ][ Layer 1 的全部块 ]
↑                   ↑
Layer 0 起点         Layer 1 起点
```

[注册显存](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2045-L2071) 时，同一段 GPU Storage 登记一次就够了。接下来要让 NIXL 按块读写，两层各自的起点又都得保留。这就是 [register_local_xfer_handler()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2425-L2444) 要准备的传输描述符。

用 CUDA 指针偏移来想，某个区域内的一块数据可以这样定位。

```text
起始地址 = 区域基地址 + block_id × block_stride
读取长度 = block_len
```

步长管「下一块从哪开始」，长度管「这一块读多少」。如果中间有对齐填充，两个值就可能不同。规则排列的很多块可以用一条带步长的描述来表示。[prep_xfer_dlist()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2507-L2511) 返回的句柄让后续请求复用这份描述。

到这里，P 和 D 各自都能描述自己的池。还没人知道对方的布局。

## 2. 为什么 P 的 Worker 有显存，回复握手的却是 Scheduler 侧？

因为 P 启动时已经把回答握手所需的资料收集好了。

```mermaid
sequenceDiagram
    participant W as P Worker
    participant C as P EngineCore
    participant S as P 调度侧 Connector
    participant D as D Worker
    W->>W: 注册本地 KV，准备元数据
    C->>W: 通过 Executor 索取元数据
    W-->>C: 按 rank 标识的握手信息
    C->>S: 汇总后交给 Connector
    S->>S: 启动 ZMQ 监听线程
    D->>S: 查询 PP 0、TP 0
    S-->>D: 返回该 Worker 的握手信息
```

顺着这份数据走，只需要记三个位置。

- [P Worker](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2072-L2110) 创建 `NixlAgentMetadata`。其中一部分供 NIXL 识别远端 Agent，另一部分描述 KV 区域的地址、块数、长度和步长。Worker 把它编码成字节，加上兼容性校验信息，装进 `NixlHandshakePayload`。
- [EngineCore](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L972-L992) 通过 Executor 的 [collective_rpc](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/executor/abstract.py#L290-L293) 向各 Worker 收集结果，按 `(pp_rank, tp_rank)` 合成字典。单卡时只有一项 `(0, 0)`。
- [P 调度侧 Connector](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L306-L393) 保存编码后的字典，启动 ZMQ ROUTER 监听线程。D 来问某个 rank 时，直接查表回复。整个过程都不用搬动 KV 张量。

## 3. 第一次读和第二次读差在哪里？

假设请求 A 已经由 Proxy 转发给 D。D Worker 准备拉取 KV，走到 [这段判断](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L177-L186)。

```python
if engine_id not in self._remote_agents:
    self._background_nixl_handshake(req_id, engine_id, meta)
    return
```

第一次遇到 P，D 把握手交给后台线程，当前这次读取先返回。线程用 Proxy 转来的地址，通过 [ZMQ REQ](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L1304-L1343) 查询 P 的握手信息。D 校验配置和引擎 ID，再用返回的数据做两件事。

1. [注册远端 Agent](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2698-L2704)，让本地 NIXL 能和 P 通信。
2. [构建远端描述符](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2794-L2806)，让 D 能指定 P 的哪些区域要读。

握手成功后，[回调](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L1639-L1653) 把 A 放进 `_ready_requests`。这里的 ready 只表示**可以发起 READ**。KV 还在 P 上。

下个请求再访问同一个 P，只要注册信息仍有效，就可以复用这些准备工作。心跳也可能把首次握手提前。

| 数据 | 回答的问题 | 什么时候用 |
|---|---|---|
| `NixlAgentMetadata` | 这个 Worker 的显存怎样访问？ | 建立或更新连接 |
| `kv_transfer_params` | 这个请求来自哪个 P，块号有哪些？ | Proxy 交接请求 |
| `NixlConnectorMetadata` | 本轮有哪些请求要接收 KV，写进哪些块？ | Scheduler 向 Worker 下发任务 |

## 4. 两个池的块号完全不同，怎么配对？

以一个 2048 token 的请求为例。每块 16 个 token，逻辑块和 kernel 块一一对应。D 已经命中前 512 个 token，接下来只缺 1536 个。D 手里有 96 个目标块，P 给了完整的 128 个源块。[普通全注意力分支](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L4140-L4149) 里最值得记住的是这一行。

```python
prefill_block_ids[i] = prefill_group[-num_decode_blocks:]
```

取 P 列表的最后 96 项。因为本地命中的是连续前缀，跳过前 32 项，两边剩下的第一个块都对应 token 512～527。

| 输入位置 | P 的物理块号（示例） | D 的物理块号（示例） | 动作 |
|---|---:|---:|---|
| 496～511 | 92 | 87 | 本地已有 |
| 512～527 | 105 | 203 | 105 → 203 |
| 528～543 | 64 | 109 | 64 → 109 |

这里如果把两列物理块号各自排序，就会把 KV 搬错。**决定配对的是块在请求中的位置。**

随后 Worker 把块号展开到各个 KV 区域的描述符索引，[创建并提交 READ](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L643-L693)。提交时本地目标已经指定好了，所以 D 无须再调用一次 `recv()` 把张量拷进块表。

在 [提交传输的地方](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L679-L692)，可以同时看到三种句柄。

```python
handle = self.nixl_wrapper.make_prepped_xfer(
    "READ",
    local_xfer_side_handle, local_block_descs_ids,
    remote_xfer_side_handle, remote_block_descs_ids,
    notif_msg=notif_id,
)
self.nixl_wrapper.transfer(handle)
self._recving_transfers[request_id].append(handle)
```

参数里的两个句柄分别引用 D 和 P 提前准备好的描述符列表。两组索引从中选出本次读写的位置。返回的 `handle` 只跟踪这次任务，所以 Worker 把它按请求 ID 保存起来。

注意 `start_load_kv()` 在 Worker 的执行路径上准备索引并提交任务。握手可以交给后台线程，数据传输也可以异步推进，但 CPU 构建和提交任务仍然要花时间。

## 5. 什么时候算读完？

```mermaid
sequenceDiagram
    participant P as P
    participant W as D Worker
    participant S as D Scheduler
    S->>W: A 的接收任务
    W->>P: 提交 READ，附完成通知
    W->>W: 保存句柄，可继续其他工作
    P-->>W: 写入 D 的目标块
    W-->>P: NIXL 完成通知
    W->>S: finished_recving 包含 A
    S->>S: 后续调度恢复 A
    P->>P: 收齐通知后释放 A 的块
```

图中两端分别检查完成情况。P 释放块和 D 恢复调度之间没有固定的先后顺序。

- **D 看传输句柄。** [检查状态](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L3685-L3699) 时，`PROC` 留到后续再查。所有相关读取都成功完成后，Worker 上报 `finished_recving`。Scheduler [先登记完成](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3778-L3784)，[后续调度](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3721-L3745) 才让 A 回到等待队列，满足调度条件后继续计算。
- **P 看完成通知。** READ 提交时附带了 `notif_msg`。P 的 Worker [收齐预期消费者的通知](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L775-L826) 后上报 `finished_sending`，P 的 [Scheduler 释放块](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3789-L3792)。P 不需要等到 D 生成完 128 个输出 token。

下次调试时，如果 A 一直没出字，先分辨它停在哪一步。还在等握手、READ 已提交但没完成、接收已完成但尚未获准运行，这三个状态都可能表现为「没有输出」。

如果 D 一直没来读怎么办？P [保留源块时会设置期限](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L254-L273)，等待中的 D 可以通过心跳续期。若对端失联，P 还有[过期回收路径](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L3611-L3641)，避免请求长期占用块池。

相关笔记：[vLLM 的 PD 分离架构与请求生命周期](/posts/vllm-pd-overview/)。
