+++
title = '深入理解 vLLM NixlConnector 的通信实现'
date = '2026-12-24T08:01:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', 'PD 分离', 'KV Cache', 'NIXL']
description = '从显存注册、ZMQ 握手到异步 READ，看看两个独立 KV 池如何完成按块传输。'
+++

在 [PD 分离的请求流程](/posts/vllm-pd-overview/) 中，P 和 D 之间只有一根标着「96 块 KV」的箭头。把这根箭头放大，跟踪其中第一块，就能看到 NixlConnector 从初始化到释放资源的整个过程。

## 从 P 的 105 号块到 D 的 203 号块

请求 A 有 2048 个 token，每块 16 个。D 已有前 512 个位置的 KV，缺少的第一段是 **token 512～527**。假设 P 把这段存在 105 号块，D 刚好给它分到 203 号块。下面沿用 vLLM `8c17e469` 的 NIXL Pull 路径，P、D 各一张 GPU，Qwen3-8B，直接传输 GPU 上的 KV。

```mermaid
flowchart TD
    A["① P、D 初始化各自的 KV 池，注册显存"] --> B["② P 写入 105 号块，交出块号并保留数据"]
    B --> C["③ D 分配 203 号块，下发接收计划"]
    C --> H{"④ D 已有 P 的有效连接？"}
    H -->|首次连接| J["ZMQ 握手，准备远端描述符"]
    J --> R["⑤ D 发起 READ，105 → 203"]
    H -->|复用| R
    R --> F["⑥ 数据写入 D 的显存"]
    F --> P["P 收齐通知，释放源块"]
    F --> D["D 确认完成，恢复调度"]
```

## 1. 初始化显存池，准备本地描述符

请求 A 还没来，P 和 D 的 Worker 已经各自分配了 KV Cache。105 和 203 这两个编号此时只是池里的可用位置。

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

为了让别的实例稍后也能找到这块显存，P 在启动时还会把访问所需的信息交给调度侧。这里有三个步骤。

- [P Worker](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2072-L2110) 创建 `NixlAgentMetadata`。其中一部分供 NIXL 识别远端 Agent，另一部分描述 KV 区域的地址、块数、长度和步长。Worker 把它编码成字节，加上兼容性校验信息，装进 `NixlHandshakePayload`。
- [EngineCore](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L972-L992) 通过 Executor 的 [collective_rpc](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/executor/abstract.py#L290-L293) 向各 Worker 收集结果，按 `(pp_rank, tp_rank)` 合成字典。单卡时只有一项 `(0, 0)`。
- [P 调度侧 Connector](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L306-L393) 保存编码后的字典，启动 ZMQ ROUTER 监听线程。D 来问某个 rank 时，直接查表回复。整个过程都不用搬动 KV 张量。

## 2. P 把 KV 写入 105 号块，保留给 D

请求 A 到达后，P 的块表把第 33 个逻辑块映射到物理块 105。各层 Attention 根据这个映射写入 token 512～527 的 K 和 V。因此在 P 的 [save_kv_layer()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py#L327-L335) 里只看到 `pass`。稍后由 D 主动读取这份数据。

P 计算结束时，[request_finished()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L254-L301) 要求延迟释放，并把完整的 128 个块号放进 `kv_transfer_params`。Proxy 将这些参数随原 prompt 转给 D。此时 D 知道第 33 项是 105，却还没决定写到哪里。

## 3. D 为接收分配 203 号块

D 的 Scheduler 查到前 32 块可以复用，便从本地池分配剩下的 96 块。第一块恰好是 203。[update_state_after_alloc()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L149-L183) 登记这些接收位置，[build_connector_meta()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L500-L523) 把计划放进本轮的 `SchedulerOutput`。

D Worker 在 [start_load_kv()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L49-L86) 里遍历 `metadata.reqs_to_recv`。轮到 A 时，Worker 已经有源块和目标块两份列表。接下来它还需要 P 的通信信息，才能把 105 解释成远端可读的地址。

## 4. 首次连接时，D 向 P 查询显存布局

D Worker 准备拉取 KV，走到 [这段判断](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L177-L186)。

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

握手回调结束后，[start_load_kv() 消费就绪队列](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L84-L86)，再次调用 `_read_blocks_for_req()`。这次已经有了远端描述符，可以接着上次停下的地方走。

## 5. 按 token 位置配对，提交异步 READ

两边的逻辑块与 kernel 块在本例中一一对应。D 手里有 96 个目标块，P 给了完整的 128 个源块。[普通全注意力分支](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L4140-L4149) 里最值得记住的是这一行。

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

随后 Worker 把块号展开到各个 KV 区域的描述符索引，[创建并提交 READ](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L643-L693)。提交时本地目标已经指定好了，所以 D 无须再调用一次 `recv()` 接收张量。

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

## 6. 传输完成，P 和 D 各自收尾

一旦 NIXL 写完本次 READ 覆盖的全部区域，D 的 203 号块就有了 512～527 这些位置的 KV。两端分别检查完成情况，P 释放块和 D 恢复调度之间没有固定的先后顺序。

- **D 看传输句柄。** [检查状态](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L3685-L3699) 时，`PROC` 留到后续再查。所有相关读取都成功完成后，Worker 上报 `finished_recving`。Scheduler [先登记完成](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3778-L3784)，[后续调度](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3721-L3745) 才让 A 回到等待队列，满足调度条件后继续计算。
- **P 看完成通知。** READ 提交时附带了 `notif_msg`。P 的 Worker [收齐预期消费者的通知](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L775-L826) 后上报 `finished_sending`，P 的 [Scheduler 释放块](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3789-L3792)。P 不需要等到 D 生成完 128 个输出 token。

如果 D 一直没来读怎么办？P [保留源块时会设置期限](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L254-L273)，等待中的 D 可以通过心跳续期。若对端失联，P 还有[过期回收路径](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L3611-L3641)，避免请求长期占用块池。

## 回到 105 → 203，沿着请求 ID 查进度

| 在 D 端看到 A 的位置 | 已经完成了什么 | 下一步看哪里 |
|---|---|---|
| `_reqs_need_recv` | Scheduler 留好了 203 号块 | 传输计划有没有送到 Worker |
| `_ready_requests` | 首次握手成功 | Worker 何时重新尝试 READ |
| `_recving_transfers` | 已记录传输任务句柄 | 查询句柄是否全部完成 |
| `finished_recving` | 正常路径下读取已完成 | Scheduler 何时重新调度 A |

整个过程里，105 和 203 始终是两个独立的物理块号。把它们联系起来的是同一段 token 的位置。读完后，P 可以把 105 分给别的请求，D 则继续拿着 203 做后续 Decode。
