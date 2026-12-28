+++
title = '深入理解 vLLM NixlConnector 的通信实现'
date = '2026-12-24T08:01:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', 'PD 分离', 'KV Cache', 'NIXL']
description = '从显存注册、ZMQ 握手到异步 READ，看看两个独立 KV 池如何完成按块传输。'
+++

**NixlConnector 是 vLLM 用来跨实例传输 KV Cache 的连接器。** 在 [PD 分离](/posts/vllm-pd-overview/) 中，Prefill 实例（P）已把输入的 K、V 写进自己的显存。Decode 实例（D）要继续生成，就得把缺少的那部分 KV 放进自己的块池。

本文看 **Pull 模式**。P 保留源块，D 先分配目标块，再主动发起读取。这样 D 能根据自己已有的前缀决定读多少，也能指定数据直接写到哪里。P 需要为此多等一段时间，直到读完通知到达才能安全复用源块。

## D 手里只有块号，怎么找到另一张卡上的 KV？

P 和 D 各自给显存编号。对同一段文本，P 的第 105 块可能对应 D 的第 203 块。要完成一次读取，得凑齐三类信息。

| 什么时候得到 | 得到什么 | 还缺什么 |
|---|---|---|
| 启动时注册本地缓存 | NIXL 能访问哪些显存区域，各块在其中的位置 | 还不知道对端的布局 |
| 首次与对端握手 | 对端 Agent 的连接信息、缓存布局等 | 还不知道当前请求要搬哪些块 |
| 本次请求分配完块 | 源块 105 和目标块 203 对应同一段 token | 可以按两端的描述符提交读取 |

这是按信息用途分的三类。实际第一次握手可以等到有了请求才发起。注册让库认识这片内存，描述符说明一次操作读写其中哪段，真正提交读取时才开始搬数据。

## 整体架构

先按职责把三个相近的名字分开。**NixlConnector** 理解 vLLM 的请求和块号，把一次 KV 交接翻译成读写任务。[NIXL](https://github.com/ai-dynamo/nixl) 是 NVIDIA 的推理数据传输库，提供内存注册、异步传输和完成通知等接口。[UCX](https://openucx.org/) 是本例中 NIXL 使用的通信后端，负责通过可用的通信通道搬运数据。

```mermaid
%%{init: {"flowchart":{"rankSpacing":32,"nodeSpacing":30,"padding":10}}}%%
flowchart TB
    subgraph VP["P 实例"]
        PS["调度侧 Connector"]
        PW["Worker 侧 Connector"]
        PA["NIXL Agent · P 的显存"]
        PS --- PW --- PA
    end
    subgraph VD["D 实例"]
        DS["调度侧 Connector"]
        DW["Worker 侧 Connector"]
        DA["NIXL Agent · D 的显存"]
        DS --- DW --- DA
    end
    PS -->|经 Proxy 交接块号| DS
    DW -.->|ZMQ 查询握手信息| PS
    PA ==>|UCX 搬运 KV| DA
```

图中横跨两个实例的三条线，传的东西各不相同。

| 路径 | 传递的内容 | D 得到什么 |
|---|---|---|
| P → Proxy → D | 请求的 `kv_transfer_params` | 去哪个 P，读哪些块 |
| D Worker ↔ P 监听线程 | 握手信息，包含 `NixlAgentMetadata` | 怎样访问 P 的显存 |
| P 显存 → D 显存 | 真正的 K、V 张量数据 | 本地 Attention 可以读取的 KV |

同一实例内部也有分工。调度侧决定哪些块给哪个请求，Worker 侧持有实际张量。两者之间的传输计划叫 `NixlConnectorMetadata`，随每轮调度下发。握手信息可以跨请求复用，一轮的传输计划则跟着本轮的请求变化。

## 一次 KV 传输的完整流程

假设两端各一张 GPU，运行 Qwen3-8B。两边每块都存 16 个 token。为方便跟踪，只看请求中 **token 512～527** 这一段。P 把它放在 105 号块，D 恰好给它分到 203 号块。

```mermaid
%%{init: {"sequence":{"mirrorActors":false,"actorMargin":35,"width":110,"height":40,"messageMargin":19,"boxMargin":5,"noteMargin":6,"diagramMarginY":6,"showSequenceNumbers":false}}}%%
sequenceDiagram
    participant P as P 实例
    participant D as D 调度器
    participant W as D Worker
    Note over P,W: ① 两端注册各自的显存，准备握手信息
    P->>P: ② 写入 105，保留源块
    P-->>D: 经 Proxy 返回源块列表
    D->>W: ③ 分配 203，下发接收计划
    opt ④ 首次连接或注册已变化
        W->>P: 查询远端 Worker
        P-->>W: 返回通信信息与显存布局
    end
    W->>P: ⑤ 发起异步 READ
    P-->>W: KV 从 105 写到 203
    par ⑥ 两端分别收尾
        W-->>P: NIXL 通知已读完
        P->>P: 收齐通知，归还源块
    and
        W-->>D: 报告本地读取完成
        D->>D: 重新调度请求
    end
```

只记住图里的三个时刻也够用。**第 ③ 步有了写入位置，第 ④ 步有了访问远端的能力，到第 ⑥ 步才有可以参与计算的 KV。** 同一个 P、D 再次交接时，只要注册仍有效，就能跳过握手。

## 对照源码看六个阶段

代码固定在 vLLM `8c17e469` 的 [NixlPullConnector](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py#L374-L412)。它按角色创建 `NixlPullConnectorScheduler` 或 `NixlPullConnectorWorker`。以下使用[默认 UCX 后端](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L744-L746)和 GPU 直传，普通全注意力，逻辑块与 kernel 块一一对应。

### ① 启动时注册显存，发布握手信息

ModelRunner 先分配 KV Cache。多层的 Tensor 可能是同一块底层 Storage 上的不同视图，所以在 [注册显存](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L1794-L1816) 时要区分两个地址。

```python
cache.untyped_storage().data_ptr()  # 底层分配的起点
cache.data_ptr()                    # 这一层视图的起点
```

同一段 Storage 只需向 NIXL [注册一次](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2045-L2071)。但要让它找到某一层的 105 号块，还得描述这个区域怎样分块。这是 [register_local_xfer_handler()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2425-L2444) 的工作。

```text
第 105 号块起点 = 该区域基地址 + 105 × block_stride
实际读取字节数  = block_len
```

步长决定下一块从哪开始，长度决定这一块读多少。存在对齐填充时两者可以不同。NIXL [预处理这份描述符列表](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2507-L2511)，返回可重复使用的本地句柄。

接下来，P 的 [Worker](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2072-L2110) 将 Agent 通信信息和显存布局编码成握手数据。[EngineCore](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L972-L992) 通过 Executor 向各 Worker 收集，按 `(pp_rank, tp_rank)` 汇总，交给 [调度侧 Connector 的 ZMQ 监听线程](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L306-L393)。这样 D 来查询时，监听线程查表就能回复。

### ② P 完成 Prefill，保留源块

请求 A 有 2048 个输入 token，占用 128 块。第 33 块覆盖从 512 开始的 16 个位置。P 把这段映射到物理块 105，各层 Attention 在前向计算时写入对应的 K 和 V。

这也解释了为什么 [save_kv_layer()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py#L327-L335) 里只有一个 `pass`。KV 已经在注册过的显存中，P 无须再逐层拷贝一份。计算结束后，[request_finished()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L254-L301) 让调度器保留这些块，并把 128 个块号交给 Proxy 转发。

### ③ D 分配目标块，下发接收计划

D 已经缓存了开头的 512 个 token，前 32 块可以复用。调度器为剩下的 96 块分配空间，第一个分到的就是 203。[update_state_after_alloc()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L149-L183) 记下接收位置，[build_connector_meta()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L500-L523) 把计划交给 Worker。

这里有一个影响调试的时序细节。[pre_forward()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/kv_connector.py#L86-L108) 先绑定本轮计划。如果本轮有同步加载任务，就在 forward 前启动加载。纯异步情况下，计划可以留到 [post_forward()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/kv_connector.py#L147-L162) 再提交，避免本轮其他请求先等 CPU 准备传输。

两条路径都会进入 [start_load_kv()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L49-L86)。轮到 A 时，D Worker 拿着 P 的源块列表和本地目标块列表，先检查自己是否认识 P。

### ④ 首次访问 P，建立远端连接

在 [_read_blocks_for_req()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L177-L186) 中，第一次读取可能直接返回。

```python
if engine_id not in self._remote_agents:
    self._background_nixl_handshake(req_id, engine_id, meta)
    return
```

D 的后台线程用 Proxy 转来的地址，通过 [ZMQ](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L1304-L1343) 向第 ① 步的监听线程查询 P 上对应的 Worker。拿到资料后，D [注册远端 Agent](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2698-L2704)，再[建立远端描述符](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2794-L2806)。此时 D 既能定位自己的 203，也能定位 P 的 105。

[握手回调](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L1639-L1653) 把 A 放入 `_ready_requests`。[Worker 消费这个队列](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L84-L86) 时再次尝试读取。这里的 ready 只表示连接可用。若心跳已提前建立连接，也可以直接进入下一步。

### ⑤ 对齐块号，提交 READ

D 的目标列表只有 96 项，P 的列表有 128 项。因为 D 命中的是连续前缀，[普通全注意力分支](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L4140-L4149) 直接截取 P 列表的最后 96 项。

```python
prefill_block_ids[i] = prefill_group[-num_decode_blocks:]
```

| 输入位置 | P 的物理块号 | D 的物理块号 | 本次操作 |
|---|---:|---:|---|
| 496～511 | 92 | 87 | D 已有，跳过 |
| 512～527 | 105 | 203 | 105 → 203 |
| 528～543 | 64 | 109 | 64 → 109 |

物理块号可以乱序，列表顺序必须保留。两边第一个尚未复用的块都代表 token 512～527，这才是 105 和 203 能配成一对的原因。

Worker 将对应块号[展开到各层所在区域的描述符索引](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L643-L661)，再[创建并提交任务](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L679-L692)。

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

读这段时先看方向。**READ 由 D 发起，所以 remote 是源，local 是目标。** 两个输入句柄分别引用第 ① 步和第 ④ 步准备的描述符列表。返回的 `handle` 只跟踪本次任务。写入地址已经指定，D 无须再调用 `recv()` 接收一份张量。

### ⑥ D 查句柄，P 收通知

提交成功时，203 号块仍可能在写入。接下来两端各自判断什么时候可以继续。

**D 端关心数据能否使用。** Worker [检查传输句柄](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L3685-L3699)，状态为 `PROC` 就留到后续再查。请求涉及的读取都成功后，Worker 上报 `finished_recving`。Scheduler [登记完成](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3778-L3784)，在[后续调度](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3721-L3745)中恢复 A。

**P 端关心源块能否复用。** 创建 READ 时指定的 `notif_msg` 用于通知 P。[收齐预期消费者的通知](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L775-L826) 后，P Worker 上报 `finished_sending`，由本地 [Scheduler 释放块](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L3789-L3792)。P 的 105 此后可以服务新请求，D 仍然拿着 203 继续生成。

## Pull 的收益与代价

这次交接里，D 在发起读取前已经知道自己缺哪 96 块，因而省去了前 32 块的搬运。注册和握手也能被后续请求复用。代价在 P 端最容易看到，D 排队越久，P 就得越久地保留源块。为避免对端失联后一直占用显存，P 会[设置保留期限](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py#L254-L273)，等待中的 D 可以通过心跳续期，P 也有[过期回收路径](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L3611-L3641)。

调试时可以按请求 ID 反查进度。下面列的是正常路径上的观察点，已握手的请求可以跳过第二行。

| D 端观察点 | A 已经走到哪一步 | 接下来查什么 |
|---|---|---|
| `_reqs_need_recv` | 已为 A 预留 203 | 计划有没有送到 Worker |
| `_ready_requests` | 握手成功 | 何时重新尝试读取 |
| `_recving_transfers` | 已提交 READ | 句柄是否全部完成 |
| `finished_recving` | 读取完成 | Scheduler 何时允许 A 计算 |
