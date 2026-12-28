+++
title = 'vLLM 数据并行 03｜100 个请求同时到达，前端怎么选副本？'
date = '2026-12-28T15:01:00+08:00'
draft = false
categories = ['distributed']
tags = ['vLLM', '数据并行', '负载均衡', 'KV Cache']
description = '从共享端口到 EngineCore，跟踪一轮突发流量。再看 Router 怎样用 KV Events 判断，命中 3000 个 token 值不值得等 40 ms。'
+++

四个副本都空闲，Coordinator 刚发来一份全零的负载快照。紧接着 100 个请求到达，下一份快照还在路上。每次都选分数最低的副本，会不会把 100 个请求全发到 0 号卡？

先分清三个决定。**谁接 TCP 连接，谁接推理请求，谁决定下一批算哪些 token。** 它们在不同的位置发生。

## 一个端口，怎么分给多个前端？

沿用 [DP 架构篇](/posts/vllm-dp-architecture/) 的 Qwen3-8B。为方便看清选路，这次用单机 DP=4、TP=1，显式启动两个 Python API Server 进程。

```bash
vllm serve Qwen/Qwen3-8B --port 8000 \
    --data-parallel-size 4 --api-server-count 2
```

```mermaid
flowchart TB
    H["端口 8000 · 共享监听 Socket"] --> A["API 0 · Client 0"]
    H --> B["API 1 · Client 1"]
    A -->|请求 A| E["EngineCore 2 · Scheduler"]
    B -->|请求 B| E
    E --> M["本轮 Batch · A 和 B 可以一起算"]
    E -.->|上报本地统计| C["Coordinator · 汇总 4 个副本"]
    C -.->|快照| A
    C -.->|快照| B
```

图中只画了两条恰好都去 Engine 2 的请求。两个 Client 都能选全部四个 Engine。

主进程把[同一个监听 Socket 和共享连接计数数组](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/utils.py#L215-L254)交给两个前端。新连接到来时，[连接较多的进程会短暂让行](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/entrypoints/launchers/launcher.py#L75-L119)。等待次数有限，实际由成功执行 `accept()` 的进程接收。若一个 HTTP 长连接连续发了十条请求，十条都可以由同一个前端接收，再分别选不同的 Engine。

请求到了 Engine 2，才轮到它的 Scheduler 决定 A、B 本轮各算多少 token。返回时根据 `client_index` 找到各自的前端。这两个前端共享连接计数，各自维护推理请求的分配记录。

## Coordinator 的快照里有什么？

每个 EngineCore 在处理输入后、执行一步后都会[检查请求计数](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L2752-L2768)。允许上报且计数发生变化时，顺带读取 KV 使用率。仅仅多用了几个 KV 块，不一定触发这条上报路径。

Coordinator 汇总各个副本的数据。Client 的[后台任务](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core_client.py#L1660-L1671)收到负载快照后更新 `lb_engines`。其中一行例如 `[2, 6, 0.75]`，表示两个请求在等，六个正在运行，KV 池使用率为 75%。

快照回答的是“上次看到它有多忙”。刚发出去的请求可能还没进 Scheduler，更不用说出现在快照里了。

## 100 个请求会不会挤到同一个副本？

假设这 100 个普通新请求都经 Client 0 进入，Client 1 暂时没收到请求。期间没有完成通知和新快照，初始负载全零。下面是[当前版本的评分核心](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core_client.py#L1838-L1882)，每次选最低分。

```python
score = max(self.client_count * inflight, waiting + running)
if waiting:
    score += waiting * 6.0 * max(0.0, kv_cache_usage - 0.5)
```

两个 Client，所以 `client_count = 2`。若某个副本的快照就是上面的 `[2, 6, 0.75]`，而本 Client 有 3 个请求在途，基础分是 `max(2 × 3, 2 + 6) = 8`，额外惩罚是 `2 × 6 × 0.25 = 3`，最终为 11。**分数用于排序，没有毫秒单位。**

回到全零的例子。每次选完，Client 都会给本地快照里的 waiting 加 2，给自己的在途计数加 1，并把下次遍历的起点向后移一位。

| 刚发完 | 选中的 Engine | 本地估算 waiting，按 E0～E3 排列 | 自己的在途数 |
|---|---|---|---|
| A | 0 | 2，0，0，0 | 1，0，0，0 |
| B | 1 | 2，2，0，0 | 1，1，0，0 |
| C | 2 | 2，2，2，0 | 1，1，1，0 |
| D | 3 | 2，2，2，2 | 1，1，1，1 |
| 第 100 个 | 3 | 50，50，50，50 | 25，25，25，25 |

这里刻意让另一个 Client 空闲，就能看出乘 2 的局限。每个副本实际收到 25 个请求，前端按两个 Client 流量相近来估，得到了 50。这个例子里相对次序仍然合理。真实流量有不同的到达和结束时间，分配结果不保证各占四分之一。

另外，[每个 Client 的初始遍历起点](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core_client.py#L1817-L1819)也不同。四个 Engine 配两个 Client，起点分别为 0 和 2。只有分数相同时，先看到谁才影响结果。

### 为什么要记两份数？

把镜头移到 E0。假设上次快照显示它已有 10 个请求，当前 Client 没有在途请求。

- **派发后立即改 waiting。** 刚给 E0 发一条，本地估计从 10 变为 12。若只增加 inflight，基础分仍是 `max(2 × 1, 10) = 10`，新请求暂时影响不了排序。
- **另存 inflight 防止旧快照抹掉进度。** 假设稍后 Client 已向 E0 派发 5 条，均未完成，一份滞后快照却只报 3 条。快照会覆盖本地估计，但基础分仍至少为 `2 × 5 = 10`。收到[请求完成通知](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core_client.py#L1904-L1911)才减掉相应计数。

这解释了为何要取最大值。全局快照可能已经包含自己派发的一些请求，直接相加会重复计算。

## 多台机器时，谁来选 Engine？

把四个 Rank 分到两台机器上，每台两个。只看请求可以发往哪里，就能区分三种方式。

| 模式 | 哪一层做决定 | 请求的可选范围 |
|---|---|---|
| Internal | 统一前端从全部 Rank 中选 | 典型配置下节点 1 是 headless，统一前端可以直发给 0～3 |
| Hybrid | 外部 Router 选节点，本机 Client 选 Rank | 只能在 2、3 中选 |
| External | 外部 Router 直接选 Rank 对应的服务入口 | 入口绑定一个 Rank，直接转发 |

Hybrid 仍用上面的评分函数，只把[管理范围](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core_client.py#L772-L787)缩到本机。External 下 [Client 直接返回绑定的 Engine](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core_client.py#L1692-L1694)。这里的原生 External DP 模式面向 MoE 部署，Dense 可以用多个独立服务配外部路由器。MoE 即使把选路交给外部，也可能仍需 Coordinator 管理[上一篇的 Wave](/posts/vllm-dp-wave/)。

## 命中 3000 个 token，值得多等 40 ms 吗？

内置打分知道 KV 池有多满。新请求能复用池里的哪一段，要靠额外信息。下面换到**外部 Router 的设计示例**，用时间做比较。

开启 KV Events 并配置 ZMQ 发布后，Router 可以订阅每个实例的缓存变化。假设同一模型、同一缓存组，A、B、C 各代表一个完整块。Engine 2 已经有 A、B，这次又缓存了 C。

```text
Engine 2 的 BlockPool
    本地登记  hash_ABC → 物理块 23
    事件入队  BlockStored(parent=hash_AB, hashes=[hash_ABC])
                     ↓
Scheduler.update_from_output() 取出事件并打包
                     ↓
ZMQ Publisher 标明来源 Rank，后台发送
                     ↓
Router 更新  hash_ABC → {Engine 2}
```

[BlockPool 生成事件](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/block_pool.py#L272-L329)，[Scheduler 汇总](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L2735-L2750)，[Publisher 发送](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/distributed/kv_events.py#L492-L507)。事件可以携带 token ID 和哈希等元数据，KV 张量仍留在实例里。请求结束、引用计数降为 0 时，块可能仍可命中。等旧映射[真正被淘汰](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/block_pool.py#L751-L772)，Router 再按 `BlockRemoved` 更新记录。收到 `AllBlocksCleared` 则清掉该实例的缓存视图。

现在来一条 4000 token 的请求。假设 Router 估计实例 A 能连续命中前 3000 个 token，但要多等 40 ms。B 没有命中，能立即执行。只比较首 token 延迟，假设其余开销相同。下面的时间是演算用的假设值。

| 情况 | A 排队 + 剩余 Prefill | B 完整 Prefill | 选择 |
|---|---|---|---|
| 复用省 80 ms | 40 + 20 = 60 ms | 100 ms | A 快 40 ms |
| 复用省 22 ms | 40 + 8 = 48 ms | 30 ms | B 快 18 ms |

**多等 40 ms 的前提，是命中带来的计算节省超过 40 ms。** 要估算这项收益，压测时得保留 3000 个 token 的历史 KV，再计算剩余 1000 个。单独跑一个 1000 token 的短提示会漏掉对历史 KV 的访问。事件也有延迟，最终命中长度仍由引擎本地确认。

如果想从源码继续读，可以把 [vLLM 的 KV 事件订阅示例](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/examples/features/kv_events/kv_events_subscriber.py#L1) 和 [vLLM Router 的 kv_aware 策略说明](https://github.com/vllm-project/router/blob/main/docs/load_balancing/README.md#kv-aware) 放在一起看。前一个告诉我们能收到什么，后一个展示了如何把可复用前缀与负载一起用于选路。
