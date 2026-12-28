+++
title = 'vLLM 数据并行 02｜没有用户请求的 GPU，为什么还在跑？'
date = '2026-12-28T15:02:00+08:00'
draft = false
categories = ['distributed']
tags = ['vLLM', '数据并行', 'MoE', 'KV Cache']
description = '两个请求先后到达两个 Rank。沿着第 1、4、9、16 步，看看谁唤醒空闲副本、Dummy Batch 怎么跑、谁决定停下来。'
+++

监控里，Rank 1 的 Running 和 Waiting 都是 0，GPU 上却还有 kernel 在跑。要判断这张卡为什么还在工作，先问一句，**别的 Rank 上的请求，会不会用到这张卡上的专家？**

[上一篇](/posts/vllm-dp-architecture/)用的是 Dense 模型。这里换成一个 MoE 模型，固定 DP=2、TP=1，开启专家并行（EP），让 8 个路由专家均匀分布在两张卡上。假设普通自回归生成，没有投机解码。

## 一条请求为什么要唤醒两边？

请求 A 只发给了 EngineCore 0。它的某个 token 经过 Attention 后，模型里的路由层选中了专家 6。这个专家恰好在 GPU 1 上。

```mermaid
flowchart TB
    A["请求 A · 由 Rank 0 调度"] --> R["GPU 0 · 路由层选中专家 6"]
    R -->|Dispatch · 发出 token 特征| E["GPU 1 · 专家 6 计算"]
    E -->|Combine · 返回专家输出| O["GPU 0 · 继续处理 A"]
    D["Rank 1 本地无请求"] --> B["Dummy Batch · 进入同一轮通信"]
    B --> E
```

Rank 1 的 Scheduler 没有接管 A，A 的生成进度仍归 Rank 0 管。但 Rank 1 得进入相应的集合通信，才有机会收到别处发来的 token 特征、计算自己的专家并送回结果。**本地没有请求，和本卡没有真实计算，是两回事。**

源码在[创建 EngineCore 时](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L1737-L1749)就分了路。普通 Dense 副本各自执行，MoE 多副本走 `DPEngineCoreProc`。这里判断的是模型是否为 MoE。EP 只是本文选来解释协作需求的例子。

## Wave 是从什么时候开始的？

把整组 Rank 从被唤醒到确认全局空闲的这段时间叫作一个 **Wave**。一次模型执行迭代叫作一个 **Step**。一个 Wave 可以持续很多步，中途允许新请求加入。

假设刚启动，双方都在等请求，当前编号为 0。

```mermaid
sequenceDiagram
    participant F as 前端 Client
    participant A as EngineCore 0
    participant C as Coordinator
    participant B as EngineCore 1
    F->>A: 请求 A，携带 wave 0
    A->>C: start_wave = 0
    C->>B: START_DP_WAVE，唤醒其余 Rank
    C->>F: wave 0，running = true
    F->>B: 稍后，请求 B 到达
    Note over A,B: 各自调度，定期共同检查是否还有工作
    A->>C: 全局空闲后，Rank 0 报告 wave_complete = 0
    C->>F: wave 1，running = false
```

A 到达时，[Rank 0 把请求交给本地 Scheduler](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L2681-L2694)，并在空闲且允许调度时上报启动消息。Coordinator [广播唤醒信号](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/coordinator.py#L428-L446)，排除发起者。Rank 1 [收到信号](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L2733-L2749)后，将 `engines_running` 设为 True。它收到的是“这轮要一起跑”的通知，A 的 prompt 并没有随通知发过去。

## 先看第 4 步，再看第 9 步

下面假设 B 在第 4 步取输入前到达，A 在第 6 步结束，B 在第 9 步结束，此后没有新请求。使用默认同步间隔 16。表里每一行都属于 Wave 0。

| Step | Rank 0 | Rank 1 | 本步结束时 |
|---|---|---|---|
| 1 | A 做 Prefill | Dummy | 首次检查，A 还在跑 |
| 2～3 | A 做 Decode | Dummy | 继续 |
| 4 | A 做 Decode | B 做 Prefill | B 直接加入本轮 |
| 5～6 | A 做 Decode，随后完成 | B 做 Decode | Rank 0 本地空闲 |
| 7～9 | Dummy | B 做 Decode，随后完成 | 两边本地都空闲 |
| 10～15 | Dummy | Dummy | 还没到下个检查点 |
| 16 | Dummy | Dummy | 全局检查通过，结束 |

**第 4 步**，为什么 Rank 1 不用等到第 16 步才能接 B？因为 [run_busy_loop()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L2778-L2828) 每轮都先处理输入队列，再尝试执行本地请求。只有这次没跑真实 Batch、整组又需要继续执行时，才会在正常唤醒状态下补一次 Dummy。16 步限制的是全局空闲检查频率。

**第 9 步**，两个 Scheduler 都知道自己空了，但各自都没有对方这一刻的状态。假如第 12 步又接到了 C，第 16 步检查时 C 还在跑，那么 C 也属于 Wave 0。持续有工作时，Wave 编号可以很久不变。

## Dummy Batch 到底造了什么？

[Worker.execute_dummy_batch()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu_worker.py#L1651-L1658) 调用的正是显存 Profile 时见过的 `_dummy_run()`。两次调用传入的工作量不同。

| 场景 | 最初传入的 token 数 | 用途 |
|---|---|---|
| [初始化 Profile](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1116-L1123) | `max_num_tokens` | 测量显存开销，初始阶段跳过实际 Attention |
| 这里的 DP 补位 | `decode_query_len`，本例为 1 | 进入这一轮分布式执行 |

ModelRunner [直接构造 SchedulerOutput](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L962-L1006)，填入模拟请求名和 token 数，调用 `execute_model(dummy_run=True)`。它跳过正常请求登记，等执行形状确定后，用 [InputBatch.make_dummy()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/input_batch.py#L152-L191) 构造输入。默认把 token ID、位置填零，标记填充位置。经过跨 Rank 对齐或 CUDA Graph 填充，最终形状可能比最初的 1 个 token 大。

最容易混淆的是，**输入的 token ID 为 0，并不能阻止 KV 写入**。对普通 Attention，保护历史数据靠的是下面两个值。

| 输入 | Dummy 值 | 起什么作用 |
|---|---|---|
| [Block Table](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/block_table.py#L226-L239) | 0 | 指向预留的空块，清掉上一批残留的块号 |
| [Slot Mapping](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/block_table.py#L280-L289) | -1 | 标记这个 token 没有有效写入位置 |

例如 [CUDA 的 KV 写入内核](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/csrc/cache_kernels.cu#L336-L353) 遇到 `slot_idx < 0` 就返回。因此普通 DP 补位无需给虚拟请求申请、登记或释放一套真实 KV 块。两边仍然能走到需要配合的通信操作。

## 谁决定 Wave 结束？

每个 EngineCore 都在 [这几行](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L2868-L2879) 里给自己的步数加一。第一步和间隔的整数倍才做全局检查，其他步先按继续运行处理。

```python
self.step_counter += 1
if self.step_counter != 1 and self.step_counter % self.dp_sync_interval != 0:
    return True
```

这次 [CPU AllReduce](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/config/parallel.py#L1084-L1109) 在 EngineCore 之间进行。每个 Rank 提交两个整数，分别表示本地是否还有工作、是否在等待主动暂停。本文没有主动暂停，第二项始终是 0。

```text
第  1 步    [1, 0] + [0, 0] = [1, 0]    继续
第 16 步    [0, 0] + [0, 0] = [0, 0]    结束
```

每个 Rank 都拿到相同的求和结果。各自把编号加到 1、步数归零，只有 [Rank 0 向 Coordinator 报告完成](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L2828-L2851)。这时 Wave 1 的编号已经准备好，下一轮要等新的唤醒。

回到监控里的那张卡。第 2 步和第 12 步看上去都在跑 Dummy，含义却不同。第 2 步可能在帮 A 算真实专家，第 12 步两边都已空闲，只是在等下一次检查。缩短同步间隔能减少后一种空跑，代价是更频繁地做 CPU 同步。

下一篇 · [100 个请求同时到达，前端怎么选副本？](/posts/vllm-dp-routing/)
