+++
title = '投机解码 04｜跟一轮 vLLM 推理，从验证到下一轮草稿'
date = '2026-12-28T00:23:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['投机解码', 'vLLM']
description = '沿着 Scheduler、Target 和 Draft 追踪 50、60、70、80 怎样变成下一轮输入。'
+++

[1 并行验证](/posts/spec-decode-principles/) · [2 EAGLE-3](/posts/spec-decode-eagle/) · [3 DFlash 与 DSpark](/posts/spec-decode-dspark/) · **4 V2 主流程** · [5 GPU 验证](/posts/spec-decode-rejection/) · [6 KV 与调度](/posts/spec-decode-state/)

**一轮里有两组草稿。Target 验证的是上一轮猜的 60、70、80。等结果确定了，Draft 才能猜下一轮的 100、110、120。**

| 谁在做 | 这一步拿到什么 | 交给下一步什么 |
|---|---|---|
| Scheduler | 1 个待算位置，3 个草稿位置 | 4 个位置的计算计划和 KV 块 |
| Target | 50、60、70、80 | 四行隐藏状态 |
| 验证器 | 四行预测和三个候选 | 有效输出 60、90 |
| Worker | 采样结果与拒绝数 | 最新 token 90，有效 KV 长度 6 |
| EAGLE-3 | 更新后的状态和 Target 特征 | 新草稿 100、110、120 |

## 启动时先选好谁来猜

[SpeculativeConfig 初始化](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/config/speculative.py#L1434)时解析投机方案。GPUModelRunner [创建 Speculator](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L318-L330) 时，[工厂函数](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/__init__.py#L18-L49)按配置里的类路径实例化。后面每轮调用同一个对象的 `propose()`。下面看单卡 EAGLE-3，先按同步调度读。

## 本轮先验上次的草稿

请求已确定到 `[10,20,30,40,50]`，只有前四个 token 有 KV。预算充足时，[Scheduler 算出](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L824-L833)本轮要算 `5 + 3 − 4 = 4` 个位置，并[申请 KV 空间](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/core/sched/scheduler.py#L897-L905)。

[Worker 组装输入](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1616-L1626)时才把 50 和三枚草稿拼在一起。Target 做一次前向，四个位置都写了 KV。[execute_model() 保存隐藏状态](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2249-L2263)，随后 `sample_tokens()` 接着用。

[采样分支](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1788-L1801)里，验证器接受 60，拒绝 70，改出 90，放弃后面的 80。这里产生了两个输出，但只接受了一枚草稿。

## 先更新，再猜下一轮

[postprocess_sampled()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2418-L2424) 把 60、90 追加到请求。此时记住三个数就能还原现场。

- **7** 个已确定 token，最后一个是 90。
- **6** 个有效 Target KV，最后一个属于 60。
- **1** 个已确定但还没算 KV 的 token，也就是 90。

[propose()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2426-L2458) 把有效的 Target 特征和移位后的输入配对，先生成 100，再递推 110、120。写回时用 `idx_mapping` 找到请求的固定槽位。哪怕它从本轮 batch 第 0 行变成下轮第 2 行，草稿仍跟着原请求走。

## 哪些结果回到 CPU？

[EngineCore](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L738-L757) 用 60、90 更新真实序列。普通同步路径还会取回草稿信息，三个占位就足够表示下一轮要验三个位置。真实 ID 保留在 GPU 上。

下一次还是同一条规则，`7 + 3 − 6 = 4`。这次送给 Target 的四个数变成 **[90, 100, 110, 120]**。这一轮到这里就接上了下一轮。

---

下一篇 · [三条请求挤在一起，哪行 logits 验哪个词？](/posts/spec-decode-rejection/)
