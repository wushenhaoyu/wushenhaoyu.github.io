+++
title = 'vLLM EP｜从 Router 到专家内核的完整流程'
date = '2026-12-29T00:00:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', 'EP', 'MoE', 'Triton']
description = '用一个具体例子串起 Expert Parallelism 的初始化、Dispatch、专家计算、Combine 和输出归约。'
+++

## 这篇文章解决什么问题

MoE 层并不是把所有专家都放在每张 GPU 上。Expert Parallelism（EP）会把专家权重分散到不同 GPU，然后把 token 发给真正拥有目标专家的 GPU。

```text
Router 选择专家
  ↓
Dispatch 把 token 发到专家所在 GPU
  ↓
本地专家执行 w13、激活函数、w2
  ↓
Combine 把结果送回 token 原来的 GPU
  ↓
moe_sum 合并 top-k 专家结果
  ↓
必要时做 TP/EP 归约
```

## 1. 一个具体例子

假设有两张 GPU、四个专家，每个 token 选择两个专家。

```text
GPU 0：Expert 0、Expert 1
GPU 1：Expert 2、Expert 3
```

四个 token 的路由结果如下。

| Token | 选择的专家 |
|---|---|
| Token 0 | Expert 0、Expert 1 |
| Token 1 | Expert 2、Expert 3 |
| Token 2 | Expert 0、Expert 3 |
| Token 3 | Expert 1、Expert 2 |

如果这些 token 原来都在 GPU 0，那么：

```text
Token 0：两个专家都在 GPU 0
Token 1：两个专家都在 GPU 1
Token 2：Expert 0 在 GPU 0，Expert 3 在 GPU 1
Token 3：Expert 1 在 GPU 0，Expert 2 在 GPU 1
```

所以每个 token 的通信情况可能不同。它可能全部本地、全部远程，也可能一半本地一半远程。

## 2. 初始化：每张 GPU 只保存自己的专家

Qwen3-MoE 创建 `FusedMoE` 后，vLLM 会根据 EP 配置生成 `expert_map`。

```text
global expert id → local expert id
```

例如 GPU 0 的映射是：

```text
Expert 0 → local 0
Expert 1 → local 1
Expert 2 → -1
Expert 3 → -1
```

`-1` 表示这张 GPU 不拥有该专家。

加载 checkpoint 权重时，`RoutedExperts.weight_loader()` 根据这个映射，只把本地专家的权重写入当前 GPU 的 `w13_weight` 和 `w2_weight`。

因此 EP 的显存收益来自这里：每张 GPU 不需要保存所有专家权重。

## 3. Router：每个 token 选择 top-k 专家

Router 先产生：

```text
router_logits：每个 token 对所有专家的分数
```

随后 `select_experts()` 对每一行取 top-k：

```text
topk_ids：选中的专家编号
 topk_weights：对应的路由权重
```

例如：

```text
topk_ids[Token 2] = [0, 3]
topk_weights[Token 2] = [0.6, 0.4]
```

表示 Token 2 的最终 routed output 是：

```text
0.6 × Expert 0 输出 + 0.4 × Expert 3 输出
```

## 4. Dispatch：把 token 送到专家所在 GPU

Dispatch 根据 `topk_ids` 和 `expert_map` 组织通信。

```text
Token 2 → Expert 0：留在 GPU 0
Token 2 → Expert 3：发送到 GPU 1
```

在 vLLM 的模块化路径中，DeepEP 的 `prepare_async()` 会进入 `_do_dispatch()`，再调用底层 `buffer.dispatch()`。

Dispatch 还会保存一个 `handle`。它记录了 token 和目标专家之间的对应关系，后面的 Combine 要靠它把结果送回来。

## 5. 本地专家计算

Dispatch 完成后，每张 GPU 只计算自己拥有的专家。

单个专家的 MLP 结构是：

```text
x
 ↓
w13：同时得到 gate 和 up
 ↓
SwiGLU：silu(gate) × up
 ↓
w2
 ↓
expert_output
```

### TritonExperts.apply 的主线

```text
_prepare_expert_assignment()
        ↓
第一次 fused_moe_kernel：w13
        ↓
激活函数
        ↓
第二次 fused_moe_kernel：w2
        ↓
ops.moe_sum()
```

`w13` 通常把 `gate_proj` 和 `up_proj` 合并，所以第一次 GEMM 输出 `2 × intermediate_dim`。

`w2` 把 `intermediate_dim` 投影回 `hidden_dim`。

### CTA 负责什么

一个 CTA 负责一个输出 tile，而不是一个完整专家：

```text
一组 token
×
一段输出维度
```

它沿 GEMM 的 K 维循环：

```python
acc = 0
for k_start in range(0, K, BLOCK_K):
    acc += dot(x_tile, weight_tile)
```

不同 CTA 可以使用不同的专家权重。`expert_ids` 告诉 CTA 当前 tile 应该读取哪个专家的权重。

## 6. `moe_align_block_size` 做什么

Triton kernel 需要按 block 处理任务，所以 `topk_ids` 不能直接拿来调度。

假设：

```text
4 个 token
每个 token 选择 2 个专家
block_size = 4
```

按专家分组后：

```text
Expert 0：[Token 1、Token 2]
Expert 1：[Token 0、Token 1、Token 3]
Expert 3：[Token 0、Token 2、Token 3]
```

补齐到 block size：

```text
Expert 0：[Token 1、Token 2、PAD、PAD]
Expert 1：[Token 0、Token 1、Token 3、PAD]
Expert 3：[Token 0、Token 2、Token 3、PAD]
```

因此会得到：

```text
sorted_token_ids
    每个计算位置读取哪个原始 token

expert_ids
    每个计算 block 使用哪个专家

num_tokens_post_padded
    padding 后的总任务长度
```

这是隐式 Permute。它准备索引，让 kernel 间接读取 token，不需要先复制一份完整的重排张量。

## 7. Combine：结果回到原 token

专家计算是在专家所在 GPU 上完成的。`w2` 结束后，结果还在专家 GPU 上，必须先 Combine。

```text
w2 输出
  ↓
buffer.combine(handle)
  ↓
发回 token 原来的 GPU
  ↓
恢复 token 顺序
```

例如 Token 2 的两个结果：

```text
Expert 0 输出：GPU 0
Expert 3 输出：GPU 1 → Combine 回 GPU 0
```

回到 GPU 0 后，才有：

```text
Token 2 的两份专家输出
```

## 8. `ops.moe_sum`：本地合并 top-k

`ops.moe_sum` 不负责跨 GPU 通信。它只负责把同一个 token 的 top-k 结果加起来。

```text
output[Token 2]
  = 0.6 × Expert 0 output
  + 0.4 × Expert 3 output
```

所以顺序是：

```text
w2
  ↓
Combine 跨卡回收
  ↓
ops.moe_sum 本地求和
```

## 9. 最终输出归约

如果 TP 或 EP 使得输出仍是局部结果，MoE Runner 还会执行最终归约：

```python
_maybe_reduce_final_output(result, ...)
```

它会根据 `fused_output_is_reduced` 判断是否已经归约过，避免重复 AllReduce。

最终流程是：

```text
shared_output + routed_output
        ↓
必要时 tensor_model_parallel_all_reduce
        ↓
返回 MoE 层的 hidden_states
```

## 10. 一句话总结

```text
Router 决定 token 去哪些专家
Dispatch 把 token 送到专家所在 GPU
专家 kernel 完成 w13、激活和 w2
Combine 把结果送回 token 原来的 GPU
moe_sum 合并 top-k 专家结果
最后根据 TP/EP 状态决定是否 AllReduce
```
