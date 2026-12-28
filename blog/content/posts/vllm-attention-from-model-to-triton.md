+++
title = 'vLLM Attention：从模型调用到 Triton 分块'
date = '2026-12-11T14:18:13+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', 'Attention', 'Triton', 'CUDA']
description = '沿一个请求追踪 Q 的行号、KV 的物理地址，以及 Triton 如何把结果写回模型。'
+++

Q 按本轮 token 排列，KV 按历史缓存块存储。**一条 Q 怎么找到自己请求的 K/V？** 下面沿 Qwen3、Triton 后端的普通非量化 2D 路径，追踪一个输出向量。源码固定到 vLLM `8c17e469`。

**先找三样东西。** 假设 B 这轮算五个新位置。跟着它的第二个新 token，也就是 B1，看看同一行数据在三张表里叫什么。

| 要找什么 | 看哪里 | B1 的例子 |
|---|---|---|
| 本轮 Q 在哪 | `query_start_loc` 标出各请求在连续输入中的起点 | A 占前三行，B 从行 3 开始，B1 是行 4 |
| 新的 K/V 要写到哪 | `slot_mapping` 为每个新位置给出写入槽 | B 已有 20 个词，B1 在位置 21。每块 16 个位置，第二块编号 2，写入槽为 2×16+5=37 |
| 算 Attention 还要读谁 | B 的 `block_table=[7,2]` 配合可见长度 | 读块 7 的全部 16 个位置，再读块 2 的前 6 个 |

所以本轮 Q 的行号 **4**、请求里的位置 **21**、写 KV 的槽号 **37** 指向同一个新词。下面先看模型如何拿到这些表，再看 Triton 如何用它们。

## 1. 模型初始化时确定谁来算

[Qwen3Attention](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/models/qwen3.py#L201) 先做 QKV 投影、Q/K 归一化和 RoPE，然后调用 `self.attn(q, k, v)`。这里的 `self.attn` 是 vLLM 的 `Attention` 对象。

在[Attention 初始化](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L383)阶段，[选择器](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/selector.py#L111)根据硬件、精度、head size 等条件确定后端。以 Triton 为例：

| 对象 | 职责 |
|---|---|
| `TritonAttentionBackend` 类 | 声明支持范围，提供实现类和 metadata 构建器类 |
| `TritonAttentionImpl` 实例 | 持有当前层配置，执行 KV 更新和 Attention 计算 |

每层的实现对象可以反复使用。每轮变化的请求边界、序列长度和缓存位置由 ModelRunner 准备。

## 2. 为什么已经有 self，还要按层名找回来？

[Attention.forward()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L537) 在这条路径上调用 `torch.ops.vllm.unified_attention_with_output`。这个自定义算子让 Dynamo 在图里保留一个节点，避免继续追踪后端的 Python 实现。普通方法调用本身没有这种边界。

### 编译时，为什么不直接调用 impl？

如果写成 `self.impl.forward(...)`，Dynamo 可以继续进入普通 Python 方法。后端内部读取当前批次的 metadata、选择执行分支、启动 kernel，这些细节都可能成为追踪对象。vLLM 在 [Attention 初始化时](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L479-L483) 根据平台决定是否把这段执行封起来：

```python
self.use_direct_call = not current_platform.opaque_attention_op()
```

在本文的 CUDA 路径中，`use_direct_call=False`。下面是[注册代码](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L870-L874)：

```python
direct_register_custom_op(
    op_name="unified_attention_with_output",
    op_func=unified_attention_with_output,
    mutates_args=["output", "output_block_scale"],
)
```

- `op_name` 决定 `torch.ops.vllm` 下的调用名，`op_func` 绑定实际执行函数。
- `mutates_args` 告诉编译器哪些参数可能被原地修改。这个函数返回 `None`，结果直接写进调用方分配的 `output`。

**不透明的是算子内部，调用仍然留在 FX 图里。** 编译器可以优化前后的可见计算，通常无法把外面的逐元素操作融合进 Attention 内核。这与 [Dynamo 断图](/posts/torch-compile-in-inference-engines/) 有区别。

### 执行时，怎样找回这一层？

这里有两次注册。上面的注册把**算子名映射到执行函数**，所有层共用。下面的登记把**层名映射到具体实例**，每层都有自己的权重配置和 KV 存储。

1. **建模型**。在[Attention 初始化阶段](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L485)登记 `static_forward_context[prefix] = self`。每个 Worker 保存自己的层对象。
2. **跑一批请求**。ModelRunner 在 forward 前[设置当前上下文](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2188)，把层表、本轮 metadata 和写入位置放进 ForwardContext（见[ForwardContext 的创建和设置](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/forward_context.py#L226)）。退出 `with` 后恢复旧值。
3. **执行算子**。[get_attention_context(layer_name)](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L753) 用层名取回四项数据。

| 返回值 | 本轮用途 |
|---|---|
| `attn_layer` | 找到这一层的 `impl.forward()` |
| `kv_cache` | 这一层存放 K/V 的 GPU Tensor |
| `layer_slot_mapping` | 新 token 的 K/V 写到哪里 |
| `attn_metadata` | 从哪里读历史 KV，各请求的 Q 和 KV 有多长 |

在[注册函数内部](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L850-L867)，最终仍然调用 `self.impl.forward(...)`。这里的 `self` 来自 `get_attention_context(layer_name)`，因为算子接口传入的是层标识。

### 为什么传一个用完就删的空张量？

当后端独立更新缓存、当前层需要写新 KV 时，[调用处](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L611-L631)有两步：

```python
dep = torch.ops.vllm.unified_kv_cache_update(key, value, encoded)
torch.ops.vllm.unified_attention_with_output(
    query, key, value, output, encoded, kv_cache_dummy_dep=dep,
)
```

[第一步](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L797-L821)按 slot mapping 把新 K/V 写进缓存，返回 `key.new_empty(0)`。第二步进入函数就 `del kv_cache_dummy_dep`。

原因在于 KV Cache 从上下文里取，两个节点的显式参数没有直接表达“前者写缓存、后者读缓存”。让第二个节点消费第一个节点的返回值，图上就有了**先写后读**的依赖。空张量只传递顺序，实际 KV 始终在缓存里。

随后 [TritonAttentionImpl.forward()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/backends/triton_attn.py#L592) 把缓存转置、拆成 K 和 V 两个视图，逻辑形状都是 `[物理块, 块内位置, KV head, D]`，底层存储不变。

注意两个相似的函数名。上面的 `unified_attention_with_output` 负责调用选定的 impl。下面的 `unified_attention` 是 Triton 后端自己的 kernel 启动入口。

## 3. 一个 CTA 处理哪些 Q？

假设有 16 个 Q head、4 个 KV head。每 4 个 Q head 共享一个 KV head。按[Triton 计算入口的分块配置](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_unified_attention.py#L1082)，取 `BLOCK_M=16`，一个 program 处理 `BLOCK_Q=16//4=4` 个 token，每个 token 处理 4 个 head。

| Grid 方向 | 决定什么 |
|---|---|
| `blockIdx.x` | 哪个请求的哪一块 Q |
| `blockIdx.y` | 哪个 KV head，以及与它配对的 Q head 组 |

### Packed Q 为什么不会把请求混在一起？

A 本轮有 3 个 token，B 有 5 个。实际 Q 连续存放，`query_start_loc=[0,3,8]` 标出边界。切块时，每个请求独立起算。

| x | 有效 Q | 在 Packed Q 中的行号 |
|---|---|---|
| 0 | A0～A2 | 0～2 |
| 1 | B0～B3 | 3～6 |
| 2 | B4 | 7 |
| 3 | 无，直接退出 | — |

直接算 `8//4=2` 会漏掉一个块。每个请求至多多出一个尾块，所以可以用下式给启动数量取上界：

```python
total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs
```

这里每个 KV head 启动 4 个 CTA，其中 3 个有效。kernel 用 `resolve_seq_and_query_len()` 定位请求，并检查局部块的起点是否越界。

[源码：启动规模的上界及推导](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_unified_attention.py#L1148-L1159) · [源码：请求与局部 Q 块定位](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_attention_helpers.py#L49-L114)

### 跟踪 B 的第一个 Q 块

取 `x=1, y=1`。该 CTA 负责 B0～B3 的 Q head 4～7，共 16 行 Q。用 `m` 表示 tile 内的行号：

```python
token = 3 + m // 4
head  = 4 + m % 4
```

例如 `m=6` 对应 B1，即 Packed Q 的第 4 行、head 6。下标从 0 开始。该向量第 `d` 个元素相对 `query_ptr` 的偏移为 `4 * query_stride_0 + 6 * query_stride_1 + d`。

这 16 行描述计算的数据量。实际由多少线程协作、各自持有哪些元素，取决于 Triton 的布局。

[源码：Q 的坐标、地址和加载](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_unified_attention.py#L459-L497)

## 4. 同一条 Q 去哪里读 KV？

设 B 已有 20 个历史 token，本轮新增 5 个。B1 位于序列位置 21，在因果注意力下可见位置 0～21。这里要区分两个长度：

- `TILE_SIZE=32`，一次计算尝试处理 32 个 KV 位置。
- `BLOCK_SIZE=16`，一个物理缓存块存放 16 个 token。

假设 B 的 Block Table 是 `[7, 2]`。普通指针路径里，一个计算 tile 可以横跨两个物理块。以读取位置 20 为例：

```python
physical_block = block_table_B[20 // 16]  # 2
offset_in_block = 20 % 16                 # 4
```

Q head 6 共享 KV head 1，所以读取 `V[2, 4, 1, d]`。实际地址按各轴的 stride 计算：

```python
v_offset = 2 * block_stride + 4 * token_stride + 1 * head_stride + d * dim_stride
```

K 同样查表，加载时组织为转置方向，方便计算 QK。[源码：KV 查表、地址计算与加载](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_unified_attention.py#L550-L621)

### 加载 mask 和因果 mask 各管什么？

B 的整段 KV 只有 25 个位置，本轮 tile 却有 32 列。加载时要避免越界，若 head 维度也做了填充，`dim_mask` 同样屏蔽多出的维度。

**能读到的 K 不一定对每条 Q 可见。** 比如位置 22 对 B2 可见，对 B1 却属于未来。即使它已被同一个 CTA 加载，B1 对应的分数也要设为负无穷。仅把 K 填零会得到零分，而 $e^0=1$，它仍会影响 Softmax 分母。

[源码：可见性 mask 与 QK 分数](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_unified_attention.py#L644-L679)

## 5. 输出写回哪一行？

| 计算 | 当前 tile 的矩阵形状 | 归约方向 |
|---|---|---|
| QK | `[16,D] × [D,32] → [16,32]` | head 维度 |
| PV | `[16,32] × [32,D] → [16,D]` | KV 位置 |

多轮 KV 用[在线 Softmax](/posts/flash-attention-2-from-tiles-to-warps/) 更新累加器。最后执行 `acc / L[:, None]`，按取 Q 时的 token 和 head 坐标写回。

回到 `m=6`，结果落在 `output[4, 6, :]`。物理块号 2 只参与 KV 寻址。输出缓冲区由外层 Attention 提前分配，kernel 直接写入，随后合并 head 维交给 Qwen3 的 `o_proj`。

[源码：最终归一化和输出写回](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_unified_attention.py#L781-L819) · [源码：Attention 返回](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L631) · [Qwen3 接输出投影](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/models/qwen3.py#L230-L232)

## 自定义算子参考

- [AI-Infra-Handbook](https://github.com/Allen-C-Guan/AI-Infra-Handbook) · [第 7 章：自定义算子边界与 vllm-ir](https://github.com/Allen-C-Guan/AI-Infra-Handbook/blob/41263cea43178d829e21ec08961c620eafe809fb/compilers/inductor%20in%20vllm%20book/07-%E8%87%AA%E5%AE%9A%E4%B9%89%E7%AE%97%E5%AD%90%E8%BE%B9%E7%95%8C%E4%B8%8Evllm-ir.md)，重点看 §7.2 和 §7.3.1。
- [vLLM：统一 Attention 算子的注册位置](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L870-L874) · [vLLM：direct_register_custom_op 实现](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/utils/torch_utils.py#L1009-L1046)
