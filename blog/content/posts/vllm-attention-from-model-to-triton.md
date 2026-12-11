+++
title = 'vLLM Attention：从模型调用到 Triton 分块'
date = '2026-12-11T14:18:13+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', 'Attention', 'Triton', 'CUDA']
description = '串清 Attention、backend、impl 和 ForwardContext，再用 CUDA block 的视角理解 GQA 的 Q 分块。'
+++

读这段源码时，最容易混淆的不是 Attention 公式，而是：为什么有这么多层 Attention？为什么已经有对象，还要按名字找一次？

这篇记录我们已经走过的主线。以 Qwen3 和 Triton 后端为例，先不展开量化、投机解码和特殊模型。Triton 是本文选取的后端，不代表 H100 上默认一定选它。

源码链接固定到 vLLM 提交 `8c17e469`，避免后续代码变化后链接对不上。

## 1. 先分清三个对象

[Qwen3Attention](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/models/qwen3.py#L201) 内部创建了一个 vLLM 的 `Attention` 对象：

```python
self.attn = Attention(...)
```

关系可以这样看：

```text
Qwen3Attention
  ├── qkv_proj：生成 Q、K、V
  ├── Q/K norm、RoPE 等处理
  ├── attn：vLLM Attention 对象
  │     └── impl：选定后端的实现对象
  └── o_proj：输出投影
```

正常生成路径里，模型执行到 `self.attn(q, k, v)`，就进入 vLLM 的 `Attention.forward()`。QKV 投影和输出投影不属于这个 vLLM Attention 对象。

## 2. backend 负责选实现，impl 负责执行

在 [Attention 初始化](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L383) 中，可以抓住三句：

```python
self.attn_backend = get_attn_backend(...)
impl_cls = self.attn_backend.get_impl_cls()
self.impl = impl_cls(...)
```

| 名字 | Triton 示例 | 作用 |
|---|---|---|
| backend | `TritonAttentionBackend` 类 | 声明支持的精度、head size 等能力，提供实现类、metadata 构建器类 |
| impl | `TritonAttentionImpl` 实例 | 保存这一层的配置，提供执行 Attention 和更新 KV 的具体方法 |

[选择器](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/selector.py#L111) 综合配置和层的要求，再交给当前硬件平台选择。配置可以指定后端，也可以让平台自动选。

每层通常在模型初始化时创建自己的 Attention 和 impl，后续各轮推理反复使用。每轮变化的是输入、metadata 和缓存内容。

## 3. 为什么已有 self，还要按层名查回来？

[Attention.forward()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L537) 没有直接一路调用 `self.impl.forward()`。在 CUDA 的这条路径中，它通过注册的自定义算子：

```python
torch.ops.vllm.unified_attention_with_output(...)
```

主要目的是给 `torch.compile` 一个明确边界：**图里记录一次 Attention 调用，不继续追踪其内部 Python 实现。**

如果直接调用普通 Python 方法 `self.impl.forward()`，方法调用本身不构成这种边界，编译器可能继续进入后端内部追踪。

这里的“不透明”只针对编译器，不代表 Attention 内部只有一个 GPU kernel。

算子接口传的是 Q/K/V、输出缓冲区和层标识等，没有直接传 Attention 对象。因此实际执行这个算子时，要根据层名找回原对象：

```text
Attention.forward()
  → 已注册的统一算子入口
    → 按层名找回同一个 Attention 对象
      → 调用它的 impl.forward()
```

登记发生在 [Attention 初始化阶段](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L485)：

```python
compilation_config.static_forward_context[prefix] = self
```

这个字典保存“层名 → Attention 对象”。它属于当前配置，各 Worker 进程维护自己的对象，并不是跨进程共享表。

## 4. ForwardContext 把 ModelRunner 和 Attention 接起来

ModelRunner 在模型执行前，先准备本轮的 metadata，再[设置当前上下文](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2188)。省略无关分支后：

```python
with set_forward_context(attn_metadata, vllm_config, ...):
    model_output = model(**model_inputs)
```

[ForwardContext 的创建和设置](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/forward_context.py#L226) 可以理解成：创建一个容器，赋给当前上下文变量；退出 `with` 后恢复旧值。

```text
ForwardContext
  ├── attn_metadata：层名 → 本轮 metadata
  ├── no_compile_layers：层名 → Attention 对象
  └── slot_mapping：层名 → 本轮 KV 写入位置
```

因此，[get_attention_context(layer_name)](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L753) 能一次取回：

```python
attn_metadata, attn_layer, kv_cache, layer_slot_mapping
```

| 返回值 | 用途 |
|---|---|
| `attn_metadata` | 本轮怎么算：请求边界、序列长度、Block Table 等 |
| `attn_layer` | 当前层的 Attention 对象，里面持有 impl |
| `kv_cache` | 当前层实际存储 K/V 的 Tensor |
| `layer_slot_mapping` | 本轮新 K/V 应写到哪些缓存槽位 |

metadata 不是完整 Request，也不是 KV 数据本身，而是为本轮 Attention 整理的辅助信息。具体结构由后端决定，这里先不展开。

## 5. Triton impl.forward：整理好，再转交

进入 [TritonAttentionImpl.forward()](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/backends/triton_attn.py#L592)，普通 decoder 路径主要做三件事：

1. 从 KV Cache 取得 K、V 视图。
2. 从 metadata 取出请求边界、长度、Block Table 等参数。
3. 调用 Triton 的计算入口。

普通非量化路径里的缓存形状整理是：

```text
kv_cache：
[num_blocks, num_kv_heads, block_size, 2 × head_size]

transpose 后：
[num_blocks, block_size, num_kv_heads, 2 × head_size]

沿最后一维 split 后，key_cache 和 value_cache 分别是：
[num_blocks, block_size, num_kv_heads, head_size]
```

`kv_cache` 是 GPU 上的 PyTorch Tensor。这些 transpose、split 得到的是共享存储的视图，不是复制整份缓存。

在这个 Triton decoder 路径里，新 K/V 已由前面的独立缓存更新入口写入。这里计算使用的是**本轮 Q 和缓存中的 K/V**。

## 6. 两个 unified，不是同一个入口

这两个函数名很容易混：

| 函数 | 所处位置 | 负责什么 |
|---|---|---|
| `unified_attention_with_output()` | vLLM Attention 层 | 统一封装，找上下文并调用选定的 impl |
| `unified_attention()` | Triton Attention ops | 安排执行参数，启动 Triton kernel |

链路是：

```text
Qwen3Attention.forward()
  → Attention.forward()
  → unified_attention_with_output()
  → TritonAttentionImpl.forward()
  → unified_attention()
  → Triton kernel
```

换成 FlashAttention 或 FlashInfer 后端，会走对应 impl 的计算路径，不会因为名字有 unified 就最终都进入这个 Triton 函数。

## 7. 用 CUDA block 理解 Triton 的 Q 分块

现在进入 [Triton 计算入口的分块配置](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_unified_attention.py#L1082)。先看每个 program 负责哪些 Q，不讨论线程布局。普通 CUDA 执行模型下，可以把一个 Triton program 对应到一个 CUDA thread block 来理解。

假设 GQA 配置是：

```text
16 个 Q head，4 个 KV head
每 4 个 Q head 共用一个 KV head
```

源码先计算：

```python
num_queries_per_kv = num_query_heads // num_kv_heads  # 4
BLOCK_M = 16
BLOCK_Q = BLOCK_M // num_queries_per_kv              # 4
```

固定一个请求、KV head 0，考虑一个处理连续 4 个 Q token 的 program。它负责：

| | Q head 0 | Q head 1 | Q head 2 | Q head 3 |
|---|---|---|---|---|
| token 0 | 一行 Q | 一行 Q | 一行 Q | 一行 Q |
| token 1 | 一行 Q | 一行 Q | 一行 Q | 一行 Q |
| token 2 | 一行 Q | 一行 Q | 一行 Q | 一行 Q |
| token 3 | 一行 Q | 一行 Q | 一行 Q | 一行 Q |

每格是一条长度为 `head_size` 的 Q 向量，因此总计 16 行。它们都使用 KV head 0，读取的 K/V 可以在这个 program 内复用。

```text
BLOCK_Q = 4：沿 token 方向处理 4 个位置
GQA 比例 = 4：每个位置处理 4 个 Q head
BLOCK_M = 16：合计 16 行 Q 向量
```

这里比“固定一个 Q head，再划分 Q token”多了一步：**把共享 KV head 的多个 Q head 也放进同一个 Q tile。**

`BLOCK_M` 不等于线程数，也不等于 warp 数；这些 Q 元素如何分给线程，要继续看 kernel 和编译器布局。以上是这一配置下的示例，实际参数会随 GQA 比例、硬件及调优分支变化。KV 方向还可能分段，这里尚未展开。

下面沿普通非量化、2D（不拆分 KV）的路径，继续看 Q/K/V 如何加载，结果如何写回。Tensor Descriptor 等特殊加载分支先不展开。

## 8. 先分清一个 CUDA block 负责什么

启动 grid 的两个方向是：

```python
grid = (total_num_q_blocks, num_kv_heads)
```

| 方向 | CUDA 类比 | 决定什么 |
|---|---|---|
| `tl.program_id(0)` | `blockIdx.x` | 所属请求及请求内的 Q token 块 |
| `tl.program_id(1)` | `blockIdx.y` | KV head，以及共享它的 Q head 组 |

沿用上一节的配置，假设某个 CTA 负责请求 A 的 token 4～7、KV head 1。它处理的就是这 4 个 token 的 Q head 4～7，共 16 条 Q。固定这些 Q，循环读取请求 A 的 KV head 1，最终写出对应的 16 条输出向量。

**这里的 CUDA block 是计算单元，KV Cache 的物理 block 是存储单元，两者不是一回事。**

### 为什么 Q 方向的启动数量要加请求数？

Packed Q 把各请求的 Q token 拼在一起，但每个请求仍需要独立切块。例如 A 有 3 个 Q token，B 有 5 个，`BLOCK_Q=4`：

```text
A：[A0 A1 A2 --]
B：[B0 B1 B2 B3] [B4 -- -- --]
```

共需 3 个有效 Q 块。`--` 是 tile 内无效的位置，不是在 Packed Tensor 里真的插入 token。

只算总 token 数整除会得到 `8 // 4 = 2`，不够。因此源码使用一个便宜的上界：

```python
total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs
```

本例启动 4 个 Q 方向的 program。每个请求最多预留一个额外块，保证数量够用；多出的空 program 在 kernel 中检查后退出。这只是在计算启动规模，还没做 Attention。

[源码：启动规模的上界及推导](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_unified_attention.py#L1148-L1159)

随后 `resolve_seq_and_query_len()` 根据全局 Q 块编号，找出所属请求、请求内块编号、Packed Q 起点、本轮 Q 长度和 KV 长度。没有有效 Q 的 CTA 直接退出。

[源码：请求与局部 Q 块定位](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_attention_helpers.py#L49-L114)

## 9. Q：先算地址，再加载

```python
offs_m = tl.arange(0, BLOCK_M)
```

`offs_m` 是 tile 中的数据行编号，不是 thread 编号。16 行依次对应“4 个 token × 每个 token 的 4 个 Q head”。

```python
query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
```

除法选 token，取模选组内 head。再加请求在 Packed Q 中的起点，得到全局 token 下标。

对单个元素来说，地址计算就是 CUDA 中熟悉的形式：

```cuda
// 地址公式示意
q_offset = global_token * token_stride + q_head * head_stride + d;
```

源码利用广播一次算整个 tile：

```python
query_offset = (
    query_offset_0[:, None] * query_stride_0
    + query_offset_1[:, None] * query_stride_1
    + offs_d[None, :]
)
Q = tl.load(query_ptr + query_offset, mask=..., other=0.0)
```

`query_ptr` 是 Q Tensor 的起始指针。`query_offset` 装的是元素偏移，不是 Q 数值；`tl.load()` 才读取数据。

Triton 描述整个 tile 的运算，再由编译器安排元素在线程和 warp 中的分布。`tl.arange(0, 16)` 不代表启动 16 个线程，加载出的 Q 也不是显式声明的 shared memory 数组。

[源码：Q 的坐标、地址和加载](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_unified_attention.py#L459-L497)

## 10. KV：先查物理块，再算地址

Q 加载后保持不变，KV 沿 token 方向循环加载：

```python
for j in range(loop_lo, loop_hi):
    seq_offset = j * TILE_SIZE + offs_t
```

这里有两个不同的大小：

| 参数 | 含义 |
|---|---|
| `TILE_SIZE` | 每轮计算处理多少个 KV token |
| `BLOCK_SIZE` | 每个物理 KV Cache block 存多少个 token |

它们都不是 CUDA 线程数，也不必相等。普通指针加载路径中，一个计算 tile 可以跨多个物理缓存块。

假设 `TILE_SIZE=32`、`BLOCK_SIZE=16`，当前请求的 Block Table 为 `[7, 2, 9, ...]`。第 0 轮要读位置 0～31：

```python
physical_block_idx = tl.load(
    block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
)
```

其中 `block_table_offset` 定位当前请求在表中的那一行。这次 load 读出来的是块编号：

```text
位置 0～15  → 逻辑块 0 → 物理块 7
位置 16～31 → 逻辑块 1 → 物理块 2
```

然后用取模确定块内位置。比如请求内 KV 位置 20：

```text
20 // 16 = 1 → 查表得到物理块 2
20 % 16  = 4 → 物理块内部的位置 4
```

V Cache 的逻辑形状是 `[物理块, 块内token, KV head, D]`。所以对单个元素来说：

```cuda
// 地址公式示意
v_offset = physical_block * block_stride
         + offset_in_block * token_stride
         + kv_head * head_stride
         + d * dim_stride;
```

源码将它扩展成二维偏移表，再用 `tl.load()` 读数值。K 同理，只是把加载 tile 的方向组织成便于 QK 乘法的形式：

```text
Q：      [BLOCK_M, D]
K_load： [D, TILE_SIZE]
V_load： [TILE_SIZE, D]
```

[源码：KV 查表、地址计算与加载](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_unified_attention.py#L550-L621)

不同请求的 KV 长度不同，CTA 的循环次数也可以不同。这不是 warp 内分支发散，但可能造成 CTA 工作量不均。后面的 Split-KV 路径会把 KV 区间进一步拆给多个 CTA，再归并；这里先不展开。

## 11. 两类 mask，作用不同

**加载 mask：控制哪些地址可以读取。**

```python
V_load = tl.load(
    value_cache_ptr + v_offset,
    mask=dim_mask[None, :] & tile_mask[:, None],
    other=0.0,
)
```

- `tile_mask`：屏蔽超出本轮有效读取上界的 KV token。
- `dim_mask`：屏蔽 head dimension 的额外填充位置。

例如真实 D=96，kernel 用 128 维 tile：真实 96 维全部保留，额外 32 个位置不读显存、填零。**没有丢掉真实维度，也不表示填充位置完全不消耗计算。** 如果 D 本来就是 128，就没有这部分填充。

**Attention mask：控制某条 Q 可以关注哪些 K。**

加载好数据后先算 QK，再把不可见位置的分数设成负无穷：

```python
S += score_scale * tl.dot(Q, K)
S = tl.where(valid_query_mask & seq_mask, S, float("-inf"))
```

例如 causal attention 不允许看到未来 token。后面 `exp(-inf)=0`，这些位置不会贡献到输出。K 被加载进来，不代表 tile 中每条 Q 都能关注它。

[源码：可见性 mask 与 QK 分数](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_unified_attention.py#L644-L679)

## 12. 在线 Softmax 后，output 怎么出去？

每轮的核心计算仍是熟悉的 FlashAttention：

```text
QK 分数 → mask → 在线 Softmax → 累加 P × V
```

对于当前示例，一轮矩阵形状是：

```text
QK：[16, D] × [D, 32] → [16, 32]
PV：[16, 32] × [32, D] → [16, D]
```

过程中维护每行最大值 M、归一化累计量 L、输出累加器 acc。新最大值出现时，要对旧累计量做缩放；不能把每个 tile 独立 Softmax 后的输出直接相加。

遍历完 KV，普通 2D 路径做最终归一化：

```python
acc = acc / L[:, None]
```

再按原来的 token、head 坐标写回：

```python
output_offset = (
    query_offset_0[:, None] * output_stride_0
    + query_offset_1[:, None] * output_stride_1
    + offs_d[None, :]
)
tl.store(output_ptr + output_offset, acc, mask=...)
```

**从哪个 token、哪个 head 取 Q，就把结果写到 output 对应的位置。** 维度 mask 也保证只写真实 D 维。

[源码：最终归一化和输出写回](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/attention/ops/triton_unified_attention.py#L781-L819)

这个 output 在最外面的 `Attention.forward()` 中就已经分配好了，一路传到 kernel：

```text
Attention.forward() 的 output Tensor
  → impl.forward(output=output)
  → unified_attention(out=output)
  → kernel 的 output_ptr
```

kernel 直接写这份 GPU 存储，不需要逐层复制结果回来。随后 `Attention.forward()` 把 head 维合并：

```python
return output.view(-1, hidden_size)
```

即 `[num_tokens, num_heads, D]` 变为 `[num_tokens, num_heads × D]`。回到 Qwen3，继续做输出投影：

```python
attn_output = self.attn(q, k, v)
output, _ = self.o_proj(attn_output)
```

[源码：Attention 返回](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L631) · [Qwen3 接输出投影](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/models/qwen3.py#L230-L232)

到这里，这次 Attention 的输入、缓存寻址、计算和输出就接上了。结果仍在 GPU 上，继续交给模型后面的层，不是在这里传回 CPU。

## 相关链接与参考

这次学习中，“为什么不直接调用 `impl.forward()`，而要经过自定义算子入口”这个问题，是借助 **AI-Infra-Handbook** 中关于不透明算子边界的解释才串清楚的。这里记录来源，方便以后回看；具体调用和字段仍以本文链接的 vLLM 源码版本为准。

- [AI-Infra-Handbook](https://github.com/Allen-C-Guan/AI-Infra-Handbook)：涵盖模型、推理系统和编译器的中文学习资料。
- [第 7 章：自定义算子边界与 vllm-ir](https://github.com/Allen-C-Guan/AI-Infra-Handbook/blob/41263cea43178d829e21ec08961c620eafe809fb/compilers/inductor%20in%20vllm%20book/07-%E8%87%AA%E5%AE%9A%E4%B9%89%E7%AE%97%E5%AD%90%E8%BE%B9%E7%95%8C%E4%B8%8Evllm-ir.md)：重点看 §7.2 和 §7.3.1，解释 Attention 为什么要对编译器保持不透明，以及运行时如何通过 ForwardContext 取回所需信息。链接固定到本次阅读版本。
- [vLLM：统一 Attention 算子的注册位置](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L870-L874)：对应正文里“注册成自定义算子”的实际代码。
- [vLLM：direct_register_custom_op 实现](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/utils/torch_utils.py#L1009-L1046)：继续追踪算子签名如何生成，以及如何绑定执行函数。
