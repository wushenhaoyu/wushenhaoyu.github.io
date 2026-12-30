+++
title = 'vLLM 并行推理源码主线｜TP 如何切权重，PP 如何传 hidden states'
date = '2026-12-29T18:00:00+08:00'
draft = false
categories = ['distributed']
tags = ['vLLM', '张量并行', '流水并行', '并行计算']
description = '从 Qwen3 的 QKV、o_proj、Embedding 和 LM Head 出发，串起 vLLM 中 TP 权重切分、通信与 PP stage 执行。'
+++

这篇记录 vLLM 中张量并行（TP）和流水并行（PP）的主线。重点是看清楚两件事：一份模型的权重怎样落到不同 GPU 上，以及不同 Pipeline Stage 怎样把中间 hidden states 传下去。

## 一、先区分 TP 和 PP

```text
TP：同一层由多张 GPU 一起计算
PP：不同 Transformer 层交给不同 GPU stage
```

假设有 4 个 rank，配置为 `TP=2、PP=2`。可以把它画成：

```text
TP group 0: rank 0 ↔ rank 1
TP group 1: rank 2 ↔ rank 3

PP group 0: rank 0 → rank 2
PP group 1: rank 1 → rank 3
```

TP 组负责层内的矩阵切分和通信。PP 组负责层与层之间的 hidden states 传递。

## 二、TP 的入口是并行层

Qwen3 的模型代码不会手写每一行切片代码，而是创建 vLLM 的并行层。例如在 [Qwen3Attention](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3.py) 中：

```python
self.qkv_proj = QKVParallelLinear(
    hidden_size,
    self.head_dim,
    self.total_num_heads,
    self.total_num_kv_heads,
    bias=qkv_bias,
)

self.o_proj = RowParallelLinear(
    self.total_num_heads * self.head_dim,
    hidden_size,
    bias=False,
)
```

传入的仍是完整模型配置。并行层内部读取当前 TP rank 和 TP size，再计算本 rank 的局部形状。

## 三、QKV 是 Column Parallel 的特殊版本

`QKVParallelLinear` 继承自 `StackedColumnParallelLinear`，最终属于 Column Parallel 体系。它沿输出维度切分，并且把 Q、K、V 放在一个 fused 参数中。

以 Qwen3 为例，假设：

```text
Q head = 32
KV head = 8
head_dim = 128
TP = 2
```

每张卡负责：

```text
Q: 16 × 128 = 2048
K:  4 × 128 =  512
V:  4 × 128 =  512
```

本地参数的逻辑布局是：

```text
[ Q_local | K_local | V_local ]
[   2048  |   512   |   512   ]
```

源码中的 `_get_shard_offset_mapping()` 记录这三个区域在本地参数中的起点：

```python
q_offset = 0
k_offset = num_heads * head_size
v_offset = (num_heads + num_kv_heads) * head_size
```

这里的偏移是**写入当前 GPU 本地参数的位置**。

加载权重时，`weight_loader()` 还会根据 `tp_rank` 计算从 checkpoint 的哪里读取。两个位置要区分：

```text
loaded_weight.narrow(...)
    从 checkpoint 取当前 rank 的分片

param_data.narrow(...)
    定位本地 fused 参数中的 Q、K 或 V 区域
```

所以 checkpoint 即使保存为分开的：

```text
q_proj.weight
k_proj.weight
v_proj.weight
```

也可以被分别写进本地的：

```text
qkv_proj.weight = [Q_local | K_local | V_local]
```

如果 checkpoint 自己已经是 fused QKV，vLLM 会先按全局 Q、K、V 边界拆出三段，再进行 rank 分片。

## 四、QKV forward 只产生本 rank 的结果

Qwen3 中调用：

```python
qkv, _ = self.qkv_proj(hidden_states)
```

`QKVParallelLinear` 复用 `ColumnParallelLinear.forward()`。每张卡使用自己的本地权重：

```text
GPU0: hidden_states × [Wq_0 | Wk_0 | Wv_0]
GPU1: hidden_states × [Wq_1 | Wk_1 | Wv_1]
```

由于这里 `gather_output=False`，不会立即 AllGather。每张卡得到自己的本地 QKV：

```text
qkv_local: [Q_local | K_local | V_local]
```

随后 Qwen3 按本地尺寸拆开：

```python
q, k, v = qkv.split(
    [self.q_size, self.kv_size, self.kv_size],
    dim=-1,
)
```

Attention 使用本 rank 的 Q、K、V。KV Cache 和 attention kernel 的细节属于另一条主线，这里只需知道它们消费的是本地 head。

## 五、o_proj 是 Row Parallel 的通信收口

Attention 之后，每张卡只有自己负责的 head 输出：

```text
GPU0: X0 [num_tokens, 2048]
GPU1: X1 [num_tokens, 2048]
```

`o_proj` 的完整输入维度是 4096，Row Parallel 会沿输入维度切权重：

```text
GPU0: W0 [2048, 4096]
GPU1: W1 [2048, 4096]
```

本地计算：

```text
Y0 = X0 × W0
Y1 = X1 × W1
```

源码在 [RowParallelLinear.forward()](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/linear.py) 中：

```python
output_parallel = apply_flattened(
    apply,
    input_parallel,
)

if self.reduce_results and self.tp_size > 1:
    output = tensor_model_parallel_all_reduce(
        output_parallel
    )
```

AllReduce 做的是：

```text
Y = Y0 + Y1
```

所以 Attention 这一段可以记成：

```text
QKV Column Parallel
    ↓
本地 Q/K/V Attention
    ↓
o_proj Row Parallel
    ↓
AllReduce
    ↓
完整 hidden state
```

## 六、Embedding 和 LM Head 也属于 TP

### 6.1 VocabParallelEmbedding

Embedding 权重形状是：

```text
[vocab_size, hidden_size]
```

它沿词表行切分，而不是沿 hidden 维切分：

```text
GPU0: token 0 ~ token V/2
GPU1: token V/2 ~ token V
```

每张卡只查自己的词表分片，不属于本卡的 token 输出置零，最后做 AllReduce：

```text
GPU0: [E2, 0, E4]
GPU1: [0, E8, 0]

AllReduce:
[E2, E8, E4]
```

相关源码是 [`VocabParallelEmbedding`](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/vocab_parallel_embedding.py)。`_get_indices()` 在模型初始化阶段计算每个 rank 的 token 范围，`forward()` 在每次请求时复用这个范围。

### 6.2 ParallelLMHead

`ParallelLMHead` 继承 `VocabParallelEmbedding`，但用途相反：

```text
Embedding：token id → hidden vector
LM Head：hidden vector → vocab logits
```

每张卡用本地词表权重计算：

```text
local_logits0: [num_tokens, vocab_size / TP]
local_logits1: [num_tokens, vocab_size / TP]
```

普通路径会在 logits processor 中汇总完整 logits。特定优化路径可以保留 local logits，在每张卡本地先做 argmax 或 top-k，只交换少量候选。

## 七、PP 从哪里开始

Qwen3 使用 `make_layers()` 创建 decoder layers：

```python
self.start_layer, self.end_layer, self.layers = make_layers(
    config.num_hidden_layers,
    lambda prefix: self.decoder_layer_type(...),
    prefix=f"{prefix}.layers",
)
```

`make_layers()` 根据当前 PP rank 和 PP size 计算层范围。因此每个 stage 的 `self.layers` 只包含本 stage 负责的层。

例如 28 层、PP=2：

```text
rank 0: layers 0 ~ 13
rank 1: layers 14 ~ 27
```

## 八、PP 如何嵌入 execute_model

真正的 PP 接收和发送在 `GPUWorker.execute_model()` 中，而不是 `GPUModelRunner` 自己包办全部通信。

源码入口是 [`gpu_worker.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu_worker.py)：

```python
if forward_pass and not get_pp_group().is_first_rank:
    intermediate_tensors = get_pp_group().irecv_tensor_dict(...)
```

非 first rank 先接收前一个 stage 的中间 Tensor。随后所有 rank 都调用：

```python
output = self.model_runner.execute_model(
    scheduler_output,
    intermediate_tensors,
)
```

非 last rank 执行完本地层后得到 `IntermediateTensors`，再发送给下一个 stage：

```python
handles = get_pp_group().isend_tensor_dict(
    output.tensors,
    all_gather_group=get_tp_group(),
)
```

last rank 不再发送中间 Tensor，而是返回最终的 `ModelRunnerOutput`。

PP=2 时，一次 batch 的流程是：

```text
rank 0:
    输入 → layers 0~13 → send hidden states
                              ↓
rank 1:
    recv hidden states → layers 14~27 → norm → LM Head → output
```

连续多个 batch 时，rank 0 可以继续提交后续 batch，rank 1 处理已经收到的前一个 batch。这样才能形成流水。只有一个 batch 时，rank 1 必须等 rank 0 发送完成，这部分等待就是 pipeline bubble 的来源。

## 九、EngineCore、Executor 和 Worker 的关系

PP 的执行还要经过 Executor。三者职责不同：

```text
EngineCore
    负责调度，并等待最终输出

MultiprocExecutor
    负责把 RPC 发给多个 Worker 进程

WorkerProc
    从 rpc_broadcast_mq 取任务

GPUWorker
    执行 PP 接收、ModelRunner、PP 发送

GPUModelRunner
    执行当前 stage 的模型层
```

一次 `execute_model()` 的源码主线：

```text
EngineCore.step()
    ↓
MultiprocExecutor.execute_model(non_block=True)
    ↓
collective_rpc()
    ↓
rpc_broadcast_mq.enqueue()
    ↓
WorkerProc.worker_busy_loop()
    ↓
rpc_broadcast_mq.dequeue()
    ↓
_execute_worker_rpc()
    ↓
GPUWorker.execute_model()
    ├── PP recv
    ├── GPUModelRunner.execute_model()
    └── PP send
    ↓
last PP rank 写入 response queue
    ↓
FutureWrapper.result()
    ↓
EngineCore 得到 ModelRunnerOutput
```

这里的 Future 在 Worker 开始执行前就创建了。它保存的是如何从 response queue 取结果的函数。Worker 完成后把结果写入 response queue，`FutureWrapper.result()` 再取出结果并调用 `set_result()`。

## 十、最后的记忆框架

```text
TP 看一层内部：
    权重怎么切
    每卡怎么算
    在哪里 AllReduce / AllGather

PP 看层之间：
    每个 stage 有哪些层
    hidden states 怎么传
    谁接收、谁发送、谁输出

Qwen3 Attention：
    QKVParallelLinear → 本地 Q/K/V
    Attention          → 本地 head 计算
    RowParallel o_proj → AllReduce

完整执行：
    EngineCore → Executor → Worker → ModelRunner
```
