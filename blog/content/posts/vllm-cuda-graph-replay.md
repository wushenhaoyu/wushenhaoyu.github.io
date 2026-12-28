+++
title = 'vLLM 如何重放 CUDA Graph？从真实请求到固定显存地址'
date = '2026-12-15T16:00:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', 'CUDA Graph', 'CUDA']
description = '跟着三个请求看 vLLM 怎样选档、重排 token、处理 Padding，以及 FULL 和 PIECEWISE 各在哪里调用 replay()。'
+++

[上一篇讲 Capture](/posts/vllm-cuda-graph-capture/)，我们看到 vLLM 用模拟输入录好了图。到了真实推理，FULL 路径只剩这样一行调用。

```python
model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
```

**只传了档位，没传 input_ids，GPU 怎么知道这次该算哪些 token？**

想象捕获时，Embedding 的输入指针指向一段固定显存 X。连续两轮都选中了同一张图，第一轮把 token 217 写进 X，第二轮把 918 写进 X。图里保留的是指向 X 的地址，所以第二次查的是词表第 918 行。若只把 Python 变量改指向另一个张量 Y，图里的地址仍是 X。

**真实工作分成两段。** 回放前，ModelRunner 要把数据送到 X。回放时，已经录好的 GPU 操作从 X 开始执行。下面这三种“位置”正好串起数据准备阶段。

```text
请求 B 的持久槽位 2 → 本批排在第 0 个请求 → 把 217 写到固定输入的第 0 行
```

请求在下一批可能换顺序。固定的是缓冲区地址，哪条请求占第 0 行可以变。

## 1. 从 execute_model() 找到三步

沿用上篇的教学配置。源码固定在 vLLM `8c17e469`，单卡 Qwen3，关闭投机解码、LoRA 和微批，使用 `FULL_AND_PIECEWISE` 和默认编译分段路径。下文的档位是为了方便手算而显式设置的。

- D1、D2、D4、D8 是 FULL 档，每条请求本轮算 1 个 token。
- P128、P256、P512 是 PIECEWISE 档，按本轮 token 总数选。P 代表 PIECEWISE。

```text
EngineCore
└── Executor.execute_model()
    └── Worker.execute_model()
        └── GPUModelRunner.execute_model()
            ├── gather_batch_req_state()   整理本轮请求
            ├── dispatch_cg_and_sync_dp()  选择档位
            ├── prepare_inputs()           写入 token 和位置
            ├── prepare_attn()             准备 KV 块表和写入位置
            ├── model_state.prepare_attn() 准备后端元数据
            └── 执行模型
                ├── FULL       整图重放
                ├── PIECEWISE  片段重放与图外计算交替执行
                └── NONE       本轮不用 CUDA Graph
```

源码 · [批次整理与选档](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1901-L1966) · [模型执行分支](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2171-L2221)

## 2. 选档之前，先分清三个下标

假设调度器这轮给 A 分配 3 个 token，B 分配 1 个，C 分配 2 个。Worker 已经登记了三个请求。已计算进度均取本轮开始前的值。

| 请求 | 持久槽位 | Prefill 总长度 | 已计算 | 本轮任务 |
|---|---:|---:|---:|---|
| A | 5 | 5 | 2 | 算完 Prompt 剩下的 3 个 token |
| B | 2 | 16 | 16 | 输入上一轮采样出的 217 |
| C | 7 | 6 | 0 | 先算 Prompt 的前 2 个 token |

`SchedulerOutput` 以请求 ID 表达任务，Worker 的 `req_states` 用持久槽位保存历史。到了 `gather_batch_req_state()`，又多了一个下标，表示请求在**本轮 batch 里排第几**。

```python
# SchedulerOutput 中的任务
num_scheduled_tokens = {"A": 3, "B": 1, "C": 2}

# RequestState 中已有的映射
req_id_to_index = {"A": 5, "B": 2, "C": 7}

# 下面用列表展示本轮 BatchReqState 的关键字段
req_ids              = ["B", "C", "A"]
num_scheduled_tokens = [  1,   2,   3]
idx_mapping_np       = [  2,   7,   5]
```

为什么 B 排第一？在这个无投机解码的例子里，`sort_batch_req_ids()` 优先排列本轮 Query 长度为 1 的请求，其余按长度升序排列。调度器给每条请求分配的工作量保持不变。

看 A 就能分清这些下标。它的 ID 是 `"A"`，在本轮排第 3，所以下标是 2。用 `idx_mapping_np[2]` 查到 5，才知道去持久状态表的第 5 行读它的历史。

源码 · [RequestState](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/states.py#L10-L85) · [排序规则](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2669-L2681) · [收集本轮状态](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1429-L1445)

## 3. 为什么这个混合批次只选 P128？

ModelRunner 先逐个请求判断 Prefill 进度，再判断整批能否使用 Decode 专用图。

```python
# 本轮顺序始终是 B、C、A
prefill_len_np = np.array([16, 6, 5])
num_computed_prefill_tokens_np = np.array([16, 0, 2])

is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
# [False, True, True]
```

C 和 A 还在 Prefill，本轮各算 2、3 个 token。这一批的 `uniform_tok_count` 为 `None`。进入 `dispatch()` 后，只查通用候选表。6 个 token 落在最小的 P128 档内。

对照另一轮，假设 A、B、C 都已经完成 Prefill，各自 Decode 一个 token。此时 `uniform_tok_count=1`，管理器会把专用候选插到通用候选之前。

| 批次 | 本轮 token 数 | 按顺序检查的候选 | 选中的档位 |
|---|---:|---|---|
| 当前混合批次 | 6 | P128 | PIECEWISE，128 个 token |
| 后续纯 Decode | 3 | D4、P128 | FULL，4 个请求、4 个 token |

这里的 `dispatch()` 每轮只返回一个 `batch_desc`。混合批次里的 B 也跟着整批走 P128。后面即使重放多张子图，也是同一批数据依次经过不同计算片段。

有个容易漏掉的例外。已有上下文、这次只追加 1 个 Prompt token 的请求，在未启用 PCP 等条件下可以按 Decode 形状执行。它仍从 Prompt 取输入。**请求处于哪个阶段，和整批能用哪种图，是两个判断。**

源码 · [Decode 资格](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1462-L1492) · [dispatch 查表](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L561-L605)

## 4. 把本轮数据写到 Capture 用过的地址

回到开头的问题。Capture 时，管理器从 ModelRunner 传来的 `input_buffers` 取切片。

```python
# Capture，摘自 create_forward_fn() 组装的 model_inputs
"input_ids": input_buffers.input_ids[:num_tokens],
"positions": input_buffers.positions[:num_tokens],
```

切片与原 Tensor 共用底层存储。现在进入 `prepare_inputs()`，看同一块内存里的内容怎样变成 B、C、A 的数据。

### 4.1 先确定每个请求往哪里写

CPU 对本轮计算量 `[1, 2, 3]` 求前缀和，开头补 0，得到有效边界 `[0, 1, 3, 6]`。随后把边界表复制到已有的 GPU 缓冲区。

```python
query_start_loc = self.input_buffers.query_start_loc
async_tensor_h2d(query_start_loc_np, out=query_start_loc)
```

这次 H2D 搬的是整数索引。相邻两个整数决定一个请求的写入区间。

| 请求 | 数据来源 | 写入 input_ids | 写入的 token |
|---|---|---|---|
| B | 槽位 2 的 last_sampled_tokens | `[0:1]` | 217 |
| C | `all_token_ids[7, 0:2]` | `[1:3]` | 301、302 |
| A | `all_token_ids[5, 2:5]` | `[3:6]` | 103、104、105 |

A 最能说明问题。**从第 2 列开始读**，因为它已经算过两个 token。**从下标 3 开始写**，因为排在前面的 B 和 C 一共占了三个位置。

### 4.2 再填入 token 和位置

`prepare_prefill_inputs()` 从请求历史中取出 C 和 A 的 Prompt 片段。随后 `prepare_pos_seq_lens()` 生成位置与有效序列长度。最后 `combine_sampled_and_draft_tokens()` 填入 B 的采样结果，并生成后续采样需要的索引。

```text
本轮下标                 0     1    2     3    4    5
所属请求                 B     C    C     A    A    A
Prefill 写入之后         ·    301  302   103  104  105
Decode 写入之后        217   301  302   103  104  105
positions               16     0    1     2    3    4
```

上面只画了 6 个有效位置。P128 的模型输入视图长 128，实际请求数仍是 3。`seq_lens` 按请求排列，所以只有三个有效值 `[17, 2, 5]`。

这里的重排由 GPU kernel 执行。普通配置下，体积较大的 `all_token_ids` 默认可通过 UVA 访问主机内存，看到 `.gpu` 也不能断定源数据全在显存。最终写入的是 ModelRunner 持有的 GPU 输入缓冲区。

源码 · [Capture 取输入](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L743-L766) · [准备真实输入](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1566-L1628) · [返回缓冲区切片](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1655-L1684)

### 4.3 多出来的位置会写坏 KV Cache 吗？

`prepare_inputs()` 后紧跟着两个同名方法，先看它们各自交出什么。

```python
block_tables, slot_mappings = self.prepare_attn(input_batch)

attn_metadata = self.model_state.prepare_attn(
    input_batch, batch_desc.cg_mode, block_tables,
    slot_mappings, attn_groups, self.kv_cache_config,
    # 省略捕获相关参数
)
```

第一个方法将每个请求的物理块编号按 batch 顺序排好，再为本轮每个 token 计算 KV 写入位置。第二个方法让 Attention 后端据此准备本轮元数据。对 P128 来说，真实 token 只有 6 个，从下标 6 开始，多余的写入位置都会标成 `-1`。

再看对照批次 D4。三个 Decode 请求各算一个 token，图需要四行。假设这时它们的历史长度分别为 100、500、1000。

| 字段 | D4 使用的内容 | 第四行的含义 |
|---|---|---|
| `query_start_loc` | `[0, 1, 2, 3, 3]` | 起点和终点都是 3，Query 长度为 0 |
| `seq_lens` | `[101, 501, 1001, 0]` | 有效序列长度为 0 |
| `block_tables` | 三行真实块表，第四行清零 | 没有对应的真实请求 |
| `slot_mappings` | 三个有效位置，第四个为 -1 | 跳过 KV 写入 |

这也解释了为什么没有看到代码把所有输入补成 0。图里部分算子仍会处理补齐的行，Attention 依靠有效长度和写入位置识别哪些数据属于真实请求。Padding 仍有计算成本，例子里用 128 档容纳 6 个 token 只是为了展示机制。

源码 · [准备块表和写入位置](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1701-L1721) · [Padding 处理](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/block_table.py#L309-L388) · [准备 Attention 元数据](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2064-L2091)

## 5. 两条路径在哪里调用 replay()？

输入准备到这里结束。接下来顺着 `execute_model()` 里的分支找真正执行 `.replay()` 的对象。

```text
GPUModelRunner.execute_model()
├── FULL
│   └── ModelCudaGraphManager.run_fullgraph()
│       └── CudaGraphManager.run_fullgraph()
│           └── self.graphs[desc].replay()
└── PIECEWISE（默认编译分段路径）
    └── set_forward_context(...)
        └── run_pw_graph()
            └── model(**model_inputs)
                └── 每个片段的 CUDAGraphWrapper
                    └── entry.cudagraph.replay()
```

### 5.1 FULL：D4 为什么只传一个描述符？

```python
# 父类 CudaGraphManager.run_fullgraph()
self.graphs[desc].replay()

# 回到子类 ModelCudaGraphManager.run_fullgraph()，单卡普通输出
hidden_states = self.hidden_states[:desc.num_tokens]
return hidden_states
```

捕获 D4 时，模型前向读取的输入地址、Attention 使用的相关缓冲区地址，以及最后把输出写进 `self.hidden_states` 的 GPU 操作，都已录入图。重放之前更新好内容，管理器就能用 D4 找图并提交执行。这里无需重新执行 Python 层的 Attention 调用，也就看不到外层再套一次 `set_forward_context()`。

返回的是管理器输出缓冲区的前四行。后续采样通过 `input_batch.logits_indices` 选取真实请求需要的行，这一例只取前三行。

源码 · [父类重放](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L607-L620) · [子类取输出](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L861-L874) · [采样选行](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1748-L1768)

### 5.2 PIECEWISE：P128 为什么又调用了 model()？

回到 B、C、A 的混合批次。ModelRunner 把本轮的 Attention 元数据、执行模式和精简的 `BatchDescriptor(num_tokens=128, num_active_loras=0)` 放入 `ForwardContext`。跟进 `run_pw_graph()` 就会看到这句。

```python
if not self.use_breakable_cg:
    return model(**model_inputs)
```

继续沿模型走到一个被包装的计算片段。这个片段的 Wrapper 从上下文里读出 P128 档位，在自己的缓存里找到捕获过的条目。

```python
# CUDAGraphWrapper.__call__()，仅展示已捕获的命中路径
forward_context = get_forward_context()
batch_descriptor = forward_context.batch_descriptor
entry = self.concrete_cudagraph_entries[batch_descriptor]
entry.cudagraph.replay()
return entry.output
```

片段输出交给下游。遇到作为切分点的 Attention，模型用本轮元数据处理三条请求各自的 KV。再往下，另一个 Wrapper 用同一个 P128 描述符查自己的图。**整批只选了一次档，但模型中可以有多个片段分别重放。**

源码 · [进入分段路径](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2182-L2219) · [run_pw_graph](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L633-L639) · [Wrapper 查表](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/compilation/cuda_graph.py#L240-L266) · [片段重放与输出](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/compilation/cuda_graph.py#L353-L358)

## 6. 回放之后，结果交给谁？

两条路径都把结果交回 `execute_model()`。单卡普通文本生成时，ModelRunner 将 `hidden_states` 和本轮 `input_batch` 一起保存在 `ExecuteModelState` 中，供后续采样使用。

回头读源码时，可以沿着三个问题定位。**选哪张图**看 `dispatch()`，**图读到了什么**看 `prepare_inputs()` 和两个 `prepare_attn()`，**谁保管图和输出**则看 FULL 的管理器或 PIECEWISE 的片段 Wrapper。

源码 · [两条路径汇合并保存执行状态](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L2221-L2254)
