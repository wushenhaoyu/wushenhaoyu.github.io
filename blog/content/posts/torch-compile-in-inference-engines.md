+++
title = 'torch.compile 在推理引擎里做什么？从 FX 图到分段执行'
date = '2026-12-11T14:31:55+08:00'
draft = false
categories = ['compilers']
tags = ['PyTorch', 'torch.compile', 'vLLM', 'SGLang']
description = '用一次断图实验区分 Dynamo 捕获、算子边界、引擎切图与 CUDA Graph 重放。'
+++

**看到一段模型代码，先分清三种“图”各自保留了什么。** 例如一层里有矩阵乘、加偏置和激活。它们在 Python 里写成三步，到 GPU 上可能只剩两次 kernel 启动。

| 在哪里停下来 | 能看到什么 | 能回答的问题 |
|---|---|---|
| Dynamo 产生的 FX 图 | 三个操作和张量之间的依赖 | 哪个结果被谁使用？ |
| Inductor 的中间表示与调度 | 读写下标、循环范围，或一次外部库调用 | 加偏置和激活能否共用一次读写？ |
| 可选的 CUDA Graph | 已选好实现的 GPU 操作和执行依赖 | 下一批能否换掉输入内容，按相同地址重放？ |

如果矩阵乘交给现成库，编译器仍可能把后两步融合。即使完全没有融合，捕获后重放也可能减少 CPU 发射开销。下面先拿一段没有库调用的小函数，看编译器能直接改掉什么。

## 1. 一段逐元素计算能省掉什么？

```python
import torch

def step(x, bias):
    return torch.relu(x * 2 + bias)

x = torch.ones(32, 128, device="cuda")
bias = x[0]
compiled_step = torch.compile(step)
out = compiled_step(x, bias)
```

假设输入在 GPU 上，三个操作各启动一个 kernel。乘法写出临时张量，加法读它、再写出另一个临时张量，ReLU 最后读回。若融合为一个 kernel，中间值可以留在寄存器里，**省去两次中间结果写出和两次读回**。

包装函数时通常还没有编译。第一次执行时，默认后端大致经过以下步骤：

| 阶段 | 对这段代码做什么 |
|---|---|
| Dynamo | 提取乘、加、ReLU 的依赖关系，生成 FX Graph，记录复用条件 Guards |
| AOTAutograd | 整理图，按需消除原地修改、分解算子。纯推理无需反向计算 |
| Inductor | 分析各操作的迭代范围和读写依赖，决定是否融合并生成代码 |

GPU 上的逐元素链可以生成 Triton kernel。遇到矩阵乘，Inductor 也可以选择已有的库实现。

## 2. Dynamo 实际捕获了什么？

把默认后端临时换成一个打印函数。Dynamo 每交来一个 FX Graph，它就打印一次图对应的 Python 代码：

```python
def inspect_graph(gm, inputs):
    print(gm.code)
    return gm.forward

x = torch.ones(32, 128)
bias = x[0]
run = torch.compile(step, backend=inspect_graph, fullgraph=False)
run(x, bias)
```

本地 PyTorch 2.14 的输出去掉参数别名和清理语句后如下：

```python
y = x * 2
add = y + bias
relu = torch.relu(add)
return (relu,)
```

这里看到三个计算节点。能否合成一个 GPU kernel，要看后续后端。这个实验用 CPU 张量观察捕获过程，打印后直接执行 FX 图，跳过了 Inductor。

## 3. Graph Break 会切在哪里？

把上例中的 `step` 换成下面的函数，重新调用 `torch.compile`：

```python
def step(x, bias):
    y = x * 2
    torch._dynamo.graph_break()
    return torch.relu(y + bias)
```

这次 `inspect_graph` 被调用两次：

| 捕获结果 | 输入 | 计算 | 返回 |
|---|---|---|---|
| 图 1 | `x` | `y = x * 2` | `y` |
| 图 2 | `y, bias` | `relu(y + bias)` | 结果 |

**原本可以留在融合 kernel 内的中间值 `y`，现在必须跨图传递。** 即使换回 Inductor，两张图独立编译时也无法把乘法和后面的加法直接融合。

真实代码里，`if x.sum() > 0:` 这种由张量值决定的 Python 分支可能触发断图。若一段日志或调试逻辑频繁打断捕获，可以用 `@torch.compiler.disable` 把它集中放到 eager 执行。若目标是检查整段代码能否完整捕获，用 `fullgraph=True` 让断图直接报错。

## 4. Guards 决定下一轮能否复用

假设输入形状是 `[tokens, hidden]`。Dynamo 会检查 dtype、device、stride、尺寸约束等 Guard。

- `tokens` 从 32 变成 64，若动态维度覆盖这两个值，就可以复用。没有匹配版本时，可能触发重编译。
- `seq_lens` 仍是形状为 `[32]` 的张量，只把某个请求的历史长度从 100 改成 101。若长度仅作为 GPU 数据参与计算，输入形状和执行路径都没变。

**断图发生在捕获过程中，Guard 失配发生在尝试复用已有版本时。** 排查时可打开日志：

```bash
TORCH_LOGS="graph_breaks,recompiles,guards" python demo.py
```

## 5. Inductor 怎样判断能不能融合？

回到没断图的 `relu(x * 2 + bias)`。输出 `[i,j]` 只需要 `x[i,j]` 和广播后的 `bias[j]`。三步共享一套输出坐标，可以在同一轮迭代内算完。

换成 `x / x.sum(dim=1, keepdim=True)`，输出每一列都需要整行的和。即使最后一步是逐元素除法，也要先完成行归约。能否在一个 kernel 内完成，还取决于行宽、布局和片上资源。

读 Inductor IR 时，可以先辨认这几类常见表示：

| IR | 调度时关心什么 |
|---|---|
| `Pointwise` | 上下游下标能否对应，中间值能否直接内联 |
| `Reduction` | 哪些维度要归约，前后计算能否一起完成 |
| `TemplateBuffer` | 用哪种矩阵乘模板，是否支持在写回时融合 bias 或激活 |
| `ExternKernel` | 调用已有实现，满足它的输入输出布局要求 |

例如 GEMM 接 ReLU，若选中的模板支持相应 epilogue，就有机会在写回前完成激活。若调用的外部接口只提供 GEMM，编译器通常只能在调用后另行处理 ReLU。

## 6. 手写 Attention 留给编译器什么？

在 [vLLM 的 Triton 路径](/posts/vllm-attention-from-model-to-triton/) 中，`Attention.forward()` 通过自定义算子调用后端。直接调用普通 Python 方法时，Dynamo 可能继续追踪其内部；注册成不透明算子后，图中只保留调用节点。

| 机制 | 图里发生了什么 |
|---|---|
| 不透明算子 | Attention 是一个节点。编译器能看到输入输出，通常无法把周围计算融合进它内部 |
| Graph Break | Dynamo 在此中断捕获。允许断图时，执行未捕获代码后可继续捕获 |
| 引擎分段 | 已有 FX 图，引擎再以 Attention 等节点为界切分子图 |

手写 kernel 覆盖得越多，越值得看**边界之间还剩多少独立 kernel 和临时张量**。例如上面的乘加与 ReLU 若已经封装在一个手写算子里，这部分就没有三次启动可供合并。

[vLLM Attention 的算子注册位置](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L870-L874)

封装自己的算子时也要做选择。`torch.library.custom_op` 默认将实现视为不透明；`torch.library.triton_op` 允许编译栈追踪包装函数中的计算和 Triton 调用。能追踪包装层并不保证编译器会改写手写 kernel 内部的循环。

## 7. vLLM 和 SGLang 为什么还要主动切图？

假设 Dynamo 已完整捕获一段计算：

```text
QKV 投影 → RoPE → Attention → 输出投影 → 残差加法
```

如果 Attention 的执行依赖动态元数据，当前后端又不支持整段 CUDA Graph 重放，引擎仍可按算子名把这张 FX 图分开：

```text
片段 A：QKV 投影 → RoPE
单独执行：Attention
片段 B：输出投影 → 残差加法
```

这时 A、B 可以分别编译并捕获。运行时重放 A，执行本轮 Attention，再重放 B。具体切点由配置决定；后端支持整图捕获时，Attention 也可以一起重放。

源码入口：[vLLM split_graph](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/compilation/backends.py#L580-L618) · [SGLang 分段后端](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/python/sglang/srt/compilation/backend.py#L432-L438)

## 8. 编译和 CUDA Graph 各省哪一步？

沿用开头的例子，编译有机会把三个 kernel 融成一个。CUDA Graph 即使捕获的仍是三个 kernel，也能通过一次 replay 提交，减少 CPU 逐个发起调用的开销。

两者可以叠加。**同一份编译代码能处理 32 和 64 个 token，仍可能要分别捕获两张图**，因为常规 replay 要复用捕获时的地址与启动参数。引擎也可以把输入补到同一档位，更新固定缓冲区后重放。

测编译收益时，固定模型、batch 和 CUDA Graph 策略，分别预热后再比稳态延迟。首次编译耗时单独记录。

## 参考

- [PyTorch：torch.compiler 文档入口](https://docs.pytorch.org/docs/stable/torch.compiler.html)
- [vLLM：torch.compile integration](https://docs.vllm.ai/en/latest/design/torch_compile/)
- [AI-Infra-Handbook：《vLLM 中的 Inductor》目录](https://github.com/Allen-C-Guan/AI-Infra-Handbook/tree/41263cea43178d829e21ec08961c620eafe809fb/compilers/inductor%20in%20vllm%20book)
