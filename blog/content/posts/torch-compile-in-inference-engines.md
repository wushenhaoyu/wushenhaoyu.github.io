+++
title = '浅看 torch.compile：它在推理引擎里做什么？'
date = '2026-12-11T14:31:55+08:00'
draft = false
categories = ['compilers']
tags = ['PyTorch', 'torch.compile', 'vLLM', 'SGLang']
description = '从一段逐元素计算出发，认识 Dynamo、FX Graph、Inductor，以及编译和 CUDA Graph 的分工。'
+++

## 1. 一段逐元素计算能省掉什么？

```python
def step(x, bias):
    return torch.relu(x * 2 + bias)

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

## 2. 下一轮还能复用吗？

假设输入形状是 `[tokens, hidden]`。Dynamo 会检查 dtype、device、stride、尺寸约束等 Guard。

- `tokens` 从 32 变成 64，若动态维度覆盖这两个值，就可以复用。没有匹配版本时，可能触发重编译。
- `seq_lens` 仍是形状为 `[32]` 的张量，只把某个请求的历史长度从 100 改成 101。若长度仅作为 GPU 数据参与计算，输入形状和执行路径都没变。

## 3. 手写 Attention 留给编译器什么？

在 [vLLM 的 Triton 路径](/posts/vllm-attention-from-model-to-triton/) 中，`Attention.forward()` 通过自定义算子调用后端。直接调用普通 Python 方法时，Dynamo 可能继续追踪其内部；注册成不透明算子后，图中只保留调用节点。

| 机制 | 图里发生了什么 |
|---|---|
| 不透明算子 | Attention 是一个节点。编译器能看到输入输出，通常无法把周围计算融合进它内部 |
| Graph Break | Dynamo 在此中断捕获。允许断图时，执行未捕获代码后可继续捕获 |
| 引擎分段 | 已有 FX 图，引擎再以 Attention 等节点为界切分子图 |

手写 kernel 覆盖得越多，越值得看**边界之间还剩多少独立 kernel 和临时张量**。例如上面的乘加与 ReLU 若已经封装在一个手写算子里，这部分就没有三次启动可供合并。

[vLLM Attention 的算子注册位置](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L870-L874)

## 4. 编译和 CUDA Graph 各省哪一步？

沿用开头的例子，编译有机会把三个 kernel 融成一个。CUDA Graph 即使捕获的仍是三个 kernel，也能通过一次 replay 提交，减少 CPU 逐个发起调用的开销。

两者可以叠加。**同一份编译代码能处理 32 和 64 个 token，仍可能要分别捕获两张图**，因为常规 replay 要复用捕获时的地址与启动参数。引擎也可以把输入补到同一档位，更新固定缓冲区后重放。

测编译收益时，固定模型、batch 和 CUDA Graph 策略，分别预热后再比稳态延迟。首次编译耗时单独记录。

## 参考

- [PyTorch：torch.compiler 文档入口](https://docs.pytorch.org/docs/stable/torch.compiler.html)
- [vLLM：torch.compile integration](https://docs.vllm.ai/en/latest/design/torch_compile/)
- [AI-Infra-Handbook：《vLLM 中的 Inductor》目录](https://github.com/Allen-C-Guan/AI-Infra-Handbook/tree/41263cea43178d829e21ec08961c620eafe809fb/compilers/inductor%20in%20vllm%20book)
