+++
title = '浅看 torch.compile：它在推理引擎里做什么？'
date = '2026-12-11T14:31:55+08:00'
draft = false
categories = ['compilers']
tags = ['PyTorch', 'torch.compile', 'vLLM', 'SGLang']
description = '从一段逐元素计算出发，认识 Dynamo、FX Graph、Inductor，以及编译和 CUDA Graph 的分工。'
+++

之前读过 torch.compile 的资料，但在看 vLLM Attention 时，又遇到了“为什么要注册自定义算子、为什么不让编译器直接进入 impl”的问题。这篇把相关概念简单串起来，先建立整体认识，不深入编译器源码。

## 1. 已经有 GPU 算子，为什么还需要编译？

PyTorch 的普通执行方式，会按照程序逐步调用算子。例如：

```python
def step(x, bias):
    return torch.relu(x * 2 + bias)
```

在没有其他融合机制时，这段逐元素链会产生多个操作，可能分别启动 kernel，并把中间结果写入显存，再由下一步读出来。

编译器能看到整段计算后，就有机会融合：读取输入，在寄存器中完成乘法、加法和 ReLU，最后写出结果。这样减少了中间结果的显存往返，也减少了 kernel 数量。

```python
compiled_step = torch.compile(step)
out = compiled_step(x, bias)
```

编译通常在第一次执行到相应路径时触发。包装函数不等于已经完成编译，第一次调用也不能当成稳定运行性能。

## 2. 从 Python 到 GPU，中间经过谁？

以默认 Inductor 后端的典型路径来理解：

```text
Python 函数 / nn.Module
  → Dynamo 捕获计算，生成 FX Graph 和 Guards
  → AOTAutograd 等阶段整理图
  → Inductor 做调度、融合和代码生成
  → 执行生成的 kernel 和库调用
```

| 组件 | 先这样理解 |
|---|---|
| **Dynamo** | 从 Python 执行中提取可编译的计算区域，记录适用条件 |
| **FX Graph** | 表示计算步骤、数据依赖的一张图，不是 GPU 机器码 |
| **AOTAutograd** | 在这条链路中整理图，例如处理原地修改和适用的算子分解；推理时不意味着要计算梯度 |
| **Inductor** | 将图转成更接近循环、索引和存储的表示，安排融合并生成执行代码 |

Inductor 在 GPU 上可以生成 Triton kernel，也可以保留或选择外部库调用。**不是把所有操作都重新写成 Triton，也不是一定把整个模型融合成一个 kernel。**

## 3. 编译一次，什么输入都能复用吗？

编译产物有适用条件，这就是 **Guard** 要检查的内容，例如输入的 dtype、device、shape、stride，以及执行路径依赖的其他假设。

```text
条件满足 → 复用已有编译版本
条件不满足 → 尝试其他版本，或重新编译；也可能按配置回退
```

shape 改变不一定重编译：动态 shape 可以让一份编译产物覆盖多个尺寸。但它也有自己的约束，不是任意尺寸都能通用。

这里的 shape 变化和数据值变化也要分开。例如序列长度保存在固定形状的 Tensor 中，更新其中的数值，不等于改变这个 Tensor 的 shape。至于相关计算能否稳定复用，还取决于代码如何读取这些值、后端如何使用它们。

## 4. 遇到复杂 Attention，为什么要设边界？

我们刚在 vLLM 里看过：

```text
Attention.forward()
  → unified_attention_with_output 自定义算子
  → 读取当前上下文
  → impl.forward()
```

自定义算子让 Dynamo 在图中记录一次 Attention 调用，而不继续展开内部 Python 实现。这样，具体后端、运行时 metadata 和 KV Cache 的处理可以留在封装内部。

**普通 Python 方法调用本身并不是这个边界。** 如果直接写 `self.impl.forward(...)`，编译器可能继续进入方法内部追踪。

还要分清两个概念：

| 概念 | 含义 |
|---|---|
| **Graph Break** | 当前捕获被打断；允许时可以执行未捕获部分，再继续捕获后续区域 |
| **不透明自定义算子** | 图里保留一个算子节点，但不展开其内部实现 |

推理引擎还可以在拿到图后，主动以 Attention 等节点为界，把图切成多个片段分别编译。这个切分也不等同于 Dynamo 的 Graph Break。

[vLLM Attention 的算子注册位置](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/model_executor/layers/attention/attention.py#L870-L874) · [上一则学习记录：vLLM Attention 从模型到 Triton](/posts/vllm-attention-from-model-to-triton/)

## 5. torch.compile 和 CUDA Graph 各管什么？

先用两个问题区分：

| 技术 | 主要关注的问题 |
|---|---|
| **torch.compile** | 这段计算能否换成更高效的执行方案，例如融合、减少中间存储？ |
| **CUDA Graph** | 已确定的一串 GPU 操作，能否捕获后反复提交，减少 CPU 逐次启动开销？ |

CUDA Graph 不会仅仅因为录制了多个 kernel，就把它们自动融合成一个 kernel。torch.compile 生成的执行方案，也可以不依赖 CUDA Graph 单独运行。

两者可以协作：先编译得到执行方案，再预热、捕获，后续更新输入缓冲区并重放。是否启用内置或引擎管理的 CUDA Graph，取决于模式和框架配置，不能把 `torch.compile` 简单等同于“自动开启 CUDA Graph”。

编译版本适用，也不代表一定有兼容的 CUDA Graph 可以重放。这是两层不同的复用条件。

## 6. 手写算子已经很强，它还有多少用？

vLLM、SGLang 中的 GEMM、Attention、Norm、激活等，往往已有优化实现。编译器不必取代这些实现，仍然可以处理它们之间的可见计算，配合引擎的图变换寻找融合机会、减少中间张量和执行开销。

但不透明算子也会限制跨边界优化。因此引擎需要决定：哪些实现应该保留封装，哪些操作值得暴露、分解或替换后再融合。

不能只看模型代码长短来判断收益。实际效果取决于模型、batch、prefill/decode 形态、已有 kernel 的融合程度，以及编译模式。编译也有启动和缓存成本，性能需要在预热后测量，并与不编译的情况对照。

目前先记住这条主线即可：**Dynamo 提取图与条件，Inductor 生成执行方案，引擎管理复杂算子的边界，CUDA Graph 可以进一步降低重复提交的开销。** 后面需要改某一部分时，再沿对应组件深入。

## 相关链接与参考

本文根据课程学习和前面的源码阅读，用自己的话整理，不复刻课件内容。公开资料可以从这里继续读：

- [PyTorch：torch.compiler 文档入口](https://docs.pytorch.org/docs/stable/torch.compiler.html)：了解编译栈及相关概念。
- [vLLM：torch.compile integration](https://docs.vllm.ai/en/latest/design/torch_compile/)：查看编译如何接入实际推理引擎；具体配置和默认行为随版本变化。
- [AI-Infra-Handbook：《vLLM 中的 Inductor》目录](https://github.com/Allen-C-Guan/AI-Infra-Handbook/tree/41263cea43178d829e21ec08961c620eafe809fb/compilers/inductor%20in%20vllm%20book)：后续查阅编译流程、算子边界和运行时组织方式。
