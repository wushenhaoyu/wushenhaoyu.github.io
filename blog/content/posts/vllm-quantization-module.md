+++
title = 'vLLM 量化模块｜从配置到 quant_method.apply()'
date = '2026-12-29T18:00:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', '量化', 'AWQ', 'W8A8']
description = '沿着模型加载和 Linear forward，梳理 vLLM 量化配置、量化方法与 Kernel 的调用关系。'
+++

这篇只记录 vLLM 量化模块最重要的一条线：**模型启动时如何选择量化方法，推理时如何调用它**。

## 1. 量化配置和量化方法不是一回事

```text
QuantizationConfig
    负责全局规则和逐层分派

QuantizeMethodBase
    负责某个具体层的量化生命周期
```

例如 AWQ 模型的 `config.json` 中可能有：

```json
{
  "quantization_config": {
    "quant_method": "awq",
    "bits": 4,
    "group_size": 128,
    "zero_point": true,
    "version": "gemm"
  }
}
```

`QuantizationConfig` 保存这些规则。它不直接执行矩阵乘。真正属于某个 Linear 层的对象是：

```python
layer.quant_method
```

它可能是 `AWQLinearMethod`、`GPTQLinearMethod` 或 `Fp8LinearMethod`。

## 2. 模型加载时的调用顺序

入口可以从 GPU Model Runner 的模型加载开始：

```text
GPUModelRunner
  ↓
DefaultModelLoader.load_model()
  ↓
BaseModelLoader.load_model()
  ↓
create_model()
  ↓
initialize_model()
```

`BaseModelLoader` 的职责是安排总顺序：

```python
model = self.create_model(...)
self.load_weights(model, model_config)
process_weights_after_loading(model, model_config, target_device)
return model.eval()
```

因此要区分三件事：

```text
create_model()                  创建模型结构
load_weights()                  读取 checkpoint
process_weights_after_loading() 加载完成后的整理
```

## 3. 每个 Linear 如何拿到自己的量化方法

以 `QKVParallelLinear` 为例，它最终会进入 `LinearBase.__init__()`。源码位置是：

[`linear.py`](/vllm/vllm/model_executor/layers/linear.py)

初始化时会执行：

```python
if quant_config is None:
    self.quant_method = UnquantizedLinearMethod()
elif quant_method := resolve_quant_method(
    quant_config,
    self,
    prefix=prefix,
):
    self.quant_method = quant_method
```

这里的 `self` 就是当前正在创建的层，`prefix` 是它的名字，例如：

```text
model.layers.0.self_attn.qkv_proj
```

调用链是：

```text
QKVParallelLinear.__init__()
  ↓
LinearBase.__init__()
  ↓
resolve_quant_method(quant_config, self, prefix)
  ↓
quant_config.get_quant_method(layer, prefix)
  ↓
返回 AWQLinearMethod
  ↓
self.quant_method = AWQLinearMethod
```

所以每个层都有自己的 `quant_method` 成员。全局配置只负责选择，具体方法挂在具体层上。

## 4. 量化方法的生命周期

`QuantizeMethodBase` 定义了几个关键接口：

```python
class QuantizeMethodBase(ABC):
    def create_weights(...): ...
    def apply(...): ...
    def process_weights_after_loading(...): ...
```

### 创建量化参数

Linear 创建完成后，会调用：

```python
self.quant_method.create_weights(
    layer=self,
    ...,
)
```

AWQ Linear 可能因此创建：

```text
layer.qweight
layer.qzeros
layer.scales
```

### 加载 checkpoint

接着 Model Loader 读取量化模型文件：

```text
checkpoint.qweight → layer.qweight
checkpoint.qzeros  → layer.qzeros
checkpoint.scales  → layer.scales
```

### 加载后处理

所有参数加载完成后，vLLM 可能调用：

```python
quant_method.process_weights_after_loading(layer)
```

这一步可以做权重转置、重排或准备 Kernel 需要的布局。默认实现可以什么都不做。

## 5. forward 时如何进入量化 Kernel

模型运行时，Qwen3 的 Attention 或 MLP 会调用某个 Linear：

```python
output = self.qkv_proj(hidden_states)
```

Linear 的 forward 内部会调用：

```python
self.quant_method.apply(self, x, bias=bias)
```

完整链路是：

```text
Qwen3 Attention.forward()
  ↓
self.qkv_proj(hidden_states)
  ↓
QKVParallelLinear.forward()
  ↓
LinearBase.forward()
  ↓
self.quant_method.apply(self, x, bias)
  ↓
AWQ / GPTQ / FP8 Kernel
  ↓
输出 Tensor
```

因此 forward 不需要写：

```python
if awq:
    ...
elif gptq:
    ...
```

因为初始化时已经把方法保存到了：

```python
self.quant_method
```

## 6. 一张图记住整体关系

```text
config.json
  ↓
QuantizationConfig
  ↓ 选择
QuantizeMethod
  ↓ 挂到某个 layer
Linear.quant_method
  ├── create_weights()
  ├── load_weights()
  ├── process_weights_after_loading()
  └── apply()
          ↓
      量化 Kernel
```

最核心的记忆点是：

> `QuantizationConfig` 决定每层使用谁，`quant_method` 属于具体层，`apply()` 在 forward 阶段调用真正的量化 Kernel。

## 7. 和 W4A16、W8A8 的关系

量化模块的调用链不变，变化的是配置、参数格式和 Kernel：

```text
W4A16 / AWQ
  qweight + qzeros + scales
  激活通常是 FP16/BF16

W8A8
  INT8 weight + scale
  激活也转换为 INT8
```

也就是说，量化方案不同，主要替换的是：

```text
QuantizationConfig
QuantizeMethod
量化参数
底层 Kernel
```

模型加载和 forward 的总体框架仍然相同。
