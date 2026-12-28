+++
title = 'DeepSeek-V2 MLA：KV Cache 压缩与矩阵吸收'
slug = 'deepseek-v2-mla'
date = '2026-12-13T00:00:00+08:00'
draft = false
math = true
categories = ['models-attention']
tags = ['DeepSeek', 'MLA', 'KV Cache']
description = '从 RoPE 解耦到 Decode 算子拆分，推导为什么可以先变换 Query，再加权聚合共享 latent。'
+++

![DeepSeek-v2 核心架构](/images/deepseek-v2-mla/architecture.png)

MLA（Multi-head Latent Attention，多头潜在注意力）由 DeepSeek-V2 引入。它通过联合低秩表示减少 KV Cache，并在推理时利用矩阵乘法结合律，避免反复展开历史 token 的完整 K/V。

**把 MLA 画成两条路，先分清什么会留下。** 固定一层，假设刚读到第 100 个词，下一步还会用到哪部分？

```text
当前隐藏向量
├─ Query 分支 → 每个头自己的内容 Q 和位置 Q → 本轮查历史
└─ KV 分支
   ├─ 压缩、归一化 → 512 维内容向量 c ─┐
   └─ 位置投影、旋转 → 64 维位置 K ────┴→ 保存这一行 576 个数
```

第 101 个词来了，它会产生自己的 Q。要给第 100 个词打分，需要从那 576 个数里取得内容和位置两部分信息。要把第 100 个词的内容加进输出，又会用到同一个 c。

这里有个看似矛盾的地方。所有头读同一份 c，为什么输出仍然不同？各头有自己的投影和注意力权重。下面先把每个头的 K、V 完整写出来，最后再把投影挪到乘法另一侧，就能看出 Decode 时怎样省掉展开。

## 1. 先看整体：MLA 计算了什么？

普通多头注意力为每个 head 生成 $K$、$V$，并缓存历史 token 的这些向量。MLA 则先为每个 token 生成一份共享的低维表示，再由不同的上投影得到各个 head 的内容 $K$ 和 $V$。

它不是把一个已经训练好的普通 Attention 的 $K$/$V$ 事后做压缩，而是模型从训练时就采用这样的参数结构。

下文用列向量写公式。$t$ 是当前 Query 的位置，$s$ 是它关注的历史位置，$i$ 是 head 编号。$C$ 表示不做 RoPE 的内容分支，$R$ 表示做 RoPE 的位置分支。

### 1.1 从 hidden state 生成共享 KV latent

设当前 token 的 hidden state 为 $h_t$：

$$
c_t^{KV}=W^{DKV}h_t
$$

实际实现还会在低维表示上做 RMSNorm；下文将归一化后的结果统一记作 $c_t$。它同时供 $K$、$V$ 使用，所有 head 共享这一份表示。

每个 head 有不同的上投影：

$$
k_{s,i}^{C}=U_i^Kc_s,\qquad v_{s,i}=U_i^Vc_s
$$

所以“共享 latent”不意味着各 head 的展开 $K$/$V$ 相同：不同 head 的 $U$ 矩阵不同。

### 1.2 生成 Query 的内容与位置分支

Query 侧也使用低秩投影：hidden state 先压缩、归一化，再生成各个 head 的 Query。每个 head 的 Query 分成两部分：

$$
q_{t,i}^{C},\qquad q_{t,i}^{R}=\operatorname{RoPE}_t(\widetilde q_{t,i}^{R})
$$

$Q$ 只用于当前计算，不需要像历史 KV 那样逐 token 长期缓存。

### 1.3 生成共享的位置 Key

位置 Key 直接由 hidden state 的独立投影产生，再施加 RoPE：

$$
k_s^R=\operatorname{RoPE}_s(W^{KR}h_s)
$$

同一个历史 token 的 $k_s^R$ 在所有 head 之间共享。

### 1.4 拼接后计算 Attention

沿特征维拼接内容和位置分支：

$$
q_{t,i}=[q_{t,i}^{C};q_{t,i}^{R}],\qquad k_{s,i}=[k_{s,i}^{C};k_s^R]
$$

每个 head 的分数为：

$$
\ell_{t,s,i}=\frac{(q_{t,i}^{C})^Tk_{s,i}^{C}+(q_{t,i}^{R})^Tk_s^R}{\sqrt{d_C+d_R}}
$$

对可见位置应用 causal mask 后，沿历史 token 方向做一次 Softmax：

$$
p_{t,s,i}=\operatorname{Softmax}_s(\ell_{t,s,i}),\qquad o_{t,i}=\sum_{s\le t}p_{t,s,i}v_{s,i}
$$

最后将各 head 的输出拼起来，经过输出投影 $W^O$。

这里不能把内容、位置两项分别做 Softmax 再相加；它们先共同组成分数，再进入同一个 Softmax。长上下文方案可能还会调整缩放系数，以上先写基本形式。

## 2. KV Cache 到底压缩了什么？

直接展开时，每个历史 token、每一层都需要保存各 head 的 $K$/$V$。MLA 的压缩存储只保留：

- 一份所有 head 共享的内容 latent：$c_s$。
- 一份所有 head 共享、已经旋转过的位置 Key：$k_s^R$。

展开后的内容 $K$ 和 $V$ 不需要长期缓存，Query latent 也不需要长期缓存。

以完整 DeepSeek-V2 的维度为例：

| 项目 | 维度 |
| :---: | :---: |
| hidden state | 5120 |
| Query head 数 | 128 |
| 共享 KV latent | 512 |
| 每个 head 的内容 $Q$/$K$ | 128 |
| 每个 head 的位置 $Q$/$K$ | 64 |
| 每个 head 的展开 $V$ | 128 |
| Query 压缩维度 | 1536 |

因此压缩缓存每 token、每层保存：

$$
512+64=576\text{ 个元素}
$$

若朴素地缓存展开后的 MLA $K$/$V$，则为：

$$
128\times[(128+64)+128]=40960\text{ 个元素}
$$

这个比较只说明同一 MLA 结构的“展开存储”和“压缩存储”差异，不是相对所有 GQA 模型的通用压缩比例，也不是吞吐加速倍数。实际显存还受 dtype、分片、布局对齐等影响。

## 3. 为什么把 RoPE 单独拆出来？

如果对内容 Key 做 RoPE，位置 $s$ 的得分就包含

$$
q^\top R_t^\top R_s U_i^K c_s
$$

把上投影移到 Query 侧后，得到的 $(U_i^K)^\top R_s^\top R_t q$ 仍依赖历史位置 $s$。扫描一整段历史时，无法复用同一个变换后的 Query。

MLA 只旋转独立的位置分支，再沿特征维拼接。拼接后的点积恰好等于两项相加，内容分支可以单独做矩阵吸收。

$$
[q^C;q^R]^\top[k^C;k^R]=(q^C)^\top k^C+(q^R)^\top k^R
$$

## 4. MLA Decode 与矩阵吸收

每步生成当前 Query，把新 token 的压缩向量 $c_t$ 和旋转后的位置 Key $k_t^R$ 写入缓存。接下来直接扫描这份缓存，跳过逐个历史 token 展开 K、V 的计算。

![MLA 计算流程](/images/deepseek-v2-mla/mla.png)

### 4.1 两个等价变换

**K 侧，先变换一次 Query。** 固定当前 head $i$，由矩阵乘法结合律可得

$$
(q_i^C)^\top(U_i^Kc_s)=\underbrace{((U_i^K)^\top q_i^C)^\top}_{\hat q_i^\top}c_s
$$

左边每个位置都要展开 Key。右边只把当前 $q_i^C$ 从 128 维映射到 512 维，就能与所有 $c_s$ 点积。加上位置分数后，沿可见位置做一次 Softmax。

$$
p_{i,s}=\mathrm{softmax}_s\left(\frac{\hat q_i^\top c_s+(q_i^R)^\top k_s^R}{\sqrt{192}}\right)
$$

**V 侧，先加权，再上投影。** 同一 head 的所有位置共用线性映射 $U_i^V$，所以可以把它提到求和外面。

$$
o_i=\sum_s p_{i,s}(U_i^Vc_s)=U_i^V\underbrace{\left(\sum_s p_{i,s}c_s\right)}_{z_i}
$$

各 head 读取同一批 $c_s$，用各自的概率得到 512 维的 $z_i$，最后各做一次上投影得到 128 维的 $o_i$。整个变换没有移动 Softmax。

### 4.2 写算子时怎么拆？

以 DeepSeek-V2 单请求、单步 Decode 为例，可按数据依赖拆成三段，实际 kernel 数量取决于融合方式。

**① Attention 前**　投影、归一化、RoPE、写缓存。用按 head 分组的矩阵乘算出 $\hat q_i$，拼上 64 维位置 Query，得到 $Q[128,576]$。

**② Attention kernel**　按 MQA 布局，128 个 Query head 共享一组 $K=[c_s;k_s^R]$ 和 $V=c_s$。一种分工是每个 CTA 负责一组 Query head，沿历史分块读取缓存，用同一块 $c_s$ 算内容分数和加权累加。融合 mask、在线 Softmax 和累加，输出 $Z[128,512]$。缩放仍按原始维度 $128+64=192$。

**③ Attention 后**　按 head 做矩阵乘 $o_i=U_i^Vz_i$，得到 $[128,128]$，拼接后经输出投影 $W^O$ 回到 5120 维。

## 参考资料

- [DeepSeek-V2 原论文 §2.1 与附录 C](https://arxiv.org/html/2405.04434v5#S2.SS1)：MLA、低秩联合压缩和解耦 RoPE 的原始定义；本文的数值示例使用完整 V2 的参数，而非 V2-Lite。
- [DeepSeek-V3 官方参考实现 MLA 类](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L368-L463)：提供 naive 与 absorb 两条实现，可用于对照内容与位置分数、缓存写入和 latent 聚合。这里借用 V3 代码说明共同机制，不把 V3 的 hidden size 等参数当作 V2 参数。
- [Sebastian Raschka：MLA 结构图解](https://sebastianraschka.com/llm-architecture-gallery/mla/)：用于回顾压缩 latent 与常规多头缓存的结构差别。
