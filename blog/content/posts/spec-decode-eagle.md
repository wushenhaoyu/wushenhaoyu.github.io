+++
title = '投机解码 02｜从 Medusa 到 EAGLE-3，草稿从哪来？'
date = '2026-12-28T00:25:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['投机解码', 'EAGLE-3']
description = '用 60 和 90 看懂错位输入，以及 Draft Prefill 和 Decode 各做了什么。'
+++

[1 并行验证](/posts/spec-decode-principles/) · **2 EAGLE-3** · [3 DFlash 与 DSpark](/posts/spec-decode-dspark/) · [4 V2 主流程](/posts/spec-decode-vllm/) · [5 GPU 验证](/posts/spec-decode-rejection/) · [6 KV 与调度](/posts/spec-decode-state/)

**草稿模型要解决两个问题。怎么少跑几次大模型？怎么让后一个猜测知道前面猜了什么？**

| 方法 | 从哪里起步 | 后一个位置如何利用前面的信息 |
|---|---|---|
| 独立小模型 | 自己读过的上下文 | 逐个读入刚猜出的 token |
| Medusa | Target 的末层特征 | 多个头同时预测不同距离，再组合候选 |
| EAGLE | Target 特征和后一个 token | 递推草稿特征 |
| EAGLE-3 | Target 多层融合特征 | 生成 token，再把草稿特征传给下一步 |

## Medusa 把候选排成树

假设第一个头给出 60、61，第二个头给出 70、71。组合后有四条路径。验证时让公共前缀只算一遍，分叉后用 Tree Attention 隔开不同路径。

- 路径一和二共用 **50 → 60**，然后分别接 70、71。
- 路径三和四共用 **50 → 61**，然后分别接 70、71。

枝条 50 → 60 → 70 上的 70 能看见祖先 60，看不见隔壁的 61。候选可以放在同一次前向里，最终仍只沿一条路径输出。这里讲的是 [Medusa 的算法](https://arxiv.org/abs/2401.10774)，后面的 vLLM 示例走单链验证。

## EAGLE 为什么要把 token 错开一位？

Target 在 60 处的特征 h60 能预测下一个词的分布，却不知道刚才实际抽中了谁。如果抽到 90，就把 **h60 和 90 的嵌入**一起交给 Draft，预测 90 后面的词。

[原始 EAGLE](https://arxiv.org/abs/2401.15077) 学习预测后续特征。[EAGLE-3](https://arxiv.org/abs/2503.01840) 融合 Target 多层特征，直接训练 token 预测，递推的内部特征也不必逐层复刻 Target。下面用 h 表示融合后的 Target 特征，g 表示 Draft 自己产生的反馈特征。

## 跟一轮真实的输入走

假设 Target 验证了 `[50,60,70,80]`，最终返回 `[60,90]`。Draft 要先接上这段已经确认的历史，随后再往前猜。

| 阶段 | 特征与 token 的配对 | 结果 |
|---|---|---|
| Draft Prefill，第一行 | h50 + 60 的嵌入 | 补齐草稿上下文 |
| 同一次 Prefill，第二行 | h60 + 90 的嵌入 | 取最后有效行，生成 100，保留 g1 |
| Draft Decode 1 | g1 + 100 的嵌入 | 生成 110，保留 g2 |
| Draft Decode 2 | g2 + 110 的嵌入 | 生成 120 |

表里的加号表示一起输入。前两行在一次前向里完成。vLLM [把有效输入左移并补上 90](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L471-L499)，再[按最后有效行采样](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L374-L389)。

**为什么每轮都有 Prefill？** Draft 的 Attention 也有自己的 KV。首次要处理提示词，之后沿用有效历史，只补上新确认的部分。上一轮猜错的分支不能接着用。Target 提供特征，Draft 用自己的投影产生自己的 KV。

三枚草稿用了三次 Draft 前向。下一篇问一个更直接的问题，能否把这三次重计算合成一次？

---

下一篇 · [一次猜出多个词，要全部验证吗？](/posts/spec-decode-dspark/)
