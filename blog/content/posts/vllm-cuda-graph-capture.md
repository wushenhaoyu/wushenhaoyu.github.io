+++
title = 'vLLM 如何捕获 CUDA Graph？从档位配置到整图与分段捕获'
date = '2026-12-14T12:00:00+08:00'
draft = false
categories = ['inference-engines']
tags = ['vLLM', 'CUDA Graph', 'CUDA']
description = '沿 EngineCore 到 GPUModelRunner 的调用链，追踪 Decode 和 Prefill 如何确定档位、预热并保存 CUDA Graph。'
+++

**只看一次 Decode。** 每层要做投影、Attention、MLP，CPU 逐个提交 GPU 工作。下一轮换了 token，大部分操作的次序和形状却没变。CUDA Graph 让 CPU 把已经捕获的一组工作一次提交给 GPU。

| 时间 | CPU 做什么 | GPU 之后会使用什么 |
|---|---|---|
| 启动时预热 | 准备固定输入缓冲区，先跑通模型 | 已准备好的执行路径和显存 |
| 捕获时 | 用模拟 batch 记录 GPU 操作、依赖和参数 | 图节点中记下的指针指向这些缓冲区 |
| 真实请求到来 | 把新 token 等数据写进相同地址，提交图 | 这些地址上本轮的数据 |

为什么启动时要录很多张图？一条请求 Decode 和四条请求 Decode 可能需要不同的启动参数。即便都是三个 token，三条单步 Decode 和混合 Prefill 的 Attention 路径也可能不同。下面看 vLLM `8c17e469` 如何把**输入形状和执行路径**一起记进捕获清单。

教学配置：单卡 Qwen3，`max_num_seqs`=8，无投机解码、LoRA 和微批。假设最终策略为 `FULL_AND_PIECEWISE`，采用默认编译分段路径。复现实验时需要关闭 `enforce_eager`，否则会跳过正式捕获。下文档位为示例。

先认清对象，再跟调用。EngineCore 持有 `model_executor`，通过它把工作交给 Worker。进入 Worker 后，沿下面两层属性就能找到图管理器。

```python
Worker
└── self.model_runner                 # GPUModelRunner
    └── self.cudagraph_manager        # ModelCudaGraphManager
        ├── self._capture_descs       # 启动时要捕获的档位
        ├── self._decode_descs        # Decode 专用查找表
        ├── self._candidates          # 按 token 数查找的候选表
        └── self.graphs               # 已捕获的 FULL 图
```

ModelCudaGraphManager 继承 CudaGraphManager。读到 `super()`.`capture()` 时，执行进入父类方法，self 仍指向同一个管理器。下文的箭头表示调用方向，遇到配置回溯和函数返回会单独标出。

## 1. 从 EngineCore 进入第一条调用

```text
EngineCore.__init__()
└─ EngineCore._initialize_kv_caches()
  └─ Executor.initialize_from_config()
    └─ Worker.initialize_from_config()
      └─ GPUModelRunner.initialize_kv_cache()
        └─ ModelCudaGraphManager.__init__()
          └─ CudaGraphManager.__init__()
            └─ CudaGraphManager._init_candidates()
```

```python
self.model_executor.initialize_from_config(kv_cache_configs)
compilation_times = []
if not envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
    compilation_times = self.model_executor.compile_or_warm_up_model()
```

这是 `EngineCore._initialize_kv_caches()` 里的两次 RPC。先跟第一行到 `Worker.initialize_from_config()`，它调用 `GPUModelRunner.initialize_kv_cache()`，准备 KV Cache、块表和图管理器。等它返回，才走最后一行的预热和正式捕获。下文源码节选用 … 省略旁支。

```python
cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
    attn_cg_support.min_cg_support,
    attn_cg_support.min_cg_attn_backend,
    self.decode_query_len,
    kv_cache_config=self.kv_cache_config,
    max_num_reqs=self.max_num_reqs,
    is_profiling=is_profiling,
    piecewise_capture_available=piecewise_capture_available,
)
self.cudagraph_manager = ModelCudaGraphManager(
    self.vllm_config,
    self.device,
    cudagraph_mode,
    decode_query_lens=self.vllm_config.get_decode_cudagraph_query_lens(
        self.decode_query_len
    ),
    # …
)
```

这里有两个输入值得追。`cudagraph_mode` 结合配置和 Attention 后端能力，决定能录整图还是分段图。`decode_query_lens` 表示每种 Query 长度最多对应多少条请求。普通 Decode 每请求本轮算 1 个 token，最多 8 个请求，所以传入 {1: 8}。历史 KV 长度不参与这个 1 的计算。

ModelCudaGraphManager 构造时进入父类 `CudaGraphManager.__init__()`，最后调用 `self._init_candidates()`。进入这个函数先看它从配置里读了什么。

源码 · [EngineCore](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/engine/core.py#L396-L400) · [Worker](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu_worker.py#L998-L1009) · [Runner](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L817-L836) · [父类初始化](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L166-L234)

## 2. _init_candidates() 读到的两组尺寸从哪来？

当前 self 是图管理器。下面先追溯它读取的配置，再回来建表。

```python
compilation_config = self.compilation_config
prefill_sizes = sorted(
    compilation_config.prefill_cudagraph_capture_token_sizes or []
)
# …
decode_sizes = self.decode_request_sizes
if decode_sizes is None:
    decode_sizes = compilation_config.decode_cudagraph_capture_request_sizes
decode_sizes = decode_sizes or []
decode_mode = self.cudagraph_mode.decode_mode()
mixed_mode = self.cudagraph_mode.mixed_mode()
separate_decode_routine = self.cudagraph_mode.separate_routine()
```

模式为 NONE 时函数在开头就返回。走到这里，`prefill_sizes` 按本轮 token 总数计，`decode_sizes` 按请求数计。两组数字在创建 Worker 之前就由 `VllmConfig._set_cudagraph_sizes()` → `_split_cudagraph_capture_sizes()` 写进了 `compilation_config`。

### 2.1 本文沿用显式配置，为什么有 D4 和 P256？

```text
VllmConfig.__post_init__()
└─ _set_cudagraph_sizes()
   └─ _split_cudagraph_capture_sizes()
      └─ 写入 compilation_config
```

配置在创建 Worker 之前生成。这里从配置入口重新追踪，管理器只读取结果。

```python
# 教学配置，假设 max_num_batched_tokens ≥ 512
decode_cudagraph_capture_request_sizes = [1, 2, 4, 8]
prefill_cudagraph_capture_token_sizes = [128, 256, 512]
```

显式列表先经过 sorted({s for s in sizes if 1 <= s <= limit})。Decode 的 limit 是 `max_num_seqs`，Prefill 的是 `max_num_batched_tokens`。列表会去重、排序、去掉越界值。若另设了更小的分类上限，保留下来的最大值超过它会报错。管理器还会排除超过 `max_num_reqs` × `max_model_len` 的 Prefill 档。本例两组都原样保留。

### 2.2 不填列表时，H100 会自动得到这两组吗？

下面只做源码推算：假设关闭 eager、允许捕获、使用普通性能模式、无尺寸覆盖、无额外对齐约束，且 `max_num_batched_tokens` ≥ 16。

```python
default_max_graph_size = defaults.legacy_max_tokens
decode_query_len = self.uniform_decode_query_len
max_num_seqs = self.scheduler_config.max_num_seqs
max_cudagraph_capture_size = min(
    max_num_seqs * decode_query_len * 2, default_max_graph_size
)
```

这版 CUDA 平台对 SM100 系列单独设默认值，H100 沿用通用配置，`default_max_graph_size` 为 512。代入得到 min(8 × 1 × 2, 512) = 16。共享列表先取 1、2、4，再按 8 递增到 16。

```python
# 这条默认路径的推算结果
shared_sizes  = [1, 2, 4, 8, 16]
prefill_sizes = [1, 2, 4, 8, 16]
decode_sizes  = [1, 2, 4, 8]
```

Prefill 沿用共享列表。Decode 把每个 token 档 s 换成 min(向上取整(s / q), `max_num_seqs`) 个请求，16 被限制到 8，再去重。若只给某一类设置上限，该类会走平台的网格生成函数。可见 P256 来自 2.1 的显式设置。下面回到 2.1，不再用默认列表。

源码 · [共享尺寸计算](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/config/vllm.py#L2549-L2558) · [默认步长](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/config/vllm.py#L2620-L2654) · [分类解析](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/config/vllm.py#L2707-L2834) · [CUDA 默认值](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/platforms/cuda.py#L640-L652) · [通用上限](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/config/compilation.py#L129-L140)

## 3. 继续 _init_candidates()，把尺寸变成捕获清单

回到第 2 节刚读到的 `_init_candidates()`。两个列表已经就绪，接着看管理器怎样把它们变成描述符。

`FULL_AND_PIECEWISE` 在这里拆成 `decode_mode`=FULL、`mixed_mode`=PIECEWISE，`separate_decode_routine`=True。因此先给 uniform Decode 单独建描述符，再处理按 token 数计的通用批次。

### 3.1 Decode：4 个请求怎样变成 D4？

形状计算是 compilation.py 中的独立函数，返回后由管理器构造 `decode_descs`。

```python
decode_shapes = decode_cudagraph_capture_shapes(
    decode_sizes,
    self.decode_max_reqs,
    decode_cudagraph_capture_max_tokens(compilation_config),
)
for (n, q), num_active_loras in product(
    decode_shapes, self.lora_capture_cases
):
    desc = BatchExecutionDescriptor(
        cg_mode=decode_mode,
        num_tokens=n * q,
        num_reqs=n,
        uniform_token_count=q,
        num_active_loras=num_active_loras,
    )
    decode_descs.append(desc)
```

先看上面的 `decode_cudagraph_capture_shapes()`。它把候选请求数 n 和每条请求的 Query 长度 q 配对，同时检查请求上限和 token 上限。

```python
sizes = sorted(set(sizes))
shapes: set[tuple[int, int]] = set()
for q, max_reqs in query_lens.items():
    limit = min(max_reqs, max_tokens // q)
    reachable = sizes[: bisect.bisect_left(sizes, limit) + 1]
    shapes.update((min(n, limit), q) for n in reachable if limit >= 1)
return sorted(shapes, key=lambda shape: (shape[1], shape[0]))
```

本例两组尺寸合并后最大 token 档是 512，未额外限制 Decode token 数，因此 limit = min(8, 512 // 1) = 8。返回 [(1,1), (2,1), (4,1), (8,1)]。取 (4,1) 代入上面的构造函数，得到 D4，固定 4 条请求、4 个 token。

为什么切片要加 1？如果只把 token 预算改成 6，`bisect_left` 在 [1,2,4,8] 中找到下标 3。切片保留 8，再由 min(8,6) 把它压成 6。这样 5、6 条请求仍有档可用。

### 3.2 Prefill 和混合批次：256 个 token 怎样变成 P256？

这段循环和 Decode 循环并列。

```python
for num_tokens, num_active_loras in product(
    prefill_sizes, self.lora_capture_cases
):
    if mixed_mode:
        num_reqs = None
        if mixed_mode == CUDAGraphMode.FULL:
            num_reqs = min(num_tokens, self.max_num_reqs)
        desc = BatchExecutionDescriptor(
            cg_mode=mixed_mode,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=num_active_loras,
        )
        token_keyed_descs.append(desc)
```

外层循环依次取 128、256、512。走到 256 时，`mixed_mode` 是 PIECEWISE，跳过 FULL 的 if，`num_reqs` 保持 None。P256 固定总 token 档位，容纳多种请求组合。比如 197 个 Prefill token 加三条各 1 个 token 的 Decode，整批共 200 个，走同一个通用档。

### 3.3 两路汇合，哪张表决定启动时跑哪些档？

```python
for desc in decode_descs + token_keyed_descs:
    descs_by_mode[desc.cg_mode].append(desc)
for mode, descs in descs_by_mode.items():
    descs.sort(key=lambda d: d.num_tokens, reverse=True)
    self._capture_descs[mode] = descs
```

这里把两份描述符合并，按模式分组、组内从大到小排序。下面第一张表就是稍后 `capture()` 的循环输入。后两张表仅方便正式请求查找。

```python
# ① 启动时遍历，每个档位只列一次
self._capture_descs = {
    PIECEWISE: [P512, P256, P128],
    FULL: [D8, D4, D2, D1],
}

# ② 推理时按请求数查。键为 (每请求 Q 数, LoRA 数, 微批数)
self._decode_descs[(1, 0, 1)] = [D1, D1, D2, D4, D4, D8, D8, D8, D8]

# ③ 推理时按 (总 token 数, LoRA 数) 查通用候选
self._candidates[(200, 0)] = [P256]
```

下标 3 和 4 都引用 D4，129 到 256 都能指向 P256。重复引用方便查表。此时 self.graphs 还是空字典。接下来捕获只跟第一张表走。

源码 · [描述符和三张表](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L315-L430) · [形状计算](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/config/compilation.py#L54-L76)

### 3.4 为什么 3 个 Decode token 也能查到 P128？

**`_candidates` 回答的是「只看本轮 token 总数和 LoRA 数，哪些通用档位值得尝试？」** 建表时还没有真实请求。键里没有 Prefill 或 Decode 这个字段，所以纯 Decode、纯 Prefill 和混合批次都能查这张表。

沿用上面的配置，P128 是 128 个 token 的 PIECEWISE 档位，P 代表 PIECEWISE。假设没有启用 LoRA，字典展开后大致如下。

```python
# 键 = (本轮 token 总数, LoRA 数)，值 = 候选描述符列表
self._candidates = {
    (1,   0): [P128],
    (3,   0): [P128],
    # ... 省略中间的键
    (128, 0): [P128],
    (129, 0): [P256],
    (200, 0): [P256],
    (256, 0): [P256],
    (257, 0): [P512],
    # ...
    (512, 0): [P512],
}
```

为什么 3 对应 P128？本例最小的通用档就是 128。`_init_candidates()` 按尺寸从小到大遍历，用 `groupby` 把同一尺寸的描述符放到一起，再把这组引用填到上一档尚未覆盖的区间。P128 覆盖 0～128，P256 接着覆盖 129～256。同一尺寸可能有不同微批配置，所以值用列表保存。

**查到 P128，最终就跑 P128 吗？** 看两个总数相同的批次。

| 本轮请求组成 | 通用表查到 | 加入 Decode 专用候选后 | 本例最终选择 |
|---|---|---|---|
| 3 条 Decode，各算 1 个 token | `[P128]` | `[D4, P128]` | D4 |
| 1 条 Prefill 算 2 个 token，1 条 Decode 算 1 个 | `[P128]` | `[P128]` | P128 |

第一批符合 uniform Decode 条件，`dispatch()` 会把专用表中下标 3 对应的 D4 插到队首。D4 通过兼容性检查就直接返回。第二批没有专用候选，只有通用档参与检查。

为什么同一张分段图能处理不同的请求组合？以 QKV 投影为例，补齐到 P128 后，参与投影的输入形状都是 `[128, hidden_size]`。每行独立做线性变换，无需知道请求边界。到了作为分段边界的 Attention，才根据本轮的 `attn_metadata` 区分请求、查各自的 KV Cache。这也解释了第 3.2 节里 P128 这类描述符为什么可以让 `num_reqs=None`。

源码 · [按区间填表](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L412-L430) · [组合候选并检查兼容性](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L561-L605)

回到启动流程。现在退出 `_init_candidates()`。等 Worker 完成 KV Cache 分配和绑定，控制权回到第 1 节最后一行 `self.model_executor.compile_or_warm_up_model()`。

## 4. 第二次调用：Worker 预热后进入 capture_model()

```text
EngineCore.__init__()
└─ EngineCore._initialize_kv_caches()
  └─ Executor.compile_or_warm_up_model()
    └─ Worker.compile_or_warm_up_model()
      └─ Worker._compile_or_warm_up_model()
        └─ GPUModelRunner.capture_model()
          └─ ModelCudaGraphManager.capture()
             └─ CudaGraphManager.capture()
```

前半段的 self 是 Worker。调用 `self.model_runner.capture_model()` 后，self 才切换到 GPUModelRunner。

`Worker._compile_or_warm_up_model()` 先处理编译预热。`warmup_sizes` 是需要单独跑 `_dummy_run()` 的尺寸，`cg_capture_sizes` 是图捕获会覆盖的 token 尺寸。重合的尺寸会从单独预热中移除，因为管理器随后会逐档预热。

```python
if not self.model_config.enforce_eager:
    with self._get_cudagraph_capture_context():
        cuda_graph_memory_bytes = self.model_runner.capture_model()
```

`GPUModelRunner.capture_model()` 用 `needs_capture()` 检查 `_capture_descs` 是否有任务。普通文本 Qwen3 走 decoder 分支，记录空闲显存，把模型、`input_buffers`、`block_tables`、`attn_groups` 和 KV 配置交给管理器。此时还没有用户请求。

源码 · [Worker 预热与触发](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu_worker.py#L1073-L1158) · [Runner 入口](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1172-L1224)

```python
if capture_decoder:
    input_buffers = self.input_buffers
    if self.pcp_manager is not None:
        input_buffers = self.pcp_manager.input_buffers
    self.cudagraph_manager.capture(
        self.model,
        self.model_state,
        input_buffers,
        self.intermediate_tensors,
        self.block_tables,
        self.attn_groups,
        self.kv_cache_config,
        # …
    )
```

这里的 `self.cudagraph_manager` 就是第 1 节创建的实例，清单已经在它身上，因此调用时只需传入模型和缓冲区等执行资源。

## 5. 进入管理器，捕获清单终于用上了

子类 `ModelCudaGraphManager.capture()` 先定义 `create_forward_fn`，再把它交给父类。先顺着 `super()` 读父类循环，看到回调时再回来。

```python
super().capture(create_forward_fn, progress_bar_desc)
```

```python
for mode in [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL]:
    if mode not in self._capture_descs:
        continue

    descs = self._capture_descs[mode]
    # …
    for desc in descs:
        # Prepare inputs and get forward function
        forward_fn = create_forward_fn(desc, warmup=True)

        # Warmup
        forward_fn(CUDAGraphMode.NONE)
```

外层先 PIECEWISE 后 FULL，便于后续较小的整图复用图内存池。内层按第 3 节排好的清单逐档取 desc。顺序为 P512 → P256 → P128 → D8 → D4 → D2 → D1。这里的七个档位不等于七张 CUDA 图，一个 PIECEWISE 档可以包含多个片段。

### 5.1 create_forward_fn 准备数据，forward_fn 执行模型

跟进循环里的 `create_forward_fn`(desc, warmup=True)。它定义在子类 `capture()` 里，父类调用它拿到 `forward_fn`，再用 NONE 模式预热。

```python
num_tokens = desc.num_tokens
num_reqs = desc.num_reqs or min(num_tokens, self.max_num_reqs)
```

D4 用 4 条模拟请求、4 个 token。P256 的 `num_reqs` 为 None，本例临时用 min(256, 8) = 8 条模拟请求。这个 8 只用于构造输入，P256 仍允许别的请求数。

`create_forward_fn()` 从持久缓冲区取 `input_ids`[:`num_tokens`] 和 positions[:`num_tokens`]，再由 `prepare_inputs_to_capture()` 构造模拟批次的 `attn_metadata` 和按层组织的 `slot_mappings`。前者描述 Attention 如何读序列和块表，后者描述新 KV 的写入位置，模拟槽位用 `PAD_SLOT_ID` 填充。

返回的 `forward_fn` 记住这些输入。调用它时才通过 `set_forward_context()` 把元数据提供给 Attention，并执行模型。`desc.cg_mode` 决定这档最终要捕获什么，传给 `forward_fn` 的 `cg_mode` 决定这一次怎么跑，所以 D4 和 P256 都先用 NONE 预热。

源码 · [子类准备前向](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L743-L859) · [模拟元数据](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L899-L986) · [父类循环](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L459-L553)

```python
if (
    desc.cg_mode == CUDAGraphMode.PIECEWISE
    and not self.use_breakable_cg
):
    forward_fn(CUDAGraphMode.PIECEWISE)
else:
    # Capture with fresh attention state.
    forward_fn = create_forward_fn(desc, warmup=False)
```

这就是预热之后的分叉。P256 在 if 中沿用刚才的输入。D4 进入 else，重新准备一次 Attention 状态，再交给整图捕获。

## 6. 预热后分两条路，图也存在不同位置

```text
CudaGraphManager.capture()  # 每个档位预热后
├─ PIECEWISE
│  └─ forward_fn(PIECEWISE)
│     └─ run_pw_graph() → 模型前向
│        └─ 各片段的 CUDAGraphWrapper 保存图
└─ FULL
   ├─ torch.cuda.graph 上下文
   │  └─ forward_fn(FULL)
   └─ 退出上下文后由管理器保存整图
```

下面分别跟一次 P256 和 D4，看看图最终由谁保存。

### 6.1 P256 · Prefill 或混合批次 → PIECEWISE

先跟 if 分支走到模型内部。下方保存图的 self 是当前片段的 Wrapper。

默认编译分段路径复用刚才的 `forward_fn`，调用 `forward_fn`(PIECEWISE)。它把精简的 BatchDescriptor(`num_tokens`=256, `num_active_loras`=0) 放进 ForwardContext，再调用 `run_pw_graph()` 进入模型。

模型走到可捕获的片段时，各自的 CUDAGraphWrapper 负责录图。作为切分点的普通 Attention 仍要执行，所以也需要元数据，只是 `prepare_attn()` 使用 `for_capture`=False。

```python
# 每个片段的 wrapper 各自保存
entry = self.concrete_cudagraph_entries[batch_descriptor]
# entry.cudagraph 保存这个片段的图
# entry.output 引用这个片段的输出
```

管理器组织整轮捕获。各片段自己保管图和输出，因此捕获回调在 PIECEWISE 分支直接返回，管理器的 self.graphs 中没有 P256。

源码 · [分段调用](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L826-L856) · [Wrapper 存图](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/compilation/cuda_graph.py#L254-L339)

### 6.2 D4 · Uniform Decode → FULL

回到父类循环的 else 分支，这里的 self 是图管理器。

父类再次调用 `create_forward_fn`，重新准备捕获状态。此时 Attention 也在整图里，`prepare_attn()` 使用 `for_capture`=True。以下保留核心调用，省略显存池和 offload 同步。

```python
forward_fn = create_forward_fn(desc, warmup=False)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, pool, stream=self._capture_stream(desc)):
    forward_fn(CUDAGraphMode.FULL)
self.graphs[desc] = graph
```

进入 with 后，`forward_fn` 设置上下文，调用 model(**`model_inputs`)，再由 `store_capture_output()` 把输出写到 `self.hidden_states`[:4]。这次写入也被录进图。退出 with 后，管理器用 D4 描述符保存整图。

D1、D2、D4、D8 各有一张图，但单卡下共用管理器的 `hidden_states` 输出缓冲区，分别写前 1、2、4、8 行。这里保留的是可反复写入的空间，不保存每次前向的历史结果。

源码 · [整图捕获和保存](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L519-L553) · [输出缓冲区](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/cudagraph_utils.py#L698-L742)

## 7. 捕获结束，回到 GPUModelRunner

父类完成所有档位后设置 `_graphs_captured`=True。回到 `capture_model()`，普通 Qwen3 的 `capture_inner_cudagraphs()` 默认不做额外捕获。Runner 记录捕获前后的空闲显存差，正式捕获后锁定工作区，避免扩容使已记录的地址失效。

回看源码时记住三个落点：要录哪些图看 `_capture_descs`；找 D4 整图看管理器的 graphs；找 P256 片段看各个 Wrapper 的 `concrete_cudagraph_entries`。下一步再从 `execute_model()` 看真实批次怎样使用这些图。

源码 · [捕获收尾](https://github.com/vllm-project/vllm/blob/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1/vllm/v1/worker/gpu/model_runner.py#L1216-L1260)
