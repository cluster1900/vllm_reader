---
title: "第05章 KV Cache 内存管理"
status: draft
source_repository: vllm-project/vllm
source_path: ../vllm
source_commit: 0219e1a3ead00322fb63023ee511f4b0e7c22d5a
source_branch: main
source_dirty: false
verified_at: 2026-12-25
content_complete: true
runtime_verified: false
audience: "初中级程序员和软件工程类学生；具备 Python 基础，不要求推理系统背景"
pedagogy_reviewed_at: 2026-12-25
scope: "KV Cache 两轴抽象与分组、显存初始化与可扩展提交、block 生命周期、prefix caching、partial-tail CoW 与基础 offload 边界"
prerequisites:
  - 第01章
  - 第04章
---

# 第05章 KV Cache 内存管理

> 历史 token 的 K/V 分散在显存页中，Scheduler 如何知道它们在哪里、还能不能继续分配，
> 又怎样让另一个请求复用同一段前缀？

## 本章定位

第 01 章解释了自回归推理为什么需要保存历史 K/V，第 04 章解释了 Scheduler 为什么每轮都要向 `KVCacheManager` 申请 slot。本章进入两者之间的内存管理层：把“请求已经计算了多少 token”翻译成“哪些物理 block 正在保存这些 token 的状态”。

KV Cache 不是一个 Python 字典，也不只是一块 GPU tensor。阅读当前 vLLM V1 实现时，需要同时看清四个层次：

1. Worker 上真正保存 K/V 或递推状态的设备内存；
2. 描述每层缓存物理格式与分配策略的 `KVCacheSpec`、`ManagerConfig`、`KVCacheLayerConfig` 与 `KVCacheGroup`；
3. EngineCore 中代表物理页所有权的 `KVCacheBlock` 元数据；
4. 每个请求按逻辑 token 顺序维护的 block table。

本章绑定源码 revision `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`（vLLM `main`，2026-12-25 核对源码引用）。文中区分三种证据：

- **源码事实**：能在当前锁定 revision 的实现或测试中直接定位。
- **设计含义**：由多处源码事实共同推出的系统解释。
- **教学模型**：随书的无依赖最小实现，用来观察状态变化，不等价于完整 vLLM。

## 阅读目标

读完本章后，你应该能够：

1. 从 layer、KV head、head size、dtype 和上下文长度估算普通 Attention 的 KV 容量，并做单位检查。
2. 解释为什么 GQA、TP head 复制、MLA、Sliding Window 和 Mamba 会改变简单公式。
3. 区分四层对象：设备显存、两轴配置（物理规格 `KVCacheSpec` + 分配策略 `ManagerConfig`）、`KVCacheBlock` 元数据和请求 block table。
4. 追踪启动阶段从 `get_kv_cache_layer_configs()`、显存 profiling 到 `num_blocks` 与 Extensible KV 定稿的完整链路。
5. 解释 `KVCacheManager`、`KVCacheCoordinator`、`SingleTypeKVCacheManager` 和 `BlockPool` 的职责分工。
6. 逐阶段读懂 `allocate_slots()`，理解它为什么先预测容量、再修改状态。
7. 解释 prefix hash chain、最后 token 重算、lookahead 哈希和引用计数共享。
8. 区分“请求释放引用（free）”和“从 prefix cache 淘汰缓存键（eviction）”，理解 free queue 如何同时服务分配和近似 LRU 淘汰。
9. 理解特定混合 KV 路径中的 partial-tail 注册、copy-on-write 与 Mamba 独立 prefill checkpoint。
10. 说明本层与 Scheduler 抢占、PagedAttention 寻址和外部 KV connector 的职责边界。

## 如何阅读本章

可以把 KV Cache 管理类比成一座标准化仓库：

- **仓库与货位**：GPU 上预分配的 backing allocation（底层连续显存池）是仓库建筑，物理 block ID 是统一编号的货位；
- **货架规格 vs 货位管理策略**：每层需要存什么形状的数据、每格占多大，是“货架规格”（`KVCacheSpec`）；这排货位是只进不出、滑窗淘汰，还是只留最新状态，是“管理策略”（`ManagerConfig`）；
- **货位分组**：规格兼容且管理策略相同的层共用一套货位清单（`KVCacheGroup`）；
- **货位清单与共享**：每个请求的 block table 记录自己占用了哪些货位编号；prefix cache 让不同请求共享已经装好相同前缀的货位。

这个类比能帮你快速抓住所有权，但物理 tensor、元数据对象和逻辑 token block 仍要严格区分。

**先认清四个高频词。** 引用计数（`ref_cnt`）记录一页当前被多少请求持有；hash 是整段前缀的内容指纹；**free** 是请求归还持有关系，**eviction** 是清除缓存查找键以便页面改作他用；**CoW（写时复制）** 表示共享或已登记缓存的页面需要继续写入时，先复制出一份私有副本再修改。

**第一遍走法：** 先读 5.1–5.4、5.5.1–5.5.3、5.6.1–5.6.3、5.7–5.14，再运行 5.19 的教学模型与测试；涉及容量公式时先做单位检查。5.5.4–5.5.5 的多 group 规划细节、5.6.4–5.6.5 的并发估算与 Extensible KV，以及 5.15–5.18 的 partial-tail CoW、Mamba checkpoint、滑窗与外部 KV connector 留作第二遍阅读。

**停下来算一题：** 一页的 `ref_cnt = 2`，请求 A 结束后能直接分给新请求覆写吗？不能，A 结束只把 `ref_cnt` 从 2 降到 1，请求 B 还在用；即使 B 也结束让 `ref_cnt` 降到 0，它的前缀 hash 仍会保留到页面被再次挑走淘汰的那一刻。

## 5.1 KV Cache 为什么成为容量瓶颈

模型权重在服务启动后基本固定，而请求占用的 KV block 数会随上下文增长。对 decoder-only Transformer 来说，每处理一个新 token，每个 self-attention 层都会产出一份 K 和一份 V，并在后续每个 token 的 attention 中反复读取。

```mermaid
flowchart LR
    T0["token 0"] --> L0K["K/V: all layers"]
    T1["token 1"] --> L1K["K/V: all layers"]
    T2["token 2"] --> L2K["K/V: all layers"]
    TN["token N"] --> LNK["K/V: all layers"]
    L0K --> FUT["future attention"]
    L1K --> FUT
    L2K --> FUT
    LNK --> FUT
```

> **读图方法：** 从左向右看：每个历史 token 都会在所有 attention 层留下 K/V 状态，并持续汇入右侧的 `future attention`。图中的关键结论是 KV 生命周期跨越整个生成过程，而不是算完当前步就能丢弃。

如果不缓存历史 K/V，生成第 `t` 个 token 就得重算前 `t - 1` 个 token 的投影。KV Cache 用持续占用的显存换取免重复计算，因此在线服务的并发同时受两条上限约束：

```text
计算上限：一轮 step 能处理多少 token（token budget）
容量上限：当前显存能同时保存多少仍可能被读取的历史状态（KV blocks）
```

Continuous Batching 可以填满计算资源，但不能凭空变出 KV 容量。哪怕 Scheduler 本轮还有 token budget，只要 `allocate_slots()` 返回 `None`，该请求就不能继续增长。

```mermaid
flowchart TD
    B["本轮还有 token budget"] --> A{"KV slot 足够吗"}
    A -->|"是"| RUN["加入本轮 scheduled requests"]
    A -->|"否"| P["尝试抢占 running 或暂停接纳 waiting"]
    P --> R["释放被抢占请求的 block"]
    R --> A
```

> **读图方法：** 从上向下看调度与 KV 容量的互动：左边“是”分支进入本轮执行，右边“否”分支会促使 Scheduler 停下新准入或抢占已有请求释放 block，再重新判断容量。

### 5.1.1 权重显存与 KV 显存的差异

把模型权重和 KV Cache 放在一起对比，能立刻看出为什么后者需要专门的分页管理器：

| 属性 | 模型权重 | KV Cache |
|---|---|---|
| 生命周期 | 通常贯穿服务进程 | 物理池长期驻留；请求引用随进入、增长、完成动态变化 |
| 决定因素 | 参数量、权重量化 | 活跃上下文长度、缓存规格、KV dtype、并行方式 |
| 是否共享 | 所有请求读同一份 | 可按相同 prefix 共享部分 block |
| 管理难点 | 加载与张量分片 | 动态分配、回收、内部碎片、前缀命中、淘汰 |

### 5.1.2 为什么请求结束后，`nvidia-smi` 显存占用仍然很高？

很多新手第一次跑 vLLM 都会被这个现象吓到：请求早就全部结束了，为什么 `nvidia-smi` 里显存还占着 90%？

**单凭这一现象不能判定显存泄漏，也不能排除泄漏。** vLLM 在启动时就把 KV Cache 预分配成可复用的物理内存池（或按 Extensible KV 路径在 warmup 后定稿提交整段容量）。请求结束时，`BlockPool.free_blocks()` 释放的是池内 block 的所有权引用，并不会把整块 GPU backing allocation 还给操作系统；因此 `nvidia-smi` 看到的进程显存高位不变，属于正常池化现象。

真正排查泄漏应该看两点：第一，相同负载重复运行后，进程显存是否**持续上涨**；第二，请求结束后，EngineCore 侧的 KV usage 与 block 引用是否如期回落。

[源码] `vllm/v1/worker/utils.py` - `request_memory`

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker.determine_available_memory`

[源码] `vllm/v1/core/block_pool.py` - `BlockPool.free_blocks`

## 5.2 普通 Attention 的容量公式

先从最常见的 dense decoder-only Attention 建立数量级直觉。忽略 padding、量化 scale 元数据和 head 复制时，单张 GPU（一个 TP rank）上每个 token 的 KV 字节数为：

$$
M_{\mathrm{tok}}=2\times L\times H_{\mathrm{kv,local}}\times d_h\times b_{\mathrm{elem}}
$$

**白话：** 每处理一个 token，每一层都要把它的 K 和 V 各存一份；这个公式数的是“一个 token 的 KV 在这张卡上总共占多少字节”。

**其中：**

- `2` 表示 K 和 V 两份；
- $L$ 是本 rank 上保存 KV 的 attention 层数（层）；
- $H_{\mathrm{kv,local}}$ 是本 rank 上的 KV head 数（个，和 TP 的关系见 §5.2.2）；
- $d_h$ 是每个 head 的维度（元素）；
- $b_{\mathrm{elem}}$ 是每个元素的字节数（byte/元素，例如 BF16 为 2）；
- $M_{\mathrm{tok}}$ 是结果，即每 token 的 KV 字节数（byte/token）。

**怎么算出来：**

1. 一层内，K 有 $H_{\mathrm{kv,local}}d_h$ 个元素，V 同样，合计 $2H_{\mathrm{kv,local}}d_h$ 个元素；
2. 乘以层数 $L$，得到一个 token 在全部层上的元素总数 $2LH_{\mathrm{kv,local}}d_h$；
3. 乘以每元素字节数 $b_{\mathrm{elem}}$，得到字节数。

单位检查：元素 $\times$ (byte/元素) = byte，因为按单 token 计数，结果单位为 byte/token。

**核对：** 随书教学脚本 `examples/ch05_kv_cache_blocks.py` 的 `kv_bytes_per_token` 按此式实现，由 `tests/test_ch05_kv_cache_blocks.py` 的 `test_llama3_8b_style_capacity` 固定；真实源码里每 rank 的 KV head 数由 `ModelConfig.get_num_kv_heads` 给出（`vllm/config/model.py`）。

对于长度为 $S$ 个 token 的序列和大小为 $B_{\mathrm{blk}}$ 的 block，有：

$$
M_{\mathrm{seq}}=S\times M_{\mathrm{tok}}
$$

$$
M_{\mathrm{blk}}=B_{\mathrm{blk}}\times M_{\mathrm{tok}}
$$

**白话：** 整条序列大约占“token 数 $\times$ 每 token 字节”，一个 block 固定占“每块容量 $\times$ 每 token 字节”。

**其中：** $S$ 是序列需要存 KV 的 token 数（token）；$B_{\mathrm{blk}}$ 是 block 大小（token/block）；$M_{\mathrm{seq}}$ 和 $M_{\mathrm{blk}}$ 分别是整条序列和单个 block 的字节数（byte）。

**怎么算出来：** 每个 token 大小相同，故 $S$ 个 token 近似占 $S\times M_{\mathrm{tok}}$；一个 block 固定预留 $B_{\mathrm{blk}}$ 个槽位，因此恒占 $B_{\mathrm{blk}}\times M_{\mathrm{tok}}$。请求实际按整块占用 $\lceil S/B_{\mathrm{blk}}\rceil\times M_{\mathrm{blk}}$，比 $M_{\mathrm{seq}}$ 多出尾块空位（见 §5.3）。单位检查：token $\times$ (byte/token) = byte。

**核对：** `examples/ch05_kv_cache_blocks.py` 中的 `block_bytes` 与 `tests/test_ch05_kv_cache_blocks.py` 固定了 block size 为 16 和 64 时的算例。

```mermaid
flowchart LR
    L["layers L"] --> MUL["连乘"]
    H["local KV heads"] --> MUL
    D["head size d_h"] --> MUL
    DT["dtype bytes b_elem"] --> MUL
    KV["K + V = 2"] --> MUL
    MUL --> BT["M_tok: bytes / token"]
    BT --> BS["乘 B_blk"]
    BS --> BB["M_blk: bytes / block"]
```

> **读图方法：** 从左侧五个输入因子一路向右乘出 `M_tok`（每 token 字节），再乘以 `B_blk` 得到单块字节 `M_blk`。漏掉任意一个因子，算出来的容量都会成倍偏差。

### 5.2.1 一个 Llama 3 8B 风格的计算

用一组常见参数建立具体手感。未显式传入 `--block-size` 时，配置默认 `CacheConfig.DEFAULT_BLOCK_SIZE` 为 **64**（由 `_apply_block_size_default` 填入）。这只是配置起点：启动时 `Platform.update_block_size_for_backend` 会分阶段调整：

1. 若用户未指定 `--block-size`，由 `_preferred_block_size_for_backends` 按 attention backend 偏好和共同支持集合选择：单 backend 直接采用其 `get_preferred_block_size`；多 backend 若全都支持默认值，则在各方偏好完全一致且共同支持时采纳该偏好、偏好不一致时沿用默认值；仅当至少一个 backend 拒绝默认值时，才在各 backend 支持尺寸的最小公倍数（`math.lcm`）候选中寻找最小共同支持值；
2. 若为混合模型，`_align_hybrid_block_size` 会对齐 attention block 与 Mamba page；
3. 若存在跳过量化的异构 KV 层，`_align_heterogeneous_kv_block_size` 会进一步对齐。

另外，CPU 平台在 `CpuPlatform.update_block_size_for_backend` 中把未指定 `--block-size` 时的默认偏好起点设为 128，并在 `CpuPlatform.check_and_update_config` 中针对参考路径 CPU MLA（固定为 16）和 DeepSeek-V4 CPU（固定为 256）强制覆盖用户指定值。

下表先按默认 `block_size = 64` 演示手算方法：

| 参数 | 值 |
|---|---:|
| layer 数 $L$ | 32 |
| KV head 数 $H_{\mathrm{kv}}$ | 8 |
| head size $d_h$ | 128 |
| KV dtype | BF16，$b_{\mathrm{elem}}=2$ byte |
| TP | 1（故 $H_{\mathrm{kv,local}}=8$） |
| block size $B_{\mathrm{blk}}$ | 64 tokens（配置默认） |

**白话：** 把表中数字依次代入上节公式，先算 1 个 token，再算 1 个 block，最后算一条 8192-token 序列。

**其中：** $L=32$、$H_{\mathrm{kv,local}}=8$、$d_h=128$、$b_{\mathrm{elem}}=2$ byte、$B_{\mathrm{blk}}=64$ token、$S=8192$ token。

每 token：

$$
\begin{aligned}
M_{\mathrm{tok}} &= 2\times32\times8\times128\times2\;\frac{\mathrm{byte}}{\mathrm{token}}\\
&=131072\,\frac{\mathrm{byte}}{\mathrm{token}}=128\,\frac{\mathrm{KiB}}{\mathrm{token}}.
\end{aligned}
$$

每 block：

$$
M_{\mathrm{blk}}=(64\,\mathrm{token})\times128\,\frac{\mathrm{KiB}}{\mathrm{token}}=8\,\mathrm{MiB}.
$$

8192-token 序列：

$$
M_{\mathrm{seq}}=(8192\,\mathrm{token})\times128\,\frac{\mathrm{KiB}}{\mathrm{token}}=1\,\mathrm{GiB}.
$$

**怎么算出来：**

1. 每 token：$2\times32=64$ 份 K/V $\to$ $64\times8=512$ 个 head 片 $\to$ $512\times128=65\,536$ 个元素 $\to$ $\times2=131\,072$ byte $=128$ KiB；
2. 每 block：$64\times128\ \mathrm{KiB}=8192\ \mathrm{KiB}=8$ MiB（对照：若 `block_size=16`，则每块 2 MiB）；
3. 8192-token 序列：$8192\times128\ \mathrm{KiB}=1\,048\,576\ \mathrm{KiB}=1$ GiB；交叉验证：$8192\div64=128$ 个 block，$128\times8\ \mathrm{MiB}=1$ GiB，两条路结果一致。

**核对：** 运行随书脚本或 `tests/test_ch05_kv_cache_blocks.py` 中的 `test_llama3_8b_style_capacity` 即可复算。

[源码] `vllm/config/cache.py` - `CacheConfig.DEFAULT_BLOCK_SIZE`、`_apply_block_size_default`

[源码] `vllm/platforms/interface.py` - `Platform.update_block_size_for_backend`、`_preferred_block_size_for_backends`

[源码] `vllm/platforms/cpu.py` - `CpuPlatform.update_block_size_for_backend`、`CpuPlatform.check_and_update_config`

### 5.2.2 TP 不能总按 $1/\mathrm{TP}$ 生搬硬套

当总 KV head 数能被 $\mathrm{TP}$ 整除时，每张卡均匀分担一份 head：

$$
H_{\mathrm{kv,local}}=\frac{H_{\mathrm{kv}}}{\mathrm{TP}}.
$$

**白话：** 能均分时，每卡只存自己那一份 KV head，单卡 KV 显存按 $\mathrm{TP}$ 倍缩小。

**其中：** $H_{\mathrm{kv}}$ 是模型总 KV head 数（个）；$\mathrm{TP}$ 是 tensor parallel 路数；$H_{\mathrm{kv,local}}$ 是单卡 KV head 数（个）。

**怎么算出来：** 代入 §5.2.1 的 $H_{\mathrm{kv}}=8$ 并比较不同 $\mathrm{TP}$：

| $\mathrm{TP}$ | $H_{\mathrm{kv,local}}$ | 单卡 $M_{\mathrm{tok}}$ | 全卡合计 |
|---:|---:|---|---|
| 1 | 8 | 128 KiB | 128 KiB |
| 2 | 4 | 64 KiB | 128 KiB |
| 8 | 1 | 16 KiB | 128 KiB |
| 16 | 1（复制，不是 0.5） | 16 KiB | 256 KiB |

关键转折在 $\mathrm{TP}=16$：`ModelConfig.get_num_kv_heads` 按 `max(1, total_num_kv_heads // tensor_parallel_size)` 计算；当 $\mathrm{TP}>H_{\mathrm{kv}}$ 时，多张卡不得不复制同一个 KV head，全卡总占用反而变成 2 倍。此外，MLA 在 decode 阶段按单头 latent 处理，同一函数直接返回 1。

**核对：** `vllm/config/model.py` 中的 `ModelConfig.get_num_kv_heads`；随书 `tests/test_ch05_kv_cache_blocks.py` 的 `test_tp_splits_kv_heads_in_teaching_formula` 仅验证整除情形。

除 head 复制外，DCP/PCP 上下文并行（Decode/Prefill Context Parallelism，把长序列的 token 按位置切分到多张卡保存与计算，详见第 09 章）、KV 量化（例如 FP8/INT8/NVFP4 以及通过 `KVCacheDTypeHandler` / `register_kv_cache_dtype` 注册的平台自定义 KV dtype）和对齐 padding 都会改变真实字节数。因此正确的使用习惯是：用简单公式建直觉，用真实 `KVCacheSpec.page_size_bytes` 与启动日志中的 `KVCacheConfig` 做核对。

[源码] `vllm/config/cache.py` - `KVCacheDTypeHandler`、`register_kv_cache_dtype`、`get_kv_cache_dtype_handler`

[源码] `vllm/v1/kv_cache_interface.py` - `get_kv_quant_mode`、`KVQuantMode`

### 5.2.3 当前源码里的通用 page 公式

现实模型远不止 dense K/V：MLA 没有独立 V，某些稀疏/压缩缓存让多个 token 共用 1 个 state，另一些缓存一个 token 对应多个 state，Mamba 则保存多份递推状态张量。因此 `KVCacheSpec` 基类把“单层一页（page）的字节数”抽象为统一公式：

```text
unpadded_page_size_bytes = num_heads * num_states * state_content_size_bytes
```

其中：

- `num_heads`：该层一页里的 head 槽数（普通 `AttentionSpec` 默认为 `num_kv_heads`，packed 布局可由 `num_head_slots` 指定）；
- `num_states`：一页容纳的状态数，由 `get_num_kernel_states(block_size)` 给出——当 `tokens_per_state > 0` 时为 `block_size // tokens_per_state`（常规 attention 中 `tokens_per_state = 1`，即等于 $B_{\mathrm{blk}}$），否则为 `1`（状态不随 token 数线性增长，如 Mamba）；
- `state_content_size_bytes`：单个 `(head_slot, state)` 格子的字节数。默认 dense K/V 是 `(head_size + head_size_v) * dtype_size`；MLA 的 `MLAAttentionSpec` 令 `head_size_v = 0`；packed 量化布局可直接填入 `state_content_bytes`。

若设置了 `page_size_padded`，`page_size_bytes` 返回补齐后的大小（断言不小于未补齐大小），否则返回 `unpadded_page_size_bytes`。

**白话：** “一页（page）”就是一个 block 在**单层**里占的字节数，等于“head 槽数 $\times$ 每页状态数 $\times$ 每格字节数”。

**怎么算出来：** 取 §5.2.1 参数（8 个 KV head、$B_{\mathrm{blk}}=64$、`head_size = head_size_v = 128`、BF16）：

1. `state_content_size_bytes` $=(128+128)\times2=512$ byte；
2. `num_states` $=64\,//\,1=64$；
3. `unpadded_page_size_bytes` $=8\times64\times512=262\,144$ byte $=256$ KiB；
4. 乘以 32 层得 $32\times256\ \mathrm{KiB}=8\ \mathrm{MiB}$，与 §5.2.1 的 $M_{\mathrm{blk}}$ 完全一致。

单位检查：`num_heads`（个）$\times$ `num_states`（状态/页）$\times$ `state_content_size_bytes`（byte/(head·状态)）= byte/页。

**核对：** `vllm/v1/kv_cache_interface.py` 中 `KVCacheSpec.unpadded_page_size_bytes`、`page_size_bytes`、`num_states` 以及 `AttentionSpec.state_content_size_bytes`、`MLAAttentionSpec`。

[源码] `vllm/v1/kv_cache_interface.py` - `KVCacheSpec`、`AttentionSpec`、`MLAAttentionSpec`

## 5.3 从连续预留到分页 block

最直观的做法是给每个请求按 `max_model_len` 预留一整段连续 KV 空间，但推理服务事先不知道输出会有多长。假设最大长度为 16，三个请求实际只用 5、9、3 个 token：

```mermaid
flowchart TB
    subgraph C["按最大长度 16 连续预留"]
        A["请求 A: 用 5 / 浪费 11"]
        B["请求 B: 用 9 / 浪费 7"]
        D["请求 C: 用 3 / 浪费 13"]
    end
    subgraph P["按 B_blk=4 分页分配"]
        P1["请求 A: 2 blocks, 尾浪费 3"]
        P2["请求 B: 3 blocks, 尾浪费 3"]
        P3["请求 C: 1 block, 尾浪费 1"]
    end
```

> **读图方法：** 上下对比两种方案的浪费来源：上方连续预留总共浪费 $11+7+13=31$ 个槽位；下方分页只按需申请整块，浪费被压到每个请求的最后一个未满块，合计 $3+3+1=7$ 个槽位。

分页把物理显存切成固定大小的 page，请求的逻辑顺序连续，但物理 block ID 不必连续：

```text
请求逻辑 block:    0    1    2    3
物理 block ID:    17    3   91   42
```

分页同时解决了外部碎片、过度预留、跨请求前缀共享和按块逐步回收四个问题。但它仍然保留最后一块的**内部碎片**：

$$
N_{\mathrm{tail}}=\left(B_{\mathrm{blk}}-(S\bmod B_{\mathrm{blk}})\right)\bmod B_{\mathrm{blk}}
$$

**白话：** 请求按整块申请，最后一块通常装不满；这个公式算的就是最后一块里还空着几个 token 的位置。

**其中：** $S$ 是请求当前 token 数（token）；$B_{\mathrm{blk}}$ 是 block 大小（token）；$N_{\mathrm{tail}}$ 是尾块空位数（token），范围在 $0$ 到 $B_{\mathrm{blk}}-1$。

**怎么算出来：** 已有 $S\bmod B_{\mathrm{blk}}$ 个 token 填进最后一块，非零时空位为 $B_{\mathrm{blk}}-(S\bmod B_{\mathrm{blk}})$；刚好整除时外层再 $\bmod\,B_{\mathrm{blk}}$ 把 $B_{\mathrm{blk}}$ 折回 $0$。算例（$B_{\mathrm{blk}}=4$）：$S=5$ 得 $3$、$S=9$ 得 $3$、$S=3$ 得 $1$、$S=8$ 得 $0$。若取 §5.2.1 的 $M_{\mathrm{tok}}=128$ KiB，最坏情况下 $B_{\mathrm{blk}}=64$ 浪费 $63\times128\ \mathrm{KiB}\approx7.9\ \mathrm{MiB}$，$B_{\mathrm{blk}}=16$ 浪费 $1.875\ \mathrm{MiB}$。单位检查：所有量均为 token。

**核对：** 与上图算例及章末自检第 1 题一致。

注意：**block 不是越小越好**。block 变小确实减少尾块浪费，但会让 block table 更长、哈希和元数据开销上升，也会触碰 attention kernel 的对齐与吞吐约束。

## 5.4 四层对象：不要把 `KVCacheBlock` 当成 K/V

读源码时最容易犯的错误，是把 EngineCore 里的 `KVCacheBlock` 当成“装着张量数据的显存块”。实际上数据、布局描述、所有权元数据和请求映射分属四个层次：

```mermaid
flowchart TB
    subgraph Worker["Worker / GPU 设备侧"]
        MEM["backing allocation 连续显存"]
        T0["per-layer tensor views"]
        MEM --> T0
    end
    subgraph Config["配置与两轴描述"]
        LC["KVCacheLayerConfig = KVCacheSpec + ManagerConfig"]
        GRP["KVCacheGroup 共享 block table 的层"]
        TENSOR["KVCacheTensor 字节步长与偏移"]
        LC --> GRP --> TENSOR
    end
    subgraph Core["EngineCore / Scheduler 侧"]
        POOL["BlockPool 统一 ID 池"]
        META["KVCacheBlock 轻量元数据"]
        REQ["request block tables"]
        POOL --> META --> REQ
    end
    TENSOR -. "规定物理视图" .-> MEM
    META -. "block_id 编号索引" .-> MEM
    REQ -. "随 SchedulerOutput 传给 Worker" .-> T0
```

> **读图方法：** 图中三个虚线框代表三个空间：右上是启动规划产出的配置对象，右下是 EngineCore 进程里的纯 Python 元数据，左上是 Worker 进程里的真实 GPU 显存。实线是同侧构造关系，虚线是跨进程或跨层的索引关系——EngineCore 从不直接持有 GPU tensor，只传递 `block_id`。

### 5.4.1 `KVCacheTensor`：物理 allocation 的视图说明

`KVCacheTensor` 描述一组同构层在底层 backing allocation 中的切分方式，核心字段包括总大小 `size`、包含的层名列表 `layers`、层步长 `layer_stride`、块步长 `block_stride`、起始偏移 `offset` 以及是否常驻主机内存 `host_resident`。

第 `l` 层、第 `b` 号 block 在 backing allocation 中的起始字节偏移为：

```text
offset + l * layer_stride + b * block_stride
```

**白话：** 从起始偏移出发，先跳过前面整层，再跳过前面整块，就得到这一页的起始地址。

**其中：** `offset` 是第 0 层第 0 块的字节偏移；`l` 是层在 `layers` 中的下标；`b` 是物理 `block_id`；`layer_stride` 和 `block_stride` 分别是相邻两层、相邻两块之间的字节步长。

**怎么算出来：** 物理布局由 `KVCacheLayout`（`vllm/v1/kv_cache_layout.py`，定义逻辑 5 维 `[L, B, H, N, C]` 的物理排列）决定。以每页 256 KiB、`num_blocks = 1000`、`offset = 0`、求 `l = 2, b = 5` 为例：

- **layer-outer**（如 `LBNHC`、`LBHNC`，每层连续存放全部 block）：`layer_stride = 256 × 1000` KiB，`block_stride = 256` KiB $\implies 2\times256\,000 + 5\times256 = 513\,280$ KiB；
- **block-outer**（如 `BLHNC`、`BLNHC`，每块把本组所有层的页打包在一起）：若该组 3 层共 768 KiB，则 `layer_stride = 256` KiB，`block_stride = 768` KiB $\implies 2\times256 + 5\times768 = 4352$ KiB。

单位检查：`offset`、`layer_stride`、`block_stride` 均为字节（或统一 KiB），下标无量纲，结果单位仍是字节。

**核对：** `vllm/v1/kv_cache_interface.py` 中 `KVCacheTensor` 与 `create_kv_cache_views`，以及 `vllm/v1/core/kv_cache_planning.py` 中的 `get_kv_cache_config_from_groups`。不同 `KVCacheGroup` 的 `KVCacheTensor` 可以从字节偏移 0 开始叠加别名（alias）同一块 backing allocation，因为统一分配器保证任意一个 `block_id` 在同一时刻只归属一个 group。

### 5.4.2 `KVCacheBlock`：EngineCore 侧的小元数据对象

`KVCacheBlock` 是一个带 `slots=True` 的轻量对象，核心字段只有：

- `block_id`：物理页编号（`0` 到 `num_gpu_blocks - 1`）；
- `ref_cnt`：当前有多少引用持有这一页；
- `pool`：所属 `BlockPool` 的弱引用（用于跨池延迟释放）；
- `block_hash` 与 `block_hash_num_tokens`：主前缀哈希键及其覆盖的 token 数；
- `prev_free_block`、`next_free_block`：侵入式空闲双向链表指针；
- `is_null`：是否为保留占位空洞块。

它不包含任何 GPU 张量，真正的数据读写全部发生在 Worker 侧。

### 5.4.3 请求 block table：逻辑位置到物理页

`KVCacheBlocks.blocks[i][j]` 的外层下标 `i` 是 cache group 序号，内层下标 `j` 是该组第 `j` 个逻辑 block。外层按 group 组织，是因为混合模型中不同 group 的 block size 和逻辑长度可以不同。

```mermaid
flowchart LR
    R["Request R"]
    R --> G0["group 0 block table: 8, 21, 4"]
    R --> G1["group 1 block table: 7, 12"]
    G0 --> P0["共享物理页空间 BlockPool"]
    G1 --> P0
```

> **读图方法：** 从左到右看一个请求如何同时持有多个 group 的逻辑表，而两张表里的整数编号都指向右侧同一个物理页 ID 空间。这也是第 06 章的入口：本章产生并维护 block table，下一章解释 attention backend 如何把 block table 翻译成显存读写地址。

[源码] `vllm/v1/core/kv_cache_manager.py` - `KVCacheBlocks`

## 5.5 两轴抽象：`KVCacheSpec`、`ManagerConfig` 与 `KVCacheGroup`

现代大模型的缓存形态越来越丰富：既有普通 Full Attention、压缩 latent 的 MLA、Sliding Window、Chunked Local Attention，也有 Mamba 递推状态、静态 sink、固定长度环形缓冲区（Circular Buffer）以及隐藏状态提取层。把所有组合都硬编码成一堆继承子类会迅速爆炸，因此当前 vLLM 采用了非常干净的**两轴解耦设计**。

### 5.5.1 为什么把“物理规格”和“分配策略”拆成两根轴

回到仓库类比：管理一个仓库其实在回答两个彼此正交的问题：

1. **物理货架规格（`KVCacheSpec`）**：这一层每一页在显存里长什么样、占多少字节、如何切分成 `[B, H, N, C]` 视图、是否按 DCP 分片？
2. **货位管理策略（`ManagerConfig`）**：这一层的页什么时候申请、什么时候可以回收、能不能参与前缀缓存、最多同时占几块？

两根轴拆开之后，同类物理结构可以自由搭配不同分配策略（例如同样是 `AttentionSpec` 或 `MLAAttentionSpec`，既可配 `FullAttentionManager`，也可配 `SlidingWindowManager` 或 `SinkFullAttentionManager`），不需要为每种排列组合新建 spec 子类：

```mermaid
flowchart LR
    subgraph Axis1["轴 1: 物理规格 KVCacheSpec"]
        S1["AttentionSpec: 常规 K/V 页"]
        S2["MLAAttentionSpec: 压缩 latent 页"]
        S3["HiddenStateCacheSpec: 隐藏状态提取页"]
        S4["MambaSpec: 多组件递推状态页"]
        S5["HiSparsePageSpec: 自管原始页"]
    end
    subgraph Axis2["轴 2: 分配策略 ManagerConfig"]
        M1["FullAttentionManager: 全历史保留"]
        M2["SlidingWindowManager: 滑窗回收 / bounded replay"]
        M3["ChunkedLocalAttentionManager: 局部块回收"]
        M4["MambaManager: 递推状态与 checkpoint"]
        M5["CircularBufferManager: 每请求固定 1 块环形缓存"]
        M6["CrossAttentionManager / HiSparseHostManager"]
    end
    Axis1 --> LC["KVCacheLayerConfig = spec + manager_config"]
    Axis2 --> LC
    LC -->|"can_share_block_table 归组"| GRP["KVCacheGroup: 共享同一套 block table"]
```

> **读图方法：** 先看左侧上下两个方框代表的“物理规格”和“分配策略”两根轴，它们在右侧汇合成每层一份的 `KVCacheLayerConfig`，再经分组规则合成 `KVCacheGroup`。读完应记住：物理页多大看 `KVCacheSpec`，何时回收和能否前缀命中看 `ManagerConfig`。

各主要物理规格与分配策略的职责对照如下：

| 轴 | 代表类型 | 回答的问题 / 生命周期特点 |
|---|---|---|
| 物理规格 | `AttentionSpec` | 常规 K/V 布局（支持 `head_size_v`、量化 mode、packed head slot） |
| 物理规格 | `MLAAttentionSpec` | 单份压缩 latent（`head_size_v = 0`，可选按 `alignment` 补齐 `page_size_padded`） |
| 物理规格 | `HiddenStateCacheSpec` | 供 `extract_hidden_states` 提取隐藏状态，独立分组不混入普通 attention |
| 物理规格 | `MambaSpec` | 继承 `MultiComponentSpec`，将 conv（短卷积历史） / SSM（状态空间递推状态）等多个状态张量打包成一页 |
| 物理规格 | `HiSparsePageSpec` | 供 HiSparse（分层稀疏 KV 缓存，支持热点块驻留 GPU、其余块常驻主机内存）自管原始页 |
| 分配策略 | `FullAttentionManager` | 保留全部可见历史 K/V，支持细粒度前缀查找；衍生子类含 `SinkFullAttentionManager`、`RSWAManager`（Reference Sliding Window，保留前缀参考区 + 最近滑窗）、`HiSparseHostManager` |
| 分配策略 | `SlidingWindowManager` | 窗口滑过后释放旧页并填 null；通过 `Params` 参数化 `sliding_window`、`extra_retained_tokens`、`bounded_replay`（前缀复用时只需重算有界尾部窗口即可恢复滑窗状态）；衍生子类含 `_TailBackedSlidingWindowManager`、`SparseSlidingWindowManager`、`DFlashSlidingWindowManager` |
| 分配策略 | `ChunkedLocalAttentionManager` | 仅保留当前 local chunk 与在途 token 所需页 |
| 分配策略 | `MambaManager` | 管理递推状态块、投机块、独立 prefill checkpoint 与 partial-tail 缓存 |
| 分配策略 | `CircularBufferManager` | 每请求只占 1 个固定环形块，关闭 prefix caching 与 slot mapping |
| 分配策略 | `CrossAttentionManager` | encoder-decoder 模型的交叉注意力，按最大 encoder 长度一次性分配 |

对于纯 encoder 层（`AttentionType.ENCODER_ONLY` / `ENCODER`），`Attention.get_kv_cache_config()` 直接返回 `None`，不占用任何 KV cache group。

`ManagerConfig` 本身是一个不可变、可哈希的 dataclass，只存两个字段：`manager_cls`（具体的 `SingleTypeKVCacheManager` 子类）和 `params`（该 manager 对应的冻结 `Params` 参数对象）。诸如 `prefix_cacheable`、`prefix_replay_tokens`、`sliding_window_reach` 和 `max_allocated_blocks_per_request` 这些策略问题，全部由 `KVCacheGroup` 转发给 `manager_cls` 结合 `manager_config` 回答，不再塞在物理 spec 里。

[源码] `vllm/v1/kv_cache_interface.py` - `ManagerConfig`、`KVCacheSpec`、`AttentionSpec`、`MLAAttentionSpec`、`HiddenStateCacheSpec`、`MambaSpec`、`HiSparsePageSpec`、`KVCacheLayerConfig`、`KVCacheGroup`

[源码] `vllm/v1/kv_cache_layout.py` - `KVCacheLayout`

[源码] `vllm/model_executor/layers/attention/attention.py` - `Attention.get_kv_cache_config`

### 5.5.2 每层配置 `KVCacheLayerConfig` 与共享 block table 分组 `KVCacheGroup`

模型里的每个带缓存层都会产出一条 `KVCacheLayerConfig(manager_config, spec, is_draft=...)`。其中 `is_draft` 标记该层是否属于投机解码草稿模型，并且设置 `compare=False`，不会影响相等判断（仅在分组尺寸启发式里避免很小的滑窗草稿桶把目标模型分组切得过细）。

随后，规划模块根据 `can_share_block_table(layer_configs)` 判断哪些层可以共享同一张 block table：

1. 所有层的 `manager_config` 完全相等（同一管理类 + 同一策略参数）；
2. 所有层的 `(spec.block_size, spec.dcp_sharded)` 相同；
3. 通过 `manager_cls.can_share_block_table(specs)` 校验（例如 `MambaManager` 额外要求同组每层 `page_size_bytes` 和 `tp_replicated` 一致）。

对于纯同类模型（如全部 32 层都是相同参数的 Full Attention），所有层满足条件，直接放进**一个** `KVCacheGroup`。对于混合模型，例如 10 层 Full Attention 加 20 层 Sliding Window，可看作重复 10 次 `(1 full, 2 sliding)`，规划器会把它们拆成 3 个各含 10 层的 `KVCacheGroup`，每组拥有一套独立的 block table：

```mermaid
flowchart TB
    MODEL["30 层混合模型: 10 Full + 20 Sliding"] --> PAT["按重复模式拆分: 10 x (1F + 2S)"]
    PAT --> G0["KVCacheGroup 0: 10 层 Full"]
    PAT --> G1["KVCacheGroup 1: 10 层 Sliding"]
    PAT --> G2["KVCacheGroup 2: 10 层 Sliding"]
    G0 --> BT0["block table 0"]
    G1 --> BT1["block table 1"]
    G2 --> BT2["block table 2"]
```

> **读图方法：** 从上向下看混合模型为什么要分成多个组：不是每种注意力类型只建 1 组（那样 10 层组和 20 层组每块字节差一倍，会浪费一半显存），而是尽量拆成层数接近的 3 组，让每个组在共享 block 池里每块占用的字节数对齐。

所有设备 group 最终共用同一个统一编号的物理块池，每个块号对应一块固定宽度的显存槽；如果不同层的单页字节 `page_size_bytes` 大小不一，直接共池就会造成空间浪费或无法对齐。为此，规划器在分组前提供两条对齐路径：

- **block-outer 打包（`_get_packed_kv_cache_groups`）**：当解析出的物理布局是 block-outermost（如 `BLHNC`）且存在混合页大小时，直接把不同页大小的层按重复模式打包进同一个 block；
- **统一页大小（`unify_kv_cache_spec_page_size`）**：否则尝试把页较小的层按整倍数放大 `block_size`；对于页大小由状态形状决定的 `MambaSpec` 或无法整除的非 MLA `AttentionSpec`，改为补齐 `page_size_padded`；若仍无法统一（如 MLA 搭配不可对齐的滑窗草稿），则回退到 `_try_get_full_allocation_fallback_groups`，把滑窗层按全量分配管理（计算时仍走滑窗）。若显式开启 `--disable-hybrid-kv-cache-manager`，则直接由 `unify_hybrid_kv_cache_specs` 把局部注意力提升为全量分配。

[源码] `vllm/v1/core/kv_cache_planning.py` - `can_share_block_table`、`unify_kv_cache_spec_page_size`、`get_kv_cache_groups`、`_get_kv_cache_groups_uniform_page_size`

### 5.5.3 多个 group 怎样共享同一个 block ID 池

所有设备侧 `KVCacheGroup` 共用**同一个**物理 `BlockPool`（HiSparse 的 host-resident group 除外，它使用独立 host pool）。配置生成时，一个 pool block ID 占用的有效字节宽度 `bytes_per_block` 取所有设备 group 中**最宽**那组的布局对齐字节数：

- layer-outer 布局：先对组内每层按 `get_block_stride_alignment()` 向上补齐再求和，取各组最大值；
- block-outer 布局：取各组 `group.page_size_bytes` 最大值，再按所有层对齐要求的最小公倍数向上补齐。

由此得到全池可编号的 block 总数：

```text
num_blocks = available_memory // bytes_per_block
```

**白话：** 池里一共有 `num_blocks` 个货位号，每个货位号对应的显存区域必须放得下“最宽的那个 group”的一块，因为同一个编号在不同时刻可能分配给不同的 group。

**其中：** `available_memory` 是可分给 KV 的显存字节数（即 §5.6.1 的 $M_{\mathrm{KV}}$，byte）；`bytes_per_block` 是单个 block ID 对应的最宽 group 有效字节数（byte/block）；`num_blocks` 是池内编号总数（block）。

**怎么算出来：** 沿用 §5.5.2 的 3 组、每组 10 层、每层一页 256 KiB 的模型。每组一块为 $10\times256\ \mathrm{KiB}=2.5\ \mathrm{MiB}$，三组相同故 `bytes_per_block` $=2.5$ MiB。设可用显存 `available_memory` $=40\ \mathrm{GiB}=40\,960\ \mathrm{MiB}$，则 `num_blocks` $=40\,960\div2.5=16\,384$。单位检查：MiB $\div$ (MiB/block) = block。

**核对：** `vllm/v1/core/kv_cache_planning.py` 中的 `_get_layer_block_stride`、`_get_kv_cache_bytes_per_block`、`_pool_bytes_per_block` 与 `plan_kv_cache`。

```mermaid
flowchart LR
    MEM["available_memory: 可用 KV 字节"] --> DIV["num_blocks = available_memory // bytes_per_block"]
    WIDE["bytes_per_block: 最宽设备 group 每块字节"] --> DIV
    DIV --> POOL["BlockPool: ID 0..num_blocks-1, 0 为 null"]
    POOL -->|"分配 ID"| T0["group 0 block table: 8, 21, 4"]
    POOL -->|"分配 ID"| T1["group 1 block table: 7, 12"]
    T0 -->|"同编号对应同起始区域"| REG["backing allocation 共享显存区"]
    T1 -->|"互不重叠地复用同一 ID 空间"| REG
```

> **读图方法：** 先看左上方两个输入相除算出总编号数 `num_blocks`，再看中间 `BlockPool` 同时把编号发给多个 group。最右侧表明核心技巧：不同 group 的 tensor 可以叠放（alias）同一段显存，因为任意时刻同一个 block ID 只属于某一个 group。

记住一个关键结论：**`num_blocks` 不是“每层各有这么多块”**，而是所有设备 group 共享的统一编号总数。一个请求在每个 group 里各自消耗若干编号，所以并发估算必须把所有 group 的单请求块数相加（见 §5.6.4）。

### 5.5.4 混合模型的前缀协调：固定点收敛与 `PrefixLookupGroup`

在混合模型中，只有当所有参与前缀缓存的 group 在同一前缀长度上都能恢复状态时，这段前缀才能跳过重算。`HybridKVCacheCoordinator` 首先通过 `prefix_lookup_groups()` 把 `prefix_cacheable` 为真且 `(manager_config, block_size, dcp_sharded)` 相同的 group 合并成 `PrefixLookupGroup`，并把 `FullAttentionManager` 排在最前面做快速左向右扫描。

随后，`find_longest_cache_hit()` 执行**固定点收敛**：每一类 manager 检查当前候选长度 `curr_hit_length`，如果发现自己只能支持更短的命中，就把候选长度压短并进入下一轮重新核对；由于长度单调递减且下界为 0，必然收敛。对于最常见的“1 类 Full Attention + 1 类其他类型（如 Sliding Window 或 Mamba）”简单混合模型，一轮即可收敛。

```mermaid
flowchart TD
    C["初始候选长度 = max_cache_hit_length"] --> F["FullAttention 查找前缀命中"]
    F --> S["Sliding / Mamba 等其余类型核对"]
    S --> Q{"候选长度被缩短吗"}
    Q -->|"是（多类型组合）"| C2["用更短候选重新核对非 Full 类型"]
    C2 --> S
    Q -->|"否（或简单双类型已收敛）"| H["截断 Full 命中块, 返回共同可恢复前缀"]
```

> **读图方法：** 从上向下追踪候选长度如何不断收紧：Full Attention 因为具有向下封闭性（长前缀命中则任意短前缀都命中），只需查一次，最后按收敛结果截断即可；其余类型只要把长度压短，就重新收敛直到所有类型一致。

[源码] `vllm/v1/kv_cache_interface.py` - `PrefixLookupGroup`、`prefix_lookup_groups`

[源码] `vllm/v1/core/kv_cache_coordinator.py` - `HybridKVCacheCoordinator.find_longest_cache_hit`

### 5.5.5 规划流程与可插拔的 `KVCacheConfigBuilder`

为了允许不同硬件平台或特殊模型自定义“怎么分组”和“怎么铺开 tensor”，同时不破坏跨 worker 的统一容量契约，vLLM 把 KV 规划分成两层：

| 层 | 文件 | 职责 |
|---|---|---|
| 核心规划流程 | `vllm/v1/core/kv_cache_planning.py` | 合并各 worker 配置、按 PP 投影 group、auto-fit `max_model_len`、容量检查、跨 rank 取最小 `num_blocks` |
| 可插拔 builder 接口 | `vllm/v1/core/kv_cache_config_builder.py` | `KVCacheConfigBuilder`（实验性接口），只暴露 `get_kv_cache_groups` 与 `get_kv_cache_config_from_groups` 两个放置决策 |
| 默认实现 | `kv_cache_planning.py` 的 `DefaultKVCacheConfigBuilder` | 优先尊重实现 `SupportsKVCacheGrouping` 的模型声明，否则调用默认分组与布局；平台通过 `Platform.get_kv_cache_config_builder_cls` 替换 |

Core 会在 `get_kv_cache_groups_from_builder` 中用 `_check_exact_partition` 强制检查每个层恰好归入一个 group，保证任何自定义 builder 都不会漏层或重层。

[源码] `vllm/v1/core/kv_cache_config_builder.py` - `KVCacheConfigBuilder`、`get_kv_cache_config_builder`

[源码] `vllm/v1/core/kv_cache_planning.py` - `DefaultKVCacheConfigBuilder`、`get_kv_cache_groups_from_builder`

[源码] `vllm/platforms/interface.py` - `Platform.get_kv_cache_config_builder_cls`

## 5.6 启动时怎样决定 KV 容量

理解了规格与分组后，下一个问题是：启动 vLLM 时，系统怎么知道“当前机器上到底能分出多少个 KV block”？

### 5.6.1 先确定“可给 KV 的字节数”

GPU/XPU 上，自动容量路径在 `Worker.determine_available_memory()` 中完成：

1. **初始化基线**：`Worker.init_device()` 在拍摄初始显存快照前，先初始化分布式通信（NCCL buffer）并做一次小矩阵 `mm` 和带 bias 的 `linear`，把 cuBLAS / cuBLASLt handle 显存计入基线，防止后续被误判为可用 KV 显存；
2. **计算总预算**：`request_memory()` 按 `ceil(total_memory × resolved_gpu_memory_utilization)` 算出本进程显存上限，若模型权重由外部 loader 进程持有则先扣除该部分，得到 $M_{\mathrm{req}}$；
3. **dummy forward profiling**：运行 `profile_run()` 测量权重、激活峰值和运行时开销，得到 $M_{\mathrm{nonKV}}$；
4. **CUDA Graph 估算**：在 CUDA-alike / XPU 且开启 `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` 时，调用 `model_runner.profile_cudagraph_memory()` 估算 graph 占用 $M_{\mathrm{graph}}$（开启 Extensible KV 时直接返回 0，见 §5.6.5）；
5. **做减法**：得出可分给 KV Cache 的字节数 $M_{\mathrm{KV}}$：

$$
M_{\mathrm{KV}}=M_{\mathrm{req}}-M_{\mathrm{nonKV}}-M_{\mathrm{graph}}
$$

**白话：** 先用 `gpu_memory_utilization` 划出本进程最多能用多少显存，再扣掉权重、激活峰值和 CUDA Graph 预留，剩下的字节才交给 KV Cache。

**其中：** $M_{\mathrm{req}}$ 是进程显存预算（`requested_memory`，byte）；$M_{\mathrm{nonKV}}$ 是非 KV 峰值（`non_kv_cache_memory`，byte）；$M_{\mathrm{graph}}$ 是 CUDA Graph 估算（`cudagraph_memory_estimate`，byte）；$M_{\mathrm{KV}}$ 是可用 KV 字节数（`available_kv_cache_memory_bytes`，byte）。

**怎么算出来：** 设总显存 80 GiB、利用率 0.9、无外部权重：$M_{\mathrm{req}}\approx80\times0.9=72$ GiB；profiling 测得 $M_{\mathrm{nonKV}}=20$ GiB（权重 16 GiB + 激活和开销 4 GiB），graph 估算 $M_{\mathrm{graph}}=1$ GiB；于是 $M_{\mathrm{KV}}=72-20-1=51$ GiB。单位检查：各项均为 byte（或 GiB），减法保持单位一致。

**核对：** `vllm/v1/worker/utils.py` 中的 `request_memory`，以及 `vllm/v1/worker/gpu_worker.py` 中的 `Worker.init_device`、`Worker.determine_available_memory`。注意普通 CUDA 路径会断言 profiling 前后其他共享进程没有释放显存（ROCm 另有显式 profiling fallback）。

```mermaid
flowchart TD
    SNAP["init_device: NCCL + cuBLAS 基线快照"] --> PROF["profile_run: 测量非 KV 峰值 M_nonKV"]
    PROF --> CG["可选: profile_cudagraph_memory 估算 M_graph"]
    LIMIT["预算 M_req = ceil(total * util) - external"] --> SUB["相减"]
    PROF --> SUB
    CG --> SUB
    SUB --> AVAIL["可用 KV 字节数 M_KV"]
```

> **读图方法：** 从上向下看三条线如何汇合到“相减”节点：总预算在左，非 KV 峰值和可选的 graph 估算在中右，相减后的结果才进入下一阶段的 block 数量计算。

[源码] `vllm/v1/worker/utils.py` - `request_memory`

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker.init_device`、`Worker.determine_available_memory`

### 5.6.2 手动指定字节数与 CPU 路径

如果用户显式设置了 `--kv-cache-memory-bytes`，GPU/XPU Worker 仍会运行 `profile_run()` 以完成编译和 workspace 预留，但直接以指定字节数（经多模态 IPC 显存预留调整后）作为可用 KV 字节数，不再依赖 `gpu_memory_utilization` 反推。

CPU Worker 走的是 `vllm/v1/worker/cpu_worker.py` 的 `determine_available_memory()`：配置了 `kv_cache_memory_bytes`（或通过环境变量 `VLLM_CPU_KVCACHE_SPACE` 按 GiB 写入）时直接使用该值；否则用预留 CPU 内存减去当前进程 RSS。

### 5.6.3 从字节数到 block 数

EngineCore 在 `_initialize_kv_caches()` 中把所有 Worker 的层配置和可用显存汇总起来，统一决定全集群共享的 `num_blocks` 和物理布局：

```mermaid
sequenceDiagram
    participant EC as EngineCore
    participant W as Workers
    participant P as kv_cache_planning
    EC->>W: get_kv_cache_layer_configs()
    W-->>EC: per-layer KVCacheLayerConfig
    EC->>P: resolve_mamba_block_size()
    EC->>EC: resolve_kv_cache_layout() (attention/backends/utils.py)
    EC->>P: get_global_kv_cache_groups(layer_configs)
    P-->>EC: global KVCacheGroups
    EC->>EC: adjust_dcp_kv_cache_interleave_size(groups)
    EC->>W: set_kv_cache_layout(layout, cp_interleave)
    EC->>W: determine_available_memory()
    W-->>EC: available bytes per worker
    EC->>P: plan_kv_cache(layer_configs, bytes, global_groups)
    P->>P: 投影到各 worker / 扣 null block / auto-fit / 容量检查
    P->>P: 各 worker 算 num_blocks 并收敛到全局最小值
    EC->>W: initialize_from_config(kv_cache_configs)
    W->>W: 分配或预留设备 KV tensor
```

> **读图方法：** 从上到下分为两段：上半段在 profiling **之前**先收集每层 `KVCacheLayerConfig`、统一跨 PP stage 的 Mamba block size、再调用 `vllm/v1/attention/backends/utils.py` 中的 `resolve_kv_cache_layout` 取各 worker 支持布局的交集，随后完成全局分组并下发 layout 与 DCP interleave（因为启用 full cudagraph 的 Worker 在 profiling 期间就会建最小 KV cache）；下半段在拿到各 worker 可用字节数后计算最小公共 `num_blocks`，再通知 Worker 建张量。

拿 §5.6.1 的 $M_{\mathrm{KV}}=51$ GiB 和 §5.2.1 的单 group dense 模型（`bytes_per_block = 8 MiB`）算一遍：

1. $51\ \mathrm{GiB}=52\,224\ \mathrm{MiB}$；
2. `num_blocks` $=52\,224\div8=6528$ 个 block；
3. 折成 token 容量为 $6528\times64=417\,792$ token，其中 block 0 是永久保留的 null block（§5.9），实际装请求数据的是 6527 块。

`plan_kv_cache()` 返回 `(scheduler_kv_cache_config, worker_configs)`：Scheduler 看全局分组，各 worker 看自己 PP stage 投影后的分组。定稿 `num_blocks` 时它还会同步保证几条关键不变式：

- **预留 null block**：在做容量检查（`_check_enough_kv_cache_memory`）和 `--max-model-len auto` 自动拟合（`_auto_fit_max_model_len`）前，先从可用内存中扣掉 1 个 block 的字节；
- **单请求底线**：必须至少装得下 1 条长度为 `max_model_len` 的请求，否则明确报错并给出估算最大长度；
- **跨 rank 收敛**：不同 PP stage 或卡的可用显存可能不同，最终全部 rank 收敛到最小的 `num_blocks` 并按此重新计算 tensor 步长与大小；
- **配置统一**：`num_gpu_blocks_override` 会同步作用于检查和分配；`hash_block_size`、`cache_hit_alignment_tokens`、`pipeline_stages`、`kv_tp_replicas` 和 `needs_kv_cache_zeroing`（存在 Mamba 层或混合精度 KV 时为真）全部在 EngineCore 统一解析后写入各份 `KVCacheConfig`。

[源码] `vllm/v1/engine/core.py` - `EngineCore._initialize_kv_caches`

[源码] `vllm/v1/core/kv_cache_planning.py` - `resolve_mamba_block_size`、`get_global_kv_cache_groups`、`plan_kv_cache`、`_check_enough_kv_cache_memory`

[源码] `vllm/v1/attention/backends/utils.py` - `resolve_kv_cache_layout`、`_merge_supported_layouts`

[源码] `vllm/config/vllm.py` - `VllmConfig.adjust_dcp_kv_cache_interleave_size`

### 5.6.4 `num_blocks` 与有效并发

启动日志里的 “Maximum concurrency for ... tokens per request” 不是简单拿 `num_blocks` 除以单个 group 的块数，而是把所有设备 group 对一条满长请求的最大块消耗加起来作分母：

$$
\mathrm{concurrency}=\frac{\mathrm{num\_blocks}}{\displaystyle\sum_{j}\mathrm{max\_allocated\_blocks}_j}
$$

**白话：** 一条达到 `max_model_len` 的请求会在每个 group 里分别占若干个编号，这些编号都从同一个池里借；池里总编号数除以各组消耗之和，就是最坏情况下的理论并发请求数。

**其中：** $j$ 是设备 cache group 序号；$\mathrm{max\_allocated\_blocks}_j$ 是第 $j$ 个 group 调用 `group.max_allocated_blocks_per_request(vllm_config)` 得到的单请求最大块数（block）；$\mathrm{num\_blocks}$ 是设备池的总块数（block）。若存在 HiSparse host group，则单独计算 host 池并发并取两者较小值。

**怎么算出来：** 沿用 §5.5.3 的 16 384 个 block、3 个 group（1 full + 2 sliding），设 `max_model_len = 8192`、$B_{\mathrm{blk}}=64$、滑窗 1024（$N_{\mathrm{ret}}=1023$）、`max_in_flight_tokens = 2048`：

1. Full group：$\lceil8192/64\rceil=128$ 块；
2. 每个 Sliding group（按 §5.16.1 公式）：$\min(1023+2048,8192)=3071$ token，$\lceil3071/64\rceil+1=49$ 块；
3. 单请求合计 $128+49+49=226$ 块；
4. 理论并发 $16\,384\div226\approx72.5$ 个请求。

单位检查：block $\div$ block = 无量纲并发数。注意这只是全长无共享时的静态容量下界，真实并发会受前缀共享、滑窗回收和请求长度分布影响。

**核对：** `vllm/v1/core/kv_cache_utils.py` 中的 `get_max_concurrency_for_kv_cache_config`、`get_kv_cache_capacity` 与 `update_kv_cache_capacity`。

### 5.6.5 Extensible KV：先预留虚拟地址，再按实测定稿

传统路径依赖启动前的显存估算一次性分配 KV 显存，常常不得不把 `gpu_memory_utilization` 压在 0.92 左右给 CUDA Graph 和运行时碎片留保险。**Extensible KV** 把“虚拟地址空间”和“物理显存页”拆开：先预留够大的虚拟地址区间（保证 tensor 基址和已捕获 CUDA Graph 指针不变），等编译、warmup 和 CUDA Graph 捕获全部做完后，再按各 rank 实测剩余显存定稿提交物理块。

**开启与解析：** `CacheConfig.enable_extensible_kv_cache` 默认为 `None`，由 `VllmConfig._resolve_extensible_kv_cache()` 在 CUDA/ROCm 平台上自动开启，除非存在 `kv_cache_memory_bytes`、`num_gpu_blocks_override`、Elastic EP、legacy CUDA IPC / custom memory pool、ROCm RDMA 注册或缺少跨进程显存共享通道等限制；EngineCore 还会进一步核查设备虚拟内存管理（VMM）支持情况。开启后：

- 未显式设置的 `gpu_memory_utilization` 默认解析为 `1.0`（`CacheConfig.resolved_gpu_memory_utilization`）；
- `GPUModelRunner.profile_cudagraph_memory()` 直接返回 `0`，因为 graph 占用的真实显存会在 warmup 结束后自动被实测扣除。

**四步生命周期：**

1. **解析开关**：确定是否启用 Extensible KV；不启用则退回 §5.6.1–5.6.3 的估算一次性分配；
2. **预留上限**：`plan_kv_cache()` 算出的 `num_blocks` 此时只是**虚拟地址预留上限**，由 `ExtensibleKVCache` 预留地址；warmup 期间通过 `ensure_kv_cache_blocks()` 按需 commit 所需前缀；
3. **warmup 后实测定稿**：各 rank 在 `compile_or_warm_up_model()` 末尾调用 `measure_kv_cache_blocks()` 并经 `_min_across_ranks` 取最小可提交块数，交回 EngineCore 调用 `finalize_extensible_kv_cache()` 收束 Scheduler 容量（必要时重拟合 `--max-model-len auto`）；
4. **提交并重建视图**：EngineCore 调用 `model_executor.extend_kv_cache(num_blocks)`，各 Worker 在 `extend_kv_cache()` 中把最终块数 commit 到位并重建张量视图与 connector 注册。

```mermaid
flowchart TB
    EN["enable_extensible_kv_cache 默认未决"] --> RES["_resolve_extensible_kv_cache 按平台与限制落定"]
    RES -->|"开启"| PLAN["规划 num_blocks 作为虚拟预留上限"]
    PLAN --> ALLOC["ExtensibleKVCache 预留虚拟地址 + 按需 commit"]
    ALLOC --> FIN["finalize_extensible_kv_cache 按 warmup 后实测最小值定稿"]
    FIN --> EXT["extend_kv_cache: Worker commit 物理页并重建视图"]
    RES -->|"关闭或不支持"| OLD["退回估算后一次性分配"]
```

> **读图方法：** 先沿左侧主线走一遍“开启”流程，重点记住 `finalize` 在 `extend` 之前：EngineCore 先把各 rank 实测的最小值写进 Scheduler 容量，再命令 Worker commit 物理页。未 finalize 前的 `num_blocks` 只是虚拟地址上限，不代表已经占满显存。

[源码] `vllm/config/cache.py` - `CacheConfig.enable_extensible_kv_cache`、`resolved_gpu_memory_utilization`

[源码] `vllm/config/vllm.py` - `VllmConfig._resolve_extensible_kv_cache`

[源码] `vllm/v1/worker/extensible_kv_cache.py` - `ExtensibleKVCache`、`ensure_kv_cache_blocks`、`extend_kv_cache`

[源码] `vllm/v1/core/kv_cache_planning.py` - `finalize_extensible_kv_cache`、`shrink_kv_cache_configs`

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker.compile_or_warm_up_model`

## 5.7 管理栈的职责拆分

从 Scheduler 向下到 GPU 张量，运行时 KV 管理被拆成清晰的分层，每层只解决自己的问题：

```mermaid
flowchart TB
    S["Scheduler"]
    KVM["KVCacheManager"]
    CO["KVCacheCoordinator"]
    STM["SingleTypeKVCacheManager 子类"]
    BP["BlockPool"]
    W["Worker 设备 KV tensors"]
    S -->|"查命中 / allocate_slots / free"| KVM
    KVM --> CO
    CO --> STM
    STM --> BP
    BP -->|"返回 block_id 列表"| KVM
    S -->|"经 SchedulerOutput 传递 block_id"| W
```

> **读图方法：** 从上往下看控制权逐级细化：Scheduler 管调度策略，Coordinator 管多组协同，SingleType 管单类语义（全量/滑窗/Mamba），BlockPool 只管编号、引用计数、空闲链表和哈希映射。Worker 端只在最底端消费 `block_id`。

| 组件 | 核心职责 |
|---|---|
| `KVCacheManager` | Scheduler 门面：暴露查命中、slot 分配、释放、watermark、事件注解与统计 |
| `KVCacheCoordinator` | 协调一个（`Unitary`）或多个（`Hybrid`）cache group 的共同命中与分配 |
| `SingleTypeKVCacheManager` | 实现 Full、Sliding、Chunked Local、Mamba、Circular Buffer、Cross 等策略语义 |
| `BlockPool` | 维护全体 `KVCacheBlock` 数组、引用计数、空闲链表与前缀哈希表 |
| Worker | 按 `KVCacheConfig` 建立设备张量，执行 copy、清零与 attention |

常规操作都经由 `KVCacheManager` 进入；存在少量明确例外，例如异步调度下 `Scheduler._drain_deferred_frees()` 会在执行步 fence 到期后直接把延迟释放的 block 交给 `block_pool.free_blocks()`。这层拆分解释了为什么 `BlockPool` 完全不懂“滑动窗口”——它只管物理页的借还和淘汰，类型 manager 才决定哪些逻辑位置需要申请或换成 null block。

## 5.8 `BlockPool` 的三个核心结构

`BlockPool` 是整章最核心的数据结构容器，内部只有三样关键东西，全部围绕 **O(1) 分配、O(1) 命中摘除、O(1) 归还** 设计。

### 5.8.1 全体 block 数组

初始化时一次性创建 `num_gpu_blocks` 个 `KVCacheBlock` 对象放进 `self.blocks`，`block_id` 就是数组下标，运行期不再频繁创建或销毁元数据对象。

### 5.8.2 free queue（侵入式双向链表）

`FreeKVCacheBlockQueue` 不是 Python `deque`，而是直接利用每个 `KVCacheBlock` 身上的 `prev_free_block` 和 `next_free_block` 指针串成双向链表，并配有哨兵头尾节点（`fake_free_list_head` / `fake_free_list_tail`）与缓存段起标（`_cached_head`）。这样带来两大好处：

1. **O(1) 中间摘除**：当某个已经 `ref_cnt=0`、躺在队列中间的 cached block 突然被新请求前缀命中时，`touch()` 能在 O(1) 时间内把它从链表中拔出来，不需要线性扫描；
2. **三段优先级队列**：队头永远是下一次分配（必要时即淘汰）的候选——
   - **未缓存 block** 通过 `prepend_n` 插在最前（LIFO 快速复用，利于显存局部性）；
   - **被降权 block**（如 Mamba 中已被更新边界替代的中间状态）通过 `deprioritize_blocks` / `insert_before_cached` 排在未缓存与常规缓存之间；
   - **常规已缓存且 `ref_cnt=0` 的 block** 通过 `append_n` 插在队尾，形成近似 LRU 的淘汰顺序。

[源码] `vllm/v1/core/kv_cache_utils.py` - `KVCacheBlock`、`FreeKVCacheBlockQueue`

[源码] `vllm/v1/core/block_pool.py` - `BlockPool`、`BlockPool.deprioritize_blocks`

### 5.8.3 hash 到 block 的映射

`BlockHashToBlockMap` 记录 `BlockHashWithGroupId` 到物理 `block_id` 的映射（内部用 `_cache` 存主 ID、`_dup_ids` 存多副本 ID，并显式 `gc_untrack` 以避开 Python 循环 GC 扫描）。它**允许同一个 hash 指向多个物理 block**，因为当请求刚填满一个 block 时，vLLM 不会因为发现池里已有同内容块就去改写该请求的既有 block table——block table 必须保持 append-only。

```mermaid
flowchart LR
    H["同一个 prefix key: hash_i + group_id"]
    H --> B7["block 7"]
    H --> B42["block 42"]
    R1["request A"] --> B7
    R2["request B"] --> B42
```

> **读图方法：** 左侧同一个前缀键同时索引到右侧两个物理块 7 和 42，它们分别被请求 A 和请求 B 持有。这说明前缀缓存是“允许查找重复内容”，而不是“写入时物理去重”。

[源码] `vllm/v1/core/block_pool.py` - `BlockHashToBlockMap`

## 5.9 null block：空洞也要有合法 ID

`BlockPool` 初始化后会立刻从 free queue 队首取走 **block 0**，打上 `is_null = True` 标记，作为全局唯一的 `null_block`。它不存任何有效 KV，用来在 Sliding Window、Mamba 或稀疏布局里填补已经跳过或释放的逻辑位置：

```text
逻辑 block table: [null, null, 12, 19, 8, 31]
```

保留空洞占位比删除元素更重要，因为后续下标必须继续与逻辑 token 位置对齐。`null_block` 有三条铁律：

- 永不回到普通 free queue；
- 不参与引用计数维护，`touch()` 和 `free_blocks()` 遇到 `is_null` 直接短路跳过；
- 容量检查和 `BlockPool.get_usage()` 分母（`num_gpu_blocks - 1`）都必须扣除它；甚至连无 attention 的模型也会返回 `num_blocks = 1`，只为满足这个 null block 契约。

由于 block table 里所有空洞指向的是同一个 `null_block` 单例，当需要跳过开头一长串空洞时（例如释放滑窗请求的 block table），`null_head_len()` 和 `trim_null_head()` 会用二分查找加 C 层 `count()` 一次切掉整段前缀空洞，避免逐个遍历。

```mermaid
flowchart LR
    FQ["free queue 初始化队列"] -->|"popleft 永久取走 block 0"| NB["null_block: block 0, is_null=True"]
    NB -.->|"永不入队, 不记 ref_cnt"| FQ
    NB -->|"单例填补空洞位置"| BT["block table: null, null, 12, 19, 8"]
    BT -->|"touch / free_blocks 短路跳过"| SKIP["不碰 ref_cnt 与队列"]
    BT -->|"trim_null_head 二分切除"| TRIM["只处理有效后缀 12, 19, 8"]
```

> **读图方法：** 先看上方 block 0 从队列永久移出成为 `null_block`，再看它作为单例填入请求表的空洞后，下方两条快捷路径（短路跳过和二分裁头）如何避免在空洞上浪费 CPU 时间。

[源码] `vllm/v1/core/block_pool.py` - `BlockPool.__init__`、`BlockPool.touch`、`BlockPool.free_blocks`

[源码] `vllm/v1/core/kv_cache_utils.py` - `null_head_len`、`trim_null_head`

## 5.10 block 生命周期、引用计数与写权限

每一个普通物理 block（`block_id >= 1`）的一生都在下面这张状态机中流转：

```mermaid
stateDiagram-v2
    [*] --> FreeUncached: 初始化加入 free queue
    FreeUncached --> OwnedUncached: get_new_blocks / ref_cnt=1
    OwnedUncached --> OwnedCached: cache_full_blocks 或 cache_partial_block
    OwnedCached --> SharedCached: prefix hit + touch / ref_cnt++
    SharedCached --> OwnedCached: 一个请求 free / ref_cnt--
    OwnedCached --> FreeCached: 最后持有者 free / ref_cnt=0, 入队尾
    OwnedUncached --> FreeUncached: 最后持有者 free / ref_cnt=0, 入队头
    FreeCached --> OwnedCached: prefix hit + touch / 从队中摘除, ref_cnt=1
    FreeCached --> OwnedUncached: get_new_blocks 淘汰旧 hash, ref_cnt=1
```

> **读图方法：** 按顺时针追一个普通块的完整旅程：从未缓存空闲分配出来（`ref=1`）$\to$ 填满登记缓存 $\to$ 被其他请求共享（`ref>1`）$\to$ 请求释放后变为“已缓存但空闲”（`FreeCached`，仍在队尾可命中）$\to$ 要么再次被命中摘回，要么被新分配挑走并清空旧 hash（淘汰）。

三个关键动作必须分辨清楚：

1. **分配（`get_new_blocks(n)`）**：从 free queue 队头取 `n` 块；若某块仍挂着旧 `block_hash`，先 `_maybe_evict_cached_block()` 清空所有关联哈希键并发送 `BlockRemoved` 事件，再将 `ref_cnt` 设为 1；
2. **命中钉住（`touch(blocks)`）**：命中块可能正被别人在用（`ref_cnt > 0`），也可能正躺在 free queue 等待淘汰（`ref_cnt == 0`）。若 `ref_cnt == 0`，必须先 O(1) 从 free queue 移出，再 `ref_cnt += 1`——否则同一轮后续 `get_new_blocks()` 可能把刚命中的页当新页覆盖；
3. **写权限（`is_block_writable(block)`）**：判断一页能否被独占者安全原地改写，要求同时满足 `not block.is_null and block.ref_cnt == 1 and block.block_hash is None`。当前源码中，它仅由 `MambaManager._relocate_speculative_block` 调用，用于断言投机暂存块尚未共享也未登记缓存（防止原地覆写已缓存的递推状态）；这一“不能破坏已登记缓存字节”的原则，也决定了 §5.15 中两类 manager 在 partial-tail 续写时的分工：常规 Attention 原持有者可继续往块尾尚未使用的空闲槽位原地追加，而原地覆写单一递推状态的 Mamba 则必须先通过 Copy-on-Write 保住缓存快照。

[源码] `vllm/v1/core/block_pool.py` - `BlockPool.get_new_blocks`、`BlockPool.touch`、`BlockPool.is_block_writable`

[源码] `vllm/v1/core/single_type_kv_cache_manager.py` - `MambaManager._relocate_speculative_block`

## 5.11 `allocate_slots()`：从预测到提交

`KVCacheManager.allocate_slots()` 是每轮调度最关键的入口。它把请求当前进度拆成五个紧邻的 token 区间：

```text
| comp | new_comp | ext_comp | new | lookahead |
|       已有或新命中的前缀       | 本轮待算与预留 |
```

- `comp`：请求先前已计算的 `request.num_computed_tokens`；
- `new_comp`：本轮本地 prefix cache 新命中的 token 数；
- `ext_comp`：外部 KV connector 声称远端已算好的 token 数；
- `new`：本轮主模型要计算的 token 数（可能含未验证 draft）；
- `lookahead`：为投机解码 proposer 预留的额外槽位。

### 5.11.1 总流程

整个函数严格分成“校验与释放过期块 $\to$ 预测容量 $\to$ 真正附着与分配 $\to$ 提交已确认缓存”四步：

```mermaid
flowchart TD
    IN["allocate_slots 输入"] --> ZERO{"new=0 且 ext=0 且 new_comp=0?"}
    ZERO -->|"是"| ERR["抛 ValueError"]
    ZERO -->|"否"| ADM{"full_sequence_must_fit?"}
    ADM -->|"是"| FULL["预测完整序列所需块 + watermark"]
    ADM -->|"否"| SKIP["按已确认边界 remove_skipped_blocks"]
    FULL --> SKIP
    SKIP --> NEED["各 manager 预测本步所需块数"]
    NEED --> FIT{"free - reserved 够 required 且补足缺口?"}
    FIT -->|"否（且 reclaim_blocks 未救回）"| NONE["返回 None（不附着、不新分）"]
    FIT -->|"是"| ATTACH["先 touch 所有组本地命中, 再分外部块"]
    ATTACH --> NEWB["allocate_new_blocks 分配 new + lookahead"]
    NEWB --> DELAY{"delay_cache_blocks?"}
    DELAY -->|"是（异步远端传输）"| RET["直接返回新 blocks"]
    DELAY -->|"否"| CACHE["Mamba checkpoint + 只缓存 finalized token"]
    CACHE --> RET
```

> **读图方法：** 把图切成上下两半看：在菱形 `free - reserved 够 required` 之上，函数只做只读预测和安全的过期块清理（如滑窗左侧已确认不再需要的旧块）；只有通过菱形判断之后，才真正 `touch` 命中块、分配新块并登记缓存。

### 5.11.2 为什么先预测再修改

当显存紧张时，Scheduler 需要一个干净的 `None` 返回值来触发抢占或停止准入。如果函数已经 `touch` 了一半命中块、分了一半新块才发现不够，回滚将非常复杂。

因此主路径先调用 `coordinator.get_num_blocks_to_allocate()` 汇总各 group 预测值，再比较：

```text
required  = predicted_new_blocks + watermark_blocks
available = free_blocks - reserved_blocks
```

**白话：** 先把这轮真正需要从空闲队列拿走多少块（连同水位线缓冲）算清楚，再对比扣除预留后的可用空闲块；够了才动手改状态。

**其中：** `predicted_new_blocks` 是各 single-type manager 预测值之和；`watermark_blocks = int(watermark × num_blocks)`；`free_blocks` 是 `block_pool.get_num_free_blocks()`；`reserved_blocks` 是为其他在途请求留下的空闲块数。

**怎么算出来：** 以单 group Full Attention 的一个新请求为例（$B_{\mathrm{blk}}=16$，`lookahead = 0`）：假设命中 2 个 block（`new_comp = 32`），且这 2 块目前 `ref_cnt = 0`（正躺在 free queue 中）；本轮还要再算 `new = 17` 个 token。

1. `num_tokens_need_slot` $=32+17=49$，总需 $\lceil49/16\rceil=4$ 块；
2. 已有本地命中 2 块，故还需新分配 `num_new_blocks` $=4-2=2$ 块；
3. 那 2 个命中块目前 `ref_cnt = 0`，`touch()` 时也会把它们从 free queue 取走，因此必须加上 `num_evictable_blocks` $=2$（若存在 partial hit CoW 再加 1），得到 `predicted_new_blocks` $=2+2=4$ 块！
4. 设 `num_blocks = 1000`、`watermark = 0.02`（故 `watermark_blocks = 20`），`free_blocks = 30`、`reserved_blocks = 10`（故 `available = 20`）：有水位线时 `required = 4 + 20 = 24 > 20`，返回 `None`；无水位线（默认 `watermark = 0.0`）时 $4\le20$，通过检查。

单位检查：所有量单位都是 block。

**核对：** `vllm/v1/core/kv_cache_manager.py` 的 `allocate_slots` 与 `vllm/v1/core/single_type_kv_cache_manager.py` 的 `SingleTypeKVCacheManager.get_num_blocks_to_allocate`；上游测试 `tests/v1/core/test_single_type_kv_cache_manager.py` 的 `test_evictable_cached_blocks_not_double_allocated` 专门防止把 `ref_cnt=0` 的命中块和可分配空闲块重复计账。

两个重要细节：

- **允许在检查前 `remove_skipped_blocks()`**：对 Sliding Window 等可回收类型，先释放已经确认滑出窗口的旧页可以避免无谓淘汰，这属于安全回收而非半完成新分配；
- **两阶段附着**：进入分配后，`coordinator.allocate_new_computed_blocks()` 先对**所有 group** 的本地命中块执行 `touch`，再为所有 group 分配外部块，防止前一个 group 申请新块时把后一个 group 还没来得及 `touch` 的命中块给淘汰掉。
- **未物化命中直接失败**：本步刚登记、尚未被 forward 写入的前缀块记在 `BlockPool._unmaterialized_block_ids`。若命中碰到这些块，`allocate_slots()` 立刻返回 `None`，避免同一步里读到尚未写好的 KV。下一步 `new_step_starts()` 会清空该集合。
- **容量不够时先尝试回收钩子**：空闲块不足时，若配置了 `KVCacheManager.reclaim_blocks`（当前由 HiSparse 挂上 `try_preallocate_hot`），且本次没有尚未 `touch` 的命中块，就先按缺口回收；钩子失败或未配置才返回 `None`。

### 5.11.3 完整序列准入门与 watermark / reserved blocks

chunked prefill 如果只检查当前第一小块能不能放得下，就可能接纳一条最终写不完的长请求。开启 `full_sequence_must_fit` 时，会按完整请求长度加上 `num_decode_step_tokens` 检查全局容纳能力；滑窗 / 局部注意力组还会用 `max_admission_blocks` 给出回收后的准入上限，并由 `apply_admission_cap=True` 打开这道上限。异步 KV 加载也会强制打开这道门，即使 `scheduler_reserve_full_isl` 为假。

此外要区分两个容易混淆的保护机制：

| 机制 | 作用 | 生效条件 |
|---|---|---|
| `watermark` | 给新准入留出缓冲，降低反复抢占概率（默认 `0.0` 关闭） | 仅对 `WAITING` / `PREEMPTED` 请求且 `has_scheduled_reqs` 为真时生效（`Scheduler.schedule` 实际传入 `bool(self.running)`） |
| `reserved_blocks` | 为其他已经在途的序列保底容量 | 异步 KV load 准入时扣除在途/停靠预留，以及本次命中后别人会回收的块 |

[源码] `vllm/v1/core/kv_cache_manager.py` - `KVCacheManager.allocate_slots`

[源码] `vllm/v1/core/kv_cache_coordinator.py` - `KVCacheCoordinator.allocate_new_computed_blocks`

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler.schedule`

### 5.11.4 只提交 finalized token

投机解码下，`new` 里可能包含之后会被拒绝的 draft token。因此登记进 prefix cache 的长度被截断在：

```text
num_tokens_to_cache = min(total_computed_tokens + num_new_tokens, request.num_tokens)
```

**白话：** 登记前缀缓存时，只认已经确认属于这个请求的 token，绝不把还没验证通过的 draft token 位置注册进去。

**其中：** `total_computed_tokens` 是已有加新命中的前缀长度；`num_new_tokens` 是本步要算的 token 数；`request.num_tokens` 是当前已确认的 token 总数（$N_{\mathrm{tokens}}$）。

**怎么算出来：** 设 $B_{\mathrm{blk}}=16$，已确认 100 个 token、已算 99 个，本步送入 1 个已确认 token + 3 个 draft（`num_new_tokens = 4`）：$99+4=103$，$\min(103,100)=100$，只按前 100 个 token 登记前 6 个完整 block（96 token），跳过 3 个 draft。

注意这里的 finalized 指**token 序列内容已确认**，不代表 GPU 已经算完——本地路径可在 forward 前登记 hash（由执行顺序保证写后读依赖）；远端异步接收则传 `delay_cache_blocks=True`，等传输彻底完成后再登记。

## 5.12 Prefix Caching 的哈希链

局部 token 相同不代表 K/V 相同，因为前面的历史上下文也参与了注意力计算。vLLM 为每个 hash block 建立链式哈希：

$$
\eta_i=\operatorname{hash}\bigl(\eta_{i-1},\;\mathrm{tokens}_i,\;\mathrm{extra\_keys}_i\bigr)
$$

**白话：** 每一块的指纹 = hash（上一块的指纹，这一块自己的 token，会影响计算语义的额外信息）。就像 Git 提交链一样，第 $i$ 块的指纹唯一绑定从 token 0 到本块末尾的整段前缀。

**其中：**

- $\eta_i$ 是第 $i$ 块的链式 hash（$i$ 从 0 起，图中写 `hash_i`）；
- $\eta_{-1}$ 是初始种子 `NONE_HASH`（对默认 `sha256` 等加密哈希使用固定默认种子 `"vllm-none-hash"`，便于跨进程共享前缀哈希；对 `xxhash` 等非加密哈希默认使用每进程随机种子，除非设置了 `PYTHONHASHSEED`）；
- $\mathrm{tokens}_i$ 是该块包含的 token ID 序列；
- $\mathrm{extra\_keys}_i$ 是会改变计算结果的额外键（没有时为 `None`），按序包含带标签的 LoRA（名称与路径）、多模态内容（标识符与块内相对偏移）、`cache_salt`（仅写在第 0 块，借链式依赖影响整条链）和 `prompt_embeds` 摘要；
- $\operatorname{hash}$ 是配置的哈希算法（`prefix_caching_hash_algo`，默认 `sha256`）。

**怎么算出来：** 设 $B_{\mathrm{blk}}=4$、无额外键。请求 A 为 `[1,2,3,4, 5,6,7,8]`，请求 B 为 `[9,9,9,9, 5,6,7,8]`。两者的第 1 块都是 `5,6,7,8`，但由于 $\eta_0^A\ne\eta_0^B$，导致 $\eta_1^A\ne\eta_1^B$，B 绝不会误命中 A 的第 1 块。请求 C 为 `[1,2,3,4, 5,6,7,8, 0,0,0,0]`，前两块完全一致，故 $\eta_0$、$\eta_1$ 与 A 相同，直接命中前 2 块。若 A 带 LoRA 而 C 不带，第 0 块 `extra_keys` 不同，整条链自然隔离。

**核对：** `vllm/v1/core/kv_cache_utils.py` 中 `init_none_hash`、`hash_block_tokens`、`generate_block_hash_extra_keys` 与 `get_request_block_hasher`（外发 KV 事件时再经 `to_event_extra_keys` 转换格式）。

```mermaid
flowchart LR
    SEED["NONE_HASH"] --> H0["hash_0"]
    T0["tokens 0..B_blk-1"] --> H0
    H0 --> H1["hash_1"]
    T1["tokens B_blk..2B_blk-1"] --> H1
    H1 --> H2["hash_2"]
    T2["tokens 2B_blk..3B_blk-1"] --> H2
    E["extra_keys: LoRA / MM / salt / embeds"] --> H0
    E --> H1
    E --> H2
```

> **读图方法：** 先沿水平主链 `NONE_HASH -> hash_0 -> hash_1 -> hash_2` 读，看到每一步都把父指纹带入下一块；再看上方本块 token 和下方 `extra_keys` 汇入。只要链上任意一点不同，后面所有指纹全部改变。

[源码] `vllm/v1/core/kv_cache_utils.py` - `get_request_block_hasher`、`hash_block_tokens`、`generate_block_hash_extra_keys`

### 5.12.1 查找最长连续前缀

常规 Full Attention 查找从第 0 块开始逐块查表，**一旦某一块 miss 就立即停止**，因为请求需要一段从 token 0 起连续可恢复的前缀：

```mermaid
flowchart LR
    H0["hash_0 命中"] --> H1["hash_1 命中"]
    H1 --> H2["hash_2 未命中"]
    H2 -. "不能跳过断口" .-> H3["hash_3 即使存在也忽略"]
    H1 --> RESULT["最终命中 = 2 blocks"]
```

> **读图方法：** 从左到右看查找如何停在第一个断口 `hash_2` 处，虚线提示后面的 `hash_3` 不会被跳跃复用。

查找范围还受**请求级命中上限**控制：`Request.get_prefix_cache_hit_limit()` 算出 `prefix_cache_hit_limit`——

- `skip_reading_prefix_cache=True` 时为 `0`（完全不查缓存）；
- 否则若请求了 `prompt_logprobs` 或 `prompt_logprob_token_ids`，返回 `prompt_logprob_start or 0`（评分起点之前的前缀仍可复用）；注意 `SamplingParams` 在未显式指定 `skip_reading_prefix_cache` 时，只要开启了上述 prompt logprobs 参数就会默认把它设为 `True`，只有显式设 `skip_reading_prefix_cache=False` 才会走评分起点上限；
- 其余普通请求返回 `None`（无额外请求上限）。

最终 `Request.get_max_cache_hit_length(bound)` 在三项非空值里取最小值：

```text
min(request.num_tokens - 1, request.prefix_cache_hit_limit, bound)
```

只要 `prefix_cache_hit_limit` 非 `None`，`request.skip_reading_external_kv` 就为真，Scheduler 会跳过外部 KV connector 命中（只查本地有界前缀），因为外部命中不支持施加精确的数值截断。

**怎么算出来：** 设 `num_tokens = 100`。普通请求无 `bound` 时上限为 $100-1=99$；请求 `prompt_logprobs` 且显式设 `skip_reading_prefix_cache=False, prompt_logprob_start=40` 时上限为 $\min(99, 40)=40$；若调用方（如 aux output connector）额外传入 `bound=64`，则上限为 $\min(99, 64)=64$。

[源码] `vllm/v1/request.py` - `Request.get_prefix_cache_hit_limit`、`Request.get_max_cache_hit_length`、`Request.skip_reading_external_kv`

[源码] `vllm/sampling_params.py` - `SamplingParams.__post_init__`

### 5.12.2 为什么全 prompt 命中仍重算最后 token

哪怕整条 prompt 以前一字不差地算过，`get_computed_blocks()` 默认也会把最大命中长度压到 `request.num_tokens - 1`（调用方若配置了保存 routed experts 等信息的 `aux_output_connector`，还可经可选参数 `max_cache_hit_length` 进一步收紧上限）。它返回 `(blocks, num_new_computed_tokens, shared_prefix_boundary)`：第三项在稀疏保留组落后于 Full Attention 命中时给出要对齐钉住的前缀边界，否则为 0。

原因很简单：**模型至少要对最后一个 prompt token 跑一次前向计算，才能产出下一个 token 的 logits 来采样**。而在常规完整块路径中，Full Attention 只命中整块，最多命中 $\lfloor(\texttt{num\_tokens}-1)/B_{\mathrm{blk}}\rfloor$ 个 block：

- 设 $B_{\mathrm{blk}}=4$，8-token prompt 全缓存：最大命中 $8-1=7$，$\lfloor7/4\rfloor=1$ 块，实际复用前 4 个 token，重算后 4 个 token（整块）；
- 9-token prompt 全缓存：最大命中 $9-1=8$，$\lfloor8/4\rfloor=2$ 块，复用前 8 个 token，只重算最后 1 个 token。

```mermaid
flowchart LR
    B0["block 0: tokens 0..3 命中"] --> USE["直接复用"]
    B1["block 1: tokens 4..7"] --> DROP["留最后 token + 整块对齐"]
    DROP --> RE["重算 tokens 4..7"]
    RE --> LOGITS["产出下一个 token 的 logits"]
```

> **读图方法：** 8-token prompt 在 `B_blk = 4` 下虽然两块都有缓存，但“至少留 1 个 token 算 logits”叠加“完整块对齐”，让第 1 块整体进入重算路径。

在源码中，这一边界与下面的 lookahead 哈希一起，被统一收束进纯函数 `get_reusable_prefix_length(num_tokens, num_hash_lookahead_tokens, alignment_tokens)`：

```python
token_limit = max(0, num_tokens - max(1, num_hash_lookahead_tokens))
return token_limit // alignment_tokens * alignment_tokens
```

当没有 lookahead（$N_{\mathrm{look}}=0$）时，$\max(1,0)=1$，正好就是留出最后 1 个 token 再向下对齐！

[源码] `vllm/v1/kv_cache_interface.py` - `get_reusable_prefix_length`

[源码] `vllm/v1/core/kv_cache_manager.py` - `KVCacheManager.get_computed_blocks`

### 5.12.3 命中后的共享

请求 A 已经缓存了前缀 `[block 10, block 11]`，请求 B 命中时**不会拷贝显存数据**，而是让自己的 block table 直接指向相同的物理 ID，并通过 `touch()` 把两页的 `ref_cnt` 从 1 增到 2：

```mermaid
flowchart TB
    P0["physical block 10, ref_cnt=2"]
    P1["physical block 11, ref_cnt=2"]
    A["request A block table"] --> P0
    A --> P1
    B["request B block table"] --> P0
    B --> P1
    A --> A2["A 私有尾块 20"]
    B --> B2["B 私有尾块 37"]
```

> **读图方法：** 两个请求在上半部分共享相同的物理页 10 和 11，只在分叉后的尾部分别独占私有页 20 和 37。A 结束时只把 10 和 11 的 `ref_cnt` 减回 1，B 继续安全读取不受影响。

### 5.12.4 投机解码的 lookahead 哈希

像 EAGLE / MTP（Multi-Token Prediction，都是借助目标模型隐藏状态预测后续草稿 token 的投机解码方法）这类依赖目标模型隐藏状态的投机解码草稿层，在计算某个 block 最后一个位置的草稿 KV 时，会往前看（lookahead）紧跟在 block 后面的 $N_{\mathrm{look}}$ 个 token。如果草稿层的 block hash 只覆盖块内 token，后来一个“块内相同、紧跟下一 token 不同”的请求就会错误命中过期的草稿 KV。

当前 vLLM 用 **lookahead 哈希** 从根源解决这个问题——直接把块后的 $N_{\mathrm{look}}$ 个 token 一起编进哈希键里，只要命中就说明后续 token 也完全一致，无需再做保守的末块回退：

$$
\eta_i=\operatorname{hash}\bigl(\eta_{i-1},\;\mathrm{tokens}_i,\;(E_i,\;\mathrm{tokens}^{+N_{\mathrm{look}}}_i)\bigr)
$$

**白话：** 原本凑够一整块就能算出指纹；开启 lookahead 哈希后，要多等块后再出现 $N_{\mathrm{look}}$ 个 token 才发出这一块的指纹，所以指纹“晚出现 $N_{\mathrm{look}}$ 个 token”。

**其中：**

- $\eta_i$、$\eta_{i-1}$ 是本块与父块的链式 hash；
- $\mathrm{tokens}_i$ 是本块自己的 token；
- $N_{\mathrm{look}}$ 是 `num_hash_lookahead_tokens`（由 `VllmConfig._resolve_num_hash_lookahead_tokens()` 解析：只要配置了投机解码，且开启了 prefix caching 或 KV connector，就取 `speculator_config.num_hash_lookahead_tokens`，即草稿 KV 依赖 lookahead 时等于 `num_prefill_lookahead_tokens`，否则为 0）；
- $\mathrm{tokens}^{+N_{\mathrm{look}}}_i$ 是紧跟本块之后的 $N_{\mathrm{look}}$ 个 token；源码在打包第三项时按 Python 元组解包形式写成 `(E_i, *lookahead_tokens)`（当 $N_{\mathrm{look}}=1$ 时退化为二元组 `(E_i, lookahead_token)`），直接把这些 token 展开铺平在 `E_i` 之后；
- $E_i$ 是覆盖“本块 + 后续 $N_{\mathrm{look}}$ 个 token”的扩展 `extra_keys`（由 `generate_lookahead_block_hash_extra_keys` 生成，并在多模态输入跨块时回退索引，确保下一块不会漏掉同一多模态对象）。

**怎么算出来：** 第 $i$ 块（$i$ 从 0 起）末尾在 $(i+1)B_{\mathrm{blk}}$，需要请求长度满足 $(i+1)B_{\mathrm{blk}}+N_{\mathrm{look}}\le N_{\mathrm{tokens}}$ 才会发出 $\eta_i$。设 $B_{\mathrm{blk}}=4$、$N_{\mathrm{look}}=1$：

- 第 0 块要至少 $4+1=5$ 个 token 才出哈希；
- 第 1 块要至少 $8+1=9$ 个 token 才出哈希；
- 一个 8-token prompt 此时只发出第 0 块的哈希，第 1 块要等到生成出第 9 个 token 才出哈希。

```mermaid
flowchart TD
    A{"配置了 speculative_config?"} -->|"否"| OFF["N_look = 0, 使用常规哈希"]
    A -->|"是"| B{"开启 prefix caching 或 KV connector?"}
    B -->|"否"| OFF
    B -->|"是"| C["取 speculator_config.num_hash_lookahead_tokens"]
    C --> D{"N_look > 0?"}
    D -->|"否"| OFF
    D -->|"是"| ON["启用 lookahead 哈希"]
    ON --> S1["get_request_block_hasher 延迟 N_look 个 token 发哈希"]
    ON --> S2["get_reusable_prefix_length 保留 max(1, N_look) 个尾部 token"]
    ON --> S3["BlockStored 事件携带 lookahead_token_ids"]
    ON --> S4["流式续写会话重算前先清空重算 block_hashes"]
```

> **读图方法：** 上半段看 `N_look` 的解析决策链，下半段看 `N_look > 0` 带来的四个联动结果：哈希延迟发出、统一边界函数自动预留 `max(1, N_look)` 个 token、KV 事件带上 `lookahead_token_ids` 供外部复算，以及流式会话重算前刷新哈希。

相应地，`SingleTypeKVCacheManager.cache_blocks()` 会把待缓存长度限制在 `min(num_tokens, len(request.block_hashes) * hash_block_size)`，不会为尚未发出哈希的块强行登记。

[源码] `vllm/config/vllm.py` - `VllmConfig._resolve_num_hash_lookahead_tokens`

[源码] `vllm/v1/worker/gpu/spec_decode/speculator_config.py` - `SpeculatorConfig.num_hash_lookahead_tokens`

[源码] `vllm/v1/core/kv_cache_utils.py` - `get_request_block_hasher`、`generate_lookahead_block_hash_extra_keys`

[源码] `vllm/v1/core/block_pool.py` - `BlockPool.generate_event_extra_keys`、`BlockPool.get_lookahead_token_ids`

[测试] `tests/v1/core/test_kv_cache_utils.py` - `test_num_hash_lookahead_tokens`、`test_lookahead_block_hash_keeps_mm_inputs_for_next_block`

[测试] `tests/v1/core/test_prefix_caching.py` - `test_kv_events_reconstruct_lookahead_block_hashes`

## 5.13 完整 block 注册与重复项

`BlockPool.cache_full_blocks()` 消费请求已经算好的 `block_hashes`，把所有“完整且可提交”的块写入 `cached_block_hash_to_block`，同时跳过三类块：`null_block`、被类型 manager 的 `reachable_block_mask()` 屏蔽掉的块（例如稀疏保留策略下不可达的滑窗中间块），以及之前已经登记过的块。

如果一个物理块早先登记过较短的 partial hash（§5.15），后来继续填满并晋升为完整块，**promotion 会先删除旧的短边界哈希并发送 `BlockRemoved` 事件，再登记新的完整块哈希**，防止同一物理页继续对外宣称旧的短前缀内容。

```mermaid
stateDiagram-v2
    [*] --> Partial: 在细粒度边界登记 partial hash
    Partial --> Full: 同一页填满, 删除旧 key 后晋升为 full hash
    Full --> Evictable: 请求 free 后 ref_cnt=0, 入队尾
    Evictable --> Reused: get_new_blocks 选中该页
    Reused --> [*]: 清空全部关联 hash 键
```

> **读图方法：** 追踪一页上的“哈希键”变化：partial 晋升 full 时必须先删旧键再写新键，淘汰复用时借助反向索引把挂在这页上的所有键一次清理干净。

为了支持一页同时挂多个哈希键而不漏清理，`BlockPool` 用 `cached_block_hashes_by_block` 维护从 `block_id` 到附加键集合的反向索引，保证 eviction、promotion、移动哈希和 reset 都能把指向该页的入口全部清除。

[源码] `vllm/v1/core/block_pool.py` - `BlockPool.cache_full_blocks`、`BlockPool._remove_cached_block_hashes`

## 5.14 Free 不等于 Eviction

这是理解 Prefix Caching 最关键的一道分水岭：**请求释放 block（free）并不等于把缓存删掉（eviction）**。

### 5.14.1 请求 free 与逆序释放

请求结束或被抢占时，`KVCacheManager.free(request)` 通知 coordinator 先调用 `cache_blocks_on_free()`（例如 Mamba 在稀疏保留模式下于释放前保存最新 decode 恢复点并降权已被替代的旧状态），再通过 `pop_blocks_for_free()` 摘除请求表并经 `trim_null_head()` 去掉开头空洞，最后按**逆序**把块交给 `BlockPool.free_blocks()`。

为什么逆序？因为一条请求越靠后的尾部 block 越独特、越难被别的请求复用，逆序归还让尾部比前缀更早排到队列前侧、更早被淘汰。在 `free_blocks()` 内，引用计数减到 0 的页会按状态分流：

```text
free queue 队头 (最先分配/淘汰)                                        队尾 (最后淘汰)
[未缓存最近释放(LIFO)] ... [被降权的旧缓存] ... [较早释放的缓存] ... [刚释放的缓存(近似 LRU)]
```

一旦某块 cached block 的最后一位持有者离开：它的 `ref_cnt` 变为 0、进入 free queue 队尾，**但它的 `block_hash` 依然保留在哈希表里**，随时可以被新来的请求命中救活。

### 5.14.2 cache eviction 与 reset 安全条件

真正的 **eviction** 发生在两个时刻：

1. **按需淘汰**：`get_new_blocks()` 从 free queue 队头挑走了一块带 hash 的页时，调用 `_maybe_evict_cached_block()` 删除其所有缓存键；
2. **显式淘汰**：外部组件调用 `evict_blocks(block_ids)` 时删除指定页的缓存键；如果该页当前仍有 `ref_cnt > 0`，它只失去“被新请求命中”的资格，不会从正在使用它的请求手里夺走，也不会放回 free queue。

```mermaid
flowchart TD
    OWN["ref > 0, 已缓存"] --> FREE["请求 free"]
    FREE --> EVICTABLE["ref = 0, hash 仍在, 进入队尾"]
    EVICTABLE -->|"新请求命中"| OWN
    EVICTABLE -->|"get_new_blocks 挑走"| RM["删除全部 hash 键"]
    RM --> NEW["ref = 1, 未缓存, 归属新请求"]
    OWN -->|"显式 evict_blocks"| LIVE["ref > 0 照常运行, 但 hash 已移除"]
```

> **读图方法：** 区分两条出口：向上回环表示“free 后仍被新请求命中救活”，向下表示“内存吃紧时真正被淘汰改作他用”，右侧表示显式淘汰只撤掉索引、不抢占在用页。

**重置前缀缓存（`reset_prefix_cache()`）** 也有严格安全护栏：每个 `BlockPool` 都要求当前“已用块数恰好等于 1”（即只剩永久占位的 `null_block`，没有任何活跃请求）。`KVCacheCoordinator.reset_prefix_cache()` 会对所有 single-type manager 涉及的 pool 去重（包括 HiSparse 私有 host pool）后逐个 reset；注意这不是跨 pool 原子事务。

[源码] `vllm/v1/core/kv_cache_manager.py` - `KVCacheManager.free`、`KVCacheManager.evict_blocks`、`KVCacheManager.reset_prefix_cache`

[源码] `vllm/v1/core/kv_cache_coordinator.py` - `KVCacheCoordinator.reset_prefix_cache`

[源码] `vllm/v1/core/block_pool.py` - `BlockPool.free_blocks`、`BlockPool.evict_blocks`、`BlockPool.reset_prefix_cache`

## 5.15 Partial-tail、Copy-on-Write 与 Mamba Checkpoint

常规单组 Full Attention 只按完整 block 命中和缓存，但混合模型（尤其是 Full Attention + Mamba）打破了“所有组 block size 相同”的前提。这一节讲清细粒度 partial-tail、Copy-on-Write 和 Mamba prefill checkpoint 如何协作。

### 5.15.1 什么时候允许细粒度 partial hash hit

不要把“partial block 永远不能进 prefix cache”当成绝对规律。更准确的规则由 `partial_hash_hits_enabled()`（`vllm/v1/core/kv_cache_utils.py`）给出：

- 模型中存在开启前缀缓存的 Mamba group，且其 `block_size` 大于 `hash_block_size`（或在 `DCP > 1` 时大于等于 `hash_block_size`）；
- 所有其他参与前缀缓存的 group，凡是有效 block size 不等于 `hash_block_size` 的，其 manager 都声明了 `supports_fine_grained_hash_lookup = True`（如 `FullAttentionManager` 与 `MambaManager`；`SlidingWindowManager` 为 `False`，因此当参与前缀缓存的滑窗组有效 block size 不等于 `hash_block_size` 时，会关闭 partial hit）。

只有在这些条件下，`HybridKVCacheCoordinator` 才会把 `enable_partial_hash_hits` 置为真，并将命中对齐粒度 `cache_hit_alignment_tokens` 降到 `hash_block_size`（否则保持在 `scheduler_block_size`，即各组有效 block size 的最小公倍数）。

[源码] `vllm/v1/core/kv_cache_utils.py` - `partial_hash_hits_enabled`、`resolve_kv_cache_block_sizes`、`resolve_cache_hit_alignment_tokens`

[源码] `vllm/v1/core/kv_cache_coordinator.py` - `HybridKVCacheCoordinator.__init__`

### 5.15.2 注册元数据与不同角色续写时的 CoW 分工

`BlockPool.cache_partial_block()` 不会新分物理页，也不会拷贝 GPU 数据，它只是给一个已存在的物理 block 挂上位于细粒度 hash 边界的查找键。

```mermaid
flowchart LR
    PB["已有物理 block 21: 覆盖下标 6..11（第 7~12 个 token）"]
    B8["hash 边界: 前 8 个 token"] -->|"挂 partial hash key"| PB
    B10["后续推进: 前 10 个 token"] -->|"替换/新增边界元数据"| PB
```

> **读图方法：** `cache_partial_block` 操作的完全是左侧哈希键到右侧同一物理块 21 的映射关系，不涉及额外显存分配。

一旦块 21 挂上了“前 10 个 token”的 partial 缓存键，之后继续写入第 11 个 token（下标 10）时是否需要 Copy-on-Write，取决于“谁在写”以及“这是 Attention 还是 Mamba”：

**情况一：后续新请求命中 partial 块并继续写（正向 CoW）。** 无论 `FullAttentionManager` 还是 `MambaManager`，新请求 C 命中 partial 块 21 后都会被记入 `_partial_hit_reqs`。当 C 继续分配槽位写入第 11 个 token（下标 10）时，`allocate_new_blocks()` 调用 `_apply_cow(request_id, block_idx, source_block, cow_block)` 申请私有新块 35、下发 `(21 -> 35)` 拷贝并把 C 的表项改指新块 35，原块 21 保持完整供其他请求命中：

```mermaid
sequenceDiagram
    participant P as Prefix Cache
    participant R as 后续命中并续写的请求
    participant BP as BlockPool
    participant W as Worker
    R->>P: 命中前 10 个 token 对应的 partial block 21
    R->>BP: 申请可写目标块
    BP->>BP: 块 21 已缓存, 需保护共享前缀
    BP-->>R: 分配新块 35
    R->>W: 经 _pending_cow_copies 下发复制 (21 -> 35)
    W->>W: 先把前 10 个 token 的状态拷到 35, 再写第 11 个 token（下标 10）
    P->>P: 块 21 原封不动, 仍可供其他请求命中
```

> **读图方法：** 从上向下看后续消费方触发正向 CoW 的配合过程：Scheduler 侧把 `(source, dst)` 记入 `_pending_cow_copies` 并通过 `take_kv_cache_block_copies()` 发给 Worker，Worker 在本步 forward 之前先把前缀状态拷到私有新块 35，从而保护原缓存页 21。

**情况二：原持有者自己继续往下生成（两类 manager 分叉）。**

- **`FullAttentionManager` 原持有者原地追加（不触发 CoW）**：`FullAttentionManager._cache_partial_tail_block()` 不会把原持有者放进 `_partial_hit_reqs`。因为常规 Attention 中新生成的 token 落在块尾互不重叠的空闲槽位 `boundary % B .. B - 1` 上，不会覆写前 10 个 token 已缓存的 K/V；原持有者直接继续写入块 21，待整块填满后按 §5.13 晋升为 full hash。
- **`MambaManager` 原持有者执行反向 CoW**：Mamba 一个块只存一份会被每步原地覆写的单一递推状态，因此 `MambaManager._cache_partial_tail_block()` 会把原持有者一并记入 `_partial_hit_reqs`。但运行中请求的 Worker block table 必须保持 append-only（不能原地替换已有表项），所以原持有者继续推进时，`MambaManager.allocate_new_blocks()` 执行**反向 CoW**：调用 `block_pool.move_block_hashes(source_block, cow_block)` 把缓存键迁到新分配的 `cow_block`，同时把 `(source_block, cow_block)` 记入 `_pending_cow_copies`——Worker 在 forward 前把边界快照拷到 `cow_block` 保存，运行中的原请求则留在 `source_block` 上原地推进（并把 `cow_block.block_hash` 加入 `cached_blocks_this_step` 推迟同一步内兄弟请求对它的命中）。

[源码] `vllm/v1/core/block_pool.py` - `BlockPool.cache_partial_block`、`BlockPool.move_block_hashes`

[源码] `vllm/v1/core/single_type_kv_cache_manager.py` - `SingleTypeKVCacheManager._apply_cow`、`FullAttentionManager._cache_partial_tail_block`、`MambaManager._cache_partial_tail_block`、`MambaManager.allocate_new_blocks`、`_pending_cow_copies`

### 5.15.3 命中边界契约与 Mamba 独立 prefill checkpoint

混合模型下，EngineCore 在初始化时把 `hash_block_size` 和 `cache_hit_alignment_tokens` 写入所有 `KVCacheConfig` 下发给 Worker，确保两侧对“缓存命中落在哪个边界”口径完全一致。

稀疏保留策略（如 `prefix_cache_retention_interval = 0`）下，`KVCacheCoordinator.cache_blocks()` 调用 `replay_boundaries(num_prompt_tokens, num_hash_lookahead_tokens)` 计算两个可达边界——原 prompt 重发边界 `get_reusable_prefix_length(...)` 与续写边界 `num_prompt_tokens`——连同 `shared_prefix_boundary` 一起传给各 manager，避免把共享前缀交汇点误当成不可达而丢弃。

对于开启前缀缓存的 Mamba group，有一个关键结构不变式：`req_to_blocks[i]` 严格对应第 `i` 个块区间 `(i * B, (i + 1) * B]` 的状态。如果一个 prefill chunk 在中途跨过某个对齐的可复用 checkpoint 位置（由 `get_reusable_prefix_length()` 选出并经 `is_mamba_prefill_checkpoint_valid()` 校验），`MambaManager.prepare_prefill_checkpoint()` 会临时从池里申请一块**独立于 `req_to_blocks` 的 detached block**，注册 partial hash 后挂入 `take_mamba_prefill_checkpoints()`，由 Worker 在 forward 时把该位置的递推状态单独导出到这块 detached block 中，既留住了可复用 checkpoint，又不破坏主 block table 的槽位不变式：

```mermaid
flowchart TD
    IN["prepare_prefill_checkpoint()"] --> CHK{"开启 prefix_caching 且是 prefill chunk?"}
    CHK -->|"否"| NONE["返回 None"]
    CHK -->|"是"| MID["若起点在块中且跨过块尾: 记入 _mid_block_states 跳过块尾缓存"]
    MID --> SEL["_select_prefill_checkpoint() 筛选候选并校验 is_mamba_prefill_checkpoint_valid"]
    SEL --> VALID{"ckpt_pos > 0?"}
    VALID -->|"否"| NONE
    VALID -->|"是"| ALLOC["get_new_blocks(1) 分配独立 detached block（不加入 req_to_blocks）"]
    ALLOC --> CACHE["cache_partial_block() 登记 partial hash, 挂入 _pending_prefill_checkpoints"]
    CACHE --> WORKER["Worker forward 时在 offset 处导出递推状态到 detached block"]
```

> **读图方法：** 从上向下追踪 Mamba 独立 prefill checkpoint 的决策链：先过滤非 prefill 步并标记跨过块尾的块内起点（防止后续把非块尾状态误登记为完整块），再经 `_select_prefill_checkpoint()` 选出合法对齐位置 `ckpt_pos`；只有 `ckpt_pos > 0` 才会申请不进 `req_to_blocks` 的 detached block，交由 Worker 在 forward 时单独导出该处状态。

此外，HiSparse 把 host / hot / device 三层拆成 `HiSparseHostManager`、`HiSparseHotManager`、`HiSparseDeviceManager`，由 `vllm/v1/hisparse/coordinator.py` 的 `HiSparseCoordinator` 接线。host 层使用私有 `BlockPool`（`HiSparseHostManager.bind_host_pool`），其 host CoW 走 `take_host_cow_copies()` 交由 connector 处理，不混入普通 GPU 池。集成 GPU（如 GB10、Thor）还可打开 `CacheConfig.kv_cache_host_pinned`，把 KV 放在 host-pinned 内存；它与 HiSparse、sleep mode 等路径互斥，启动时由 Worker 检查。

[源码] `vllm/v1/kv_cache_interface.py` - `get_reusable_prefix_length`、`is_mamba_prefill_checkpoint_valid`

[源码] `vllm/v1/core/kv_cache_coordinator.py` - `replay_boundaries`、`KVCacheCoordinator.cache_blocks`

[源码] `vllm/v1/core/kv_cache_manager.py` - `KVCacheManager.get_state_checkpoint_tokens`、`take_mamba_prefill_checkpoints`

[源码] `vllm/v1/core/single_type_kv_cache_manager.py` - `MambaManager.prepare_prefill_checkpoint`、`HiSparseHostManager.bind_host_pool`

[测试] `tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py` - `test_hybrid_mamba_partial_tail_owner_uses_cow_on_continue`、`test_hybrid_sliding_window_group_disables_partial_hash_hits`、`test_resolved_cache_hit_alignment_matches_coordinator`

[测试] `tests/v1/core/prefix_cache/test_partial_prefix_cache_primitives.py` - `test_later_request_hits_cached_partial_tail`、`test_partial_block_promotes_to_direct_full_block_hash`

## 5.16 Sliding Window：回收旧位置但保持表结构

Full Attention 的未来 token 可能读取全部历史，而 Sliding Window 只需要最近一段窗口。因此 `SlidingWindowManager` 会不断把滑出窗口的旧页释放回池，并在原逻辑位置填入 `null_block` 保持索引不变。

```mermaid
flowchart LR
    O0["旧 block 0"] --> N0["null"]
    O1["旧 block 1"] --> N1["null"]
    K2["保留 block 2"] --> T["请求 block table"]
    K3["保留 block 3"] --> T
    K4["当前 block 4"] --> T
```

> **读图方法：** 左侧前两块已滑出窗口，被替换成 `null`；右侧窗口内的块位置号不变，保证逻辑位置到 block 下标的整除关系不乱。

### 5.16.1 Manager 侧：按已确认 token 释放与准入上限

**释放边界绝不能用乐观推进的 `num_computed_tokens`**，因为 GPU 上还在跑的 in-flight step 仍可能读取更老的窗口，投机解码也可能拒绝回滚。`allocate_slots()` 传给 `remove_skipped_blocks()` 的是已确认完成的位置：

```text
processed_computed_tokens = max(0, total_computed_tokens - request.num_in_flight_tokens)
```

随后 `SlidingWindowManager` 按窗口左侧必须保持可读的 token 数 $N_{\mathrm{ret}}$（由 `SlidingWindowManager.sliding_window_reach` 定义，`N_ret = sliding_window - 1 + extra_retained_tokens`，其中 `extra_retained_tokens = vllm_config.num_reprefillable_tokens` 在全局分组阶段写入）计算可释放的整块数：

```text
num_skipped_tokens = max(0, processed_computed_tokens - N_ret)
num_skipped_blocks = min(num_skipped_tokens // B_blk, len(req_blocks))
```

**白话：** 窗口左边彻底不会再读到的整块可以立刻还给内存池换成 null；跨在窗口边界上的那一块虽然只剩几个有效 token，也必须整块留着。

**怎么算出来：** 设 `sliding_window = 128`、`extra_retained_tokens = 0`（$N_{\mathrm{ret}}=127$）、$B_{\mathrm{blk}}=16$、`total_computed_tokens = 300`、`num_in_flight_tokens = 20`：先得 `processed_computed_tokens = 280`，再得 `num_skipped_tokens = 280 - 127 = 153`，可释放 $\lfloor153/16\rfloor=9$ 块（token 0..143）。单位检查：token $\div$ (token/block) = block。

同样地，启动池容量检查和运行时完整序列准入共享同一个单请求最大持有上限 `SlidingWindowManager.max_admission_blocks`：

```text
num_tokens = min(N_ret + max_in_flight_tokens, max_model_len)
max_admission_blocks = ceil(num_tokens / B_blk) + 1
```

**白话：** 窗口保留量加上在途 token 上限（不超过 `max_model_len`），向上取整成块后再加 1 块，用来应对窗口起点没对齐块边界的情况（例如块大小 4、窗口 4 时可能横跨 `[XXCD][EF]` 两块）。

**怎么算出来：** 设 `sliding_window = 512`（$N_{\mathrm{ret}}=511$）、`max_in_flight_tokens = 256`、$B_{\mathrm{blk}}=16$、`max_model_len = 8192`：$\min(511+256, 8192)=767$，$\lceil767/16\rceil+1=48+1=49$ 块（远大于天真的 $\lceil512/16\rceil=32$ 块）。

[源码] `vllm/v1/core/single_type_kv_cache_manager.py` - `SlidingWindowManager.sliding_window_reach`、`SlidingWindowManager.max_admission_blocks`、`SlidingWindowManager.get_num_skipped_tokens`

### 5.16.2 Worker 侧接口：把滑窗边界传给 `gather_block_tables`

Manager 释放窗口外旧页后，这些物理页可能立刻被其他请求复用，但 Worker 持久保存的 block table 中仍残留着旧块 ID；若 attention kernel 加载跨窗口边界的 tile 时误读到被复用页中的无效数据（甚至 NaN），会污染输出。因此本层通过 `KVCacheGroup.sliding_window_reach` 把窗口左沿保留宽度 $N_{\mathrm{ret}}$ 写入配置交给 Worker，由 GPU 侧 `BlockTables.gather_block_tables()`（`vllm/v1/worker/gpu/block_table.py`）与 CPU 侧 `CPUBlockTables.gather_block_tables()`（`vllm/v1/worker/cpu/block_table.py`）在收集本步 forward 块表时，将完全落出窗口左沿的整块表项改写为 null block（ID `0`）。该步的跳过条件、$n_{\mathrm{null}}$ 公式、手算例子与流程图见**第 06 章 6.6.4 节**。

## 5.17 外部 KV、P/D 与延迟缓存

当部署了外部 KV connector（例如 CPU offload 或 Prefill/Decode 分离）时，connector 可以告诉 Scheduler 某段前缀在远端已有 KV。此时 `allocate_slots()` 只需通过三个边界参数与外部系统衔接，不必了解传输协议细节：

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant K as KVCacheManager
    participant C as KV Connector
    participant W as Worker
    S->>C: 查询外部前缀命中
    C-->>S: 返回 N 个 external computed tokens
    S->>K: allocate_slots(ext=N, delay_cache_blocks=True, skip_zeroing_group_ids=...)
    K-->>S: 返回目标物理 block IDs
    S->>W: 异步接收远端 KV 写入目标块
    W-->>S: 传输完成
    S->>K: cache_blocks() 登记为可复用前缀
```

> **读图方法：** 重点看倒数两步的时序分离：分配目标块时传 `delay_cache_blocks=True`，**绝不能在传输完成前就登记 hash**；只有 Worker 确认数据落盘到位后，Scheduler 才在 `_update_waiting_for_remote_kv()` 里调用 `cache_blocks()` 登记。

四个容易忽略的接口契约：

1. **零新计算也可合法分配**：只要 `num_new_tokens`、`num_external_computed_tokens`、`num_new_computed_tokens` 三者不全为 0 就合法（例如异步 KV load 只需接纳外部块而不算新 token）；
2. **跳过清零与失败恢复**：如果模型需要清零新块（`needs_kv_cache_zeroing`），connector 确认会覆写的组会放进 `skip_zeroing_group_ids` 避免并发清零；若异步加载失败，Scheduler 会对未写入区间调用 `record_blocks_for_zeroing()` 补救；
3. **跨组命中分歧**：混合模型（Mamba + Full Attention）下，`get_computed_blocks_for_connector()` 允许上报更长的 Full Attention 本地命中并标记 `hit_diverged`，由 connector 补齐滞后组的远端状态，若无外部命中则回退到 `get_computed_blocks()` 收敛边界；
4. **bounded-replay 窗口**：对于开启了 `bounded_replay` 的滑窗组，如果远端传输本身没有恢复其滑窗内容（`_load_restores_replay_window()` 为假），Scheduler 会回退重算尾部窗口，而不会把“远端命中 N token”等同于所有组状态完整。

[源码] `vllm/v1/core/kv_cache_manager.py` - `get_computed_blocks_for_connector`、`allocate_slots`、`record_blocks_for_zeroing`

[源码] `vllm/v1/core/sched/scheduler.py` - `_load_restores_replay_window`、`_update_waiting_for_remote_kv`

## 5.18 分配失败与 Scheduler 抢占的边界

`KVCacheManager` 是**机制层**，只回答“按当前空闲量能不能分配”；返回 `None` 后该抢占谁、按 FCFS 还是优先级选 victim，全都是 Scheduler 的**策略职责**。

```mermaid
flowchart LR
    K["allocate_slots()"] -->|"返回 blocks"| OK["继续本轮调度"]
    K -->|"返回 None"| S{"Scheduler 当前处于哪个阶段"}
    S -->|"running 扩容"| V["按调度策略选择 victim"]
    S -->|"waiting 准入"| WAIT["停止本轮新请求接纳"]
    V --> F["free 回收 victim 的 blocks"]
    F --> K
```

> **读图方法：** 不要把所有返回 `None` 都理解成抢占：只有上方 `running` 请求扩容失败才会进入抢占循环，下方 `waiting` 准入失败通常是直接停止本轮接纳。

反之，Scheduler 也不应自己手算某种 attention 需要多少页——把请求进度和 lookahead 交给 `KVCacheManager`，由各 `SingleTypeKVCacheManager` 统一预测与分配，策略层和内存层才能各自演化而不漂移。

## 5.19 随书教学模型与单元测试

仓库自带的无依赖教学模型 `examples/ch05_kv_cache_blocks.py` 用约 400 行纯 Python 演示了核心元数据状态机（block 0 作为 null block、请求 block table、引用计数共享、free queue 兼做淘汰队列、分配前预测、partial-tail 与 CoW、reset 活跃请求护栏）。运行命令：

```bash
python3 examples/ch05_kv_cache_blocks.py
python3 -m unittest tests.test_ch05_kv_cache_blocks -v
```

示例输出关键行：

```text
after A: (3, 4, 5, 6, 2, 1)
B hit: 6 blocks: (1, 3)
B CoW: (CowCopy(src_block_id=2, dst_block_id=3),)
```

读法：A 释放后，其完整块 1 和 partial 尾块 2 留在队列尾部（块 2 在前优先淘汰）；B 命中前 6 个 token，共享完整前缀块 1，因要在 partial 块 2 上继续写而新分块 3 作为 CoW 目标，保护原缓存块 2。随书 10 个单元测试分别固定了容量手算、TP 均分、引用计数共享、free 不删 hash、未缓存尾块优先复用、最后 token 重算、原子失败、消费方/持有方 CoW 以及 reset 护栏十条契约。注意教学模型的 `extend_request()` 为了聚焦写保护直觉，将原持有者续写简化为了正向 CoW（真实 vLLM 中 `FullAttentionManager` 原持有者直接在块尾空槽原地追加，`MambaManager` 原持有者则执行 §5.15.2 的反向 CoW）。

教学模型刻意省略了 GPU 张量与异步拷贝、多 group 固定点收敛、Sliding Window 空洞、Mamba detached checkpoint、connector 事件和并发线程，因此只用于验证状态机，不用于性能结论。真实上游核心契约可重点对照以下测试：

- `tests/v1/core/test_single_type_kv_cache_manager.py`：预测器与分配器一致、准入上限与 Mamba checkpoint 映射；
- `tests/v1/core/prefix_cache/test_partial_prefix_cache_primitives.py`：partial 条目命中、reset 与 full promotion；
- `tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py`：混合模型 CoW、对齐一致与滑窗禁用 partial hit；
- `tests/v1/core/test_reset_prefix_cache_e2e.py`：端到端 reset 行为。

## 5.20 可复现实验与调优排查清单

完整实验模板见 [第 05 章实验文档](../../experiments/ch05-kv-cache-blocks.md)（本机无可用 NVIDIA GPU runtime，以下动态实验为方法说明）。建议按顺序做四组观测：

1. **公式对照启动日志**：从模型 config 手算 BF16 每 token 字节，对比启动日志的 `Available KV cache memory`、`GPU KV cache size` 和 `Maximum concurrency`；若有偏差，核对 TP head 复制、KV dtype、MLA、padding 和多 group 打包；
2. **Prefix sharing 观测**：对比长公共前缀与不同前缀在固定采样参数和并发下的 cached tokens 与 TTFT（p50/p90）；
3. **逐步加压**：提高长上下文并发，同时记录 KV usage、prefix hit rate、preemption 次数和 TTFT/ITL，区分“高利用率无抢占”和“反复抢占重算”；
4. **Block size 对照**：仅在当前 backend 支持范围内对比，综合评估尾部碎片、block table 长度、哈希粒度与 kernel 吞吐。

线上遇到 KV 容量紧张或 OOM 时，按以下因果链逐项排查，每次只改一个变量：

```mermaid
flowchart TD
    OOM["KV 不足或 OOM"] --> W["1. 核对真实长度、并发与前缀分布"]
    W --> S["2. 核对 KVCacheSpec / layout / KV dtype / 混合分组"]
    S --> N["3. 检查 max_model_len、大 batch 与 CUDA Graph 非 KV 峰值"]
    N --> M["4. 观察 usage、preemption 次数与 prefix hit rate"]
    M --> C["5. 每次只调一个参数并同负载复测"]
```

> **读图方法：** 从上到下做排查，不要一上来就盲目拉高 `gpu_memory_utilization`——高 usage 且无抢占往往是健康状态，真正要治的是反复抢占或非 KV 峰值吃掉余量。

## 5.21 常见误解修正

下面整理初学者最容易踩坑的八个误解，读完后可对照检验自己的直觉：

| 常见误解 | 事实修正 |
|---|---|
| `KVCacheBlock` 就是一块 K/V tensor | 它是 EngineCore 侧轻量元数据；真实数值存在 Worker 设备显存中 |
| PagedAttention 等于整个 KV Cache 管理器 | PagedAttention 消费 block table 做寻址与计算；分配、共享、回收、淘汰属于本章 |
| 请求一结束，KV 就立刻清空消失 | `ref_cnt` 归零的 cached block 仍保留 hash，直到被新分配挑走才淘汰 |
| `ref_cnt=0` 的命中块不占空闲容量 | 它们就在 free queue 里，`touch` 会摘走它们，预测时必须计入，防止重复计账 |
| 全 prompt 命中就可以零计算直接吐词 | 默认至少留最后 1 个 token（或 lookahead 宽度）算 logits，整块对齐时可能重算最后整块 |
| Prefix cache 只看局部 token IDs | 链式哈希覆盖整段前缀，并包含 LoRA、多模态、cache salt、prompt embeds 等 `extra_keys` |
| partial block 永远不能进入 prefix cache | 特定混合 Mamba 路径支持细粒度 partial entry 与 CoW，但受 manager 能力和对齐条件约束 |
| `num_blocks` 是每层各自拥有的块数 | 它是所有设备 group 共享的统一编号总数，多 group 请求会从同一池各借若干编号 |

## 5.22 源码追踪与思考题

建议在阅读第二遍时，带着下面几道题直接翻源码或推演设计：

1. **从启动到显存**：从 `EngineCore._initialize_kv_caches()` 追到 `get_kv_cache_layer_configs()` $\to$ `get_global_kv_cache_groups()` $\to$ `determine_available_memory()` $\to$ `plan_kv_cache()` $\to$ `Worker.initialize_from_config()`，标出哪个阶段确定虚拟上限，哪个阶段真正 commit 显存（分别看常规路径和 Extensible KV 路径）。
2. **证明 free 不删除 hash**：从 `KVCacheManager.free()` 追到 `BlockPool.free_blocks()`，确认 cached block 进入队尾时并没有调用 `_remove_cached_block_hashes()`，再找出真正触发它的两处调用点。
3. **理解两轴解耦的好处**：对比 `AttentionSpec` + `SlidingWindowManager.Params` 与旧式的继承子类写法——如果要为 `MLAAttentionSpec` 新增一种 `SinkFullAttentionManager` 策略，两轴设计下需要新增或改动哪些类？
4. **找准 `allocate_slots()` 的无副作用边界**：在 `vllm/v1/core/kv_cache_manager.py` 中逐行标出完整序列检查、过期块释放、本步预测、第一次 `touch` 和第一次 `get_new_blocks` 的位置，解释为什么过期块释放允许出现在失败返回之前。
5. **partial promotion 推演**：阅读 `test_partial_block_promotes_to_direct_full_block_hash`，画出同一物理块从 partial key 晋升到 full key 过程中 `block_hash` 和 `cached_block_hash_to_block` 的变化，并说明不删旧 key 会引发什么 bug。

## 5.23 本章源码索引

以下列出本章核心概念在锁定 revision 中的主要源码落点，按“规格与配置 $\to$ 启动规划 $\to$ 运行时管理”分层检索：

### 两轴规格、布局与配置

这一组文件定义了物理页格式、管理策略配置和最终下发给 Worker 的 `KVCacheConfig`：

- `vllm/v1/kv_cache_interface.py`：`KVCacheSpec`、`AttentionSpec`、`MLAAttentionSpec`、`HiddenStateCacheSpec`、`MambaSpec`、`ManagerConfig`、`KVCacheLayerConfig`、`KVCacheGroup`、`PrefixLookupGroup`、`KVCacheTensor`、`KVCacheConfig`、`get_reusable_prefix_length`、`is_mamba_prefill_checkpoint_valid`
- `vllm/v1/kv_cache_layout.py`：`KVCacheLayout`
- `vllm/config/cache.py`：`CacheConfig.DEFAULT_BLOCK_SIZE`、`enable_extensible_kv_cache`、`kv_cache_host_pinned`、`_apply_block_size_default`、`KVCacheDTypeHandler`
- `vllm/config/vllm.py`：`_resolve_num_hash_lookahead_tokens`、`adjust_dcp_kv_cache_interleave_size`、`_resolve_extensible_kv_cache`
- `vllm/platforms/interface.py`：`update_block_size_for_backend`、`_preferred_block_size_for_backends`、`get_kv_cache_config_builder_cls`

### 启动显存测量、规划与可扩展提交

这一组文件负责把每层配置和可用显存转化为统一的 `num_blocks` 与设备张量：

- `vllm/v1/engine/core.py`：`EngineCore._initialize_kv_caches`
- `vllm/v1/core/kv_cache_planning.py`：`can_share_block_table`、`unify_kv_cache_spec_page_size`、`get_kv_cache_groups`、`get_global_kv_cache_groups`、`plan_kv_cache`、`_check_enough_kv_cache_memory`、`DefaultKVCacheConfigBuilder`、`finalize_extensible_kv_cache`
- `vllm/v1/core/kv_cache_config_builder.py`：`KVCacheConfigBuilder`、`get_kv_cache_config_builder`
- `vllm/v1/worker/gpu_worker.py`：`Worker.init_device`、`Worker.determine_available_memory`、`Worker.initialize_from_config`、`Worker.compile_or_warm_up_model`
- `vllm/v1/worker/extensible_kv_cache.py`：`ExtensibleKVCache`、`ensure_kv_cache_blocks`、`extend_kv_cache`
- `vllm/v1/worker/utils.py`：`request_memory`

### 运行时分配、哈希、共享与回收

这一组文件实现调度期每个 step 的前缀查找、slot 分配、CoW 和释放淘汰：

- `vllm/v1/core/kv_cache_utils.py`：`KVCacheBlock`、`FreeKVCacheBlockQueue`、`trim_null_head`、`get_request_block_hasher`、`generate_lookahead_block_hash_extra_keys`、`partial_hash_hits_enabled`、`resolve_cache_hit_alignment_tokens`、`get_max_concurrency_for_kv_cache_config`
- `vllm/v1/core/kv_cache_manager.py`：`KVCacheBlocks`、`KVCacheManager`（`get_computed_blocks`、`allocate_slots`、`free`、`cache_blocks`、`num_recyclable_hit_blocks`、`reclaim_blocks`、`get_state_checkpoint_tokens`、`take_mamba_prefill_checkpoints`）
- `vllm/v1/core/kv_cache_coordinator.py`：`KVCacheCoordinator`、`UnitaryKVCacheCoordinator`、`HybridKVCacheCoordinator`、`replay_boundaries`、`reset_prefix_cache`、`get_num_cacheable_tokens`
- `vllm/v1/core/single_type_kv_cache_manager.py`：`SingleTypeKVCacheManager`、`FullAttentionManager`、`SlidingWindowManager`、`SparseSlidingWindowManager`、`ChunkedLocalAttentionManager`、`MambaManager`、`CircularBufferManager`、`CrossAttentionManager`、`HiSparseHostManager`、`HiSparseHotManager`、`HiSparseDeviceManager`
- `vllm/v1/core/block_pool.py`：`BlockHashToBlockMap`、`BlockPool`（`cache_full_blocks`、`cache_partial_block`、`get_new_blocks`、`touch`、`free_blocks`、`evict_blocks`、`reset_prefix_cache`、`deprioritize_blocks`）
- `vllm/v1/request.py`：`Request.get_prefix_cache_hit_limit`、`Request.get_max_cache_hit_length`

## 5.24 与下一章的接口

到这里，我们已经打通了从请求到物理页编号的完整链条：

```text
request -> per-group logical block table -> physical block IDs -> Worker KV tensor allocation
```

还剩下最后一公里：GPU/CPU attention kernel 如何把 `sequence position -> logical block -> block ID -> byte/slot offset` 翻译成真实的 K/V 读写，以及 attention backend 如何挑选 FlashAttention、FlashInfer 或其他分页实现。第 06 章将沿着 `Attention`、backend selector、metadata builder、Worker `BlockTables` 和 paged attention kernel 继续展开。

## 本章小结

KV Cache 管理的核心不是“保存一个大张量”，而是在动态并发服务中维护所有权、复用和一致性：

1. **两轴解耦**：`KVCacheSpec` 定义每页物理布局与字节大小，`ManagerConfig` 定义分配/回收/前缀策略，按层配对为 `KVCacheLayerConfig`，能共享 block table 的层归为 `KVCacheGroup`；
2. **统一池化**：启动时通过显存 profiling（或 Extensible KV 的预留 + warmup 后实测定稿）从最宽设备 group 推导出全池共享的 `num_blocks`，并永久保留 block 0 作为 `null_block`；
3. **分层协同**：`KVCacheManager`、`KVCacheCoordinator`、`SingleTypeKVCacheManager` 与 `BlockPool` 各司其职，先预测容量再修改状态；
4. **前缀共享与淘汰分离**：链式哈希（含 `extra_keys` 与投机 lookahead 哈希）驱动前缀复用，引用计数避免拷贝；请求 `free` 后缓存块仍可命中，真正被新分配挑走时才 `evict`；
5. **边界清晰**：partial-tail CoW、Mamba detached checkpoint、Sliding Window 双侧保护（Manager 释放 + Worker 屏蔽）、外部 KV 延迟缓存和 Scheduler 抢占各自守好职责边界。

本章正文、图示、教学模型和 CPU 单元测试已完成，`content_complete=true`；当前环境没有可用的 NVIDIA GPU runtime，未实测显存 profiling 与 GPU 拷贝，因此 `runtime_verified=false`，状态保持 `draft`。

## 第一遍自检

先用自己的话回答下面三个问题，再展开核对线索；更深入的源码追踪留给第二遍阅读：

1. 在普通单组 Full Attention、无共享的教学条件下，每块容纳 4 token，9 个 token 需要几块？尾块空几个位置？
2. 一块已缓存的物理页当前 `ref_cnt = 2`，一个请求结束后能直接分给新请求覆写吗？两个请求都结束后它的 hash 会立刻消失吗？
3. 在两轴设计下，为什么同为 `AttentionSpec` 的 Full Attention 层和 Sliding Window 层不能合并进同一个 `KVCacheGroup`？

<details>
<summary>答题线索</summary>

1. 需要 3 块，共 12 个位置，尾部空 3 个位置。算法：$\lceil9/4\rceil=3$ 块；尾部空位 $N_{\mathrm{tail}}=(4-(9\bmod4))\bmod4=3$（$S=9$、$B_{\mathrm{blk}}=4$）。
2. 不能。第一个请求结束只把 `ref_cnt` 从 2 降到 1，另一个请求还在读取；即使两个请求都结束让 `ref_cnt` 归零，页面只是进入 free queue 队尾，hash 仍保留直到该页被新分配选中淘汰。
3. 尽管物理规格 `KVCacheSpec` 可以相同，但它们的分配策略 `ManagerConfig` 不同（一个是 `FullAttentionManager`，一个是 `SlidingWindowManager`），滑窗层需要随进度把旧逻辑位置释放成 `null_block`，而全量层必须一直保留，因此不满足 `can_share_block_table`，必须分属不同 `KVCacheGroup` 维护各自的 block table。

</details>
