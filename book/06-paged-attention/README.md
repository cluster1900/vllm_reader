---
title: "第06章 PagedAttention 与 Attention Backend"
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
scope: "分页 KV 寻址、block table、slot mapping、attention metadata、backend 选择和当前 FlashAttention 路径"
prerequisites:
  - 第01章
  - 第04章
  - 第05章
---

# 第06章 PagedAttention 与 Attention Backend

> KV block 可以散落在设备内存的不同位置，attention kernel 为什么仍能把它们看成一条按
> token 顺序排列的历史序列？

## 本章定位

第 05 章停在 request 的 block table：Scheduler 已经决定一个请求拥有哪些物理 block，
但 GPU 还需要把逻辑 token 位置翻译成真实缓存地址。本章完成这段连接，并继续追踪模型里的
`Attention.forward()` 如何进入当前 revision 实际选择的 backend。

先澄清一个常见误解：**PagedAttention 不是当前 vLLM 里唯一的某个 Python 类或某个固定
CUDA kernel。**它首先是一套“逻辑序列连续、物理 KV 分页”的寻址与执行契约。FlashAttention、
FlashInfer、Triton 和平台专用实现都消费分页 KV；仓库中的 `vllm/v1/attention/ops/paged_attn.py`
只是特定路径使用的薄 helper，并不是所有 GPU 路径的统一入口。

本章绑定源码 revision `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`（vLLM `main`，2026-12-25 核对），
继续使用三种证据标签：

- **源码事实**：能在固定 revision 的实现或测试中直接定位。
- **设计含义**：由多个源码事实共同推出的系统解释。
- **教学模型**：随书的纯 Python 实现，只验证契约和数值，不模拟 GPU 性能。

## 阅读目标

读完本章后，你应该能够：

1. 区分逻辑 token block、Scheduler block 元数据、allocation block、kernel block、block table
   和 CUDA thread block。
2. 手算 `position -> block_table -> physical slot`。
3. 解释为什么读历史 KV 使用 block table，而写本轮 KV 使用 slot mapping。
4. 用 `query_start_loc` 和 `seq_lens` 还原 ragged batch 中每个请求的 query 与历史上下文。
5. 追踪 SchedulerOutput 如何进入 Model Runner，再经 `CommonAttentionMetadata` 成为
   backend-specific metadata。
6. 解释 `AttentionBackend`、`AttentionMetadataBuilder`、`AttentionMetadata` 与 `AttentionImpl`
   四者的职责边界。
7. 说明自动 backend 选择为什么是“平台候选排序 + 能力过滤”，而不是按名字写死。
8. 精读当前 FlashAttention 路径中的独立 KV 写入和分页读取。
9. 识别历史 PagedAttention 文档与当前实现之间的边界。
10. 用 shape、grid、地址翻译、online softmax 和性能五层方法阅读 Triton/CUDA kernel。

## 如何阅读本章

PagedAttention 最适合借用操作系统虚拟内存的直觉：请求看到的是连续 token 位置，实际
K/V 可以散落在不同物理 block；block table 负责把逻辑位置翻译成物理位置。它不是说
attention 数学变了，而是 attention 读写历史 K/V 的寻址方式变了。

全章其实只沿着下面一条主线推进，读迷路时随时回到这里对照：

```text
逻辑位置 pos
  -> block table 查表得到物理 block b，取模得到页内偏移 off
  -> 写本轮 K/V：扁平 slot_mapping（每个新 token 一个写槽位）
  -> 读历史 K/V：kernel block table（每个请求一行物理块目录）
  -> CommonAttentionMetadata -> Backend Metadata -> Attention Kernel
```

**先用普通数组理解地址。** `//` 是整除，`%` 是余数；stride 是索引增加 1 时在存储中跨过多少元素；
gather 是按索引收集，scatter 是按索引分散写入；backend 是实现同一 attention 接口的一套具体代码，
metadata 是告诉 kernel 每个请求的边界、长度和地址的辅助数据。

**分两遍读效果最好：**

- **第一遍抓主线：** 读 6.1–6.14、6.16.1–6.16.5，并运行 6.20 的纯 Python 教学模型；
  6.5.1 的 packed layout、6.6.4–6.6.5 的滑窗与分块写入、6.7.2 的 DCP 槽位压缩、6.15 的自动选型规则、
  6.16.6 的 DCP 分支与 6.19 的 kernel 拆解都可先略过。
- **第二遍抠边界：** 补齐上面跳过的工程细节，对照 6.15 的 backend 选择规则，再做 6.24 的源码追踪与思考题。

**动手热身：** 设 block 大小 $B_{\mathrm{blk}}=4$，请求的 block table 为 `[2, 5, 3]`，
逻辑位置 $\mathrm{pos}=5$ 要写到哪里？逻辑块号 `5 // 4 = 1`，查表得物理块 `5`，页内偏移
`5 % 4 = 1`，所以展平槽位 `slot = 5 * 4 + 1 = 21`（注意这是第 21 个 token 槽，不是第 21 字节）。

## 6.1 从一个不可能的连续数组开始

假设系统允许单个请求最长达到 8192 个 token（包含 prompt 和生成结果），而这条请求实际只用了
137 个 token 就结束。在线服务无法预先知道输出长度：若请求一进来就预留 8192 个 token 的连续
KV 内存，绝大部分空间都在空转；若先分一小块、不够再扩容，又必须找更大的连续空闲区并搬移已有
KV。多请求并发到达、完成和抢占后，物理显存很快就会碎片化。

第 05 章的 block pool 解决了“按需分配、不用搬移”的问题：每个请求按固定页大小逐块领取物理
block。代价是同一个逻辑连续的序列，在物理显存里不再连续：

```mermaid
flowchart LR
    subgraph Logical["request A logical sequence"]
        L0["tokens 0-3"] --> L1["tokens 4-7"] --> L2["tokens 8-9"]
    end
    subgraph Physical["physical KV block pool"]
        P0["block 5: A 4-7"]
        P1["block 1: free"]
        P2["block 2: A 0-3"]
        P3["block 3: A 8-9"]
    end
    L0 -. "table[0] = 2" .-> P2
    L1 -. "table[1] = 5" .-> P0
    L2 -. "table[2] = 3" .-> P3
```

> **读图方法：** 左侧是请求 A 按顺序排列的逻辑 token 块，右侧是物理池中散落存放的真实 KV 块。
> 虚线上的 `table[i]` 就是 block table 的映射关系：物理块 2、5、3 并不相邻（例子也避开了第 05 章
> 保留的 null block 0），但按表顺着读，得到的仍是逻辑顺序 `0..9`。

于是 attention 面临本章核心问题：**必须保持逻辑顺序，但不要求物理连续。**

## 6.2 操作系统分页类比：哪里像，哪里不像

操作系统虚拟内存提供了最直接的第一层直觉：

| 操作系统概念 | vLLM 教学类比 |
|---|---|
| 虚拟地址 | 请求内的逻辑 token 位置 |
| 虚拟页号 | 逻辑 block index |
| 页表 | request block table |
| 物理页框 | 物理 KV block |
| 页内偏移 | token 在 block 内的 offset |

这个类比准确解释了“靠一层间接查表消除外部碎片”，但不能机械照搬。vLLM 并没有依赖硬件 MMU、
TLB 或缺页异常；所有页的归属由软件层的 Scheduler 与 KV Cache Manager 决定，GPU 上的 attention
kernel 必须显式把 block table 当成普通 tensor 读出来做地址计算：

```mermaid
flowchart LR
    VA["logical token pos"] --> VPN["logical block i = pos // B_blk"]
    VA --> OFF["offset off = pos % B_blk"]
    SCHED["software Scheduler"] -. "assigns IDs" .-> PT["request block table"]
    VPN --> PT
    PT --> PPN["physical block b"]
    PPN --> SLOT["physical KV slot"]
    OFF --> SLOT
    SLOT --> KERN["kernel explicitly loads paged KV"]
```

> **读图方法：** 从最左端的逻辑位置 `pos` 出发沿实线向右看：上路算逻辑块号并查 block table 得到物理块号
> `b`，下路取模得到块内偏移 `off`，两路汇合成最终物理槽位交给 kernel。上方虚线提醒一个关键区别：
> block table 由软件层的 Scheduler 维护，不存在硬件缺页中断，两个请求也可以显式共享同一个物理 prefix block。

**设计含义：** “像虚拟内存”只用于建立地址翻译直觉。真正读代码和排错时，必须回到 vLLM 的真实
tensor shape、stride 和 kernel 参数。

## 6.3 六种容易混淆的 block

源码和日志里到处都是 `block` 一词，但它们分布在不同层次，单位也不一样。阅读代码前先把这六种
概念拆开，后面看变量名才不会串味。

### 6.3.1 逻辑 token block

把请求的 token 序列按固定 token 数切片。例如 block size 为 4 时：

```text
logical block 0 = positions 0, 1, 2, 3
logical block 1 = positions 4, 5, 6, 7
logical block 2 = positions 8, 9, 10, 11
```

它只表达逻辑顺序，不表达物理内存位置。

### 6.3.2 Scheduler 侧物理 block 元数据

第 05 章的 `KVCacheBlock` 记录 block ID、引用计数、前缀 hash 和 free queue 链接。它属于控制面，
代表所有权和生命周期，本身不存任何 K/V 浮点数。

### 6.3.3 KV cache allocation block（manager block）

这是 KV Cache Manager 统一分配的页粒度，一个 block ID 通常同时对应同一 KV cache group 内多层
的物理页。GPU Model Runner 的 `BlockTables.block_sizes`（`vllm/v1/worker/gpu/block_table.py`）
就按这个 manager 粒度保存，追加 block ID 时不会提前展开。

### 6.3.4 kernel block

这是具体 attention kernel 读取和计算 KV 时采用的分页粒度。多数情况下与 allocation block 相同；
当某个 backend 要求更小的分页粒度时，一个较大的 allocation block 可以在 backend 边界虚拟拆成
多个 kernel block（见 6.5 节）。

### 6.3.5 block table

二维 int32 tensor，每一行对应一个请求：第 $i$ 项记录该请求逻辑 block $i$ 映射到的物理 block ID。
当前代码把持久的 manager block table 与 backend 实际读取的 kernel block table 严格分开，只有二者
粒度相同时才是同一张表。它们都是地址目录，不存 K/V 数值。

### 6.3.6 CUDA thread block

这是 CUDA 的线程执行组织单位，与 KV page 完全不是同一回事。某些 kernel 会让一个 thread block
去处理一个或多个 KV page，但名字里都带 `block` 并不意味着一对一。

```mermaid
flowchart TB
    META["KVCacheBlock metadata (control plane)"] -->|"owns ID"| AB["allocation / manager block"]
    LT["logical token block"] --> BT["block table entry"]
    AB -->|"may split at backend boundary"| KB["physical kernel KV block"]
    BT --> KB
    KB --> KV["K/V tensor storage (data plane)"]
    TB["CUDA thread block (execution unit)"] -->|"executes compute on"| KV
```

> **读图方法：** 这张图把六种容易混淆的 `block` 分成三条线：左上 `KVCacheBlock` 是控制面所有权，
> 中间链路是逻辑块经 block table 指向物理 KV 存储，左下 `CUDA thread block` 是 GPU 执行单位。
> 遇到含 `block` 的变量时，先问三个问题：单位是 token、字节还是线程？在控制面还是数据面？是 manager
> 粒度还是 kernel 粒度？

## 6.4 Block Table 的地址公式

先忽略 context parallelism 与 packed layout 里的额外 stride。对请求内逻辑位置 $\mathrm{pos}$
（从 0 起，单位 token），取与所读 block table 粒度一致的 $B_{\mathrm{blk}}$（manager 表配 manager
block size，转换后的 kernel 表配 kernel block size），普通线性页视图的寻址公式为：

$$
i = \left\lfloor \frac{\mathrm{pos}}{B_{\mathrm{blk}}} \right\rfloor
$$

$$
\mathrm{off} = \mathrm{pos} \bmod B_{\mathrm{blk}}
$$

$$
b = \mathtt{block\_table}[\mathrm{request},i]
$$

$$
\mathrm{slot} = b\,B_{\mathrm{blk}}+\mathrm{off}
$$

**白话：** 一个 token 的位置先回答两个问题：它在第几个逻辑 block，以及在这个 block 里排第几格；
再用 block table 把“逻辑第几块”换成“物理池里的第几块”，物理块的起点加上块内偏移，就是展平后的槽位号。

**其中：**

- $i$ 是逻辑 block index（本节局部字母，无单位）；
- $\mathrm{off}$ 是页内 token offset，取值 $0\ldots B_{\mathrm{blk}}-1$，单位 token；
- $b$ 是这张表对应的物理 block ID（本节局部字母，无单位）；`request` 选出表里属于该请求的那一行；
- $\mathrm{slot}$ 是把物理 block 与页内位置展平后的 token slot，单位 token（槽位），**不是字节地址**。

**怎么算出来：**

1. 把请求的 token 按每 $B_{\mathrm{blk}}$ 个一组切块：第 0 块装位置 $0\ldots B_{\mathrm{blk}}-1$，
   第 1 块装 $B_{\mathrm{blk}}\ldots 2B_{\mathrm{blk}}-1$，依此类推。因此位置 $\mathrm{pos}$ 落在第
   $\lfloor \mathrm{pos}/B_{\mathrm{blk}}\rfloor$ 块（整除）。
2. 前 $i$ 块一共装了 $iB_{\mathrm{blk}}$ 个 token，所以 $\mathrm{pos}$ 在块内排第 $\mathrm{pos}-iB_{\mathrm{blk}}$ 位，
   也就是 $\mathrm{pos}$ 除以 $B_{\mathrm{blk}}$ 的余数 $\mathrm{off}$。
3. 查 block table 第 $i$ 项得到该逻辑块所在的物理块号 $b$。
4. 物理池把所有块首尾相接、每块 $B_{\mathrm{blk}}$ 个槽，所以块 $b$ 的起点是 $bB_{\mathrm{blk}}$，
   加上块内偏移 $\mathrm{off}$ 即得 $\mathrm{slot}$。

代入 $B_{\mathrm{blk}}=4$、表 `[2, 5, 3]`、$\mathrm{pos}=9$：$i=\lfloor 9/4\rfloor=2$，$\mathrm{off}=9\bmod 4=1$，
$b=\mathtt{block\_table}[\mathrm{request},2]=3$，$\mathrm{slot}=3\times4+1=13$。单位检查：块数 $b$ 乘以每块
token 数 $B_{\mathrm{blk}}$（token/块），得到 token（槽位）；要算字节偏移还必须乘以每槽字节数并结合
tensor stride，本式不涉及字节布局。

**核对：** GPU 侧的 `_compute_slot_mappings_kernel`（`vllm/v1/worker/gpu/block_table.py`）直接按这四步计算：
`block_indices = tl.where(mapping_enabled, local_positions // kv_block_size, 0)`、
`block_offsets = local_positions % kv_block_size`、`slot_ids = block_numbers * kv_block_size + block_offsets`
（无 context parallelism 时 `local_positions` 就是 `positions`）。随书 `slot_for_position()`
（`examples/ch06_paged_addressing.py`）实现同一公式，6.4.1 的手算表由单元测试固定。

```mermaid
flowchart LR
    P["position pos"] --> D["divide and mod by B_blk"]
    D --> I["logical block i"]
    D --> O["offset off"]
    I --> T["b = table[req, i]"]
    T --> MUL["b * B_blk"]
    MUL --> ADD["plus off"]
    O --> ADD
    ADD --> SLOT["flat physical slot"]
```

> **读图方法：** 从左端的 `pos` 出发分两条线：上路整除并查表换算成物理块起点 `b * B_blk`，下路取模得到块内偏移
> `off`，最后相加得到一维槽位 `slot`。记住这一张图就掌握了全章最基础的地址翻译。

### 6.4.1 手算一个非连续例子

设 $B_{\mathrm{blk}}=4$，请求的物理块表为 `[2, 5, 3]`，把位置 `0..9` 逐一算出来：

| position $\mathrm{pos}$ | logical block $i$ | offset $\mathrm{off}$ | physical block $b$ | slot |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 2 | 8 |
| 1 | 0 | 1 | 2 | 9 |
| 2 | 0 | 2 | 2 | 10 |
| 3 | 0 | 3 | 2 | 11 |
| 4 | 1 | 0 | 5 | 20 |
| 5 | 1 | 1 | 5 | 21 |
| 6 | 1 | 2 | 5 | 22 |
| 7 | 1 | 3 | 5 | 23 |
| 8 | 2 | 0 | 3 | 12 |
| 9 | 2 | 1 | 3 | 13 |

```mermaid
flowchart LR
    Q0["logical 0..3"] -->|"table[0] = 2"| B2["physical slots 8..11"]
    Q1["logical 4..7"] -->|"table[1] = 5"| B5["physical slots 20..23"]
    Q2["logical 8..9"] -->|"table[2] = 3"| B3["physical slots 12..13"]
```

> **读图方法：** 按从上到下的逻辑段顺序读取右侧物理槽位：`8..11`、`20..23`、`12..13`。物理编号跳跃且
> 乱序，但只要按块表顺序访问，attention 看到的逻辑 K/V 依然严格对应位置 `0..9`。

随书 `examples/ch06_paged_addressing.py` 中的 `slot_for_position()` 和 `tests/test_ch06_paged_addressing.py`
固定了这组结果。

## 6.5 Allocation Block 与 Kernel Block：在 backend 边界转换

hybrid 模型或多 backend 场景里，KV Cache Manager 分配的页大小 $B_{\mathrm{mgr}}$ 可能大于某个
attention kernel 能直接消费的页大小 $B_{\mathrm{ker}}$。在当前实现中，**两套粒度在 backend 边界分开**：
`BlockTables.append_block_ids()` 只保存原始 manager block ID；持久表、gather 和 `slot_mapping`
都使用 manager 坐标；直到构造 backend metadata 时，才由 `AttentionGroup` 把读表映射成 kernel block ID。

例如 allocation page 为 32 个 token，某个 backend 的 kernel page 为 16 个 token，且物理布局是
层内连续的（layer-compact）：

```text
持久 manager table (B_mgr = 32): [3, 5]
backend kernel table (B_ker = 16): [6, 7, 10, 11]
```

设 $B_{\mathrm{mgr}}$ 是 manager（allocation）block size、$B_{\mathrm{ker}}$ 是 kernel block size
（单位均为 token/block），要求 $B_{\mathrm{mgr}}\bmod B_{\mathrm{ker}}=0$。每页拆成 $\kappa$ 份，
连续拆页时 manager block ID $i_{\mathrm{mgr}}$ 展开后的 kernel block ID 为：

$$
\kappa=\frac{B_{\mathrm{mgr}}}{B_{\mathrm{ker}}},\qquad
\mathtt{kernel\_id}=i_{\mathrm{mgr}}\,\kappa+j,\quad j=0,1,\dots,\kappa-1
$$

**白话：** 一页 manager block 被均匀切成 $\kappa$ 份 kernel block；表里每个 manager ID 因此展开成连续的
$\kappa$ 个 kernel ID。

**其中：** $\kappa$ 是一个 manager block 含有的 kernel block 数（无单位）；$i_{\mathrm{mgr}}$ 是 manager
block 的 ID；$j$ 是页内第几份（从 0 起）；$\mathtt{kernel\_id}$ 是 backend 读表里的 block ID。

**怎么算出来：** 把物理池按 kernel 粒度重新编号：第 $i_{\mathrm{mgr}}$ 个 manager block 前面有 $i_{\mathrm{mgr}}$
页，每页占 $\kappa$ 个 kernel 页，所以它的第 0 份编号是 $i_{\mathrm{mgr}}\kappa$，第 $j$ 份是
$i_{\mathrm{mgr}}\kappa+j$。代入 $B_{\mathrm{mgr}}=32$、$B_{\mathrm{ker}}=16$：$\kappa=32/16=2$，满足整除；
ID 3 展开成 `6, 7`，ID 5 展开成 `10, 11`，合起来就是 `[6, 7, 10, 11]`。

**核对：** `AttentionGroup.map_to_kernel_block_table()`（`vllm/v1/worker/utils.py`）用预先准备好的
`kernel_block_offsets = torch.arange(spec.block_size // self.kernel_block_size)`（即 $0,\dots,\kappa-1$）
加上 `block_table * (kernel_block_stride or blocks_per_kv_block)` 一次算出整张 kernel 表；
随书 `expand_manager_blocks()` 与 `tests/test_ch06_paged_addressing.py` 固定了这个例子，不能整除时抛错。

```mermaid
flowchart LR
    M["persistent manager table: [3, 5] (B_mgr=32)"] --> S["slot_mapping stays in manager coords"]
    M --> G["AttentionGroup.map_to_kernel_block_table"]
    G --> K["kernel read table: [6, 7, 10, 11] (B_ker=16)"]
    K --> B["backend metadata builder"]
```

> **读图方法：** 从左侧持久表分出两条路径：上路用于本轮写入的 `slot_mapping` 保持 manager 粒度不变，
> 下路只读表在 `AttentionGroup` 边界展开后再交给 backend builder。右边的 kernel 表存放在 `AttentionGroup`
> 自有的持久缓冲 `kernel_block_table` 中，不会回写覆盖左边的持久 manager 表。

**源码事实：** `AttentionGroup.create_metadata_builders()` 解析该 group 的 `kernel_block_size`，
并在需要拆页时为每个 ubatch（micro-batch，把单个 step 切分出的微批次，便于重叠计算与通信）分配持久输出缓冲
`kernel_block_table`（供 CUDA Graph 捕获固定地址）；`build_metadata()` 与
`build_metadata_for_cudagraph_capture()` 都先经 `_with_kernel_block_table()` 调用
`map_to_kernel_block_table()`，再进入具体 builder。GPU runner（`vllm/v1/worker/gpu/attn_utils.py`）
与 CPU runner（`vllm/v1/worker/cpu/attn_utils.py`）的 `build_attn_metadata()` 都通过这一套 `AttentionGroup`
接口完成转换。

[源码] `vllm/v1/worker/utils.py` - `AttentionGroup.create_metadata_builders`、`build_metadata`、`_with_kernel_block_table`、`map_to_kernel_block_table`

[源码] `vllm/v1/worker/gpu/attn_utils.py` - `build_attn_metadata`

[源码] `vllm/v1/worker/cpu/attn_utils.py` - `build_attn_metadata`

### 6.5.1 Packed layout 为什么不能直接套连续拆页

如果 KV cache 采用多层的 page 交错存储的 packed layout，同一层相邻两个 manager block 之间还夹着
其他层的数据。此时 `AttentionGroup.map_kv_cache_to_kernel_blocks()` 会通过 `as_strided` 按真实步距
建立 kernel view，并记录 `kernel_block_stride`。换算式变成：

$$
\mathtt{kernel\_id}=i_{\mathrm{mgr}}\cdot(\mathtt{kernel\_block\_stride}\ \mathrm{or}\ \kappa)+j
$$

**白话：** 还是“块号乘每块跨过的 kernel 编号数，再加块内第几份”，只是跨度不再等于 $\kappa$，
而是把夹在中间的其他层也算进去的 `kernel_block_stride`；步距为 0 时才退回 $\kappa$。

**其中：** $\kappa$ 表示本层一页拆成几份；`kernel_block_stride` 表示两个相邻 manager page 起点之间相隔
多少个 kernel-page 单位（与源码 `self.kernel_block_stride or blocks_per_kv_block` 一致）。

**怎么算出来：** 源码绑定 packed cache 时计算 `kernel_block_stride = kv_cache.stride(0) // page_stride`
（`vllm/v1/worker/utils.py` - `AttentionGroup.map_kv_cache_to_kernel_blocks`）：相邻 manager block 起点之距
除以单个 kernel page 的跨度。例如取教学数字 $\kappa=2$、`kernel_block_stride = 5`：ID 3 展开成
$3\times 5+0=15$、$3\times 5+1=16$，即 `[15, 16]`；下一个 ID 4 从 $4\times 5=20$ 开始，中间的 17、18、19
属于其他层，本层不会访问。

```mermaid
flowchart LR
    M["manager block ID 3 (B_mgr=32, B_ker=16, kappa=2)"] --> Q{"packed layout with inter-layer gap?"}
    Q -->|"no: kernel_block_stride = 0 (use kappa = 2)"| C["kernel_id = 3*2 + j -> [6, 7]"]
    Q -->|"yes: kernel_block_stride = 5"| P["kernel_id = 3*5 + j -> [15, 16]"]
    C --> CN["manager block 4 -> [8, 9], adjacent to 7"]
    P --> PN["manager block 4 -> [20, 21]; 17..19 belong to other layers"]
```

> **读图方法：** 先看中间菱形：决定用 $\kappa$ 还是 `kernel_block_stride` 的关键，是相邻 manager block
> 之间是否夹着其他层的页。对比右侧两条分支的终点：同一个 manager ID 3，连续布局下相邻块紧挨着，
> packed 布局下相邻块之间会跳过其他层的编号。

**核对：** `AttentionGroup.map_to_kernel_block_table()` 使用 `alpha=self.kernel_block_stride or blocks_per_kv_block`；
随书 `expand_manager_blocks([3], 32, 16, kernel_block_stride=5)` 与 `tests/test_ch06_paged_addressing.py` 固定了 `[15, 16]`。

直觉上，普通线性 `slot_mapping = block_id * block_size + offset` 假定本层的物理块首尾紧挨着排布；一旦多层交错存放、本层相邻块之间夹进了其他层的数据，按线性槽位直接写入就会串进别的层。**源码限制：** 正因如此，不是任何 packed cache 都能免费拆分。`AttentionGroup.map_kv_cache_to_kernel_blocks()` 会显式检查：
凡是依赖 manager-block `slot_mapping` 写入的普通逐 token cache（`spec.tokens_per_state <= 1 and spec.uses_slot_mapping`），
或者不满足 `kv_cache.stride(0) % page_stride == 0` 等对齐条件时，都会直接抛出 `ValueError`，提示降低
`--block-size` 或把 `VLLM_KV_CACHE_LAYOUT` 切换为层内紧凑布局（如 `LBNHC`）；只有不走 manager-block
slot mapping 的自寻址或压缩缓存（按 block table 写入）才允许构造带 `kernel_block_stride` 的 packed view。
同时 `prepare_kernel_block_sizes()` 对 block-outermost 打包的 tensor（`t.block_stride > t.layer_stride`）
也不会做 group-wide 拆分。

[源码] `vllm/v1/worker/utils.py` - `AttentionGroup.map_kv_cache_to_kernel_blocks`、`map_kv_caches_to_kernel_blocks`、`prepare_kernel_block_sizes`、`select_common_block_size`

### 6.5.2 写地址与读地址如何保持一致

在允许拆分的层内连续布局下（`kernel_block_stride == 0`），两套坐标天然指向同一个物理 token 槽位。
仍以 $B_{\mathrm{mgr}}=32$、$B_{\mathrm{ker}}=16$ 为例，取 manager block ID 3 内偏移 20：

- **写路径（manager 坐标）：** $\mathrm{slot} = 3 \times 32 + 20 = 116$；
- **读路径（kernel 坐标）：** 偏移 20 落在第 $\lfloor 20/16\rfloor = 1$ 份，kernel block ID 为
  $3 \times 2 + 1 = 7$，页内偏移 $20 \bmod 16 = 4$，槽位为 $7 \times 16 + 4 = 116$。

两者完全重合。还要记住：**拆页并没有把物理分配拆成多个独立所有权对象**——Scheduler 始终只管理
manager block；`AttentionGroup` 只在 backend 边界提供适配后的读表与 cache view。上游测试
`test_block_tables_apply_staged_writes_fuses_kv_groups` 直接断言持久表中保存的是原始 manager ID
`[10, 11]`，不会被提前展开。

[测试] `tests/v1/worker/test_gpu_block_table.py` - `test_block_tables_apply_staged_writes_fuses_kv_groups`

## 6.6 Block Table 怎样从 Scheduler 到达 GPU

Scheduler 在 CPU 上决定分配哪些 block，而 attention kernel 在 GPU 上运行。本节追踪这些 block ID
如何增量同步到设备上的持久表，并在每个 step 被整理成本轮 forward 需要的 batch 视图。

### 6.6.1 SchedulerOutput 携带增量 block ID

第 04、05 章已经看到，Scheduler 只把每个请求新分配的 block ID 放进 `SchedulerOutput`。
Model Runner 维护每个活跃请求的持久状态行，通过 `BlockTables.append_block_ids()` 把新增 ID 暂存为
待提交写入（staged write），再一次性提交到设备上的持久 block table。

```mermaid
sequenceDiagram
    participant S as Scheduler (CPU)
    participant E as EngineCore / Worker
    participant R as Model Runner
    participant T as Persistent BlockTables (GPU)
    S-->>E: SchedulerOutput (incremental block IDs)
    E->>R: execute_model(scheduler_output)
    R->>T: append_block_ids (stage row diffs on CPU)
    R->>T: apply_staged_writes (flush to GPU via Triton)
```

> **读图方法：** 从上向下看一次 step 的前半段：Scheduler 只传增量 ID，Model Runner 先在 CPU 侧用
> `StagedWriteTensor` 攒下本步所有修改，再在 `apply_staged_writes()` 时用一次 kernel 提交到 GPU 持久表，
> 避免每个请求、每个 group 零散地发起多次小拷贝。

### 6.6.2 暂存提交、UVA 缓冲与按本轮顺序 gather

把暂存修改刷到 GPU 持久表时，`BlockTables.apply_staged_writes()`（`vllm/v1/worker/gpu/block_table.py`）
按 KV cache group 数量走两条路径：

- **单 group：** 直接调用 `StagedWriteTensor.apply_write()`；
- **多 group：** 调用 `FusedStagedWriter.apply()`，把所有 group 的写入合并成一次 `_apply_write_kernel`
  launch，减少逐组调度的开销。

这两条路径在传输机制上保持一致（`vllm/v1/worker/gpu/buffer_utils.py`）：写入元数据（行号 `indices`、
起始列 `starts`、累计长度 `cu_lens`，多组时再加 `group_ids`）经 `UvaBufferPool.copy_to_uva()` 写入轮转
缓冲，而所有待写入的 block ID 内容经 `UvaBufferPool.copy_chunks_to_uva()` 拼接进轮转缓冲，随后 Triton
kernel 直接读取这些缓冲并写进目标 GPU block table。

这里有一个容易踩坑的命名细节：**看到 `.uva()` 不要想当然认为一定是零拷贝。** `UvaBufferPool` 在
`is_uva_available()` 为真时使用 `UvaBuffer`（pinned host memory + 设备视图），但当平台不支持 UVA
（例如 NVIDIA Confidential Computing 等场景）时会自动回退到 `NonUvaBuffer`，它的 `uva(n)` 实际执行
显式异步 H2D 拷贝（`self._uva[:n].copy_(self.cpu[:n], non_blocking=True)`）。另外，对显式指定
`uva_instead_of_gpu=True` 且平台支持 UVA 的冷 tensor，`StagedWriteTensor.gpu` 本身也可以驻留在
`UvaBuffer` 中以节省显存。

[源码] `vllm/v1/worker/gpu/buffer_utils.py` - `UvaBuffer`、`NonUvaBuffer`、`UvaBufferPool`、`StagedWriteTensor.apply_write`、`FusedStagedWriter.apply`

持久表更新完毕后，还不能直接交给模型 forward：持久表按 request 的固定状态槽位（`req_state_idx`）
存放，而本轮 batch 的请求顺序可能重新排列，也可能带有 CUDA Graph padding 行。因此 Model Runner 调用
`BlockTables.gather_block_tables()`，按 `idx_mapping` 把本轮需要的行收集到持久输出缓冲
`input_block_tables`，把 padding 行与上一批遗留的脏行清零（见 6.6.3），并在滑窗 group 上把窗口之外
的表项替换为 null block（见 6.6.4）：

```mermaid
flowchart LR
    S0["state row 0: req C"]
    S1["state row 1: req A"]
    S2["state row 2: req B"]
    MAP["idx_mapping = [2, 0]"]
    B0["batch row 0: req B"]
    B1["batch row 1: req C"]
    PAD["padded row 2: zeros"]
    S2 --> MAP --> B0
    S0 --> MAP --> B1
    MAP --> PAD
```

> **读图方法：** 左侧是按状态槽位固定存放的持久表，右侧是按本轮 batch 顺序收集出的 `input_block_tables`。
> `idx_mapping = [2, 0]` 表示本轮第 0 行取状态槽 2（req B）、第 1 行取状态槽 0（req C），多出的
> padding 行全部置 0。

[源码] `vllm/v1/worker/gpu/block_table.py` - `BlockTables.apply_staged_writes`、`gather_block_tables`

**CPU runner 的同构实现：** `vllm/v1/worker/cpu/block_table.py` 中的 `CPUBlockTables` 提供相同语义的
`gather_block_tables()`、`get_dummy_block_tables()` 和 `compute_slot_mappings()`，底层改调 C++ 算子
`ops.gather_block_table_cpu` 与 `ops.compute_slot_mapping_cpu`（不经 Triton，也不含 context parallelism
分支）；旧行清零（`_num_dirty_rows`）和滑窗 null block 的规则与 GPU 版完全一致。

[源码] `vllm/v1/worker/cpu/block_table.py` - `CPUBlockTables.gather_block_tables`、`get_dummy_block_tables`、`compute_slot_mappings`

### 6.6.3 为什么 dummy 行和共享缓冲的旧行必须清零

CUDA Graph replay 要求每次执行都读取同一批固定内存地址的持久 tensor，因此 dummy run 不能临时新建
`block_table`。`BlockTables.get_dummy_block_tables()` 直接原地清零持久 `input_block_tables`，让
dummy 行全部指向保留的 null block（ID 0）；`get_dummy_slot_mappings()` 则把整张 `slot_mappings`
填成 `PAD_SLOT_ID = -1`。

```mermaid
flowchart TD
    OLD["shared persistent buffer holds previous larger batch"] --> RISK["stale block ID may now belong to another request"]
    ZERO["zero padded / dummy / dirty rows up to max(rows, _num_dirty_rows)"] --> NULL["state reads/writes safely hit null block 0"]
    PAD["fill dummy / invalid slots with PAD_SLOT_ID = -1"] --> SKIP["KV token writes are skipped"]
    RISK -. "prevented by both" .-> ZERO
    RISK -. "prevented by both" .-> PAD
```

> **读图方法：** 顶部的风险来自“共享持久缓冲跨 step 复用”。两条实线分支展示了互补的双重保护：
> 左路清零 block table 行（含 `_num_dirty_rows` 覆盖的旧行），右路把无效 token 的 slot 设为 `-1`；
> 不能只靠其中一条代替另一条。

**源码事实：**

- **保护一（脏行清零）：** `BlockTables` 维护 `_num_dirty_rows`。假如上一步有 8 个请求、本步或 dummy
  run 只有 3 个，共享缓冲第 3～7 行仍留着上一轮的旧 block ID（对应物理块可能已释放并分给别的请求）。
  `get_dummy_block_tables()` 和使用默认共享缓冲的 `gather_block_tables()` 都会把清零范围扩大到
  `max(num_rows, _num_dirty_rows)`，再把 `_num_dirty_rows` 更新为本步有效请求数（调用方传入外部 `out`
  缓冲时则不修改共享行）。脏行清零内联在这两处，不再另设独立的整表清零入口。
- **保护二（无效请求屏蔽）：** `_compute_slot_mappings_kernel` 会检查 `is_real_req = req_state_idx >= 0`：
  当 `idx_mapping == -1`（dummy 或 CUDA Graph padding 请求）时，kernel 绝不读取负数行，直接输出
  `PAD_SLOT_ID`。

上游测试 `test_get_dummy_block_tables_returns_zeroed_rows`、`test_shared_block_tables_clear_rows_from_larger_batch`、
`test_external_block_table_output_preserves_shared_rows`
分别固定了地址稳定性和脏行清零契约。

[源码] `vllm/v1/worker/gpu/block_table.py` - `BlockTables.get_dummy_block_tables`、`gather_block_tables`、`_compute_slot_mappings_kernel`

### 6.6.4 滑窗组：窗口之外的表项在 gather 时换成 null block

滑动窗口注意力只看最近一段历史，窗口之外的物理 block 随时可能被滑窗管理器释放并重新分配。然而 GPU
attention kernel 通常按固定大小的 KV tile 加载数据，一个跨过窗口左边界的 tile 会顺手把窗口外的块也
读进寄存器；虽然 mask 会在打分后屏蔽它们，但如果那块被复用的内存里恰好出现 NaN，NaN 乘以 0 仍是
NaN，会污染输出。

为此，`gather_block_tables()` 在主 forward 路径会接收 `num_computed_tokens`（GPU 侧来自
`self.req_states.num_computed_tokens.gpu`），把滑窗组里**整块都在窗口左沿之外**的表项替换成 null block
（ID 0），确保 kernel 跨边界加载时只读合法内存。没有滑窗组或 `cp_size > 1` 时 `sliding_window_reach` 置 0；
调用方未传 `num_computed_tokens` 时则将 `MASK_SLIDING_WINDOW` 置 `False` 跳过这一步。

每行开头要置为 null block 的表项个数为：

$$
n_{\mathrm{null}}=\left\lfloor \frac{\max(\mathrm{pos}_0-N_{\mathrm{ret}},\,0)}{B_{\mathrm{blk}}} \right\rfloor
$$

**白话：** 先算出本步第一个 query 能看到的最早保留位置 $\mathrm{pos}_0 - N_{\mathrm{ret}}$，再数这个位置
之前有多少个**完整**的 block；整块在它之前的都可以安全换成 0，而跨在边界上的那一块必须保留。

**其中：**

- $\mathrm{pos}_0$：该请求本步第一个被调度 token 的位置，即 `num_computed_tokens`，单位 token；
- $N_{\mathrm{ret}}$：该 KV cache group 的 `KVCacheGroup.sliding_window_reach`（`vllm/v1/kv_cache_interface.py`），
  由 `SlidingWindowManager.sliding_window_reach()`（`vllm/v1/core/single_type_kv_cache_manager.py`）计算为
  `sliding_window - 1 + extra_retained_tokens`（单位 token；减 1 是因为窗口包含 query 自身，
  `extra_retained_tokens` 为多模块投机解码等场景预留额外保留长度）；
- $B_{\mathrm{blk}}$：该 group 的 manager block size，单位 token/block；
- $n_{\mathrm{null}}$：从该行开头数起要换成 null block 的表项个数，即逻辑块下标 $i < n_{\mathrm{null}}$ 的表项（无单位）。

**怎么算出来：**

1. 位置 $\mathrm{pos}$ 的 query 能看到 $\mathrm{pos} - (\mathtt{sliding\_window} - 1)\ldots\mathrm{pos}$ 共
   `sliding_window` 个 token。本步最早的 query 在 $\mathrm{pos}_0$，计入 `extra_retained_tokens` 后，
   最早需保留的位置是 $\mathrm{pos}_0 - N_{\mathrm{ret}}$；本步后续 query 位置更大，窗口只会右移。
2. 若 $\mathrm{pos}_0 - N_{\mathrm{ret}} \le 0$，窗口还未离开序列开头，没有可屏蔽的块，故取 $\max(\cdot, 0)=0$，
   $n_{\mathrm{null}}=0$。
3. 逻辑块 $i$ 覆盖 $[iB_{\mathrm{blk}},\ (i+1)B_{\mathrm{blk}}-1]$。它整块在保留起点之前，当且仅当
   $(i+1)B_{\mathrm{blk}} \le \mathrm{pos}_0 - N_{\mathrm{ret}}$，满足条件的 $i=0,1,\dots$ 恰好有
   $\lfloor(\mathrm{pos}_0 - N_{\mathrm{ret}})/B_{\mathrm{blk}}\rfloor$ 个。
4. 跨在边界上的那一块不满足上述不等式，因此原样保留。

**手算例子：** 设 $B_{\mathrm{blk}}=4$、`sliding_window=8`（无额外保留，故 $N_{\mathrm{ret}}=7$），某请求持久表行
为 `[11, 4, 9, 6, 2, 8, 3, 5]`：

- $\mathrm{pos}_0 = 30$：保留起点 $30-7=23$，$n_{\mathrm{null}}=\lfloor 23/4\rfloor=5$，逻辑块 0～4（token 0～19）
  置 0，块 5（token 20～23）含 token 23 故保留，forward 行变成 `[0, 0, 0, 0, 0, 8, 3, 5]`；
- $\mathrm{pos}_0 = 31$：保留起点 $31-7=24$，$n_{\mathrm{null}}=\lfloor 24/4\rfloor=6$，块 5 也完全落出窗口，
  forward 行变成 `[0, 0, 0, 0, 0, 0, 3, 5]`；
- $\mathrm{pos}_0 = 5$：$5-7=-2 < 0$，$n_{\mathrm{null}}=0$，整行原样复制。

**核对：** GPU 侧 `_gather_block_tables_kernel` 的 `MASK_SLIDING_WINDOW` 分支执行
`tl.where(reach > 0, tl.maximum(first_pos - reach, 0) // block_size, 0)`，读源表时用
`mask=(offset >= num_null) & (offset < num_blocks), other=0`，只改本步 forward 表而不改持久表；
CPU 侧 `CPUBlockTables.gather_block_tables()` 用 `num_computed_tokens[idx_mapping].sub(reach).clamp_min_(0).div(block_size, rounding_mode="floor")`
算出同一个数。上游测试 `test_gather_block_tables_nulls_blocks_below_sliding_window` 固定了该行为。

```mermaid
flowchart TD
    ROW["persistent block table row"] --> CALC["n_null = floor(max(pos_0 - N_ret, 0) / B_blk)"]
    OFF["disabled when N_ret = 0, cp_size > 1, or num_computed_tokens is None"] -.-> COPY
    CALC --> SPLIT{"logical block index i < n_null ?"}
    SPLIT -->|"yes: wholly below window"| NULL["write null block (ID 0)"]
    SPLIT -->|"no: inside or straddling window"| COPY["copy real block ID"]
    NULL --> OUT["forward block table row"]
    COPY --> OUT
```

> **读图方法：** 从上向下追踪单条请求的 block table 行：先算需要置零的前缀块数 `n_null`，再对每个逻辑块
> 下标 `i` 二选一。虚线表示屏蔽开关关闭时跳过置零，直接整行复制。

[源码] `vllm/v1/worker/gpu/block_table.py` - `BlockTables.gather_block_tables`、`_gather_block_tables_kernel`

[源码] `vllm/v1/kv_cache_interface.py` - `KVCacheGroup.sliding_window_reach`

[源码] `vllm/v1/core/single_type_kv_cache_manager.py` - `SlidingWindowManager.sliding_window_reach`

### 6.6.5 长 prompt 的 staged write：一行按 1024 个元素分块并行

当一个新请求的 prompt 非常长时，单条 staged write 可能一次追加上千个 block ID。为了避免一个 Triton
program 串行循环搬运整行，`_apply_write_kernel` 使用二维 grid `(num_writes, n_chunk)`：第 0 维对应
写入条数，第 1 维把每条写入按 `_WRITE_BLOCK_SIZE = 1024` 个元素切块并行复制：

$$
n_{\mathrm{chunk}}=\max\left(\left\lceil \frac{E_{\mathrm{max}}}{1024} \right\rceil,\ 1\right)
$$

**白话：** 每个 program 最多搬 1024 个 int32 元素；按本批里最长那条写入决定要切几块，让所有写入共用
同一个二维 grid，短的写入超出自身长度的块会被 mask 跳过。

**其中：** $E_{\mathrm{max}}$ 是本批 staged write 中最长一条的元素数（单 group 取 `_staged_write_max_len`，
多 group 在 `FusedStagedWriter.apply()` 中取各 tensor 最大值，单位 int32 元素）；$1024$ 为
`_WRITE_BLOCK_SIZE`；$n_{\mathrm{chunk}}$ 是 grid 第 1 维大小（块数），由 `_num_write_chunks()` 计算。

**怎么算出来：** 覆盖 $E_{\mathrm{max}}$ 个元素至少需要 $\lceil E_{\mathrm{max}}/1024\rceil$ 个 program；
当 $E_{\mathrm{max}}=0$ 时外层 $\max(\cdot, 1)$ 保证 grid 维度至少为 1。例如本批 3 条写入长度分别为
5、3000、64，则 $E_{\mathrm{max}}=3000$，$n_{\mathrm{chunk}}=\lceil 3000/1024\rceil=3$，grid 为 `(3, 3)`
共 9 个 program；长度 5 的写入仅第 0 块实际读写，其余块因 `block < content_len` 为假而空过。

**核对：** `_num_write_chunks()`（`vllm/v1/worker/gpu/buffer_utils.py`）返回
`max(triton.cdiv(max_len, _WRITE_BLOCK_SIZE), 1)`；`StagedWriteTensor.apply_write()` 与
`FusedStagedWriter.apply()` 都以 `(num_writes, _num_write_chunks(max_len))` 启动 `_apply_write_kernel`。
上游测试 `test_block_tables_fused_write_spans_multiple_chunks` 固定了跨多块写入的正确性。

```mermaid
flowchart LR
    W["staged writes (row, start, contents, cu_lens)"] --> MAXL["E_max = max length in batch"]
    MAXL --> GRID["2D grid = (num_writes, n_chunk)"]
    GRID --> P0["program (w, 0): elements [0, 1024)"]
    GRID --> P1["program (w, 1): elements [1024, 2048)"]
    GRID --> PK["program (w, c): elements [1024c, 1024(c+1))"]
    P0 --> DST["persistent block table row_w from start_w"]
    P1 --> DST
    PK --> DST
```

> **读图方法：** 从左到右看二维并行的切分方式：左侧收集全部写入并找出最长条 `E_max`，中间决定 grid 的两维
> 大小，右侧每个 program 只负责一条写入中的一段 1024 元素并写回目标持久表。

[源码] `vllm/v1/worker/gpu/buffer_utils.py` - `StagedWriteTensor.apply_write`、`FusedStagedWriter.apply`、`_num_write_chunks`、`_apply_write_kernel`

## 6.7 Slot Mapping：本轮 K/V 写到哪里

Block table 回答的是“请求的逻辑历史在哪里”。但本轮模型新算出的 K/V 是把所有请求的新 token 拼成
一条展平张量：

```text
flat key tensor:
[A-pos4, A-pos5, B-pos9, C-pos2, C-pos3, C-pos4]
```

要把每一行新 K/V 分散写进各自请求的物理页，就需要一个同长度的一维数组 `slot_mapping`。在普通非 CP
情况下，它对每个 scheduled position 使用 6.4 节同一个地址公式（按该 group 的 manager block size）。

**一个直觉区别：投递快件 vs 按目录查书。**

- **写本轮新 K/V（`slot_mapping`）：** 像给本轮每个新 token 贴上一张投递地址单。注意展平的是 token 维，
  每一行 K/V 仍带 head 与 head_dim 维度；KV update 按 `slot_mapping[i]` 把第 $i$ 行 scatter 到物理槽。
  另外，GPU 侧 `make_slot_mappings()`（`vllm/v1/worker/gpu/block_table.py`）会把每组行步距向上对齐到
  16 个 int64（128 字节），以满足部分底层 kernel 的基址对齐要求。
- **读历史 K/V（`block_table`）：** 像按目录查书。整个 batch 的 block table 是二维的，每个请求占一行；
  attention kernel 按行逐 tile 读取历史 K/V，不需要先把分散的物理块拷成连续数组。

```mermaid
flowchart TB
    POS["scheduled positions"] --> FORMULA["6.4 formula with manager block_table"]
    FORMULA --> SM["slot_mapping (1D per new token)"]
    NEWKV["flat new K/V rows"] --> SCATTER["reshape_and_cache scatter write"]
    SM --> SCATTER
    SCATTER --> CACHE["paged KV cache"]
    BT["kernel block_table (2D per request)"] --> READ["attention paged read"]
    CACHE --> READ
```

> **读图方法：** 把这张图分成上下两半读：上半部分是“写路径”（本轮新算出的 K/V 经 `slot_mapping` 写入分页
> cache），下半部分是“读路径”（attention kernel 经 `block_table` 按逻辑顺序读取包含历史与新写入的 KV）。
> 两套地址服务于读写两种不同访问模式。

[源码] `vllm/v1/worker/gpu/block_table.py` - `make_slot_mappings`、`BlockTables.compute_slot_mappings`

[源码] `vllm/v1/attention/backends/flash_attn.py` - `FlashAttentionImpl.do_kv_cache_update`、`forward`

### 6.7.1 `PAD_SLOT_ID` 不是物理 block 0

`PAD_SLOT_ID = -1` 表示“跳过这个 token 的缓存写入”，常见于 CUDA Graph padding 或 context parallelism
中不属于当前 rank 的位置。物理 block 0 则是第 05 章保留的合法 null block ID，二者含义完全不同：

| 值 | 层次 | 含义 |
|---|---|---|
| `slot = -1` | token 写入（`slot_mapping`） | 跳过这次 KV 写入，无副作用 |
| `block_id = 0` | 块目录（`block_table`） | 指向保留 null block 的合法地址 |

对于不使用逐 token KV 槽位的状态层（例如 Mamba/GDN），`BlockTables` 通过 `slot_mapping_enabled`
整体关闭该组的 slot mapping，让 kernel 直接返回全 `-1`，同时保留 block table 用来索引状态块。

### 6.7.2 Context Parallelism 会先改成 local position

启用 Decode Context Parallelism（DCP，`cp_size > 1`）时，并不是所有 KV cache group 都做分片：
`BlockTables` 把每组的 `dcp_sharded` 标志传给 `_compute_slot_mappings_kernel`。复制型 group
（`dcp_sharded=False`）保留原始 `positions`，所有 rank 都视为本地；只有分片型 group（`dcp_sharded=True`）
会先根据 virtual block、`cp_interleave` 和 `cp_rank` 判断该位置是否归本 rank 所有——归本 rank 就压缩成
`local_positions` 再套 6.4 节公式，否则直接填 `PAD_SLOT_ID = -1`。

```mermaid
flowchart TD
    GP["global logical position"] --> SH{"dcp_sharded for this group?"}
    SH -->|"no: replicated group"| MAP["6.4 block table address formula"]
    SH -->|"yes"| LOCAL{"owned by this CP rank?"}
    LOCAL -->|"no"| PAD["PAD_SLOT_ID = -1"]
    LOCAL -->|"yes"| LP["compress to local_positions"] --> MAP
```

> **读图方法：** 从全局逻辑位置进入，先看该 KV cache group 是否开启分片：未分片直接走普通公式；分片组
> 再判断归属，只有本 rank 负责的 token 才换算成局部位置并落槽，其余全部跳过写入。

DCP 的跨卡通信和局部序列布局留在第 09 章展开；这里只需记住：**普通地址公式仍是核心，DCP 只是在进入
公式前多做了一步坐标过滤与压缩。**

## 6.8 Ragged Batch：两个边界数组胜过 padding 矩阵

Continuous Batching 允许同一轮里的请求拥有完全不同的 query 长度：

```text
A: 本轮新算 3 个 token
B: 本轮新算 1 个 token
C: 本轮新算 2 个 token
```

如果把它们 pad 成二维矩阵 `[3, 3]`，会浪费 3 个空槽。vLLM 直接把所有请求的本轮 token 展平为一条
长度为 6 的一维序列，只用一个长度为 `num_reqs + 1` 的累计起点数组 `query_start_loc` 标记边界：

```text
query_start_loc = [0, 3, 4, 6]
```

于是请求 $r$ 的 query 区间和 query 长度分别是：

$$
[\mathrm{qsl}_r,\ \mathrm{qsl}_{r+1}),\qquad N_{q,r} = \mathrm{qsl}_{r+1} - \mathrm{qsl}_r
$$

**白话：** `query_start_loc` 记录每个请求在展平 batch 里从第几行开始；请求 $r$ 占用的区间就是从自己起点
到下一个请求起点（左闭右开），两起点相减就是它的 query 长度。

**其中：** $\mathrm{qsl}_r$ 是 `query_start_loc[r]`（行号，从 0 起，单位 token）；$N_{q,r}$ 是请求 $r$ 本步的
query token 数（单位 token）。

**怎么算出来：** 设 $\mathrm{qsl}_0=0$，每个请求紧接在前一个后面，故 $\mathrm{qsl}_{r+1}=\mathrm{qsl}_r+N_{q,r}$，
即对各请求 query 长度求前缀和。代入 $(3, 1, 2)$ 得 $\mathrm{qsl}=[0, 3, 4, 6]$：A 占 `[0, 3)`（第 0、1、2 行），
B 占 `[3, 4)`（第 3 行），C 占 `[4, 6)`（第 4、5 行），末项 `6` 正好等于本步有效 token 总数。

**核对：** GPU Model Runner 的 `prepare_inputs()`（`vllm/v1/worker/gpu/model_runner.py`）先置
`query_start_loc_np[0] = 0`，用 `np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])`
求前缀和，并把后面的 padding 位置填成 `num_tokens` 以保持非递减；随书 `build_query_start_loc()` 做同一件事。

有了 `query_start_loc`，再配上 `seq_lens[r]`（本轮执行后请求可见的总序列长度 $S_r$），就能随时还原
该请求本轮之前已经算好的历史上下文长度：

$$
N_{\mathrm{ctx},r} = S_r - N_{q,r}
$$

**白话：** 本步可见的总长度减去本步新算的 query 长度，剩下的就是之前已经算过、只须从 KV cache 里读出的历史。

**其中：** $S_r$ 是 `seq_lens[r]`（本步可见总长度，单位 token）；$N_{q,r}$ 是本步 query token 数；
$N_{\mathrm{ctx},r}$ 是已有历史上下文长度 `num_computed_tokens`（单位 token）。

**怎么算出来：** 请求本步可见的 token 由历史 $N_{\mathrm{ctx},r}$ 与本步新算 $N_{q,r}$ 拼接而成，即
$S_r = N_{\mathrm{ctx},r} + N_{q,r}$，移项即得上式。以三个请求为例：

| request | query interval | query len $N_{q,r}$ | seq len $S_r$ | prior context $N_{\mathrm{ctx},r}$ |
|---|---|---:|---:|---:|
| A | `[0, 3)` | 3 | 11 | 8 |
| B | `[3, 4)` | 1 | 25 | 24 |
| C | `[4, 6)` | 2 | 6 | 4 |

**核对：** GPU 侧 `_prepare_pos_seq_lens_kernel`（`vllm/v1/worker/gpu/input_batch.py`）用
`query_len = end - start` 与 `seq_len = num_computed_tokens + query_len` 写入 `seq_lens`，并从
`num_computed_tokens` 起递增生成本步 `positions`；反向的设备端计算在
`CommonAttentionMetadata.compute_num_computed_tokens()`（`vllm/v1/attention/backend.py`）中执行
`seq_lens - (query_start_loc[1:] - query_start_loc[:-1])` 并缓存到 `_num_computed_tokens_cache`。

```mermaid
flowchart LR
    QSL["query_start_loc = [0, 3, 4, 6]"] --> FLAT["flat Q rows: A(0..2) | B(3) | C(4..5)"]
    QSL --> QL["query_lens = [3, 1, 2]"]
    CTX["prior context = [8, 24, 4]"] --> ADD["seq_lens = context + query_lens"]
    QL --> ADD
    ADD --> SL["seq_lens = [11, 25, 6]"]
```

> **读图方法：** `query_start_loc` 同时做两件事：切分左侧展平后的 query 行，以及相邻作差得出每个请求的
> `query_lens`。再与历史上下文长度相加，就得到 kernel 读取历史与新 KV 所需的 `seq_lens`。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.prepare_inputs`

[源码] `vllm/v1/worker/gpu/input_batch.py` - `_prepare_pos_seq_lens_kernel`

[源码] `vllm/v1/attention/backend.py` - `CommonAttentionMetadata.compute_num_computed_tokens`

## 6.9 Prefill、Decode 与 Mixed Batch

“prefill kernel”和“decode kernel”是很有用的性能直觉，但 vLLM 的统一接口面向的是更一般的 ragged
attention：metadata 只如实描述每个请求的 `query_len` 和 `seq_len`，具体 backend 再据此选择内部算法。

### 6.9.1 Prefill 与 Decode 的工作负载差异

尽管统一接口用同一套 ragged metadata 描述两类请求，它们在计算形态和访存特征上仍有明显差别：

- **Prefill：** 首次处理长 prompt（或 chunked prefill 片段）时，单个请求的 query 长度通常大于 1；
  这批新算出的 K/V 既要写进 KV cache，也要在同一轮参与因果 attention。
- **Decode：** 普通自回归生成时，每个请求本轮只有 1 个 query，却要扫描不断增长的历史 KV 缓存。
  这往往偏向显存带宽敏感（memory-bandwidth-sensitive），但不能脱离具体 head 布局、量化、batch size、
  split-K 和 CUDA Graph 直接下性能结论。

### 6.9.2 Mixed batch：同轮混跑多种长度

在 Continuous Batching 下，一个 128-token 的 prompt chunk、多个单 token decode 请求和一个短扩展请求
（例如投机解码验证）可以打包进同一条展平 tensor：

```mermaid
flowchart TB
    A["req A: prefill (query_len = 128)"] --> FLAT["one flat query tensor"]
    B["req B: decode (query_len = 1)"] --> FLAT
    C["req C: decode (query_len = 1)"] --> FLAT
    D["req D: spec/extend (query_len = 4)"] --> FLAT
    FLAT --> META["ragged metadata (query_start_loc, seq_lens)"]
    META --> BACKEND["backend dispatches supported kernel(s)"]
```

> **读图方法：** 四条不同阶段、不同长度的请求先在顶部拼成一条连续的扁平 query，再配上 ragged metadata
> 保留各自边界，最后由具体 backend 决定是用统一 kernel 还是内部分流执行。

需要警惕一个误区：一个 backend 分别支持 prefill 和 decode，并不自动意味着它支持任意 mixed batch、
投机解码或 FULL CUDA Graph。正因如此，系统才需要下一节的统一元数据与能力校验机制。

## 6.10 `CommonAttentionMetadata`：跨后端的最小公共语言

不同 attention backend 需要的参数五花八门，但它们都要从 Model Runner 拿到同一套基础事实。
`CommonAttentionMetadata`（`vllm/v1/attention/backend.py`）就是这层跨后端公共语言，核心字段分四组：

| 类别 | 字段 | 用途 |
|---|---|---|
| ragged query | `query_start_loc`、`query_start_loc_cpu` | 请求在展平 query 中的边界（设备与主机副本） |
| sequence | `seq_lens`、`max_query_len`、`max_seq_len` | 每请求可见长度与批次上界 |
| paged KV | `block_table_tensor`、`slot_mapping` | 当前 group 的读表与写地址（进入 builder 前可转成 kernel 表） |
| batch control | `num_reqs`、`num_actual_tokens`、`causal` | metadata 覆盖规模（可能含 padding）与掩码语义 |

其余可选字段支撑专门特性，例如 encoder/cross attention（`encoder_seq_lens`）、DCP（`dcp_local_seq_lens`）、
位置与预填充判断（`positions`、`is_prefilling`、`seq_lens_cpu_upper_bound`）、R-SWA（Reference Sliding Window Attention，
保留前缀参考区加上最近滑动窗口的注意力，`rswa_prefix_lens`）、Mamba 预填充 checkpoint（`mamba_prefill_checkpoints`），
以及多模态 PrefixLM（前缀部分允许双向互看、其余部分保持因果掩码的注意力模式）双向范围（`mm_req_doc_ranges`）。
其中 `mm_req_doc_ranges` 由公共函数 `compute_mm_prefix_ranges()`（`vllm/v1/attention/backends/utils.py`）
生成：GPU 侧在 `DefaultModelState.add_request()`（`vllm/v1/worker/gpu/model_states/default.py`）中按请求预先
计算并缓存，在 `prepare_attn()` 中按批次查表组装；CPU 侧则在 `DefaultModelState.prepare_attn()`
（`vllm/v1/worker/cpu/model_states/default.py`）中直接计算。

**一个极易误读的字段：`num_actual_tokens`。** 不要望文生义把它当成“去掉 padding 的真实 token 数”
（源码在该字段旁也专门留了重命名 TODO，提示它可能包含 padding）。它的取值由调用方决定：

- 主要构造入口是 GPU 与 CPU 两份同构的 `build_attn_metadata()`（`vllm/v1/worker/gpu/attn_utils.py` 与
  `vllm/v1/worker/cpu/attn_utils.py`），二者把传入的 `num_tokens` 原样写入 `num_actual_tokens`；
- GPU 的 `DefaultModelState.prepare_attn()` 在 `CUDAGraphMode.FULL` 时传入 padded 后的
  `num_reqs_after_padding` 与 `num_tokens_after_padding`，而在 piecewise/eager 模式下传入未 padding 的
  `num_reqs` 与 `num_tokens`；CPU 没有 CUDA Graph padding，直接传未 padding 值；
- 除 `build_attn_metadata()` 外，encoder-only 模型状态（`gpu/model_states/encoder_only.py`、
  `cpu/model_states/encoder_only.py`）直接构造 `CommonAttentionMetadata`，还有若干派生辅助函数
  （`CommonAttentionMetadata.unpadded()`、`build_doc_range_segments()`、`make_local_attention_virtual_batches()`、
  `make_kv_sharing_fast_prefill_common_attn_metadata()`）。

因此 `num_actual_tokens` 表示**这份 metadata 覆盖的执行规模**（FULL graph 下含 padding），统计有效调度
工作量时应看 Scheduler 的 `total_num_scheduled_tokens`，真实请求边界要结合 `query_start_loc`、
`seq_lens` 和 `PAD_SLOT_ID` 一起判断。

[源码] `vllm/v1/attention/backend.py` - `CommonAttentionMetadata`

[源码] `vllm/v1/worker/gpu/attn_utils.py` - `build_attn_metadata`

[源码] `vllm/v1/worker/cpu/attn_utils.py` - `build_attn_metadata`

[源码] `vllm/v1/worker/gpu/model_states/default.py` - `DefaultModelState.add_request`、`prepare_attn`

[源码] `vllm/v1/worker/cpu/model_states/default.py` - `DefaultModelState.prepare_attn`

[源码] `vllm/v1/attention/backends/utils.py` - `compute_mm_prefix_ranges`、`build_doc_range_segments`

### 6.10.1 Common 不等于最终 kernel 参数

`CommonAttentionMetadata` 只负责把 Model Runner 与具体 kernel 解耦。每个 backend 的 metadata builder
都会把它翻译成自己专用的 metadata（补充 AOT scheduler metadata——即 Ahead-of-Time 预计算的分块调度表，供 FA3 等 kernel 跳过运行期负载均衡计算——以及 DCP 局部长度、graph 持久缓冲或自定义 mask）：

```mermaid
flowchart LR
    C["CommonAttentionMetadata (shared per KV group)"] --> B1["FlashAttentionMetadataBuilder"]
    C --> B2["FlashInferMetadataBuilder"]
    C --> B3["TritonMetadataBuilder"]
    B1 --> M1["FlashAttentionMetadata"]
    B2 --> M2["FlashInferMetadata"]
    B3 --> M3["TritonAttentionMetadata"]
```

> **读图方法：** 左侧是 Model Runner 产出的统一数据结构，中间是各 backend 自己的翻译器（builder），
> 右侧是真正送进 `AttentionImpl.forward()` 的后端专用 metadata。这层隔离让 Model Runner 不必为每种
> kernel 各自拼装输入。

## 6.11 Model Runner 构造 metadata 的真实顺序

把 6.5–6.10 节连成一条线，一次 step 中准备 attention 元数据的完整调用链如下：

```mermaid
sequenceDiagram
    participant S as SchedulerOutput
    participant R as Model Runner
    participant T as BlockTables
    participant C as CommonAttentionMetadata
    participant G as AttentionGroup
    participant B as MetadataBuilder
    participant F as ForwardContext
    S->>R: request order, token counts, new block IDs
    R->>T: append_block_ids & apply_staged_writes
    R->>T: gather_block_tables(idx_mapping, num_computed_tokens)
    T-->>R: batch block tables (manager coords)
    R->>T: compute_slot_mappings(idx_mapping, query_start_loc, positions)
    T-->>R: per-token slot_mappings
    R->>C: construct CommonAttentionMetadata per KV group
    R->>G: build_metadata(common_attn_metadata)
    G->>G: map manager table -> kernel table (if needed)
    G->>B: build(...)
    B-->>R: backend-specific AttentionMetadata
    R->>F: bind metadata & slot_mapping by layer_name
```

> **读图方法：** 从上向下追踪一次 step 的数据接力：先落盘并 gather block table，再算 `slot_mapping`，
> 再装进 `CommonAttentionMetadata`，经过 `AttentionGroup`（必要时做 kernel 块表映射）交给各 backend
> builder，最后按层名挂进 `ForwardContext` 供模型各层消费。

GPU Model Runner 的 `prepare_attn()`（`vllm/v1/worker/gpu/model_runner.py`）先调用
`self.block_tables.gather_block_tables()`（传入 `idx_mapping`、`num_reqs_padded` 和
`num_computed_tokens`），再调用 `self.block_tables.compute_slot_mappings()`；CPU runner
（`vllm/v1/worker/cpu/standalone_model_runner.py`）按完全相同的顺序调用 `CPUBlockTables`。随后
`DefaultModelState.prepare_attn()` 把结果送进 `build_attn_metadata()`，核心字段映射一目了然：

```text
query_start_loc  <- 本轮 ragged batch 边界
seq_lens         <- num_computed_tokens + query_len（即 6.8 节的 S_r）
block_table      <- 当前 KV cache group gather 出的块表
slot_mapping     <- 当前 KV cache group 的逐 token 写槽位
max_query_len    <- 批次最大 query 长度
max_seq_len      <- 批次最大上下文长度（capture 时取 max_model_len）
```

在 `build_attn_metadata()` 的逐 group 循环里，如果多个 KV cache group 属于同一 `MambaSpec`、使用同一
builder 类型、builder 声明了 `supports_update_block_table=True` 且没有附带 `mamba_prefill_checkpoints`，
后续 group 会直接复用第一个 group 构造好的 metadata，只调用 `builder.update_block_table()` 替换
`block_table` 与 `slot_mapping`；注意即使 `FlashAttentionMetadataBuilder` 也声明了
`supports_update_block_table = True`，`build_attn_metadata()` 仍以 `isinstance(kv_cache_spec, MambaSpec)`
做了显式门控，因此普通 attention 等其他 spec 仍各自经 `AttentionGroup` 独立构造：

```mermaid
flowchart TD
    C["CommonAttentionMetadata for KV group i"] --> K{"MambaSpec & supports_update_block_table & no prefill checkpoints?"}
    K -->|"no"| B["AttentionGroup.build_metadata (or build_metadata_for_cudagraph_capture)"]
    K -->|"yes, first group with (spec, builder_cls)"| B
    K -->|"yes, reuse_key already cached"| U["builder.update_block_table(cached, block_table, slot_mapping)"]
    B --> CACHE["cache metadata under reuse_key if Mamba"]
    CACHE --> L["assign metadata to all layer_names in group"]
    U --> L
```

> **读图方法：** 这张图展示 `build_attn_metadata()` 每次循环的分支判断（GPU 与 CPU 两份实现复用条件一致）。
> 只有 Mamba 满足菱形全部三个条件时才会走右侧复用快速路径；普通 attention 层总是走左侧 `AttentionGroup`
> 的正常 build 路径。

若打开 `cache_config.kv_sharing_fast_prefill`，且模型末尾有一段只共享 KV、自己不再写新 KV 的层，`init_attn_backend()` 会把这些层换成 `AttentionBackend.get_fast_prefill_backend_cls()` 给出的 fast prefill backend。`GPUModelRunner` 只在未启用 PCP 时创建 `FastPrefillHelper`；`FastPrefillHelper.prepare()` 只在“本步有 prefill、不是 FULL graph、不是多 ubatch、也没有 LoRA”时武装这条路径，让 prefill 可以在生成 KV 的层之后提前结束。decode 或 CUDA Graph 捕获时这条路径不会武装；PCP 开启时也不会创建 helper，因此不会武装 fast prefill。未武装时，KV-sharing 层仍按完整 batch 跑。

**设计含义：** metadata 构造位于每轮热路径上。持久 buffer、设备端长度计算和复用快速路径都不是零碎技巧，
而是避免热路径出现隐式 CPU-GPU 同步和临时内存分配的关键设计。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.prepare_attn`

[源码] `vllm/v1/worker/gpu/attn_utils.py` - `build_attn_metadata`、`FastPrefillHelper`、`get_kv_sharing_fast_prefill_eligible_layers`

[源码] `vllm/v1/worker/cpu/standalone_model_runner.py` - `prepare_attn`

## 6.12 `Attention` 层：模型代码与 backend 的稳定边界

模型定义代码只和统一的 `Attention` 类（`vllm/model_executor/layers/attention/attention.py`）打交道，
不直接写死任何具体 kernel。这个类只负责三件事：

1. 将本轮输入的 K/V 存入 KV cache；
2. 执行 MHA、MQA 或 GQA attention；
3. 返回输出 tensor。

### 6.12.1 初始化时选择，而不是每个 token 重选

模型初始化构造 `Attention` 时，若调用方未显式注入 `attn_backend`，`Attention.__init__()` 会调用
`get_attn_backend()`，把 `head_size`、默认激活 dtype、`kv_cache_dtype`、是否带 sink、是否开启
multimodal prefix、是否使用 per-head quant scale、`attn_type` 和是否带 sliding window 传给选择器。
选择器返回一个 `AttentionBackend` 类，随后再通过 `get_impl_cls()` 创建该层的 `self.impl` 实例。

这一步只在模型加载时执行一次，不会在每个 decode token 上重跑。同时，层按 `prefix` 注册到
`compilation_config.static_forward_context`，初始 `self.kv_cache` 只是一个空 placeholder，真正的
设备缓存张量在 KV cache 初始化阶段由 `bind_kv_cache()` 绑定进来。

### 6.12.2 Forward 为什么没有 `attn_metadata` 参数

模型代码调用 `attn(query, key, value)` 时不需要把各种服务期状态一路层层透传。Model Runner 在
`execute_model` 外层建立 `ForwardContext`，统一 custom op 再通过 `get_attention_context(layer_name)`
按层名取回四样东西：本层的 `attn_metadata`、`Attention` 实例、已绑定的 `kv_cache` 和该层的 `slot_mapping`。

```mermaid
flowchart TD
    FC["ForwardContext"] --> M["attn_metadata[layer_name]"]
    FC --> L["no_compile_layers[layer_name]"]
    FC --> S["slot_mapping[layer_name]"]
    L --> K["attn_layer.kv_cache"]
    M --> OP["unified_kv_cache_update / unified_attention_with_output"]
    S --> OP
    K --> OP
```

> **读图方法：** 从顶部的 `ForwardContext` 向下看，模型层只传一个 `layer_name`，custom op 在运行时按名
> 取出四项上下文。这样做让模型定义保持干净，也让 `torch.compile` 看到稳定的 opaque op（对编译器不透明的黑盒算子，不被拆开重排）边界；但读源码时
> 不能只顺着 Python 形参找，必须连着 `ForwardContext` 一起追。

### 6.12.3 Q/K/V 形状在 custom op 外完成

`Attention.forward()` 先在 custom op 外部把输入 reshape 成三维，并预分配 `output`：

```text
Q:      [num_tokens, num_heads, head_size]
K:      [num_tokens, num_kv_heads, head_size]
V:      [num_tokens, num_kv_heads, head_size_v]
output: [num_tokens, num_heads, head_size_v]
```

如果启用了 FP8/NVFP4 查询量化且 backend 支持预量化输入，这里也会先做 `self.query_quant`。把 reshape
放在 custom op 之外，是为了让 `torch.compile` 能够吸收这些视图操作，减少非 CUDA Graph 区域的 Python
调度开销。

[源码] `vllm/model_executor/layers/attention/attention.py` - `Attention.__init__`、`Attention.forward`、`get_attention_context`

## 6.13 两类 backend：KV 写入是否包含在 forward 中

不同 backend 对“什么时候写新 K/V”有两种组织方式，由类属性
`AttentionBackend.forward_includes_kv_cache_update`（默认 `True`）区分：

- **`True`：** backend 自己的 `impl.forward()` 内部顺带完成新 K/V 写入与 attention 计算，统一层只需
  调一次 `unified_attention_with_output()`。
- **`False`：** 写和算拆成两步——统一层先调 `unified_kv_cache_update()`（内部调 `impl.do_kv_cache_update()`），
  再调 `unified_attention_with_output()`（内部调 `impl.forward()`）。

拆成两步时，`unified_kv_cache_update()` 会返回一个零元素张量 `kv_cache_dummy_dep` 并作为输入传给
`unified_attention_with_output()`。它不携带任何业务数值，纯粹是给 `torch.compile` 建立显式数据依赖，
防止编译器把“读 KV cache”重排到“写新 K/V”之前：

```mermaid
flowchart TD
    F["Attention.forward"] --> INC{"forward_includes_kv_cache_update?"}
    INC -->|"True"| A1["unified_attention_with_output (write + read inside impl)"]
    INC -->|"False (and not KV-sharing / key,value given)"| W["unified_kv_cache_update -> impl.do_kv_cache_update"]
    W -->|"returns kv_cache_dummy_dep (blocks compiler reorder)"| A2["unified_attention_with_output -> impl.forward"]
```

> **读图方法：** 从顶部的布尔开关分叉：左路一次调用搞定，右路分“先写后读”两步，中间箭头上的
> `kv_cache_dummy_dep` 就是阻止编译器把读提前到写之前的护栏。如果当前层共享前面层的 KV cache
> （`kv_sharing_target_layer_name` 非空）或者 `key`/`value` 为 `None`，右路会自动跳过重复写入。

**融合 op 绕过独立写入（bypass 契约）：** 部分模型在进入 `Attention.forward()` 之前就已经用融合算子
（例如 QK-norm + RoPE + KV insert）把新 KV 写进缓存，避免在 attention 层重复落盘。框架提供一对显式标志，
且在 NVIDIA 与 AMD 两条路径上的配合方式略有分工：

- `AttentionBackend.supports_kv_cache_update_bypass`（默认 `False`）声明 backend 的 `forward()` 是否允许
  跳过内部/独立写入运行，目前 `FlashAttentionBackend`、`FlashInferBackend` 以及未开启 shuffle KV 布局
  时的 `AiterFlashAttentionBackend` 声明为 `True`；
- `Attention.kv_cache_update_bypass`（默认 `False`）用于向需要显式开关的后端声明旁路：AMD 模型层
  （如 `vllm/models/muse_spark/amd/model.py` 与 `vllm/models/beam/amd/attention.py`）在经
  `supports_fused_kv_insert()` 等条件校验后把 `self.attn.kv_cache_update_bypass` 置为 `True`
  （供 `vllm/v1/attention/backends/rocm_aiter_fa.py` 跳过缓存写入）；而 NVIDIA 的 `muse_spark` 模型层
  （`vllm/models/muse_spark/nvidia/model.py`）在融合写入后直接以 `key=None, value=None` 调用
  `self.attn(...)`，由统一层自然跳过 `unified_kv_cache_update()`。

[源码] `vllm/model_executor/layers/attention/attention.py` - `unified_kv_cache_update`、`unified_attention_with_output`

[源码] `vllm/v1/attention/backend.py` - `AttentionBackend.forward_includes_kv_cache_update`、`supports_kv_cache_update_bypass`

## 6.14 Backend 契约：四个对象各做什么

读 vLLM 任何一个 attention backend 的源码，都会反复遇到四个类。先记住它们各自的分工，看代码就不会
把“配置阶段”和“每轮执行阶段”混成一团。

### 6.14.1 `AttentionBackend`

类级能力清单与工厂入口，不保存某个具体层的权重或批次数据：

- 给出名称、`get_impl_cls()` 和 `get_builder_cls()`；
- 声明支持的 activation dtype、KV dtype、head size（含 `supports_head_size_v(head_size, head_size_v)`：
  默认要求 `head_size_v == head_size`，而 `FlashAttentionDiffKVBackend`、`TritonAttentionDiffKVBackend`
  以及允许 `head_size_v <= head_size` 的 `RocmAiterUnifiedAttentionBackend` 等可支持不对称 K/V 维度；
  底层 `reshape_and_cache_flash` 会在 `v_head_size != head_size` 时自动分派到
  `reshape_and_cache_flash_kernel_asym`）与 kernel block size；
- 声明 sliding window、non-causal、sink、MLA、sparse、HiSparse、R-SWA、PCP/DCP 等特性支持及组合校验。

### 6.14.2 `AttentionMetadataBuilder`

绑定一个 KV cache spec、对应层名列表、配置和设备，负责把 `CommonAttentionMetadata` 翻译成该 backend
的每批 metadata，并声明运行期行为特性：

- CUDA Graph 支持等级（`AttentionCGSupport`：`ALWAYS`、`UNIFORM_BATCH`、`UNIFORM_SINGLE_TOKEN_DECODE`、`NEVER`）；
- 是否需要按 query 长度重排 batch（`reorder_batch_threshold`）；
- 是否支持 `update_block_table()` 快速复用；
- 是否支持在 draft decode CUDA Graph 内原地刷新 metadata（`supports_draft_decode_metadata_update`）；
- 构造时是否需要传入 `block_table_width`。

### 6.14.3 `AttentionMetadata`

具体 backend 某一次 forward 使用的批次控制数据。不同 backend 的字段名、CPU/GPU 副本与辅助缓冲各不相同，
不能假定所有 backend 的 metadata 长得一样。

### 6.14.4 `AttentionImpl`

每层一个实例，保存 `num_heads`、`head_size`、`scale`、`sliding_window`、`kv_cache_dtype` 等层级参数，
并实现 `forward()`（以及在 `forward_includes_kv_cache_update=False` 时实现 `do_kv_cache_update()`）。
一句话区分：`AttentionBackend` 回答“这类实现能不能跑”，`AttentionImpl` 回答“这一层怎么跑”。

```mermaid
flowchart TB
    BE["AttentionBackend (class-level capabilities & factory)"] --> BU["AttentionMetadataBuilder (per-group, per-batch translation)"]
    BE --> IM["AttentionImpl (per-layer execution)"]
    COMMON["CommonAttentionMetadata"] --> BU
    BU --> MD["AttentionMetadata (backend-specific batch data)"]
    MD --> IM
    LAYER["Attention layer params & kv_cache"] --> IM
```

> **读图方法：** 上方 `AttentionBackend` 像工厂，分别产出左路的 `AttentionMetadataBuilder`（每步把公共
> metadata 翻译成后端专用 metadata）和右路的 `AttentionImpl`（绑定每一层自己的参数和 KV cache）。
> 两条线在底部 `AttentionImpl` 汇合，完成这一层这一步的 attention 计算。

[源码] `vllm/v1/attention/backend.py` - `AttentionBackend`、`AttentionCGSupport`、`AttentionMetadataBuilder`、`AttentionMetadata`、`AttentionImplBase`、`AttentionImpl`

## 6.15 Backend 自动选择：排序后逐个证明可用

很多新手以为“在 NVIDIA GPU 上默认一定跑 FlashAttention”。其实 vLLM 的自动选择是**按硬件与配置排出
候选优先级，再逐个跑完整能力校验**。

### 6.15.1 选择配置从哪里来

`get_attn_backend()`（`vllm/v1/attention/selector.py`）先收集当前层与全局配置，组装成不可变的
`AttentionSelectorConfig`（用作缓存键）：

```text
head_size, dtype, kv_cache_dtype, user-specified block_size
use_mla, has_sink, use_sparse, use_mm_prefix, use_per_head_quant_scales
attn_type, has_sliding_window, use_non_causal, use_batch_invariant
use_kv_connector, use_pcp, use_adaptive_verification, use_dcp, use_rswa, use_hisparse
```

注意 `block_size`：只有用户显式传了 `--block-size`（`user_specified_block_size=True`）时，才会把它作为
硬约束传入 selector；默认自动模式下传 `None`，避免过早淘汰本可以自行给出 `get_preferred_block_size()`
的高优先级 backend。

### 6.15.2 Per-kind override 优先于全局 backend

hybrid 模型往往既有 full attention 层又有 sliding window 层。`AttentionConfig.backend_per_kind` 允许按
`KVCacheSpecKind` 分别指定 backend：selector 先由 `get_attn_spec_kind()` 根据 `use_mla`、
`has_sliding_window` 与 `attn_type` 推导出 cache kind，命中 `backend_per_kind` 就优先使用它，否则回退
到全局 `attention_config.backend`（为空则进入自动选择）。

### 6.15.3 显式选择是严格校验

如果用户显式指定了某个 backend（全局或 per-kind），CUDA 平台的 `CudaPlatform.get_attn_backend_cls()`
**只验证这一个候选**：无论是 `ImportError`/`OSError` 还是任何能力不兼容，都会直接抛出 `ValueError`
并列出原因，绝不静默切换成别的 backend。这样线上配置始终可预测。

### 6.15.4 自动选择是有序候选过滤

未显式指定时，`CudaPlatform.get_valid_backends()` 按 `_get_backend_priorities()` 生成当前架构和场景的
有序候选列表，逐个调用 `validate_configuration()`，收集每个无效候选的拒绝原因，最后取 priority 数字
最小的有效候选；全部无效则汇总所有原因抛错。若用户只指定了 `--block-size` 而导致更高优先级候选仅因
block size 被排除，还会打印一条警告提示。

```mermaid
flowchart TD
    KIND["get_attn_spec_kind -> backend_per_kind or global"] --> EXP{"explicit backend set?"}
    EXP -->|"yes"| STRICT["validate only selected backend (error on failure)"]
    EXP -->|"no (auto)"| PRIO["_get_backend_priorities (ordered list)"]
    PRIO --> LOOP["for each candidate: validate_configuration()"]
    LOOP -->|"valid"| KEEP["add to valid candidates"]
    LOOP -->|"invalid / import error"| REJ["record rejection reasons"]
    KEEP --> PICK["pick lowest priority index (or raise with all reasons)"]
```

> **读图方法：** 先看顶部菱形区分“显式指定”与“自动选择”：左路严格校验、绝不回退；右路先把所有平台候选过
> 一遍 `validate_configuration()` 并记下淘汰理由，最后从留下的候选里取优先级最高（编号最小）的那一个。

当前 CUDA 候选顺序会随架构与特性动态变化（`vllm/platforms/cuda.py` - `_get_backend_priorities`）：

- **非 MLA 路径：** SM100（`major == 10`，Blackwell 架构 GPU 计算能力代号；下文 SM80/SM90 分别对应 Ampere/Hopper 架构）且 causal 时默认优先 `FLASHINFER`，开启 `use_mm_prefix` 时
  会把 `TRITON_FLASHINFER` 插在最前；非 causal 的 SM100 或其他架构（如 SM80/SM90）优先 `FLASH_ATTN`，
  SM90 开启 `use_mm_prefix` 时把 `TRITON_FLASH_ATTN` 排在最前。
- **MLA 路径：** 按架构、KV 是否量化、head 数与 head size 采用独立候选表（例如 SM100 上 sparse MLA、
  BF16 KV 且 `num_heads <= 16` 时，把 `FLASH_ATTN_MLA_SPARSE_FA4` 排在 `FLASHINFER_MLA_SPARSE` 和
  `FLASHMLA_SPARSE` 之前）。

排序靠前只代表“先尝试”，依然必须通过后面的能力校验。外部插件还可以通过 `register_backend()`
（`vllm/v1/attention/backends/registry.py`）覆盖已有 `AttentionBackendEnum` 成员，或传入新字符串名称
动态注册自定义 backend；动态注册只让名称可被解析，不会自动插入 CUDA 默认优先级，也不绕过校验。

[源码] `vllm/v1/attention/selector.py` - `AttentionSelectorConfig`、`get_attn_spec_kind`、`get_attn_backend`

[源码] `vllm/platforms/cuda.py` - `_get_backend_priorities`、`CudaPlatformBase.get_valid_backends`、`get_attn_backend_cls`

[源码] `vllm/v1/attention/backends/registry.py` - `AttentionBackendEnum.register`、`register_backend`

### 6.15.5 通用校验并不只看三项

`AttentionBackend.validate_configuration()`（`vllm/v1/attention/backend.py`）把二十多项约束收口在一处：
`head_size`、activation dtype、`kv_cache_dtype`、`block_size`、`mm_prefix`、MLA/非 MLA、sink、sparse、
per-head scales、compute capability、`attn_type`、sliding window、R-SWA、non-causal、non-causal MLA+DCP、
batch invariance、KV connector、HiSparse、PCP、DCP、adaptive verification（device/CPU query 长度不一致），
最后再调 backend 自定义的 `supports_combination()`。

其中 `kv_cache_dtype` 列表 `KV_CACHE_DTYPES`（`vllm/config/cache.py`）支持平台扩展：通过
`register_kv_cache_dtype()` 注册 `KVCacheDTypeHandler` 后，新名称会被加入 `KV_CACHE_DTYPES` 并通过
`is_known_kv_cache_dtype()` 校验（是否量化由 `vllm/v1/kv_cache_interface.py` 的
`is_quantized_kv_cache()` 判定）。但这只扩展“全局认可的 dtype 名字”，单个 backend 仍会检查自己的
`supported_kv_cache_dtypes`。

随书 `examples/ch06_paged_addressing.py` 中的 `BackendCandidate.rejection_reasons()` 与 `select_backend()`
实现了这套机制的精简教学版，方便在无 GPU 环境下直观看到高优先级候选被淘汰、回退以及全部淘汰报错的过程。

[源码] `vllm/v1/attention/backend.py` - `AttentionBackend.validate_configuration`

[源码] `vllm/config/cache.py` - `KVCacheDTypeHandler`、`register_kv_cache_dtype`、`is_known_kv_cache_dtype`

## 6.16 精读当前 FlashAttention 路径

前面讲的都是跨 backend 的通用契约。本节把 `FlashAttentionBackend`（`vllm/v1/attention/backends/flash_attn.py`）
作为一个真实可达的示例，完整走一遍“能力声明 -> metadata 构造 -> 写 KV -> 读分页 KV”。

### 6.16.1 Backend 能力摘要

当前 `FlashAttentionBackend` 的核心声明如下：

- **dtype / KV dtype：** activation 支持 FP16/BF16；KV dtype 列表包含 `auto`、`float16`、`bfloat16`、
  `fp8`、`fp8_e4m3`，量化 KV 仍须通过 FA 版本与 GPU 架构组合校验；
- **kernel block size：** 由 `get_supported_kernel_block_sizes()` 决定，常规 CUDA 路径要求 16 的倍数
  （`MultipleOf(16)`）；
- **head size：** 须为 8 的倍数，常规上限 256；
- **特性支持：** 支持 sliding window、R-SWA、non-causal、batch invariance 和全部四种 `AttentionType`；
- **KV 写入契约：** 声明 `forward_includes_kv_cache_update = False` 与
  `supports_kv_cache_update_bypass = True`（见 6.13 节）。

> **硬件与特殊尺寸边界（第二遍选读）：**
>
> - SM90 + FP8 KV + `head_size == 512` 且使用 FA4 时，`_get_sm90_fa4_fp8_kv_block_size()` 固定返回 `[64]`；
> - XPU 平台默认 `MultipleOf(64)`，仅当用户显式指定非 64 倍数的 `--block-size` 时放宽为 `MultipleOf(16)`；
> - 满足 FA4 条件或 XPU 平台时 `head_size` 上限可扩展到 512，`supports_mm_prefix()` 亦要求可用 FA4；
> - 开启 JIT warmup 且处于 FA4 路径时，`FA4DenseAttentionKernel.get_warmup_keys()` 会为满足设备、head dim、
>   page size、dtype 等条件的有限 compile keys 预热；它不替代后续 metadata 构造，也不代表运行时零编译。

[源码] `vllm/v1/attention/backends/flash_attn.py` - `FlashAttentionBackend.get_supported_kernel_block_sizes`、`_get_sm90_fa4_fp8_kv_block_size`、`supports_mm_prefix`、`FA4DenseAttentionKernel.get_warmup_keys`

### 6.16.2 Builder 复制公共分页字段

`FlashAttentionMetadataBuilder.build()` 首先检查是否启用了多模态文档分段（`self.use_doc_segments = True`）：
若启用且 `build_doc_range_segments(common_attn_metadata)` 返回分段结果，便先将 `common_attn_metadata` 替换为
分段后的元数据；随后直接读取 `num_reqs`、`num_actual_tokens`、`max_query_len`、`max_seq_len`、
`query_start_loc`、`seq_lens`、`block_table_tensor`、`slot_mapping` 和 `causal`，再按条件补充 FA3 的 AOT
`scheduler_metadata`、DCP 局部长度、mm-prefix 区间或 R-SWA 持久缓冲。

它的 CUDA Graph 支持等级写在 `_cudagraph_support`：FA3、FA4 及 XPU 平台为 `AttentionCGSupport.ALWAYS`，
FA2 为 `AttentionCGSupport.UNIFORM_BATCH`。另外，当 `causal` 是逐请求 tensor 时，builder 强制要求它
本来就是 `int32`（遇到其他 dtype 直接抛 `ValueError`），以免热路径做类型转换时分配新 tensor 破坏
FULL CUDA Graph 对固定地址的依赖。

[源码] `vllm/v1/attention/backends/flash_attn.py` - `FlashAttentionMetadataBuilder.build`

### 6.16.3 第一步：按 slot mapping 写新 K/V

由于 `forward_includes_kv_cache_update = False`，统一层先调用 `FlashAttentionImpl.do_kv_cache_update()`：
先将 combined KV cache 转成 key/value 视图（`kv_cache.transpose(1, 2).split(self.head_size, dim=-1)`），
再调用 `reshape_and_cache_flash()` 按 `slot_mapping` 执行 scatter 写入。

源码里有一个实用细节：`key`/`value` 可能带有 CUDA Graph padding，但不需要在 Python 层先做切片，因为
`reshape_and_cache_flash()` 会直接以 `slot_mapping` 的长度决定实际更新多少个 token（padding 槽值为 `-1`，
不会落盘）。

### 6.16.4 第二步：把 combined cache 解释成 K/V view

这里要把第 05 章的物理布局和本节的张量维度桥接起来：`create_kv_cache_views()`（`vllm/v1/kv_cache_interface.py`）
为每层创建的 4D `kv_cache` 视图始终保持统一的**逻辑 shape** `[B, H, N, C]`（即
`[num_blocks, num_kv_heads, block_size, 2 * head_size]`），而第 05 章解析出的物理布局 `KVCacheLayout`
（如 `LBNHC` 与 `LBHNC`）完全编码在张量的 **stride** 中。因此 `FlashAttentionImpl.forward()` 里的
`transpose(1, 2)` 是一次零拷贝视图变换——不搬运任何显存字节，只把逻辑维从 `(B, H, N, 2D)` 对齐成
FlashAttention 期待的 `(B, N, H, D)`：

```text
combined cache: [num_blocks, num_kv_heads, block_size, 2 * head_size]
  -- transpose(1, 2) + split(head_size, dim=-1) -->
key / value view: [num_blocks, block_size, num_kv_heads, head_size]
```

接着对 size-1 维度调用 `canonicalize_singleton_dim_strides()`（例如 TP 后 `num_kv_heads == 1`），满足
FA3/FA4 在 H100+ 上使用 TMA（Tensor Memory Accelerator，Hopper 及以后架构用于异步搬运多维张量块的硬件单元）时的 16 字节 stride 对齐要求。这说明读底层代码不能只看 tensor shape，
还必须核对 stride。

### 6.16.5 第三步：FlashAttention 直接消费 block table

非 DCP 的普通路径把 metadata 里的字段直接映射到 FlashAttention varlen 接口：

```text
cu_seqlens_q = attn_metadata.query_start_loc
seqused_k    = attn_metadata.seq_lens
block_table  = attn_metadata.block_table
```

然后通过 `_FA4_DENSE_ATTENTION_KERNEL`（`FA4DenseAttentionKernel.__call__()` -> `kernel()`）调用
`flash_attn_varlen_func()`。注意类名前缀带 `FA4` 只是统一包装器名称，实际执行的内核版本由传入的
`fa_version=self.vllm_flash_attn_version` 决定：

```mermaid
flowchart LR
    subgraph Step1["Step 1: unified_kv_cache_update"]
        NKV["new K, V"] --> RC["reshape_and_cache_flash"]
        SM["slot_mapping"] --> RC
        RC --> CACHE["paged K/V cache"]
    end
    subgraph Step2["Step 2: unified_attention_with_output"]
        Q["ragged Q"] --> FA["flash_attn_varlen_func (selected fa_version)"]
        CACHE -->|"view + stride canonicalize"| FA
        QSL["query_start_loc & seq_lens"] --> FA
        BT["block_table"] --> FA
        FA --> OUT["attention output"]
    end
```

> **读图方法：** 左右两个子图对应一次 `Attention.forward()` 里的两步 custom op。先看左图：本轮新 K/V 按
> `slot_mapping` 写进分页 cache；再看右图：`flash_attn_varlen_func` 直接接收分页 cache 与 `block_table`
> 完成计算。这也直接证明了 **FlashAttention 与分页 KV 并不冲突**：前者是算子算法，后者是地址组织。

### 6.16.6 多卡上下文并行（DCP）分支

当 `dcp_world_size > 1` 时，`FlashAttentionImpl.forward()` 转入 `_forward_with_dcp()`。此时历史 KV
按上下文分片存在多个 DCP rank 上：

- 若本轮没有历史上下文（`max_dcp_context_kv_len == 0`，纯首轮 prefill），直接对本轮新 token 的 Q/K/V
  调用一次 `flash_attn_varlen_func()`；
- 否则先在 DCP 组内 `all_gather` query，让每个 rank 用各自的 `block_table` 算出本地历史分片的局部输出与
  LSE（Log-Sum-Exp，softmax 分母的对数摘要，用于跨分片无损合并局部注意力，公式见 6.19.4 节），再经
  `dcp_combine()` 合并历史结果；接着对本轮新 token 单独算一次局部 attention，最后由 `merge_attn_states()`
  把“历史部分”与“新 token 部分”按 LSE 合并。

若模型启用了 attention sinks（`self.sinks`），`_forward_with_dcp()` 同样传入 `s_aux=self.sinks`：无历史
上下文时传给那唯一一次调用；有历史上下文时只传给“本轮新 token 分区”那次调用，确保合并后的 softmax
分母只把每个 sink 计入一次。

```mermaid
flowchart TD
    META["FlashAttentionMetadata"] --> DCP{"dcp_world_size > 1?"}
    DCP -->|"no"| DIRECT["single-rank varlen paged attention"]
    DCP -->|"yes, max_dcp_context_kv_len == 0"| PURE["varlen attention on new Q/K/V (with sinks)"]
    DCP -->|"yes, has history"| CTX["all_gather Q -> local paged context attn -> dcp_combine"]
    CTX --> MERGE["merge_attn_states with new-token attn (sinks counted once)"]
```

> **读图方法：** 顶部判断是否开启 DCP：单卡直接走左路；多卡 DCP 再分“无历史纯 prefill”和“有历史分片”
> 两条支路，右路必须携带 LSE 状态才能正确合并（数学原因见 6.19.4 与第 09 章）。

[源码] `vllm/v1/attention/backends/flash_attn.py` - `FlashAttentionImpl.do_kv_cache_update`、`forward`、`_forward_with_dcp`、`FA4DenseAttentionKernel`

## 6.17 `vllm/v1/attention/ops/paged_attn.py` 在当前代码中的真实位置

不少读者在仓库里搜 `PagedAttention`，会一眼找到 `vllm/v1/attention/ops/paged_attn.py`，以为它就是全系统
的分页注意力总入口。实际上这个文件只有一个很薄的 `PagedAttention` helper，只做两件事：

1. `split_kv_cache()`：按特定交错布局把 combined cache 拆成 key/value 视图；
2. `write_to_paged_cache()`：调用 `ops.reshape_and_cache()` 按 `slot_mapping` 写入缓存。

在当前 revision 中，调用 `PagedAttention.split_kv_cache()` 和 `write_to_paged_cache()` 的 Python 路径
只位于 `vllm/v1/attention/backends/rocm_attn.py`。NVIDIA 平台上的 FlashAttention、FlashInfer 和 Triton
路径都使用各自的分页读写接口：

```mermaid
flowchart TD
    IDEA["paged KV addressing contract (block_table + slot_mapping)"] --> FA["FlashAttentionBackend"]
    IDEA --> FI["FlashInferBackend"]
    IDEA --> TR["TritonAttentionBackend"]
    IDEA --> ROCM["RocmAttentionBackend"]
    HELPER["ops/paged_attn.py: class PagedAttention"] --> ROCM
```

> **读图方法：** 把顶层的“分页 KV 寻址契约”和底层的具体工具类分开看：所有主流 backend 都遵守顶层契约，
> 但 `class PagedAttention` 目前只服务于最右侧的 `RocmAttentionBackend`。

所以**不能用“有没有调用 `class PagedAttention`”判断是否启用了分页 KV**，而应查看所选 backend 的
cache 布局、metadata 和 kernel 调用是否消费 `block_table`。

[源码] `vllm/v1/attention/ops/paged_attn.py` - `PagedAttention.split_kv_cache`、`write_to_paged_cache`

[源码] `vllm/v1/attention/backends/rocm_attn.py` - `PagedAttention.split_kv_cache`、`PagedAttention.write_to_paged_cache` 调用点

## 6.18 分页只改变地址，不应改变数学结果

把所有工程细节剥掉，attention 对单个 query 向量 $q$ 和逻辑顺序的 K/V（$k_j, v_j$ 为第 $j$ 个位置的
key、value 向量）做的仍是第 01 章那三步标准计算：

$$
s_j = \frac{q \cdot k_j}{\sqrt{d_h}},\qquad
a_j = \frac{e^{s_j}}{\sum_t e^{s_t}},\qquad
o = \sum_j a_j v_j
$$

**白话：** 先算 query 与每个历史位置 key 的相似度打分，再经 softmax 归一化成和为 1 的权重，最后用权重
对各位置 value 加权求和得到输出。

**其中：** $q$、$k_j$ 都是长度为 $d_h$ 的向量；$s_j$ 是第 $j$ 个位置的打分（无单位）；$a_j$ 是 softmax
后的 attention 权重（无单位，$\sum_j a_j=1$）；$t$ 为求和下标；$v_j$ 是第 $j$ 个位置的 value 向量；
$o$ 是输出向量（本节局部字母，长度与 $v_j$ 相同）。

**怎么算出来：** 点积 $q\cdot k_j$ 把 $d_h$ 项相乘再相加，除以 $\sqrt{d_h}$ 防止 $d_h$ 较大时方差过大导致
softmax 过于尖锐；取指数再除以总和得到非负且和为 1 的权重；最后按权重线性组合 $v_j$。
代入 $d_h=4$、$q=(1,1,1,1)$，三组 key 为 $k_0=(0,0,0,0)$、$k_1=(1,1,0,0)$、$k_2=(1,1,1,1)$，
value 为 $v_0=(1,0)$、$v_1=(0,1)$、$v_2=(1,1)$：

- 点积为 $0, 2, 4$，除以 $\sqrt{4}=2$ 得 $(s_0, s_1, s_2)=(0, 1, 2)$；
- $(e^{s_0}, e^{s_1}, e^{s_2})=(1, 2.718, 7.389)$，和为 $11.107$，得权重 $(a_0, a_1, a_2)=(0.090, 0.245, 0.665)$；
- $o = 0.090(1,0) + 0.245(0,1) + 0.665(1,1) = (0.755, 0.910)$。

**核对：** 随书 `contiguous_attention()`（`examples/ch06_paged_addressing.py`）默认 `scale = 1 / sqrt(len(query))`
并执行相同计算；实际 GPU kernel 为了避免物化整条分数向量，会把这三步改写成分块累计的 online softmax（见 6.19.4）。

分页改变的只是取出 $(k_j, v_j)$ 的地址方式：

$$
(k_j,v_j)=\mathtt{kv\_cache}\bigl[\mathtt{block\_table}[\lfloor j/B_{\mathrm{blk}}\rfloor],\;j\bmod B_{\mathrm{blk}}\bigr]
$$

**白话：** 第 $j$ 个历史位置的 K/V 不再取自连续数组下标 $j$，而是先查 block table 找到物理块号，再取块内偏移。

**其中：** $\mathtt{kv\_cache}[b, \mathrm{off}]$ 表示物理块 $b$ 内第 $\mathrm{off}$ 个 token 槽；$j$ 是逻辑位置
（即 6.4 节的 $\mathrm{pos}$）；$B_{\mathrm{blk}}$ 与所读表粒度一致。

**怎么算出来：** 将 6.4 节公式中的 $\mathrm{pos}$ 换为 $j$，直接用二元坐标 $(b, \mathrm{off})$ 索引 cache。
仍取上面三个位置，设 $B_{\mathrm{blk}}=2$、块表 `[7, 4]`：$j=0,1$ 落在物理块 7 偏移 `0, 1`（槽 14、15），
$j=2$ 落在物理块 4 偏移 `0`（槽 8）。物理槽 `14, 15, 8` 并不连续，但取出的逻辑顺序仍是 $j=0,1,2$，
所以算出的 $s_j, a_j, o$ 与连续存放完全一致。

**核对：** 随书 `paged_attention()` 先按块表 gather 再调同一 `contiguous_attention()`，单元测试用非连续块表
验证逐元素近似相等（证明地址语义等价，不声称浮点并行 kernel 逐 bit 相同）。

```mermaid
flowchart LR
    LOGIC["logical K/V sequence"] --> CONTIG["contiguous storage reference"]
    LOGIC --> PAGED["paged physical storage"]
    PAGED --> GATHER["block-table address translation"]
    CONTIG --> MATH["same attention math"]
    GATHER --> MATH
    MATH --> SAME["same reference output"]
```

> **读图方法：** 上下两条路起点相同（同一条逻辑序列），中间唯一差别是下路多了一步 `block-table` 地址翻译；
> 只要逻辑顺序、mask 和精度一致，两路汇入同一个 attention 数学公式，参考输出相同。

## 6.19 怎样读一个真实 Paged Attention Kernel

仓库中的 `docs/design/paged_attention.md` 讲解的是早期手写 CUDA kernel。它仍是学习底层线程组织的好材料，
但读完后不能把其中的函数名直接当成当前默认执行路径。遇到任何现代 Triton/CUDA paged attention kernel，
建议按下面五层从外向内读，不要一上来就钻进 warp/thread 索引。

### 6.19.1 第一层：先写出输入输出 shape

先拿纸记清六个要素：Q 的 shape 和 dtype、K/V cache 的 shape/layout/stride、block table 的 shape 和
block size、sequence lengths 与 query boundaries、output shape，以及 mask/scale/量化参数。坐标系没定之前，
看指针偏移几乎必然迷路。

### 6.19.2 第二层：找 grid 中每一维代表什么

直接找 kernel launch 处的 grid 定义和函数体里 `program_id(0/1/2)` 或 `blockIdx.x/y/z` 的用法，明确一个
program（或 thread block）到底负责哪个请求、哪几个 head、哪一段 query 或哪一个 KV 分片（split-K）。

### 6.19.3 第三层：单独标出分页地址翻译

在指针运算里先把逻辑块号、block table 加载、物理块号、块内偏移、layout stride 和最终 K/V 指针这六行
圈出来，先确认“读的地址对不对”，再去管向量化加载、coalescing、TMA 或 shared memory staging 这些优化。

### 6.19.4 第四层：追踪 online softmax 状态

这里的 online 指“KV 分块（tile）到来、边读边累计”，不是在线 HTTP 服务。想象合并两组候选：第一组总权重
为 9，第二组为 1，最终输出必须按 `9:1` 加权，绝不能把两个局部输出直接平均。为了不在显存里存下完整分数
矩阵，kernel 对每个 query 只维护三个滚动摘要：当前最大分数 $m$、归一化分母 $Z$ 和当前输出 $o$。当新
tile 到来时，把旧摘要重标定到新最大值 $m'$ 再合入新 tile：

$$
m' = \max(m, m_{\mathrm{tile}})
$$

$$
Z' = e^{m-m'}Z + \sum_{j\in\mathrm{tile}}e^{s_j-m'}
$$

$$
o' = \frac{e^{m-m'}Z\,o+\sum_{j\in\mathrm{tile}}e^{s_j-m'}v_j}{Z'}
$$

**白话：** 每读入一片新 KV tile，就把旧的最大值、分母和输出换算到新的最大值基准上，再把新 tile 的贡献
加进来；全程只保留三项状态，不需要保存完整分数向量。

**其中：** $m, Z, o$ 是此前所有 tile 累计得到的最大值、分母和（已归一化的）输出（$m, Z$ 为标量，$o$ 为与
value 等长的向量）；$m', Z', o'$ 是合入新 tile 后的值；$m_{\mathrm{tile}}$ 是新 tile 内的最大分数；
$s_j, v_j$ 同 6.18 节。初始取 $m=-\infty, Z=0, o=0$，此时 $e^{m-m'}=0$，旧状态不起作用。

**怎么算出来：**

1. 为防止 $e^{s_j}$ 上溢，所有指数都减去当前最大值：$Z = \sum_j e^{s_j - m}$。
2. 新 tile 到来后最大值变为 $m'$，旧项需改写为 $e^{s_j - m'} = e^{s_j - m} \cdot e^{m - m'}$，因此旧分母
   整体乘以衰减因子 $e^{m - m'} \le 1$，加上新 tile 的 $\sum e^{s_j - m'}$ 即得 $Z'$。
3. 旧输出先乘回 $Z$ 还原成未归一化加权和 $Z\,o$，乘同一因子 $e^{m - m'}$，加上新 tile 加权和后再除以 $Z'$。
   无论如何切分 tile，最后一个 tile 结束时的 $o$ 与 6.18 节一次算出的结果完全一致。

Log-Sum-Exp（$\operatorname{LSE}=\log\sum_j e^{s_j}$，自然对数）可直接由 $m$ 与 $Z$ 算出：

$$
\operatorname{LSE}=m+\log Z
$$

推导：$\log\sum_j e^{s_j}=\log\bigl(e^{m}\sum_j e^{s_j-m}\bigr)=m+\log Z$。

**手算例子：** 沿用 6.18 节的 $(s_0, s_1, s_2)=(0, 1, 2)$ 与 $v_0=(1,0), v_1=(0,1), v_2=(1,1)$，拆成
tile 0（$j=0, 1$）与 tile 1（$j=2$）：

- tile 0：$m'=1$，$Z'=e^{0-1}+e^{1-1}=0.368+1=1.368$，$o'=\bigl(0.368(1,0)+1(0,1)\bigr)/1.368=(0.269, 0.731)$；
- tile 1：$m_{\mathrm{tile}}=2 \Rightarrow m'=2$，重标定因子 $e^{1-2}=0.368$，
  $Z'=0.368\times 1.368 + 1 = 1.503$，
  $o'=\bigl(0.368\times 1.368\times(0.269,0.731)+1\cdot(1,1)\bigr)/1.503=(0.755, 0.910)$，与 6.18 节一致；
- $\operatorname{LSE} = 2 + \log 1.503 = 2.408 = \log 11.107$，一致。

**核对：** Triton 版的递推实现在 `softmax_step()`（`vllm/v1/attention/ops/triton_attention_helpers.py`）：
`m_j = tl.maximum(M, tl.max(S, axis=1))`（$m'$）、`alpha = tl.exp(M - safe_m_j)`（$e^{m-m'}$）、
`L_new = L * alpha + l_j`（$Z'$，空行最大值仍为 $-\infty$ 时 `safe_m_j` 置 0 使首 tile 的 `alpha` 为 0）。
调用方 `vllm/v1/attention/ops/triton_unified_attention.py` 先用 `acc = acc * alpha[:, None]` 重标定未归一化的
累加器 `acc`（即 $Z\,o$），再累加 `P @ V`（支持 per-token-head scale 与 FP8 下溢防缩放 `p_scale`）；
单段模式结尾处 `acc / L[:, None]` 归一化，3D 分段模式则由 `reduce_segments` 按局部状态合并。这同样是
split-K 与第 09 章 DCP 必须合并 `(output, LSE)` 的数学基础。

```mermaid
flowchart LR
    T0["KV tile 0"] --> S0["local (m, Z, acc)"]
    T1["KV tile 1"] --> S1["rescale old state by exp(m - m') and accumulate"]
    S0 --> S1
    S1 --> OUT["final normalized output (and LSE)"]
```

> **读图方法：** 从左向右看滚动更新过程：每来一个新 KV tile，不是把结果存起来最后求平均，而是先用
> `exp(m - m')` 把旧状态换到统一尺度再累加，全部 tile 结束后才除以最终分母 `Z`。

[源码] `vllm/v1/attention/ops/triton_attention_helpers.py` - `softmax_step`

[源码] `vllm/v1/attention/ops/triton_unified_attention.py` - `softmax_step` 调用与 `reduce_segments`

### 6.19.5 第五层：最后才分析性能

只有在地址和数值逻辑完全确认后，才结合 profiler 检查全局内存合并访问、GQA head 复用、shared memory
与寄存器占用、page 边界不规则访存、split-K 二次归约开销和 CUDA Graph replay 效果。代码里“看起来多
一次 load”并不自动等于端到端更慢。

## 6.20 随书教学模型

文件 `examples/ch06_paged_addressing.py` 只依赖 Python 标准库，把本章最核心的契约浓缩成 8 个小函数：

| 函数 | 观察目标 |
|---|---|
| `expand_manager_blocks()` | backend 边界的 kernel 表映射（含可选 `kernel_block_stride`） |
| `slot_for_position()` | 单 token 地址公式 |
| `build_query_start_loc()` | ragged query 累计边界 |
| `build_slot_mapping()` | 展平写槽位、padding 与禁用开关 |
| `scatter_cache()` | 按 `slot_mapping` 写分页 cache |
| `gather_sequence()` | 按 `block_table` 恢复逻辑顺序 |
| `paged_attention()` | 分页与连续 attention 数值等价 |
| `select_backend()` | 候选能力过滤与优先级选择 |

在 `vllm_reader` 仓库根目录运行：

```bash
python3 examples/ch06_paged_addressing.py
python3 -m unittest tests.test_ch06_paged_addressing -v
```

教学模型刻意省略了多 head/GQA 布局、真实 cache stride、量化 scale、mask、sliding window、online softmax、
DCP 和 CUDA Graph，只用来验证地址与选择契约，不能用来估算 GPU 性能。

## 6.21 测试怎样固定核心契约

随书 `tests/test_ch06_paged_addressing.py` 的 15 个纯 Python 单元测试在本地 CPU 即可全部跑通，覆盖
三组核心不变量：

- **地址映射：** manager 32-token 块在边界展开为 16-token kernel 块（不改写持久表）、带 stride 间隔的
  packed 映射、不可整除时报错、非连续块表手算槽位、`query_start_loc` 累计边界、`slot_mapping` padding
  及关闭开关。
- **缓存与数值：** scatter 后按块表 gather 还原逻辑序列、`PAD_SLOT_ID` 无副作用、分页与连续 attention
  等价、两个请求共享相同 prefix 物理块。
- **Backend 选择：** 最高优先级有效候选胜出、高优先级被拒后回退并保留原因、特性不满足时无可用候选报错。

在上游 vLLM 仓库中，GPU 侧关键契约由 `tests/v1/worker/test_gpu_block_table.py` 固定，包括多组融合写入
保留原始 manager ID（`test_block_tables_apply_staged_writes_fuses_kv_groups`）、跨多块并行写入
（`test_block_tables_fused_write_spans_multiple_chunks`）、共享缓冲旧行清零
（`test_shared_block_tables_clear_rows_from_larger_batch`）、
滑窗窗口外表项置 0（`test_gather_block_tables_nulls_blocks_below_sliding_window`）、仅对
`dcp_sharded=True` 组做局部位置换算（`test_dcp_slot_mapping_only_shards_sharded_groups`）以及 dummy table
清零与地址稳定性（`test_get_dummy_block_tables_returns_zeroed_rows`）。这些是 GPU 测试，当前无 CUDA
环境未执行。

[测试] `tests/test_ch06_paged_addressing.py`

[测试] `tests/v1/worker/test_gpu_block_table.py`

## 6.22 可复现实验

完整命令、记录表格和约束见 [第 06 章实验文档](../../experiments/ch06-paged-attention.md)（本机无可用 NVIDIA GPU runtime，以下动态验证需在目标 GPU 环境执行）：

- **核对真实 backend 与拒绝日志**：模型加载后默认 `INFO` 日志通过 `log_layer_backends()`（`vllm/model_executor/model_loader/utils.py`、`vllm/model_inspection.py`）打印 `Backends selected for <Model> (...)`；开启 `VLLM_LOGGING_LEVEL=DEBUG` 即可查看 `get_attn_backend_cls()` 输出的全部候选与拒绝原因（FlashAttention 路径同时记录 `fa_version`）。
- **单变量筛选矩阵**：固定模型和 GPU，每次仅改变 KV dtype、显式 `--block-size`、sliding window 或 non-causal，验证自动模式按优先级顺延回退、显式指定不兼容时严格失败。
- **对照三种 batch 形态**：分别跑 prefill-heavy、decode-heavy 与 mixed workload，记录 `query_start_loc`、`seq_lens`、tokens/step、backend 和 CUDA Graph 模式，不拿不同负载的单次延迟直接比较优劣。
- **小批次地址手算核对**：在临时调试分支打印小批次的 request order、`positions`、manager IDs、kernel block table 与 `slot_mapping` 逐 token 复算（切忌在正式热路径保留 `.cpu()` 或 `.tolist()`）。
- **Profiler 观察写与读**：在稳态 step 中标出 KV update kernel（如 `reshape_and_cache_flash`）与 attention kernel 的顺序和 shape，至少重复三次取中位数并剥离非 attention 开销。

## 6.23 常见误解修正

下面整理初学者最容易踩坑的十二条误解，读完后可对照检验自己是否真正分清了各层边界：

| 常见误解 | 事实修正 |
|---|---|
| PagedAttention 就是 `class PagedAttention` | 当前 NVIDIA FlashAttention 等主流路径不经 `ops/paged_attn.py`，仍通过 `block_table` 消费分页 KV |
| PagedAttention 与 FlashAttention 二选一 | 前者是分页地址组织契约，后者是 attention 计算实现；`flash_attn_varlen_func()` 直接接收分页 K/V 与 `block_table` |
| Block table 决定谁拥有哪个 block | 所有权、复用与回收全部由第 05 章的 Scheduler / KV Cache Manager 决定；Worker 侧 block table 只物化分配结果 |
| Slot mapping 和 block table 是同一个 tensor | `slot_mapping` 是按本轮展平 token 排列的一维写地址；`block_table` 是按请求和逻辑块排列的二维读目录 |
| 物理 block 不连续会打乱 token 顺序 | 逻辑 block 下标决定访问顺序，物理 block ID 只改变各段数据在显存中的存放位置 |
| Block ID 0 与 slot -1 都表示“跳过” | `0` 是保留 null block 的合法 block ID；`-1`（`PAD_SLOT_ID`）才是跳过 token KV 写入的哨兵值 |
| Manager block size 必须等于 kernel block size | 满足布局与 stride 约束时，`AttentionGroup` 可在 backend 边界将 manager block 拆成更细的 kernel block，持久表不变 |
| 同一轮只能全是 prefill 或全是 decode | Continuous Batching 可把两者混在同一 ragged batch 中，能否合法或高效执行取决于 backend 能力与 CUDA Graph 模式 |
| 装了 FlashAttention 就一定会选它 | 平台优先级和全部能力条件共同决定结果，包能导入只是最低门槛 |
| 显式指定的 backend 不兼容时会自动回退 | CUDA 选择器对显式指定的 backend 严格校验并直接抛错；只有自动模式才会顺延尝试下一候选 |
| `query_start_loc` 就是每个请求的序列长度 | 它是展平 query 的累计起始下标；请求可见的总 KV 长度由 `seq_lens` 给出 |
| 历史 PagedAttention 文档等于当前所有执行路径 | 历史文档适合学习算法与 CUDA 线程组织，当前可达路径必须从 selector、日志与具体 backend 源码确认 |

## 6.24 源码追踪与思考题

建议在第二遍阅读时结合上游源码完成下面七道练习与设计思考题，把概念重新落回调用链与工程取舍：

1. **手算完整读写路径与拆页方向**：设 $B_{\mathrm{mgr}}=32$、$B_{\mathrm{ker}}=16$，请求 manager IDs 为 `[5, 9]`，scheduled positions 为 `[30, 31, 32, 33]`。先按 manager 表算四个写 slot，再在连续拆页布局下展开 kernel 读表核对二者重合；分别定位 `_compute_slot_mappings_kernel`（`vllm/v1/worker/gpu/block_table.py`）与 `AttentionGroup.map_to_kernel_block_table`（`vllm/v1/worker/utils.py`），解释为什么不在 `append_block_ids()` 时提前展开，以及若反过来允许 allocation block 小于 kernel block 会在地址映射与所有权管理上遇到什么麻烦。
2. **证明 batch row 与 request state row 不同**：从 `BlockTables.gather_block_tables()`（`vllm/v1/worker/gpu/block_table.py`）追踪 `idx_mapping`，解释当 batch 内请求顺序变化时，为什么不能直接把持久表前 `num_reqs` 行交给模型。
3. **追踪 metadata 复用门控与 CUDA Graph 地址约束**：从 `build_attn_metadata()`（`vllm/v1/worker/gpu/attn_utils.py`）定位 `cached_metadata` 的 `reuse_key` 与 `MambaSpec` 门控（再对照 `vllm/v1/worker/cpu/attn_utils.py` 少了哪些分支）；同时思考如果 block table 每轮重新分配新 tensor，会对 CUDA Graph capture/replay 造成什么影响。
4. **贯通模型层到 FlashAttention kernel 与写入依赖**：依次定位 `Attention.forward -> unified_kv_cache_update -> FlashAttentionImpl.do_kv_cache_update -> unified_attention_with_output -> FlashAttentionImpl.forward -> FA4DenseAttentionKernel -> flash_attn_varlen_func`，在每一跳标出 Q/K/V、KV cache、`slot_mapping`、`block_table` 和 metadata 的来源，并解释为什么 `forward_includes_kv_cache_update = True` 的 backend 不需要 `kv_cache_dummy_dep`。
5. **构造 backend rejection 表**：任选一个目标模型和 GPU 配置，列出 `_get_backend_priorities()` 返回的前五个候选，对照 `validate_configuration()` 记录每个候选通过或被淘汰的具体原因。
6. **多组 `slot_mapping` 对齐与前缀共享读写边界**：当两个 KV cache group 使用不同的 kernel block size 时，系统如何保持同一条展平 token batch 的多组 `slot_mapping` 对齐？当 prefix sharing 让多个请求指向同一物理 block 时，为什么 attention 读天然安全，而继续往尾部写入必须遵守第 05 章的写权限或 CoW 规则？
7. **二维块表取舍与历史文档版本边界**：如果把二维固定宽度的 block table 压缩成变长一维数组，能省多少内存、又会怎样影响 kernel 索引成本？再阅读 `docs/design/paged_attention.md`，用 `rg` 搜索其中符号在当前源码中的调用点，将结论划为“算法仍成立”“接口已变化”“默认可达性依配置而定”三类。

## 6.25 调试清单

线上或开发时遇到 attention 输出异常、NaN 或非法访存，按“先跨模块契约、后微观 kernel 索引”的顺序逐项排查，通常比直接猜 CUDA 代码高效得多：

1. 固定 source commit、模型、实际选中的 backend 与启动参数。
2. 检查 request 顺序、`idx_mapping` 与 block table 行对齐。
3. 区分持久 manager 表与 kernel 读表，核对拆页倍数 $\kappa$ 与 `kernel_block_stride`。
4. 挑少量 positions 手算 `slot_mapping` 并对照日志。
5. 确认 padding token 与非本地 DCP token 的 slot 均为 `PAD_SLOT_ID = -1`。
6. 检查 `query_start_loc[-1]`、`num_actual_tokens` 与张量切片范围是否一致。
7. 检查 `seq_lens` 是否等于已有历史加上本轮 scheduled tokens。
8. 核对 KV cache 的 shape、layout、stride、dtype 和量化 scale。
9. 确认正在读的源码就是日志中实际运行的 backend（开启 `VLLM_LOGGING_LEVEL=DEBUG` 核实）。
10. 最后再进入具体 kernel 的 thread/warp 级索引排查。

## 6.26 本章源码索引

按阅读顺序把本章涉及的关键源码、设计文档与测试归类如下，便于翻查和复验。

### 模型层与统一 op

这一组文件构成模型代码调用 attention 的稳定入口：

- `vllm/model_executor/layers/attention/attention.py`：`Attention.__init__`、`Attention.forward`、`get_attention_context`、`unified_kv_cache_update`、`unified_attention_with_output`

### Backend 接口与选择

这一组文件定义 backend 四对象契约、KV dtype 扩展、动态注册、能力过滤与选型日志：

- `vllm/v1/attention/backend.py`：`AttentionBackend`（含 `supports_head_size_v`、`supports_kv_cache_update_bypass`、`validate_configuration`）、`CommonAttentionMetadata`、`AttentionCGSupport`、`AttentionMetadataBuilder`、`AttentionImplBase`、`AttentionImpl`
- `vllm/v1/attention/selector.py`：`AttentionSelectorConfig`、`get_attn_spec_kind`、`get_attn_backend`、`_cached_get_attn_backend`
- `vllm/v1/attention/backends/registry.py`：`AttentionBackendEnum`、`register_backend`
- `vllm/config/cache.py`：`KVCacheDTypeHandler`、`register_kv_cache_dtype`、`is_known_kv_cache_dtype`
- `vllm/platforms/cuda.py`：`_get_backend_priorities`、`CudaPlatformBase.get_valid_backends`、`CudaPlatformBase.get_attn_backend_cls`
- `vllm/model_executor/model_loader/utils.py`、`vllm/model_inspection.py`：`log_layer_backends`、`collect_layer_backends`、`format_layer_backends`

### Block table 与 slot mapping

这一组文件实现持久块表、UVA 暂存写入、滑窗置零、slot mapping 和 backend 边界拆页：

- `vllm/v1/kv_cache_interface.py`：`get_block_table_width`、`KVCacheGroup.sliding_window_reach`、`is_quantized_kv_cache`、`create_kv_cache_views`
- `vllm/v1/core/single_type_kv_cache_manager.py`：`SlidingWindowManager.sliding_window_reach`
- `vllm/v1/worker/gpu/block_table.py`：`make_slot_mappings`、`BlockTables`（`append_block_ids`、`apply_staged_writes`、`gather_block_tables`、`get_dummy_block_tables`、`compute_slot_mappings`）、`_gather_block_tables_kernel`、`_compute_slot_mappings_kernel`
- `vllm/v1/worker/cpu/block_table.py`：`CPUBlockTables`
- `vllm/v1/worker/gpu/buffer_utils.py`：`UvaBuffer`、`NonUvaBuffer`、`UvaBufferPool`、`StagedWriteTensor.apply_write`、`FusedStagedWriter.apply`、`_num_write_chunks`、`_apply_write_kernel`
- `vllm/v1/worker/utils.py`：`AttentionGroup`（`create_metadata_builders`、`map_to_kernel_block_table`、`map_kv_cache_to_kernel_blocks`、`build_metadata`）、`prepare_kernel_block_sizes`、`map_kv_caches_to_kernel_blocks`

### Model Runner metadata

这一组文件连接调度输出、输入批次准备和逐 group 的 metadata 构造：

- `vllm/v1/worker/gpu/model_runner.py`：`GPUModelRunner.prepare_inputs`、`prepare_attn`
- `vllm/v1/worker/gpu/input_batch.py`：`_prepare_pos_seq_lens_kernel`
- `vllm/v1/worker/gpu/attn_utils.py`：`init_attn_backend`、`init_kv_cache`、`build_attn_metadata`、`FastPrefillHelper`
- `vllm/v1/worker/gpu/model_states/default.py`：`DefaultModelState.add_request`、`prepare_attn`
- `vllm/v1/worker/cpu/standalone_model_runner.py`、`vllm/v1/worker/cpu/attn_utils.py`、`vllm/v1/worker/cpu/model_states/default.py`：CPU 侧同构的 `prepare_attn` 与 `build_attn_metadata`
- `vllm/v1/attention/backends/utils.py`：`compute_mm_prefix_ranges`、`build_doc_range_segments`

### 当前 FlashAttention 与 Triton 示例

这一组文件给出具体的 KV 读写、FA4 包装、DCP 合并与 Triton online softmax 实现：

- `vllm/v1/attention/backends/flash_attn.py`：`FlashAttentionBackend`、`FlashAttentionMetadata`、`FlashAttentionMetadataBuilder`、`FlashAttentionImpl`（`do_kv_cache_update`、`forward`、`_forward_with_dcp`）、`FA4DenseAttentionKernel`
- `vllm/v1/attention/ops/triton_attention_helpers.py`、`vllm/v1/attention/ops/triton_unified_attention.py`：`softmax_step` 与 `reduce_segments`
- `csrc/cache_kernels.cu`：`reshape_and_cache_flash_kernel_asym`（K/V 维度不对称时的写入内核）

### 特定路径、设计文档与关键测试

这一组文件用于对照特定平台 helper、官方设计说明和自动化测试：

- `vllm/v1/attention/ops/paged_attn.py`、`vllm/v1/attention/backends/rocm_attn.py`：`PagedAttention.split_kv_cache`、`write_to_paged_cache` 及其 ROCm 调用点
- `docs/design/paged_attention.md`、`docs/design/attention_backends.md`：历史 CUDA kernel 教程（须带版本边界阅读）与 backend 设计说明
- `tests/v1/worker/test_gpu_block_table.py`、`tests/kernels/attention/test_attention_selector.py`、`tests/v1/attention/test_backend_per_kind.py`、`tests/v1/e2e/general/test_attention_backend_per_kind.py`、`tests/v1/attention/test_cuda_backend_probe_errors.py`

## 6.27 与前后章节的接口

第 05 章交给本章的是“请求拥有哪些 manager block ID 及其生命周期”；本章把这些 ID 翻译成 GPU 可直接
消费的读写地址与 backend metadata，再交给下一章的完整执行栈：

```mermaid
flowchart LR
    C5["Ch05: allocate & own manager blocks"] --> C6["Ch06: address & consume paged KV"]
    C6 --> C7["Ch07: full Model Runner step & sampling"]
    C7 --> C8["Ch08: torch.compile & CUDA Graph"]
    C6 --> C9["Ch09: distributed TP/PP/PCP/DCP attention"]
```

> **读图方法：** 从左向右看本章在全书中的承上启下作用：第 05 章管“块归谁”，本章管“怎么按块读写并选出
> backend”；后续第 07 章把 attention 放回完整推理步，第 08 章展开持久缓冲与 CUDA Graph，第 09 章展开
> 多卡并行下的 block table 与 LSE 合并。

## 本章小结

PagedAttention 不是某一个固定的类或 CUDA kernel，而是一套跨越地址、元数据与算子边界的稳定契约：

1. **逻辑连续、物理分页**：逻辑位置经 `pos // B_blk` 查 `block_table` 得物理块号、加 `pos % B_blk` 得展平 `slot`（token 槽位而非字节地址）；分页只改地址，不改 attention 数学结果。
2. **读写路径分离**：本轮新 K/V 按一维 `slot_mapping`（`-1` 跳过写入）scatter 落盘；历史 K/V 按二维 `block_table`（`0` 为保留 null block）分页读取；持久表始终保存 manager 粒度，必要时在 `AttentionGroup` 边界按 stride 约束展开为 kernel 读表。
3. **持久缓冲与安全护栏**：GPU 侧经 `StagedWriteTensor` / `FusedStagedWriter` 增量提交，在 `gather_block_tables()` 按本步 `idx_mapping` 收集行、清零 `_num_dirty_rows` 旧行，并对滑窗组屏蔽窗口左侧整块。
4. **Ragged 公共元数据**：`query_start_loc` 与 `seq_lens` 紧凑刻画混批请求边界；Model Runner 先构造 `CommonAttentionMetadata`，再经各 backend builder 翻译成专用 metadata 并经 `ForwardContext` 与统一 custom op 注入 `Attention` 层。
5. **声明式选型与真实路径**：`AttentionBackend`、`AttentionMetadataBuilder`、`AttentionMetadata`、`AttentionImpl` 四权分立；自动选型按平台优先级排序并逐项能力过滤（显式指定严格校验、支持 per-kind 覆盖）；当前 NVIDIA `FlashAttentionBackend` 先独立写缓存、再零拷贝变换 `[B, H, N, C]` 视图并把 `block_table` 传给 `flash_attn_varlen_func()`。
6. **区分契约与特定 helper**：`vllm/v1/attention/ops/paged_attn.py` 仅服务于特定 ROCm 路径，判断分页 KV 是否启用应核对所选 backend 的布局、metadata 与 kernel 接口。

本章正文、源码流程图、教学模型、实验说明和 15 个 CPU 单元测试已完成，`content_complete=true`。
当前机器没有可用的 vLLM NVIDIA GPU runtime，无法执行上游 CUDA block-table 测试、真实 backend probe、
kernel trace 与数值对照，因此 `runtime_verified=false`，状态保持 `draft`。

## 第一遍自检

先合上正文，用自己的话回答下面三个问题，再展开线索核对；6.24 的深题留到第二遍。

1. 块大小为 4、块表为 `[2, 5, 3]`，逻辑位置 5 对应哪个物理 slot？为什么它还不是字节地址？
2. 两个请求本轮分别算 1 和 3 个 token，`query_start_loc` 应是什么？交换请求顺序时还要同步哪些数据？
3. `slot_mapping` 中的 `-1` 与 `block_table` 中的 `0` 能当作同一种“空值”吗？

<details>
<summary>答题线索</summary>

1. 位置 5 在逻辑块 `5 // 4 = 1`，查表得物理块 5，页内偏移 `5 % 4 = 1`，因此 `slot = 5 * 4 + 1 = 21`；
   字节寻址还需要结合 cache 布局、stride 和元素字节数。
2. 边界是 `[0, 1, 4]`。交换请求顺序时，`idx_mapping`、`positions`、`seq_lens`、block table 行以及采样
   状态映射都必须同步保持一致。
3. 不能。`-1`（`PAD_SLOT_ID`）表示跳过该 token 的 KV 写入；`0` 是保留 null block 的合法块 ID，用于安全
   占位或特定状态寻址。

</details>
