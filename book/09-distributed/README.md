---
title: "第09章 分布式与多 GPU 推理"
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
scope: "TP、PP、DP、EP、PCP、DCP 的进程拓扑、通信语义、执行器、负载均衡与多机排障"
prerequisites:
  - 第03章
  - 第05章
  - 第07章
  - 第08章
---

# 第09章 分布式与多 GPU 推理

> 多 GPU 推理的核心不是“把同一段 Python 复制到多张卡”，而是回答三个问题：
> **谁拥有哪部分状态，谁计算哪部分结果，结果必须怎样通信才能仍等价于单卡计算。**

## 本章定位

前八章主要沿着一个 EngineCore 和一个 Worker 的视角理解 vLLM。本章把视角拉远：
模型权重、KV Cache、请求队列和中间激活可以沿不同维度切分，而每种切法都改变进程数、
通信算子、故障边界和性能上限。

最容易混淆的地方，是把所有“多卡”都叫作 Tensor Parallel。实际上，vLLM 的六种主要并行切分各有分工：

| 并行方式 | 主要切分对象 | 同一请求是否跨 rank | 典型通信 | 主要解决的问题 |
|---|---|---:|---|---|
| TP | 每层权重与 hidden dimension | 是 | all-reduce、all-gather | 单卡放不下层内权重 |
| PP | Transformer layers | 是 | 点对点传输（Copy Engine / NCCL） | 单卡放不下全部层 |
| DP | 请求与整套执行状态 | 否（普通 dense 场景） | 控制面统计或 MoE collective | 扩展总吞吐 |
| EP | MoE experts | 是 | all-to-all、combine | 分布专家权重和计算 |
| PCP | prefill token 块 | 是 | all-gather、原序重排 | 分摊长 prompt 的 prefill |
| DCP | decode KV 历史 | 是 | AG+RS/AR 或 all-to-all + LSE 合并 | 分摊长上下文 decode attention |

这里的“同一请求是否跨 rank”描述主要数据路径。即使普通 DP 中一个请求只进入一个 DP
engine，控制面仍可能汇总各 engine 的队列和 KV 使用率；启用 MoE wide EP 后，不同 DP
rank 还会进入同一专家通信域。

本章绑定源码 revision `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`（vLLM `main`，提交日期 2026-12-25）。

## 阅读目标

读完本章后，你应当能够：

1. 从 TP、PP、DP、PCP、DCP 配置推导 worker 数量、global rank 和各 process group。
2. 用矩阵公式解释 Column Parallel 与 Row Parallel 为什么分别需要 gather 或 reduce。
3. 跟踪 PP 中 layer ownership、`IntermediateTensors`、`PPTransport`（NCCL 与 Copy Engine）及采样结果广播。
4. 解释为什么 DP 通常拥有独立的 EngineCore、Scheduler 和 KV Cache，以及 MoE DP 为何需要波次同步与状态同步。
5. 解释 EP 的 route、dispatch、local expert compute、combine 四个阶段与 Elastic EP 的在线扩缩容边界。
6. 区分 PCP 与 DCP，理解 PCP 的 DualChunkSwap 与 DCP 为何必须用 LSE 加权合并。
7. 根据部署边界选择 `UniProcExecutor`、`MultiprocExecutor`、`RayExecutorV2` 或 `ExecutorWithExternalLauncher`。
8. 用拓扑表、通信量模型和分层日志定位 hang、OOM 与扩展效率下降。

---

## 如何阅读本章

学习分布式时不要从缩写表开始。先问“什么东西太大或太慢”，再决定切权重、切层、切
请求、切专家还是切上下文。每种并行方式都可以用三问描述：**切分对象是什么，哪些 rank
必须通信，通信结果在哪里重新合并。**

rank 公式优先画坐标而不是死记乘法。把一个 worker 看成位于 DP、PP、PCP、TP 等轴上的
一个坐标点，process group 就是在固定其他坐标后沿某一轴取出的一组点。DCP 复用 TP
或 PCP 已有 worker，因此不会像新轴一样增加进程数，这是本章尤其需要避免的误区。

**先把通信做成小数例子。** 两个 rank 的局部结果为 `[1, 2]`、`[3, 4]`：求和式
all-reduce 让双方都得到 `[4, 6]`；all-gather 得到拼接的 `[1, 2, 3, 4]`。NCCL 是 GPU
通信库，Gloo 常用于 CPU 通信；MoE 是用路由器为每个 token 选择部分专家网络参与计算的模型。

**分三遍读完最轻松：**
- **第一遍（入门主线）：** 读 9.1–9.7（先跳过 9.6.7 进阶小节），跑一遍 9.18 的纯 Python 拓扑与矩阵例子，再看 9.16 的排障思路。
- **第二遍（进阶并行）：** 补读 9.6.7、9.8（EP / Elastic EP）与 9.9（PCP / DCP）。
- **第三遍（工程与性能）：** 读 9.10–9.15（Executor、多机、重叠与性能模型）。

**停下来算：** `TP=2, PP=2, DP=2, PCP=1` 共启动 8 个 GPU Worker，这还没计 API Server、EngineCore 和 DPCoordinator 进程。只说“8 卡”不能确定一条请求经过哪些设备。

---

## 9.1 先问瓶颈，再选并行方式

> **本节先看：** 多卡并行没有“万能开关”。先判断系统到底卡在**显存放不下**、**总吞吐不够**还是**长上下文太慢**，再选对应的切分维度。

### 9.1.1 “模型放不下”和“吞吐不够”不是同一个问题

假设一份完整模型需要 70 GiB 权重，而单卡只有 48 GiB。增加 DP 不会解决问题，因为
每个 DP engine 仍要持有完整模型。此时应优先考虑 TP、PP，或者对 MoE 使用 EP。

**白话：** “放不放得下”是一道除法：先算每张卡要装多少权重，再和单卡显存比。

**其中：** 完整权重 70 GiB、单卡显存 48 GiB 是教学数字；TP 把层内权重切成 $\mathrm{TP}$ 份，
所以每卡权重约为 $70\ \mathrm{GiB}/\mathrm{TP}$（“约”是因为 LayerNorm 权重等小张量每个 rank 上都有完整一份）；
DP 不切权重，每个 DP engine 的每张卡仍是 70 GiB。

**怎么算出来：**

| 配置 | 每卡权重 | 与 48 GiB 比 | 结论 |
|---|---|---|---|
| 单卡，或 TP=1 只加 DP | $70\ \mathrm{GiB}$ | 超出 $70-48=22\ \mathrm{GiB}$ | 放不下 |
| TP=2 | $70/2=35\ \mathrm{GiB}$ | 还剩 $48-35=13\ \mathrm{GiB}$ | 权重放得下；13 GiB 还要装 KV Cache、激活和 CUDA Graph（第 05、08 章） |

**核对：** 这是教学数字。TP 按维切权重的规则见 §9.5；当模型 KV head 数少于 TP 时，K/V 投影会复制而非切分，所以“约”会进一步打折扣（见 `LlamaAttention.__init__`，`vllm/model_executor/models/llama.py`）。

反过来，如果模型已经能在一张卡上运行，但服务有大量互不相关的请求，DP 往往比 TP
更直接：每张卡运行完整副本，各自处理请求，避免每层都发生跨卡 collective。

```mermaid
flowchart TD
    A[确定瓶颈] --> B{单卡能否容纳模型与 KV Cache}
    B -- 否 --> C{主要是层内权重过大吗}
    C -- 是 --> D[考虑 TP]
    C -- 否 --> E[考虑 PP 或量化]
    B -- 是 --> F{目标是提高总吞吐吗}
    F -- 是 --> G[优先评估 DP]
    F -- 否 --> H{长上下文 attention 成为瓶颈吗}
    H -- Prefill --> I[评估 PCP]
    H -- Decode --> J[评估 DCP]
    H -- 否 --> K[保持更简单的单卡或较小并行度]
    D --> L{模型是 MoE 吗}
    E --> L
    L -- 是 --> M[同时评估 EP]
```

> **读图方法：** 这是一张选型决策树。第一遍从“确定瓶颈”往下走，先过第一个菱形判断“单卡放不放得下”（解决容量问题选 TP/PP/EP，解决吞吐选 DP，解决长上下文选 PCP/DCP）；第二遍注意底部两条汇合线——MoE 模型常常需要把 EP 与 TP/PP/DP 组合使用。

### 9.1.2 一项配置同时改变容量、延迟和吞吐

并行策略没有单一收益：

- 增大 TP 降低每卡权重，但引入每层高频 collective，小 batch decode 延迟可能不降反升。
- 增大 PP 降低每卡层数，但引入 stage 间激活传输和流水气泡。
- 增大 DP 增加模型与 KV Cache 副本，换取独立处理更多请求。
- 增大 EP 降低每 rank 专家数，但 token 分布不均会制造慢节点（straggler）。
- PCP/DCP 针对上下文维度，对模型结构（如 MLA）、attention backend 和 CUDA Graph 模式有明确约束。

因此，“用了 8 张卡”不是完整实验条件。实验记录至少要写明 `TP、PP、DP、EP、PCP、DCP` 的具体取值、卡间互联方式以及请求长度分布。

### 9.1.3 选型时的常见约束与边界

确定候选方案后，先核对模型与配置校验，再用相同负载实测吞吐、延迟和显存：

- **TP 与 GQA KV heads：** 当 `num_key_value_heads < TP` 时，`LlamaAttention.__init__` 会复制 KV head 以满足整除，KV Cache 不再按 TP 线性缩小。
- **PP 与负载平衡：** 首尾 stage 额外承担 embedding、`lm_head` 和采样逻辑，层数并非简单向上取整（§9.6.1）。
- **DP 与 MoE：** 普通 dense DP 副本各自推进；启用跨 DP 的 EP 后，所有 DP engine 共享专家通信组，空闲 rank 也需同步参与（§9.7.5）。
- **PCP 与 DCP：** PCP 增加 Worker 数且目前主要面向 MLA 模型（§9.9.3）；DCP 复用已有 rank，实际分片与合并收益取决于序列长度和通信后端（§9.9.6）。

[源码] `vllm/model_executor/models/llama.py` - `LlamaAttention.__init__`

[源码] `vllm/config/parallel.py` - `ParallelConfig`

---

## 9.2 rank、world size 与 process group

> **本节先看：** 看懂多卡日志和 NCCL 报错的第一步，是分清“全局编号、本机卡号、组内编号”三套坐标系，以及每个 collective 只在哪个 group 内生效。

### 9.2.1 三种 rank 与本机 GPU 编号

在 `vllm/distributed/parallel_state.py` 的 `GroupCoordinator` 中，至少需要区分三个编号：

| 名称 | 含义 | 常见用途 |
|---|---|---|
| global rank | 进程在全局 worker world 中的编号 | 建立全局 group、日志定位 |
| local rank | Worker 在“自己所属 DP engine”内的本机编号 | 换算本机设备编号 |
| rank in group | 进程在某个 TP/PP/DP group 内的编号 | 判断首尾 stage、切分权重 shard |

看到日志中的 `rank=0` 时，必须先确认它属于哪个命名空间。尤其要注意：local rank 不一定直接等于 `cuda:N` 的 `N`。同一台机器上部署多个 DP engine 时，Worker 绑定的本机逻辑 GPU 编号由下式换算：

$$
g=\ell+i_{\mathrm{dp}}\times W_{\mathrm{engine}},\qquad W_{\mathrm{engine}}=\mathrm{TP}\times\mathrm{PP}\times\mathrm{PCP}
$$

**白话：** 同一台机器上，第 0 个 DP engine 占前 $W_{\mathrm{engine}}$ 张卡，第 1 个 DP engine 紧接着占下一段 $W_{\mathrm{engine}}$ 张卡，所以要把本机 engine 序号乘以每个 engine 的卡数，再加上 Worker 在 engine 内的编号。

**其中：** $g$ 是本机逻辑 GPU 编号（Worker 绑定 `cuda:g`）；$\ell$ 是 Worker 的 local rank（$0\le\ell<W_{\mathrm{engine}}$）；$i_{\mathrm{dp}}$ 是这个 DP engine 在**本机**上的序号（`data_parallel_rank_local`，缺省时回退为 `data_parallel_index`）；$W_{\mathrm{engine}}$ 是一个 DP engine 的 Worker 数（`ParallelConfig.world_size`，§9.3.1）。以上均为无单位非负整数。

**怎么算出来：**

1. 一个 DP engine 的 $W_{\mathrm{engine}}$ 个 Worker 各占一张卡，占用本机一段连续编号；
2. 排在本机第 $i_{\mathrm{dp}}$ 位的 engine 前面已有 $i_{\mathrm{dp}}\times W_{\mathrm{engine}}$ 张卡，这就是它的段首偏移；
3. engine 内第 $\ell$ 号 Worker 落在段首加 $\ell$。

算例一（同机 DP）：`TP=2, PP=1, PCP=1`，同机 `DP=2`，则 $W_{\mathrm{engine}}=2$。engine 0（$i_{\mathrm{dp}}=0$）占 `cuda:0, cuda:1`；engine 1（$i_{\mathrm{dp}}=1$）偏移为 2，占 `cuda:2, cuda:3`。

算例二（跨机 vs 同机）：`TP=2, PP=2, PCP=1, DP=2`，$W_{\mathrm{engine}}=4$。global rank 6 属于 DP engine 1，是该 engine 内的 $\ell=2$ 号 Worker（PP stage 1、TP rank 0）。若两个 engine 在**同一台 8 卡机**上，则 $i_{\mathrm{dp}}=1$，$g=2+1\times4=6$（`cuda:6`）；若在**两台 4 卡机**上各放一个 engine，则每台机器上 $i_{\mathrm{dp}}=0$，$g=2+0\times4=2$（`cuda:2`）。

只有当 executor 不是 `ray` / `external_launcher`、DP backend 不是 `ray` 且单个 DP engine 不跨节点（`nnodes_within_dp == 1`）时才加偏移；其余情况直接返回 $\ell$，由 Ray 或外部 launcher 负责设备可见性。Worker 初始化、NUMA 绑定和网卡亲和统一复用 `ParallelConfig.get_local_gpu_index` 计算本机 GPU 编号。

**核对：** 见 `ParallelConfig.get_local_gpu_index`（`vllm/config/parallel.py`）和 `Worker.init_device`（`vllm/v1/worker/gpu_worker.py`）。

```mermaid
flowchart TD
    A["local rank ℓ：Worker 在本 engine 内的编号"] --> B{"ray 或 external_launcher，DP backend 是 ray，或 DP engine 跨节点？"}
    B -- 是 --> C["g = ℓ，设备可见性由 Ray 或外部 launcher 决定"]
    B -- 否 --> D["g = ℓ + i_dp × W_engine"]
    D --> E0["本机 engine 0（i_dp=0，偏移 0）：ℓ=0,1 对应 cuda:0, cuda:1"]
    D --> E1["本机 engine 1（i_dp=1，偏移 2）：ℓ=0,1 对应 cuda:2, cuda:3"]
```

> **读图方法：** 第一遍看菱形分叉：由 Ray、外部启动器编排或单 engine 跨节点时直接令 $g=\ell$；否则走偏移公式。第二遍看底部两个算例框（TP=2, PP=1, PCP=1, 同机 DP=2），验证偏移量如何把两个 engine 映射到相邻 GPU。

用算例二（两台 4 卡机、每台放一个 DP engine）把同一个 Worker 的三套编号画在同一张图上：

```mermaid
flowchart TB
    subgraph M0["机器 0：DP engine 0，本机序号 i_dp=0，偏移 0"]
        direction LR
        subgraph S00["PP stage 0"]
            A0["global 0｜ℓ=0｜cuda:0｜TP组内0 PP组内0"]
            A1["global 1｜ℓ=1｜cuda:1｜TP组内1 PP组内0"]
        end
        subgraph S01["PP stage 1"]
            A2["global 2｜ℓ=2｜cuda:2｜TP组内0 PP组内1"]
            A3["global 3｜ℓ=3｜cuda:3｜TP组内1 PP组内1"]
        end
    end
    subgraph M1["机器 1：DP engine 1，本机序号 i_dp=0，偏移 0"]
        direction LR
        subgraph S10["PP stage 0"]
            B0["global 4｜ℓ=0｜cuda:0｜TP组内0 PP组内0"]
            B1["global 5｜ℓ=1｜cuda:1｜TP组内1 PP组内0"]
        end
        subgraph S11["PP stage 1"]
            B2["global 6｜ℓ=2｜cuda:2｜TP组内0 PP组内1"]
            B3["global 7｜ℓ=3｜cuda:3｜TP组内1 PP组内1"]
        end
    end
    M0 ~~~ M1
```

> **读图方法：** 先定位机器 1 的 `global 6`：它的 $\ell=2$、设备是 `cuda:2`、在 TP 组 `{6, 7}` 排第 0、在 PP 组 `{4, 6}` 排第 1。再对照机器 0 的 `global 2`：二者除了 global rank 不同，其余局部编号完全一样——这就是排查日志必须同时记 global rank 和组名的原因。

[源码] `vllm/config/parallel.py` - `ParallelConfig.get_local_gpu_index`

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker.init_device`

### 9.2.2 group 是 collective 的参与者集合

Collective 不是“向所有 GPU 广播”的模糊动作。每次 all-reduce、all-gather 或
all-to-all 都在一个明确 process group 内执行；参与者集合、调用顺序、张量 shape 或
dtype 不一致，都会导致 hang 或静默错误。

```mermaid
flowchart LR
    R0[global rank 0] --- T0[TP group 0]
    R1[global rank 1] --- T0
    R0 --- P0[PP group 0]
    R2[global rank 2] --- P0
    R0 --- D0[DP group 0]
    R4[global rank 4] --- D0
```

> **读图方法：** 同一个 `global rank 0` 同时属于多个不同通信组：和 rank 1 组成 TP 组、和 rank 2 组成 PP 组、和 rank 4 组成 DP 组。调用哪个 group，就只和那个组里的成员通信。

`GroupCoordinator` 同时维护：

- **CPU group**（通常基于 Gloo）：承担元数据或小对象通信；
- **device group**（通常基于 NCCL）：承担 GPU tensor collective；
- **可选 device communicator**：例如自定义 all-reduce 路径；
- **可选 message queue broadcaster**：用于执行器控制面。

这解释了为什么“Gloo 正常”不能证明 NCCL 正常，也解释了为何某些路径先在 CPU group 交换元数据，再在 device group 传输真正的 GPU tensor。

[源码] `vllm/distributed/parallel_state.py` - `GroupCoordinator`、`init_world_group`

### 9.2.3 常见通信原语

在进入具体并行实现前，先用一张速查表建立六种通信原语的输入输出直觉。

| 原语 | 输入与输出直觉 | 本章典型场景 |
|---|---|---|
| all-reduce | 每 rank 输入同 shape，所有 rank 得到规约结果 | Row Parallel partial sum、DP 状态同步 |
| all-gather | 每 rank 提供一片，所有 rank 得到拼接结果 | Column Parallel gather、DCP LSE 收集 |
| reduce-scatter | 先规约，再把结果切回各 rank | DCP attention 输出合并 |
| all-to-all | 每 rank 向每个 rank 发送不同片段 | EP token dispatch / combine、DCP A2A |
| broadcast | 一个 root 把相同内容发给组内成员 | Worker RPC、PP 末 stage 广播采样 token |
| send/recv | 一对 rank 点对点传输 | PP stage 间激活传递 |

---

## 9.3 从配置推导 rank 张量

> **本节先看：** 给定一组 `TP、PP、DP、PCP、DCP`，如何一步算出总 Worker 数、每个 Worker 的 global rank，以及所有 process group 的成员列表。

### 9.3.1 world size 公式与 `external_launcher` 特例

在 `ParallelConfig.__post_init__` 中，单个 DP engine 的 Worker 数与跨 DP 总 Worker 数定义为：

$$
W_{\mathrm{engine}}=\mathrm{TP}\times \mathrm{PP}\times \mathrm{PCP}
$$

$$
W_{\mathrm{all\_dp}}=\mathrm{TP}\times \mathrm{PP}\times \mathrm{PCP}\times \mathrm{DP}
$$

**白话：** 每多一个会新增进程的并行维度，Worker 数就乘上它的路数；DCP 不在乘积里，因为它复用已有的 rank（§9.3.4）。

**其中：** TP、PP、PCP、DP 是无单位正整数；$W_{\mathrm{engine}}$ 是一个 DP engine 内的 Worker 数（普通启动路径下即 `ParallelConfig.world_size`）；$W_{\mathrm{all\_dp}}$ 是跨所有 DP engine 的 Worker 总数，不含 API Server、EngineCore 等控制进程。

**怎么算出来：**

1. 一个 DP engine 内，Worker 按 PP、PCP、TP 三个轴展开成三维网格，总数为 $\mathrm{TP}\times\mathrm{PP}\times\mathrm{PCP}$；
2. DP 在最外层把整套 engine 复制 $\mathrm{DP}$ 份，因此总 Worker 数再乘 $\mathrm{DP}$。

算例：`TP=2, PP=2, PCP=1, DP=2` 时，$W_{\mathrm{engine}}=2\times2\times1=4$，$W_{\mathrm{all\_dp}}=4\times2=8$。若把 `PCP` 改为 2，两个数翻倍为 8 和 16；若把 `DCP` 改为 2，两个数不变。

**核对：** `ParallelConfig.__post_init__` 先计算 `world_size = PP × TP × PCP`，再在 `external_launcher` 下乘以 DP；属性 `world_size_across_dp` 返回 `world_size * data_parallel_size`（`vllm/config/parallel.py`）。随章教学代码 `ParallelTopology`（`examples/ch09_parallel_topology.py`）给出相同结果。

```mermaid
flowchart LR
    TP["TP = 2"] --> M1["× PP = 2"]
    M1 --> M2["× PCP = 1"]
    M2 --> WE["W_engine = 4：一个 DP engine 内的 Worker 数"]
    WE --> M3["× DP = 2"]
    M3 --> WA["W_all_dp = 8：所有 DP engine 的 Worker 总数"]
    DCP["DCP：复用已有 rank，不进入乘积"] -.-> WE
    EXT["external_launcher：world_size 字段已含 DP"] -.-> WA
```

> **读图方法：** 顺着实线从左到右把 TP、PP、PCP 相乘得 $W_{\mathrm{engine}}$，再乘 DP 得 $W_{\mathrm{all\_dp}}$。再看两条虚线：DCP 不改变 Worker 数量；`external_launcher` 下 `ParallelConfig.world_size` 字段本身就已并入 DP，不能再直接用 `world_size_across_dp` 当真实进程总数。

需要注意两个工程细节：

- **`external_launcher` 特例：** 外部启动器（如 `torchrun`）已拉起全部进程，`ParallelConfig.__post_init__` 会把 DP 直接乘进 `self.world_size`。例如 `TP=2, PP=1, PCP=1, DP=2` 使用 `external_launcher` 时，`world_size` 为 $2\times1\times1\times2=4$（真实进程数），此时若再读 `world_size_across_dp` 会得到 $4\times2=8$（把 DP 重复乘了一次）。
- **NUMA 绑定默认值：** `ParallelConfig.numa_bind` 默认为 `None`（满足多 NUMA、`numactl`、spawn 且 `mp`/`uni` 等条件时 best-effort 自动绑定）；显式设 `True` 或提供 `numa_bind_nodes` / `numa_bind_cpus` 列表时启用严格绑定（失败即报错），设 `False` 则关闭。

能写出乘积不代表任意组合都能跑：例如 PCP 虽允许与 PP、DP 组合，但仍须满足 MLA、DCP、speculation 与 CUDA Graph 的具体限制（§9.9.3）。

[源码] `vllm/config/parallel.py` - `ParallelConfig.__post_init__`、`ParallelConfig.world_size_across_dp`

### 9.3.2 rank 的逻辑布局是一个多维张量

`initialize_model_parallel` 把所有 ranks 排成一个五维张量：

```text
ExternalDP x DP x PP x PCP x TP
```

不考虑 ExternalDP 时，TP 是最内层、变化最快的维度。设 `TP=2, PP=2, PCP=1, DP=2`，8 个 global rank 排布如下：

| DP | PP | PCP | TP=0 | TP=1 |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 1 |
| 0 | 1 | 0 | 2 | 3 |
| 1 | 0 | 0 | 4 | 5 |
| 1 | 1 | 0 | 6 | 7 |

由此切出的各个通信组为：

```text
TP groups = [[0,1], [2,3], [4,5], [6,7]]
PP groups = [[0,2], [1,3], [4,6], [5,7]]
DP groups = [[0,4], [1,5], [2,6], [3,7]]
EP groups = [[0,1,4,5], [2,3,6,7]]
```

```mermaid
flowchart TB
    subgraph DP0[DP engine 0]
        subgraph S00[PP stage 0]
            R0[rank 0 TP0]
            R1[rank 1 TP1]
        end
        subgraph S01[PP stage 1]
            R2[rank 2 TP0]
            R3[rank 3 TP1]
        end
    end
    subgraph DP1[DP engine 1]
        subgraph S10[PP stage 0]
            R4[rank 4 TP0]
            R5[rank 5 TP1]
        end
        subgraph S11[PP stage 1]
            R6[rank 6 TP0]
            R7[rank 7 TP1]
        end
    end
    R0 ---|TP| R1
    R2 ---|TP| R3
    R4 ---|TP| R5
    R6 ---|TP| R7
    R0 -->|PP| R2
    R1 -->|PP| R3
    R4 -->|PP| R6
    R5 -->|PP| R7
    R0 -. DP peers .- R4
```

> **读图方法：** 第一遍看嵌套层级：最外层是两个 DP engine，中间是 PP stage 0/1，最内层是同 stage 里的两个 TP rank。第二遍追连线：横线是 TP 通信，竖向实线箭头是 PP 激活流向，虚线连接两个 DP engine 的对等 rank。

### 9.3.3 各 group 是对 rank 张量做切片或转置

只要画出多维 rank 张量，就能现场推导出任意 group，无需死记列表：

- **TP group**：固定 DP、PP、PCP，沿 TP 轴取一行。
- **PCP group**：固定 DP、PP、TP，沿 PCP 轴取一列。
- **PP group**：固定 DP、PCP、TP，沿 PP 轴取一列。
- **DP group**：固定 PP、PCP、TP，沿 DP 轴取一列。
- **EP group**：固定 PP，把 DP、PCP、TP 展平为一个专家并行组（仅 MoE 模型创建，dense 模型无 EP group）。

**白话：** 每个 Worker 有四个坐标（DP、PP、PCP、TP）；全局 rank 就是按“TP 变化最快”把四维坐标拉成一维编号；固定三个坐标、让第四个坐标走遍全部取值，拿到的就是对应的 group。

**其中：** $i_{\mathrm{dp}}$、$i_{\mathrm{pp}}$、$i_{\mathrm{pcp}}$、$i_{\mathrm{tp}}$ 是 Worker 在四个轴上的坐标（从 0 起，分别小于 $\mathrm{DP}$、$\mathrm{PP}$、$\mathrm{PCP}$、$\mathrm{TP}$）；$\mathrm{rank}$ 是无 ExternalDP 时的全局 rank：

$$
\mathrm{rank}=\bigl((i_{\mathrm{dp}}\,\mathrm{PP}+i_{\mathrm{pp}})\,\mathrm{PCP}+i_{\mathrm{pcp}}\bigr)\,\mathrm{TP}+i_{\mathrm{tp}}
$$

**怎么算出来：**

1. 行主序展平：TP 轴步长为 $1$，PCP 轴步长为 $\mathrm{TP}$，PP 轴步长为 $\mathrm{PCP}\times\mathrm{TP}$，DP 轴步长为 $\mathrm{PP}\times\mathrm{PCP}\times\mathrm{TP}=W_{\mathrm{engine}}$；把四个步长乘各自坐标相加即得上式；
2. 沿某轴切片时，组内相邻成员的 rank 间隔恰好等于该轴步长。

算例：`TP=2, PP=2, PCP=1, DP=2`，步长分别为 TP=1、PP=2、DP=4。坐标 $(1,1,0,0)$ 的 global rank 为 $((1\times2+1)\times1+0)\times2+0=6$。它所在 TP group 为 $\{6,7\}$（步长 1），PP group 为 $\{4,6\}$（步长 2），DP group 为 $\{2,6\}$（步长 4），EP group 固定 $i_{\mathrm{pp}}=1$ 得 $\{2,3,6,7\}$。

**核对：** `initialize_model_parallel` 在 `vllm/distributed/parallel_state.py` 中用五维 tensor `all_ranks` 依次切出 TP、DCP、PCP、PP、DP、EP 组，提供 `get_tp_group`、`get_pp_group`、`get_dp_group`、`get_pcp_group`、`get_dcp_group`、`get_ep_group` 访问入口；教学代码 `ParallelTopology.rank` 与 `groups`（`examples/ch09_parallel_topology.py`）与之完全一致。

### 9.3.4 DCP 复用现有进程

DCP 不增加 Worker 数量，而是在已有 TP / PCP ranks 上划分子组。合法性校验规则如下：

| 条件 | 合法的 DCP 取值 | 算例 |
|---|---|---|
| $\mathrm{PCP}=1$ | 必须整除 TP，即 $\mathrm{TP}\bmod\mathrm{DCP}=0$ | TP=8：DCP 可取 1、2、4、8；DCP=3 非法 |
| $\mathrm{PCP}>1$ | 只能取 $1$、$\mathrm{PCP}$、$\mathrm{TP}\times\mathrm{PCP}$ 三者之一 | TP=4、PCP=2：DCP 可取 1、2、8；DCP=4 非法 |

在 `initialize_model_parallel` 构造 DCP 组时，先交换 PCP 与 TP 维使 DCP 优先跨 PCP 再跨 TP，随后**按全局 rank 升序排序**每个组内的成员列表（`[sorted(x.tolist()) for x in group_ranks]`）。这是因为 `torch.distributed` 内部按升序全局 rank 为进程组分配组内序号；显式排序保证 `dcp_group.rank_in_group` 与 all-gather / all-to-all 输出的顺序严格对齐。

[源码] `vllm/config/parallel.py` - `ParallelConfig`（DCP 整除与 PCP 组合校验）

[源码] `vllm/distributed/parallel_state.py` - `initialize_model_parallel`、`get_dcp_group`

---

## 9.4 V1 的进程与对象拓扑

> **本节先看：** 新手常把“GPU 数”和“进程数”画等号。理清 API Server、EngineCore、Executor、Worker 四层边界，才能分清哪部分归单机调度、哪部分归多卡通信。

### 9.4.1 不要把 API、EngineCore 和 Worker 算成同一层

一个典型的 V1 多进程部署分层如下：

```mermaid
flowchart LR
    C[Client] --> API[API Server / AsyncLLM]
    API --> EC[EngineCore process]
    EC --> EX[Executor]
    EX --> W0[Worker rank 0]
    EX --> W1[Worker rank 1]
    W0 <--> W1
```

> **读图方法：** 从左到右按职责分层：API 层管 HTTP/流式协议，EngineCore 管调度与 KV 账本，Executor 管把一次调用广播给全部 Worker，最右边的 Worker 才真正绑定 GPU 并通过 NCCL 互联。

- **API 层**：负责协议解析、tokenization、detokenization 与流式响应。
- **EngineCore**：持有 `Scheduler`、`KVCacheManager` 和请求状态。
- **Executor**：把 EngineCore 的一次逻辑调用分发到所有相关 Worker ranks。
- **Worker**：绑定具体 GPU，持有模型权重分片、KV Cache 张量和 `GPUModelRunner`。

因此“8 张卡就是 8 个进程”并不成立：API Server、EngineCore、DPCoordinator 或 Ray actor 都可能是独立进程；真正按并行度公式算出来的是 GPU Worker 数。

### 9.4.2 TP/PP/PCP 扩展一个 EngineCore 下的 Worker group

TP、PP、PCP 共同服务于**同一个 EngineCore** 的一批请求。Scheduler 做出一次调度决策后，Executor 必须把同一份 `SchedulerOutput` 按一致顺序交给所有相关 ranks，否则模型内的 collective 无法配对。

### 9.4.3 DP 增加完整的 EngineCore

普通 DP 中，每个 DP engine 拥有独立的一整套状态：Scheduler 队列、`KVCacheManager`、各自的 `TP×PP×PCP` Worker group 以及请求执行进度。

```mermaid
flowchart TB
    API[AsyncLLM / DP client]
    API -->|request A| E0[EngineCore DP0]
    API -->|request B| E1[EngineCore DP1]
    E0 --> S0[Scheduler + KV state]
    E1 --> S1[Scheduler + KV state]
    E0 --> G0[Worker group 0]
    E1 --> G1[Worker group 1]
```

> **读图方法：** 请求 A 和请求 B 在进入 EngineCore 之前就被分流；每个 DP engine 下方都有独立的调度器、KV Cache 和 Worker 组，彼此不共享块表。

这就是为什么把请求从 DP0 迁到 DP1 不是“改一个路由指针”：它的 Scheduler 状态和 KV blocks 都不在 DP1 上。

### 9.4.4 dense DP 与 MoE DP 的同步边界不同

Dense 模型的 DP engines 可以各自独立推进。启用跨 DP 的 EP 后，来自不同 DP engines 的 workers 共同组成同一个 EP group；只要任意 DP engine 进入 MoE all-to-all，其余空闲 engine 也必须通过 dummy batch 同步参与，否则集体通信会死锁（§9.7.5）。

---

## 9.5 Tensor Parallel：切一层，而不是切请求

> **本节先看：** TP 把单个线性层的矩阵切到多张卡上算同一批请求。掌握 Column Parallel（按列切）和 Row Parallel（按行切）的矩阵代数，就掌握了 TP 为什么在这里 gather、在那里 reduce。

### 9.5.1 Column Parallel Linear

对线性层 $Y = X A + b$，把权重沿输出维（列）切成 $\mathrm{TP}$ 份：

$$
A=[A_0,A_1,\ldots,A_{\mathrm{TP}-1}]
$$

每个 TP rank 持有完整的输入 $X$ 和自己那几列权重，独立算出输出的一部分列：

$$
Y_i=XA_i+b_i
$$

**白话：** 输出的每一列只依赖权重的同一列。按列切开后，各 rank 各自相乘、加各自那段偏置，算的时候完全不需要通信。

**其中：** `X:[T,D_in]`、`A:[D_in,D_out]`、`b:[D_out]`，$T$ 是本步 token 数，$D_{\mathrm{in}}$、$D_{\mathrm{out}}$ 是输入输出宽度（$D_{\mathrm{out}}$ 能被 $\mathrm{TP}$ 整除），$i=0,\ldots,\mathrm{TP}-1$ 是 TP rank。切分后 `A_i:[D_in,D_out/TP]`、`b_i:[D_out/TP]`、`Y_i:[T,D_out/TP]`。

**怎么算出来：**

1. 矩阵乘的第 $j$ 列只用到 $A$ 的第 $j$ 列，分块乘法满足 $XA=[XA_0,\ldots,XA_{\mathrm{TP}-1}]$；
2. 偏置逐列相加，因此按同样列范围切出 $b_i$，每个 rank 算 $Y_i=XA_i+b_i$。

算例（$\mathrm{TP}=2$）：$X=[1,2]$（`[1,2]`），$A=\begin{bmatrix}1&2&3&4\\5&6&7&8\end{bmatrix}$（`[2,4]`），$b=[1,1,1,1]$。完整结果 $XA+b=[12,15,18,21]$。切分后 rank 0 用前两列算 $[11,14]+[1,1]=[12,15]$，rank 1 用后两列算 $[17,20]+[1,1]=[18,21]$，两块拼接恰为 $[12,15,18,21]$。

如果下一层直接消费分片输出（如紧接 Row Parallel），就无需通信；若调用方需要完整 hidden states，则沿最后一维执行 all-gather：

$$
Y=\operatorname{concat}(Y_0,Y_1,\ldots,Y_{\mathrm{TP}-1})
$$

**白话：** all-gather 把各 rank 手里的列块按序号拼接，使每个 rank 都拿到完整的 `[T,D_out]`。

**其中：** $Y_i$ 形状为 `[T,D_out/TP]`，拼接后 $Y$ 形状为 `[T,D_out]`。

**怎么算出来：** 上例中 rank 0 的 `[12,15]` 与 rank 1 的 `[18,21]` 沿列拼接得 `[12,15,18,21]`，列数 $2\times(4/2)=4$。

**核对：** `ColumnParallelLinear`（`vllm/model_executor/layers/linear.py`）默认 `gather_output=False`，仅在 `gather_output=True` 且 `tp_size > 1` 时调用 `tensor_model_parallel_all_gather`（`vllm/distributed/communication_op.py`）；教学代码 `column_parallel_linear` 与 `all_gather_columns`（`examples/ch09_parallel_topology.py`）实现同一规则。

```mermaid
flowchart LR
    X[完整输入 X] --> R0[rank 0: X A0]
    X --> R1[rank 1: X A1]
    R0 --> G[可选 all-gather / concat]
    R1 --> G
    G --> Y[完整输出 Y]
```

> **读图方法：** 输入 $X$ 在各 rank 上是完整的，权重被切成列块 $A_0, A_1$；末尾的 all-gather 是可选的，只有下游不接受分片输出时才触发。

### 9.5.2 Row Parallel Linear

把权重沿输入维（行）切分，同时输入 $X$ 已按列切分：

$$
\begin{aligned}
A &= \begin{bmatrix} A_0 \\ A_1 \\ \vdots \\ A_{\mathrm{TP}-1} \end{bmatrix},\\
X &= [X_0,X_1,\ldots,X_{\mathrm{TP}-1}].
\end{aligned}
$$

每个 rank 只算出一份部分和（partial output）：

$$
Y^{\mathrm{part}}_i=X_iA_i
$$

再通过求和式 all-reduce 得到最终输出：

$$
Y=\sum_{i=0}^{\mathrm{TP}-1} Y^{\mathrm{part}}_i+b
$$

**白话：** 输入维被切开后，每个 rank 只完成了点积求和的一段，算出来的 `Y^part_i` 形状已经是最终形状，但数值不完整；必须把各 rank 的部分和**相加**，绝不能拼接。

**其中：** `X_i:[T,D_in/TP]`、`A_i:[D_in/TP,D_out]`，因此 `Y^part_i:[T,D_out]` 与 `Y` 同形；$b$ 形状 `[D_out]`，全局只加一次。

**怎么算出来：**

1. 矩阵乘本质是对共享维度 $k$ 求和：$Y[t,j]=\sum_k X[t,k]A[k,j]$；
2. 把 $k$ 拆成 $\mathrm{TP}$ 段，各 rank 算出自己那段的和 $Y^{\mathrm{part}}_i=X_iA_i$，再全部相加即得 $XA$；
3. 偏置 $b$ 只在 rank 0 加入（若 `skip_bias_add=False`），否则会被加 $\mathrm{TP}$ 次。

算例（$\mathrm{TP}=2$）：$X=[1,2]$、$A=\begin{bmatrix}3\\4\end{bmatrix}$、$b=[1]$，完整结果 $1\times3+2\times4+1=12$。切分后 rank 0 算 $1\times3=3$ 并加偏置得 $4$，rank 1 算 $2\times4=8$ 不加偏置，all-reduce 求和 $4+8=12$；若每个 rank 都加偏置会错成 $13$，若拼接会错成 `[3,8]`。

**核对：** `RowParallelLinear.forward`（`vllm/model_executor/layers/linear.py`）用 `bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias` 避免重复加偏置，并在 `reduce_results=True` 且 `tp_size > 1` 时做 all-reduce；若 `skip_bias_add=True`，偏置会单独返回给调用方在规约后融合。教学代码见 `row_parallel_linear` 与 `all_reduce_sum`。

```mermaid
flowchart LR
    X0[rank 0 输入 X0] --> M0[X0 A0]
    X1[rank 1 输入 X1] --> M1[X1 A1]
    M0 --> AR[all-reduce sum]
    M1 --> AR
    AR --> Y[每个 rank 得到完整 Y]
```

> **读图方法：** 与 Column Parallel 对照来看：这里的输入 $X_0, X_1$ 是分片的，矩阵乘之后每个 rank 得到同形部分和，必须经 `all-reduce sum` 汇总成完整输出 $Y$。

### 9.5.3 为什么 Attention 和 MLP 常把 Column 与 Row 配对

在基础 dense TP 路径（例如无额外上下文并行和 SP 特例的 `LlamaAttention` 与 `LlamaMLP`）中：

- **Attention**：QKV 投影用 Column Parallel 按 head 切分，每个 rank 本地做自己那批 heads 的 attention，再由 Row Parallel 的 `o_proj` 做一次 all-reduce 合并；
- **MLP**：`gate_up_proj` 用 Column Parallel 扩展中间维，各 rank 本地做 SiLU 门控，再由 Row Parallel 的 `down_proj` 做一次 all-reduce 合并。

```mermaid
flowchart LR
    X[replicated X] --> C[Column Parallel]
    C --> A[sharded activation]
    A --> R[Row Parallel]
    R --> Y[all-reduced Y]
```

> **读图方法：** 中间激活保持分片状态直接穿过逐元素算子或本地 attention，省掉了中间的“先 gather 再 split”。

在这类基础 dense 层里，两个默认 `RowParallelLinear` 端点各做一次 all-reduce。但不要把它泛化成“所有 Transformer 层严格只有两次通信”：DCP、MoE 或其他并行布局会改变通信形态。

[源码] `vllm/model_executor/models/llama.py` - `LlamaAttention`、`LlamaMLP`

[源码] `vllm/model_executor/layers/linear.py` - `ColumnParallelLinear`、`RowParallelLinear`

### 9.5.4 权重加载也必须理解 shard 语义

Checkpoint 通常存的是完整权重或打包权重（如 QKV、gate+up）。各 TP layer 的 `weight_loader` 会按当前 TP rank 和切分维度只拷贝本地片段。遇到加载 shape 报错时，同时核对五项：checkpoint 原始 shape、本地参数 shape、切分维度与 shard id、是否 packed projection，以及量化是否改变物理布局。

[源码] `vllm/model_executor/layers/linear.py` - `ColumnParallelLinear.weight_loader`、`RowParallelLinear.weight_loader`

### 9.5.5 TP 为什么可能更慢

用粗略教学模型拆解一层 TP 的耗时：

$$
\Delta t_{\mathrm{layer}}(\mathrm{TP})\approx \frac{\Delta t_{\mathrm{compute}}(1)}{\mathrm{TP}}+\Delta t_{\mathrm{collective}}(\mathrm{TP})+\Delta t_{\mathrm{imbalance}}
$$

**白话：** TP 路并行时，一层耗时 = 被摊薄的计算时间 + 摊不薄的通信时间 + 等最慢 rank 的时间。当计算本来就很小时，通信固定开销会盖过加速收益。

**其中：** $\Delta t_{\mathrm{layer}}(\mathrm{TP})$ 是 TP 路时单层耗时；$\Delta t_{\mathrm{compute}}(1)$ 是单卡计算耗时；$\Delta t_{\mathrm{collective}}(\mathrm{TP})$ 是本层所有 collective 总耗时；$\Delta t_{\mathrm{imbalance}}\ge 0$ 是负载不均等待；单位均为 ms 或 s。

**怎么算出来：** 理想下计算量按 $1/\mathrm{TP}$ 缩小，而 collective 的启动延迟与各 rank 等待不能被 $\mathrm{TP}$ 摊薄，三项相加得一层耗时。

算例（教学数字，$\mathrm{TP}=2$，$\Delta t_{\mathrm{collective}}(2)=0.1\ \mathrm{ms}$，$\Delta t_{\mathrm{imbalance}}=0.02\ \mathrm{ms}$）：
- 大 batch（$\Delta t_{\mathrm{compute}}(1)=1.0\ \mathrm{ms}$）：$\Delta t_{\mathrm{layer}}(2)\approx 1.0/2+0.1+0.02=0.62\ \mathrm{ms}$，快约 1.6 倍；
- 小 batch decode（$\Delta t_{\mathrm{compute}}(1)=0.1\ \mathrm{ms}$）：$\Delta t_{\mathrm{layer}}(2)\approx 0.1/2+0.1+0.02=0.17\ \mathrm{ms}$，反而比单卡慢。

**核对：** 这是估算模型（与 §9.14.1 的 alpha-beta 模型同源），真实占比需用 profiler 实测。PCIe、跨 NUMA 或跨节点互联会进一步放大 $\Delta t_{\mathrm{collective}}$，因此“小 batch 下 TP=2 比单卡慢”完全可能是正常现象。

---

## 9.6 Pipeline Parallel：按层切模型

> **本节先看：** PP 把模型的 Transformer 层按段分给不同 GPU（称为 stage），只把层间激活交给下一段。重点理解四件事：层怎么切、非本地层怎么跳过、激活怎么高效传给下一个 stage（Copy Engine 与 NCCL 两套传输），以及为什么需要把采样结果广播回前面的 stage。

### 9.6.1 layer partition 的真实规则

`vllm/distributed/utils.py` 的 `get_pp_indices` 负责默认层划分：先平均分，再把余数从**倒数第二个 stage** 向前逐个各加一层，最后一个 stage 不领余数（因为它还要承担最终 norm、logits 与 sampling）。显式设置 `VLLM_PP_LAYER_PARTITION` 时则走自定义划分。

**白话：** 先均分，除不尽的层从倒数第二个 stage 往前补，让最忙的末 stage 少背一层。

**其中：** $L$ 是总层数，$\mathrm{PP}$ 是 stage 数（从 0 编号）；`partitions` 是各 stage 层数列表，stage 区间为左闭右开 $[\mathrm{start},\mathrm{end})$。

**怎么算出来：**

1. 每 stage 先拿基数 $\lfloor L/\mathrm{PP}\rfloor$ 层；
2. 设余数 $L\bmod\mathrm{PP}$，依次给 `partitions[-2]`、`partitions[-3]`……各加 1 层；
3. 对层数列表做前缀和得到各 stage 的 $[\mathrm{start},\mathrm{end})$ 区间。

算例一：$L=10, \mathrm{PP}=3$：基数 3、余数 1，加到 `partitions[-2]`（stage 1），得层数 `[3, 4, 3]`，区间为 `[0,3)`、`[3,7)`、`[7,10)`（不同于按 $\lceil10/3\rceil=4$ 手算出的 `[0,4), [4,8), [8,10)`）。

算例二：$L=12, \mathrm{PP}=5$：基数 2、余数 2，加到 stage 3 和 stage 2，得层数 `[2, 2, 3, 3, 2]`。

**核对：** 见 `get_pp_indices`（`vllm/distributed/utils.py`）与测试 `tests/distributed/test_pipeline_partition.py`；教学代码 `pipeline_partitions`（`examples/ch09_parallel_topology.py`）实现同一算法。

### 9.6.2 `PPMissingLayer` 表达“不归本 rank 所有”

`make_layers` 只在本 stage 负责的层区间内实例化真实 Transformer 层，其余位置用 `PPMissingLayer` 占位；权重加载时 `is_pp_missing_parameter` 会跳过非本 stage 参数。这样各 rank 的 Python 模型骨架一致，但真实参数只落在所属 stage 上。

```mermaid
flowchart TB
    F[完整 10 层模型定义]
    F --> S0[stage 0: layer 0..2]
    F --> S1[stage 1: layer 3..6]
    F --> S2[stage 2: layer 7..9]
    S0 --> M0[其他位置 PPMissingLayer]
    S1 --> M1[其他位置 PPMissingLayer]
    S2 --> M2[其他位置 PPMissingLayer]
```

> **读图方法：** 每个 stage 都从同一份 10 层模型代码构造，但只有落在自己区间内的层真正分配参数和 KV Cache，其余层为空壳占位。

[源码] `vllm/model_executor/models/utils.py` - `PPMissingLayer`、`make_layers`、`is_pp_missing_parameter`

### 9.6.3 首 stage 和末 stage 承担不同职责

以 `LlamaModel`（`vllm/model_executor/models/llama.py`）为例，不同 stage 的输入输出契约不同：

- **首 stage（`is_first_rank`）**：对 `input_ids` 做 token embedding 查表（`embed_tokens` 模块在 `tie_word_embeddings` 或投机解码需要目标 embedding 时也会建在末 stage，其余 rank 放 `PPMissingLayer`）；
- **非首 stage**：从上游传来的 `IntermediateTensors` 取出 hidden states 和 residual；
- **非末 stage**：跑完本地层后返回 `IntermediateTensors` 交给下一 stage；
- **末 stage（`is_last_rank`）**：执行最终 norm、计算 logits 并采样。

### 9.6.4 PP 传输层：`PPTransport`、`NcclTransport` 与 `CopyEngineTransport`

Worker 不再直接调用底层的点对点 NCCL 接口，而是通过统一的传输抽象 `PPTransport`（`vllm/distributed/pp_transport/__init__.py`）在相邻 stage 间搬运 `IntermediateTensors`：

- **创建时机**：`Worker.load_model` 加载完模型后调用 `create_pp_transport(vllm_config, model_runner.intermediate_tensors, model_runner.pp_handler)`（`PP=1` 时返回 `None`），让后续显存 profiling 把传输缓冲区也计入开销。
- **单步执行**：`Worker.execute_model` 按三步驱动传输：
  1. 步首调用 `self._pp_transport.wait_sends()`，确保上一步发往下一 stage 的缓冲区不再被读取；
  2. 非首 stage 且有 token 要算时，调用 `self._pp_transport.recv(get_pp_group())` 拿到一个 `AsyncIntermediateTensors`——它把等待通信和拷贝包装在 `wait_for_comm()` 里，直到首次读取 `.tensors` 才触发同步，从而让本步的输入准备工作与网络传输重叠；
  3. 非末 stage 算完本地层拿到 `IntermediateTensors` 后，调用 `self._pp_transport.send(output.tensors, get_pp_group())` 发给下一 stage。

```mermaid
sequenceDiagram
    participant S0 as PP stage 0
    participant T as PPTransport (CopyEngine / NCCL)
    participant S1 as PP stage 1
    participant S2 as PP stage 2
    S1->>T: recv() 返回延迟等待的 AsyncIntermediateTensors
    S0->>S0: wait_sends() 并执行本地 layers
    S0->>T: send(IntermediateTensors)
    T-->>S1: 首次访问 .tensors 时 wait_for_comm()
    S1->>S1: 执行本地 layers
    S1->>T: send(IntermediateTensors)
    T-->>S2: 接收并准备输入
    S2->>S2: norm、logits 与 sampling
```

> **读图方法：** 第一遍沿实线看激活如何经 `PPTransport` 从 stage 0 流向 stage 2；第二遍注意 `S1` 顶部的 `recv()`——它返回一个延迟同步的包装对象，让 stage 1 的前期准备不必一开始就干等 stage 0。

`create_pp_transport` 根据环境变量 `VLLM_PP_TRANSPORT`（可选 `"auto"`、`"nccl"`、`"copy_engine"`，默认 `"auto"`）在两种具体传输之间做全组一致的选择：

1. **`CopyEngineTransport`**（`vllm/distributed/pp_transport/copy_engine.py`）：面向同一 NVLink 域内的 GPU（单机通过 CUDA/HIP IPC，跨机 NVLink 如 GB200/GB300 通过 CUDA FABRIC 句柄）。每个 stage 共享带 `full` / `empty` 标志位的接收缓冲区，在独立流上用 GPU 硬件 Copy Engine 做点对点拷贝并用 GPU stream memory ops 写标志，**既不占 SM 算力，也不让 CPU 阻塞等待**。在 CUDA 上它还会把末 stage 的采样/draft 广播一并接管为 `CopyEngineBroadcast`，避免非末 stage 等待 NCCL 广播时占着 SM。`"auto"` 模式下 CUDA 只要所有 rank 满足条件就自动启用，否则全组回退到 NCCL；ROCm 上 SDMA copy engine（`vllm/distributed/pp_transport/rocm_sdma.py`）默认按需开启（`"auto"` 保持 NCCL，设 `VLLM_PP_TRANSPORT=copy_engine` 启用）。
2. **`NcclTransport`**（`vllm/distributed/pp_transport/__init__.py`）：基于 `pp_group.isend_tensor_dict` / `irecv_tensor_dict`，元数据经 CPU group，张量经 device group。它把 `all_gather_group` 设为 `get_tp_group()`：
   - 对已经按 TP 分片的序列并行张量（`IntermediateTensorSpec.sequence_parallel=True`），在对应 TP rank 之间整块直传，不再切分；
   - 对在发送侧 TP ranks 上完全相同的副本张量（元素数能被 $\mathrm{TP}$ 整除），每个 TP rank 只发 $1/\mathrm{TP}$ 片，接收侧再在 TP group 内 all-gather 拼回完整张量。

**算一算：`NcclTransport` 切片发送省了多少跨 stage 字节。**

**白话：** 发送侧各 TP rank 手里的副本张量一模一样，与其每人发整份给下一 stage，不如每人只发 $1/\mathrm{TP}$，下一 stage 收齐后再在节点内 TP 组拼回去。

**其中：** $M_{\mathrm{payload}}$ 是单个张量的字节数，$\mathrm{TP}$ 是 TP 路数。

**怎么算出来：** 不切片时跨 stage 共传 $\mathrm{TP}\times M_{\mathrm{payload}}$ 字节；切片后每个 rank 只发 $M_{\mathrm{payload}}/\mathrm{TP}$，跨 stage 总字节降到 $M_{\mathrm{payload}}$（原来的 $1/\mathrm{TP}$），代价是接收侧多一次 TP 内 all-gather。算例：`[T,D]` 取 $T=1024, D=4096$、bf16（$b_{\mathrm{elem}}=2$），$M_{\mathrm{payload}}=1024\times4096\times2=8\ \mathrm{MiB}$。$\mathrm{TP}=4$ 时不切片跨 stage 传 $32\ \mathrm{MiB}$，切片后每 rank 传 $2\ \mathrm{MiB}$、合计 $8\ \mathrm{MiB}$。

**核对：** 见 `NcclTransport.send`/`recv`（`vllm/distributed/pp_transport/__init__.py`）、`GroupCoordinator.isend_tensor_dict`/`irecv_tensor_dict`/`_should_use_all_gather`（`vllm/distributed/parallel_state.py`）以及 `CopyEngineTransport`（`vllm/distributed/pp_transport/copy_engine.py`）。

[源码] `vllm/distributed/pp_transport/__init__.py` - `PPTransport`、`NcclTransport`、`AsyncIntermediateTensors`、`IntermediateTensorSpec`、`create_pp_transport`

[源码] `vllm/distributed/pp_transport/copy_engine.py` - `CopyEngineTransport`、`CopyEngineBroadcast`

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker.load_model`、`Worker.execute_model`

[测试] `tests/distributed/test_pp_transport.py` - `test_copy_engine_pp2`、`test_nccl_tp2_pp2`

### 9.6.5 异步 send 的 buffer 生命周期

`send` 返回只代表传输已经提交，不代表对端已经收完数据：

- `NcclTransport` 保存本次发送的 `send_work` 句柄，在下一步 `Worker.execute_model` 入口调用 `wait_sends()` 等待完成，防止新一轮 forward 覆盖仍在读取的张量；
- `CopyEngineTransport` 把待发送数据先拷贝到发送侧专用缓冲区，由 `peer_done` 事件保证上一次 peer copy 完成后才重新装填，并由接收侧拷完后回写到发送侧缓冲区的 `empty >= seq - 1` 标志保证对端接收区已腾空。

```mermaid
sequenceDiagram
    participant B as local buffer
    participant N as PPTransport
    B->>N: step N send
    Note over B,N: buffer remains in-flight
    N-->>B: wait_sends / peer_done & empty flag
    B->>B: step N+1 may safely reuse buffer
```

> **读图方法：** 记住一个所有权规则：只要传输完成信号还没回到发送侧，本地 buffer 就仍属于传输层，下一步绝不能提前覆写，否则会出现偶发输出乱码。

### 9.6.6 为什么所有 rank 都执行，但只有一个 rank 返回结果

一次 PP+TP forward 需要全部 ranks 参与，但最终的 `ModelRunnerOutput` 只需一个代表 rank 返回给 EngineCore。`MultiprocExecutor._get_output_rank` 约定选择**最后一个 PP stage 里 PCP=0、TP=0 的 Worker**：

$$
\mathrm{rank}_{\mathrm{out}}=W_{\mathrm{engine}}-\mathrm{TP}\times\mathrm{PCP}
$$

**白话：** 最后一个 PP stage 占着编号末尾的 $\mathrm{TP}\times\mathrm{PCP}$ 个 Worker，这个 stage 里的第一个 Worker 就是默认回报结果的代表。

**其中：** $W_{\mathrm{engine}}=\mathrm{TP}\times\mathrm{PP}\times\mathrm{PCP}$（§9.3.1），$\mathrm{rank}_{\mathrm{out}}$ 是 engine 内序号（不是 DP 全局 rank），均为无单位整数。

**怎么算出来：** 按 PP、PCP、TP 行主序排号，每个 PP stage 占 $\mathrm{TP}\times\mathrm{PCP}$ 个连续编号，末 stage 起点就是总数减去一个 stage 的宽度。

- 算例一（`TP=8, PP=4, PCP=1`）：$W_{\mathrm{engine}}=32$，$\mathrm{rank}_{\mathrm{out}}=32-8=24$（stage 3 的第一个 Worker）。
- 算例二（`TP=2, PP=2, PCP=2`）：$W_{\mathrm{engine}}=8$，$\mathrm{rank}_{\mathrm{out}}=8-4=4$（stage 1 的 PCP 0、TP 0）。

注意这只是默认结果回传约定，不代表只有它做计算或采样：启用 batch-sharded sampling 时，不同 TP rank 会并行采样各自负责的请求再汇合；启用 KV/encoder connector 聚合器时，Executor 也可能收集多个 rank 的回复。

**核对：** 见 `MultiprocExecutor._get_output_rank`（`vllm/v1/executor/multiproc_executor.py`）。

### 9.6.7 进阶：TP 分片采样与 PP 采样结果广播

> **本节先看：** 第一次读本章可以先跳过本小节。它解决两个高频进阶问题：TP 下怎样把采样工作分摊给各个 TP rank（含投机解码），以及 PP 下末 stage 采完的 token 怎样可靠地广播回前面的 stage。

**一、TP 上的 batch-sharded sampling 与自适应验证**

开启 `--enable-batch-sharded-sampling` 后，不同 TP rank 各自负责一部分请求的 logits 计算与采样，再汇总结果。启动校验（`VllmConfig._validate_batch_sharded_sampling`）要求 `TP > 1`、`max_num_seqs >= TP`、`max_logprobs >= 0`、`return_sampling_mask` 关闭，且 LoRA 未作用于 `lm_head`。

为了不经通信就让所有 TP rank 算出同一份分片计划，每个请求按 batch 内位置 $i$ 轮转分配给 owner rank $i\bmod\mathrm{TP}$（落在 owner 本地缓存的第 $\lfloor i/\mathrm{TP}\rfloor$ 行，每 rank 分配 $\lceil\mathtt{max\_num\_reqs}/\mathrm{TP}\rceil$ 行，由 `DraftLogitsCache` 与 `shard_owners`/`shard_rows` 管理；PCP 开启时因 draft 同步按全局槽位索引，会关闭分片 draft logits 缓存）。

当同时开启自适应验证（`AdaptiveVerificationManager`，打开 `copy_admitted_drafts_to_host`）时，GPU 上实际接纳的 draft 数可能少于调度上限，因此每个请求实际参与采样的 logits 行数为：

$$
N_{\mathrm{row},i}=N_{\mathrm{sch},i}-N_{\mathrm{drf},i}+N_{\mathrm{acc},i}
$$

**白话：** 先按调度上限给请求预留 logits 行，再把没被自适应验证接纳的 draft 行扣掉，就是真正参与采样的行数。

**其中：** $i$ 是请求在 batch 内的位置；$N_{\mathrm{sch},i}$ 是调度时预留的 logits 行数（通常为 $N_{\mathrm{drf},i}+1$，注意它**不等于**第 04 章的调度 token 数 $N_{\mathrm{scheduled}}$）；$N_{\mathrm{drf},i}$ 是调度带的 draft 数；$N_{\mathrm{acc},i}$ 是实际接纳的 draft 数（$0\le N_{\mathrm{acc},i}\le N_{\mathrm{drf},i}$）；未开自适应验证时 $N_{\mathrm{acc},i}=N_{\mathrm{drf},i}$，退化为 $N_{\mathrm{row},i}=N_{\mathrm{sch},i}$。

**怎么算出来：** 被拒的 draft 数是 $N_{\mathrm{drf},i}-N_{\mathrm{acc},i}$，从预留行数减去它即得上式。算例：3 个请求各带 $N_{\mathrm{drf},i}=3$（$N_{\mathrm{sch},i}=4$），实际接纳 $(3,1,0)$，则实际行数 $N_{\mathrm{row}}=(4,2,1)$、合计 7 行；$\mathrm{TP}=2$ 时请求 $0,1,2$ 归属 rank $0,1,0$，rank 0 处理 $4+1=5$ 行，rank 1 处理 2 行。

**核对：** 见 `BatchSharder.shard_sampler_inputs`、`shard_owners`、`shard_rows`（`vllm/v1/worker/gpu/sample/batch_shard.py`）、`AdaptiveVerificationManager`（`vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`）和 `DraftLogitsCache`（`vllm/v1/worker/gpu/spec_decode/draft_logits.py`）。

**二、PP 末 stage 的 sampled token / draft 广播**

PP 里只有末 stage 采样，其他 stage 必须拿到上一步采出的 token（以及投机解码的 draft）才能准备下一步输入。`PPHandler`（`vllm/v1/worker/gpu/pp_utils.py`）在独立 `broadcast_stream` 上通过 `PPBroadcast` 抽象完成广播：默认初始化为基于专用 sibling NCCL 组的 `NcclBroadcast`；如果 `create_pp_transport` 启用了 CUDA `CopyEngineTransport`，则自动替换为零 SM 占用的 `CopyEngineBroadcast`。

广播的两端必须严格配对：

- **是否跳过整步广播**：发送端 `broadcast` 与接收端 `receive` 都用 `compute_need_sampled_mask(input_batch)` 判断本步有没有请求在下一步需要采样结果；全不需要时两端同时跳过（`sampled_tokens_broadcast = False`）。
- **动态广播宽度**：当步 `num_draft_tokens > 0` 时宽度为 `max_sample_len = num_speculative_steps + 1`，否则只广播 1 列（`PPHandler._sample_len`）。例如投机步数 $k=3$、batch 有 8 个请求时，有 draft 的一步 `sampled_tokens`（int64）传 $8\times4\times8=256\ \mathrm{byte}$，无 draft 时只需 $8\times1\times8=64\ \mathrm{byte}$；`counts`（`num_sampled` 与 `num_rejected`，int32）固定为 `[2, num_reqs]`。
- **draft 广播成对开关**：仅当 `num_spec_tokens > 0` 且本步确实广播了 sampled tokens 时发送 `broadcast_drafts`，接收端用同一条件传 `recv_drafts`，收到的结果在 $\mathrm{PP}$ 步后由 `get_prev_sampled_outputs` 消费并交由 `postprocess_sampled` 统一写回请求状态。

```mermaid
sequenceDiagram
    participant L as 末 PP stage（采样）
    participant G as PPBroadcast (CopyEngine / NCCL)
    participant F as 非末 PP stage
    L->>L: sample 得到 sampled_tokens、num_sampled、num_rejected
    alt compute_need_sampled_mask 为 None（两端同一条件）
        Note over L,F: 整步跳过广播，sampled_tokens_broadcast = False
    else 存在后续步需要的采样结果
        L->>G: broadcast sampled_tokens（宽度 = _sample_len）与 counts
        F->>G: receive 同宽度 sampled_tokens 与 counts
        alt num_spec_tokens > 0（且 sampled_tokens_broadcast 为真）
            L->>G: broadcast_drafts
            F->>G: receive draft_tokens（recv_drafts=True）
        else 本步无 draft
            Note over L,F: 两端都跳过 draft 广播
        end
    end
    F->>F: PP 步后经 get_prev_sampled_outputs 消费并写回状态
```

> **读图方法：** 第一遍看最外层 `alt`（整步要不要广播），第二遍看内层 `alt`（要不要额外广播 draft）。核心原则只有一条：发送端与接收端的“是否参与”和“张量形状”必须由完全一致的确定性条件算出。

[源码] `vllm/v1/worker/gpu/pp_utils.py` - `PPHandler`、`PPHandler._sample_len`、`PPHandler.receive`、`PPHandler.broadcast`、`PPHandler.broadcast_drafts`

[源码] `vllm/distributed/pp_transport/__init__.py` - `PPBroadcast`、`NcclBroadcast`

[源码] `vllm/config/vllm.py` - `VllmConfig._validate_batch_sharded_sampling`

### 9.6.8 PP 的气泡

若流水线中只有一个 microbatch，各 stage 只能串行接力，大部分时间都在空等：

```text
time ->   0     1     2     3     4
stage 0  [A0]  idle  idle
stage 1  idle  [A1]  idle
stage 2  idle  idle  [A2]
```

**白话：** 画一张“stage × 时间槽”格子表，忙的格子占比就是利用率，剩下的就是气泡。

**其中：** 假设 3 个 stage、每 batch 在每 stage 耗时 1 个时间槽且不计传输开销。

**怎么算出来：** 1 个 batch 共占 3 个时间槽（$3\times3=9$ 格），仅 3 格在忙，利用率 $1/3$、气泡占 $2/3$；连续送入 4 个 batch 共需 $4+2=6$ 个时间槽（$3\times6=18$ 格），12 格在忙，利用率升至 $2/3$。

**核对：** 这是理想计数模型；真实气泡取决于各 stage 耗时均衡度与传输时间，需用 profiler 实测。增加流水线在途 batch（batch queue）能压缩气泡，但会增加在途状态、KV 确认边界与异常恢复复杂度。

---

## 9.7 Data Parallel：复制执行状态，切分请求

> **本节先看：** DP 的本质是“多份独立引擎副本并行接单”。前半部分看请求怎样选 engine（路由与负载分数），后半部分看 MoE wide EP 下各 DP engine 怎样在波次、batch 形状与状态上保持同步。

### 9.7.1 DP 的 ownership

普通 DP engine 持有一份完整模型逻辑（内部可继续组合 TP/PP/PCP）。请求一旦进入某个 DP engine，它的调度队列、KV blocks 和输出进度都由该 engine 独占管理。

```mermaid
flowchart LR
    Q[Incoming requests] --> LB[DP load balancer]
    LB --> E0[DP0 EngineCore]
    LB --> E1[DP1 EngineCore]
    E0 --> K0[private KV cache]
    E1 --> K1[private KV cache]
```

> **读图方法：** 请求在负载均衡器处分叉后，两条支路各自拥有私有的 EngineCore 与 KV Cache，更接近多副本微服务架构。

### 9.7.2 三类路由方式

`EngineCoreClient.make_async_mp_client` 根据部署配置选择客户端类型：

| 模式 | 代表客户端 | 谁选择 DP engine |
|---|---|---|
| external load balancing | `DPAsyncMPClient` | 外部负载均衡器或调用方（也可承接 Elastic EP 扩缩容，见 §9.8.6） |
| internal load balancing | `DPLBAsyncMPClient` | vLLM 客户端按 engine 负载分数选择 |
| hybrid/local | 多节点本地 engine 集合 | 外部先选节点，节点内再选本地 engine |

### 9.7.3 当前内部负载分数

在内部负载均衡路径下，`DPLBAsyncMPClient.get_core_engine_for_request` 为每个 engine $i$ 计算负载分数，选分数最小的 engine 接新请求：

$$
\mathrm{score}^{\mathrm{base}}_i=\max\bigl(n_{\mathrm{cli}}\times n_{\mathrm{fly},i},\;n_{\mathrm{wait},i}+n_{\mathrm{run},i}\bigr)
$$

若存在排队请求（$n_{\mathrm{wait},i}>0$），再叠加高 KV 使用率罚分：

$$
\mathrm{score}_i=\mathrm{score}^{\mathrm{base}}_i+6\,n_{\mathrm{wait},i}\max(0,\rho_{\mathrm{kv},i}-0.5)
$$

**白话：** 给每个 engine 打一个“有多忙”的分数，挑最闲的发请求。基础分取“本客户端估算的在途量”与“coordinator 最近汇报的总请求数”中较大者；如果某个 engine 已经在排队而且 KV 占用超过一半，就额外加罚分，让新请求绕开它。

**其中：** $i$ 为 engine 序号；$n_{\mathrm{cli}}$ 为客户端数（`client_count`）；$n_{\mathrm{fly},i}$ 为本客户端发给 engine $i$ 的在途请求数；$n_{\mathrm{wait},i}$、$n_{\mathrm{run},i}$ 为 coordinator 最近快照里的等待和运行请求数；$\rho_{\mathrm{kv},i}\in[0,1]$ 为 KV 使用率；分数单位为请求数。

**怎么算出来：**

1. 乘 $n_{\mathrm{cli}}$ 给本地在途数一个下限，避免突发流量在 coordinator 100 ms 推送间隔内全砸向同一 engine；
2. 取 $\max$ 把其他客户端带来的负载也纳入；
3. 罚分系数 $6$ 使 $\rho_{\mathrm{kv},i}\le0.5$ 时不罚、$\rho_{\mathrm{kv},i}=1$ 时罚 $3\,n_{\mathrm{wait},i}$。

算例（$n_{\mathrm{cli}}=1$）：engine 0 有 $n_{\mathrm{fly},0}=2, n_{\mathrm{wait},0}=0, n_{\mathrm{run},0}=4, \rho_{\mathrm{kv},0}=0.8$，基础分 $\max(2,4)=4$，无 waiting 不罚，$\mathrm{score}_0=4$。engine 1 有 $n_{\mathrm{fly},1}=1, n_{\mathrm{wait},1}=2, n_{\mathrm{run},1}=1$，基础分 3：若 $\rho_{\mathrm{kv},1}=0.5$ 则罚分 0、总分 $3<4$ 选 engine 1；若 $\rho_{\mathrm{kv},1}=0.9$ 则罚分 $6\times2\times0.4=4.8$、总分 $7.8>4$ 改选 engine 0。

**核对：** 见 `DPLBAsyncMPClient.get_core_engine_for_request`（`vllm/v1/engine/core_client.py`）和 `DPCoordinatorProc`（`vllm/v1/engine/coordinator.py`）；教学代码 `choose_dp_engine`（`examples/ch09_parallel_topology.py`）实现同一公式。

```mermaid
flowchart TD
    A["从 eng_start_index 起，对每个 engine i 依次计算"] --> B["base = max(n_cli × n_fly,i，n_wait,i + n_run,i)"]
    B --> C{"n_wait,i > 0 ？"}
    C -- 是 --> D["score = base + 6 × n_wait,i × max(0, rho_kv,i − 0.5)"]
    C -- 否 --> E["score = base"]
    D --> F["score 严格小于当前最小值才替换候选"]
    E --> F
    F --> G{"一圈看完了吗？"}
    G -- 否 --> B
    G -- 是 --> H["发给候选 engine；本地 waiting 快照加 n_cli；eng_start_index 前移一位"]
```

> **读图方法：** 第一遍看主循环如何挑出最小分；第二遍看末尾两项副作用——本地 waiting 快照预加 $n_{\mathrm{cli}}$ 防止快照刷新前连续扎堆，轮转 `eng_start_index` 消除平局偏置。

### 9.7.4 `DPCoordinator` 与请求波次（wave）唤醒

`vllm/v1/engine/coordinator.py` 中的 `DPCoordinatorProc` 周期性汇总各 engine 的 waiting 数、running 数、KV cache 使用率及存活状态，并推送给客户端。

在需要跨 DP 同步的 MoE 场景下，它还维护“请求波次（wave）”：所有 engine 要么集体处于 running，要么集体处于 paused，波次号记录“集体从 running 回到 paused”的次数。波次的两条状态切换边都由 **engine 本身** 驱动（因为前端缓存的 running 状态可能过期，只有 engine 自己确知是否空闲）：

- **running → paused**：DP rank 0 在跨 DP 状态同步发现全局无未完成请求后，上报 `wave_complete`；
- **paused → running**：某个空闲 engine 在 `DPEngineCoreProc.add_request` 收到新请求（且调度器未暂停）后，上报 `start_wave`，coordinator 随即向其余 engine 广播 `START_DP_WAVE`；此外，DP rank 0 在 `run_busy_loop` 从 paused 转入 running 且无待处理暂停时也会补发一次 `start_wave`，确保 coordinator 准确记录这一切换。

```mermaid
sequenceDiagram
    participant C as 前端 / 请求
    participant E1 as 空闲 engine（收到请求）
    participant K as DPCoordinator
    participant E0 as 其他 engine（paused）
    C->>E1: add_request
    E1->>E1: engines_running = True
    E1->>K: EngineCoreOutputs(start_wave=current_wave)
    K->>K: current_wave = wave，engines_running = True
    K->>E0: START_DP_WAVE（排除已收到请求的 E1）
    E0->>E0: 进入 running，参与 dummy / 真实 step
    Note over E1,E0: 之后所有 engine 同步推进；DP rank 0 确认全局空闲后发 wave_complete
```

> **读图方法：** 先追实线看唤醒链：请求先落到某一个空闲 engine，由它通知 coordinator，再由 coordinator 广播叫醒其余 engine；记住波次的起止都以 engine 为真实信息源，coordinator 只做转发与记账。

[源码] `vllm/v1/engine/coordinator.py` - `DPCoordinator`、`DPCoordinatorProc`

[源码] `vllm/v1/engine/core.py` - `DPEngineCoreProc.add_request`、`DPEngineCoreProc.run_busy_loop`

### 9.7.5 为什么 MoE DP 需要 lockstep

假设 DP0 有请求、DP1 空闲，但两者的 workers 属于同一个 EP group：

```mermaid
sequenceDiagram
    participant D0 as DP0 worker
    participant D1 as DP1 worker
    D0->>D0: route real tokens
    D1->>D1: no user request
    D0->>D1: EP all-to-all requires every rank
    D1->>D0: dummy participation / coordinated step
```

> **读图方法：** 只要 DP0 进了 MoE all-to-all，DP1 哪怕没有用户请求也必须跑一个 dummy batch 进来配对，否则 DP0 会永久等待。

### 9.7.6 跨 DP batch 协调

在 GPU 主路径上，`GPUModelRunner`（`vllm/v1/worker/gpu/model_runner.py`）与各 GPU 投机解码器在进入模型前调用 `dispatch_cg_and_sync_dp`（`vllm/v1/worker/gpu/dp_utils.py`）。当 `dp_size == 1` 时它不做跨卡通信，仅在纯 TP 的 `dbo_schedule == "all-reduce-overlap"` 下本地决定是否拆分 microbatch（拆分步走 eager）并返回 `(batch_desc, None)`；当 `dp_size > 1` 且未复用同一批的 `dp_sync_state`（例如 drafter 直接复用 target 已达成的协议）时，进入 `sync_cudagraph_and_dp_padding`，通过一次 $7\times\mathrm{DP}$ 的 `int32` CPU 张量 `get_dp_group().cpu_all_reduce_(tensor)` 同步七项事实：

1. `num_tokens`（本 rank 经本地对齐后的 token 数）；
2. `cg_mode`（`desired_batch_desc.cg_mode.value`：`0=NONE, 1=PIECEWISE, 2=FULL`）；
3. `uniform_token_count`（一致 decode 长度，`0` 表示 `None`）；
4. `max_query_len`（变长 decode graph 的 query 上界，`-1` 表示 `None`）；
5. `allow_ubatching`（本 rank 是否允许拆 microbatch，`0/1`）；
6. `num_reqs`（本 rank 请求数）；
7. `allow_skip_drafts`（本 rank 是否可跳过本步 drafting，`0/1`）。

**白话：** 各 DP rank 每步的 token 数、query 长度和 CUDA Graph 资格不同，但进入同一组 MoE collective 时必须步调一致：graph mode 取全局最保守的最小值；需要用 CUDA Graph 或 microbatch 时，所有存活 rank 统一补齐到最大 token 数再派发同一个图桶；若全员都无 token，则直接返回空描述符和 `None`。

**其中：** 每个 rank 只把自己的 7 个数写进 $7\times\mathrm{DP}$ 零张量的第 `dp_rank` 列，经 `cpu_all_reduce_` 求和后全体拿到完整矩阵。开启容错（`enable_fault_tolerance`）时，若 `ft_tp_barrier_required(parallel_config)` 为真，还会先在 `get_tp_group().cpu_group` 上做一次每步 CPU barrier（让故障同组的存活 TP rank 在 host 侧及早失败，避免设备侧 collective 永久挂起），并在计算共识前剔除 `get_dp_group().dead_dp_ranks` 对应列，同时保留完整宽度的 `num_tokens_across_dp` 给按原 `dp_rank` 索引的下游消费者。

**怎么算出来：** 返回二元组 `(BatchExecutionDescriptor, DPSyncState | None)`：

1. 若所有存活 rank 的 `num_tokens` 全为 0，直接返回 `(BatchExecutionDescriptor(NONE, 0, 0), None)`；
2. 若所有存活 rank 的 `allow_ubatching == 1` 且最小 token 数满足 `check_ubatch_thresholds`，则按所有存活 rank 的 $\max(\text{num\_tokens})$ 拆分 microbatch（若尝试匹配 FULL 微批 CUDA Graph 后发现 `2 * min(num_tokens) < ubatch_desc.num_tokens` 即某 rank 第二微批为空，则回退 eager 微批）；
3. 否则取所有存活 rank 的 `synced_cg_mode = min(cg_mode)`：若为 `NONE`，全员按各自原 `num_tokens` 跑 eager（不跨 DP 补齐）；否则取 `synced_num_tokens = max(num_tokens)`，结合跨 rank 对齐后的 `synced_uniform_token_count` 与 `synced_max_query_len` 调用 `cudagraph_manager.dispatch`，让所有 rank 补齐到同一个图桶尺寸，并打包进 `DPSyncState`（所有字段在各 rank 上严格一致）。

算例：3 个存活 DP rank 的 `num_tokens` 为 $48,32,64$。若 `cg_mode` 为 $2,2,2$，则 $\min=2\ne0$，按 $\max=64$ 重新派发 CUDA Graph 并将 `DPSyncState.num_tokens_across_dp` 统一写为 $[64,64,64]$；若 `cg_mode` 为 $2,2,0$ 且不开 microbatch，则 $\min=0$，全员以 eager 按各自 $[48,32,64]$ 运行。

注意两处边界：第一，`skip_dp_coordination()` 上下文（`vllm/v1/worker/dp_utils.py`）会跳过跨 rank 规约、把本地列复制到全矩阵，只用于特定本地路径；第二，旧接口/轻量接口 `coordinate_batch_across_dp`（`vllm/v1/worker/dp_utils.py`，采用 $4\times\mathrm{DP}$ all-reduce，同步原始/本地补齐 token 数、microbatch 与 graph mode）在当前版本并非 GPU Model Runner 的主路径，而是供独立 CPU runner（`vllm/v1/worker/cpu/standalone_model_runner.py`）以及 `vllm/forward_context.py` 在未预填 `num_tokens_across_dp` 时兜底使用。

**核对：** 见 `DPSyncState`、`sync_cudagraph_and_dp_padding`、`dispatch_cg_and_sync_dp`（`vllm/v1/worker/gpu/dp_utils.py`）、`GPUModelRunner.execute_model`（`vllm/v1/worker/gpu/model_runner.py`）以及 `coordinate_batch_across_dp`、`skip_dp_coordination`（`vllm/v1/worker/dp_utils.py`）。

### 9.7.7 DP 状态同步：`sync_dp_state` 与 `cpu_all_reduce_`

`DPEngineCoreProc._has_global_unfinished_reqs` 需要跨 DP 对齐两项核心状态——“是否还有未完成请求”和“是否全票达成暂停共识”——并在启用跨 DP prefill 节流（`PrefillHold`）时顺带汇总各 rank 的调度器代价状态。这些同步通过 `ParallelConfig.sync_dp_state`（返回三元组 `(has_unfinished_global, pause_consensus, scheduler_states)`）在 CPU Gloo 组上完成：

$$
\Sigma_u=\sum_{r=0}^{\mathrm{DP}-1}u_r,\qquad \Sigma_f=\sum_{r=0}^{\mathrm{DP}-1}f_r
$$

$$
\text{has\_unfinished}=[\Sigma_u>0]\ \lor\ [\Sigma_f\bmod \mathrm{DP}\neq 0],\qquad \text{pause\_consensus}=[\Sigma_f=\mathrm{DP}]
$$

**白话：** 第一项是逻辑或——只要任意一个 rank 还有活，大家就继续跑；第二项是全票共识——所有 rank 都收到暂停请求才算暂停；如果只有一部分 rank 想暂停，也必须继续陪跑，避免 MoE collective 错位。

**其中：** $\mathrm{DP}$ 是 DP group 大小；$u_r\in\{0,1\}$ 表示 rank $r$ 是否有未完成请求；$f_r\in\{0,1\}$ 表示 rank $r$ 是否有待处理暂停请求；$\Sigma_u, \Sigma_f$ 是 SUM 后的整数计数；$[\cdot]$ 为真取 1、为假取 0。

**怎么算出来：**

1. 常规路径（`scheduler_state is None`）构造 2 元素 `int32` CPU 张量 $[u_r, f_r]$，每 `dp_sync_interval` 步（默认 16）以及第 1 步做一次 SUM all-reduce；
2. 若调度器开启了基于代价的跨 DP `PrefillHold`（`Scheduler.collect_dp_state` 返回非 `None`，见 `vllm/v1/core/sched/dp_prefill_hold.py`），则会**每步**同步，在 2 元素之后追加一段零初始化的 `DP × len(scheduler_state)` `float64` 区域，每个 rank 把自己的状态写入对应槽位，借同一次 SUM all-reduce 同时完成全组 all-gather，再交给 `Scheduler.update_dp_state` 统一决定下一步是否暂缓 prefill 以减少对运行中 decode 的拖累；
3. $\Sigma_u>0$ 等价于逻辑或；$\Sigma_f=\mathrm{DP}$ 等价于全票暂停；$0<\Sigma_f<\mathrm{DP}$ 时 $\Sigma_f\bmod\mathrm{DP}\neq0$，迫使想暂停的 rank 继续陪跑。

算例（$\mathrm{DP}=4$）：

| $u$ | $f$ | $\Sigma_u$ | $\Sigma_f$ | has_unfinished | pause_consensus | 含义 |
|---|---|---|---|---|---|---|
| $[0,0,1,0]$ | $[0,0,0,0]$ | 1 | 0 | 真 | 假 | rank 2 有活，全组继续 |
| $[0,0,0,0]$ | $[1,1,0,0]$ | 0 | 2 | 真 | 假 | 半数想暂停，继续陪跑 |
| $[0,0,0,0]$ | $[1,1,1,1]$ | 0 | 4 | 假 | 真 | 全票达成暂停共识 |
| $[0,0,0,0]$ | $[0,0,0,0]$ | 0 | 0 | 假 | 假 | 全局空闲，波次结束 |

容错分支：若未达成暂停共识且容错模式检测到 coordinator 已被禁用（`enable_fault_tolerance and ft_sentinel.coordinator_disabled`），函数直接返回 `True`，各 engine 保持常驻 step 不进入空闲暂停。

**低延迟实现 `cpu_all_reduce_`：** CPU 小张量 all-reduce 的瓶颈是往返延迟而非带宽。`vllm/distributed/utils.py:cpu_all_reduce_` 先把 $\mathrm{DP}$ 拆成最大 2 的幂因子 $G_2$（位运算 `world_size & -world_size`）与块数 $n_{\mathrm{grp}}=\mathrm{DP}/G_2$：

- **块内**：做 $\log_2 G_2$ 轮 recursive doubling（每轮与 `rank ^ mask` 交换相加，覆盖范围翻倍）；
- **块间**：当 $n_{\mathrm{grp}}>1$ 时，再与其余块同位置 rank 做 1 轮并发交换并按固定块序求和，保证结果逐 bit 一致。总点对点轮数为 $\log_2 G_2+\mathbf{1}[n_{\mathrm{grp}}>1]$。

| $\mathrm{DP}$ | 二进制 | $G_2$ | $n_{\mathrm{grp}}=\mathrm{DP}/G_2$ | 点对点轮数 |
|---:|---|---:|---:|---:|
| 6 | `110` | 2 | 3 | $\log_2 2 + 1 = 2$ |
| 8 | `1000` | 8 | 1 | $\log_2 8 + 0 = 3$ |
| 12 | `1100` | 4 | 3 | $\log_2 4 + 1 = 3$ |

```mermaid
flowchart TD
    A[每个 DP rank 的 CPU 状态张量] --> B{world_size == 1?}
    B -->|是| Z[直接返回]
    B -->|否| C{CPU 且 contiguous?}
    C -->|否| F[回退 torch.distributed.all_reduce]
    C -->|是| D[块内 recursive doubling，块大小 G_2 = DP 的最大 2 的幂因子]
    D --> E{块数 n_grp > 1?}
    E -->|否| Z
    E -->|是| G[与其他块同位置 rank 并发交换块和，按块序求和]
    G --> Z
    F --> Z
```

> **读图方法：** 第一遍沿主干（否→是→是）看任意非 2 的幂 DP 规模如何两阶段完成低延迟求和；第二遍看两条早退/回退分支。它只用于控制面小张量 SUM，不替代 NCCL 数据面通信。

**核对：** 见 `ParallelConfig.sync_dp_state`（`vllm/config/parallel.py`）、`cpu_all_reduce_`（`vllm/distributed/utils.py`）、`DPEngineCoreProc._has_global_unfinished_reqs`（`vllm/v1/engine/core.py`）以及 `PrefillHold`（`vllm/v1/core/sched/dp_prefill_hold.py`）。

[测试] `tests/v1/core/test_dp_prefill_hold.py` - `test_sync_that_finds_every_rank_idle_releases`

---

## 9.8 Expert Parallel：切 experts，搬 tokens

> **本节先看：** TP 把同一个矩阵切成碎片分给多卡算，而 EP 让每张卡持有若干个**完整**专家，再把 token 搬到目标专家所在的卡上算。学 EP 重点抓“四步数据流、最慢 rank 木桶效应、all2all 后端选择与在线扩缩容”。

### 9.8.1 TP 与 EP 的差别

在 MoE 模型中启用 EP 后，`FusedMoEParallelConfig.make` 会把同一 PP stage 内的 `DP × PCP × TP` 展平为一个统一的 EP 组，同时把 MoE 局部 TP 设为 1（每个专家保持完整，不再按隐层切开）：

$$
\mathrm{EP}=\mathrm{DP}\times\mathrm{PCP}\times\mathrm{TP},\qquad
r_{\mathrm{ep}}=i_{\mathrm{dp}}\,\mathrm{PCP}\,\mathrm{TP}+i_{\mathrm{pcp}}\,\mathrm{TP}+i_{\mathrm{tp}}
$$

**白话：** 同一个 PP stage 里所有跑 MoE 层的 GPU 排成一列，每张卡拿到编号 $r_{\mathrm{ep}}$，专家就按这个编号分配。

**其中：** $\mathrm{EP}$ 是 EP 组大小，$r_{\mathrm{ep}}\in[0,\mathrm{EP})$ 是本卡在 EP 组内的编号；$i_{\mathrm{dp}}, i_{\mathrm{pcp}}, i_{\mathrm{tp}}$ 是本卡在对应轴的坐标。PP 不在乘积里（每个 PP stage 各自有独立 EP 组）；DCP 复用已有 rank，也不在乘积里。

**怎么算出来：** 与 §9.3.3 一样是行主序展平：TP 步长 1，PCP 步长 $\mathrm{TP}$，DP 步长 $\mathrm{PCP}\times\mathrm{TP}$。

- 算例一（`TP=2, DP=2, PCP=1`）：$\mathrm{EP}=4$，DP 0 占 $r_{\mathrm{ep}}=0,1$，DP 1 占 $r_{\mathrm{ep}}=2,3$。
- 算例二（`TP=2, DP=2, PCP=2`）：$\mathrm{EP}=8$，坐标 $(1,1,0)$ 的卡 $r_{\mathrm{ep}}=1\times4+1\times2+0=6$。

关闭 EP 时，展平出的 $\mathrm{DP}\times\mathrm{PCP}\times\mathrm{TP}$ 会成为 MoE 的 TP 路数（`ep_size=1`），即所有专家都按 TP 切分。

**核对：** 见 `FusedMoEParallelConfig.flatten_tp_across_dp_and_pcp`、`FusedMoEParallelConfig.make`（`vllm/model_executor/layers/fused_moe/config.py`）和 `initialize_model_parallel`（`vllm/distributed/parallel_state.py`）。

```mermaid
flowchart TB
    H[Tokens hidden states] --> R[Router top-k]
    R --> D[Dispatch by expert owner]
    D --> E0[rank 0 complete experts]
    D --> E1[rank 1 complete experts]
    E0 --> C[Combine to source token order]
    E1 --> C
    C --> O[Weighted token outputs]
```

> **读图方法：** 从上往下走四步：Router 选专家 → Dispatch 搬运 token → 各卡算本地完整专家 → Combine 搬回源位置并按路由权重加权求和。图中 rank 0/1 是 EP 组内编号 $r_{\mathrm{ep}}$。

### 9.8.2 expert placement

`ParallelConfig.expert_placement_strategy` 支持两种静态放置策略：

- **`linear`（默认）**：每个 rank 拿一段连续编号的专家；
- **`round_robin`**：按 `e % EP` 轮转分配。只有模型有多个 expert group（`num_expert_group > 1`）、无冗余专家、未开 EPLB，且若使用 all2all kernel 则后端需轮转路由表（DeepEP low-latency、NIXL EP 或 Mooncake EP）时才生效，否则打印警告并回退为 `linear`。

每个 rank 的专家数量与 `linear` 起点由 `determine_expert_map` 给出：

$$
n_{\mathrm{base}}=\Big\lfloor\frac{n_{\mathrm{exp}}}{\mathrm{EP}}\Big\rfloor,\qquad
n_{\mathrm{rem}}=n_{\mathrm{exp}}\bmod\mathrm{EP},\qquad
n_{\mathrm{exp},r}=n_{\mathrm{base}}+\big[\,r_{\mathrm{ep}}<n_{\mathrm{rem}}\,\big]
$$

$$
\mathrm{start}_r=r_{\mathrm{ep}}\,n_{\mathrm{base}}+\min\!\big(r_{\mathrm{ep}},\,n_{\mathrm{rem}}\big)
$$

**白话：** 先均分；除不尽的余数从 0 号 rank 往前依次各多拿 1 个（注意**不是**给最后一个 rank）。

**其中：** $n_{\mathrm{exp}}$ 为总专家数，$n_{\mathrm{base}}, n_{\mathrm{rem}}$ 为商和余数，$n_{\mathrm{exp},r}$ 为 rank $r_{\mathrm{ep}}$ 拿到的专家数，$\mathrm{start}_r$ 为 `linear` 模式下该 rank 的起始专家编号。

**怎么算出来：** 余数 $n_{\mathrm{rem}}$ 发给编号 $0\ldots n_{\mathrm{rem}}-1$ 的 rank；排在 $r_{\mathrm{ep}}$ 前面的 rank 共有 $r_{\mathrm{ep}}n_{\mathrm{base}}+\min(r_{\mathrm{ep}},n_{\mathrm{rem}})$ 个专家，即 `linear` 起点。

算例（10 experts、$\mathrm{EP}=4$）：$n_{\mathrm{base}}=2, n_{\mathrm{rem}}=2$，各 rank 分别拿 $3,3,2,2$ 个专家：
- `linear`：rank 0 拿 `0,1,2`，rank 1 拿 `3,4,5`，rank 2 拿 `6,7`，rank 3 拿 `8,9`；
- `round_robin`：rank 0 拿 `0,4,8`，rank 1 拿 `1,5,9`，rank 2 拿 `2,6`，rank 3 拿 `3,7`。

**核对：** 见 `determine_expert_map`、`ExpertMapManager._calculate_expert_maps`（`vllm/model_executor/layers/fused_moe/expert_map_manager.py`）和 `needs_round_robin_routing_tables`（`vllm/model_executor/layers/fused_moe/config.py`）。注意源码 docstring 中曾把余数误写成“给最后 rank”，以执行代码为准。并非所有 kernel 都支持 `expert_map`（例如若干 CPU INT4/INT8 量化专家实现要求 `ep_size == 1` 或不支持 `expert_map`，见 `vllm/model_executor/layers/fused_moe/experts/cpu_moe.py` 与 `cpu_int4_moe.py`）。

[测试] `tests/distributed/test_expert_placement.py` - `test_expert_placement_various_sizes`、`test_determine_expert_map_comprehensive`

### 9.8.3 route、dispatch、compute、combine

一层 MoE 对第 $t$ 个 token 的输出，以及各 rank 需计算的 `(token, expert)` 对数守恒关系为：

$$
y_t=\sum_{k=1}^{\mathtt{top\_k}} w_{t,k}\,E_{e_{t,k}}(x_t),\qquad
\sum_{i=0}^{\mathrm{EP}-1}N_{\mathrm{rt},i}=N_{\mathrm{tok}}\times\mathtt{top\_k}
$$

**白话：** 每个 token 找 `top_k` 个专家各自算一遍，结果按路由权重加权求和；所有 rank 收到的 `(token, expert)` 任务对之和恒等于 token 数乘 `top_k`。

**其中：** $t$ 为 token 序号，$x_t, y_t$ 为输入输出 hidden state，$e_{t,k}, w_{t,k}$ 为选中的第 $k$ 个专家编号与权重，$E_e$ 为第 $e$ 个专家 MLP，$\mathtt{top\_k}$ 为 MoE 路由选专家数（不同于采样的 $\mathrm{top\_k}$），$N_{\mathrm{tok}}$ 为本层 token 数，$N_{\mathrm{rt},i}$ 为路由到 EP rank $i$ 的 `(token, expert)` 对数。

**怎么算出来：** 每个 token 产生 `top_k` 个任务对，每个专家恰属一个 owner rank，因此各 rank 任务对之和严格守恒。算例：30 个 token、`top_k=2` 共 60 对；$\mathrm{EP}=4$ 时均匀分布为 $(15,15,15,15)$，热点倾斜可能变成 $(30,10,10,10)$，总和仍是 60。

**核对：** `MoERunner`（`vllm/model_executor/layers/fused_moe/runner/moe_runner.py`）按 `_maybe_dispatch` → 专家计算 → `_maybe_combine` 推进；modular kernel 路径（`vllm/model_executor/layers/fused_moe/modular_kernel.py`）进一步把 `FusedMoEPrepareAndFinalizeModular` 拆成 `prepare`/`prepare_async` 与 `finalize`/`finalize_async`，支持异步后端在 combine 通信在途时先算 shared experts，或与 DBO 微批交错重叠（§9.12.1）。

```mermaid
sequenceDiagram
    participant S0 as source rank 0
    participant S1 as source rank 1
    participant E0 as expert rank 0
    participant E1 as expert rank 1
    S0->>E1: tokens routed to experts on rank 1
    S1->>E0: tokens routed to experts on rank 0
    E0->>E0: local expert compute
    E1->>E1: local expert compute
    E0-->>S1: return expert outputs
    E1-->>S0: return expert outputs
```

> **读图方法：** 左侧是 token 源 rank，右侧是专家 owner rank（真实部署中同一 rank 兼具两重角色，拆开画便于看清数据往返）。注意中间的本地专家计算必须等 dispatch 全部到齐，末尾 combine 又要等最慢的 rank 算完。

### 9.8.4 EP 性能由最忙的 rank 决定

一层 EP 的串行关键路径耗时近似为：

$$
\Delta t_{\mathrm{EP}}\approx\Delta t_{\mathrm{dispatch}}+\max_i \Delta t_{\mathrm{expert}}(N_{\mathrm{rt},i})+\Delta t_{\mathrm{combine}}
$$

**白话：** 各 rank 并行算专家，但 combine 必须等最慢的那张卡算完，所以整层速度取决于**最忙的 rank**，而不是平均值。

**其中：** $\Delta t_{\mathrm{dispatch}}, \Delta t_{\mathrm{combine}}$ 为分发与合并通信耗时，$\Delta t_{\mathrm{expert}}(N)$ 为算 $N$ 个任务对的计算耗时，单位为 ms 或 s。

**怎么算出来：** 三步串行相加，中间并行计算取 $\max_i$。算例（教学数字，$\Delta t_{\mathrm{dispatch}}=\Delta t_{\mathrm{combine}}=0.1\ \mathrm{ms}$，每对 $0.02\ \mathrm{ms}$）：均匀 $(15,15,15,15)$ 耗时 $0.1+0.3+0.1=0.5\ \mathrm{ms}$；热点 $(30,10,10,10)$ 耗时 $0.1+0.6+0.1=0.8\ \mathrm{ms}$，平均负载相同却慢了 60%。

**核对：** 这是估算模型，真实时间线需结合重叠机制用 profiler 观测。vLLM 提供动态专家负载均衡 EPLB（`ParallelConfig.enable_eplb`）应对长期热点，本书不展开其迁移协议细节。

```mermaid
flowchart LR
    D["dispatch：dt_dispatch"] --> E0["rank 0：dt_expert(N_rt,0)"]
    D --> E1["rank 1：dt_expert(N_rt,1)"]
    D --> E2["rank 2：dt_expert(N_rt,2)"]
    D --> E3["rank 3：dt_expert(N_rt,3)"]
    E0 --> M["等最慢的 rank：max over i"]
    E1 --> M
    E2 --> M
    E3 --> M
    M --> C["combine：dt_combine"]
```

> **读图方法：** 一次发散（dispatch）、四条并行支路、一次汇聚（取最慢者）、一次收尾（combine）。读图记住：排查 EP 慢必须看每 rank token 分布直方图，不能只看平均值。

### 9.8.5 all-to-all backend 与 MoE 序列并行

同样的 `EP=8`，底层通信后端不同，走的数据路径与硬件特性完全不同。因此调优 EP 必须把 `all2all_backend` 与 `expert_placement_strategy` 一并记录。

- **默认值与两阶段自动解析：** `ParallelConfig.all2all_backend` 默认为 **`"auto"`**，解析分为两步：
  1. **硬件初选（`ParallelConfig._resolve_all2all_backend`，`vllm/config/parallel.py`）**：在 ARM NVLink 机柜（GB200/GB300/VR200）或单机 x86 HGX B200/B300 上，只要开启 EP 且未开 Elastic EP（且 FlashInfer one-sided 可用），先选 **`"flashinfer_nvlink_one_sided"`**；其余环境直接选通用后端 **`"allgather_reducescatter"`**。
  2. **模型与特性二阶段回退（`VllmConfig._maybe_fall_back_from_auto_one_sided_all2all`，`vllm/config/vllm.py`）**：当 `"auto"` 初选为 `"flashinfer_nvlink_one_sided"` 后，如果模型 dtype/量化不在其支持范围（仅支持 BF16/FP16、`modelopt_fp4` 或 `128×128` 块级 FP8，且要求各 MoE 层结构一致、支持该 `top_k`）、开启了 LoRA、显式指定了非 `"auto"` 的 `--moe-backend`、开启 `VLLM_BATCH_INVARIANT=1` 或 MoE draft 模型不兼容，会自动回退到 **`"allgather_reducescatter"`**。
- **常见后端家族：**

| 后端家族 | 具体名称 | 适用场景与说明 |
|---|---|---|
| 通用 / 内置集合 | `allgather_reducescatter`、`alltoall_batched`、`passthrough` | `allgather_reducescatter` 为通用兜底；`passthrough` 为 MoE kernel 自管通信的内部自动绑定值 |
| NVIDIA 专用 NVLink / 低延迟 | `flashinfer_nvlink_one_sided`、`flashinfer_nvlink_two_sided`、`deepep_high_throughput`、`deepep_low_latency`、`deepep_v2` | 面向 NVLink 域或 DeepEP 高吞吐/低延迟分发合并 |
| ROCm 与外部传输 / 弹性后端 | `mori`、`mori_high_throughput`、`mori_low_latency`、`nixl_ep`、`moonep`、`mooncake_ep` | ROCm MoRI 系列及 NIXL / Mooncake EP 外部传输（`mooncake_ep` 见 `vllm/model_executor/layers/fused_moe/prepare_finalize/mooncake_ep.py`） |

（旧名 `naive` 与 `pplx` 已移除，配置时仅告警并回退 `allgather_reducescatter`。）

- **何时启用 all2all 与 MoE 序列并行：**
  - `ParallelConfig.use_all2all` 在 `DP > 1`、启用 MoE 序列并行或 `EP` 与 `PCP > 1` 同开时为真；
  - `ParallelConfig.use_sequence_parallel_moe` 在支持该能力的后端（`allgather_reducescatter`、`deepep_*`、`flashinfer_nvlink_one_sided`、`passthrough`、`mori*`、`nixl_ep`、`mooncake_ep`）且同时满足 `enable_expert_parallel`、`TP > 1`、`DP > 1` 时为真。这是模型 MoE 层的序列并行输入布局，与 `torch.compile` 编译 pass 无关。

[源码] `vllm/config/parallel.py` - `_resolve_all2all_backend`、`ParallelConfig.use_all2all`、`ParallelConfig.use_sequence_parallel_moe`

[源码] `vllm/config/vllm.py` - `VllmConfig._maybe_fall_back_from_auto_one_sided_all2all`

[源码] `vllm/model_executor/layers/fused_moe/all2all_utils.py` - `get_ep_all2all_manager`、`maybe_make_prepare_finalize`

### 9.8.6 Elastic EP：在线扩缩容 DP×EP

> **本节先看：** Elastic EP 解决的是“服务不重启的前提下动态增减 DP engine（从而改变 EP world size）”。核心思路是把重型准备工作放到后台（**prepare**），真正切换通信组和专家映射只占一个短暂的 **commit** 窗口。

**适用前提与入口：** 开启 `enable_elastic_ep` 要求同时开启 `enable_eplb`（若同时开启异步 EPLB 即 `eplb_config.use_async=True`，还要求已安装 NIXL，见 `ParallelConfig.__post_init__`）、`PP=1`，且不支持 `data_parallel_hybrid_lb`（同时会关闭可扩展 KV Cache，因为扩容跳过 warmup 直接复用已测 KV 尺寸，见 `VllmConfig._resolve_extensible_kv_cache`）。
- 内部负载均衡（`DPLBAsyncMPClient`）要求 `data_parallel_backend == "ray"`；
- 外部负载均衡（`DPAsyncMPClient`）通过 `ExternalElasticEPScaleCoordinator` 协调外部调用方驱动扩缩容。
- HTTP 入口为 `POST /scale_elastic_ep`（传入 `new_data_parallel_size` 与可选 `drain_timeout`）和 `POST /is_scaling_elastic_ep`（查询状态），经 `AsyncLLM.scale_elastic_ep` 按 **prepare →（可选排空）→ commit** 推进。排空默认关闭，开启 `VLLM_ELASTIC_EP_DRAIN_REQUESTS` 后才会等待在途请求排空；commit 阶段的暂停模式由 `DPAsyncMPClient._eep_commit_pause_mode` 按是否可复用 fused MoE kernel 决定（`keep` 或 `wait`）。

**状态机与服务窗口：** 整个过程在 `DPEngineCoreProc.reinitialize_distributed` / `commit_prepared_elastic_ep`、`ElasticEPScalingState` 和 Worker 侧 `ElasticEPScalingExecutor` 之间协同：

```mermaid
flowchart TB
    HTTP["POST /scale_elastic_ep"] --> PREP["prepare_elastic_ep：后台准备"]
    PREP --> ST["existing rank：PREPARE 阶段"]
    ST --> SYNC["对齐各 rank KV 内存预算并标记 ready"]
    SYNC --> GATE["控制面屏障：ScalingMiddleware 返回 503 并可选排空"]
    GATE --> COMMIT["COMMIT_SCALE_UP / DOWN：短暂挡住 forward"]
    COMMIT --> GRP["切换新 DP/EP process group 与专家映射"]
    GRP --> DONE["COMPLETE：恢复服务"]
```

> **读图方法：** 先看“屏障之前”与“屏障之后”的分界：prepare 期间旧 engine 照常接请求，真正切换通信组只发生在 commit 窗口（窗口内 `ScalingMiddleware` 对除 `/health` 和 `/is_scaling_elastic_ep` 外的请求返回 503）。

**三种扩缩容角色（第一遍可略过细节）：**

- **留存/已有 engine（`existing` / `remaining`）**：走上图完整路径，在 prepare 阶段继续接流量，等控制面下发 commit 后短暂切换新通信组；
- **新加入的 engine**：先走 `PRE_KV_INIT` 拉取已有 KV 预算再 warmup 并直接提交，无需等待 `commit_requested`；
- **缩容移除的 engine**：只在 `PREPARE` 中完成移除并通知下线，在外部 LB 下会被打上退休标记继续返回 503 等待回收（第 03 章 3.4.4）。

扩容改变的是拓扑规模，并不会自动消除专家路由热点；§9.8.4–9.8.5 关于 straggler 与 all2all backend 的分析依然适用。

[源码] `vllm/entrypoints/serve/elastic_ep/api_router.py` - `scale_elastic_ep`、`is_scaling_elastic_ep`

[源码] `vllm/entrypoints/serve/elastic_ep/middleware.py` - `ScalingMiddleware`、`set_elastic_ep_rank_retired`

[源码] `vllm/distributed/elastic_ep/elastic_state.py` - `ElasticEPScalingState`、`ScaleUpExistingEngineState`、`ScaleDownRemainingEngineState`

[源码] `vllm/distributed/elastic_ep/elastic_execute.py` - `ElasticEPScalingExecutor`

[源码] `vllm/distributed/elastic_ep/external_elastic_ep.py` - `ExternalElasticEPScaleCoordinator`

[源码] `vllm/v1/engine/core_client.py` - `DPAsyncMPClient._eep_commit_pause_mode`、`prepare_elastic_ep`、`commit_elastic_ep`

[源码] `vllm/v1/engine/core.py` - `DPEngineCoreProc.reinitialize_distributed`、`commit_prepared_elastic_ep`

[源码] `vllm/v1/engine/async_llm.py` - `AsyncLLM.scale_elastic_ep`

---

## 9.9 PCP 与 DCP：都切 context，但切法不同

> **本节先看：** 两者名字只差一个字母，但服务阶段、进程数量、切分对象和合并数学完全不同：PCP 靠**加卡+头尾配对**分摊超长 prompt 的 prefill，DCP 靠**复用现有卡+LSE 加权合并**分摊超长历史的 decode。

### 9.9.1 先看差异表

先用一张对比表把 PCP 和 DCP 彻底分开，避免后续阅读混淆。

| 维度 | PCP | DCP |
|---|---|---|
| 全称 | Prefill Context Parallel | Decode Context Parallel |
| 主要阶段 | 长 prompt prefill | 长上下文 decode |
| 是否增加 worker world size | 是 | 否，复用已有 ranks |
| 主要 ownership | prefill token chunks | KV token/context shards |
| 结果恢复 | hidden all-gather 与原序重排 | partial attention 的 LSE 加权合并 |
| 主要实现入口 | `vllm/v1/worker/gpu/pcp_manager.py` | `vllm/v1/attention/ops/dcp.py`、`vllm/v1/worker/gpu/cp_utils.py` |

### 9.9.2 PCP 的 DualChunkSwap

Causal attention 中，越靠后的 query token 要看的前缀 key 越多。如果把一条 prompt 简单连续切成 $\mathrm{PCP}$ 段，最后一个 rank 会比第一个 rank 忙得多。`PCPManager` 因此采用 **DualChunkSwap**：把 $N_{q,r}$ 个 query token 切成 $2\,\mathrm{PCP}$ 段，每段长 $c$，让 rank $i_{\mathrm{pcp}}$ 同时拿靠前的一段和对称靠后的一段：

$$
c=\Big\lceil\frac{N_{q,r}}{2\,\mathrm{PCP}}\Big\rceil,\qquad
\mathcal C_{i_{\mathrm{pcp}}}=\big\{\,i_{\mathrm{pcp}},\ 2\,\mathrm{PCP}-1-i_{\mathrm{pcp}}\,\big\}
$$

**白话：** 把长 prompt 切成 $2\times\mathrm{PCP}$ 块，头尾配对发给各 rank：0 号拿最轻的第 0 块和最重的最后一块，1 号拿第 1 块和倒数第二块，以此类推，让每个 rank 的总工作量扯平。

**其中：** $N_{q,r}$ 是请求 $r$ 本步的 query token 数，$c$ 是每块 token 数，$\mathrm{PCP}$ 是 PCP 路数，$i_{\mathrm{pcp}}\in\{0,\ldots,\mathrm{PCP}-1\}$ 是本 rank 序号（本小节用 $i_{\mathrm{pcp}}$ 区分请求下标 $r$）。

**怎么算出来：** 设 $N_{q,r}=2\,\mathrm{PCP}\cdot c$，用 `(query, key)` 对数 $\mathrm{work}$ 衡量 causal 工作量：
1. 第 $j$ 块覆盖位置 $jc\ldots jc+c-1$，工作量为 $\sum_{q=jc}^{jc+c-1}(q+1)=c^2j+\tfrac{c(c+1)}{2}$；
2. rank $i_{\mathrm{pcp}}$ 拿 $j=i_{\mathrm{pcp}}$ 与 $j=2\,\mathrm{PCP}-1-i_{\mathrm{pcp}}$ 两块相加，$i_{\mathrm{pcp}}$ 刚好抵消：$\mathrm{work}_{i_{\mathrm{pcp}}}=c^2(2\,\mathrm{PCP}-1)+c(c+1)$，所有 rank 严格相等。

算例（16 tokens、$\mathrm{PCP}=4$）：切成 8 块每块 2 个 token，rank 0 拿 `[0,1]+[14,15]`，rank 3 拿 `[6,7]+[8,9]`；两者看的 key 总数都是 $1+2+15+16=7+8+9+10=34$。

```mermaid
flowchart LR
    T[Original token order] --> K{"Decode OR (short prefill AND DCP enabled)?"}
    K -->|no| C[Split into 2 x PCP chunks]
    K -->|yes| DCP{DCP enabled?}
    DCP -->|yes| REP[Replicate full query to participating ranks]
    DCP -->|no| OWNER[Round-robin decode request owner]
    OWNER --> G
    REP --> G[Gather and reorder]
    C --> R0[rank 0: front 0 + back 7]
    C --> R1[rank 1: front 1 + back 6]
    C --> R2[rank 2: front 2 + back 5]
    C --> R3[rank 3: front 3 + back 4]
    R0 --> G
    R1 --> G
    R2 --> G
    R3 --> G
    G --> O[Original logical order]
```

> **读图方法：** 第一遍走 `K` 的 `no` 出口，看长 prefill 如何双块切分、并行计算、再 gather 恢复原序；第二遍看 `yes` 出口——纯 PCP（`DCP=1`）时 decode 请求按轮转分给单个 owner rank（因各 PCP rank 复制了 KV），而 `DCP>1` 时所有参与 rank 都要拿到完整 query；此外 `DCP>1` 下若短 prefill 填不满 $2\,\mathrm{PCP}$ 块也会改为复制。

`DCP > 1` 时短 prefill 改为复制的精确条件是最后一块为空：

$$
(2\,\mathrm{PCP}-1)\,c\ \ge\ N_{q,r},\qquad c=\Big\lceil\frac{N_{q,r}}{2\,\mathrm{PCP}}\Big\rceil
$$

**白话：** 前 $2\,\mathrm{PCP}-1$ 块已经把所有 token 装完了，最后一块是空的，干脆不切、直接复制完整 query 给各 rank。

**其中：** 符号同上，单位为 token。**怎么算出来：** 最后一块起点为 $(2\,\mathrm{PCP}-1)c$，不小于 $N_{q,r}$ 时无 token 可放。算例（$\mathrm{PCP}=4$）：$N_{q,r}=14$ 时 $c=2, 7\times2=14\ge14$（复制）；$N_{q,r}=15,16$ 时 $14<N_{q,r}$（切分）；$N_{q,r}=17$ 时 $c=3, 7\times3=21\ge17$（又变回复制——注意该条件非单调）。

**核对：** 见 `PCPManager.replicated_requests`、`PCPManager._iter_rank_chunks`、`PCPManager.partition_batch`、`PCPManager.restore_hidden_states`（`vllm/v1/worker/gpu/pcp_manager.py`）和 `ParallelConfig.pcp_shard_decode_requests`（`vllm/config/parallel.py`）。

### 9.9.3 PCP 的核心生命周期、MoE 掩码与适用边界

本小节的下标 $r$（$N_r, \mathrm{pad}_{r,t}$）指 PCP rank，与 §9.9.2 的请求序号 $r$ 区分。

**一、核心机制：`PCPManager` 生命周期、局部批元数据与 MoE padding 掩码**

`GPUModelRunner.__init__` 在显存 profiling 之前就通过 `maybe_build_pcp_manager` 构造 `PCPManager`（此时 `block_tables` 暂为 `None`），让 profiling 和 CUDA Graph capture 使用的 dummy batch 也统一走 `prepare_inputs_for_capture_or_profile`；KV Cache 初始化完成后再通过 `set_block_tables` 补挂块表。每个 rank 局部 `InputBatch.pcp` 上挂有 `PCPBatchMetadata`，携带切分前的全局 token 数、全局 query/seq 上界（以及 PCP+DCP 下的局部序列上界），供下游算子与模型（如跨 PCP rank 的有界滑动窗口注意力（Sliding Window Attention, SWA）重放）对齐全局视角。

当 `PCP > 1` 且未启用 EP all2all kernel 时，`MoERunner._maybe_dispatch` 会沿 batch 维把各 PCP rank 的局部 $\hat T$ 行 all-gather 成 $\mathrm{PCP}\times\hat T$ 行再路由。为了让路由器把各段末尾的 padding 行丢弃（配合默认开启的 `VLLM_MOE_SKIP_PADDING`），`PCPManager` 维护按 rank 展开的掩码 `_moe_is_padding`：

$$
\mathrm{pad}_{r,t}=\big[\,t\ \ge\ N_r\,\big],\qquad r=0,\dots,\mathrm{PCP}-1,\quad t=0,\dots,\hat T-1
$$

**白话：** 每个 rank 都是真实 token 在前、padding 在后；all-gather 把各段首尾拼起来后，第 $r$ 段里行号不小于该 rank 真实 token 数 $N_r$ 的位置都是 padding。

**其中：** $\hat T$ 是单 rank padding 后行数，$N_r$ 是 rank $r$ 真实 token 数，$\mathrm{pad}_{r,t}\in\{0,1\}$ 为掩码。

**怎么算出来：** 算例（$\mathrm{PCP}=2, \hat T=4, N=(3,2)$）：第 0 段仅 $t=3$ 为 padding，第 1 段 $t=2,3$ 为 padding，展开得 `[0,0,0,1 | 0,0,1,1]`（长度 $2\times4=8$）。

**核对：** 见 `PCPManager.set_block_tables`、`PCPManager.moe_is_padding`、`PCPBatchMetadata`、`maybe_build_pcp_manager`（`vllm/v1/worker/gpu/pcp_manager.py`）和 `MoERunner._maybe_dispatch`（`vllm/model_executor/layers/fused_moe/runner/moe_runner.py`）。

```mermaid
flowchart LR
    A[GPUModelRunner.__init__] --> B[maybe_build_pcp_manager：block_tables 暂为 None]
    B --> C[显存 profiling / 捕获：prepare_inputs_for_capture_or_profile]
    C --> D[KV cache 初始化后 set_block_tables]
    D --> E[partition_batch：本 rank 局部批次]
    E --> F[非 EP 时 MoE 沿 batch 维 all-gather]
    F --> G[用展开后的 _moe_is_padding 掩码路由]
```

> **读图方法：** 左半段（A→D）说明 `PCPManager` 为什么先于 block table 创建；右半段（E→G）说明非 EP MoE 场景下为何必须把单 rank 掩码展开为 $\mathrm{PCP}\times\hat T$ 长度。

**二、参考：PCP 适用边界清单（第一遍可略过，部署前核对）**

PCP 目前不是无条件通用开关，`PCPManager.validate_config` 与平台/模型校验会拒绝不支持的组合：

- **模型与特性**：仅支持 MLA；不支持 encoder-decoder 与 LoRA；多模态输入在 CUDA 上支持 `DeepseekV41ForCausalLM`、`KimiVLForConditionalGeneration` 与 `KimiK25ForConditionalGeneration`。
- **投机解码**：通过各 speculator 配置类的 `pcp_unsupported_reason(parallel_config)` 判断（`vllm/v1/worker/gpu/spec_decode/speculator_config.py`），目前仅放行 `supports_pcp = True` 的 DSpark（若 draft 用 MLA 则要求 `DCP` 为 1 或 `PCP`）与单模块 MTP（多模块 MTP 仍禁用）；启用投机解码时由 `PCPManager.sync_drafts` 从 PCP rank 0 广播 draft 以保证各 rank 验证同一份提议。采样元数据留在全局 batch：`partition_batch` 不再给局部 batch 写 `logits_indices`，末 rank 用 `restore_for_sampling()` 取回 `global_batch`。
- **PCP + DCP 与 CUDA Graph**：`PCP` 与 `DCP > 1` 同开仅支持 sparse MLA 且要求 `dcp_comm_backend="ag_rs"`。sparse MLA 且 `DCP=1` 时，CUDA Graph 是否可用按**每一层**的 `supports_sparse_pcp_cudagraph` 判断，而不是按模型名白名单；某层为假就要求 `cudagraph_mode=NONE`。full CUDA Graph 仅允许 decode 分离例程（`FULL_DECODE_ONLY` 或 `FULL_AND_PIECEWISE`）。
- **平台与模型专属约束**：独立 CPU runner 不支持 PCP/DCP（`vllm/config/vllm.py`）；具体模型在 CUDA 与 ROCm 上还有额外组合检查——例如 DeepSeek-V4.1 在 NVIDIA 上仅支持**非 Ampere（非 SM80）GPU 且须使用 FlashMLA sparse 注意力后端**（`vllm/models/deepseek_v41/nvidia/model.py` 的 `_select_dsv4_attn_cls`），而在 ROCm 上目前要求 `PP=DP=DCP=1` 且关闭 microbatching、投机解码、KV transfer、prefix caching、**MegaMoE（`aiter_mega_moe`）与 `monokernel`**（`vllm/models/deepseek_v41/amd/model.py` 的 `_validate_pcp_config`）。

[源码] `vllm/v1/worker/gpu/pcp_manager.py` - `PCPManager`、`PCPBatchMetadata`、`maybe_build_pcp_manager`

[测试] `tests/v1/worker/test_gpu_pcp_manager.py` - `PCPManager`

### 9.9.4 DCP 如何分配 KV token

DCP 把一条序列的历史 KV 按 `cp_kv_cache_interleave_size`（记为 $I_{\mathrm{il}}$）分组轮转存到各个 DCP rank：

$$
\operatorname{owner}(\mathrm{pos})=\left\lfloor\frac{\mathrm{pos}}{I_{\mathrm{il}}}\right\rfloor\bmod\mathrm{DCP}
$$

**白话：** 每 $I_{\mathrm{il}}$ 个连续 token 为一组，各组按 rank 轮流存放。$I_{\mathrm{il}}=1$ 时逐 token 交替；$I_{\mathrm{il}}=B_{\mathrm{blk}}$ 时整 block 轮转。

**其中：** $\mathrm{pos}$ 是逻辑 token 位置，$I_{\mathrm{il}}$ 对应 `cp_kv_cache_interleave_size`（要求 $B_{\mathrm{blk}}$ 能被 $I_{\mathrm{il}}$ 整除），单位均为 token；$\operatorname{owner}\in\{0,\ldots,\mathrm{DCP}-1\}$。

**怎么算出来：** 位置 $\mathrm{pos}$ 落在第 $\lfloor\mathrm{pos}/I_{\mathrm{il}}\rfloor$ 组，对 $\mathrm{DCP}$ 取余即 owner。它在 owner rank 本地的紧凑位置 $\mathrm{local}(\mathrm{pos})$，以及长度为 $S$ 的序列在 rank $r_{\mathrm{dcp}}$ 上本地存的 token 数 $S_{\mathrm{loc},r_{\mathrm{dcp}}}$ 为：

$$
\mathrm{local}(\mathrm{pos})=\Big\lfloor\tfrac{\mathrm{pos}}{B_{\mathrm{blk}}\mathrm{DCP}}\Big\rfloor B_{\mathrm{blk}}
+\Big\lfloor\tfrac{\mathrm{pos}\bmod(B_{\mathrm{blk}}\mathrm{DCP})}{I_{\mathrm{il}}\,\mathrm{DCP}}\Big\rfloor I_{\mathrm{il}}
+\mathrm{pos}\bmod I_{\mathrm{il}}
$$

$$
S_{\mathrm{loc},r_{\mathrm{dcp}}}=\Big\lfloor\tfrac{S}{I_{\mathrm{il}}\,\mathrm{DCP}}\Big\rfloor I_{\mathrm{il}}
+\operatorname{clamp}\big(S\bmod(I_{\mathrm{il}}\,\mathrm{DCP})-r_{\mathrm{dcp}}\,I_{\mathrm{il}},\ 0,\ I_{\mathrm{il}}\big)
$$

算例（$\mathrm{DCP}=2, I_{\mathrm{il}}=2, B_{\mathrm{blk}}=4$）：逻辑位置 $0\ldots 9$ 的 owner 依次为 `0,0,1,1,0,0,1,1,0,0`；位置 4 在 rank 0 上 $\mathrm{local}(4)=2$，位置 8 落入 rank 0 的第二个物理 block 开头 $\mathrm{local}(8)=4$；长度 $S=7$ 时两卡分别存 $S_{\mathrm{loc},0}=4$、$S_{\mathrm{loc},1}=3$（合计 7）。

**核对：** 见 `vllm/v1/worker/gpu/block_table.py` 的 `_compute_slot_mappings_kernel` 与 `vllm/v1/worker/gpu/cp_utils.py` 的 `_dcp_local_seq_lens_kernel`、`cp_local_slot`；教学代码见 `dcp_token_owner`。

```mermaid
flowchart LR
    subgraph POS["逻辑位置 pos（DCP=2，I_il=2，block_size=4）"]
        direction TB
        p0["pos 0,1"]
        p1["pos 2,3"]
        p2["pos 4,5"]
        p3["pos 6,7"]
        p4["pos 8,9"]
    end
    p0 --> a0["rank 0：local 0,1"]
    p1 --> b0["rank 1：local 0,1"]
    p2 --> a1["rank 0：local 2,3"]
    p3 --> b1["rank 1：local 2,3"]
    p4 --> a2["rank 0：local 4,5（第二个 block）"]
```

> **读图方法：** 左列是逻辑位置，右列是对应 owner 本地的紧凑下标。各 rank 各自连续塞满自己的物理 block，互不留空洞。

计算时，同一个 decode query 发给所有 DCP rank，各 rank 对自己本地的 KV 做 partial attention，再合并：

```mermaid
flowchart TB
    Q[One decode query] --> A0[rank 0 attends local KV shard]
    Q --> A1[rank 1 attends local KV shard]
    A0 --> P0[partial output O0 and LSE0]
    A1 --> P1[partial output O1 and LSE1]
    P0 --> M[LSE-weighted merge]
    P1 --> M
    M --> O[global attention output]
```

> **读图方法：** 上一张图说明 KV 怎么分着存，这一张说明 query 怎么并行算、最后把局部输出与局部 LSE 汇合成全局 attention 输出。

### 9.9.5 partial attention 为什么不能求平均

先看直觉算例：两个 shard 的未归一化 softmax 分母分别为 1 和 3，局部输出为 10 和 20。全局输出应是 $\frac14\times10+\frac34\times20=17.5$，而不是简单平均 15。

对固定 query/head，设 shard $i$ 持有 key 集合 $\mathcal K_i$，其局部打分对数和 $\operatorname{LSE}_i=\log Z_i=\log\sum_{j\in\mathcal K_i}e^{s_j}$，局部输出 $O_i=\frac1{Z_i}\sum_{j\in\mathcal K_i}e^{s_j}v_j$。全局归一化量与全局输出为：

$$
\operatorname{LSE}=\log\sum_i e^{\operatorname{LSE}_i},\qquad O=\sum_i e^{\operatorname{LSE}_i-\operatorname{LSE}}\,O_i
$$

**白话：** 每个 rank 交出“自己的局部输出 $O_i$”和“自己那份 key 总分量有多大（$\operatorname{LSE}_i$）”；合并时分量大的 shard 权重更高，各权重非负且之和为 1。

**其中：** $i$ 为 DCP shard 序号，$s_j$ 为已缩放的注意力打分，$Z_i$ 为局部 softmax 分母，$v_j$ 为 value 向量，$O_i, O$ 均为长度 $d_v$ 的向量；权重 $w_i=e^{\operatorname{LSE}_i-\operatorname{LSE}}$ 无单位。若 backend 返回以 2 为底的 LSE（如 FlashInfer 传 `is_lse_base_on_e=False`），把 $e^{\cdots}$ 与 $\log$ 换成 $2^{\cdots}$ 与 $\log_2$。

**怎么算出来：**

1. 全局分母 $Z=\sum_i Z_i$，故 $\operatorname{LSE}=\log Z=\log\sum_i e^{\operatorname{LSE}_i}$；
2. 全局输出 $O=\frac1Z\sum_i Z_i O_i=\sum_i (Z_i/Z)O_i=\sum_i w_i O_i$；
3. 数值稳定：取 $m=\max_i\operatorname{LSE}_i$，计算 $\operatorname{LSE}=m+\log\sum_i e^{\operatorname{LSE}_i-m}$ 防止指数溢出；
4. 空 shard：将其 $\operatorname{LSE}_i$ 置为 $-\infty$，权重自然为 0，避免出现 NaN。

算例：$\operatorname{LSE}=(0,\ln 3)$（$Z=(1,3)$）、$O_0=[10,2]$、$O_1=[20,6]$，得 $w=(0.25,0.75)$、$O=[17.5,5.0]$；若 $\operatorname{LSE}=(1000,1001)$，减 $m=1001$ 后算出 $w\approx(0.2689,0.7311)$ 而不溢出；若某 shard 空（$\operatorname{LSE}_0=-\infty$），权重为 $(0,1)$、$O=O_1$。

**核对：** Triton 实现见 `CorrectAttnCPOutKernel` 与 `mask_dcp_empty_shards_`、PyTorch 参考实现见 `_lse_weighted_combine`（`vllm/v1/attention/ops/dcp.py`）；教学代码见 `lse_weighted_combine`（`examples/ch09_parallel_topology.py`）。

```mermaid
flowchart TB
    subgraph SHARDS["每个 DCP rank：只看自己的 KV shard"]
        direction LR
        S0["rank 0：O_0, LSE_0"]
        S1["rank 1：O_1, LSE_1"]
        SN["rank DCP-1：O_DCP-1, LSE_DCP-1"]
    end
    S0 --> AG["all-gather：每个 rank 拿到全部 LSE_i"]
    S1 --> AG
    SN --> AG
    AG --> MAX["m = max_i LSE_i，空 shard 的 LSE = -inf"]
    MAX --> LSE["LSE = m + log sum_i exp(LSE_i - m)"]
    LSE --> W["w_i = exp(LSE_i - LSE)，sum_i w_i = 1"]
    W --> SC["每个 rank 用 w_i 缩放自己的 O_i"]
    S0 -. "O_i 留在本地" .-> SC
    SC --> RS["reduce-scatter：沿 head 维求和并切分"]
    SC --> AR["all-reduce：求和后每 rank 持有全部 head"]
    SHARDS -. "A2A 路径：O_i 与 LSE_i 打包一次 all-to-all" .-> A2A["每 rank 收齐 DCP 份 H_q/DCP 个 head，本地合并"]
    RS --> OUT["全局 attention 输出 O"]
    AR --> OUT
    A2A --> OUT
```

> **读图方法：** 第一遍看实线主干（AG+RS/AR）：只 all-gather 标量 LSE，各 rank 本地按权重缩放 $O_i$ 后规约求和；第二遍看右侧虚线（A2A）：把 $O_i$ 与 $\operatorname{LSE}_i$ 打包进一次 all-to-all，按 head 分发后各自本地合并。

### 9.9.6 DCP 的两类通信路径

`vllm/v1/attention/ops/dcp.py` 提供两类合并路径：

- **AG+RS / AG+AR**：`cp_lse_ag_out_rs`（先 all-gather LSE，本地加权缩放后沿 head 维 reduce-scatter）和 `cp_lse_ag_out_ar`（PCP+DCP 下使用，末尾用 all-reduce 保留全部 head）。
- **A2A**：`dcp_a2a_lse_reduce`（把已算好的局部输出与 LSE 打包做一次 `all_to_all_single`，解包后本地加权合并）及其 direct symmetric-memory 优化路径。

在 MLA 路径中，`MLADCPManager._init_combine` 按如下优先级选定合并函数：
1. `dcp_comm_backend == "a2a"` 且能分配 direct symmetric-memory workspace → direct A2A；
2. 否则 `dcp_comm_backend == "a2a"` → `dcp_a2a_lse_reduce`；
3. 否则开启 PCP → `cp_lse_ag_out_ar`；
4. 否则 → `cp_lse_ag_out_rs`。

`dcp_comm_backend` 与 `dcp_q_replicate`（让各 DCP rank 重复算 Q 投影以省去 query all-gather）的默认值由 `ParallelConfig.set_dcp_defaults` 设为 `"ag_rs"` 与 `False`，特定模型（如 GLM-MoE-DSA、Mistral-Large-4）可在 `verify_and_update_config` 中覆盖默认值为 `"a2a"`。非 MLA 的 FlashAttention 与 FlashInfer 后端同样根据 `dcp_comm_backend` 在 `dcp_a2a_lse_reduce` 和 `cp_lse_ag_out_rs` 间二选一（`vllm/v1/attention/backends/flash_attn.py`、`flashinfer.py`）。

**字节量核对示例：** 设 $\mathrm{DCP}=4, T=8, H_q=128, d_h=128$、bf16（2 byte）。A2A 路径把 fp32 LSE 打包进每 head 额外 $n_{\mathrm{pack}}=2$ 个 bf16 槽（fp32 输出时 $n_{\mathrm{pack}}=1$），总张量形状 `(4, 8, 32, 130)`，总字节 $133{,}120\times2=266{,}240\ \mathrm{B}$（其中 LSE 仅占 $4{,}096\ \mathrm{B}$）。注意字节数不能直接等同耗时，实际快慢取决于互联与 kernel 支持。

[源码] `vllm/v1/attention/ops/dcp.py` - `MLADCPManager`、`cp_lse_ag_out_rs`、`cp_lse_ag_out_ar`、`dcp_a2a_lse_reduce`、`_lse_weighted_combine`

[源码] `vllm/v1/attention/ops/dcp.py` - `split_dcp_context_queries`、`run_split_fa2_dcp_context_attention`

[源码] `vllm/v1/worker/gpu/cp_utils.py` - `check_attention_cp_compatibility`

[测试] `tests/distributed/test_dcp_a2a.py` - `TestLSEWeightedCombine`、`test_distributed_packed_a2a_matches_reference`

[测试] `tests/distributed/test_context_parallel.py` - `test_cp_generation`

### 9.9.7 Context Parallel 与 KV Cache

开启 DCP 后，被分片的注意力 KV（`AttentionSpec.dcp_sharded=True`）每个逻辑 block 覆盖 $B_{\mathrm{blk}}\times\mathrm{DCP}$ 个 token（`resolve_dcp_kv_block_size`），而 Mamba/GDN 等复制状态不乘 $\mathrm{DCP}$。单请求在每张卡上最多需要的 block 数及每 rank 本地 token 数上界为：

$$
n_{\mathrm{blk}}^{\max}=\Big\lceil\frac{S_{\max}}{B_{\mathrm{blk}}\,\mathrm{DCP}}\Big\rceil,\qquad
S_{\mathrm{loc},r_{\mathrm{dcp}}}\le\Big\lceil\frac{S}{\mathrm{DCP}}\Big\rceil+I_{\mathrm{il}}-1
$$

**白话：** 一个逻辑 block 跨了 $\mathrm{DCP}$ 张卡，所以每卡需要的 block 数缩小到约 $1/\mathrm{DCP}$；由于每轮按 $I_{\mathrm{il}}$ 个连续 token 分片，排在前面的 rank 最多比平均值多拿 $I_{\mathrm{il}}-1$ 个 token。

**其中：** $S_{\max}$ 为 `max_model_len`，$B_{\mathrm{blk}}$ 为本地 `block_size`，$n_{\mathrm{blk}}^{\max}$ 为单请求最大 block 数，$S_{\mathrm{loc},r_{\mathrm{dcp}}}$ 为 rank $r_{\mathrm{dcp}}$ 本地存的 token 数。

**怎么算出来：**

1. 每虚拟 block 管 $B_{\mathrm{blk}}\mathrm{DCP}$ 个 token，故 $S_{\max}$ 需 $\lceil S_{\max}/(B_{\mathrm{blk}}\mathrm{DCP})\rceil$ 块；
2. 设整轮数 $n_{\mathrm{rnd}}=\lfloor S/(I_{\mathrm{il}}\mathrm{DCP})\rfloor$、余数 $n_{\mathrm{rest}}=S\bmod(I_{\mathrm{il}}\mathrm{DCP})$，则 $S_{\mathrm{loc},r_{\mathrm{dcp}}}-S/\mathrm{DCP}\le \min(I_{\mathrm{il}},n_{\mathrm{rest}})-n_{\mathrm{rest}}/\mathrm{DCP}<I_{\mathrm{il}}$，因两侧取整后严格小于，故至多为 $\lceil S/\mathrm{DCP}\rceil+I_{\mathrm{il}}-1$。

算例：$S_{\max}=131072, B_{\mathrm{blk}}=64, \mathrm{DCP}=4$ 时 $n_{\mathrm{blk}}^{\max}=512$（不开 DCP 为 2048）；$S=10, \mathrm{DCP}=4, I_{\mathrm{il}}=2$ 时 rank 0 存 4 个 token，恰好达到上界 $\lceil10/4\rceil+2-1=4$。

在 P/D 分离场景下，`VllmConfig.adjust_dcp_kv_cache_interleave_size` 会在 EngineCore 做显存 profiling 之前，自动把 `cp_kv_cache_interleave_size` 对齐到本地最小 `block_size`（前提是用户未显式传入 `--cp-kv-cache-interleave-size`，否则 `_allow_auto_resolve_cp_interleave_size` 为 `False` 而跳过自动对齐），随后通过 `set_kv_cache_layout` 下发各 Worker。该自动对齐适用于 **`NixlPullConnector`** 以及 **`MoRIIOConnector`**（后者仅在未开投机解码、未显式设旧参数 `dcp_kv_cache_interleave_size > 1` 时，按被 DCP 分片的 KV group 计算最小块大小）。

[源码] `vllm/v1/core/kv_cache_utils.py` - `resolve_dcp_kv_block_size`

[源码] `vllm/config/vllm.py` - `VllmConfig.adjust_dcp_kv_cache_interleave_size`

---

## 9.10 Executor backend：谁启动 Worker，谁传 RPC

> **本节先看：** Executor 是 EngineCore 与 Worker 之间的执行桥梁。理解四个内置后端的适用场景，就知道“控制面 RPC 怎么发”和“数据面 NCCL 怎么跑”为什么分属两条通道。

### 9.10.1 factory 与默认 backend 选择

`Executor.get_class`（`vllm/v1/executor/abstract.py`）把 `distributed_executor_backend` 映射到具体类：若是 `Executor` 子类则直接用；若是字符串则按 `ray` → `RayExecutorV2`、`mp` → `MultiprocExecutor`、`uni` → `UniProcExecutor`、`external_launcher` → `ExecutorWithExternalLauncher` 匹配，其余字符串按全限定类名导入并校验。

```mermaid
flowchart TD
    A[Executor.get_class] --> T{backend 本身是 Executor 子类?}
    T -- 是 --> X1[直接使用该类]
    T -- 否 --> C{backend 字符串}
    C -- ray --> R2[RayExecutorV2]
    C -- mp --> M[MultiprocExecutor]
    C -- uni --> U[UniProcExecutor]
    C -- external_launcher --> E[ExecutorWithExternalLauncher]
    C -- 其他字符串 --> X2[按全限定名导入并校验为 Executor 子类]
```

> **读图方法：** 常见配置走中间四条分支；最上方和最下方是留给自定义 Executor 扩展的两个入口。

当用户未显式指定 `distributed_executor_backend` 且 `world_size_across_dp > 1` 时，`ParallelConfig.__post_init__` 按自上而下的优先级自动补全（`world_size == 1` 且未设置时默认 `uni`，但 CPU 平台在 `check_and_update_config` 中会把 V1 multiprocessing 开启时的 `uni` 改为 `mp` 以便每 worker 独立设置 OpenMP 环境）：

```mermaid
flowchart TD
    S[backend 未显式设置且 world_size_across_dp > 1] --> A{TPU 且 SPMD?}
    A -- 是 --> U[uni]
    A -- 否 --> B{CUDA 且 nnodes > 1?}
    B -- 是 --> M1[mp]
    B -- 否 --> C{CUDA 且本机 GPU 数 < world_size?}
    C -- 是 --> ERR[ValueError]
    C -- 否 --> D{data_parallel_backend == ray?}
    D -- 是 --> R1[ray]
    D -- 否 --> E{Ray 可用且在 placement group 内?}
    E -- 是 --> R2[ray]
    E -- 否 --> M2[mp]
```

> **读图方法：** 从上往下第一个命中的“是”就定案。注意 CUDA 单机 GPU 不足会直接抛 `ValueError`（提示显式设 `ray` 或 `--nnodes`），不会静默切到 Ray；另外 `nnodes > 1` 仅允许 `mp`、`uni` 或 `external_launcher`。

[源码] `vllm/v1/executor/abstract.py` - `Executor.get_class`

[源码] `vllm/config/parallel.py` - `ParallelConfig.__post_init__`

### 9.10.2 `UniProcExecutor`

`UniProcExecutor` 在 EngineCore 进程内直接构造一个 `WorkerWrapperBase(rpc_rank=0)`，依次完成 `init_worker`、`init_device`、`load_model`（Elastic EP 扩容启动时改走 `elastic_ep_execute`）及 `update_block_size_for_backend`，省去多进程 IPC，适合单卡运行和本地调试。

[源码] `vllm/v1/executor/uniproc_executor.py` - `UniProcExecutor`

### 9.10.3 `MultiprocExecutor`

`MultiprocExecutor` 用共享内存或 TCP `MessageQueue` 把 Worker RPC 广播给所有本地 `WorkerProc`；各 `WorkerProc` 在 `worker_busy_loop` 中接收并执行方法，真正的 TP/PP/EP 张量通信则走 GPU 设备通信组。

```mermaid
flowchart LR
    EC[EngineCore] -->|RPC name and args| MQ[Message queue]
    MQ --> W0[WorkerProc 0]
    MQ --> W1[WorkerProc 1]
    W0 <--> |NCCL / CopyEngine| W1
    W0 -->|result| OUT[Output queue]
    W1 -. 仅被选中或需聚合时回复 .-> OUT
    OUT --> EC
```

> **读图方法：** 实线是控制面 RPC 与返回值，双向箭头是 GPU 数据面通信。所有 Worker 都会执行前向，但默认只有 §9.6.6 算出的 $\mathrm{rank}_{\mathrm{out}}$ 把 `ModelRunnerOutput` 放回输出队列。

控制面与数据面解耦意味着：**若日志显示所有 Worker 都收到了 `execute_model` 却卡住，问题在数据面（collective 顺序、shape 或 NCCL 网络），不在控制面队列。**

**spawn 并发启动加速：** 当使用 `spawn`（`inherited_fds is None`）、本机 Worker 数大于 1、非 CPU 平台且 NUMA 绑定（已在 `_init_executor` 提前解析完自动状态）未启用时，`_can_start_workers_concurrently` 返回真，由 `_start_workers_concurrently` 用线程池并发拉起本机所有 Worker，避免 `spawn` 重复 import Python 模块串行排队；句柄仍按 rank 顺序登记到 `unready_workers` 以便中途失败统一清理。

[源码] `vllm/v1/executor/multiproc_executor.py` - `MultiprocExecutor`、`WorkerProc`、`collective_rpc`、`_can_start_workers_concurrently`、`_start_workers_concurrently`

[测试] `tests/distributed/test_multiproc_executor.py` - `test_multiproc_executor_collective_rpc`

### 9.10.4 `RayExecutorV2`：Ray 只管资源编排

指定 `distributed_executor_backend="ray"` 时使用 `RayExecutorV2`。它直接继承 `MultiprocExecutor`（`uses_ray = True`, `supports_pp = True`）：**Ray 只负责通过 placement group 把 `RayWorkerProc` actor 放到目标节点和 GPU 上；actor 就位之后，控制面仍走 `MessageQueue`（driver 同节点走共享内存，跨节点走 TCP），数据面仍走 NCCL / PPTransport。**

其关键启动细节是**不改写 `CUDA_VISIBLE_DEVICES`**：先按 placement group bundle 延迟创建各 actor，收集每个 actor 实际拿到的节点与物理 GPU id，再通过 `initialize_worker` 把 `local_rank` 和 `assigned_physical_gpu_ids` 一起交给 Worker；driver 节点本身也不强制要求有 GPU。

```mermaid
flowchart TD
    D[driver：RayExecutorV2._init_executor] --> P[initialize_ray_cluster：取得 placement group]
    P --> B[按节点排序 bundle，为每个 rank 分配 bundle]
    B --> Q[创建广播 MessageQueue：driver 节点共享内存，其余 TCP]
    Q --> A[按 bundle 创建 RayWorkerProc actor，延迟初始化]
    A --> G[收集每个 actor 的节点与物理 GPU id]
    G --> I[initialize_worker：传入 local_rank 与物理 GPU id]
    I --> R[收集响应 MQ 句柄，启动 worker_busy_loop]
    R --> W[wait_until_ready 屏障后开始收发 RPC]
```

> **读图方法：** Ray 只出现在前两步（placement group）和第四步（拉起 actor）；从 `initialize_worker` 之后，执行和通信路径与 `MultiprocExecutor` 完全一致。使用 Ray 不会自动消除 NCCL 网络或拓扑问题。

[源码] `vllm/v1/executor/ray_executor_v2.py` - `RayExecutorV2`、`RayWorkerProc`

### 9.10.5 `ExecutorWithExternalLauncher`

面向 `torchrun` 等外部启动器：外部系统已按 rank 拉起进程，Worker 通过环境变量 `RANK`、`LOCAL_RANK`、`MASTER_ADDR`、`MASTER_PORT` 走 `env://` 初始化。配置会强制设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0`，每个进程创建一个本地 Worker，并要求所有 ranks 收到确定性相同的输入顺序（§9.3.1 已说明该模式下 `world_size` 包含 DP）。

此外，各 rank 本地测得的可用 KV 显存必须对齐到全局最小值，才能保证所有 rank 算出相同的 KV block 数：

$$
M_{\mathrm{avail}}=\min_{g}\,M_{\mathrm{avail},g}
$$

**白话：** 每张卡各自测出还能给 KV Cache 分多少字节，全局取最小值，所有 rank 统一按最紧的那张卡分配。

**其中：** $M_{\mathrm{avail},g}$ 为 rank $g$ 本地测得的可用 KV 字节数，$M_{\mathrm{avail}}$ 为对齐后全局值（单位 byte）。

**怎么算出来：** 各 rank 先调用父类 `determine_available_memory`，再在 `get_world_group().cpu_group` 上做 `ReduceOp.MIN` all-reduce。算例：四卡测得 $(30.2, 29.8, 30.5, 29.9)\ \mathrm{GiB}$，对齐后全组按 $29.8\ \mathrm{GiB}$ 分配。

**核对：** 见 `ExecutorWithExternalLauncher.determine_available_memory`（`vllm/v1/executor/uniproc_executor.py`）。

---

## 9.11 从单机扩展到多机

> **本节先看：** 跨节点后，卡间互联带宽骤降、启动参数变多、网络平面分叉。多机部署的核心原则是“高频通信留机内，启动事实全网一致，网络连通分层验证”。

### 9.11.1 单机优先把高频通信留在高速互联内

TP 和 EP 每层都发生 collective，优先放在节点内 NVLink/NVSwitch 域；PP 只在 stage 边界传激活，DP 的普通请求路径最独立，两者通常更适合作为跨节点边界。这是经验布局，最终以实测为准。

```mermaid
flowchart TB
    subgraph N0[Node 0]
        G00[GPU0]
        G01[GPU1]
        G00 <-->|high-frequency TP| G01
    end
    subgraph N1[Node 1]
        G10[GPU0]
        G11[GPU1]
        G10 <-->|high-frequency TP| G11
    end
    G00 -->|PP peer: TP rank 0| G10
    G01 -->|PP peer: TP rank 1| G11
```

> **读图方法：** 高频双向箭头（TP）留在各自节点内部，跨节点的单向箭头（PP）只在 stage 边界出现且按相同 TP rank 一一配对。

### 9.11.2 启动参数必须形成同一事实

多机启动至少需在全部节点上一致核对：master 地址与端口、`nnodes` / `node_rank`、`world_size` / `local_world_size`、设备可见性、模型与 tokenizer 路径、网卡接口与软件栈 ABI。任意一处不一致往往不会立刻报错，而是让部分 rank 永久卡在 rendezvous。

多机 `mp` 下，一个 DP engine 的 Worker 数均分到它所跨的 $n_{\mathrm{node}}$ 个节点上：

$$
W_{\mathrm{local}}=\frac{W_{\mathrm{engine}}}{n_{\mathrm{node}}},\qquad
r_{\mathrm{eng}}=i_{\mathrm{node}}\,W_{\mathrm{local}}+\ell,\quad \ell=0,\dots,W_{\mathrm{local}}-1
$$

**白话：** 一个 engine 跨几台机器，每台分一样多的 Worker；第 $i_{\mathrm{node}}$ 台机器上的第 $\ell$ 个 Worker，编号就是前面所有机器的 Worker 总数加 $\ell$。

**其中：** $n_{\mathrm{node}}$ 是 `nnodes_within_dp`，$i_{\mathrm{node}}$ 是 `node_rank_within_dp`，$W_{\mathrm{local}}$ 是 `local_world_size`，$r_{\mathrm{eng}}$ 是 engine 内全局 rank。

**怎么算出来：** 算例：`TP=8, PP=2, PCP=1`（$W_{\mathrm{engine}}=16$）跨 2 台 8 卡机，$W_{\mathrm{local}}=8$，节点 1 第 3 个 Worker 的 $r_{\mathrm{eng}}=1\times8+3=11$。若节点 1 误把 `nnodes` 写成 1，会算出起始编号 0 与节点 0 冲突导致永久等待。

**核对：** 见 `ParallelConfig.nnodes_within_dp`、`ParallelConfig.local_world_size`（`vllm/config/parallel.py`）和 `MultiprocExecutor`（`vllm/v1/executor/multiproc_executor.py`）。

### 9.11.3 hostname 可达不等于 collective 可达

控制面 TCP、Gloo 和 NCCL 可能走不同网卡或传输协议。排查多机网络时按四层逐级验证：
1. 进程 rendezvous 是否完成；
2. CPU group（Gloo）小对象通信是否正常；
3. GPU group（NCCL）最小张量 collective 是否成功；
4. 大 payload 是否受 RDMA、MTU 或防火墙限制。

---

## 9.12 通信与计算重叠：优化之前先守住正确性

> **本节先看：** 并发重叠是提升多卡利用率的关键手段，但前提是“真异步、无依赖、不踩 buffer”。本节拆清重叠的理论上限，以及 vLLM 中整图级重叠机制 **DBO（Dual Batch Overlap）** 的两种调度策略。

### 9.12.1 重叠依赖三个条件与 DBO

真正把通信藏在计算后面，必须同时满足三个条件：通信是异步提交的、中间存在无数据依赖的独立计算、通信完成前 buffer 不被覆写或释放。

```mermaid
sequenceDiagram
    participant C as Compute stream
    participant M as Communication
    C->>M: launch async collective
    C->>C: run independent work
    M-->>C: completion event
    C->>C: consume communicated result
```

> **读图方法：** 第一遍追实线：提交异步通信 → 立刻去做独立计算 → 收到完成事件后再消费结果。如果提交后紧接着 `wait()`，中间那一步就没有机会发生，时间线退回串行。

源码里两种情形都存在：
- **真正重叠**：`modular_kernel.py` 的 `_finalize` 先调用 `finalize_async`，趁 combine 在途时先算 shared experts，最后才调用 `receiver()` 取回结果。
- **非重叠异步**：`dcp_a2a_lse_reduce` 虽传了 `async_op=True`，但紧接着就 `work.wait()`，仅用于获取 work 句柄而非重叠。

理论上，重叠最多能省下较短那一段的时间：

$$
\Delta t_{\mathrm{layer}}^{\mathrm{serial}}=\Delta t_{\mathrm{compute}}+\Delta t_{\mathrm{comm}},\qquad
\Delta t_{\mathrm{layer}}^{\mathrm{ov}}\ \ge\ \max\big(\Delta t_{\mathrm{compute}},\ \Delta t_{\mathrm{comm}}\big)
$$

**白话：** 串行是计算加通信；并行重叠再理想也不可能比最长的那一段更短，所以最多省掉较短的一段（$\le\min(\Delta t_{\mathrm{compute}},\Delta t_{\mathrm{comm}})$）。

**其中：** $\Delta t_{\mathrm{compute}}, \Delta t_{\mathrm{comm}}$ 是一层的计算与通信耗时，$\Delta t_{\mathrm{layer}}^{\mathrm{serial}}, \Delta t_{\mathrm{layer}}^{\mathrm{ov}}$ 为串行与重叠耗时（单位 ms 或 s）。

**怎么算出来：** 算例：计算 $0.8\ \mathrm{ms}$、通信 $0.6\ \mathrm{ms}$，串行 $1.4\ \mathrm{ms}$，理想重叠 $\ge0.8\ \mathrm{ms}$，最多省 $0.6\ \mathrm{ms}$（约 43%）；若通信仅 $0.1\ \mathrm{ms}$，最多省 $0.1\ \mathrm{ms}$。

**核对：** 这是理论上限；实际重叠效果受同步开销与硬件资源竞争制约，需用 profiler 时间线核实。

**DBO（Dual Batch Overlap）：** 把一个 batch 拆成两个 microbatch（`enable_dbo=True` 时 `num_ubatches=2`），在 `UBatchContext`（`vllm/v1/worker/ubatching.py`）下交替执行：一个做通信时另一个做计算。只有 token 数超过阈值（`dbo_decode_token_threshold` 默认 32、`dbo_prefill_token_threshold` 默认 512，且不小于 `num_ubatches`）才拆分，避免小 batch 拆分后多付一次固定通信延迟 $\alpha$。

`ParallelConfig.dbo_schedule` 支持两种调度策略（未指定时自动推导）：
- **`dispatch-combine-overlap`**（默认用于 MoE / 多 DP / EP 场景）：在 `compute_stream` 与 `comm_stream` 两条流间借 GPU event 交错重叠 MoE 的 dispatch/combine 与计算；
- **`all-reduce-overlap`**（纯 TP 默认，即 `TP > 1`、`DP == 1` 且未开 EP）：用于在纯 TP 路径下重叠 TP all-reduce，由单 rank 本地决定是否拆分微批（拆分步走 eager）。

DBO 当前不兼容 LoRA、PP、PCP、hybrid 模型、encoder-only 模型、encoder-decoder 模型（无论何种 `dbo_schedule` 均拒绝）和 `PIECEWISE` CUDA Graph（DBO 仅捕获 `FULL` graph）；多模态模型在 `dispatch-combine-overlap` 下不支持，但在 `all-reduce-overlap` 下放行（`VllmConfig._get_dbo_unsupported_features`）；CPU 平台会自动关闭 DBO。

```mermaid
flowchart LR
    subgraph CS["compute stream"]
        direction LR
        cA["A 计算 0.4ms"] --> cB["B 计算 0.4ms"] --> cA2["下一层 A 计算"]
    end
    subgraph MS["comm stream"]
        direction LR
        mA["A 通信 0.3ms"] --> mB["B 通信 0.3ms"]
    end
    cA --> mA
    cB --> mB
    mA --> cA2
```

> **读图方法：** 箭头表示**数据依赖**。`mA`（A 的通信）和 `cB`（B 的计算）之间没有箭头，说明 B 的计算无需等 A 的通信，二者并行推进，从而把 A 的通信时间盖在 B 的计算背后。

[源码] `vllm/config/parallel.py` - `ParallelConfig.enable_dbo`、`ParallelConfig.dbo_schedule`

[源码] `vllm/v1/worker/ubatching.py` - `UBatchContext`

[源码] `vllm/config/vllm.py` - `VllmConfig._get_dbo_unsupported_features`

### 9.12.2 collective 顺序是全组协议

单看任何一端似乎无害的调用，只要顺序错位就会在多卡上立刻 hang：

```text
rank 0: all_reduce(A) -> all_gather(B)
rank 1: all_gather(B) -> all_reduce(A)
```

分布式正确性不仅要求“每个 rank 调用了同一集合的算子”，更要求**组别、顺序、shape、dtype 和调用次数**完全一致。

### 9.12.3 graph capture 又增加一层约束

CUDA Graph 要求地址稳定且算子可捕获；跨 rank replay 还要求所有参与 rank 对 graph mode、padding shape 和 collective 顺序达成一致。§9.7.6 的 `dispatch_cg_and_sync_dp` / `sync_cudagraph_and_dp_padding`（以及 CPU 与 `forward_context` 兜底路径上的 `coordinate_batch_across_dp`）正是将调度、CUDA Graph 与多卡约束汇合在一处的典型机制。

---

## 9.13 启动与一次执行的完整调用链

> **本节先看：** 把前 12 节拆开看的零件拼回三条完整时间线：系统怎么从配置一路拉起到可服务，TP+PP 的一步怎么走，DP+EP 的一个波次怎么协同。

### 9.13.1 启动阶段

从命令行参数到开始接请求，每一步都为下一步建立不可变事实（rank、设备、通信组、权重分片、PP 传输通道与 KV 块数）：

```mermaid
flowchart TD
    A[EngineArgs / VllmConfig] --> B[ParallelConfig validation]
    B --> C[EngineCoreClient selection]
    C --> D[Create one or multiple EngineCore]
    D --> E[Executor.get_class]
    E --> F[Start Worker processes or actors]
    F --> G[init_device and distributed environment]
    G --> H[initialize_model_parallel groups]
    H --> I[load_model + create_pp_transport]
    I --> I2[get_kv_cache_layer_configs + determine_available_memory]
    I2 --> I3[plan_kv_cache：算出 KV block 数]
    I3 --> J[initialize_from_config：分配本地 KV cache]
    J --> K[compile and warm up]
```

> **读图方法：** 自上而下按因果顺序读。重点留意 `I` 到 `J` 之间：`load_model` 末尾创建 `PPTransport` 后，再测可用显存并计算 KV block 数（因此传输缓冲区已被计入显存预算），最后才分配 KV Cache 并编译预热。

源码落点：`WorkerProc` 依次调 `init_device`、`load_model`（含 `create_pp_transport`）；随后 `EngineCore._initialize_kv_caches`（`vllm/v1/engine/core.py`）依次执行 `get_kv_cache_layer_configs` → `adjust_dcp_kv_cache_interleave_size` → `determine_available_memory` → `plan_kv_cache` → `initialize_from_config` → `compile_or_warm_up_model`。

### 9.13.2 运行阶段：TP+PP 的一个 step

一次 TP+PP step 由 `execute_model` 和 `sample_tokens` 两次 RPC 组成，激活沿 `PPTransport` 前传，采样结果沿 `PPBroadcast` 广播回前面各 stage：

```mermaid
sequenceDiagram
    participant EC as EngineCore
    participant EX as Executor
    participant P0 as PP0 TP group
    participant P1 as PP1 TP group
    EC->>EC: Scheduler.schedule
    EC->>EX: execute_model(SchedulerOutput)
    EX->>P0: broadcast same RPC
    EX->>P1: broadcast same RPC
    P0->>P0: TP local matmul and collectives
    P0-->>P1: PPTransport send/recv IntermediateTensors
    P1->>P1: TP local matmul and collectives
    P1-->>EX: forward 结束，等待 sampling
    EX-->>EC: execute 阶段完成
    EC->>EX: sample_tokens(grammar)
    EX->>P0: sampling RPC，PPHandler.receive 接收 token 广播
    EX->>P1: sampling RPC，末 stage 采样并 broadcast
    P1-->>EX: output rank 返回结果
    EX-->>EC: ModelRunnerOutput
```

> **读图方法：** 第一遍看 `execute_model`：所有 stage 跑完各自层的 TP 计算，经 `PPTransport` 交接激活，此时尚未产生 token；第二遍看 `sample_tokens`：只有末 stage 采样，非末 stage 在此阶段接收采样/draft 广播，最后由 $\mathrm{rank}_{\mathrm{out}}$ 返回 `ModelRunnerOutput`。

### 9.13.3 运行阶段：DP+EP 的一个 wave

一次 DP+EP 波次由空闲 engine 收到新请求拉起，由引擎间 `sync_dp_state` 收尾：

```mermaid
sequenceDiagram
    participant C as DP Coordinator
    participant E0 as EngineCore DP0
    participant E1 as EngineCore DP1
    participant W0 as EP ranks from DP0
    participant W1 as EP ranks from DP1
    Note over E0: 前端把新请求发给 E0，E0 上报 start_wave
    C-->>E1: START_DP_WAVE（排除 E0，唤醒空闲 engine）
    Note over E0,E1: 各自 busy loop 独立推进，不逐 step 等 coordinator
    E0->>W0: execute real batch
    E1->>W1: execute batch or dummy batch
    W0->>W1: route and dispatch all-to-all
    W1->>W0: combine all-to-all
    E0-->>E1: sync_dp_state（含可选 PrefillHold 状态）
    Note over E0,E1: 全局均无未完成请求后发 wave_complete，集体暂停
```

> **读图方法：** 第一遍盯中间的实线：空闲的 E1 靠 `execute_dummy_batch` 陪跑 EP all-to-all；第二遍盯虚线：coordinator 只在波次开头广播 `START_DP_WAVE`，波次何时结束由各 engine 自己通过 `sync_dp_state` 判定。

---

## 9.14 性能模型：先估字节，再看时间线

> **本节先看：** 遇到“加了卡却没变快”时，先用两个最简公式做量级体检：单次通信是不是卡在固定延迟 $\alpha$，多卡扩展效率到底掉在通信还是计算。

### 9.14.1 alpha-beta 通信模型

一次集合通信的耗时可用经典 alpha-beta 模型近似：

$$
\Delta t_{\mathrm{comm}}\approx n_{\mathrm{phase}}\alpha+\frac{M_{\mathrm{payload}}}{\beta}
$$

**白话：** 通信耗时 = 启动握手的固定延迟（几轮付几次） + 数据量除以有效带宽。数据很小时几乎全是延迟，数据很大时才看带宽。

**其中：** $\Delta t_{\mathrm{comm}}$ 为耗时（s），$n_{\mathrm{phase}}$ 为通信阶段数，$\alpha$ 为单阶段固定延迟（s），$M_{\mathrm{payload}}$ 为传输字节数（byte），$\beta$ 为有效带宽（byte/s，若给 bit/s 需除以 8）。

**怎么算出来：** 算例（教学数字，$n_{\mathrm{phase}}=1, \alpha=10\ \mathrm{\mu s}, \beta=400\ \mathrm{GB/s}=4\times10^{11}\ \mathrm{B/s}$）：
- decode 1 token（$D=8192$, bf16）：$M_{\mathrm{payload}}=16\ \mathrm{KiB}$，传输仅 $0.041\ \mathrm{\mu s}$，总耗时 $\approx 10.04\ \mathrm{\mu s}$（99.6% 是 $\alpha$）；
- prefill 8192 tokens：$M_{\mathrm{payload}}=128\ \mathrm{MiB}$，传输 $335.5\ \mathrm{\mu s}$，总耗时 $\approx 345.5\ \mathrm{\mu s}$（$\alpha$ 仅占 3%）。

**核对：** 这是教学估算模型，教学代码 `collective_time_us`（`examples/ch09_parallel_topology.py`）实现同一公式——注意其参数 `bandwidth_gbps` 单位是 **Gb/s（千兆比特每秒，gigabits/s）** 而非 GB/s，把上例 $\beta=400\ \mathrm{GB/s}$ 传入函数时必须换算为 `3200`（$400\ \mathrm{GB/s}=3200\ \mathrm{Gb/s}$），否则结果会差 8 倍。它能帮你判断该“减少通信次数”还是“压缩传输字节”，但不能替代真实 NCCL profile。

### 9.14.2 扩展效率

设单卡吞吐为 $\mathrm{thr}(1)$、$n_{\mathrm{GPU}}$ 卡吞吐为 $\mathrm{thr}(n_{\mathrm{GPU}})$：

$$
\mathrm{speedup}=\frac{\mathrm{thr}(n_{\mathrm{GPU}})}{\mathrm{thr}(1)},\qquad
\mathrm{efficiency}=\frac{\mathrm{thr}(n_{\mathrm{GPU}})}{n_{\mathrm{GPU}}\,\mathrm{thr}(1)}=\frac{\mathrm{speedup}}{n_{\mathrm{GPU}}}
$$

**白话：** speedup 表示快了几倍，efficiency 表示每多投入一张卡平均拿回了多少比例的回报（理想为 1）。

**其中：** $\mathrm{thr}$ 单位为 token/s（同负载、同口径比较），$\mathrm{speedup}$ 与 $\mathrm{efficiency}$ 无单位。

**怎么算出来：** 算例：$\mathrm{thr}(1)=1000\ \mathrm{token/s}$、$\mathrm{thr}(4)=3200\ \mathrm{token/s}$ 得 $\mathrm{speedup}=3.2, \mathrm{efficiency}=0.8$；若分卡后显存余量增大支持更大 batch（如 $\mathrm{thr}(4)=4400$），efficiency 甚至可超 1（1.1）。

**核对：** 度量定义，第 10 章展开实测方法。效率低未必是通信锅，也常来自每卡 GEMM 太小、PP stage 不均、EP 热点倾斜、DP 长短请求扎堆或 CPU 准备成为瓶颈。

### 9.14.3 并行方式的成本轮廓

汇总六种并行的主要成本与风险，方便定位瓶颈时对照本节和前文模型：

| 方式 | 高频成本 | 容量收益 | 典型风险 |
|---|---|---|---|
| TP | 每层 collective（§9.14.1） | 权重按 TP 分片 | 小 batch latency 上升 |
| PP | stage 边界激活传输 | layers 按 PP 分片 | 气泡、stage 负载不均 |
| DP | 模型与 KV 副本 | 请求吞吐扩展 | 负载不均、显存重复 |
| EP | 每 MoE 层 token 交换（§9.8.4） | experts 分片 | 热点 skew、all-to-all |
| PCP | prefill gather 与原序重排 | 长 prompt 分摊 | 功能限制、重排开销 |
| DCP | attention 局部输出 LSE 合并 | 长上下文 decode 分摊 | backend/LSE 约束 |

---

## 9.15 配置前的检查清单

> **本节先看：** 真正启动多卡服务前，花三分钟把拓扑、容量、通信三张清单过一遍，能避开 80% 的无声 hang 和启动 OOM。

### 9.15.1 拓扑

在写启动命令前先手工写出并核对以下五项：

- 明确写出 `TP、PP、DP、EP、PCP、DCP` 的具体值；
- 算出单 DP engine Worker 数 $W_{\mathrm{engine}}$ 与跨 DP 总 Worker 数 $W_{\mathrm{all\_dp}}$；
- 列出关键 rank 的 node、local rank、逻辑 GPU `cuda:g` 与四维坐标；
- 写出 TP / PP / DP / EP / PCP / DCP 各通信组成员；
- 核对 DCP 整除约束、PCP 模型/graph 限制以及 `external_launcher` 下 `world_size` 语义。

### 9.15.2 容量

核对显存不要只算模型权重，至少检查五处占用：

- 每 rank 权重与量化 scale/metadata 占用；
- CUDA context、编译产物、CUDA Graph capture 与 PP 传输缓冲区的额外显存；
- 每个 DP engine 的 KV Cache 预算互相独立；
- PP 首尾 stage 的非层参数（embedding / `lm_head`）与余数层分配是否平衡；
- EP 每 rank 专家数及热点时的临时激活缓冲峰值。

### 9.15.3 通信

确认数据面和互联符合预期：

- 高频 collective（TP / EP）是否落在高速互联域内，还是意外跨节点；
- NCCL / Gloo 实际绑定的网卡与 transport（以及 `VLLM_PP_TRANSPORT` 实际选了 copy engine 还是 NCCL）；
- 各 rank 的 tensor shape、dtype 和 collective 调用顺序是否一致；
- 异步 send / all2all buffer 在完成信号前是否被提前复用；
- profiler 时间线中 compute 与 communication 是否真的发生重叠。

---

## 9.16 分层排查多 GPU 故障

> **本节先看：** 多卡排障最忌盲改环境变量。把症状分成“启动 hang、运行 hang、OOM、算错数、没加速”五类，按从外到内的分层树逐级收窄范围。

### 9.16.1 初始化 hang

遇到启动阶段卡死，按下面五层从上往下排查，不要跳步：

```mermaid
flowchart TD
    A[Startup hang] --> B{所有进程都启动了吗}
    B -- 否 --> C[检查 launcher、资源与日志]
    B -- 是 --> D{rendezvous 完成吗}
    D -- 否 --> E[检查 master addr/port/world size]
    D -- 是 --> F{CPU group collective 正常吗}
    F -- 否 --> G[检查路由、防火墙、接口]
    F -- 是 --> H{GPU collective 正常吗}
    H -- 否 --> I[检查 device binding、NCCL、拓扑]
    H -- 是 --> J[检查模型 load/warmup 的 rank 分支]
```

> **读图方法：** 每一层菱形都是一个可单独验证的里程碑：先确认进程全起来了，再确认 rendezvous、Gloo、NCCL 依次通过，最后才查模型加载里的 rank 分支差异。

### 9.16.2 运行中 hang

先定位最后一个所有 ranks 都完成的逻辑事件，再逐项对比每个 rank 接下来的操作：

1. 收到的 RPC 方法名是否一致；
2. 参与的 process group 是否一致；
3. collective 类型与调用序号是否一致；
4. 输入张量的 shape、dtype、device 是否一致；
5. 是否有某个 rank 已因异常退出；
6. PP `send`/`recv` 与 `PPHandler` 广播（含 `recv_drafts`）是否严格成对；
7. MoE 空闲 DP rank 是否仍按波次参与 dummy step。

### 9.16.3 OOM

多卡 OOM 常出现在单张“最挤的卡”上，优先排查：

- 分片不均（PP 多一层、EP 多一个专家或首尾 stage 额外持有 embedding/`lm_head`）；
- KV Cache 预算按全局最紧的卡对齐后仍被后续临时缓冲突破；
- CUDA Graph capture 或热点 EP token skew 推高单卡峰值；
- local rank 换算错误导致两个 Worker 挤在同一 GPU 上。

### 9.16.4 输出错误但不 hang

静默算错往往来自跨 rank 归约或重排契约被破坏，按以下清单逐项检查：

- Row Parallel 偏置是否被每个 rank 重复相加；
- Column Parallel gather 拼接维度或 DCP rank 排序是否错位；
- PP `IntermediateTensors` 的 key、dtype、row shape 或序列并行切分是否不匹配；
- EP combine 是否正确还原源 token 顺序并乘路由权重；
- PCP gather 后是否恢复原逻辑顺序，MoE padding 掩码是否按 $\mathrm{PCP}\times\hat T$ 展开；
- DCP 是否用 LSE 加权（且空 shard 为 $-\infty$、底数 $e$ 与 2 匹配）而非简单平均；
- 异步 send buffer 是否在完成前被覆写。

### 9.16.5 性能没有扩展

多卡吞吐或延迟没达到预期时，先抓 profiler 时间线再按四层定位：

```mermaid
flowchart TD
    A[Scaling efficiency low] --> B{GPU 有长 idle gap 吗}
    B -- 是 --> C[看 PP bubble、CPU、调度、straggler]
    B -- 否 --> D{collective 占比高吗}
    D -- 是 --> E[看 topology、payload、频次和 overlap]
    D -- 否 --> F{每 rank GEMM 变小了吗}
    F -- 是 --> G[并行度过高或 batch 太小]
    F -- 否 --> H[看 KV、serving 网络与负载分布]
```

> **读图方法：** 先判断 GPU 是“闲着等”（左枝：气泡/慢节点/CPU 瓶颈），还是“忙着通信”（中枝：拓扑/频次/重叠），还是“算得太碎”（右枝：batch 过小或并行度过高）。

---

## 9.17 正确性验证：先证明等价，再谈加速

> **本节先看：** 分布式改动最危险的不是报错，而是跑得更快却悄悄算错。用分层验证和正确性门槛把等价性先钉死。

### 9.17.1 分层验证顺序

验证一条新分布式路径按从底层到端到端的六步推进：

1. **代数层**：小矩阵验证 TP shard 后的 gather/reduce 等价于单卡 matmul。
2. **拓扑层**：打印 rank 坐标与全部 groups，与配置公式逐一核对。
3. **组件层**：单元测试验证 PP 切层、expert map、PCP 双块划分、DCP owner 与 LSE 合并。
4. **模型层**：固定 seed 与 greedy sampling，比较单卡与多卡 logits 与生成结果。
5. **服务层**：比较请求完成数、输出顺序、错误率、abort 与超时行为。
6. **故障层**：主动制造 world size 错误、shape 失配或杀掉单个 worker，确认能及时报错而非无声卡死。

### 9.17.2 浮点比较不能要求逐 bit 相同

Collective 会改变浮点加法结合顺序，TP/EP 还可能切到不同计算 kernel。因此正确性比较应采用合理的 `atol`/`rtol`、logit top-k 一致性或固定 greedy 输出，而非苛求逐 bit 完全相等。

### 9.17.3 任何性能实验都要带正确性门槛

若某项优化提高了吞吐，却出现丢请求、提前截断、偏离采样分布或频繁静默回退，则不算有效优化。第 10 章会把 correctness gate 纳入每一轮 benchmark。

---

## 9.18 随章教学代码

[`examples/ch09_parallel_topology.py`](../../examples/ch09_parallel_topology.py) 不依赖 PyTorch、CUDA 或 NCCL，专门用于验证本章的拓扑和代数不变量（不模拟上游全部配置与后端校验）：

- `ParallelTopology`：rank 坐标以及 TP/PP/DP/EP/PCP/DCP groups；
- `column_parallel_linear`、`row_parallel_linear`、`all_gather_columns`、`all_reduce_sum`：TP 矩阵切分；
- `pipeline_partitions`：默认 PP 层划分；
- `pcp_dual_chunk_assignment`、`pcp_decode_owners`：PCP 双块划分与 decode owner；
- `dcp_token_owner`、`lse_weighted_combine`：DCP owner 与 LSE 加权合并；
- `expert_map`、`dispatch_tokens`、`combine_expert_outputs`：EP 路由与数据流；
- `choose_dp_engine`：内部 DP 负载分数近似；
- `collective_time_us`：alpha-beta 通信估算。

本地运行命令：

```bash
python3 examples/ch09_parallel_topology.py
python3 -m unittest tests.test_ch09_parallel_topology
```

示例输出中 `TP=2, PP=2, DP=2` 会得到每 DP engine 4 个 workers、跨 DP 共 8 个 workers，并与 §9.3 的各 group 列表逐一吻合。

### 9.18.1 为什么教学代码不启动 NCCL

它只验证不依赖硬件的**结构不变量**，不能预测真实 collective 性能，也不能证明多 GPU 路径已在当前机器实测通过。真实多卡运行记录应写入 [`experiments/ch09-distributed.md`](../../experiments/ch09-distributed.md)。

---

## 9.19 建议实验

> **本节先看：** 下面六个实验按从拓扑到故障的顺序递进。每次动手前先写下预期，再记录完整配置、硬件互联与实测结果。

### 实验 A：把配置展开成 rank 表

分别对 `TP=2, PP=1, DP=1`、`TP=2, PP=2, DP=2`、`TP=2, PP=1, DP=1, PCP=2, DCP=2` 打印 rank 坐标与全部 groups，核对每个 rank 在每种启用维度中恰属一个 group 且成员无重复。

### 实验 B：TP 等价性与性能

先用小矩阵验证 Column/Row Parallel 等价于单卡 matmul，再在真实模型上对比 `TP=1` 与 `TP=2`，记录每卡权重显存、prefill/decode 延迟、collective 耗时占比及不同 batch 规模下的变化，不预设 `TP=2` 必然更快。

### 实验 C：PP 传输通道与气泡

使用 `PP=2`，分别在 `VLLM_PP_TRANSPORT=copy_engine`（若硬件支持）与 `nccl` 下记录每 stage 层区间、intermediate tensor specs、传输时间线与在途 batch 队列带来的吞吐/显存权衡。

### 实验 D：DP 负载均衡

构造长短请求混合负载，按时间记录各 DP engine 的 waiting/running/KV 使用率与新请求分配，对比轮询、外部 LB 与内部评分，重点关注 p95/p99 尾延迟。

### 实验 E：EP token skew

在 MoE 模型上记录每层每 rank 的 routed token 直方图、all-to-all 耗时与最慢 rank，固定 workload 与 `all2all_backend` 对比 `linear` 与 `round_robin` 放置（或在支持硬件上对比 `allgather_reducescatter` 与 `flashinfer_nvlink_one_sided`）。

### 实验 F：故障注入

依次人为制造 world size 失配、错误 GPU 绑定、PP tensor shape 失配、运行中终止单个 worker，记录首次可见错误与超时现象，沉淀自己的多卡排障清单。

---

## 9.20 练习题

第一遍建议完成前 5 题，其余留作第二遍对照源码进阶练习：

1. 计算 `TP=4, PP=2, PCP=2, DP=3` 的 $W_{\mathrm{engine}}$ 与 $W_{\mathrm{all\_dp}}$；为什么算出乘积不代表任意模型都能直接运行？请列出 MLA、speculation、DCP 与 CUDA Graph 的主要限制。
2. 为什么启用 `DCP=2` 不需要比 `DCP=1` 多启动两倍 Worker？`initialize_model_parallel` 为什么要把 DCP 组成员按 global rank 排序？
3. 对 `TP=2, PP=2, DP=2` 手工推导 global rank 5 的坐标和它所在的 TP、PP、DP、EP 四个 group。
4. 用一个 $1\times2$ 乘 $2\times1$ 的具体矩阵例子说明 Row Parallel Linear 的 partial outputs 为什么必须相加、不能拼接，且偏置为何只能加一次。
5. 12 层模型设 `PP=5` 时，根据 `get_pp_indices` 写出五个 stage 的层区间，并说明为什么最后一段不拿余数层。
6. 对比 `NcclTransport` 与 `CopyEngineTransport`：两者各自如何处理异步 send 的 buffer 生命周期？为什么在 CUDA NVLink 域内 Copy Engine 能减少非末 stage 的 SM 争用？
7. 为什么普通 dense DP 副本可以各自睡眠，而启用跨 DP 的 MoE EP 时空闲 engine 必须参与波次与 dummy step？`sync_dp_state` 的第三个返回值在开启 `PrefillHold` 时起什么作用？
8. 13 个专家设 `EP=4` 时，写出 `linear` 与 `round_robin` 放置下四个 rank 各自拥有的专家编号。
9. 已知两个 DCP shard 的 $\operatorname{LSE}=(0,\ln 3)$、局部输出 $O_0=[10,2]$、$O_1=[20,6]$，手算精确全局输出，并解释为何简单平均是错的。
10. 设计一个最小实验，判断 `TP=2` 比单卡慢究竟来自 collective 固定延迟 $\alpha$，还是来自每卡 GEMM 规模缩小。

---

## 9.21 常见误解与纠正

下面把多卡初学者最常踩的坑压缩成一一对照的纠偏清单：

1. **误解：多 GPU 就是 TP。** 纠正：并行方式取决于切分对象（权重、层、请求、专家还是上下文）。
2. **误解：GPU 数等于进程总数。** 纠正：API Server、EngineCore、DPCoordinator 往往是额外进程。
3. **误解：`world_size` 永远是 `TP×PP`。** 纠正：单 engine Worker 数还包含 `PCP`；`external_launcher` 下 `world_size` 还会并入 `DP`。
4. **误解：DCP 会增加 Worker 数。** 纠正：DCP 复用已有 TP/PCP ranks。
5. **误解：增大 TP 一定降低单请求延迟。** 纠正：小 batch decode 常被 collective 固定延迟 $\alpha$ 主导。
6. **误解：Column Parallel 每层都必须 all-gather。** 纠正：下游（如 Row Parallel）可直接消费分片输出。
7. **误解：Row Parallel 输出应该拼接。** 纠正：各 rank 是同一输出的部分和，必须求和且偏置只加一次。
8. **误解：每个 PP stage 都加载完整权重。** 纠正：非本 stage 层以 `PPMissingLayer` 占位并跳过参数加载。
9. **误解：PP 只能走 NCCL，且 `send` 返回就能覆写 buffer。** 纠正：当前通过 `PPTransport` 支持 Copy Engine 与 NCCL 两种后端，且必须等待发送完成信号后才能复用缓冲区。
10. **误解：只有返回结果的 rank 执行 forward。** 纠正：全部相关 ranks 都参与计算，仅默认由 $\mathrm{rank}_{\mathrm{out}}$ 回传结果。
11. **误解：DP ranks 共用 Scheduler 和 KV Cache。** 纠正：每个 DP engine 持有独立的调度与 KV 状态。
12. **误解：空闲 MoE DP rank 可以直接睡眠。** 纠正：跨 DP 的 EP collective 要求空闲 rank 以 dummy batch 同步参与。
13. **误解：EP 把每个专家再按 TP 切分。** 纠正：启用 EP 后 MoE 局部 TP 为 1，每张卡持有完整专家。
14. **误解：expert 除不尽的余数分给最后一个 rank。** 纠正：`determine_expert_map` 把余数依次分给前面的 ranks。
15. **误解：PCP 和 DCP 是一回事。** 纠正：阶段、是否加卡、切分对象与合并数学都不同。
16. **误解：DCP partial outputs 可以直接求平均。** 纠正：必须按 LSE 权重恢复全局 softmax。
17. **误解：用了 Ray 就不用管 NCCL 与拓扑。** 纠正：`RayExecutorV2` 只管资源编排，数据面通信不变。
18. **误解：各 rank 都调用了相同集合的 collective 就不会 hang。** 纠正：group、顺序、shape、dtype 和次数必须完全一致。

---

## 9.22 本章总结：用七个问题阅读任何分布式路径

面对 vLLM 里的任何一段多 GPU 代码，依次问这七个问题：

1. **切什么？** 权重、layers、requests、experts 还是 context tokens？
2. **谁拥有状态？** 模型分片、KV block、请求状态和传输 buffer 在哪个 rank？
3. **rank 怎样排列？** global rank、local rank、逻辑 GPU `cuda:g` 和组内编号各是什么？
4. **在哪个 group 通信？** 参与者、顺序、shape、dtype 和传输后端是否一致？
5. **怎样恢复单卡语义？** concat、sum、token 重排还是 LSE 加权合并？
6. **关键路径是谁？** 最慢 stage、最忙 expert rank、collective 延迟还是 CPU 控制面？
7. **如何证明？** 拓扑表、小规模代数测试、真实时间线和端到端正确性是否相互印证？

掌握这七个问题，就不必死记每个后端的配置细节；即便源码继续演进，也能从 ownership 与通信契约快速重建理解。

---

## 9.23 源码阅读索引

建议按以下顺序对照 `0219e1a3ead00322fb63023ee511f4b0e7c22d5a` 源码阅读：

1. `vllm/config/parallel.py`：`ParallelConfig`、world size、本地 GPU 换算、all2all 自动选择、DBO 与 `sync_dp_state`。
2. `vllm/distributed/parallel_state.py`：`GroupCoordinator` 与各类 process group 构造（含 DCP 排序）。
3. `vllm/distributed/utils.py`：`get_pp_indices`、`cpu_all_reduce_`。
4. `vllm/model_executor/layers/linear.py`：`ColumnParallelLinear`、`RowParallelLinear` 及 `weight_loader`。
5. `vllm/model_executor/models/utils.py`、`vllm/model_executor/models/llama.py`：`PPMissingLayer`、`make_layers` 与首末 stage 路径。
6. `vllm/distributed/pp_transport/__init__.py`、`vllm/distributed/pp_transport/copy_engine.py`、`vllm/v1/worker/gpu/pp_utils.py`、`vllm/v1/worker/gpu_worker.py`：`PPTransport`、`NcclTransport`、`CopyEngineTransport`、`PPBroadcast`、`PPHandler` 与 Worker 执行入口。
7. `vllm/v1/worker/gpu/sample/batch_shard.py`、`vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`、`vllm/v1/worker/gpu/spec_decode/draft_logits.py`：TP 分片采样与自适应验证。
8. `vllm/v1/engine/core_client.py`、`vllm/v1/engine/coordinator.py`、`vllm/v1/engine/core.py`、`vllm/v1/core/sched/dp_prefill_hold.py`：DP 路由、负载均衡分数、波次协调与 `PrefillHold`。
9. `vllm/v1/worker/gpu/dp_utils.py` 与 `vllm/v1/worker/dp_utils.py`：GPU 主路径跨 DP 的 $7\times\mathrm{DP}$ batch/graph 协调（`dispatch_cg_and_sync_dp`、`sync_cudagraph_and_dp_padding`、`DPSyncState`），以及独立 CPU runner 与 `forward_context` 兜底使用的 $4\times\mathrm{DP}$ `coordinate_batch_across_dp`。
10. `vllm/v1/executor/abstract.py`、`uniproc_executor.py`、`multiproc_executor.py`、`ray_executor_v2.py`：四类执行器与并发启动。
11. `vllm/model_executor/layers/fused_moe/`：`config.py`、`expert_map_manager.py`、`runner/moe_runner.py`、`modular_kernel.py`、`all2all_utils.py`、`prepare_finalize/mooncake_ep.py`。
12. `vllm/entrypoints/serve/elastic_ep/`、`vllm/distributed/elastic_ep/`、`vllm/v1/engine/async_llm.py`：Elastic EP HTTP 入口、状态机、执行器与外部 LB 协调。
13. `vllm/v1/worker/gpu/pcp_manager.py`、`vllm/v1/worker/gpu/cp_utils.py`（`check_attention_cp_compatibility`、DCP 本地序列长度 `_dcp_local_seq_lens_kernel` 与本地槽位映射 `cp_local_slot`）、`vllm/v1/attention/ops/dcp.py`（含 `split_dcp_context_queries`、`run_split_fa2_dcp_context_attention`）、`vllm/v1/core/kv_cache_utils.py`、`vllm/config/vllm.py`：PCP DualChunkSwap、DCP LSE 合并与 KV 对齐。
14. `vllm/v1/worker/ubatching.py`：DBO 双微批流与事件切换。
15. `tests/distributed/`、`tests/v1/engine/`、`tests/v1/worker/`、`tests/v1/core/test_dp_prefill_hold.py`：边界条件与回归测试。

当前环境未运行 NVIDIA 多 GPU / NCCL / Ray 实机实验，因此本章保持 `runtime_verified: false`（静态源码核对 + 纯 Python 拓扑教学测试已通过）。

## 第一遍自检

先用自己的话回答下面三个问题，再展开线索核对：

1. `TP=2, PP=2, DP=2, PCP=1` 时共有多少 GPU Worker？再启用合法的 `DCP=2` 会把这个数量翻倍吗？
2. Row Parallel 两个 rank 对同一个输出分别算出 3 和 8，应当相加还是拼接？为什么？
3. 两个 attention shard 的未归一化 softmax 分母为 1 和 3、局部输出为 10 和 20，怎样合并才正确？

<details>
<summary>答题线索</summary>

1. 共有 $2\times2\times1\times2=8$ 个 GPU Worker；`DCP=2` 复用已有 ranks，不会增加 Worker 数。API Server、EngineCore、DPCoordinator 另计。
2. 应相加为 11，因为它们分别累加了输入维的不同分段，是同一输出的部分和；拼接会改变输出形状和语义。
3. 按 $\frac14$ 与 $\frac34$ 加权合并得 $17.5$，简单平均 $15$ 是错的；DCP 用对数形式的 LSE 稳定地保存并还原这组权重。

</details>
