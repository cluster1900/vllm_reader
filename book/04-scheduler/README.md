---
title: "第04章 Scheduler 与 Continuous Batching"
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
scope: "V1 token 级调度、动态批处理、chunked prefill、KV 准入与抢占、异步与分布式调度扩展"
prerequisites:
  - 第03章
---

# 第04章 Scheduler 与 Continuous Batching

> 面对不同时间到达、不同 prompt 长度和不同输出长度的请求，当前 step 到底应该算谁？

## 本章定位

第 03 章看到 `EngineCore.step()` 反复执行三个动作：`schedule -> execute_model -> update_from_output`。本章剖析首尾两个动作背后的 Scheduler。它不跑 Transformer，也不直接操作 GPU tensor，而是根据请求进度、计算预算、KV 容量和调度策略，在每个 step 生成发给 Model Runner 的工作清单（`SchedulerOutput`），并在模型返回后结算进度、检查停止与回收资源。

初读源码时常会去搜一个叫 `ContinuousBatching` 的类，但源码里并没有它。Continuous Batching 是以下五件事共同形成的系统效果：

1. 新请求可在任意 step 之间进入等待队列；
2. Scheduler 每轮重新挑选批次成员与 token 数，不把固定一批请求绑死到结束；
3. 已完成请求及时退出并归还槽位与 KV block；
4. 新请求立刻填补空出的 sequence slot 和 token budget；
5. 长 prompt 可切成多个 chunk，与 decode 请求共享同一轮计算。

本章绑定源码 revision `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`（vLLM `main`，提交日期 2026-12-25）。文中区分三类表述：**源码事实**（当前 revision 源码或测试直接证明）、**设计含义**（由多处源码归纳的系统权衡）和**教学模型**（随书纯 Python 最小实现，只保留核心状态机）。

## 阅读目标

读完本章后，你应该能够：

1. 说明 static batching 产生空槽和队首阻塞的原因，以及 continuous batching 为什么是“逐 step 重组批次”。
2. 区分 `WAITING`、`RUNNING`、`PREEMPTED`、阻塞等待态和 `FINISHED` 终态。
3. 用 `num_computed_tokens` 与 `num_tokens_with_spec` 手算任意请求本轮的待算差额。
4. 分清 `max_num_scheduled_tokens`、`max_num_batched_tokens`、`max_num_seqs`（及 `max_num_active_seqs`）、`max_model_len` 与 KV/encoder 容量五类约束。
5. 逐段走通 `Scheduler.schedule()` 的 running-first、waiting-second 两段循环，以及 chunked prefill 和抢占（preemption）逻辑。
6. 读懂 `SchedulerOutput` 增量协议，以及 `schedule()` 乐观推进与 `update_from_output()` 结算回滚的配合。
7. 理解 prefix cache、远端 KV、多模态 encoder budget、fence、跨 DP 暂缓（`PrefillHold`）与 PP 微批拆分（`PPMicrobatchCap`）如何挂接到主干循环上。

## 如何阅读本章

刚上手源码时，先把 Scheduler 想象成一位受多重配额约束的**工单调度员**：排队的请求很多，但每轮只有有限的 token 计算额度、并发请求名额和 KV block。它不做耗时预测，也不是机械从队头抓固定条数，而是在每个 step 重新分配稀缺资源。

本章公式全部按**账本**来读：`num_computed_tokens` 是已记账的计算进度（可含已提交但 GPU 尚未返回的工作），目标位置减去已记账进度就是本轮待算差额。先把容易混淆的两个词分清：**token budget** 是本轮可计算位置的额度，**sequence slot** 是并发请求名额——3 个请求各算 1 个 token 占 3 个名额与 3 个 token 额度，和 1 个请求算 3 个 token 完全不同。**TTFT** 是首 token 等待时间，**TPOT** 是首 token 后每输出一个 token 的平均间隔。

**建议分两遍阅读：**

- **第一遍抓主干（4.1–4.14 + 4.23）：** 吃透核心状态、统一 token 差额、五类预算、running-first / waiting-second 两段循环、chunked prefill、抢占与 FCFS/Priority，然后跑一遍 4.23 的教学模型亲眼看每步 trace。
- **第二遍看扩展（4.15–4.22）：** 主干稳固后，再读 prefix cache / 远端 KV、多模态 encoder budget、`SchedulerOutput` 细节、异步乐观推进与回滚、fence 以及 DP/PP 协调。

**热身手算：** prompt 长度为 4，已采样并接受 1 个输出 token，`num_computed_tokens = 4` 且无 draft。下一轮待算差额是多少？答案是 **1** 个位置（新采样 token 还没建 KV），不是重算全部 5 个 token。

## 4.1 Static Batch 的基本问题

先忽略 vLLM，想一个最直觉的服务写法：攒齐 A、B、C 三个请求组成固定 batch，等它们全部生成完再接下一批。

| 请求 | prompt | 生成长度 | 特点 |
|---|---:|---:|---|
| A | 8 | 2 | 很快结束 |
| B | 8 | 8 | 中等 |
| C | 8 | 20 | 很慢 |

A 在第 2 轮就结束了，但它占的位置只能一直空着；B 在第 8 轮结束，又多出一个空槽；新到的短请求 D、E 必须干等 C 吐完第 20 个 token。

```mermaid
flowchart LR
    subgraph Static["固定 batch (Static Batching)"]
        S0["step 0: A B C"] --> S1["step 1: A B C"]
        S1 --> S2["step 2: 空 B C"]
        S2 --> S3["step 8: 空 空 C"]
        S3 --> S4["一直等到 C 完成"]
        D["D E 已到达"] -. 等待 .-> S4
    end
    subgraph Continuous["Continuous Batching"]
        C0["step 0: A B C"] --> C1["step 1: A B C"]
        C1 --> C2["step 2: D B C"]
        C2 --> C3["step 8: D E C"]
    end
```

> **读图方法：** 上下对比同一组请求在静态批与连续批下的槽位利用。上方实线展示 A、B 结束后留下的空槽无法释放，虚线标出 D、E 被迫等待 C 完成；下方则在第 2、8 步立刻释放空槽接纳 D、E。图中只统计输出轮次，省略 prefill 与中间轮次。

固定 batch 会同时带来**空槽浪费**、**队首阻塞（head-of-line blocking）** 和 **TTFT 恶化**，且请求长度差异越大浪费越严重。把序列 padding 到等长只能让张量形状合法，无法解除“整批绑定最长请求生命周期”的死结。

### 生活化直觉：观光大巴 vs 动态电梯

如果觉得批处理调度抽象，可以用两种日常交通工具建立直观对比：

- **静态批处理（观光大巴）**：发车固定载 50 人。只要有 1 人要去山顶（生成 2000 token），哪怕另外 49 人在山脚拍完照（生成 5 token）就没事了，空座也不能中途接新人，门外游客只能排长队。
- **动态批处理（动态电梯）**：每到一层（每个 step）门都会打开——到站的人（finished）立刻下梯腾位；只要荷载和人数允许（token budget 与 sequence slot），门外的人（waiting）立刻上梯同行。类比边界在于：电梯不保证永远满载，KV 满、预算满或没新请求时一样会半载运行。

## 4.2 Continuous Batching 的本质

在系统实现上，Continuous Batching 的本质是**逐 step 动态重组工作集合**：每个 step 都重新决定“算哪些请求、每个算几个 token”。

```mermaid
sequenceDiagram
    participant F as Frontend
    participant E as EngineCore
    participant S as Scheduler
    participant M as Model Runner
    F->>E: A 到达
    E->>S: add_request(A)
    E->>S: schedule()
    S-->>E: step 0: A prefill
    E->>M: 执行 prefill
    M-->>E: A 首 token
    E->>S: update_from_output()
    F->>E: B、C 到达
    E->>S: add_request(B, C)
    E->>S: schedule()
    S-->>E: step 1: A decode + B/C prefill
    E->>M: 执行混合 step
    M-->>E: step 1 结果
    E->>S: update_from_output()
    E->>S: step 2: schedule() -> update_from_output(), A 完成
    F->>E: D 到达
    E->>S: add_request(D)
    E->>S: step 3: schedule(), 用空槽接纳 D
    S-->>E: SchedulerOutput
    E->>M: 执行 step 3
```

> **读图方法：** 从上往下追四个连续 step。重点看 step 1 如何把 A 的 decode 与 B、C 的 prefill 混在同一轮，以及 step 2 中 A 完成后 step 3 如何立刻接纳新到的 D。

请分清三个不同层次：**请求集合**（处于 waiting/running 的账面请求）、**step 工作集合**（本轮获得正数 token 的 `num_scheduled_tokens`）和 **GPU batch**（Model Runner 整理后的设备 tensor，见第 07 章）。特别注意：**`RUNNING` 不等于本轮一定执行**。某个 running 请求可能因预算已耗尽，或因多项进阶调度规则（进阶，见 4.15–4.21：异步在途已够 `max_tokens`、PP decode 节拍、DP prefill 暂缓、encoder 预算/传输限制、Mamba 对齐或 MTP（Multi-Token Prediction，多 token 预测）lookahead）在本轮分得 0 token，而排在后面的请求照常推进，因此始终有 `scheduled requests <= running requests`。

## 4.3 Scheduler 在系统中的位置

Scheduler 夹在前端预处理与 GPU 执行之间：接收已 tokenized 的 `Request`，产出 `SchedulerOutput`，并在模型执行完后用 `ModelRunnerOutput` 更新账本。同步模式用 `Scheduler`，异步调度用子类 `AsyncScheduler`。

```mermaid
flowchart LR
    API["LLMEngine / AsyncLLM"] --> IP["InputProcessor"]
    IP --> EC["EngineCore"]
    EC -->|add_request| S["Scheduler / AsyncScheduler"]
    S -->|SchedulerOutput| EC
    EC -->|Executor / Worker| MR["Model Runner"]
    MR -->|ModelRunnerOutput| EC
    EC -->|update_from_output| S
    S -->|EngineCoreOutputs| EC
    EC --> OP["OutputProcessor"]
    OP --> API
    S <--> KV["KVCacheManager"]
    S <--> SO["StructuredOutputManager"]
    S <--> KC["KV / EC Connector"]
    S <--> ENC["EncoderCacheManager"]
```

> **读图方法：** 先沿上方主干从左到右追完一次请求闭环；再看下方与 `Scheduler` 双向交互的四个协作者——KV 显存分配、结构化输出 grammar、跨实例 KV/EC 传输以及多模态 encoder 缓存都由 Scheduler 统一协调。

Scheduler 负责维护请求状态与等待/运行队列、计算每轮 token 分配、请求 KV/encoder 分配与抢占、构造 `SchedulerOutput` 以及结果结算与释放；它**不负责** tokenizer、Transformer 前向、HTTP streaming、detokenize 和 PagedAttention 物理地址计算。

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler`

[源码] `vllm/v1/core/sched/async_scheduler.py` - `AsyncScheduler`

## 4.4 Request 的状态与计数

理解调度器每一步判断之前，先认识它手里管理的工单对象 `Request`。

### 4.4.1 请求状态不止 waiting / running / finished

`RequestStatus` 包含 6 个非完成状态，枚举中排在 `PREEMPTED` 之后的 6 个状态（`FINISHED_STOPPED`、`FINISHED_LENGTH_CAPPED`、`FINISHED_ABORTED`、`FINISHED_IGNORED`、`FINISHED_ERROR`、`FINISHED_REPETITION`）统一由 `RequestStatus.is_finished()` 判为终态：

| 非完成状态 | 含义 |
|---|---|
| `WAITING` | 等待进入或继续进入 Model Runner |
| `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` | 等待结构化输出 grammar 异步编译完成 |
| `WAITING_FOR_REMOTE_KVS` | 已分配 KV block 等待远端 KV 异步加载，尚不能 forward |
| `WAITING_FOR_STREAMING_REQ` | 可恢复流式会话等待下一段输入 |
| `RUNNING` | 已进入运行集合并持有执行侧缓存状态 |
| `PREEMPTED` | 被抢占回等待队列，后续恢复重算 |

```mermaid
stateDiagram-v2
    [*] --> WAITING
    WAITING --> WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR: 需编译 grammar
    WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR --> WAITING: grammar 就绪
    WAITING --> WAITING_FOR_REMOTE_KVS: 发起异步 KV 加载
    WAITING_FOR_REMOTE_KVS --> WAITING: 加载完成或回退重算
    WAITING --> RUNNING: 首次准入
    PREEMPTED --> RUNNING: 恢复准入
    RUNNING --> PREEMPTED: KV 不足或重置缓存
    RUNNING --> WAITING_FOR_STREAMING_REQ: 流式会话待续传
    WAITING_FOR_STREAMING_REQ --> WAITING: 新输入到达
    RUNNING --> FINISHED: stop / length / abort / error / repetition
    FINISHED --> [*]
```

> **读图方法：** 第一遍只追主线 `WAITING -> RUNNING -> FINISHED` 与 `RUNNING <-> PREEMPTED` 抢占回路；第二遍再看 grammar、远端 KV 和流式会话三条阻塞支路。图中将 6 种终态合并为 `FINISHED`，源码保留各自的 `FinishReason`。

[源码] `vllm/v1/request.py` - `RequestStatus`

### 4.4.2 驱动调度决策的核心计数字段

除了状态枚举，Scheduler 每步的算账逻辑直接依赖 `Request` 上的计数字段（第一遍先掌握前 4 项主干字段，标“进阶”的字段留到 4.18–4.19 再细看）：

| 字段 | 回答什么问题 |
|---|---|
| `num_prompt_tokens` / `_output_token_ids` | prompt 长度 / 已确认接受的输出 token |
| `num_computed_tokens` | Scheduler 已记账算到哪个位置（可含在途工作，不是“已发给用户的输出数”） |
| `is_prefill_chunk` / `num_preemptions` | 乐观推进后是否仍处于非末块 prefill / 累计被抢占次数 |
| `priority`、`arrival_time` | Priority 队列与抢占 victim 的排序键 |
| `spec_token_ids` | （进阶，见 4.18–4.19）本轮挂在请求上等待验证的 draft token |
| `num_output_placeholders` / `num_output_placeholder_steps` | （进阶，见 4.18–4.19）异步调度预留的未回传输出位置数 / 仍在途的采样步数 |
| `num_in_flight_tokens` / `num_stale_output_tokens` | （进阶，见 4.18–4.19）已提交未结算的在途 token 数 / 抢占后仍在途的旧输出 token 数 |

[源码] `vllm/v1/request.py` - `Request`

## 4.5 V1 的统一 Token 差额模型

本节公式里所有 `N` 开头的符号单位均为 token（整数计数，不是张量维度或耗时）。`Scheduler.schedule()` 开头注释阐明了 V1 调度的核心哲学：**内部没有全局互斥的“prefill 阶段”或“decode 阶段”**——每个请求只有一个目标位置和一个已记账进度，调度器每步让后者追上前者。

$$
N_{\mathrm{target}}
= N_{\mathrm{prompt}} + N_{\mathrm{out}} + N_{\mathrm{spec}}
$$

**白话：** 请求这一步最多需要算到第几个位置，等于已有 token（prompt 加已确认输出）加上等着验证的 draft token。

**其中：** $N_{\mathrm{prompt}}$ 是 prompt token 数，$N_{\mathrm{out}}$ 是已确认输出数，$N_{\mathrm{spec}}$ 是待验证 draft 数，单位均为 token。$N_{\mathrm{target}}$ 对应 `request.num_tokens_with_spec`（源码返回 `len(request._all_token_ids) + len(request.spec_token_ids)`；使用 `prompt_embeds` 时 `_all_token_ids` 用 0 补齐等长）。

**怎么算出来：** `_all_token_ids` 装入 prompt 并随确认输出追加，长度为 $N_{\mathrm{tokens}}=N_{\mathrm{prompt}}+N_{\mathrm{out}}$（`Request.num_tokens`）；再加上尚未确认的 `spec_token_ids` 个数 $N_{\mathrm{spec}}$ 即得 $N_{\mathrm{target}}$。代入 $N_{\mathrm{prompt}}=4$、$N_{\mathrm{out}}=1$、$N_{\mathrm{spec}}=2$：$N_{\mathrm{tokens}}=4+1=5$，$N_{\mathrm{target}}=5+2=7$ token；无 draft 时 $N_{\mathrm{target}}=5$。单位检查：三项均为 token，相加仍为 token。

**核对：** `vllm/v1/request.py` - `Request.num_tokens`、`Request.num_tokens_with_spec`；随书 `examples/ch04_continuous_batching.py` 的 `Request.num_tokens`。

忽略异步 placeholder 时，本轮待算差额为：

$$
N_{\mathrm{new}} = N_{\mathrm{target}} - N_{\mathrm{computed}}
$$

**白话：** 目标位置减去已记账位置，差多少就还需要安排多少个位置的计算。

**其中：** $N_{\mathrm{computed}}$ 是 `num_computed_tokens`；$N_{\mathrm{new}}$ 是预算裁剪前的原始差额（`num_new_tokens`），单位均为 token。

**怎么算出来：** 位置从 0 编号，已记账 $0,\dots,N_{\mathrm{computed}}-1$，本步需算 $N_{\mathrm{computed}},\dots,N_{\mathrm{target}}-1$，共 $N_{\mathrm{target}}-N_{\mathrm{computed}}$ 个位置。例：新到 4-token prompt 差 $4-0=4$；采样出首输出 `x1` 后差 $5-4=1$；再挂 2 个 draft 则差 $7-4=3$。

**核对：** `vllm/v1/core/sched/scheduler.py` - `Scheduler.schedule`；随书 `examples/ch04_continuous_batching.py` 的 `Request.deficit`。

开启异步调度（`AsyncScheduler`）后，running 路径需加回 `num_output_placeholders`：

$$
\begin{aligned}
N_{\mathrm{new}}={}&N_{\mathrm{target}}+N_{\mathrm{placeholders}}\\
&-N_{\mathrm{computed}}.
\end{aligned}
$$

**白话：** 异步调度下，上一步采样出的 token 还没回传落进序列，进度指针却已经往前记了账；加上 placeholder 补回这些已预留但未回传的位置，才不会算少。

**其中：** $N_{\mathrm{placeholders}}$ 是 `request.num_output_placeholders`，其余同上，单位均为 token。

**怎么算出来：** 非 chunked-prefill 步调度后，基类先把 $N_{\mathrm{computed}}$ 加上调度数，`AsyncScheduler._update_after_schedule()` 同时把 $N_{\mathrm{placeholders}}$ 加上 `num_sampled_tokens_per_step + cur_num_spec_tokens` 并把 `num_output_placeholder_steps` 加 1。在 `update_from_output()` 追加真实输出前，$N_{\mathrm{target}}$ 暂时少了它们，加上 $N_{\mathrm{placeholders}}$ 正好补齐。算例（async、无 draft、prompt=4）：Step 1 调度 4 个后 $N_{\mathrm{computed}}=4, N_{\mathrm{placeholders}}=1$；结果未回即可排 Step 2：$N_{\mathrm{new}}=4+1-4=1$，排完 $N_{\mathrm{computed}}=5, N_{\mathrm{placeholders}}=2$；Step 1 结果回到后 $N_{\mathrm{tokens}}=5, N_{\mathrm{placeholders}}=1$，下一步仍得 $5+1-5=1$。同步调度下 $N_{\mathrm{placeholders}}\equiv 0$，退化回上一式。

**核对：** `vllm/v1/core/sched/scheduler.py` - `Scheduler.schedule`、`_update_request_with_output`；`vllm/v1/core/sched/async_scheduler.py` - `AsyncScheduler._update_after_schedule`。

### 4.5.1 一个最小手算例子

同步调度、无 draft、prompt 长度为 4 时，前两步的账本跳变如下：

```mermaid
sequenceDiagram
    participant R as Request 账本
    participant S as Scheduler
    participant EC as EngineCore
    participant M as Model Runner
    Note over R: target=4, computed=0
    EC->>S: schedule()
    Note over R: 差额 4-0=4, 乐观推进 computed=4
    S-->>EC: 调度 4 tokens (prefill)
    EC->>M: 执行并采样
    M-->>EC: 返回 x1
    EC->>S: update_from_output()
    Note over R: 追加 x1 -> target=5, computed=4
    EC->>S: schedule()
    Note over R: 差额 5-4=1, 乐观推进 computed=5
    S-->>EC: 调度 1 token (decode)
    EC->>M: 执行并采样
    M-->>EC: 返回 x2
    EC->>S: update_from_output()
    Note over R: 追加 x2 -> target=6, computed=5
```

> **读图方法：** 紧盯左侧 `Request 账本`。prefill 算完 4 个 prompt token 后 `computed=4`，新采样的 `x1` 把 `target` 推到 5，下一轮差额自然变成 1；这就是普通自回归 decode 每轮算 1 个 token 的由来。注意这不是绝对定律——推测解码和扩散模型会改变每步差额，统一公式正为容纳它们而设计。

### 4.5.2 同一公式怎样覆盖不同特性

下面把全章各优化统一映射回同一个差额模型，方便随时查照：

| 机制 | 对差额与进度的影响 |
|---|---|
| Chunked prefill | 差额很大，每轮只截预算允许的一段，余下留给后续 step |
| Prefix caching | 命中前缀直接抬高 `num_computed_tokens` 起点，缩小差额 |
| Speculative decoding | draft token 抬高 `num_tokens_with_spec`，一轮验证多个位置 |
| Async scheduling | `num_output_placeholders` 补回已预留但尚未回传的输出位置 |
| KV load failure | 回退 `num_computed_tokens`，让失效区间重新进入差额 |
| Preemption | 释放 KV 并将 `num_computed_tokens` 归零，恢复时重算（命中前缀可跳过） |

## 4.6 五类约束不要混成一个参数

一次合法调度不是简单的“batch size”，而是五类资源约束的**交集**：

| 约束 | 对应配置 / 组件 | 管什么 | 超限时发生什么 |
|---|---|---|---|
| 发出的 token 总额 | `max_num_scheduled_tokens` | 本轮所有请求 scheduled token 之和 | 裁剪当前请求并终止继续准入 |
| 模型输入容量 | `max_num_batched_tokens` | `num_new_tokens + draft_slots` 之和 | `input_budget <= draft_slots` 时停止 |
| 并发序列名额 | `max_num_seqs` / `max_num_active_seqs` | 同时处于 RUNNING 的请求数 | 停止从 waiting 准入 |
| 单序列长度上限 | `max_model_len` | 序列最大位置（普通生成预留 1 采样位） | 裁剪 `num_new_tokens` 或跳过 |
| 显存与编码容量 | `KVCacheManager` / `EncoderCacheManager` | 物理 KV block 与 encoder 预算/缓存 | waiting 停止或跳过；running 尝试抢占 |

### 4.6.1 `max_num_scheduled_tokens`：单轮发出的 token 总额度

令 $C_{\mathrm{step}}$ 表示 `max_num_scheduled_tokens`，它限制单轮分配给所有请求的 token 之和：

$$
\sum_r N_{\mathrm{scheduled}}(r)\le C_{\mathrm{step}}
$$

**白话：** 整轮所有请求分到的 token 加起来不能超过 `max_num_scheduled_tokens`，它是共享总池，不是单请求配额。

**其中：** $r$ 是本轮被调度请求下标，$N_{\mathrm{scheduled}}(r)$ 是分配给请求 $r$ 的 token 数，$C_{\mathrm{step}}$ 是上限，单位均为 token。

**怎么算出来：** `token_budget` 初值为 $C_{\mathrm{step}}$（`PAUSED_ALL` 时置 0；PP 下可能被 `PPMicrobatchCap` 收紧）；每排一个请求先取 `min(..., token_budget, ...)` 再扣减，Priority 抢占已排入的 victim 时份额退回，故 `token_budget >= 0` 恒成立。算例（4.11 的 $C_{\mathrm{step}}=8$）：step 1 为 $6+2=8\le 8$，step 2 为 $1+1+2=4\le 8$。单位检查：两边均为 token。

**核对：** `vllm/v1/core/sched/scheduler.py` - `Scheduler.schedule` 末尾断言 `total_num_scheduled_tokens <= self.max_num_scheduled_tokens` 与 `token_budget >= 0`；配置校验 `vllm/config/scheduler.py`（`None` 时回退到 `max_num_batched_tokens`，显式值至少为 1，不能用 0 代替 pause）。

### 4.6.2 `max_num_batched_tokens`：模型单轮输入容量（含 `draft_slots`）

当启用 speculative decoding 等会在模型内追加槽位的特性时，单轮输入容量 `input_budget`（初值 `max_num_batched_tokens`）与 `token_budget` 同步但按不同幅度扣减：

```text
token_budget -= num_new_tokens
input_budget -= num_new_tokens + draft_slots
```

算例：设 `max_num_batched_tokens=8`、`draft_slots=2`，4 个 decode 请求各有 $N_{\mathrm{new}}=1$。前 2 个请求分别扣去 `input_budget` $1+2=3$，使 `input_budget` 降到 $8-3-3=2$（`token_budget` 仍剩 6）；第 3 个请求开始前检查 `input_budget <= draft_slots`（$2\le 2$）即停止。可见 `draft_slots` 消耗输入容量却不进 `token_budget`。

### 4.6.3 `max_num_seqs` 与 `max_num_active_seqs`：并发序列名额

`max_num_seqs` 决定 Model Runner 的每请求缓冲区与 CUDA Graph 上限，也作默认准入上限；可选的 `max_num_active_seqs`（须 $\le$ `max_num_seqs`）允许只调低 RUNNING 准入上限，保持 decode 批次更小而不缩小 Runner/Graph 容量。注意等待后续输入的流式会话（`WAITING_FOR_STREAMING_REQ`）仍占 Runner 请求槽位，准入计数会把 `num_waiting_for_streaming_input` 算在内。

[源码] `vllm/config/scheduler.py` - `SchedulerConfig`

### 4.6.4 `max_model_len`：单序列位置上限

普通自回归生成每步为采样预留 1 个位置（`num_sampled_tokens_per_step = 1`），因此 running 路径限制 `num_new_tokens <= max_model_len - num_computed_tokens - 1`；pooling 和 diffusion 模型不在 prefill 后追加采样 token（`num_sampled_tokens_per_step = 0`），最后一个 chunk 可恰好到达 `max_model_len`。

[测试] `tests/v1/core/test_scheduler.py` - `test_pooling_chunked_prefill_can_finish_at_max_model_len`

### 4.6.5 KV Cache 与 Encoder 容量

Token budget 只是计算配额，不代表显存里有空闲 KV block；多模态请求还受单步 `max_num_encoder_input_tokens` 和跨请求驻留容量 `encoder_cache_size`（可独立配置，默认等于 `max_num_batched_tokens`）约束。

## 4.7 一次 `schedule()` 的总体流程

先建立全景再钻细节：`Scheduler.schedule()` 的完整骨架可以概括为四步——初始化预算、先保护 RUNNING、无抢占再看 WAITING、打包输出并乐观记账。图中出现的 `PPMicrobatchCap`、fence、`kv_holding_waiting`/`async_kv_waiting`、connector 与多模态 encoder 均属进阶扩展（进阶，见 4.15–4.21），第一遍先抓四段主干。

```mermaid
flowchart TB
    START["开始新 step: current_step += 1"] --> INIT["初始化 token / input / encoder budget (含 PAUSED_ALL 与 PPMicrobatchCap)"]
    INIT --> KVSTEP["kv_cache_manager.new_step_starts()"]
    KVSTEP --> RUN["第一段: 遍历 RUNNING 请求"]
    RUN --> RALLOC["算差额、裁剪预算并 allocate_slots"]
    RALLOC --> RPRE{"KV 分配失败?"}
    RPRE -->|是| SAFE{"无 pending free 且 victim 可即时释放?"}
    SAFE -->|是| VICTIM["抢占 victim 并回收资源"]
    SAFE -->|否| WAITCOND
    VICTIM --> RALLOC
    RPRE -->|否| RREC["记录 running 工作并扣预算"]
    RREC --> WAITCOND{"本轮无抢占 且 非 PAUSED_ALL?"}
    WAITCOND -->|是| WAIT["第二段: 扫描 kv_holding_waiting / waiting / async_kv_waiting"]
    WAIT --> PREFIX["查本地 prefix cache 与远端 KV connector"]
    PREFIX --> WALLOC["算本轮 chunk 并 allocate_slots"]
    WALLOC --> ADMIT["进入 running (或 WAITING_FOR_REMOTE_KVS) 并扣预算"]
    WAITCOND -->|否| BUILD["跳过 waiting 准入"]
    ADMIT --> BUILD["构造 SchedulerOutput 与 connector 元数据"]
    BUILD --> OPT["_update_after_schedule() 乐观推进进度并释放已消费 encoder 缓存"]
    OPT --> END["返回 SchedulerOutput"]
```

> **读图方法：** 沿主干从上到下背下四段节奏：初始化 -> RUNNING 优先（含抢占重试）-> 无抢占时 WAITING 准入 -> 构造输出并乐观推进。特别留意“有抢占就跳过 waiting”这道防抖动闸门：刚因显存不够赶走老请求，立刻放新请求只会制造恶性抖动。

## 4.8 第一段：先调度 RUNNING 请求

Scheduler 从头到尾遍历 `self.running`，优先让已经在跑的请求继续推进。

```mermaid
flowchart TB
    A["取 running[req_index]"] --> B{"是否前置跳过? (已够 max_tokens / PP 节拍 / defer_prefills / EC 在途)"}
    B -->|是| NEXT["req_index += 1, 继续下一个"]
    B -->|否| C["算差额 target + placeholders - computed"]
    C --> D["经 threshold / token_budget / input_budget / max_model_len 裁剪"]
    D --> E["Mamba 对齐 / encoder 规划 / prefill lookahead"]
    E --> F{"num_new_tokens > 0?"}
    F -->|否| NEXT
    F -->|是| G["allocate_slots()"]
    G --> H{"分配成功?"}
    H -->|是| K["记录本轮工作并扣减预算"]
    H -->|否| SAFE{"无 pending free 且 victim 可即时释放?"}
    SAFE -->|否| STOP["终止 running 分配循环"]
    SAFE -->|是| L["抢占 victim (必要时撤销其本步预算与 encoder 分配)"]
    L --> Q{"victim 就是当前请求自己?"}
    Q -->|否| G
    Q -->|是| P{"PRIORITY 且已变为 PREEMPTED?"}
    P -->|"是 (continue, req_index 已指向下一个)"| A
    P -->|否| STOP
    K --> NEXT
    NEXT --> A
```

> **读图方法：** 先走左侧主线看正常分配，再看右侧 KV 分配失败时的抢占重试回路；底部的最后一个菱形区分了 PRIORITY 自我抢占（当前请求已从 `running` 移出、`req_index` 已指向下一个，因此直接 `continue` 回到 `A` 而不加 1，给后面高优请求机会）和 FCFS 抢占到自己（直接 `break`）。

### 4.8.1 Running 优先不等于每个 running 都必须执行

四类前置条件会直接 `continue` 跳过当前请求（进阶，见 4.16–4.21）：`_needs_no_more_steps(request)`（异步在途已够 `max_tokens`）、`current_step < next_decode_eligible_step`（PP+async 需间隔 `pp_size` 步以对齐广播环）、`defer_prefills and is_prefill_chunk`（本轮把 prefill chunk 暂缓让给 decode）以及 `_ec_transfer_pending(...)`（多模态特征在途）。若经预算、长度，或进阶约束（Mamba 对齐、encoder 或 MTP lookahead）裁剪后 `num_new_tokens == 0`，源码同样 `continue` 而非 `break`——牺牲严格队序以换取 GPU 不空转。

### 4.8.2 Running 分配失败时的抢占与回滚

当 `allocate_slots()` 返回 `None` 时：

1. **先确认抢占能否立刻换回空闲块（进阶，见 4.15、4.20）**：若 `connector.has_pending_block_frees()` 为真，或 victim 受 fence 保护不能立即释放（`_request_blocks_can_be_freed(victim)` 为假），直接停止重试，避免白做无用驱逐。
2. **撤销同轮已排入 victim 的账目**：PRIORITY 下选 `(priority, arrival_time)` 最大者；若该 victim 已在本轮前面进入 `scheduled_running_reqs`，需先经 `encoder_cache_manager.try_rollback_allocations()` 确认无同一步的其他请求依赖其编码输出，随后彻底撤回它的 `token_budget`、`input_budget`（含 `draft_slots`）、`encoder_compute_budget` 与新 block/spec 记录，确保账本一致。
3. **自我抢占分叉**：若选中的 victim 就是当前请求自己，FCFS 下直接 `break`；PRIORITY 下当前请求已从 `self.running` 移出且释放了 block，排在后面的请求优先级更高且可能正好放得下，因此执行 `continue`（此时 `req_index` 恰好指向下一个请求）。

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler.schedule`

[测试] `tests/v1/core/test_deferred_block_free.py` - `test_allocation_retry_waits_for_fence_then_succeeds`

## 4.9 第二段：再接纳 WAITING 请求

本轮未发生抢占且非 `PAUSED_ALL` 时，进入 waiting 准入阶段。第一遍先重点盯住普通 `waiting` 队列即可；为防不同类型等待请求互相阻塞，完整源码还维护了两条进阶队列（进阶，见 4.15、4.21）：

| 队列 | 存放哪类请求 | 独立成队的理由 |
|---|---|---|
| `kv_holding_waiting` | （进阶，见 4.15、4.21）已占住 KV block 的等待请求（异步 KV 加载中/刚完成、流式续传等） | 永远最先排空，不能被冷请求分配失败 `break` 堵死；`PAUSED_NEW` 下仍继续排空 |
| `waiting` | 普通新请求与被抢占待恢复请求 | `UNPAUSED` 且有槽位和预算时正常准入 |
| `async_kv_waiting` | （进阶，见 4.15）配置 `max_num_inflight_kv_loads` 或 `max_async_kv_loads_per_step` 时，connector 判定可异步加载的请求 | 限流时不拖慢普通本地请求；配置 `max_num_inflight_kv_loads` 时，即使 RUNNING 槽位或预算已满也能走 `loads_only` 提前启动异步拉取 |

在 FCFS + prefix caching 模式下（进阶，见 4.15），若 `cache_aware_admission_window > 0` 且当前 KV 使用率不低于 `cache_aware_admission_threshold`（默认 `0.5`），扫描前还会调用 `_reorder_waiting_by_cached_prefix()`：只对 `self.waiting` 队首窗口内未阻塞、未开始的普通 `WAITING` 请求按本地缓存命中深度重排，避免冷请求把热前缀挤出缓存。

```mermaid
flowchart TB
    A["按顺序选队: kv_holding_waiting -> waiting / async_kv_waiting"] --> B{"阻塞状态可解除?"}
    B -->|否| SKIP["skip_request() 移入本步跳过暂存队"]
    B -->|是| C{"可交付 stale output 已排空 且 未超 max_loras?"}
    C -->|否| SKIP
    C -->|是| D["查本地 prefix cache 与远端 KV connector"]
    D --> E{"触及 async load 限流 或 loads_only 遇非异步请求?"}
    E -->|是| STOPQ{"当前在 async_kv_waiting?"}
    STOPQ -->|take_async_kv=False| A
    STOPQ -->|其余队列| BREAK
    E -->|否| F["算本轮 num_new_tokens 并做对齐与 encoder 规划"]
    F --> Z{"裁剪后 num_new_tokens == 0?"}
    Z -->|是| FREEENC["释放已 pin 的 encoder cache 命中并 skip_request()"]
    Z -->|否| G{"开启 chunking 或整段放得下?"}
    G -->|否| BREAK["停止本轮 waiting 准入"]
    G -->|是| H["allocate_slots()"]
    H -->|失败| BREAK
    H -->|成功| J{"load_kv_async?"}
    J -->|是| REMOTE["转 WAITING_FOR_REMOTE_KVS, 入 kv_holding_waiting, 不 forward"]
    J -->|否| RUN["加入 running 并扣减预算"]
    RUN --> A
    SKIP --> A
    FREEENC --> A
    REMOTE --> A
```

> **读图方法：** 第一遍沿中轴追完“选队 -> 查缓存 -> 分配 KV -> 入 running”；第二遍分清两类不入批出口——`skip_request()`（以及 `async_kv_waiting` 限流后置 `take_async_kv=False` 继续切去扫普通 `waiting`）只影响当前请求或该子队列，`BREAK` 则表示全局资源或队首顺序受阻、本轮停止准入。

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler.schedule`、`_next_waiting_queue`、`_reorder_waiting_by_cached_prefix`

### 4.9.1 Skip 与 break 的区别

同样是“当前 waiting 请求本轮进不了 batch”，Scheduler 会按原因分成“跳过它继续看后面”还是“立刻停住整个队列”两类处理：

- **`skip_request` + `continue`（仅影响单请求；多数分支属进阶，见 4.15–4.19）**：阻塞状态未就绪（grammar / 远端 KV / 流式待输入）、有未排空的可交付 stale output（`drop_stale_output=False`）、超过 `max_loras`（`scheduled_loras` 统计**全部** `self.running`，含本轮得 0 token 者）、connector 暂未确定命中、EC transfer 未完成，以及经 encoder 规划或 lookahead 裁剪后 `num_new_tokens == 0`（此时会先调 `encoder_cache_manager.free(request)` 释放刚 pin 住的 encoder 缓存命中，再放进 `step_skipped_*`，本轮末插回队首）。
- **`break`（全局约束或队首语义）**：`max_num_active_reqs` 满槽、预算耗尽、关闭 chunked prefill 时队首整体放不下、Mamba 对齐后为 0、或 `allocate_slots()` 返回 `None`。

[测试] `tests/v1/core/test_scheduler.py` - `test_waiting_encoder_stall_does_not_starve_later_requests`、`test_waiting_encoder_stall_kv_holder_keeps_drain_priority`、`test_max_loras_counts_running_request_awaiting_output`、`test_cache_aware_admission_prefers_cached_prefix`

### 4.9.2 Waiting 分配失败不会立即抢占 running

Running 扩容失败会抢占；waiting 准入失败直接 `break` 保护已有 running 工作。高优先级新请求同样先排 waiting 队首等待，只在后续 running 扩容缺 KV 时才由抢占逻辑驱逐低优先级 running 请求。

## 4.10 Chunked Prefill 怎样工作

长 prompt 的 prefill 计算密集，若独占整步会拉长同机 decode 请求的 ITL（Inter-Token Latency，相邻输出 token 间隔延迟）。Chunked prefill 把长 prompt 切成多轮小块，让长 prefill 与 decode 共享同一轮 token budget（当然总计算量并未凭空减少，只是把单步尖峰摊平）。在 Mamba 对齐与 lookahead 这类向下取整约束未生效时，本轮切下的 token 数为各项上限之最小：

$$
\begin{aligned}
N_{\mathrm{chunk}} = \min\bigl(&N_{\mathrm{remaining}},\; N_{\mathrm{budget}},\; N_{\mathrm{budget,in}},\\
&C_{\mathrm{threshold}},\; C_{\mathrm{other}}\bigr).
\end{aligned}
$$

**白话：** 每道约束都报一个“本轮最多再给这么多”的上限，必须同时满足所有约束，所以取最小值，余下留给下一轮。

**其中：** 所有项单位均为 token。$N_{\mathrm{remaining}}$ 是未算差额（4.5 的 $N_{\mathrm{new}}$）；$N_{\mathrm{budget}}$ 是剩余 `token_budget`；$N_{\mathrm{budget,in}}$ 是 `input_budget - draft_slots`；$C_{\mathrm{threshold}}$ 是生效中的 `long_prefill_token_threshold`（未生效时视为无穷大，见 4.10.3）；$C_{\mathrm{other}}$ 代表 `max_model_len` 余量以及 Mamba 对齐、encoder 预算、lookahead 等限制。

**怎么算出来：** 源码从差额出发，依次套用 `long_prefill_token_threshold`、`min(..., token_budget, input_budget - draft_slots)`、`max_model_len` 余量以及模型特化截断；每层都不会把数值变大，连套即得最小值。

算例（对应 4.10.1 上游测试）：3 个 800-token prompt，`max_num_batched_tokens=1024`（无 draft），$C_{\mathrm{threshold}}=400$：

- Step 0，R0：$\min(800,1024,1024,400)=400$，预算剩 624；
- Step 0，R1：$\min(800,624,624,400)=400$，预算剩 224；
- Step 0，R2：$\min(800,224,224,400)=224$；
- Step 2（R0、R1 各 decode 1 token，预算剩 1022；R2 还剩 $800-224-224=352$）：$\min(352,1022,1022,400)=352$。

**核对：** `vllm/v1/core/sched/scheduler.py` - `Scheduler.schedule`（waiting 中新 decode 请求为保持 uniform spec decode 的 CUDA Graph 形状会先尝试补齐到 $1+\text{num\_spec\_tokens}$ 再走裁剪）；`tests/v1/core/test_scheduler.py` - `test_schedule_concurrent_partial_requests`。

### 4.10.1 上游测试给出的精确例子

`test_schedule_concurrent_partial_requests` 用人工 `ModelRunnerOutput` 验证 3 个 800-token prompt（预算 1024、阈值 400）的跨轮推进：Step 0 与 Step 1 均分配 `400, 400, 224`，Step 2 则把 R0、R1 的 decode 与 R2 剩余 352 token 的 prefill 混排在同一轮。

```mermaid
flowchart TB
    subgraph S0["Step 0: budget 1024"]
        direction LR
        A0["R0 prefill 400"] --> A1["R1 prefill 400"] --> A2["R2 prefill 224"]
    end
    subgraph S1["Step 1: budget 1024"]
        direction LR
        B0["R0 prefill 400"] --> B1["R1 prefill 400"] --> B2["R2 prefill 224"]
    end
    subgraph S2["Step 2: 共用 354"]
        direction LR
        C0["R0 decode 1"] --> C1["R1 decode 1"] --> C2["R2 prefill 352"]
    end
    S0 --> S1 --> S2
```

> **读图方法：** 从上往下看三轮接力，重点看 Step 2——同一轮既有 R0、R1 的 decode 也有 R2 的尾段 prefill，证明多个 partial prefill 可同时 running 并与 decode 混排。

[测试] `tests/v1/core/test_scheduler.py` - `test_schedule_concurrent_partial_requests`

### 4.10.2 关闭切片后的队首语义

关闭 `enable_chunked_prefill` 后，队首长请求若整体放不进剩余预算，Scheduler 会直接 `break` 保留队序（短请求不能越过它），即使剩余预算空着也不填。两处例外：纯 encoder 实例（`is_mm_encoder_only`，无 KV）豁免该 `break` 按预算分步推进；普通多模态模型关闭切片时，若 encoder 缓存压力迫使 `num_new_tokens` 小于剩余全部 token，则置 0 并 skip，避免偷偷把完整 prompt 拆开。

[测试] `tests/v1/core/test_scheduler.py` - `test_schedule_order`、`test_encoder_only_prompt_longer_than_budget_is_chunked`

### 4.10.3 `long_prefill_token_threshold` 不是固定 chunk 大小

默认 `0` 表示关闭额外 cap（不代表关闭 chunked prefill）。`_effective_long_prefill_threshold()` 仅在开启切片且总请求数（`running + waiting + kv_holding_waiting + async_kv_waiting`）**大于 1** 时生效——单请求时直接绕过 cap 用满整轮预算。开启 `long_prefill_token_threshold_adaptive=True` 时，有效上限不低于公平份额 `max_num_batched_tokens // num_eligible_reqs`（例：预算 1024、2 请求、阈值 100 且 adaptive 为真，则先算 `1024 // 2 = 512`，取 `max(100, 512) = 512`）。

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler._effective_long_prefill_threshold`

[测试] `tests/v1/core/test_scheduler.py` - `test_long_prefill_threshold_ignored_when_alone`、`test_long_prefill_threshold_applies_with_other_requests`、`test_long_prefill_threshold_floored_by_fair_share`

## 4.11 Continuous Batching 的逐步例子

用 4.23 随书教学模型演示动态到达（`max_num_scheduled_tokens=8`、`long_prefill_token_threshold=6`、`max_num_seqs=3`；教学模型保留无条件 threshold cap，而生产 `Scheduler` 单请求时会绕过 cap）：

| 请求 | 到达 step | prompt | 最大输出 |
|---|---:|---:|---:|
| A | 0 | 12 | 3 |
| B | 1 | 3 | 2 |
| C | 2 | 2 | 2 |

运行 `python3 examples/ch04_continuous_batching.py` 输出如下（`p` 表示 prefill，`d` 表示 decode）：

```text
step=00 work=[A:p6]             # 差额 12 -> min(12, 8, 6) = 6
step=01 work=[A:p6, B:p2]       # A 取 6 剩预算 2; B 到达 -> min(3, 2, 6) = 2
step=02 work=[A:d1, B:p1, C:p2] # A decode 1, B 补完 1, 剩预算 6; C 到达 -> 2
step=03 work=[A:d1, B:d1, C:d1] # 三请求同时 decode, 占满 max_num_seqs=3
```

关键直觉一目了然：B、C 根本不必等 A 吐完所有输出，只要每步预算和名额有余，就能立即混入同一轮。

## 4.12 KV Cache 是调度的硬约束

预算裁剪算出理想 token 数后，必须经 `KVCacheManager.allocate_slots()` 拿到物理 block 才能入批；失败时 running 走抢占重试、waiting 直接 `break`。Waiting 准入还附带三道显存安全护栏：

1. **完整序列必须装得下**：`full_sequence_must_fit` 在 `scheduler_reserve_full_isl`（默认 `True`）**或**本请求走异步 KV 加载时为真。准入前检查完整输入序列（ISL，并加上 `num_decode_step_tokens`）能否放进空闲 KV，避免靠很小的首 chunk 过度放行、随后一起长大触发连环抢占。它只做容量检查，不是一次性全部分配。
2. **`watermark`（默认 `0.0`）**：为 waiting/preempted 准入保留空闲 block 余量。注意传入条件是 `has_scheduled_reqs=bool(self.running)`——只要 `self.running` 非空（哪怕本轮都没分到 token）watermark 就生效；仅 `self.running` 为空时免检，避免死锁。
3. **`reserved_blocks`（异步 KV 加载专属）**：发起异步加载时扣除在途 prefill 与已停靠加载尚需的预留块（`_inflight_prefill_reserved_blocks()`，内部含 `_parked_reserved_blocks`），再加上本次命中、但其他请求随后会回收的块数 `num_recyclable_hit_blocks`。这样停靠中的异步加载不会抢光在途 prefill 赖以完成的 block。若本次命中确实抬高了别人的剩余需求，Scheduler 还会刷新所有 parked 请求的预留。

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler.schedule`、`_inflight_prefill_reserved_blocks`

[源码] `vllm/v1/core/kv_cache_manager.py` - `KVCacheManager.allocate_slots`

## 4.13 Preemption：释放、重置、回队

KV 容量耗尽时，`Scheduler._preempt_request()` 采用**释放缓存引用、重置计算进度、回队重算**的策略。请记住两点：第一，抢占**保留** `Request` 对象和已接受的输出 `_output_token_ids`，恢复时重算的是整段已有 token 序列的 KV，而不是丢掉已交付给用户的文字；第二，释放引用不等于立刻抹白显存，开启 prefix caching 后未覆写的整块仍可能在恢复时重新命中。

第一遍先记住 `_preempt_request()` 的 **3 个核心步骤**：

1. **释放缓存引用**：调用 `_free_request_blocks()` 释放（或按 fence 登记延迟释放）KV block，并释放 encoder cache。
2. **重置进度与状态**：将状态改为 `PREEMPTED`，把 `num_computed_tokens` 归零，并递增 `num_preemptions` 与 `_num_preempted_reqs`。
3. **回队并通知 Worker**：通过 `waiting.prepend_request()` 放回等待队列，并登记 `reset_preempted_req_ids` 让 Worker 清理对应状态。

若启用异步调度、推测解码或外部 connector，源码还会穿插**进阶清理（进阶，见 4.15–4.20）**：提前通知 `aux_output_connector`、清理 `_pending_encoder_input_ids` 与 `_inflight_prefills`、清空 `spec_token_ids`、把在途 `num_in_flight_tokens` 转为 `num_stale_output_tokens`（设 `drop_stale_output`）并清零 `num_output_placeholders` 与 `num_output_placeholder_steps`。

```mermaid
stateDiagram-v2
    RUNNING --> VICTIM: allocate_slots 失败并选中 victim
    VICTIM --> FREE: 释放 KV / encoder 引用 (受 fence 约束)
    FREE --> RESET: computed=0, 清空 draft 与 placeholders
    RESET --> PREEMPTED: 记录 stale 与抢占次数, 回队 waiting
    PREEMPTED --> RUNNING: 后续恢复准入并重算 (可重新命中 prefix cache)
```

> **读图方法：** 从 `RUNNING` 追到恢复准入，重点记住归零的是计算进度 `num_computed_tokens` 而已生成输出完好保留；仅 `RUNNING` 与 `PREEMPTED` 为真实枚举名，其余是 `_preempt_request()` 内部阶段。

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler._preempt_request`、`_free_request_blocks`

### 4.13.1 为什么必须把 `num_computed_tokens` 归零且警惕高并发抖动

既然释放了 KV block 引用，它们随时可能被别的请求复用覆写，把 `num_computed_tokens` 归零才能迫使恢复时重新查缓存并重算丢失区段。另一方面，反复抢占会制造大量重复 prefill，因此盲目调大 `max_num_seqs` 超出 KV 承载力时，吞吐反而会因 thrashing 下降。

## 4.14 FCFS 与 Priority 的真实含义

调度策略（`policy="fcfs"` 或 `"priority"`）同时决定 waiting 出队顺序与抢占 victim（开启迭代统计时队列外包 `TalliedRequestQueue`）：

| 维度 | `FCFSRequestQueue`（`deque`） | `PriorityRequestQueue`（`heapq` 最小堆） |
|---|---|---|
| Waiting 出队 | `popleft()` 先进先出；被抢占经 `prepend_request()` 插回队首 | 按 `Request.__lt__` 的 `(priority, arrival_time, request_id)` 出堆，**数值越小优先级越高**；`prepend_request()` 等价于普通入队 |
| 抢占 victim | 弹出队尾 `running[-1]`（最晚进入者） | `max(running, key=lambda r: (r.priority, r.arrival_time))`（优先级数值最大、同级最晚到者） |

再次强调：高优先级新请求先从 waiting 队首准入，不会一到就强行踢掉 GPU 上的低优先级请求；真正驱逐低优先级 running 请求只发生在 KV 扩容失败时。

[源码] `vllm/v1/core/sched/request_queue.py` - `FCFSRequestQueue`、`PriorityRequestQueue`、`create_request_queue`

[源码] `vllm/v1/request.py` - `Request.__lt__`

## 4.15 Prefix Cache 与远端 KV 如何改变准入

> 以下 4.15–4.22 为进阶扩展与调参：第一遍可以先跳过细节去跑 4.23 教学模型，第二遍再逐节对照源码。

Waiting 请求首次准入（`num_computed_tokens == 0`）时，Scheduler 先查本地 prefix cache 命中 $N_{\mathrm{hit,local}}$（`num_new_local_computed_tokens`），再查 KV connector 紧接其后的外部命中 $N_{\mathrm{hit,ext}}$（`num_external_computed_tokens`），得到起始计算进度与待算差额：

$$
N_{\mathrm{computed}}=N_{\mathrm{hit,local}}+N_{\mathrm{hit,ext}},\qquad N_{\mathrm{new}}=N_{\mathrm{tokens}}-N_{\mathrm{computed}}
$$

**白话：** 缓存里已经算好的前缀不必重算，请求直接从“本地命中 + 外部命中”之后起跑，余下的才是本轮差额。

**其中：** $N_{\mathrm{hit,local}}$ 是本地命中 token 数（上限至多 $N_{\mathrm{tokens}}-1$，留最后一个 token 产出 logits，同时受 `prefix_cache_hit_limit` 与 `aux_output_connector.max_cache_hit()` 限制）；$N_{\mathrm{hit,ext}}$ 是 connector 从整块对齐的本地命中末尾续上的外部命中 token 数（若外部命中严格长于本地 sub-block partial tail，会截断本地尾块以免 CoW（Copy-on-Write，写时复制）竞争）；$N_{\mathrm{tokens}}$ 是请求已知总 token 数（恢复请求含已生成输出）；单位均为 token。

**怎么算出来：** 本地与外部两段不重叠直接相加（源码断言不超过 $N_{\mathrm{tokens}}$），再用总长减去它就是 4.5 差额模型在无 draft/placeholder 时的特例。算例：$B_{\mathrm{blk}}=16$、$N_{\mathrm{tokens}}=100$，本地命中 4 整块得 $64$，外部命中 $16$，则 $N_{\mathrm{computed}}=64+16=80$ token，剩余 $N_{\mathrm{new}}=100-80=20$ token；若为 prompt 100、已输出 30 的被抢占请求且无命中，则 $N_{\mathrm{new}}=130-0=130$ token。

混合模型里，Full Attention 可能已经命中更长前缀，而 Mamba / 滑窗组还没跟上。`get_computed_blocks()` 因此返回三元组：命中块、命中 token 数，以及 `shared_prefix_boundary`。Scheduler 把它记到 `Request.shared_prefix_boundary`，用来钉住这个交界，避免稀疏保留策略把跨请求还能复用的前缀丢掉。这个边界**不计入**上面的 $N_{\mathrm{computed}}$。

若本步刚登记的前缀块还没被 forward 写进 KV（`has_unmaterialized_hit`），`allocate_slots()` 会直接返回 `None`，等下一步 `BlockPool.new_step_starts()` 清掉未物化集合后再准入。

**核对：** `vllm/v1/core/sched/scheduler.py` - `Scheduler.schedule`、`_get_local_prefix_cache_hit`；`vllm/v1/core/kv_cache_manager.py` - `KVCacheManager.get_computed_blocks`、`allocate_slots`；`vllm/v1/request.py` - `Request.get_max_cache_hit_length`、`Request.shared_prefix_boundary`。

外部命中按传输方式分两条路：**同步加载**直接标 `has_sync_kv_loads=True` 并进入本轮前向；**异步加载**（`load_kv_async=True`）则只分配 block、`num_new_tokens=0` 不跑前向，并把请求转入 `WAITING_FOR_REMOTE_KVS` 放进 `kv_holding_waiting`，待传输完成再恢复。工程边界要点（哈希与存储见第 05 章）：

- **异步拉取限流**：`max_num_inflight_kv_loads` 限制总在途拉取请求数并允许满槽预拉取；`max_async_kv_loads_per_step` 限制单步启动个数，防止单步大量整 prompt 分配拖慢同组 DP rank。
- **辅助输出上限与 Lookahead 哈希重建**：启用 `aux_output_connector` 时外部命中经 `cap_external_hit` 截断；启用 `num_hash_lookahead_tokens` 时，可恢复 streaming 请求从 0 重算前会清空并重建 `block_hashes`。
- **SWA（Sliding Window Attention，滑动窗口注意力）有界重放（`prefix_replay_tokens`）**：对需要滑窗重放的模型（如 DeepSeek-V4.1），无论本地 prefix cache 命中还是外部 KV 加载（含同步加载与异步加载完成/失败后），只要滑窗 cache group 未随本次加载一并恢复（`window_loaded=False`），`_mark_prefix_replay()` 都会回退重算命中尾部窗口以重建滑窗 KV；同时通过 `skip_zeroing_group_ids` 避免对正在异步写入的 cache group 并发清零。

[源码] `vllm/v1/core/sched/scheduler.py` - `_load_restores_replay_window`、`_mark_prefix_replay`、`_update_waiting_for_remote_kv`

[测试] `tests/v1/core/test_scheduler.py` - `test_prefix_hit_is_capped_at_retained_auxiliary_outputs`、`test_streaming_lookahead_hashes_follow_recomputed_kv`

## 4.16 多模态与 Encoder Budget

多模态请求在语言模型读到图像/音频占位 token 之前，必须保证对应特征已算完并留在 encoder cache 中。`schedule()` 先调 `_plan_encoder_inputs()`（内部用 `encoder_cache_manager.plan_evictions()` 包裹 `_try_schedule_encoder_inputs()` 做试算），等 KV block 也分配成功后才调 `_allocate_encoder_inputs()` 提交分配与驱逐；若该请求随后被 PRIORITY 抢占，未生效的驱逐会通过 `restore_unused_evictions()` 撤回。

三条实用细节：外部 EC connector 命中（`load_from_connector`）只占本地缓存空间、**不耗**单步 `encoder_compute_budget`；同一步重复图像只编码一次但经 `duplicate_encoder_inputs` 登记多重持有防止提前释放；纯 encoder 实例（`is_mm_encoder_only`）在全部 prompt（含所有 item）消费完后才于 `update_from_output()` 标记 `FINISHED_STOPPED`。

[源码] `vllm/v1/core/sched/scheduler.py` - `_plan_encoder_inputs`、`_try_schedule_encoder_inputs`、`_allocate_encoder_inputs`

[测试] `tests/v1/core/test_scheduler.py` - `test_no_mm_input_chunking`、`test_no_mm_input_chunking_for_same_step_duplicate`、`test_same_step_duplicate_encoder_input_stays_cached`

### 4.16.1 不切开多模态 item 的回退规则

当 `disable_chunked_mm_input=True` 且非 encoder-decoder 时，单个多模态 item 不能从中间劈开（且该检查在 warm cache 与重复输入之前执行）。设某与前瞻窗口 $[N_{\mathrm{computed}}, N_{\mathrm{computed}}+N_{\mathrm{new}}+\delta)$ 相交的 item 占据 $[\mathrm{pos}_{\mathrm{mm}}, \mathrm{pos}_{\mathrm{mm}}+N_{\mathrm{mm}})$，则切开判定与回退公式为：

$$
\text{split} \iff N_{\mathrm{computed}}+N_{\mathrm{new}} < \mathrm{pos}_{\mathrm{mm}}+N_{\mathrm{mm}},\qquad
N_{\mathrm{new}}' = \max\big(0,\ \mathrm{pos}_{\mathrm{mm}}-(N_{\mathrm{computed}}+\delta)\big)
$$

**白话：** 本轮终点盖不住 item 末尾就会把它劈成两半，必须回退到 item 起点之前（并留出前瞻位移）；如果已经站在 item 起点或内部，本轮干脆算 0 个，等下轮能整块装下再算。

**其中：** $\mathrm{pos}_{\mathrm{mm}}$ 是 `start_pos`， $N_{\mathrm{mm}}$ 是 `num_encoder_tokens`，$\delta$ 是 `shift_computed_tokens`（传入 `num_prefill_lookahead`，无前瞻为 0），$N_{\mathrm{new}}'$ 是回退后调度数，单位均为 token。

**怎么算出来：** 完整盖住 item 等价于 $N_{\mathrm{computed}}+N_{\mathrm{new}}\ge\mathrm{pos}_{\mathrm{mm}}+N_{\mathrm{mm}}$，取反即切开条件；回退后要求 $N_{\mathrm{computed}}+N_{\mathrm{new}}'+\delta\le\mathrm{pos}_{\mathrm{mm}}$，取最大非负整数即得上式（源码按 `num_computed_tokens < start_pos` 分两支，结果完全等价）。算例：4 个文本 token 后接 10 个图像 token（$\mathrm{pos}_{\mathrm{mm}}=4, N_{\mathrm{mm}}=10$，末尾 14）：

- $N_{\mathrm{computed}}=0, N_{\mathrm{new}}=6, \delta=0$：$0+6<14$，回退为 $N_{\mathrm{new}}'=\max(0,4-0)=4$（若 $\delta=1$ 则 $\max(0,4-1)=3$）；
- $N_{\mathrm{computed}}=4, N_{\mathrm{new}}=5, \delta=0$：$4+5<14$，回退为 $\max(0,4-4)=0$（若 $N_{\mathrm{new}}=10$ 则不切开）；
- prefix 命中停在 item 内，$N_{\mathrm{computed}}=7, N_{\mathrm{new}}=5, \delta=0$：$7+5<14$，回退为 $\max(0,4-7)=0$。

**核对：** `vllm/v1/core/sched/scheduler.py` - `_try_schedule_encoder_inputs`；上游测试 `test_no_mm_input_chunking_at_item_boundary`（偏移 400、长度 800）与 `test_no_mm_input_chunking_after_prefix_cache_hit_inside_item`。

```mermaid
flowchart TD
    A["item 与 [N_computed, N_computed + N_new + delta) 相交"] --> B{"disable_chunked_mm_input 且非 encoder-decoder?"}
    B -->|否| OK["保持原 N_new 继续"]
    B -->|是| C{"N_computed + N_new < pos_mm + N_mm?"}
    C -->|否| OK
    C -->|是| D{"N_computed < pos_mm?"}
    D -->|是| CUT["N_new = max(0, pos_mm - (N_computed + delta))"]
    D -->|否| ZERO["N_new = 0 (起点已在 item 上或内部)"]
    CUT --> E{"N_new == 0?"}
    E -->|是| SKIP["本轮跳过 (waiting 走 skip_request)"]
    E -->|否| OK2["只调度 item 之前的文本"]
    ZERO --> SKIP
```

> **读图方法：** 自上而下依次回答四个判断。重点看右下角：一旦回退为 0，waiting 请求走 `skip_request` 而非 `break`，不会挡住排在后面的纯文本请求。

### 4.16.2 Encoder cache 的截断与释放时机

当 `encoder_cache_manager.can_allocate()` 失败（预算或空间不足）时，若 $N_{\mathrm{computed}} < \mathrm{pos}_{\mathrm{mm}}$ 则截断至 item 之前：$N_{\mathrm{new}} \leftarrow \min(N_{\mathrm{new}},\ \mathrm{pos}_{\mathrm{mm}} - N_{\mathrm{computed}})$（例：$\mathrm{pos}_{\mathrm{mm}}=4, N_{\mathrm{computed}}=0, N_{\mathrm{new}}=6 \to 4$），否则置 0；此处无需扣 drafter 前瞻位移，因为 drafter 读不到未编码项时会回退为 token embedding。

已消费特征的释放条件（encoder-decoder 为 `num_computed_tokens > 0`，其余模型如下式）：

$$
\mathrm{pos}_{\mathrm{mm}} + N_{\mathrm{mm}} \le N_{\mathrm{computed}} - N_{\mathrm{placeholders}}
$$

**白话：** 只有当整个 item 已写入 decoder KV、且不会被异步 speculative rejection 回滚到 item 内部时才释放。

**其中：** $N_{\mathrm{computed}}-N_{\mathrm{placeholders}}$ 是扣除未确认异步占位后的安全进度，其余同上，单位均为 token。

**怎么算出来：** item 占到 $\mathrm{pos}_{\mathrm{mm}}+N_{\mathrm{mm}}-1$。例：$\mathrm{pos}_{\mathrm{mm}}=4, N_{\mathrm{mm}}=10$（末尾 14），$N_{\mathrm{computed}}=16, N_{\mathrm{placeholders}}=3$ 时 $16-3=13<14$ 不释放；$N_{\mathrm{placeholders}}=1$ 时 $16-1=15\ge 14$ 立即释放。`_free_encoder_inputs()` 在**两处**调用：`_update_after_schedule()` 中立即释放已安全覆盖的条目（Worker 按 step 顺序执行），以及 `update_from_output()` 结算路径中。**源码事实与注释差异：** `update_from_output()` 内注释写的是在解除占位后释放条目，但当前 revision 的实际顺序仍是先 `_free_encoder_inputs(request)`，再 `_update_request_with_output()` 扣减 `num_output_placeholders`。因此因本次 placeholder 扣减才跨过阈值的条目，要等到下一轮 `_update_after_schedule()`、后续 `update_from_output()` 或请求结束时才回收。

**核对：** `vllm/v1/core/sched/scheduler.py` - `_try_schedule_encoder_inputs`、`_update_after_schedule`、`update_from_output`、`_update_request_with_output`、`_free_encoder_inputs`；`tests/v1/core/test_scheduler.py` - `test_drafter_lookahead_encoder_cache_cap_makes_progress`、`test_free_encoder_inputs_respects_unconfirmed_placeholders`、`test_ec_connector_waits_for_embeddings_in_prefix_replay`。

## 4.17 `SchedulerOutput` 是执行合同

`schedule()` 产出的 `SchedulerOutput` 是控制面交给 Model Runner 的增量协议，核心设计是把“首次/恢复请求的全量数据”与“已缓存请求的增量变化”拆开，降低每步 IPC 与序列化开销。

### 4.17.1 新请求全量与老请求增量

每轮把所有运行中请求的完整 prompt 和采样参数重发给 Worker 开销过大，因此 `SchedulerOutput` 按“是否已在 Worker 缓存”拆成两份数据：

- **`scheduled_new_reqs`（`list[NewRequestData]`）**：首次发往 Worker 的完整数据（`prompt_token_ids`、`prefill_token_ids`、`mm_features`、`sampling_params`、`block_ids`、`num_computed_tokens`、`replay_start` 等）。被抢占恢复的请求也统一走 `NewRequestData` 重发，因抢占时 Worker 侧状态已清除，`prefill_token_ids` 装入 prompt 与此前已生成的全部输出。
- **`scheduled_cached_reqs`（`CachedRequestData`）**：已在 Worker 缓存的 `RUNNING` 请求仅发送五个列表：`req_ids`、`new_token_ids`（仅同步 PP 用）、`new_block_ids`、`num_computed_tokens`、`num_output_tokens`。

[源码] `vllm/v1/core/sched/output.py` - `NewRequestData`、`CachedRequestData`、`SchedulerOutput`

### 4.17.2 核心字段速查

除新旧请求列表外，`SchedulerOutput` 还携带本轮 token 分配、KV 块维护指令与扩展元数据：

| 字段 | 作用 |
|---|---|
| `num_scheduled_tokens` / `total_num_scheduled_tokens` | 每请求本轮 token 数及其总和 |
| `scheduled_spec_decode_tokens` / `scheduled_encoder_inputs` | 本轮要验证的 draft token / 要编码的多模态 item 索引 |
| `finished_req_ids` / `preempted_req_ids` | 通知 Worker 清理已完成或被抢占请求的状态 |
| `new_block_ids_to_zero` / `kv_cache_block_copies` / `mamba_prefill_checkpoints` | 前向之前需清零的新 block、CoW 拷贝与 Mamba checkpoint 导出 |
| `kv_connector_metadata` / `ec_connector_metadata` / `aux_output_connector_metadata` | 各类 connector 的执行元数据 |
| `has_sync_kv_loads` / `has_pending_kv_transfers` | 是否有同步 KV 加载 / 在途异步 KV 传输需 Worker 轮询 |
| `num_spec_tokens_to_schedule` / `skip_drafts` | 动态推测解码 $K$ 值 / 整轮可跳过 drafter 标志 |
| `encoder_input_updates` / `free_encoder_mm_hashes` / `encoder_cache_events` | 多模态 CPU payload 更新、GPU encoder cache 释放与事件 |
| `iteration_details` | 可选的调度时刻 prefill/decode 统计快照 |

### 4.17.3 跳过无效草稿：`skip_drafts`

开启有独立前向的 drafter（`can_skip_drafts` 即 `num_lookahead_tokens > 0`）时，如果本轮所有请求在下一步都**肯定用不上**新 draft，Scheduler 会置 `skip_drafts=True` 让 Worker 跳过 drafter：

$$
\operatorname{unused}(r)=\big[N_{\mathrm{computed}}+N_{\mathrm{new}}<N_{\mathrm{tokens}}\big] \vee \big[N_{\mathrm{out}}+1+a_{\mathrm{async}}\ge N_{\mathrm{max}}\big],\qquad
\mathrm{skip\_drafts}=\bigwedge_{r\in\mathrm{batch}}\operatorname{unused}(r)
$$

**白话：** 满足其一就肯定用不上 draft——要么本步是非末块 prefill（不采样），要么哪怕 draft 全被拒，本步加上在途采样步也必达 `max_tokens`。整批全部满足才跳过。

**其中：** $a_{\mathrm{async}}$ 在无异步 placeholder 时为 0，否则为 `_min_in_flight_output_tokens(request)` = `max(1, num_output_placeholder_steps * num_sampled_tokens_per_step)`（默认异步深度 2 的普通自回归为 1，更深异步调度时随在途步数增加）；$N_{\mathrm{max}}$ 为 `max_tokens`；其余同 4.5。单位检查：不等式两边均为 token 数。

**怎么算出来：** stop token 无法预知故判据偏保守，只看非末块 prefill 与必达 `max_tokens` 两类必然情形；任一请求不满足即置 `drafts_needed=True`（后续即使被抢占也不回撤）。例：r1（$N_{\mathrm{tokens}}=100, N_{\mathrm{computed}}=0, N_{\mathrm{new}}=64$）与 r2（$N_{\mathrm{tokens}}=50, N_{\mathrm{out}}=9, N_{\mathrm{max}}=10, N_{\mathrm{computed}}=49, N_{\mathrm{new}}=1, a_{\mathrm{async}}=0$）均 unused，故 `skip_drafts=True`；若 r2 改为 $N_{\mathrm{max}}=20$ 则 `False`。

**核对：** `vllm/v1/core/sched/scheduler.py` - `_drafts_unused`、`_min_in_flight_output_tokens`；`tests/v1/core/test_scheduler.py` - `test_skip_drafts_only_when_no_request_can_use_them`、`test_drafts_unused_with_async_placeholders`。

### 4.17.4 多模态 CPU Payload 生命周期：`encoder_input_updates`

Worker 会在 CPU 保留多模态原始输入以备 KV 失败回滚后重编码。`_get_encoder_input_updates()` 管理这份内存的生命周期：新请求的非共享内存（不含 `"address"`）本地 `data` 登记进 `_pending_encoder_input_ids`；回滚需重编码且不在 pending 时重发 payload；当待释放 item 落入已确认进度之内（$\mathrm{pos}_{\mathrm{mm}}+N_{\mathrm{mm}}\le N_{\mathrm{confirmed}}$，encoder-decoder 为 $N_{\mathrm{confirmed}}>0$）时发 `None` 释放：

$$
N_{\mathrm{confirmed}} = N_{\mathrm{computed}} - \max\bigl(N_{\mathrm{placeholders}},\; N_{\mathrm{in\ flight}}\bigr)
$$

**白话：** 必须从乐观进度里扣掉还在途的 prefill 与异步占位，确认图像已被真实消费完毕，才允许 Worker 释放 CPU payload。

**其中：** $N_{\mathrm{confirmed}}$ 为已确认进度，$N_{\mathrm{in\ flight}}$ 为 `num_in_flight_tokens`，$N_{\mathrm{placeholders}}$ 为 `num_output_placeholders`，单位均为 token。

**怎么算出来：** 在途 prefill 与 placeholder 存在重叠，取较大者扣除偏保守。例：$\mathrm{pos}_{\mathrm{mm}}=4, N_{\mathrm{mm}}=10$（末尾 14），调度后 $N_{\mathrm{computed}}=16, N_{\mathrm{in\ flight}}=4, N_{\mathrm{placeholders}}=0$ 时 $N_{\mathrm{confirmed}}=16-\max(0,4)=12<14$ 保留；待在途归零后 $N_{\mathrm{confirmed}}=16\ge 14$ 释放。

**核对：** `vllm/v1/core/sched/scheduler.py` - `_get_encoder_input_updates`；`tests/v1/core/test_scheduler.py` - `test_cpu_encoder_input_updates_wait_for_completed_prefill`、`test_cpu_encoder_input_updates_resume_and_abort`、`test_cpu_encoder_input_updates_restore_after_kv_load_failure`。

## 4.18 为什么 Schedule 后立即乐观推进

`schedule()` 返回前就会先执行 `_update_after_schedule()`，不等 GPU 返回便把 `num_computed_tokens` 和 `num_in_flight_tokens` 加上本轮调度数，重算 `is_prefill_chunk`，提前调 `_free_encoder_inputs()`，并把 `finished_req_ids` / `reset_preempted_req_ids` 换成新空集合（不原地 `clear()` 以免破坏已放进 `SchedulerOutput` 的引用）。异步调度下 `AsyncScheduler._update_after_schedule()` 还会为非 prefill chunk 递增 `num_output_placeholders` 与 `num_output_placeholder_steps`，填入占位草稿 `[-1] * K`，并设置 PP decode 节拍 `next_decode_eligible_step = current_step + decode_stagger`。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant Q as Request 计数
    participant EC as EngineCore
    participant M as Model Runner
    EC->>S: schedule() step N
    S->>Q: computed += scheduled, in_flight += scheduled
    S-->>EC: step N SchedulerOutput
    EC->>M: 提交 step N 执行
    Note over S,Q: async / PP 允许在 step N 返回前规划下一步
    EC->>S: schedule() step N+1
    S-->>EC: step N+1 SchedulerOutput
    EC->>M: 提交 step N+1 执行
    M-->>EC: step N ModelRunnerOutput
    EC->>S: update_from_output()
    S->>Q: in_flight -= scheduled, 必要时回滚 rejected / stale
```

> **读图方法：** 观察 step N 与 step N+1 的交错——正因 step N 调度完即乐观推进进度，PP 或可配深度的异步调度（`async_scheduling_depth`，默认 2）才能准确规划 step N+1；代价是由 `update_from_output()` 负责拒绝、失败和中止时的回滚。

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler._update_after_schedule`

[源码] `vllm/v1/core/sched/async_scheduler.py` - `AsyncScheduler._update_after_schedule`

## 4.19 `update_from_output()` 怎样结算

Model Runner 返回 `ModelRunnerOutput` 后，`update_from_output()` 把乐观预测账本结算成真实状态。

```mermaid
flowchart TB
    A["收到 ModelRunnerOutput"] --> B["推进 processed_step_seq, 排空 deferred frees 与 deferred loads"]
    B --> C["处理 KV connector 失败与 invalid blocks"]
    C --> D["逐请求扣减 num_in_flight_tokens (及 stale share)"]
    D --> E{"已 abort / finish 或 KV 失败跳过?"}
    E -->|是| SKIP["忽略迟到结果"]
    E -->|否| F{"stale 且 drop_stale_output?"}
    F -->|是| SKIP
    F -->|否| G["结算 speculative accepted / rejected 并回滚进度"]
    G --> H["追加新 token, 检查 stop / length / grammar / error 并裁剪"]
    H --> CB["cache_blocks() 只缓存已确认部分"]
    CB --> J{"已停止?"}
    J -->|彻底结束| FREE["移出队列并释放 KV / encoder / connector"]
    J -->|流式会话继续| RQ["移出旧队列后统一重新入队"]
    J -->|否| KEEP["保持状态"]
    FREE --> OUT["构造 EngineCoreOutputs 与统计"]
    RQ --> OUT
    KEEP --> OUT
```

> **读图方法：** 从上向下追一次结果的完整结算：先做全局 fence 与 KV 失败清理，再逐请求减在途账、过滤中止/丢弃旧结果、回滚拒绝与裁剪、写前缀缓存，最后按是否停止决定释放或继续。

### 4.19.1 In-flight 减账与 Abort / Stale 过滤

每个被调度请求先扣 `num_in_flight_tokens -= num_tokens_scheduled`（若存在抢占遗留的 `num_stale_output_tokens > 0`，同步扣减并标记 `output_is_stale`）。若请求已不在 `self.requests` 或 `is_finished()` 为真（执行期间被前端 abort），或 `output_is_stale and drop_stale_output`，直接 `continue` 跳过，绝不让迟到结果复活请求。

### 4.19.2 仅在需要时向外发射输出

Partial prefill 本身不发射可见输出；仅当产生新 token、`pooler_output` 或触发停止时才构造 `EngineCoreOutput`。

### 4.19.3 Speculative rejection 回滚与 stop 裁剪

验证结果回来后，回滚严格分两步（非 stale 且非 prefill chunk 步同时扣减 `num_output_placeholder_steps -= 1`）：

**第一步（拒绝回滚，得到中间值 $N_{\mathrm{computed}}^{(1)}, N_{\mathrm{placeholders}}^{(1)}$）：** 设本步调度了 $N_{\mathrm{spec}}$ 个 draft，返回 $k$ 个 token（含最后 1 个主模型采样 token），则接受 $k-1$ 个、拒绝 $N_{\mathrm{spec}}-(k-1)$ 个，非 stale 时从两个计数退回拒绝数：

$$
\begin{aligned}
N_{\mathrm{computed}}^{(1)} &= N_{\mathrm{computed}}-\bigl(N_{\mathrm{spec}}-(k-1)\bigr),\\
N_{\mathrm{placeholders}}^{(1)} &= N_{\mathrm{placeholders}}-\bigl(N_{\mathrm{spec}}-(k-1)\bigr).
\end{aligned}
$$

**第二步（输出结算与可选 stop 裁剪，在 `_update_request_with_output()` 中得到最终值 $N_{\mathrm{computed}}^{(2)}, N_{\mathrm{placeholders}}^{(2)}$）：** 无论是否触发 stop，只要非 stale 且 $N_{\mathrm{placeholders}}^{(1)}>0$，源码**始终**从 placeholder 中全额扣减本批返回的 $k$ 个；仅当逐个追加 token 调用 `check_stop()` 时在第 $j$ 个（$1\le j\le k$）提前触发 stop 并裁掉后 $k-j$ 个，才额外将 $N_{\mathrm{computed}}^{(1)}$ 回退 $k-j$（未触发 stop 时相当于 $j=k$，即 $N_{\mathrm{computed}}^{(2)}=N_{\mathrm{computed}}^{(1)}$ 不再回退）：

$$
N_{\mathrm{placeholders}}^{(2)} = N_{\mathrm{placeholders}}^{(1)}-k,\qquad
N_{\mathrm{computed}}^{(2)} = N_{\mathrm{computed}}^{(1)}-(k-j)
$$

**白话：** 第一步把被主模型否决的 draft 从进度与占位里退掉；第二步里，placeholder 总是按整批返回的 $k$ 全额兑现清账，而进度指针 `num_computed_tokens` 只在提前触发 stop 时额外退掉被裁掉的 $k-j$ 个（保证流式会话续传不错位）。stale 输出两步都不动账。

**其中：** $N_{\mathrm{spec}}$ 是本步调度 draft 数；$k$ 是返回 token 数；$j$ 在触发 stop 时是命中 stop 的序号（$1\le j\le k$），未触发 stop 时记 $j=k$；$k,j$ 均为本节局部字母，单位均为 token。placeholder 扣减仅在非 stale 且 $N_{\mathrm{placeholders}}>0$ 时执行（同步调度下恒为 0）。

**怎么算出来：** 完整手算（async + spec decode，3 个 draft）：起点 $N_{\mathrm{tokens}}=20, N_{\mathrm{computed}}=19, N_{\mathrm{placeholders}}=0$：

1. 调度 $N_{\mathrm{new}}=20+3+0-19=4$，乐观推进后 $N_{\mathrm{computed}}=23$、在途 4、$N_{\mathrm{placeholders}}=4$；
2. 返回 $k=3$（接受 2 个、拒绝 1 个），在途归 0；
3. 第一步拒绝回滚：拒绝数 $3-(3-1)=1 \implies N_{\mathrm{computed}}^{(1)}=22,\ N_{\mathrm{placeholders}}^{(1)}=3$；
4. 第二步输出结算（第 $j=2$ 个触发 stop）：$N_{\mathrm{computed}}^{(2)}=22-(3-2)=21,\ N_{\mathrm{placeholders}}^{(2)}=3-3=0$，序列保留 2 个新 token 至 $N_{\mathrm{tokens}}=22$（若未触发 stop，则 $N_{\mathrm{placeholders}}^{(2)}=3-3=0$ 仍照常扣减，而 $N_{\mathrm{computed}}^{(2)}$ 保持 $22$）。

终点检查：$N_{\mathrm{computed}}^{(2)}=21=N_{\mathrm{tokens}}-1$，正好留下最后一个已确认 token 待下一步算 KV。

```mermaid
sequenceDiagram
    participant S as Scheduler.schedule
    participant Q as Request 计数
    participant M as Model Runner
    participant U as update_from_output
    Note over Q: 起点 N_tokens=20, N_computed=19, N_placeholders=0, 3 个 draft
    S->>Q: N_new = 20 + 3 + 0 - 19 = 4
    S->>Q: _update_after_schedule: N_computed=23, in_flight=4, N_placeholders=4
    S-->>M: 提交 4 个 token (1 个已知 + 3 个 draft)
    M-->>U: 返回 k=3 个 token (接受 2 个, 拒绝 1 个)
    U->>Q: in_flight 减 4 到 0
    U->>Q: 第一步拒绝回滚: N_computed 23->22, N_placeholders 4->3
    U->>Q: 逐个追加并在第 j=2 个触发 stop
    U->>Q: 第二步结算与 stop 裁剪: N_computed 22->21, N_placeholders 3->0
    Note over Q: 终点 N_tokens=22, N_computed=21 = N_tokens - 1
    U->>Q: cache_blocks(request, 21 - 0)
```

> **读图方法：** 沿时间线盯住 `Request 计数` 列的三次改账：调度乐观到 23 -> 拒绝回滚到 22 -> stop 裁剪到 21，最终满足 `N_computed = N_tokens - 1`。同步调度下只需看 `N_computed`。

结算后，原为 `RUNNING`、非 stale 且涉及 placeholder / spec decode（或同步 Mamba + prefix caching）的请求会调 `kv_cache_manager.cache_blocks(request, num_computed_tokens - num_in_flight_tokens)`，只缓存已确认的 $N_{\mathrm{cacheable}}=N_{\mathrm{computed}}-N_{\mathrm{in\ flight}}$（上例为 $21-0=21$）。

**核对：** `vllm/v1/core/sched/scheduler.py` - `update_from_output`、`_update_request_with_output`；`tests/v1/core/test_scheduler.py` - `test_finished_spec_request_caches_completed_blocks`、`test_async_output_does_not_cache_inflight_tokens`；`tests/v1/streaming_input/test_scheduler_streaming.py` - `test_next_chunk_fully_computed_after_stop_on_accepted_draft`。

### 4.19.4 停止判定、错误与队列一致性

Scheduler 侧的 `check_stop()` 检查 EOS、stop token ID、长度上限和重复检测；stop string 由前端 `OutputProcessor` 增量解码后再发 abort。grammar 编译失败登记在 `grammar_compile_error_reqs` 中，以 `RequestError(code="validation_error", ...)` 仅结束该请求；流式会话在 `_handle_stopped_request()` 判定继续时先暂存进 `continuing_reqs`，等所有已停止请求统一从 `running` 及三条等待队列移出后再 `_enqueue_waiting_request()`，保证每个请求严格只在一个队列中。

[源码] `vllm/v1/core/sched/utils.py` - `check_stop`

[源码] `vllm/v1/engine/output_processor.py` - `OutputProcessor.process_outputs`

[测试] `tests/v1/core/test_scheduler.py` - `test_grammar_compile_error_finishes_only_request`

[测试] `tests/v1/streaming_input/test_scheduler_streaming.py` - `test_session_resumes_after_stop_while_preempted`、`test_non_resumable_request_stays_dequeued_after_stop_while_preempted`

## 4.20 多个在途 Batch 为什么需要 Fence

当 `max_concurrent_batches > 1`（PP 或异步调度）且存在非保序 KV 加载（`kv_transfer_config.is_kv_consumer` 或 `connector.has_unordered_loads`）时，CPU 收到 abort/finish 不代表 GPU 上旧 step 已经停止写该请求的 block。为此 Scheduler 启用 `defer_block_free=True`，用步序号做栅栏：

- 非空 `schedule()` 使 `sched_step_seq += 1`，并在 `_update_after_schedule()` 记录 `request.last_sched_seq = sched_step_seq`；
- 释放 block（含 `_free_request_blocks()` 与 CoW/Mamba checkpoint 保留块走的 `_free_cow_retained_blocks()`）时，只要 `fence_seq > processed_step_seq`，先压入 `deferred_frees` 队列不回池；
- 非空 `update_from_output()` 确认 GPU 写入完成后执行 `processed_step_seq += 1` 并调用 `_drain_deferred_frees()` 归还已过 fence 的 block。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant G as GPU stream
    participant P as KV block pool
    S->>G: step 10 写 block 7 (sched_step_seq=10)
    S->>S: 请求 abort / finish
    Note over S,P: processed_step_seq=9 < 10, 不能立刻复用 block 7
    S->>P: deferred_frees 登记 (fence=10, block 7)
    G-->>S: step 10 输出完成
    S->>S: processed_step_seq 增至 10
    S->>P: _drain_deferred_frees() 归还 block 7
```

> **读图方法：** 盯着 `sched_step_seq` 与 `processed_step_seq` 的追赶关系：只有 `processed_step_seq` 追平 fence，block 才能回池，避免新请求或远端 KV load 与旧 GPU 写入发生数据竞争。

[源码] `vllm/v1/core/sched/scheduler.py` - `_free_request_blocks`、`_free_cow_retained_blocks`、`_drain_deferred_frees`

[测试] `tests/v1/core/test_deferred_block_free.py` - `test_finish_defers_free_until_inflight_step_done`、`test_fence_held_across_multiple_inflight_steps`

### 4.20.1 推迟异步 KV 加载与延迟释放

在稀疏 MLA（Multi-head Latent Attention，多头潜在注意力）主机卸载（HiSparse，`kv_cache_config.hisparse_host_num_blocks is not None`）与 `defer_block_free` 同时开启时，Scheduler 还会启用 `defer_async_loads=True`：因解码端在页面被复用前仍可能读取旧页，异步 KV 加载同样需等在途步结束。若准入时 `sched_step_seq > processed_step_seq`，先把加载计划记入 `deferred_loads[req_id]`，待 `update_from_output()` 推进 `processed_step_seq` 并排空 `deferred_frees` 后再由 `_drain_deferred_loads()` 调 `connector.update_state_after_alloc()` 并补记命中统计；若请求在启动前就被 abort，`finish_requests()` 弹出 `deferred_loads` 即可知加载未开始，不必 `delay_free_blocks`。

[源码] `vllm/v1/core/sched/scheduler.py` - `_drain_deferred_loads`、`finish_requests`

[测试] `tests/v1/core/test_deferred_block_free.py` - `test_deferred_async_load_registers_after_inflight_step`、`test_async_load_registers_immediately_without_deferral`、`test_abort_deferred_async_load_frees_after_inflight_step`

## 4.21 暂停、Prefill 节拍、跨 DP 暂缓与 PP 配合

本节梳理四类外围控制机制：引擎暂停、固定 prefill 节拍、跨 DP 成本自适应暂缓、PP 微批拆分与空步抑制，以及存活判定。

### 4.21.1 暂停状态（Pause）

`PauseState` 包含 `UNPAUSED`、`PAUSED_NEW`（停接新 `waiting`/`async_kv_waiting`，但继续排空 `running` 与 `kv_holding_waiting`）和 `PAUSED_ALL`（`token_budget = 0` 全停）。`get_num_unfinished_requests()` 在 `PAUSED_ALL` 返回 0，在 `PAUSED_NEW` 只计 `running + kv_holding_waiting` 并扣掉闲置流式会话 `num_waiting_for_streaming_input`；入口暂停拒绝新请求时，借助 `SchedulerInterface.has_request(request_id)` 放行已有流式会话的续传。

[源码] `vllm/v1/core/sched/interface.py` - `PauseState`、`SchedulerInterface.has_request`

[测试] `tests/v1/core/test_scheduler.py` - `test_pause_new_drains_async_kv_loads`、`test_pause_new_ignores_streaming_session_waiting_for_input`

### 4.21.2 Prefill 固定节拍（`prefill_schedule_interval`）

配置 `prefill_schedule_interval`（$I_{\mathrm{pf}}$，默认 1）可让 decode 连续跑多步或在多 DP rank 间对齐 prefill。步计数由 EngineCore 维护并作为布尔值 `throttle_prefills` 传入 `Scheduler.schedule()`：单引擎与稠密 DP 由 `EngineCore._should_throttle_prefills()` 按 `num_executed_steps`（仅计调度了 token 的步）计算；MoE DP 由 `DPEngineCoreProc._should_throttle_prefills()` 按全 rank 一致的 `step_counter` 计算（新 wave 从 0 起，空闲后首步立刻放行）。Scheduler 再结合满载与 decode 状态判定：

$$
\mathrm{defer}\iff \mathrm{throttle}\ \wedge\ \neg\,\mathrm{cap\_bound}\ \wedge\ \exists\,\text{running decode},\qquad
\mathrm{throttle}\iff I_{\mathrm{pf}}>1\ \wedge\ (n_{\mathrm{step}} \bmod I_{\mathrm{pf}})\neq 0
$$

**白话：** 每 $I_{\mathrm{pf}}$ 步里只有步号整除 $I_{\mathrm{pf}}$ 的那一步放行 prefill，其余步让给 decode；但若上次放行后队列仍积压（$\mathrm{cap\_bound}$ 为真）或当前无 decode 可做，就不延期以免空转或队列暴涨。

**其中：** $I_{\mathrm{pf}}$ 是 `prefill_schedule_interval`；$n_{\mathrm{step}}$ 是 EngineCore 步计数；$\mathrm{cap\_bound}$ 是 `prefill_capacity_bound`（在非延期步结束刷新为 `num_waiting > len(deferred_waiting)`）；“running decode”指 `self.running` 中存在 `not r.is_prefill_chunk`。

**怎么算出来：** 三个条件取“且”。算例（$I_{\mathrm{pf}}=4$、未满载且有 decode）：$n_{\mathrm{step}}=0,4,8$ 放行，$1,2,3,5,6,7$ 延期——因此一个需 3 个 chunk 的长 prompt 会在 $n_{\mathrm{step}}=0,4,8$ 推进、共跨 9 步完成。延期步跳过 running prefill chunk，并在 waiting 端遇到扣除 SWA replay 后仍需本地 prefill 计算（`effective_computed_tokens < request.num_tokens - 1`）的请求时 `break`。

**核对：** `vllm/v1/engine/core.py` - `EngineCore._should_throttle_prefills`、`DPEngineCoreProc._should_throttle_prefills`；`vllm/v1/core/sched/scheduler.py` - `Scheduler.schedule`；`tests/v1/engine/test_engine_core.py` - `test_prefill_interval_counts_only_executed_steps`；`tests/v1/distributed/test_async_llm_dp.py` - `test_dp_prefill_schedule_interval`。

### 4.21.3 成本自适应跨 DP 暂缓（`PrefillHold`）

MoE + DP attention + EP 下所有 DP rank 锁步执行，单个 rank 跑 prefill 就会拖慢全体 rank 的 decode。开启 `enable_prefill_hold=True`（与 `prefill_schedule_interval > 1` 互斥）后，Scheduler 创建 `PrefillHold` 接管 `defer_prefills`：

1. 每步 DP 状态同步 all-reduce 时，`DPEngineCoreProc` 调用 `Scheduler.collect_dp_state()` -> `PrefillHold.local_row()`，把本 rank 的 7 维紧凑状态 `_RankRow`（完成标志、步周期、完成 prefill token 数、是否有待做 prefill、拟跑 token 数、running decode 数、可启动 prefill 数）搭便车广播给所有 rank，零额外 RPC。
2. 同步后各 rank 在 `Scheduler.update_dp_state()` 中运行同一个确定性 `PrefillHoldPolicy.update()`：在线拟合纯 decode 耗时与混合步额外开销（固定开销 + 最慢 rank token 开销 + 总 token 开销），再用在线 Ski-Rental 权衡等待请求的 TTFT 代价（`prefill_hold_ttft_weight`）与跨 rank 失衡/固定开销浪费，在不超过最长等待 `prefill_hold_max_wait`（默认 1.0 秒）的前提下让所有 rank 同步暂缓或一起释放 prefill。

[源码] `vllm/v1/core/sched/dp_prefill_hold.py` - `PrefillHold`、`PrefillHoldPolicy`、`_RankRow`

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler.collect_dp_state`、`Scheduler.update_dp_state`

[测试] `tests/v1/core/test_dp_prefill_hold.py` - `test_ski_rental_holds_then_releases_and_ignores_non_amortizable_b`、`test_max_wait_bounds_each_hold`

### 4.21.4 流水线并行配合（`PPMicrobatchCap` 与 `should_schedule`）

流水线并行（`pipeline_parallel_size > 1`）有两项专属调度配合：

- **微批预算封顶（`PPMicrobatchCap`）**：PP > 1、开启切片、允许切分多模态且无 Mamba 块对齐时，初始化 `token_budget` 后调用 `PPMicrobatchCap.apply(budget)`：借助 `WaitingPrefillEstimator`（跨步缓存前缀命中估算并计入 SWA replay）汇总在途与等待中的未缓存 prefill 积压，将 prefill 预算封顶在 `max(pp_microbatch_min_tokens, num_prefill_lookahead, cdiv(prefill_backlog, pp_size))`（`pp_microbatch_min_tokens` 默认 4096，设 0 关闭）再加运行中 decode token 数，使轻负载 prefill 被均匀拆成能填满各级流水线的微批。
- **跳过无效空步（`should_schedule()`）**：纯 PP（非 DP）下，若某步调度了 0 token 且无等待 decode 节拍的请求，记录 `self._idle_step = scheduler_output` 使 `should_schedule()` 返回 `False`，避免 EngineCore 连续空转；一旦新请求到达（`add_request`）或在途步返回（`update_from_output`）即清空恢复。

[源码] `vllm/v1/core/sched/pp_utils.py` - `PPMicrobatchCap`

[源码] `vllm/v1/core/sched/prefill_utils.py` - `WaitingPrefillEstimator`

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler.should_schedule`

[测试] `tests/v1/core/test_async_scheduler.py` - `test_pp_microbatch_cap`、`test_should_schedule_skips_idle_steps`

### 4.21.5 存活判定（`has_requests()`）

`Scheduler.has_requests()` 为真不只看是否还有未吐完的用户请求，以下任一成立都会让 EngineCore 保持运转：`has_unfinished_requests()`、`has_finished_requests()`（含待发 `finished_req_ids` 或等 KV connector 延迟释放）、`bool(self.dropped_streaming_updates)`（有超长丢弃的流式更新待回报），以及 KV 或 EC connector 的 `has_pending_push_work()`。

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler.has_requests`、`has_finished_requests`

## 4.22 配置参数怎样影响吞吐与延迟

调参前先定目标（TTFT、TPOT、吞吐还是公平性），几乎没有参数能同时把所有指标推向更好。

### 4.22.1 常用调度参数速查表

下面列出 `vllm/config/scheduler.py` 中直接控制本章机制的核心参数：

| 参数 | 增大或开启后的常见收益 | 主要风险与代价 |
|---|---|---|
| `max_num_batched_tokens` / `max_num_scheduled_tokens` | 更大 prefill 吞吐与 GPU 利用率 | 单步拉长，decode TPOT 尖峰增大 |
| `max_num_seqs` / `max_num_active_seqs` | 提高 decode 并发（后者可单独调低活跃批而不缩 Graph） | 超出 KV 承载力会引发抢占与抖动 |
| `long_prefill_token_threshold`（及 `..._adaptive`） | 调小减少长 prefill 对 decode 的干扰；adaptive 兜底公平份额 | 过小切得过碎（单请求绕过，0 关闭） |
| `scheduler_reserve_full_isl` / `watermark` | 减少过度准入与反复抢占 | 显存紧张时更保守，排队偏长 |
| `cache_aware_admission_window` | 缓存压力高时优先放行命中前缀的请求，减少误驱逐 | 略微打破窗口内到达序，增加查表开销 |
| `prefill_schedule_interval` / `enable_prefill_hold` | 让 decode 连续推进或对齐跨 DP prefill（二者互斥） | 拉长新请求 TTFT；hold 需每步 DP 同步 |
| `pp_microbatch_min_tokens` | PP 下拆分轻负载 prefill 填满流水线级 | 过小增加启动开销（0 关闭） |
| `async_scheduling_depth` | 增大可掩盖跨节点或低 batch 主机延迟（默认 2） | 增大在途状态与回滚跨度 |
| `max_num_inflight_kv_loads` / `max_async_kv_loads_per_step` | 控制异步 KV 拉取积压与单步启动开销，支持满槽预拉取 | 限得过紧拖慢 P/D（Prefill/Decode 分离部署）解码端预热 |
| `encoder_cache_size` | 独立放大跨请求视觉特征复用容量 | 占 GPU 显存，挤占 KV Cache |
| `policy="priority"` | 支持紧急业务优先准入与抗抢占 | 持续高优流量下低优请求可能饥饿 |

注：`max_num_queued_reqs` 和 `max_num_queued_tokens` 是 API server 侧全局准入阀门（超限回 HTTP 503 供重试），不同于 Scheduler 单轮预算。

### 4.22.2 常见调参反效果

实践中五个典型反效果：`max_num_batched_tokens` 太小导致碎片开销飙升、太大导致 decode TPOT 尖峰；`max_num_seqs` 太大引发 KV 抢占反而掉吞吐；`reserve_full_isl`/`watermark` 过严造成 GPU 空闲却排长队；`priority` 无兜底饿死低优请求。系统化的多指标压测方法见第 10 章。

## 4.23 随书最小调度器

本章提供零外部依赖的 [教学模型](../../examples/ch04_continuous_batching.py)，完整保留了动态到达、四态流转、`target - computed` 差额、running-first / waiting-second、三重预算、chunked prefill、FCFS/Priority、KV 容量抢占和乐观推进，刻意省略了块粒度/prefix hash/CoW、encoder/LoRA/grammar/connector、speculative/async 与 DP/PP 协调，专用于验证控制流直觉。在仓库根目录运行：

```bash
python3 examples/ch04_continuous_batching.py
python3 -m unittest tests/test_ch04_continuous_batching.py
```

9 个单元测试依次验证：新请求中途入批、decode 与 chunked prefill 共享预算、三类预算不越界、priority 小数字优先、KV 压力下 priority 抢占重算、FCFS 抢占队尾、关闭 chunking 时不越过队首长请求，以及 3 请求 PRIORITY 场景下抢占先序 victim 时不跳过后续请求与自我抢占后当步继续推进高优请求。

## 4.24 建议实验

完整步骤、参数与 CPU 实测观察见 [第 4 章实验记录](../../experiments/ch04-continuous-batching.md)。建议用教学模型依次跑完与实验记录一一对应的五组对照实验：

- **实验 A（Static vs Continuous）**：用默认 A/B/C 演示负载（预算 8、阈值 6、`max_num_seqs=3`），对比 B、C 的首次调度步（step 1、2）与静态批的队首等待差异。
- **实验 B（改变 Token Budget）**：保持 A/B/C 负载且 `long_prefill_token_threshold=0`，依次设 `max_num_scheduled_tokens` 为 `4、8、16、32`，观察切块数、短请求首入步与总步数。
- **实验 C（开关 Chunked Prefill）**：设 `max_num_scheduled_tokens=1024`，排入两长（`prompt=800`）一短（`prompt=10`）三个请求，观察关闭切片时 `long` 放不下导致 `short` 被队首阻塞的现象。
- **实验 D（KV 压力与抢占）**：用 `low(prompt=4, max_new=3, priority=5)` 与 `high(prompt=4, max_new=3, priority=0)`，设 `kv_capacity_tokens=9` 且 `reserve_full_prompt=False`，对比 FCFS/PRIORITY 下的 `num_preemptions` 与重复计算量。
- **实验 E（FCFS vs Priority 与饥饿观察）**：对比 FCFS 与 Priority 的准入顺序和抗抢占行为，再持续注入 `priority=0` 流量观察无 aging 时的低优饥饿。

## 4.25 用上游测试校正文档结论

读源码不能只看 happy path，以下六组上游测试直接验证了最易误判的边界行为：

1. `test_schedule_concurrent_partial_requests`：3 个长请求同轮分得 `400, 400, 224` 并与 decode 混排，推翻“一轮只能跑一个 prefill”。
2. `test_schedule_order`：关闭 chunking 后短请求不能越过放不下的队首长请求。
3. `test_preempt_during_execution`：多在途 batch 下，先跑请求后续扩容吃满 KV 会把第二个 running 请求标为 `PREEMPTED`。
4. `test_priority_scheduling_basic_ordering`：输入优先级 `[2, 0, 1]` 按 `0, 1, 2` 调度，确认小数字优先。
5. `test_priority_scheduling_preemption_and_resumption_when_out_of_kv`：低优 running 被抢占，待高优结束释块后恢复。
6. `test_pause_new_drains_async_kv_loads` 与 `test_pause_new_ignores_streaming_session_waiting_for_input`：界定 `PAUSED_NEW` 的排空边界。

[测试] `tests/v1/core/test_scheduler.py` - `test_schedule_concurrent_partial_requests`、`test_schedule_order`、`test_preempt_during_execution`、`test_priority_scheduling_basic_ordering`、`test_priority_scheduling_preemption_and_resumption_when_out_of_kv`、`test_pause_new_drains_async_kv_loads`、`test_pause_new_ignores_streaming_session_waiting_for_input`

## 4.26 排查“请求为什么没被调度”的方法

遇到请求迟迟不出字，按三层逐级隔离最快：

```mermaid
flowchart LR
    Q["请求没输出"] --> S{"SchedulerOutput 里有它吗?"}
    S -->|没有| C["查状态、所属队列、三类预算、KV / encoder 分配与抢占"]
    S -->|有| M{"ModelRunnerOutput 里有对应行吗?"}
    M -->|没有| R["查 Runner batch 构建或执行异常"]
    M -->|有| U{"update_from_output 跳过了它吗?"}
    U -->|是| A["查 abort / stale / KV load failure / 已 finish"]
    U -->|否| O["查 OutputProcessor / detokenize / 前端流式推送"]
```

> **读图方法：** 从左到右连问三个“有没有”，把问题迅速隔离到控制面（Scheduler）、执行面（Model Runner）或结算/前端层。断点细追时依次核对：状态与所在队列 -> 差额与预算 -> `allocate_slots()` 返回值 -> 是否抢占 -> waiting 是 skip 还是 break -> `update_from_output` 是否判为 stale/rejected/finished。

## 4.27 常见误解与修正

对照检查以下八个高频误解：

1. **Continuous batching 是一个独立类** -> 它是 EngineCore 循环、Scheduler 逐轮重排、完成释放与 Runner 增量更新共同形成的效果。
2. **Scheduler 先做完 prefill 再切 decode** -> V1 用 token 差额统一描述，同一 step 可混排多个 partial prefill 与 decode。
3. **`max_num_batched_tokens` 就是 batch size** -> 它是总输入 token 容量，并发请求数由 `max_num_seqs` / `max_num_active_seqs` 管，且均不替代 KV/encoder/长度检查。
4. **高优先级请求一到就踢掉低优先级 running** -> Running 仍优先；高优新请求先从 waiting 队首准入，真正抢占发生在 KV 扩容失败时。
5. **被抢占请求保留原计算进度** -> `_preempt_request()` 释放 KV 并把 `num_computed_tokens` 归零，恢复时可重查 prefix cache 但不假设旧 KV 仍有效。
6. **`RUNNING` 里每个请求每轮必执行** -> PP/async 节拍、DP 暂缓、encoder 约束或已够 `max_tokens` 均可使其得 0 token 并 `continue`。
7. **`scheduler_reserve_full_isl=True` 等于一次性分配全部 prompt block** -> 它只是准入容量检查，实际仍按当前工作申请 block。
8. **`schedule()` 提前加 `num_computed_tokens` 是写反了** -> 这是多 batch 在途必需的乐观记账，由 `update_from_output()` 结算与回滚。

## 4.28 本章小结

V1 Scheduler 的核心不是区分 prefill/decode，而是让每个请求的 `num_computed_tokens` 在五类资源约束交集下不断追上动态目标。完整闭环压缩为：

```text
初始化预算（PAUSED_ALL / PPMicrobatchCap）
-> 遍历 RUNNING（KV 不足则抢占重试）
-> 无抢占且未全暂停时扫描 kv_holding_waiting -> waiting / async_kv_waiting
-> 构造 SchedulerOutput（新请求全量 + 老请求增量 + 维护/扩展元数据）
-> _update_after_schedule() 乐观推进进度、记录 in-flight 与 placeholders
-> Model Runner 执行
-> update_from_output() 推进 fence、减账、回滚 rejected/stop、写缓存、释放资源
```

下一章推开 `KVCacheManager.allocate_slots()` 背后的门，深入物理 block pool、链式前缀哈希、引用计数与 CoW。

## 4.29 自检问题

遮住 4.31 答案，先答前 4 题（第一遍核心），再答后 4 题（进阶机制）：

1. 为什么 padding 解决不了 static batching 的空槽与队首阻塞问题？`RUNNING` 列表里的请求又为何可能不在本轮 `SchedulerOutput` 中？
2. 用 `num_tokens`、`num_tokens_with_spec`、`num_computed_tokens` 和 `num_output_placeholders` 解释普通 prefill 采样出首 token 后为何下一轮差额为 1。
3. `max_num_scheduled_tokens` 与 `max_num_batched_tokens` 有何区别？`draft_slots` 扣哪本账？为何 waiting KV 分配失败直接 `break` 而本轮一旦抢占又跳过 waiting？
4. 对比 FCFS 与 Priority 在 waiting 出队、抢占 victim 与“自我抢占”时的差异，并解释 `_preempt_request()` 为何归零 `num_computed_tokens` 却不会丢已生成文本。
5. 为什么 `schedule()` 要在 GPU 返回前就乐观推进 `num_computed_tokens`？在 speculative decoding + stop 裁剪下，`update_from_output()` 如何两步修回账目？
6. 多在途 batch 下，刚 abort 的请求立刻释放 KV block 会引发什么数据竞争？`sched_step_seq` 与 `processed_step_seq` 如何防护？
7. 为什么要拆分 `kv_holding_waiting`、`waiting`、`async_kv_waiting` 三条等待队列？`PAUSED_NEW` 下哪些请求继续排空？
8. 对比 `prefill_schedule_interval` 与 `enable_prefill_hold`（`PrefillHold`）以及 PP 下的 `PPMicrobatchCap`：它们各自解决什么调度痛点？

## 4.30 源码追踪题

在当前 revision 源码中亲手走通下面 6 条路径，把概念落回代码：

1. 在 `vllm/v1/core/sched/scheduler.py` 的 `Scheduler.__init__()` 与 `schedule()` 中，定位 `max_num_active_reqs` / `max_num_scheduled_tokens` 回退、running 差额公式以及 `num_new_tokens == 0` 处 `continue` 的注释。
2. 追踪 FCFS 与 Priority 选中 victim 后的分支，核对 PRIORITY 下已调度 victim 如何恢复 `token_budget`、`input_budget` 与 `encoder_compute_budget`，以及自我抢占何时 `continue`。
3. 追踪三条等待队列的 `_enqueue_waiting_request()`、`_next_waiting_queue()` 与 `loads_only` 满槽预拉取分支。
4. 对比 `Scheduler._update_after_schedule()` 与 `AsyncScheduler._update_after_schedule()`，核对后者新增的 placeholder 与 PP 节拍字段。
5. 在 `Scheduler.update_from_output()` 与 `_update_request_with_output()` 中，逐行验证 speculative rejection 回滚与 stop 裁剪的减法公式。
6. 打开 `vllm/v1/core/sched/dp_prefill_hold.py` 和 `vllm/v1/core/sched/pp_utils.py`，核对 `PrefillHold` 与 `PPMicrobatchCap` 挂接到 `Scheduler.schedule()` 的入口。

## 4.31 参考答案

<details>
<summary>1. Padding 的局限与 RUNNING 不等于 scheduled</summary>

Padding 只补齐张量形状，无法解除批次绑定最长请求的生命周期；Continuous batching 逐 step 重选成员并立刻释放完成请求。`RUNNING` 请求也可能因异步已够 `max_tokens`、PP 节拍、DP prefill 暂缓、encoder 约束、Mamba 对齐或 MTP lookahead 得 0 token，源码 `continue` 跳过它。
</details>

<details>
<summary>2. 四个 token 计数与 prefill 后差 1</summary>

`num_tokens` 是 prompt 加已接受输出，`num_tokens_with_spec` 再加 draft，`num_computed_tokens` 是已记账位置，`num_output_placeholders` 是异步预留输出位。prefill 算完 prompt 后 `computed == num_prompt_tokens`，采样追加首个输出使 `num_tokens` 加 1，该新 token 尚未建 KV，故下轮差额为 1。
</details>

<details>
<summary>3. 两本预算、draft_slots 与保护 running</summary>

`max_num_scheduled_tokens` 约束发出的确认 token（扣 `num_new_tokens`），`max_num_batched_tokens` 约束输入容量（扣 `num_new_tokens + draft_slots`），故 `draft_slots` 只耗 `input_budget`。waiting 失败不抢占、抢占后跳过 waiting 都是为了保护已有 running 工作、防止刚驱逐又准入造成抖动。
</details>

<details>
<summary>4. FCFS vs Priority 与归零 computed</summary>

Waiting 上 FCFS 用 `deque` 先进先出（被抢占插队首），Priority 用最小堆按 `(priority, arrival_time, request_id)` 小数字优先；victim 上 FCFS 弹 `running[-1]`，Priority 选 `(priority, arrival_time)` 最大者；自我抢占时 FCFS `break` 而 Priority `continue` 让后续高优请求尝试利用刚释放的 block。归零 `num_computed_tokens` 是因释放后的 KV block 可能被覆写，已生成的 `_output_token_ids` 完好保留，恢复时可重命中 prefix cache 并重算缺失 KV。
</details>

<details>
<summary>5. 乐观推进与两步回滚</summary>

多 batch 在途（PP/async）必须在旧步完成前规划下一步，故需先乐观推进 `num_computed_tokens` 与 `num_in_flight_tokens`。返回后第一步把被拒 draft 数 $N_{\mathrm{spec}}-(k-1)$ 同时从 `num_computed_tokens` 和 `num_output_placeholders` 退回；第二步在 `_update_request_with_output()` 中，无论是否触发 stop 都始终从 `num_output_placeholders` 全额扣减返回的 $k$，仅当第 $j$ 个触发 stop 时才额外把裁掉的 $k-j$ 个从 `num_computed_tokens` 退回。
</details>

<details>
<summary>6. Deferred block free 防数据竞争</summary>

旧 GPU step 可能仍在写刚被 abort 请求的 block，立刻回池会让新请求或非保序异步 KV load 并发覆写。通过 `sched_step_seq` 记下最后调度序号，直到 `update_from_output()` 推进 `processed_step_seq >= fence` 才真正回池（HiSparse 异步加载也遵守同一 fence）。
</details>

<details>
<summary>7. 三条等待队列与 PAUSED_NEW</summary>

`kv_holding_waiting` 存已占 KV 块的请求确保最先排空不被冷请求堵死；`async_kv_waiting` 在配置限流时把可异步拉取请求与普通 `waiting` 隔离，既不拖慢本地请求又可在满槽时走 `loads_only` 预拉取。`PAUSED_NEW` 下 `running` 与 `kv_holding_waiting` 继续排空，普通 `waiting`/`async_kv_waiting` 暂停接纳，闲置流式会话从 drain 计数中扣除。
</details>

<details>
<summary>8. 固定节拍、PrefillHold 与 PPMicrobatchCap</summary>

`prefill_schedule_interval` 按固定步长取模放行 prefill；`PrefillHold` 面向 MoE DP+EP 锁步场景，借助 DP all-reduce 在线拟合混合步开销并用 Ski-Rental 动态权衡 TTFT 与跨 rank 浪费；`PPMicrobatchCap` 面向 PP > 1，按未缓存 prefill 积压除以 `pp_size` 封顶单步预算，把轻负载 prefill 拆开填满流水线各级。
</details>

## 4.32 源码与资料索引

按职责整理本章全部上游源码、测试与随书材料，复核结论时优先按文件路径和符号名定位：

- `vllm/v1/core/sched/scheduler.py`：`Scheduler`、`schedule`、`_preempt_request`、`_update_after_schedule`、`update_from_output`、`_update_request_with_output`、`_drafts_unused`、`_plan_encoder_inputs`、`_try_schedule_encoder_inputs`、`_free_encoder_inputs`、`_get_encoder_input_updates`、`_drain_deferred_frees`、`_drain_deferred_loads`、`get_num_unfinished_requests`、`should_schedule`、`has_requests`、`kv_holding_waiting`、`async_kv_waiting`
- `vllm/v1/core/sched/async_scheduler.py`：`AsyncScheduler`、`_update_after_schedule`
- `vllm/v1/core/sched/dp_prefill_hold.py`：`PrefillHold`、`PrefillHoldPolicy`、`_RankRow`
- `vllm/v1/core/sched/pp_utils.py`：`PPMicrobatchCap`
- `vllm/v1/core/sched/prefill_utils.py`：`WaitingPrefillEstimator`
- `vllm/v1/core/sched/interface.py`：`PauseState`、`SchedulerInterface`、`has_request`、`should_schedule`、`collect_dp_state`、`update_dp_state`
- `vllm/v1/core/sched/output.py`：`NewRequestData`、`CachedRequestData`、`IterationDetails`、`SchedulerOutput`
- `vllm/v1/core/sched/request_queue.py`：`SchedulingPolicy`、`RequestQueue`、`FCFSRequestQueue`、`PriorityRequestQueue`、`TalliedRequestQueue`
- `vllm/v1/core/sched/utils.py`：`check_stop`
- `vllm/v1/request.py`：`Request`、`RequestStatus`、`num_tokens`、`num_tokens_with_spec`、`__lt__`、`num_output_placeholder_steps`
- `vllm/config/scheduler.py`：`SchedulerConfig`
- `vllm/v1/core/kv_cache_manager.py`：`KVCacheManager`、`allocate_slots`、`get_computed_blocks`、`cache_blocks`
- `vllm/v1/core/encoder_cache_manager.py`：`EncoderCacheManager`、`try_rollback_allocations`、`plan_evictions`、`restore_unused_evictions`
- `vllm/v1/engine/core.py`：`EngineCore.step`、`_should_throttle_prefills`、`DPEngineCoreProc._should_throttle_prefills`
- `vllm/v1/engine/output_processor.py`：`OutputProcessor.process_outputs`
- `tests/v1/core/test_scheduler.py`：partial prefill、顺序、抢占、priority、cache-aware admission、encoder、skip_drafts 与 pause 测试
- `tests/v1/core/test_async_scheduler.py`：`PPMicrobatchCap`、`should_schedule` 与异步调度测试
- `tests/v1/core/test_dp_prefill_hold.py`：`PrefillHold` 与 `PrefillHoldPolicy` 测试
- `tests/v1/core/test_deferred_block_free.py`：多在途 batch 的 block free fence 与异步加载推迟测试
- `tests/v1/streaming_input/test_scheduler_streaming.py`：streaming 会话的 stop / 抢占 / 回退测试
- `tests/v1/engine/test_engine_core.py` 与 `tests/v1/distributed/test_async_llm_dp.py`：prefill 节拍测试
- [本项目第 4 章教学模型](../../examples/ch04_continuous_batching.py)
- [本项目第 4 章测试](../../tests/test_ch04_continuous_batching.py)
- [第 4 章实验记录](../../experiments/ch04-continuous-batching.md)

## 完成状态

以下清单区分正文完成、静态源码核对与真实 GPU 运行验证，未执行的动态实验不标记为已验证。

- [x] 解释 static 与 continuous batching 的根本差异。
- [x] 覆盖 Request 状态、计数（含 `num_output_placeholder_steps`）和统一 token 差额模型。
- [x] 区分 scheduled / input / sequence / model / KV / encoder 约束。
- [x] 逐段解释 running-first 与三条 waiting 队列的准入逻辑。
- [x] 用上游测试推导 chunked prefill 的精确例子。
- [x] 覆盖 FCFS、priority、preemption 与 recompute。
- [x] 解释 prefix / 远端 KV、多模态 encoder 规划与释放、以及 `SchedulerOutput` 合同。
- [x] 解释乐观推进、stale output、speculative rejection 回滚、fence、暂停、`PrefillHold` 与 `PPMicrobatchCap`。
- [x] 提供标准库教学模型、9 个单元测试和实验方案。
- [ ] 在真实 NVIDIA GPU 上采集 continuous batch、KV usage 和 preemption trace。
- [ ] 在真实在线服务上比较 TTFT、TPOT 与 throughput。

本章正文已完整更新至基线 `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`（`content_complete=true`）。当前环境未执行真实 GPU 动态验证，因此保持 `runtime_verified=false`、`status: draft`。
