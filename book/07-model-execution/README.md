---
title: "第07章 Executor、Worker 与 Model Runner"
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
scope: "SchedulerOutput 到 Worker 广播、GPU 输入准备、模型 forward、sampling、异步输出与 ModelRunnerOutput 的完整执行栈"
prerequisites:
  - 第03章
  - 第04章
  - 第05章
  - 第06章
---

# 第07章 Executor、Worker 与 Model Runner

> Scheduler 已经决定本 step 计算哪些 token。谁把这个决定广播到 GPU，谁维护请求状态，
> 谁真正调用模型，谁又把 logits 变成下一个 token？

## 本章定位

第 04 章得到 `SchedulerOutput`，第 05 章为请求分配 KV blocks，第 06 章解释 block table 与
attention backend。本章把这些局部机制装回一次完整的模型执行：

```mermaid
flowchart TD
    S["SchedulerOutput"] --> E["Executor"]
    E --> W["Worker per rank"]
    W --> R["Model Runner"]
    R --> I["prepare GPU inputs"]
    I --> M["model forward"]
    M --> L["logits"]
    L --> P["Sampler"]
    P --> O["ModelRunnerOutput"]
    O --> S2["Scheduler update"]
```

> **读图方法：** 先从上向下把方框看成对象或阶段，把箭头看成控制权与数据的交接。第一遍顺着主干走完一个 step，建立五层分工的全景；第二遍再逐节对照每条箭头背后的进程、设备与状态边界。

这一段调用链看起来只是“跑模型”，实际上同时跨越五类边界：编排、进程、设备、并行和状态。
本章绑定源码 revision `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`（vLLM `main`，提交日期 2026-12-25，静态核对源码与测试），继续使用以下标签：

- **源码事实**：当前 revision 可直接定位的行为。
- **设计意图**：源码注释或同 revision 设计文档表达的目标。
- **设计含义**：由多处源码共同推出的解释。
- **教学模型**：随书纯 Python 程序，只验证契约，不模拟 CUDA 性能。

## 阅读目标

读完本章后，你应该能够：

1. 区分 Executor、Worker、Model Runner、Model、Attention backend 与 Sampler 的职责边界。
2. 追踪 `SchedulerOutput` 怎样广播到所有 rank，并解释为什么通常只取一个 rank 的回复。
3. 说明 `rank`、`local_rank`、`rpc_rank` 与 driver worker 的差异。
4. 解释 Worker 启动时设备绑定、分布式初始化、随机种子、cuBLAS 预初始化、显存快照和 Runner 构造的先后顺序。
5. 从 Hugging Face `architectures` 追到 `ModelRegistry`、model loader 和 `load_weights()`。
6. 写出可用于 KV Cache 的显存预算公式，并指出每项的来源与边界条件。
7. 将 request-local token 切片还原成 flat `input_ids`、`positions` 与 ragged boundaries。
8. 追踪模型 forward、PP intermediate tensors、logits 变换与 sampling 流水线。
9. 理解 `execute_model()` 与 `sample_tokens()` 为什么通过 `ExecuteModelState` 分成两步。
10. 分清配置校验（`VllmConfig`）与运行期检查（Worker Triton 校验）的先后边界。

## 如何阅读本章

可以把执行栈类比为一条工厂生产线：Executor 像调度室，决定把工单发给哪些工作站；Worker 像工作站主管，管好自己那台 GPU 和通信环境；Model Runner 像装配工，把调度增量装配成整齐的 GPU tensor；Model 是核心机床，做矩阵乘与注意力计算；Sampler 是质检出货台，从打分里选出最终 token。这个类比的边界在于：Python 对象都住在 CPU 进程里，真正跑在 GPU 上的是被异步提交出去的算子和显存读写。

阅读本章时，给每个对象贴三个标签：**运行在哪个进程、拥有哪块设备、输入输出是什么**。只要这三个问题答得清楚，就不会把 Executor 的分布式编排、Worker 的设备生命周期和 Runner 的 batch 构造混为一谈。

**先分清几个高频词：** H2D 是 CPU 主机内存到 GPU 显存的拷贝，D2H 是反向拷贝；`rank` 是分布式通信组里的进程编号，`shard` 是它持有的权重或数据分片；persistent row 是给活跃请求长期保留的状态槽位，而本轮 batch row 会随调度排序变化，二者靠索引表 `idx_mapping` 连接。

**第一遍走法：** 读 7.1–7.3、7.6–7.9、7.11–7.14、7.16–7.18 和 7.23，先走通单卡文本生成的完整 step；多卡通信、PP 传输、看门狗和投机解码案例留到第二遍细读。**停下来追一个小问题：** 请求 B 存在持久状态行 3，本轮排在 batch 第 0 位，模型该读哪一行？答案是通过 `idx_mapping[0] = 3` 去 gather 第 3 行，绝不能把状态行 0 当作 B。

## 7.1 五层执行栈：先把名字放对位置

> **本节先看：** 本节回答“执行栈的五个组件各自管什么”。先建立每层的职责边界，再看后面的源码细节。

### 7.1.1 Executor：编排 Worker

`Executor` 决定 Worker 在哪里运行、如何启动、如何接收控制消息、如何汇总返回值。它不实现 Transformer 层，也不直接做矩阵乘法。

[源码] `vllm/v1/executor/abstract.py` - `Executor`

### 7.1.2 Worker：拥有一个设备执行环境

`WorkerBase` 定义硬件无关的执行接口。GPU `Worker` 负责设备映射、分布式通信初始化、构造 Runner、加载权重、显存 profiling、初始化 KV Cache、编译/warmup/CUDA Graph 捕获，以及把每个 step 交给 Runner。

[源码] `vllm/v1/worker/worker_base.py` - `WorkerBase`

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker`

### 7.1.3 Model Runner：把调度语义翻译为模型输入

`GPUModelRunner` 持有模型与执行期状态，把“请求 A 本轮算 3 个 token、请求 B 算 1 个 token”这类调度语义翻译成 GPU 可直接计算的张量：

```text
input_ids, positions, query_start_loc, seq_lens,
block_tables, slot_mappings, attention metadata, sampling state ...
```

### 7.1.4 Model 与 Sampler

模型类组织 embedding、Transformer layers、norm、LM head 与 logits 计算；`Sampler` 执行约束、惩罚、温度缩放、过滤、随机采样与 logprobs 统计。Scheduler 决定**算哪些位置**，Sampler 决定**这些位置产出什么 token**。

```mermaid
flowchart TB
    EC["EngineCore / Scheduler\nwhat to compute"] --> EX["Executor\nwhere to run"]
    EX --> WK["Worker\ndevice and process"]
    WK --> MR["Model Runner\nmake tensors and own state"]
    MR --> MO["Model\ncompute hidden states and logits"]
    MR --> SA["Sampler\nchoose token IDs"]
    MO --> SA
```

> **读图方法：** 从上向下看五层职责递进：每一层都把上层的抽象决定翻译成更贴近硬件的输入。`Model` 与 `Sampler` 并列受 `Model Runner` 驱动，且模型产出的 hidden states/logits 经 Runner 送进 `Sampler`。

**设计含义：** 排查问题先按层切分：有 rank 没收到 step 是 Executor/RPC 问题；卡号选错是 Worker 问题；position 或 block table 错是 Runner 问题；层数值错是 Model/attention backend 问题；token 分布不对才进入 Sampler。

### 执行栈所有权与职责矩阵

下面以 GPU 文本生成路径为例，对照五个组件所在进程、持有状态与输入输出。注意：Model 和 Sampler 的 Python 对象住在 Worker 进程的 CPU 内存中，只是它们管理的张量和计算提交给 GPU。

| 组件 | 对象所在进程 | 主要持有状态 | 输入与输出 | 核心职责 |
|---|---|---|---|---|
| Executor | EngineCore 所在进程 | Worker 句柄、消息队列与聚合器 | `SchedulerOutput` → `Future`、`None` 或 `ModelRunnerOutput` | 广播 step 指令并汇总回复 |
| Worker | 由 executor 决定（`uni` 与 core 同进程） | 设备环境、PP 传输器、Runner | 执行指令 → 阶段结果或同步/异步输出 | 设备生命周期、权重加载与执行入口 |
| Model Runner | Worker 所在进程 | 模型、采样器、持久请求状态、输入缓冲区 | `SchedulerOutput` → `IntermediateTensors`、`ExecuteModelState` 或输出 | 维护状态、准备输入、调用模型并组织采样 |
| Model | Worker 所在进程（计算在 GPU） | 参数权重与网络层对象 | 模型输入 + forward context → hidden states / logits | 执行神经网络前向计算 |
| Sampler | Worker 所在进程（计算在 GPU） | 每请求采样参数与惩罚统计 | 未归一化 logits → token IDs 与可选 logprobs | 施加惩罚、温度、过滤并抽样 |

提示：logits 是模型输出的原始分数，不是概率分布；单卡部署也不必然使用 `UniProcExecutor`，进程归属由配置决定。

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker.init_device`

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.execute_model`、`GPUModelRunner.sample_tokens`

[源码] `vllm/v1/worker/gpu/sample/sampler.py` - `Sampler.__call__`

## 7.2 统一的 GPU Model Runner 与其他 Runner 类型

刚接触 vLLM 的读者常在旧资料里看到“V1 Engine”“MRV1”“MRV2”几个简称。先理清现状：**vLLM V1 Engine** 是引擎架构代际（对应 `vllm/v1/engine/`、`vllm/v1/core/`），而 GPU 侧目前只有**一套**统一的主力 Runner，即 `vllm/v1/worker/gpu/model_runner.py` 中的 `GPUModelRunner`（设计文档里仍沿用 MRV2 来指代它的模块化架构）。不同任务或硬件场景对应的 Runner 如下：

| 场景 | Runner 类 | 当前源码位置 |
|---|---|---|
| 标准 GPU 推理（生成 / pooling 等） | `GPUModelRunner` | `vllm/v1/worker/gpu/model_runner.py` |
| 多模态 encoder-only 实例 | `MMEncoderModelRunner` | `vllm/v1/worker/mm_encoder_model_runner.py` |
| CPU Worker（支持 Triton 时） | `CPUModelRunner`（继承 `GPUModelRunner`） | `vllm/v1/worker/cpu/model_runner.py` |
| CPU Worker（非 x86 平台无 Triton 时） | `StandaloneCPUModelRunner` | `vllm/v1/worker/cpu/standalone_model_runner.py` |

```mermaid
flowchart TD
    V1["vLLM V1 Engine"] --> C["EngineCore + Scheduler"]
    V1 --> W["GPU Worker"]
    W --> M{"is_mm_encoder_only?"}
    M -->|no| R2["GPUModelRunner"]
    M -->|yes| E["MMEncoderModelRunner"]
```

> **读图方法：** 先看顶层引擎，再看 GPU Worker 下的唯一分叉：这里区分的是“普通模型执行”还是“仅运行多模态 encoder”，并非在两代 GPU Runner 之间切换。每次 Worker 实例只会构造其中一个 Runner。

GPU Worker 在 `_make_model_runner` 中直接依据 `vllm_config.is_mm_encoder_only` 选择 `MMEncoderModelRunner` 或 `GPUModelRunner`；CPU Worker 则在 `CPUWorker.init_device()`（`vllm/v1/worker/cpu_worker.py`）中依据 `CpuPlatform.uses_standalone_cpu_model_runner()` 决定是否使用 `StandaloneCPUModelRunner`——该方法仅在**非 x86 CPU 平台且缺少 Triton 时**返回真，具备 Triton 的 CPU 平台使用 `CPUModelRunner`，而 **x86 CPU 平台无 Triton 时**不会回落到 `StandaloneCPUModelRunner`，而是在构造阶段由 `Worker._validate_triton()` 直接报错失败。如果想了解当前 `GPUModelRunner` 的架构动机（如持久请求槽位、异步优先、模块化 Triton 采样器），可参考官方设计文档 `docs/design/model_runner_v2.md`。

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker._make_model_runner`、`Worker._validate_triton`

[源码] `vllm/v1/worker/cpu_worker.py` - `CPUWorker.init_device`；`vllm/platforms/cpu.py` - `CpuPlatform.uses_standalone_cpu_model_runner`

[设计] `docs/design/model_runner_v2.md` - “Introduction”

## 7.3 Executor 如何选择

`Executor.get_class()` 根据 `parallel_config.distributed_executor_backend` 选择具体编排器，将“怎么跑多进程/多机”与 `EngineCore` 解耦：

| backend | 实现类 | 典型边界 |
|---|---|---|
| `uni` | `UniProcExecutor` | Worker 与 Executor 同进程，无跨进程队列 |
| `mp` | `MultiprocExecutor` | 单机或多机 multiprocessing Worker，走共享内存/消息队列 |
| `ray` | `RayExecutorV2` | 基于 Ray actor 的分布式编排（拓扑细节见第 09 章） |
| `external_launcher` | `ExecutorWithExternalLauncher` | 配合 `torchrun` 等外部启动器 |
| Python 类或限定名 | 自定义 `Executor` 子类 | 外部扩展 |

[源码] `vllm/v1/executor/abstract.py` - `Executor.get_class`

```mermaid
flowchart TD
    B["distributed_executor_backend"] --> UNI{"value?"}
    UNI -->|uni| U["UniProcExecutor"]
    UNI -->|mp| M["MultiprocExecutor"]
    UNI -->|ray| R2["RayExecutorV2"]
    UNI -->|external_launcher| X["ExecutorWithExternalLauncher"]
    UNI -->|qualified name| O["resolve and validate subclass"]
```

> **读图方法：** 从顶部的配置项出发，看五条互斥分支。选定实现后，上层 `EngineCore` 对显存探测、KV 初始化、warmup、`execute_model()` 与 `sample_tokens()` 都只调用统一基类接口。

基类 `Executor.__init__` 先保存各项配置引用，再调用子类 `_init_executor()` 完成实际 Worker 拉起与模型加载。

### 7.3.1 UniProc 并不等于没有 Worker

`UniProcExecutor` 依然会创建 `WorkerWrapperBase` 和真实的 GPU Worker，只是省去了跨进程消息队列，直接在当前进程通过 `run_method` 调用 Worker 方法：

```mermaid
sequenceDiagram
    participant E as UniProcExecutor
    participant WW as WorkerWrapperBase
    participant W as GPU Worker
    E->>WW: init_worker(kwargs)
    WW->>W: construct selected worker class
    E->>W: init_device()
    E->>W: load_model()
    E->>W: execute_model(step)
```

> **读图方法：** 从左到右看三个同进程对象，从上到下追初始化与执行顺序。虽然不跨进程，但 `WorkerWrapperBase` 的插件加载与设备初始化步骤一步都没有跳过。

若 Worker 返回 `AsyncModelRunnerOutput`，同步调用会直接执行 `get_output()` 等待结果；`non_block=True` 时则包装成 `AsyncOutputFuture` 延迟完成。

[源码] `vllm/v1/executor/uniproc_executor.py` - `UniProcExecutor._init_executor`、`UniProcExecutor.collective_rpc`、`AsyncOutputFuture`

### 7.3.2 External launcher 的特殊假设

`ExecutorWithExternalLauncher` 继承自 `UniProcExecutor`，面向 `torchrun` 等外部启动器做离线张量并行推理。与 `mp` 由一个 Executor 统管所有 Worker 不同，这里每个外部拉起的进程都各自拥有一套 Engine、Executor 和**一个** Worker，并通过 `env://` 从环境变量读取 `RANK`、`LOCAL_RANK`、`MASTER_ADDR` 与 `MASTER_PORT`。

```mermaid
flowchart TB
    L["External launcher (torchrun)\nsets RANK / LOCAL_RANK / MASTER_ADDR / MASTER_PORT"] --> P0["Process rank 0\nEngine + ExecutorWithExternalLauncher + 1 Worker"]
    L --> P1["Process rank 1\nEngine + ExecutorWithExternalLauncher + 1 Worker"]
    P0 -. "No scheduler state sync\nrelies on deterministic scheduling" .- P1
    P0 --- G["torch.distributed (env://)\nTP collectives and MIN available memory"]
    P1 --- G
```

> **读图方法：** 上半部分表示每个进程只管 1 个 Worker；底部的实线表示真实的 `torch.distributed` 通信（包括 TP 集合通信，以及 `determine_available_memory` 对各 rank 可用显存做 `MIN` all-reduce）；中间的虚线是关键反面约束：各 Engine 之间并不同步调度状态。

因为各进程靠确定性调度处理相同的 prompt 序列，`_init_executor` 会显式断言 `VLLM_ENABLE_V1_MULTIPROCESSING` 已关闭。关闭时 `ExecutorWithExternalLauncher.shutdown()` 在 `super().shutdown()` 后调用 `destroy_model_parallel()` 主动释放 TP/PP/DP/EP 通信组，而保留可能由外部启动器管理的 world group 与默认 process group。同时注意能力边界：external launcher 支持纯 TP，但不支持与 `PP > 1` 组合，配置校验阶段会直接报错拒绝（见 7.22）。

[源码] `vllm/v1/executor/uniproc_executor.py` - `ExecutorWithExternalLauncher._init_executor`、`_distributed_args`、`determine_available_memory`、`shutdown`

[测试] `tests/distributed/test_torchrun_example.py` - external launcher offline inference

## 7.4 MultiprocExecutor：广播命令，只收需要的回复

`Executor.collective_rpc()` 专门用于控制面 RPC（大量张量数据应走 NCCL/NVLink 等独立数据面）。`MultiprocExecutor` 通过共享内存广播队列 `rpc_broadcast_mq` 把方法名（或序列化后的可调用对象）、参数、调用编号 `call_id` 和目标回复 rank 一并广播给所有 Worker。

[源码] `vllm/v1/executor/multiproc_executor.py` - `MultiprocExecutor.collective_rpc`

```mermaid
sequenceDiagram
    participant C as EngineCore
    participant E as MultiprocExecutor
    participant Q as broadcast MQ
    participant W0 as Worker rank 0
    participant W1 as Worker rank 1
    participant R as response MQ
    C->>E: execute_model(SchedulerOutput)
    E->>Q: enqueue(call_id, method, args, output_rank)
    Q-->>W0: same RPC request
    Q-->>W1: same RPC request
    W0->>W0: execute local shard
    W1->>W1: execute local shard
    W0-->>R: reply only if selected
    R-->>E: selected result
```

> **读图方法：** 从左到右区分 EngineCore、Executor、广播队列、各 Worker 进程与回复队列。重点看底部两条箭头：所有 Worker 都执行了本地分片，但默认只有被选中的 `output_rank` 把结果放回 `response MQ`。

### 7.4.1 所有 rank 都执行，通常只返回一个 rank

在 TP/PP 中，所有参与计算的 rank 都必须同时执行本步前向和集合通信，否则 collective 会永久卡死；但 Scheduler 并不需要 N 份重复的生成 token。因此 `execute_model()` 与 `sample_tokens()` 向全部 Worker 广播同一个 step，同时把 `unique_reply_rank` 设为 `self.output_rank`。

```mermaid
flowchart LR
    STEP["one logical step"] --> W0["rank 0 work"]
    STEP --> W1["rank 1 work"]
    STEP --> W2["rank 2 work"]
    W0 --> C0["collectives"]
    W1 --> C0
    W2 --> C0
    W0 -. "reply if selected" .-> OUT["one scheduler-visible output"]
```

> **读图方法：** 从左向右看，先确认三个 rank 都汇入了 `collectives`（计算全员参与），再看底部虚线（回复按需回传）。“只收一个 rank 回复”绝不等于“只有一个 rank 在算”。

这里有一个重要例外：当启用了 KV 或 encoder connector 输出聚合器（`kv_output_aggregator` / `ec_output_aggregator`）时，`collective_rpc` 会把发往 Worker 的 `output_rank` 设为 `None`，让每个 rank 都回传各自的 connector 元数据，再由聚合器合并到目标输出上返回给 Scheduler。

[源码] `vllm/v1/executor/multiproc_executor.py` - `MultiprocExecutor.execute_model`、`MultiprocExecutor.sample_tokens`、`MultiprocExecutor.collective_rpc`

### 7.4.2 WorkerProc 的 busy loop 与错误路径

每个 `WorkerProc` 启动后依次构造 `WorkerWrapperBase`、初始化设备与模型、通过 `ready_pipe` 上报 `READY`，随后进入 `worker_busy_loop` 持续出队并执行 RPC（空闲等待期间若存在在途异步 KV 传输，还会按 `next_kv_transfer_poll_time()` 轮询 `poll_kv_transfers()`）。如果某个 RPC 抛出异常，`_execute_worker_rpc` 会捕获它并通过 `enqueue_output` 转成失败状态回报给 Executor；同时 Executor 侧的后台监控线程 `MultiprocWorkerMonitor` 会监听子进程退出，一旦有 Worker 意外死亡，立即关闭 Executor 并触发 `failure_callback`。

[源码] `vllm/v1/executor/multiproc_executor.py` - `WorkerProc.worker_main`、`WorkerProc.worker_busy_loop`、`WorkerProc._execute_worker_rpc`

```mermaid
stateDiagram-v2
    [*] --> ConstructWorker
    ConstructWorker --> InitDevice
    InitDevice --> LoadModel
    LoadModel --> ReadyHandshake
    ReadyHandshake --> Dequeue
    Dequeue --> ExecuteRPC
    ExecuteRPC --> EnqueueReply: selected rank
    ExecuteRPC --> Dequeue: no reply needed
    EnqueueReply --> Dequeue
    Dequeue --> Shutdown: queue closes or signal
```

> **读图方法：** 从初始节点向下走完启动四步后，进程进入 `Dequeue → ExecuteRPC` 主循环。只有需要回复的 rank 才走 `EnqueueReply`，其余 rank 执行完直接回到 `Dequeue`。

[测试] `tests/distributed/test_multiproc_executor.py` - `test_multiproc_executor_collective_rpc`

### 7.4.3 并发启动、看门狗与带 KV 输出的失败回复

> **进阶边界：第一遍可略过**。本小节讨论多进程启动加速、卡死诊断与 P/D（Prefill/Decode）分离容错三个运维边界，第一次读通单卡执行栈时可直接跳到 7.5。

除了稳态主循环外，多进程执行器还在启动加速、卡死诊断与容错回收三个边界做了专门设计：

1. **非 fork 模式下的并发启动与 NUMA 绑定。** `MultiprocExecutor._init_executor` 先调用 `numa_utils.resolve_numa_bind(self.parallel_config)` 解析自动绑定策略，再由 `_can_start_workers_concurrently(inherited_fds)` 判断能否并发拉起本机 Worker：只有非 `fork` 模式（`inherited_fds is None`，即 `spawn`/`forkserver`）、本机 `local_world_size > 1`、非 CPU 平台且未开启 `numa_bind` 时才用 `ThreadPoolExecutor` 并发启动，以重叠较慢的进程导入开销；否则退回串行启动（避免 `fork` 继承 fd 泄漏或 CPU OpenMP / `numactl` 改写进程全局环境导致竞态）。实际启动子进程时，`WorkerProc.make_worker_process` 会在 `numa_utils.configure_subprocess` 上下文中执行 `proc.start()`。并发路径同样按 rank 顺序记录句柄，并在全部进程启动后再统一等待 `READY`。
2. **可选的线程栈看门狗（Watchdog）。** `WatchdogConfig` 提供 `timeout`（默认 300 秒）、`check_interval`（默认 10 秒）和 `dump_dir`（默认空，为空即关闭）。开启后，`EngineCoreProc`（`engine_{dp_rank}`）与每个 `WorkerProc`（`worker_{rank}`）都会启动 `ThreadedWatchDog` 后台线程：每次处理 RPC 前后调用 `feed()`，阻塞等队列时包在 `disable()` 中；若超时未喂食，或子进程遇到父进程退出（death pipe 关闭）/`SIGTERM`，看门狗会把所有线程栈追加写入 `VLLM_STACK_DUMP_for_<name>_<pid>.log`，仅留诊断日志而不主动杀进程。
3. **带 KV connector 输出的失败回复。** 在开启容错（`enable_fault_tolerance=True`）的 P/D（Prefill/Decode，预填充与解码）分离场景下，某一步失败时不能直接丢弃已经完成的 KV 传输通知，否则会造成 KV block 泄漏。为此 `WorkerProc.ResponseStatus` 除 `SUCCESS` 和 `FAILURE` 外还提供 `FAILURE_WITH_KV_OUTPUT`：若 `AsyncModelRunnerOutput.get_output()` 抛错但 `get_kv_connector_output()` 非空，`enqueue_output` 会将 `KVConnectorOutput` 包装为 `ExceptionWithKVConnectorOutput` 并以该状态发回。Executor 侧 `get_response` 收到后，若开启了容错且 Executor 尚未标记失败，会先将各 rank 的 KV 输出交给 `kv_output_aggregator.ft_defer_kv_connector_outputs` 暂存，再统一抛出 `RuntimeError`。

```mermaid
flowchart TD
    START["MultiprocExecutor._init_executor"] --> CAN{"non-fork and local_world_size > 1\nand non-CPU and no numa_bind?"}
    CAN -->|yes| PAR["start local WorkerProc in ThreadPoolExecutor"]
    CAN -->|no| SEQ["start local WorkerProc sequentially"]
    PAR --> READY["wait for READY from all workers"]
    SEQ --> READY
    READY --> LOOP["worker_busy_loop"]
    LOOP --> FEED["feed watchdog around RPC (if dump_dir set)"]
    FEED --> RPC["execute RPC"]
    RPC --> ERR{"get_output failed with non-empty KV output?"}
    ERR -->|no| REPLY["SUCCESS or FAILURE reply"]
    ERR -->|yes| KVF["FAILURE_WITH_KV_OUTPUT reply"]
    KVF --> FT{"fault tolerance on and not is_failed?"}
    FT -->|no| RAISE["raise RuntimeError"]
    FT -->|yes| DEFER["ft_defer_kv_connector_outputs then raise"]
```

> **读图方法：** 上半段看启动分支：满足四个安全条件就并发启动，否则串行，两条路都在 `READY` 汇合；下半段看运行期主循环与异常路径：每次处理 RPC 前后喂食看门狗（若开启），仅在失败同时携带非空 KV 输出且开启容错时，才先暂存 KV 传输结果再抛错。

[源码] `vllm/v1/executor/multiproc_executor.py` - `MultiprocExecutor._can_start_workers_concurrently`、`_start_workers_concurrently`、`WorkerProc.ResponseStatus`、`WorkerProc.enqueue_output`

[源码] `vllm/utils/watch_dog.py` - `ThreadedWatchDog`、`start_watch_dog`；`vllm/config/watchdog_config.py` - `WatchdogConfig`

## 7.5 WorkerWrapper 与三种 rank

`WorkerWrapperBase` 先记录 `rpc_rank` 与 `global_rank`，待每进程环境变量生效后，在 `init_worker()` 里加载通用插件（`load_general_plugins`）、注册平台 Triton kernel 覆盖（`current_platform.register_triton_kernel_overrides()`），最后按限定名解析 `worker_cls` 并构造真实 Worker。

```mermaid
flowchart LR
    WRAP["WorkerWrapperBase"] --> ENV["apply per-rank env"]
    ENV --> PLUG["load plugins and kernel overrides"]
    PLUG --> RES["resolve worker_cls"]
    RES --> NEW["construct Worker"]
```

> **读图方法：** 从左向右看延迟构造的四步：先准备好进程级环境与插件，再实例化具体硬件 Worker，避免过早导入依赖设备环境的模块。

初学分布式推理时最容易混淆三种 rank，记住它们各自服务的对象就不会乱：

| 名称 | 含义 |
|---|---|
| `rpc_rank` | Worker 在当前 Executor RPC 列表中的下标 |
| global `rank` | 分布式 world 中的全局进程编号 |
| `local_rank` | 当前物理节点上用于映射可见设备的局部编号 |

```mermaid
flowchart TB
    ER["rpc_rank"] --> MQ["kwargs and response queue"]
    GR["global rank"] --> DIST["TP / PP / DP groups"]
    LR["local_rank"] --> DEV["visible device index"]
```

> **读图方法：** 三条竖向映射彼此独立：单机单引擎里三者数值常常相等，但多机部署、多 DP 副本或 external launcher 下它们完全可以不同。

具体到“本机该绑定哪张 GPU”，`Worker.init_device()` 调用 `ParallelConfig.get_local_gpu_index(self.local_rank)`：在非 `ray`、非 `external_launcher`、非 Ray DP 且单 DP 副本不跨节点（`nnodes_within_dp == 1`）时，返回 `local_rank + dp_local_rank * world_size`；其余情形直接返回 `local_rank`。随后再经 `current_platform.logical_device_id_to_visible_device_id(...)` 换算成可见设备索引。

此外，如果配置了 `worker_extension_cls`，`WorkerWrapperBase` 会动态混入扩展类以支持自定义 `collective_rpc` 方法，并在生命周期两端提供可选钩子：`init_device()` 在 `self.worker.init_device()` 之后调用 `init_worker_extension(worker)`，`shutdown()` 则先调用 `destroy_worker_extension(worker)`（异常仅记日志不阻塞清理）再关闭 Worker。

[源码] `vllm/v1/worker/worker_base.py` - `WorkerWrapperBase.init_worker`、`WorkerWrapperBase.init_device`、`WorkerWrapperBase.shutdown`

[源码] `vllm/config/parallel.py` - `ParallelConfig.get_local_gpu_index`

## 7.6 GPU Worker 启动顺序

> **本节先看：** 本节用时序图梳理 GPU Worker 从设备绑定到模型加载的精确顺序，解释为什么每一步不能随意调换。

```mermaid
sequenceDiagram
    participant E as Executor
    participant W as GPU Worker
    participant D as Distributed runtime
    participant G as GPU allocator
    participant R as Model Runner
    E->>W: init_device()
    W->>W: resolve local_rank and set CUDA device
    W->>D: init_worker_distributed_environment()
    W->>W: set_random_seed()
    W->>G: warm up cuBLAS and cuBLASLt handles
    W->>G: freeze_gc_heap() and empty_cache()
    W->>W: query loader external_weight_memory
    W->>G: MemorySnapshot and request_memory()
    W->>G: init_workspace_manager()
    W->>R: construct GPUModelRunner
    E->>W: load_model()
    W->>R: load_model()
    W->>D: create_pp_transport() if PP > 1
```

> **读图方法：** 从上到下按时间顺序追踪 `init_device()` 与 `load_model()`。核心规律是“先让所有基线显存真正落地，再拍显存快照、算预算，最后才加载权重”。

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker.init_device`、`Worker.load_model`

### 7.6.1 为什么通信与 cuBLAS 初始化必须早于显存快照

`init_device()` 刻意把两类“PyTorch 缓存分配器管不到的显存”提前放到 `MemorySnapshot` 之前：

1. **分布式通信缓冲区：** `init_worker_distributed_environment()` 先建立 NCCL 等通信组，使通信缓冲已经占用显存。
2. **cuBLAS / cuBLASLt 句柄：** 紧随 `set_random_seed()` 之后，Worker 用一个 $16\times16$ 的 `torch.mm`（触发 cuBLAS）和带偏置的 `torch.nn.functional.linear`（触发 cuBLASLt）提前创建库句柄。原因是 cuBLAS 直接向 CUDA 驱动申请显存，PyTorch 分配器感知不到，不会在 OOM 前自动腾出空闲缓存；若拖到 profiling 把显存打满之后才首次调用 cuBLAS，就会无故 OOM。

二者提前落地后再调用 `freeze_gc_heap()`、`empty_cache()` 并拍摄 `MemorySnapshot`，才能得到真实的基线显存：

```mermaid
flowchart LR
    BAD["snapshot first"] --> OVER["count comm and cuBLAS memory as free"]
    OVER --> KV["oversized KV cache"]
    KV --> OOM["later OOM"]
    GOOD["init NCCL and cuBLAS first"] --> SNAP["snapshot includes baseline buffers"]
    SNAP --> BUDGET["truthful KV budget"]
```

> **读图方法：** 上下两条路径做正反对比：上面漏算基线占用会导致 KV 预算偏大而运行期 OOM，下面先占后测才能让显存账本对得上。

### 7.6.2 Triton 校验与 Runner 构造时机

在 Worker 对象刚创建时，`Worker.__init__` 第一件事就是调用 `self._validate_triton()`：如果当前环境没有 Triton 且平台未启用独立 CPU Runner（`current_platform.uses_standalone_cpu_model_runner()` 为假——仅非 x86 CPU 平台无 Triton 时为真，GPU 平台与无 Triton 的 x86 CPU 平台均为假），直接抛出 `ValueError("vLLM's model runner requires Triton.")`。

`init_device()` 末尾调用 `_init_workspace_and_model_runner()`：先初始化 workspace manager（在开启双批重叠 DBO 且调度模式不是 `all-reduce-overlap` 时分配 2 份 microbatch workspace，否则分配 1 份——因为 `all-reduce-overlap` 将两个 microbatch 的计算串行排在同一条 compute stream 上，同时把 TP all-reduce 通信卸到独立的 `comm_stream` 上与另一微批的计算重叠，因此只需 1 份计算 workspace），再在 `runtime` 内存池上下文中调用 `_make_model_runner()` 构造 `MMEncoderModelRunner` 或 `GPUModelRunner`。此时 Runner 仅准备好配置与元信息缓冲区；真正的模型权重加载发生在随后的 `Worker.load_model()` 中（在 `weights` 内存池上下文和分配器分片保护下执行），加载完毕后若启用了 PP 还会调用 `create_pp_transport(...)` 建立阶段间传输通道。

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker._validate_triton`、`Worker._init_workspace_and_model_runner`、`Worker._make_model_runner`、`Worker.load_model`

[源码] `vllm/v1/worker/gpu/ubatch_utils.py` - `comm_stream`；`vllm/distributed/parallel_state.py` - `_all_reduce_out_place`

```mermaid
flowchart TD
    NEW["Worker.__init__"] --> TRI["_validate_triton"]
    TRI --> INIT["Worker.init_device"]
    INIT --> WS["init_workspace_manager"]
    WS --> CTX["memory pool context tag=runtime"]
    CTX --> MK["_make_model_runner"]
    MK --> Q{"is_mm_encoder_only?"}
    Q -->|yes| ENC["MMEncoderModelRunner"]
    Q -->|no| V2["GPUModelRunner"]
    ENC --> OWN["Worker.model_runner"]
    V2 --> OWN
    OWN --> LOAD["later: Worker.load_model"]
```

> **读图方法：** 从上向下追启动链：Triton 校验在 Worker 构造时就执行，Runner 在 `init_device` 末尾构造完成，而模型权重加载推迟到更后面的 `load_model`。

## 7.7 从 architecture 到模型实例

当你传入一个 Hugging Face 模型目录时，vLLM 并不是直接跑 `transformers.AutoModel.forward()`，而是把“找哪个 Python 模型类”和“怎么从磁盘/网络读权重”拆成两条正交的链：

```mermaid
flowchart LR
    HF["hf_config.architectures"] --> REG["ModelRegistry.resolve_model_cls"]
    REG --> CLS["native vLLM class or TransformersForCausalLM"]
    LC["load_config.load_format"] --> GL["get_model_loader"]
    GL --> DL["selected loader"]
    CLS --> INIT["initialize_model"]
    DL --> INIT
    INIT --> LW["model.load_weights(iterator)"]
```

> **读图方法：** 左侧上下两条输入线正交汇入 `initialize_model`：上面靠 `ModelRegistry` 按架构名选模型类，下面靠 `load_format` 选权重加载器，最后由模型自己的 `load_weights()` 把权重逐个装进本地参数。

看清 `ModelRegistry.resolve_model_cls` 的两类常见落点会避免误解：

- **原生 vLLM 模型类：** `_TEXT_GENERATION_MODELS` 等注册表直接映射到 vLLM 自研实现，例如 `Qwen3ForCausalLM` → `vllm/model_executor/models/qwen3.py`、`Llama4ForCausalLM` → `vllm/model_executor/models/llama4.py`（`vllm/model_executor/models/llama.py` 也保留了 `LlamaForCausalLM` 及其 `load_weights` 实现）。
- **Transformers modeling backend：** `_TRANSFORMERS_SUPPORTED_MODELS` 中登记的架构（当前包括 `LlamaForCausalLM`、`Qwen2ForCausalLM` 等）会解析到 `TransformersForCausalLM`（`vllm/model_executor/models/transformers/`）。注意它**依然是 vLLM 的封装模型类**，内部替换了 vLLM 的 Attention、并行线性层和量化层，并且同样走 `initialize_model()` 与 `model.load_weights()`，不是直接跑原始 Hugging Face 推理循环。

`initialize_model()` 构造模块骨架后，默认加载器 `DefaultModelLoader` 通过 `get_all_weights()` 产出 `(name, tensor)` 迭代器，交给模型自身的 `load_weights()` 填充本地参数，再执行量化后处理（`process_weights_after_loading`）、weight tying 与 attention 后初始化。

[源码] `vllm/model_executor/model_loader/utils.py` - `get_model_architecture`、`initialize_model`、`process_weights_after_loading`

[源码] `vllm/model_executor/models/registry.py` - `_ModelRegistry.resolve_model_cls`

[源码] `vllm/model_executor/model_loader/__init__.py` - `get_model_loader`、`get_model`

[源码] `vllm/model_executor/model_loader/default_loader.py` - `DefaultModelLoader.get_all_weights`、`DefaultModelLoader.load_weights`

[源码] `vllm/model_executor/models/qwen3.py` - `Qwen3ForCausalLM.load_weights`；`vllm/model_executor/models/llama.py` - `LlamaForCausalLM.load_weights`

## 7.8 TP 权重为何不会先完整复制再切

在张量并行（TP）下，每个参数对象和并行线性层的 `weight_loader` 都自带本卡的 TP rank、切分维度以及融合投影（如 packed QKV、gate/up projection）映射规则。当权重迭代器把 checkpoint 张量流式交给 `load_weights()` 时，每张卡只把属于自己那一份 shard 写进本地参数：

```mermaid
flowchart TB
    CKPT["checkpoint tensor"] --> WL["shard-aware weight_loader"]
    WL --> R0["rank 0 local shard"]
    WL --> R1["rank 1 local shard"]
    WL --> RN["rank N local shard"]
```

> **读图方法：** 从上向下看权重流向：每张卡的模型参数从一开始就是按分片尺寸创建的，加载器按 rank 提取对应切片填入，不需要先在每张 GPU 上放下完整未切分权重。

不同 `load_format`、量化方案或 CPU offload 会改变磁盘读取和主机搬运方式，因此稳妥的结论是：**最终驻留在 GPU 上的本地参数由分片感知 `weight_loader` 直接填充**，但不应无条件假设所有格式都只从磁盘读取精确的 shard 字节数。

## 7.9 显存 Profiling：怎样算出 KV Cache 预算

如果用户没有手动指定容量，GPU Worker 会先跑一次假输入的 `profile_run()` 测出非 KV 峰值，再算出可以分配给 KV Cache 的显存预算。先掌握最常见的普通单机加载主路径，再看三个常见特例。

### 7.9.1 主路径：默认显存预算公式

普通进程内加载且未启用可扩展 KV Cache 时，KV Cache 的可用显存按下面公式扣除：

$$
M_{\mathrm{KV}}=M_{\mathrm{req}}-M_{\mathrm{nonKV}}-M_{\mathrm{graph}}
$$

**白话：** 先按 `gpu_memory_utilization` 从整张卡总显存里划出“vLLM 最多能用多少”，再扣掉必须先占住的两大块——权重与激活峰值、CUDA Graph 估算——剩下的空间才全部分给 KV Cache。所以非 KV 占用或 graph 越多，能缓存的 KV token 就越少。

**其中：** 四个 $M$ 的单位都是 byte（换算成 GiB 时四项同除以 $2^{30}$）；

- $M_{\mathrm{KV}}$：可分给 KV Cache 的显存，源码里是 `Worker.available_kv_cache_memory_bytes`；
- $M_{\mathrm{req}}$：本引擎进程申请的显存预算（`requested_memory`）。`request_memory()` 先算 `M_util = ceil(total_memory * gpu_memory_utilization)`（基于总显存，不是初始空闲显存）；普通进程内加载时 $M_{\mathrm{req}}$ 就是 `M_util`，且会校验初始空闲显存不小于 $M_{\mathrm{req}}$；
- $M_{\mathrm{nonKV}}$：profiling 测得的非 KV 显存占用（`profile_result.non_kv_cache_memory`），包含权重及前向激活峰值；
- $M_{\mathrm{graph}}$：实际扣除的 CUDA Graph 显存估算（`cudagraph_memory_estimate`）。环境变量 `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` 默认为 `1`（默认开启估算，显式设为 `0` 才跳过）。Worker 侧只检查平台为 CUDA-alike（含 ROCm）或 XPU 且该开关为真，具体是否估算以及返回多少由 `GPUModelRunner.profile_cudagraph_memory()` 交给 `cudagraph_utils.profile_cudagraph_memory()` 决定：仅在 `cudagraph_mode == NONE` 且 `runner.needs_cudagraph_capture()` 也为假时返回 `0`（因为多模态 encoder graph 不受 `cudagraph_mode` 控制，也会计入 `needs_cudagraph_capture()`）。

**怎么算出来：** 从整张卡一步步推到最终 KV 预算：

1. **取利用率上限：** `M_util = ceil(total_memory * gpu_memory_utilization)`（`vllm/v1/worker/utils.py` - `request_memory`），主路径下 $M_{\mathrm{req}} = \mathtt{M\_util}$；
2. **测非 KV 占用 $M_{\mathrm{nonKV}}$：** 在源码里等于 `total_consumed + transient_peak_headroom`（`vllm/utils/mem_utils.py`）——前者是 profiling 前后设备空闲显存之差（涵盖持久占用如权重与非 torch 分配），后者是 torch 分配器峰值与当前已分配量之差（瞬时峰值余量），拆开相加避免把权重重复算两次；
3. **扣非 KV 与 graph 估算：** $M_{\mathrm{KV}} = M_{\mathrm{req}} - M_{\mathrm{nonKV}} - M_{\mathrm{graph}}$（`Worker.determine_available_memory`）。

算例（教学数字，非实测）：一张 80 GiB 的 GPU，`gpu_memory_utilization = 0.9`，测得 $M_{\mathrm{nonKV}} = 20\ \mathrm{GiB}$，graph 估算 $M_{\mathrm{graph}} = 1.5\ \mathrm{GiB}$。

| 情形 | $M_{\mathrm{req}}$ 计算 | $M_{\mathrm{req}}$ | $M_{\mathrm{nonKV}}$ | $M_{\mathrm{graph}}$ | $M_{\mathrm{KV}}$ |
|---|---|---:|---:|---:|---:|
| (a) 普通进程内加载（主路径） | $80\times0.9=72$（源码按 byte 取 ceil） | 72 GiB | 20 GiB | 1.5 GiB | $72-20-1.5=50.5$ GiB |
| (b) 外部进程持有 8 GiB 权重（特例 1） | $72-8=64$ | 64 GiB | 20 GiB | 1.5 GiB | $64-20-1.5=42.5$ GiB |

单位检查：四项统一使用 GiB（$1\ \mathrm{GiB} = 2^{30}\ \mathrm{byte}$），加减不改变单位；情形 (b) 少出的 8 GiB 恰好等于外部权重，防止把别的进程占用的显存误判成自己的 KV 空间。

```mermaid
flowchart TB
    TOTAL["device total memory"] --> UTIL["ceil(total * gpu_memory_utilization)"]
    UTIL --> REQ["M_req (after external weights)"]
    EXT["loader-reported external weights"] --> REQ
    FREE["initial free memory"] --> CHECK["check free >= M_req (unless extensible KV)"]
    REQ --> CHECK
    REQ --> W["weights and persistent state"]
    REQ --> A["activation / transient peak"]
    REQ --> G["M_graph (CUDA graph estimate)"]
    REQ --> K["M_KV (remaining KV budget)"]
```

> **读图方法：** 从顶部的总显存向下读，先看如何扣出 `M_req` 并做空闲显存检查，再看底部的四路分配：权重、激活峰值和 graph 估算先占坑，最后余量才归 KV Cache。

### 7.9.2 三个特例：外部权重、可扩展 KV 与手工/多模态预留

理解主路径后，再看源码中会改写这笔账的三个特例：

1. **外部权重服务（`M_external > 0`）：** 若外部进程已替本进程持有部分权重，则 $M_{\mathrm{req}} = \mathtt{M\_util} - \mathtt{M\_external}$ 且要求余量为正，否则抛 `ValueError`；若加载阶段触发回落到本地磁盘加载，`Worker.load_model` 会通过 `_resolve_requested_memory()` 重新修正该预算。
2. **可扩展 KV Cache（`enable_extensible_kv_cache`）：** 开启后，`request_memory()` 跳过初始空闲显存不小于 $M_{\mathrm{req}}$ 的校验（此时预算只作虚拟地址上限，不立刻提交全部物理页）；同时 `GPUModelRunner.profile_cudagraph_memory()` 直接返回 `0`（不提前估算 $M_{\mathrm{graph}}$），KV 块数会在 warmup 与 graph 捕获完成后按实测显存最终确定（见 7.10 与第 05 章）。
3. **手工容量与多模态 IPC 预留：** `determine_available_memory` 算出 `available_kv_cache_memory_bytes` 后，最终返回前还会经过 `reserve_mm_ipc_gpu_memory(...)` 扣除多模态 IPC 预留（显式指定 `kv_cache_memory_bytes` 时同样经过该函数）。若用户显式配置了 `kv_cache_memory_bytes`，Worker 仍会跑一次 `profile_run()` 来编译最大 batch 并预留 DBO workspace，但跳过自动显存测量，也不再遵循 `gpu_memory_utilization`。

**核对：** `profile_run()` 的目标是容量规划与触发首次编译，不是线上性能 benchmark；主路径和三个特例均可在以下源码与测试中逐项核对。

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker.determine_available_memory`、`Worker._resolve_requested_memory`

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.profile_cudagraph_memory`、`GPUModelRunner.needs_cudagraph_capture`

[源码] `vllm/v1/worker/gpu/cudagraph_utils.py` - `profile_cudagraph_memory`

[源码] `vllm/envs.py` - `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS`

[源码] `vllm/v1/worker/utils.py` - `request_memory`

[测试] `tests/v1/worker/test_gpu_worker.py` - Memory accounting of the profiling run

[测试] `tests/v1/worker/test_worker_memory_snapshot.py` - Worker 启动快照

## 7.10 KV Cache 初始化与 warmup

> **本节先看：** 下面先用流程图看清从 `init_device` 到进入服务循环的完整启动流水线，特别关注 layout 决议与显存探测的先后顺序。

```mermaid
flowchart TD
    ID["init_device"] --> LM["load_model"]
    LM --> SPEC["collect KV layer configs"]
    SPEC --> LAYOUT["resolve KV layout and DCP interleave"]
    LAYOUT --> PUB["set_kv_cache_layout on workers"]
    PUB --> PM["determine_available_memory"]
    PM --> PLAN["EngineCore builds KVCacheConfig"]
    PLAN --> IKV["initialize_from_config"]
    IKV --> WARM["compile_or_warm_up_model"]
    WARM --> EXT["finalize and extend_kv_cache (if extensible)"]
    EXT --> RUN["serve steps"]
```

> **读图方法：** 从上向下追踪 `EngineCore._initialize_kv_caches` 的编排顺序。核心节点在于：KV layout 与 DCP（Decode Context Parallelism，解码上下文并行，详见第 09 章）interleave size 都在 profiling 之前由 EngineCore 全局定好并下发给各 Worker；若开启了可扩展 KV Cache，warmup 与 graph 捕获完成后还会多一步按实测显存提交最终块数（`extend_kv_cache`）。

这一顺序有明确的因果依赖：

1. **先收集规格再定 layout：** 模型加载后，EngineCore 调用 `get_kv_cache_layer_configs()` 汇总各层 KV 规格（混合 Mamba（状态空间模型）模型还会先解析并下发 `mamba_block_size`），并检查可扩展 KV Cache 是否受所有 rank 支持；随后依次调用 `resolve_kv_cache_layout`、`VllmConfig.adjust_dcp_kv_cache_interleave_size` 和 `model_executor.set_kv_cache_layout(layout.name, cp_kv_cache_interleave_size)`，把统一的 layout 与 DCP 交错粒度下发给每个 Worker。之所以必须在 profiling 之前完成，是因为在估算 CUDA Graph 显存时，Runner 已经需要按正式 layout 通过 `KVCacheConfigBuilder` 构建一份最小临时 KV Cache（详见第 08 章）。
2. **显存探测与正式建池：** `determine_available_memory()` 返回各 rank 可用 KV 显存后，EngineCore 生成 `kv_cache_configs`（若开启自动 `max_model_len` 适配还会同步 `update_max_model_len`），算出 `hash_block_size` 与 `cache_hit_alignment_tokens` 并下发到 `Worker.initialize_from_config()`。Worker 先更新本地 `cache_config`、初始化 KV connector（可扩展模式下推迟到 `extend_kv_cache` 最终定容时创建），再调用 `model_runner.initialize_kv_cache()` 分配正式 KV 池。
3. **编译、预热与捕获：** `Worker.compile_or_warm_up_model()` 依次完成 compile sizes 预热、`kernel_warmup`、JIT 算子预热（`warmup_kernels`，由 `kernel_config.enable_jit_warmup` 或可扩展 KV 测容触发）、CUDA Graph 捕获（非 `enforce_eager` 时）以及最大 batch 采样器预热，最后重置随机种子、整理并重新冻结 GC 堆、激活 GPU 同步检查。如果是可扩展 KV Cache，这一阶段还会汇总各 rank 实测可容纳块数的最小值，再由 EngineCore 调用 `extend_kv_cache(num_blocks)` 提交物理页。
4. **KV 传输就绪通知（与是否可扩展无关）：** 无论是否开启 `enable_extensible_kv_cache`，只要当前引擎是 KV 传输实例（`kv_transfer_config.is_kv_transfer_instance` 为真），`EngineCore._initialize_kv_caches` 在最后都会通过 `collective_rpc("notify_kv_cache_ready")` 统一通知各 Worker KV Cache 已就绪。

[源码] `vllm/v1/engine/core.py` - `EngineCore._initialize_kv_caches`

[源码] `vllm/config/vllm.py` - `VllmConfig.adjust_dcp_kv_cache_interleave_size`

[源码] `vllm/v1/worker/worker_base.py` - `WorkerBase.set_kv_cache_layout`

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker.initialize_from_config`、`Worker.compile_or_warm_up_model`、`Worker.extend_kv_cache`

## 7.11 SchedulerOutput 到长期请求状态

进入稳态推理后，每一步收到的 `SchedulerOutput` 只是一份**增量指令**（新加了谁、结束了谁、每个活跃请求追加了哪些新 block、本步算几个 token），而不是把所有请求的完整历史重新传一遍。Runner 负责把这份增量应用到自己长期维护的请求状态表，再抽出本步要算的活跃行：

```mermaid
flowchart LR
    SO["SchedulerOutput delta"] --> APPLY["update runner state"]
    PERSIST["persistent request rows"] --> APPLY
    APPLY --> GATHER["gather this step's active rows"]
```

> **读图方法：** 从左向右看两类信息的汇合：增量指令（左）更新长期表（左下），再按本轮调度顺序 gather 成连续的 step 输入（右）。

分清 Runner 内部四类状态的生命周期，阅读源码时就不会迷路：

| 状态类别 | 生命周期 | 典型内容 |
|---|---|---|
| 权重与 KV 张量 | Worker / cache 生命周期 | 模型参数、KV Cache 显存池 |
| 持久请求状态（`RequestState` 等） | 请求活跃期间（从加入直到完成或被抢占） | token 历史、已计算数、block table、采样参数 |
| 单步输入批（`InputBatch`） | 仅当前 step | 排序后的请求顺序、flat inputs、query 边界 |
| 两阶段交接状态（`ExecuteModelState`） | 从 `execute_model` 到 `sample_tokens` | hidden states、attention metadata、DP 同步状态、connector 输出 |

```mermaid
flowchart TB
    W["Worker lifetime"] --> MODEL["model weights"]
    W --> KV["KV cache tensors"]
    REQ["request lifetime"] --> RS["persistent request state"]
    STEP["one step"] --> IB["InputBatch"]
    STEP --> ES["ExecuteModelState"]
```

> **读图方法：** 按存活时间从长到短（从上到下）记住这五个对象：最上面跨整个进程存活，中间跟单条请求同生共死，最下面每走完一个 step 就刷新或清空。

## 7.12 GPUModelRunner 的持久批状态（Persistent Batch）

为什么不每一步重新构造全部张量？因为连续两个 step 之间的活跃请求集合几乎一样，往往只有一两个请求加入或结束。如果每步都把成百上千条请求的 block table、历史 token 和采样参数重新拼成大 tensor 再拷进 GPU，CPU 开销和搬运开销都会非常高。

`GPUModelRunner` 的解法是**解耦“持久存储槽位”与“本轮执行顺序”**：

- `RequestState`（`vllm/v1/worker/gpu/states.py`）预分配固定行数的状态表，用 `free_indices` 管理空闲槽位，`req_id_to_index` 记录 `req_id → 持久行号`。一条请求进来就领一个固定行号，直到完成或被抢占才归还，中途**绝不为了对齐排序而整行搬家**。
- 被抢占的请求在 Runner 侧按移除处理，之后重新调度恢复时，Scheduler 会把它当作 `NewRequestData` 重新加入。
- 每个 step 开始时，Runner 按本轮排序生成索引表 `idx_mapping`（int64，表示“本轮 batch 第 $i$ 行对应持久状态表的哪一行”；展开后的请求内位置 `expanded_local_pos` 为 int32），再由 GPU kernel 按 `idx_mapping` 把活跃行 gather 成连续的 `InputBatch`。

```mermaid
flowchart TB
    subgraph Persistent["permanent rows in RequestState"]
        R0["row 0: req C"]
        R1["row 1: free"]
        R2["row 2: req A"]
        R3["row 3: req B"]
    end
    ORDER["step order: B, A"] --> IDX["idx_mapping: 3, 2"]
    IDX --> G["GPU gather"]
    R3 --> G
    R2 --> G
    G --> INPUT["contiguous step inputs"]
```

> **读图方法：** 左边是固定不动的持久槽位（C 在 row 0、A 在 row 2、B 在 row 3、row 1 空闲）；本轮调度顺序是 B、A，于是只构造短小的 `idx_mapping = [3, 2]`，由 GPU 把第 3 行和第 2 行 gather 成连续输入。持久行本身不动，变的只是索引表。

[源码] `vllm/v1/worker/gpu/states.py` - `RequestState`

[源码] `vllm/v1/worker/gpu/input_batch.py` - `InputBatch`、`expand_idx_mapping`

[设计] `docs/design/model_runner_v2.md` - “Persistent Batch”

### 7.12.1 StagedWriteTensor 与 UVA 增量写入

当新请求加入或请求追加新 KV blocks 时，CPU 需要把一小段改动写进 GPU 持久状态表。先分清两种内存访问方式：一种是显式 H2D 拷贝到 GPU 显存，另一种是借助 UVA（统一虚拟寻址）把 pinned 主机内存映射成设备可见地址，让 GPU kernel 直接读取（注意：UVA 只是给 GPU 提供了映射视图，主机 RAM 并没有变成 GPU 显存）。

`StagedWriteTensor` 把 CPU 侧收集到的零散增量写入打包成一次 GPU kernel 更新：

1. **CPU 暂存（`stage_write`）：** 写入内容暂存在 Python `array.array` 中；如果传入的已经是 1-D `numpy.ndarray` 或 `array.array`，则直接按引用记录进 `_staged_write_chunks`，避免多余拷贝（调用方在 `apply_write` 完成前不得修改它）。同时记录每条写入的行号 `indices`、列起点 `starts` 和累计长度 `cu_lens`。
2. **进入轮转 UVA 缓冲池（`apply_write`）：** `indices`、`starts`、`cu_lens` 通过 `UvaBufferPool.copy_to_uva` 写入轮转池，写入内容本身通过 `UvaBufferPool.copy_chunks_to_uva` 拼接进轮转池（轮转深度默认不小于引擎最大并发在途 step 数 `max_concurrent_batches`，避免覆盖前一步 GPU 仍在读取的槽位）。在不支持 UVA 的平台（例如 NVIDIA Confidential Computing 或缺少 pinned memory 时），`UvaBufferPool` 会自动退化为 `NonUvaBuffer`，改用显式非阻塞 H2D 拷贝。
3. **二维并行应用到目标表：** Triton kernel `_apply_write_kernel` 按二维 grid `(写入条数, ceil(最长一段 / 1024))` 启动：第一维对应每一条写入，第二维把长片段按 1024 元素切成多个 chunk 并行写入，不再由单个 program 串行循环写完一大段 block ID。对于多个 KV Cache group 的 block tables，`FusedStagedWriter.apply` 会把多组写入合并进同一个二维 grid kernel 一次完成。

**最小例子：** 假设请求 B 住在持久表第 3 行，本步从第 4 列起新分到两个 KV block ID `[17, 18]`。CPU 只调用 `stage_write` 记下 `indices=[3]`、`starts=[4]`、`cu_lens=[0, 2]` 与内容 `[17, 18]`，再由 `_apply_write_kernel` 直接把 `17, 18` 写入目标表 `block_table[3, 4:6]`，不必搬动整张表。

```mermaid
flowchart TD
    BASE["target buffer (GPU base or UVA view)"] --> APPLY["_apply_write_kernel"]
    DIFF["CPU staged writes"] --> PACK["chunks (array.array / 1-D ndarray)"]
    PACK --> UVA1["UvaBufferPool.copy_chunks_to_uva"]
    UVA1 --> APPLY
    DIFF --> INDEX["indices / starts / cu_lens"]
    INDEX --> UVA2["UvaBufferPool.copy_to_uva"]
    UVA2 --> APPLY
    APPLY --> GRID["2-D grid: num_writes x ceil(max_len / 1024)"]
    GRID --> NEW["updated persistent state"]
```

> **读图方法：** 从上向下看两条 CPU 输入线（写入内容与索引元数据）如何经 `UvaBufferPool` 进入 `_apply_write_kernel`（无 UVA 平台由 `NonUvaBuffer` 透明完成 H2D 拷贝），再按二维 grid 并行落到目标持久表。

关于目标表本身驻留在哪：block table 等高频访问表默认驻留 GPU 显存（`uva_instead_of_gpu=False`）；而尺寸可能达数 GiB 的 `RequestState.all_token_ids` 默认启用 `uva_instead_of_gpu=True` 放在 UVA 主机映射区以节省显存（此时成员名虽叫 `.gpu`，实际是主机内存的设备视图；不支持 UVA 时自动回落 GPU）。当投机解码（speculative decoding：先用轻量草稿器或历史匹配一次猜出若干候选 **draft tokens**，再让目标模型一次前向并行打分并用 **rejection sampling** 按概率规则接收前缀、拒绝分叉点及之后的候选，以减少 decode 步数）方法声明 `prefer_dense_token_history=True`（如需要反复扫描历史 token 的 `ngram_gpu` 或 `suffix` 解码）时，`GPUModelRunner` 会将 `use_dense_all_token_ids=True` 传给 `RequestState`，把 `all_token_ids` 放回 GPU 显存。因此，**不能把字段名 `.gpu` 或“token 历史一定在 CPU”当成一成不变的定律**。

[源码] `vllm/v1/worker/gpu/buffer_utils.py` - `UvaBuffer`、`NonUvaBuffer`、`UvaBufferPool`、`StagedWriteTensor`、`FusedStagedWriter`

[源码] `vllm/v1/worker/gpu/block_table.py` - `BlockTables.apply_staged_writes`

[源码] `vllm/v1/worker/gpu/states.py` - `RequestState.__init__`

## 7.13 输入准备：request slices 变成 flat batch

不同请求在同一 step 要算的 token 数往往不同（例如 prefill 一次算 3 个，decode 只算 1 个）。如果按最长请求做二维 padding，矩阵里会充满无用零值。vLLM 把所有请求本步的 token 展平成一维 **ragged（非齐整）张量**，用 `query_start_loc` 记录每条请求的起止边界。

假设本轮请求 A 计算位置 4、5、6（token ID 为 21、22、23），请求 B 计算位置 9（token ID 为 31），Runner 会构造出：

```text
input_ids       = [21, 22, 23, 31]
positions       = [ 4,  5,  6,  9]
query_start_loc = [ 0,  3,  4]
```

```mermaid
flowchart TB
    A["req A: 3 tokens"] --> FLAT["flat token dimension"]
    B["req B: 1 token"] --> FLAT
    FLAT --> IDS["input_ids: 21 22 23 31"]
    FLAT --> POS["positions: 4 5 6 9"]
    FLAT --> QSL["query_start_loc: 0 3 4"]
```

> **读图方法：** 从上向下看“两条不同长度的请求切片”如何拼成长度为 4 的一维向量。请求 $i$ 的 token 区间是 `query_start_loc[i] : query_start_loc[i+1]`（A 对应 `[0:3)`，B 对应 `[3:4)`）。

同一 step 里的 `block_tables`、`slot_mappings`、`seq_lens` 与 attention metadata 都必须严格沿用相同的请求顺序。持久 block table 统一存 manager-block ID；若某个 attention group 使用更小的 kernel block size，则在构造 metadata 边界由 `AttentionGroup.map_to_kernel_block_table` 转换，不污染通用输入 batch（寻址公式见第 06 章）。

把这一整段放回 `GPUModelRunner.execute_model()`，每步的主干顺序非常清晰：

1. **同步请求状态：** 严格按源码顺序执行：`kv_connector.handle_preemptions`（排空即将被复用页面的在途传输）→ `draft_tokens_handler.begin_step` → `update_pp_decode_requests`（非末 PP rank 回填上轮传回的采样结果）→ `finish_requests`（按排序顺序统一释放 finished 与 preempted 槽位）→ `free_states`（释放 GPU encoder 缓存）→ `add_requests`（加入新请求；只要本步有 `scheduled_new_reqs`，会在其末尾顺带调用 `req_states.apply_staged_writes()`、`model_state.apply_staged_writes()` 与 `sampler.apply_staged_writes()`）→ `update_requests`（更新已有请求的 `num_computed_tokens` 并暂存新 block ID）→ `encoder_cache.update_encoder_inputs`（按 `scheduler_output.encoder_input_updates` 替换或释放对应条目的 CPU 原始数据，不动 GPU 已缓存 embedding）→ `block_tables.apply_staged_writes()` → `aux_output_connector.begin_step`。
2. **零工作早退：** 若 `total_num_scheduled_tokens == 0`（或跨 DP 同步后全体均为 0），跳过模型前向，直接走 connector 的 `no_forward` 路径返回空输出。
3. **打包与前向：** gather 活跃请求状态 → 决定 CUDA Graph 档位与 DP padding（`dispatch_cg_and_sync_dp`） → 准备 `input_ids`/`positions` → 构造 block tables 与 slot mappings → 构建 attention metadata → 调用模型 forward。

```mermaid
flowchart TD
    U["update request states and apply staged writes"] --> Z{"zero scheduled tokens?"}
    Z -->|yes| EMPTY["no-forward / connector path"]
    Z -->|no| G["gather_batch_req_state"]
    G --> D["dispatch_cg_and_sync_dp"]
    D --> P["prepare_inputs (input_ids, positions)"]
    P --> B["prepare_attn (block_tables, slot_mappings)"]
    B --> A["build attention metadata"]
    A --> F["model forward"]
```

> **读图方法：** 顺着主干向下看，唯一早退支是顶部“零 token”判定；只要本步有计算任务，就按固定顺序准备输入张量与注意力元数据，再送入模型前向。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.execute_model`、`GPUModelRunner.finish_requests`、`GPUModelRunner.free_states`、`GPUModelRunner.add_requests`、`GPUModelRunner.update_requests`

[源码] `vllm/v1/worker/gpu/mm/encoder_cache.py` - `EncoderCache.update_encoder_inputs`

[源码] `vllm/v1/worker/utils.py` - `AttentionGroup.build_metadata`、`AttentionGroup.map_to_kernel_block_table`

## 7.14 Model forward 与 forward context

看模型调用代码时，你常只看到 `model(input_ids=..., positions=..., intermediate_tensors=...)`，似乎没把 `block_tables` 和 `slot_mappings` 传给每一层。实际上，Runner 在调用模型前会通过 `set_forward_context(...)` 把当前 step 的 attention metadata、batch descriptor 等挂进线程/上下文状态，每一层 `Attention` 执行时再主动从 forward context 读取：

```mermaid
sequenceDiagram
    participant MR as Model Runner
    participant FC as forward context
    participant M as Model
    participant A as Attention layer
    MR->>FC: set_forward_context(attn_metadata, batch_desc)
    MR->>M: forward(input_ids, positions, intermediate_tensors)
    M->>A: layer forward(q, k, v)
    A->>FC: read step metadata
    A->>A: KV cache update and attention kernel
```

> **读图方法：** 从左到右看四者协作：`Model` 的函数签名保持清爽，不把几十个后端专有元数据一路透传几十层，而是借 `forward context` 作为旁路递给底层 `Attention`。

因此阅读 vLLM 模型源码时，只看 `forward()` 参数列表是不完整的，必须同时追踪外层的 `set_forward_context`。

## 7.15 Pipeline Parallelism：中间 rank 不采样

在流水线并行（PP）下，模型按层切分到多个 stage。只有第一个 stage 接收 token IDs 做 embedding，中间 stage 接收上一 stage 发来的 `IntermediateTensors`，只有最后一个 stage 产出最终 hidden states、计算 logits 并执行采样。

```mermaid
sequenceDiagram
    participant P0 as PP rank 0
    participant P1 as PP rank 1
    participant P2 as PP last rank
    P0->>P0: early layers
    P0-->>P1: PPTransport.send / recv (IntermediateTensors)
    P1->>P1: middle layers
    P1-->>P2: PPTransport.send / recv (IntermediateTensors)
    P2->>P2: final layers and logits
    P2->>P2: sample tokens
```

> **读图方法：** 从左到右看激活值沿 stage 接力传递：前两段之间传递的是 `IntermediateTensors`，直到末 rank 才出现 logits 和 sampling。

### 7.15.1 阶段间激活传输：`PPTransport`

GPU Worker 在 `load_model()` 阶段通过 `create_pp_transport(...)`（`vllm/distributed/pp_transport/__init__.py`）建立阶段间传输实现，环境变量 `VLLM_PP_TRANSPORT` 支持 `auto`（默认）、`nccl` 与 `copy_engine`：

- **`NcclTransport`：** 走 PP 通信组的异步点对点通信 `isend_tensor_dict` / `irecv_tensor_dict`，接收端返回带懒同步能力的 `AsyncIntermediateTensors`（真正访问 `.tensors` 时才触发 `wait_for_comm()`）。
- **`CopyEngineTransport`：** 不占用 SM 算力，直接用硬件拷贝引擎做 peer copy 并配合 GPU stream memory ops 同步标志位，但 CUDA 与 ROCm 的能力边界不同：
  - **CUDA Copy Engine：** 支持单节点全互联或跨节点 FABRIC 映射构成的单 NVLink 域，同时还通过 `CopyEngineBroadcast` 承载末 rank 的采样结果广播；`auto` 模式下具备条件时优先选用，不可用时自动回落到 `NcclTransport`。
  - **ROCm gfx950 SDMA（opt-in）：** 仅支持**单节点**（跨节点报错 `PP SDMA copies need one node`），必须显式设置 `VLLM_PP_TRANSPORT=copy_engine` 启用（`auto` 模式下 ROCm 默认选用 `NcclTransport`），且**末 rank 的广播仍留在 NCCL**，不创建 `CopyEngineBroadcast`。

每次进入 `Worker.execute_model()`，Worker 都会先调用 `self._pp_transport.wait_sends()` 等待上一 step 的发送不再读取发送缓冲，防止新前向覆写尚未发完的张量；非首 rank 调用 `self._pp_transport.recv(get_pp_group())` 异步接收上游激活；非末 rank 跑完本地层后调用 `self._pp_transport.send(output.tensors, get_pp_group())` 发送给下一 stage，并返回 `None`。

### 7.15.2 采样结果与 draft 的回传：`PPHandler`

末 rank 采样出新 token 后，非末 rank 需要知道下一轮该把什么 token 送进第一层的 embedding。这部分回传由 `PPHandler`（`vllm/v1/worker/gpu/pp_utils.py`）在独立的侧 stream 上完成，底层使用 `PPBroadcast`（由 `CopyEngineTransport` 承载，或使用独立 NCCL 兄弟通信组 `NcclBroadcast`，避免与激活值点对点通信互相阻塞）：

- 末 rank 先广播 `sampled_tokens` 与 `(num_sampled, num_rejected)`；若有投机解码且本步提出了新 draft（`num_spec_tokens > 0`），在 proposer 跑完后继续调用 `broadcast_drafts()`。
- 非末 rank 在 `sample_tokens()` 中调用 `pp_handler.receive(input_batch, recv_drafts=num_spec_tokens > 0)` 登记一条 `PendingRecv` 进环形队列，并在 `pp_size` 个 step 之后由 `get_prev_sampled_outputs()` 取出消费并更新本地 `req_states`。
- 广播宽度由 `_sample_len` 决定（有 draft 时为 `num_speculative_steps + 1`，否则为 `1`）；两端发不发 draft、收不收 draft 的条件必须严格对齐，否则广播会错位卡死。

```mermaid
sequenceDiagram
    participant L as PP last rank
    participant N as PP non-last rank
    L->>L: sample target tokens
    L-->>N: broadcast sampled_tokens, num_sampled, num_rejected
    L->>L: propose drafts
    L-->>N: broadcast_drafts (only if num_spec_tokens > 0)
    N->>N: receive(recv_drafts = num_spec_tokens > 0)
    Note over N: consumed pp_size steps later by get_prev_sampled_outputs
```

> **读图方法：** 先看左侧末 rank 依次发出采样结果与（可选）draft 两次广播；再看右侧非末 rank 用完全一致的条件接收并暂存到队列里，等 `pp_size` 步后再消费。

[源码] `vllm/distributed/pp_transport/__init__.py` - `PPTransport`、`NcclTransport`、`AsyncIntermediateTensors`、`create_pp_transport`

[源码] `vllm/distributed/pp_transport/copy_engine.py` - `CopyEngineTransport`

[源码] `vllm/v1/worker/gpu/pp_utils.py` - `PPHandler`、`PPHandler.broadcast`、`PPHandler.broadcast_drafts`、`PPHandler.receive`

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker.load_model`、`Worker.execute_model`

[源码] `vllm/sequence.py` - `IntermediateTensors`

## 7.16 为什么 execute 与 sample 分成两个方法

`WorkerBase` 的接口契约规定：若 `execute_model()` 返回 `None`，调用方应紧接着调用 `sample_tokens(grammar_output)` 取回最终的 `ModelRunnerOutput`。之所以把前向与采样拆成两步，核心动机是让 **CPU 侧结构化输出（grammar bitmask）计算与 GPU 侧模型前向并行重叠**：EngineCore 先非阻塞派发 `execute_model`，不等 GPU 算完就立刻在 CPU 算好 grammar bitmask，再在 `sample_tokens` 汇合。

`GPUModelRunner` 用成员变量 `self.execute_model_state`（类型为 `ExecuteModelState`）在两次调用之间暂存上下文，包括 `input_batch`、`attn_metadata`、`slot_mappings_by_layer`、`hidden_states`、`aux_hidden_states`、`dp_sync_state`、`finished_req_ids`、`ec_connector_output`、`cudagraph_stats` 以及本轮实际规划的 `num_spec_tokens_to_schedule`。`sample_tokens()` 一开头就会把字段取出并立刻将 `self.execute_model_state` 清空为 `None`。

```mermaid
stateDiagram-v2
    [*] --> Ready
    Ready --> ForwardDone: execute_model saves ExecuteModelState
    ForwardDone --> Ready: sample_tokens consumes and clears state
    ForwardDone --> ContractBroken: execute_model called again before sample
```

> **读图方法：** 正常轨迹是 `Ready → ForwardDone → Ready` 的严格交替。图中的 `ContractBroken` 表示概念上违反两阶段契约（当前 `execute_model` 不会对此显式抛错，但会覆盖旧状态）；反过来，如果前一次 `execute_model` 失败导致状态为空，`sample_tokens` 发现 `execute_model_state is None` 会安全返回 `None`。

```mermaid
flowchart LR
    EXEC["execute_model"] --> TEMP["ExecuteModelState"]
    TEMP --> GRAM["GrammarOutput may arrive"]
    GRAM --> SAMPLE["sample_tokens"]
    SAMPLE --> CLEAR["clear state"]
    CLEAR --> OUT["ModelRunnerOutput"]
```

> **读图方法：** 从左向右看两阶段交接：模型前向结果暂存在 `ExecuteModelState`，与异步准备好的 `GrammarOutput` 在 `sample_tokens` 处汇合，消费后立即清空。

源码注释指出，随着结构化输出并行架构演进，这种两阶段拆分未来可能调整，因此应把它理解为当前版本的执行契约。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `ExecuteModelState`、`GPUModelRunner.execute_model`、`GPUModelRunner.sample_tokens`

[源码] `vllm/v1/worker/worker_base.py` - `WorkerBase.execute_model`、`WorkerBase.sample_tokens`

## 7.17 Hidden states、logits 与首维

只有 PP 最后一个 rank 会把最终 hidden states 送进 LM head 计算 logits。并不是本轮前向的所有 token 都需要算 logits——例如一个 512 token 的 prompt prefill，通常只需要最后一个位置的 hidden state 来预测下一个 token；而在投机解码验证时，一条请求又可能需要同时对多个 draft 位置算 logits。

```mermaid
flowchart LR
    H["hidden states [T, D]"] --> SEL["gather logits_indices"]
    SEL --> HEAD["LM head / compute_sample_logits"]
    HEAD --> LOG["logits [num_logits, vocab_size]"]
    LOG --> SAMP["Sampler"]
```

> **读图方法：** 从左向右看首维变化：模型输出按展平 token 数 $T$ 排列，先按 `logits_indices` 筛出需要预测的位置，再过 LM head 投到词表维度，最后送进采样器。

请始终把四个不同的维度区分开，不要笼统叫作 `batch_size`：

- **request count**：本步活跃请求数；
- **scheduled token count（$T$）**：本步展平送入模型的总 token 数；
- **logits position count**：实际计算 logits 的行数（`len(logits_indices)`）；
- **generated token count**：最终每条请求产出并被接受的 token 数。

## 7.18 Sampling 的准确处理顺序

采样入口是 `GPUModelRunner.sample()`（`vllm/v1/worker/gpu/model_runner.py`）：

1. **可选 batch sharding 与 logits 计算：** 开启 batch-sharded sampling 时各 TP rank 按请求分片各自计算所属请求的完整词表 logits，否则通过 `model_state.compute_sample_logits` 得到全部 logits。
2. **模型级屏蔽与语法掩码：** 若模型配置了 `masked_token_ids`，先把这些位置就地置为 $-\infty$；若收到了 `grammar_output` 且 logits 行数非零，则由 `structured_outputs_worker.apply_grammar_bitmask` 就地把不合法 token 屏蔽掉。
3. **进入 `Sampler` 或 `RejectionSampler`：** 本步没有 draft token（或未启用 rejection sampler）时调用 `Sampler.__call__`；有 draft token 时改走 `rejection_sampler` 验证并接受/拒绝候选。

进入 `Sampler.__call__`（`vllm/v1/worker/gpu/sample/sampler.py`）后，整体流程是：统计 NaN（可选）→ `sample()` → trace replay 覆写（可选）→ 组装 logprobs（可选）→ 计算 `num_sampled`/`num_rejected` → 打包 `SamplerOutput`。

真正修改 logits 的步骤集中在 `apply_sampling_params()`：

- **零开销快路径：** 若本批没有任何请求需要 logits 处理（`needs_logits_processing` 全假），直接原样返回 logits，不做拷贝。
- **固定顺序流水线：** 否则先拷贝成 FP32 新张量，再按固定顺序依次执行：
  1. `logits_processors`：依次是 `LogitBiasState`（含 logit bias、allowed token IDs 与 `min_tokens`）→ `PenaltiesState`（存在/频率/重复惩罚）→ `BadWordsState` → 自定义 `custom_logits_processors`。源码专门注释：bias 是加法、penalty 是倍率缩放，二者不满足交换律，所以列表顺序就是精确流水线顺序。
  2. `ThinkingBudgetState.apply`：当模型的 `reasoning_config` 配齐了起止思考 token ID 且本批有请求设置了 `thinking_token_budget` 时，在 processors 之后、temperature 之前强制写入思考结束标记，确保不被前面的处理覆盖或削弱。
  3. **Temperature 缩放**与 **min-p 过滤**。

混合 batch 中 greedy 请求（$\tau=0$）与随机采样请求（$\tau>0$）**没有拆成两条独立分支**。`sample()` 把 top-k/top-p 延后到 `_sample_random()`：若满足融合采样条件（存在 top-k 或 top-p、无 greedy 请求、无显式 seed、不需要输出 processed logprobs、且未开启 `return_sampling_mask`；XPU 路径还要求 `not use_fp64_gumbel`），走 FlashInfer 或 XPU 融合采样器一步完成；否则先调用 `apply_top_k_top_p`，再统一进入 Triton 的 `gumbel_sample`——kernel 内部按每条请求的温度分支：$\tau=0$ 不加噪声直接 argmax，$\tau>0$ 加 Gumbel 噪声再取 argmax。

```mermaid
flowchart TD
    L0["raw logits"] --> MSK["masked_token_ids -> -inf (if set)"]
    MSK --> GRM["apply_grammar_bitmask (if grammar_output)"]
    GRM --> NEED{"any request needs logits processing?"}
    NEED -->|no| SK["keep raw logits"]
    NEED -->|yes| F32["copy to FP32"]
    F32 --> BI["logit bias / allowed IDs / min_tokens"]
    BI --> PE["penalties"]
    PE --> BW["bad words"]
    BW --> CUSTOM["custom logits processors"]
    CUSTOM --> TB["thinking budget forcing (if enabled)"]
    TB --> TE["temperature"]
    TE --> MP["min-p"]
    SK --> ELIG
    MP --> ELIG{"fused sampler eligible?"}
    ELIG -->|"yes: FlashInfer or XPU"| FUS["fused top-k/top-p sample"]
    ELIG -->|"no"| TK["apply_top_k_top_p"]
    TK --> GS["gumbel_sample: tau=0 argmax, tau>0 add Gumbel noise"]
```

> **读图方法：** 先沿顶部主干看 `masked_token_ids` 与 grammar bitmask（这两步在进入 `Sampler` 前完成），再看第一个菱形决定要不要拷贝 FP32 并走完 logits 处理链；最后在第二个菱形汇合，决定走融合采样还是显式过滤加 Gumbel 采样。

随机路径的数学语义是把 logits 除以温度 $\tau$ 后做 softmax：

$$
p_i=\frac{\exp(z_i/\tau)}{\sum_j\exp(z_j/\tau)}
$$

**白话：** 温度 $\tau$ 是调节“分布尖锐程度”的旋钮：$\tau<1$ 会拉大各候选分数差，让概率集中在最高分 token；$\tau>1$ 会压平分数差，让低分候选也有更多机会；$\tau\to0$ 时趋近确定性 argmax（greedy）。

**其中：** $z_i$ 是候选 token $i$ 的 logit，$p_i$ 是归一化后的概率（无单位，满足 $\sum_i p_i=1$），`z`、`p` 的 shape 都是 `[vocab_size]`；$\tau>0$ 是温度参数（无单位），$\tau=0$ 走 greedy 语义，不做除零。

**怎么算出来：**

1. 先将每个 logit 除以 $\tau$ 得到 $z_i/\tau$；
2. 对所有候选取指数并除以总和，确保每项大于 0 且总和为 1；
3. 观察任意两项的概率比 $p_i/p_j=\exp\bigl((z_i-z_j)/\tau\bigr)$：$\tau$ 越小，指数差距放大越快，高分项越具压倒性优势。

算例（教学数字）：三个候选的 logits 为 $z=(2,1,0)$。

| $\tau$ | $z/\tau$ | $\exp(z/\tau)$ | 总和 | $p$ | $p_1/p_2$ |
|---:|---|---|---:|---|---:|
| 1 | $(2,1,0)$ | $(7.389,\ 2.718,\ 1.000)$ | 11.107 | $(0.665,\ 0.245,\ 0.090)$ | $e^{1}\approx2.72$ |
| 0.5 | $(4,2,0)$ | $(54.598,\ 7.389,\ 1.000)$ | 62.987 | $(0.867,\ 0.117,\ 0.016)$ | $e^{2}\approx7.39$ |

$\tau$ 从 1 降到 0.5，第一名概率从 0.665 升到 0.867，前两名的概率比从 2.72 升到 7.39。

源码实现上利用了 **Gumbel-max 技巧**：`_temperature_kernel`（`vllm/v1/worker/gpu/sample/gumbel.py`）把 logits 就地除以 $\tau$（遇到 $\tau=0$ 或 $\tau=1$ 直接早退跳过），随后 `gumbel_sample` 直接给 logits 加 Gumbel 噪声并取 argmax（`gumbel_noised_argmax`），等价于从上述 softmax 分布中抽样而无需单独物化全词表概率向量。$\tau=0$ 时不加噪声即退化为普通 argmax。此外，即使 $\tau=0$，前面的 `masked_token_ids`、grammar bitmask、bias 与 penalties 仍可能先改变 argmax 结果；logprobs 返回的是原始分布还是处理后分布，则由 `logprobs_mode` 决定。

**核对：** 把 $z=(2,1,0)$ 代入上式可逐项复算；源码对应 `Sampler.__call__`、`apply_sampling_params`、`sample`、`_sample_random` 与 `vllm/v1/worker/gpu/sample/gumbel.py`。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.sample`

[源码] `vllm/v1/worker/gpu/sample/sampler.py` - `Sampler.__call__`、`Sampler.apply_sampling_params`、`Sampler.sample`、`Sampler._sample_random`

[源码] `vllm/v1/worker/gpu/sample/gumbel.py` - `_temperature_kernel`、`gumbel_sample`、`gumbel_noised_argmax`

[源码] `vllm/v1/worker/gpu/sample/thinking_budget.py` - `ThinkingBudgetState`

## 7.19 Grammar mask 的汇合点

结构化输出（如 JSON Schema 或正则约束）需要在采样前把违反语法的 token logit 屏蔽成 $-\infty$。`GPUModelRunner.sample_tokens(grammar_output)` 收到 EngineCore 传来的 `GrammarOutput` 后交给 `GPUModelRunner.sample()`，后者在调用 `Sampler` 前通过 `structured_outputs_worker.apply_grammar_bitmask` 就地改写 logits，从而把 CPU 语法计算与 GPU 模型前向重叠起来。

```mermaid
sequenceDiagram
    participant GPU as model forward
    participant G as grammar worker
    participant S as sampler
    GPU->>GPU: produce hidden states and logits
    G->>G: compute allowed-token bitmask
    GPU-->>S: ExecuteModelState
    G-->>S: GrammarOutput
    S->>S: apply_grammar_bitmask then sample
```

> **读图方法：** 左右两条线并行推进，直到采样前在 `S` 处汇合；`GrammarOutput` 并不进入模型前向，只在选 token 前最后一刻过滤候选。

当投机解码与结构化输出同时开启时，`DraftTokensHandler`（`vllm/v1/worker/gpu/spec_decode/utils.py`）按 `req_id` 独立管理待验证的 draft token：每步 `execute_model` 开头调用 `begin_step` 同步本步请求，`sample_tokens` 末尾通过 `set_draft_tokens` 写入新提案，请求完成或移除时调用 `discard` 清理，使多步流水（包括 PP）下各请求的 draft 与语法状态解耦，不再依赖整批数组的顺序对齐。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.sample_tokens`、`GPUModelRunner.sample`

[源码] `vllm/v1/worker/gpu/spec_decode/utils.py` - `DraftTokensHandler`

## 7.20 GPUModelRunner.sample_tokens 时间线

`GPUModelRunner.sample_tokens()` 是单步执行的收尾核心，按是否为 PP 最后一个 rank 分成两条路：

- **非末 PP rank：** 若启用了 PCP（Prefill Context Parallelism，预填充上下文并行，详见第 09 章），先切回 `pcp_manager.global_batch`。这不是让非末 rank 自己采样，而是让 `pp_handler.receive` 按全局请求顺序记账；随后登记侧流接收，乐观推进本地 `num_computed_tokens`，收集 KV/EC（Encoder Cache，多模态编码器缓存）connector 输出并返回 connector-only 输出。
- **末 PP rank（单卡与纯 TP 均走此路）：** 若启用 PCP，先 `restore_for_sampling()` 把 hidden states 收齐，并拿回带采样元数据的全局 `InputBatch`（`partition_batch` 不再为局部 batch 单独写 `logits_indices`，该字段仍通过 `dataclasses.replace` 继承全局值）。然后依次完成目标 token 采样、可选 PP 广播、prompt logprobs 计算、创建 `AsyncOutput` 启动异步 D2H 拷贝、收集本步 KV 传输结果、后处理更新持久请求状态（`postprocess_sampled`），以及可选的投机解码 draft 生成与广播。

```mermaid
flowchart TD
    TAKE["take and clear ExecuteModelState"] --> LAST{"last PP rank?"}
    LAST -->|no| RECV["PCP 时切回 global_batch，再 pp_handler.receive"]
    RECV --> LOCAL["update local num_computed_tokens"]
    LOCAL --> CONN["connector-only output"]
    LAST -->|yes| SAMPLE["PCP 时 restore_for_sampling，再 sample target tokens"]
    SAMPLE --> BC["pp_handler.broadcast (if PP)"]
    BC --> LP["prompt logprobs"]
    LP --> ASYNC["create AsyncOutput (start async D2H)"]
    ASYNC --> KVC["kv_connector.post_forward (defer_finalize if speculator)"]
    KVC --> POST["postprocess_sampled"]
    POST --> DRAFT["optional speculator.propose"]
    DRAFT --> DBC["pp_handler.broadcast_drafts (if num_spec_tokens > 0)"]
    DBC --> FIN["kv_connector.finalize_step (if deferred)"]
```

> **读图方法：** 第一遍只追右侧 `last PP rank` 主路径：重点留意 `SAMPLE → BC → LP` 的顺序执行，以及 `ASYNC` 排在 `POST` 和 `DRAFT` 之前（让采样结果的 D2H 拷贝与后面的状态更新、草稿生成并发重叠）；同时当有 speculator 时，KV 传输结果在 drafter 之前收集，保存收尾（`finalize_step`）推迟到 drafter 写完 KV 之后。

这里还有几个容易忽略的协作细节：

1. **无可用 draft 时整步跳过：** Scheduler 通过 `_drafts_unused` 检查每个被调度请求（如非末尾 prefill chunk 或本步必然触达 `max_tokens`）；若整批请求都用不上 draft，则在 `SchedulerOutput` 中置 `skip_drafts=True`。Runner 在 `execute_model` 中汇总该标志（多 DP 时需所有 DP rank 均跳过才生效），为真时把 `num_spec_tokens_to_schedule` 记为 `0`，跳过本步 draft 提案，同时关闭 PP 的 `broadcast_drafts` 与 `recv_drafts`。
2. **辅助输出交接：** 路由专家等辅助输出不再硬编码进 `ExecuteModelState`，而是由 `aux_output_connector` 在 `execute_model` 开头 `begin_step()`、在 `sample_tokens` 中 `prepare_output()` 产出 `pending_aux_output` 交给 `AsyncOutput`，等拷贝 event 完成后再组装进 `ModelRunnerOutput`。
3. **Drafter KV 写入同步：** 因为 `AsyncOutput` 的 D2H 拷贝排在 drafter 运行之前，如果 KV connector 声明 `requires_step_completion` 且存在 speculator，末尾会调用 `async_output.wait_for_stream(self.main_stream)` 确保输出交付前 drafter 的 KV 写入已完成。
4. **草稿可以提前停：** 自回归 drafter 可打开 `draft_early_exit`。drafter 在 GPU 上决定本步实际写出多少 draft；验证前 `_get_num_drafted_and_verified` 再用 `clamp_num_drafted` 把计数截到这份实际长度，后面没写的槽位不当作已提出的草稿。自适应验证（`AdaptiveVerificationManager`）则在 `gather_batch_req_state` 用 `get_num_tokens` 决定本步 token 数；非 PCP 路径上，`execute_model` 在 CUDA Graph dispatch 之后调用 `refill_draft_budget`，在已选定的图宽度内补回被裁掉的 draft。PCP 开启时跳过这次 refill，改由 `pcp_manager.get_num_tokens_for_dispatch` 给出 dispatch 宽度。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.sample_tokens`、`GPUModelRunner._get_num_drafted_and_verified`、`GPUModelRunner.gather_batch_req_state`

[源码] `vllm/v1/worker/gpu/spec_decode/draft_early_exit.py` - `DraftEarlyExit.clamp_num_drafted`

[源码] `vllm/v1/worker/gpu/pcp_manager.py` - `PCPManager.restore_for_sampling`、`PCPManager.global_batch`、`PCPManager.get_num_tokens_for_dispatch`

[源码] `vllm/v1/worker/gpu/async_utils.py` - `AsyncOutput`、`AsyncOutput.get_output`、`AsyncOutput.wait_for_stream`

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler._drafts_unused`

## 7.21 ModelRunnerOutput 与异步输出

`ModelRunnerOutput` 要跨进程序列化传回 Scheduler，因此源码原则是尽量使用 Python list 或 NumPy 紧凑结构，避免直接塞入昂贵的 `torch.Tensor`。主要字段如下：

| 字段 | 含义 |
|---|---|
| `req_ids` | 本步输出对应的请求 ID 顺序（Scheduler 通过 `enumerate(req_ids)` 建立索引） |
| `sampled_token_ids` | 二维变长 `list[list[int]]`，每条请求本步生成的 token 列表（投机/跳跃解码下各请求长度可不同） |
| `logprobs` / `prompt_logprobs_dict` | 可选采样与 prompt 对数概率（具体是 raw 还是 processed 由 `logprobs_mode` 决定） |
| `prompt_token_id_logprobs_dict` | 指定 prompt token IDs 的逐请求打分 |
| `kv_connector_output` / `ec_connector_output` | KV 与 encoder connector 的异步传输完成/失败状态 |
| `cudagraph_stats` | 可选 CUDA Graph 命中统计 |
| `aux_output_connector_output` | 辅助输出 connector 的逐请求结果 |
| `sampling_masks` | 配置 `return_sampling_mask` 时的采样掩码（`SamplingMaskLists.slice_request` 支持单请求多生成位置切片） |
| `num_drafted_tokens_per_req` / `num_verified_tokens_per_req` | 投机解码每请求提案与送入目标前向验证的 draft 数 |
| `iteration_records` | 已完成 GPU 计时的迭代记录 |

```mermaid
flowchart LR
    GPU["device sample tensors"] --> COPY["async D2H / to lists"]
    COPY --> MRO["ModelRunnerOutput"]
    MRO --> IPC["Executor response"]
    IPC --> SCH["Scheduler.update_from_output"]
```

> **读图方法：** 从左向右看 GPU 采样结果怎样穿过 D2H 与 IPC 回到 Scheduler。注意 zero-work、非末 PP rank 或 connector-only 路径返回空的 `sampled_token_ids` 完全合法，异常走独立的 failure 通道。

为了不让主机等待 D2H 拷贝拖慢下一轮 GPU 计算，`AsyncModelRunnerOutput.get_output()` 封装了延迟兑现契约：它阻塞到拷贝 event 完成并组装好 CPU 可读的 `ModelRunnerOutput`，且只能调用一次。在 `MultiprocExecutor` 异步调度模式下，`WorkerProc` 会把 `AsyncModelRunnerOutput` 交给专门的 `async_output_busy_loop` 后台线程去调用 `get_output()` 并直接入队到 `worker_response_mq`，让 Worker 主线程更早接收下一步 RPC：

```mermaid
sequenceDiagram
    participant Main as Worker main thread
    participant CUDA as main stream
    participant Copy as copy stream
    participant Out as async_output_busy_loop thread
    participant MQ as worker_response_mq
    Main->>CUDA: enqueue forward and sample
    CUDA-->>Copy: event dependency
    Copy->>Copy: non-blocking D2H
    Main-->>Out: put AsyncModelRunnerOutput
    Out->>Out: call get_output()
    Out->>MQ: enqueue ModelRunnerOutput
```

> **读图方法：** 重点看主线程、输出线程与回复队列的分工：收到 `AsyncModelRunnerOutput` 意味着 GPU 核函数已经入队、结果正在侧流拷回主机，绝不代表模型前向还没发生；后台线程拿到 CPU 可读结果后直接写入 `worker_response_mq`，不再折返 Worker 主线程。

[源码] `vllm/v1/outputs.py` - `ModelRunnerOutput`、`AsyncModelRunnerOutput`、`SamplingMaskLists`

[源码] `vllm/v1/executor/multiproc_executor.py` - `WorkerProc.async_output_busy_loop`

## 7.22 配置校验与 Runner 能力边界

> **本节先看：** 某些功能组合当前无法同时启用（例如 external launcher + PP，或部分 DBO 组合）。与其等到 GPU 跑起来再莫名崩溃，vLLM 在启动前设了三道清晰的校验关口：环境变量检查、`VllmConfig` 能力检查与 Worker Triton 检查。

```mermaid
flowchart TD
    ENV{"VLLM_USE_V2_MODEL_RUNNER env?"} -->|"unset"| CFG["VllmConfig.__post_init__"]
    ENV -->|"1"| WARN["warning: redundant"]
    WARN --> CFG
    ENV -->|"other value"| ERR0["ValueError: no longer supported"]
    CFG --> SC["_disable_cudagraphs_for_stock_torch_compile"]
    SC --> VAL["_validate_model_runner"]
    VAL --> UNS{"_get_model_runner_unsupported_features non-empty?"}
    UNS -->|yes| ERR1["ValueError: GPU model runner does not support ..."]
    UNS -->|no| CPUQ{"uses_standalone_cpu_model_runner?"}
    CPUQ -->|yes| CPUU{"standalone CPU unsupported non-empty?"}
    CPUU -->|yes| ERR2["ValueError: CPU model runner without Triton does not yet support ..."]
    CPUU -->|no| WK["Worker._validate_triton"]
    CPUQ -->|no| WK
    WK --> MK["_make_model_runner / CPUWorker.init_device"]
```

> **读图方法：** 从上向下走过三道关口的菱形闸门：所有校验都只有“放行”或“立即 `ValueError` 报错”两种结果，不会静默回退到其他 Runner；放行后 GPU 走 `_make_model_runner`，CPU 走 `CPUWorker.init_device` 构造对应 Runner。

三道校验关口分别落在：

1. **第一关：环境变量校验（`Platform.validate_environ`）。** 由 `EngineArgs` 在构建配置前调用。若用户仍设置历史变量 `VLLM_USE_V2_MODEL_RUNNER`，值为 `1` 时仅提示冗余警告，设为 `0` 等其他值直接抛出 `ValueError`；其他已移除或未知 `VLLM_*` 变量也在这里统一拦检。
2. **第二关：配置期组合校验（`VllmConfig.__post_init__`）。** 在 `VllmConfig.__post_init__` 中先调用 `_disable_cudagraphs_for_stock_torch_compile()`（使用原生 `STOCK_TORCH_COMPILE` 时将 `cudagraph_mode` 设为 `NONE` 并清空 capture sizes，详见第 08 章），**之后**再调用 `_validate_model_runner()` 做两项能力检查：
   - **GPU Runner 组合校验（`_get_model_runner_unsupported_features`）：** 拒绝 `external_launcher` 与 `pipeline_parallel_size > 1` 组合，以及开启双批重叠（`use_ubatching` / DBO）时由 `_get_dbo_unsupported_features` 检查的受限组合：LoRA、`PP > 1`、`prefill_context_parallel_size > 1`、encoder-decoder 模型、非 `all-reduce-overlap` 调度下的多模态模型、hybrid 模型、`PIECEWISE` CUDA Graph，以及 `is_mm_encoder_only`。注意多模态模型在 `dbo_schedule == "all-reduce-overlap"` 下现已允许，投机解码与 DCP 也不在禁用列表中。
   - **非 x86 无 Triton 的独立 CPU Runner 校验（`_get_standalone_cpu_model_runner_unsupported_features`）：** 仅当 `CpuPlatform.uses_standalone_cpu_model_runner()` 为真（即**非 x86 CPU 平台且无 Triton**）时触发，额外拒绝多模态 encoder-only、投机解码、prompt embeddings、diffusion、custom logits processors、DCP/PCP、batch-sharded sampling、microbatching、EPLB（Expert Parallelism Load Balancing，专家并行负载均衡）、routed-expert 辅助输出以及多模态 tower/connector LoRA。
3. **第三关：运行期 Worker Triton 校验（`Worker._validate_triton`）。** `Worker.__init__` 调用 `_validate_triton()`，在缺少 Triton 且 `uses_standalone_cpu_model_runner()` 为假时直接抛 `ValueError`（因此 GPU 平台和**无 Triton 的 x86 CPU 平台**都会在此处快速失败）。

投机解码的 speculator 构造同样采用声明式插件机制：`init_speculator()`（`vllm/v1/worker/gpu/spec_decode/__init__.py`）直接读取 `speculative_config.speculator_config.speculator_class` 限定名并反射实例化（仅当构造函数签名接收 `req_states` 时才传入 `RequestState`），未声明实现类则抛出 `NotImplementedError`。PCP+PP 与 Elastic EP 的分布式约束见第 09 章。

[源码] `vllm/platforms/interface.py` - `Platform.validate_environ`

[源码] `vllm/config/vllm.py` - `VllmConfig.__post_init__`、`_disable_cudagraphs_for_stock_torch_compile`、`_validate_model_runner`、`_get_model_runner_unsupported_features`、`_get_dbo_unsupported_features`、`_get_standalone_cpu_model_runner_unsupported_features`

[源码] `vllm/v1/worker/gpu/spec_decode/__init__.py` - `init_speculator`

[测试] `tests/test_config.py` - `test_model_runner_supports_speculative_method`、`test_model_runner_supports_custom_logits_processors`

### 7.22.1 投机解码扩展案例：XPress 与 FLy

> **本节先看：** 投机解码由“提出候选（proposer）”和“对照验证（rejection sampler）”两层组成。XPress 属于前者（怎样并行生成候选），FLy 属于后者（怎样决定何时截断拒绝）；新手第一遍阅读可先略过本小节，第二遍再当作 Runner 扩展点案例细读。草稿提前停止与自适应验证的主路径见 7.20。

#### XPress：固定步数 Jacobi 并行草稿

XPress 继承自 DFlash 族（`XPressSpeculator(DFlashSpeculator)`，位于 `vllm/v1/worker/gpu/spec_decode/xpress/speculator.py`）：每次对 `1 个已验证锚点 + N 个 draft 槽` 做一次主干前向（`_run_model`），再在 `_jacobi_refine` 中执行固定次数（`xpress_num_passes`，默认 6 轮）的 Jacobi 迭代细化 draft 槽（支持 `xpress_topc` 裁剪与可选 `acceptance_estimator` 置信度预测）。XPress 固定使用 fill-in 布局（槽 0 为锚点、槽 1..N 被预测），若配置 `sample_from_anchor=True` 则构造时直接抛 `ValueError`。

它也是 `init_speculator` 声明式扩展的典型例子：内置方法表无需新增 `"xpress"` 键，只要 draft 模型类（如 `Qwen3XPressForCausalLM`）声明 `speculator_config_class = XPressSpeculatorConfig`，`get_speculator_config_class()` 在确认它是当前 method 配置类的子类后便会自动采用，最终由 `init_speculator` 按 `XPressSpeculatorConfig.speculator_class` 完成实例化。

[源码] `vllm/v1/worker/gpu/spec_decode/xpress/speculator.py` - `XPressSpeculator`、`_generate_draft`、`_jacobi_refine`

[源码] `vllm/v1/worker/gpu/spec_decode/xpress/config.py` - `XPressSpeculatorConfig`

[源码] `vllm/v1/worker/gpu/spec_decode/speculator_config.py` - `get_speculator_config_class`

#### FLy：基于归一化 top-k 熵的延迟验证

标准投机解码遇到第一个不被 native 规则接受的 draft 位置就会立刻截断。将 `rejection_sample_method` 设为 `"fly"` 后，若在某个位置本该被拒绝，但目标模型在该位置对前 $k$ 个高分候选本身也举棋不定（熵高），且后续 `fly_window_size` 个 draft token 都能继续通过 native 验证，FLy 就会把这次拒绝**延迟确认**并最终一并接受。

衡量“是否举棋不定”的函数是 `compute_fly_entropy`（`vllm/v1/worker/gpu/spec_decode/fly.py`）。`rejection_sample()` 把经过 `apply_sampling_params` 处理后的 target logits 以 `from_logits=True` 传入：先取每行最大的 $k$ 个分数，**仅在这 $k$ 个候选上重新归一化成概率分布**，再把香农熵除以 $\ln k$，得到落在 $[0,1]$ 区间的**归一化 top-$k$ 熵**（当 $k \le 1$ 时退化为单一候选，直接返回 $0$）：

$$
\tilde{p}_i(x)=\frac{\exp(z_i)}{\sum_{j\in\operatorname{TopK}(z)}\exp(z_j)},\qquad \mathcal H(x)=-\frac{1}{\ln k}\sum_{i\in\operatorname{TopK}(z)}\tilde{p}_i(x)\,\ln\tilde{p}_i(x)
$$

**白话：** 只盯住目标模型最看好的前 $k$ 个词，把它们重新归一化成加和为 1 的小分布，再算熵并除以最大可能熵 $\ln k$。结果永远落在 $[0,1]$：接近 0 表示前 $k$ 个词里有一枝独秀、模型非常笃定；接近 1 表示前 $k$ 个词势均力敌、模型非常犹豫。除以 $\ln k$ 的好处是：无论 `fly_entropy_top_k` 设成 3 还是 8，阈值 `fly_entropy_threshold`（默认 `0.3`）都保持同一把尺子。

**其中：** $x$ 是该 draft 位置的输入上下文；$z_i$ 是该位置处理后的 target logit（shape `[vocab_size]`，无单位）；$k=\min(\mathtt{fly\_entropy\_top\_k},\lvert\mathcal V\rvert)$ 为参与计算的头部候选个数（默认 3，无单位，本章局部字母 $k$，区别于采样参数 $\mathrm{top\_k}$）；$\tilde{p}_i(x)$ 是在 top-$k$ 子集上重新归一化后的概率（无单位，满足 $\sum_{i\in\operatorname{TopK}}\tilde{p}_i(x)=1$；若以 `from_logits=False` 传入概率，则用 $\tilde{p}_i=p_i/\max(\sum_{j\in\operatorname{TopK}}p_j,\,10^{-12})$ 归一化）；$\mathcal H(x)\in[0,1]$ 无单位，遇到 $\tilde{p}_i=0$ 的项记作 $0$。

**怎么算出来：** `compute_fly_entropy` 分四步计算（`k=3` 时 $\ln 3\approx1.0986$）：

1. 取每行最大的 $k$ 个值 `top_values = torch.topk(values, k=top_k, dim=-1).values`（若 $k\le1$ 直接返回全 0）；
2. 在这 $k$ 个值内部重新归一化：`from_logits=True` 时做 `torch.softmax(top_values, dim=-1)`，否则按 top-$k$ 之和做除法；
3. 计算 $-\sum \tilde{p}_i\ln\tilde{p}_i$（$\tilde{p}_i=0$ 项置 0）；
4. 除以 $\ln k$ 缩放到 $[0,1]$。

算例（教学数字，$k=3$，$\ln 3\approx1.0986$）：

- **笃定分布：** top-3 概率为 $(0.98,\ 0.01,\ 0.01)$（总和已为 1），香农熵为 $-(0.98\ln 0.98 + 2\times0.01\ln 0.01)\approx 0.0198 + 0.0921 = 0.1119$，除以 $\ln 3$ 得 $\mathcal H(x)\approx 0.102 < 0.3$——模型非常确定，不推迟拒绝。
- **势均力敌：** 即使词表高达 $10^5$ 且全局均匀（每词原始概率 $10^{-5}$），取出 top-3 重新归一化后都是 $\tilde{p}=(\tfrac{1}{3},\tfrac{1}{3},\tfrac{1}{3})$，香农熵恰为 $\ln 3$，除以 $\ln 3$ 得 $\mathcal H(x)=1.000$——头部三者完全持平，达到上界 1。
- **从 logits 出发：** 4 个词的 logits 为 $z=(3,2,1,0)$，先截出前 3 个 $(3,2,1)$（第 4 个词 $0$ 不参与归一化），做 softmax（与 7.18 中 $(2,1,0)$ 仅差常数 1，softmax 平移不变）得 $\tilde{p}\approx(0.6652,\ 0.2447,\ 0.0900)$，香农熵按未舍入精度求和为 $0.2712+0.3445+0.2168\approx0.8324$（各项精确值为 $0.27116+0.34448+0.21676=0.83240$），归一化后 $\mathcal H(x)=0.8324/1.0986\approx0.758\ge0.3$——头部存在明显竞争，允许进入延迟窗口验证。

**核对：** 上述四步与 `vllm/v1/worker/gpu/spec_decode/fly.py` 中的 `compute_fly_entropy` 逐行对应；三个算例均可直接代入公式复算。

延迟窗口的执行逻辑在 `_rejection_kernel`（`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py`）：当位置 `i` 本该被 native 拒绝，且非 synthetic 模式、draft 有效且相关分数有限（`can_defer`）、后面还留得下完整窗口（`i + FLY_WINDOW_SIZE < num_draft_tokens`）、且 $\mathcal H(x)\ge\mathtt{fly\_entropy\_threshold}$ 时，内核记下 `pending_rejection = i` 并继续验证后续位置；若窗口内每步都通过 native 验证直至 `i - pending_rejection == FLY_WINDOW_SIZE`，就把整段（含位置 `i`）计入 `accepted_length`；中途任意一步失败则推迟作废，退回位置 `i` 截断。

**窗口小算例：** 设 `fly_window_size = 2`，本轮验证 4 个 draft token（位置 0–3）。位置 0 被 native 接受（`accepted_length = 1`）；位置 1 本该拒绝，但 $\mathcal H=0.758\ge0.3$ 且 `1 + 2 < 4`，于是记下 `pending_rejection = 1`；若位置 2 和 3 均被 native 接受，走到 `3 - 1 == 2` 时窗口闭合，`accepted_length` 升为 4；若位置 3 没通过，则推迟作废，仍停在 `accepted_length = 1`。

```mermaid
flowchart TB
    DRAFT["draft tokens"] --> RS["rejection_sample"]
    TGT["processed target logits"] --> ENT["compute_fly_entropy (normalized in 0..1)"]
    ENT --> RS
    RS --> N{"natively accepted?"}
    N -->|yes| ACC["extend accepted_length"]
    N -->|no| G{"H >= threshold and window fits?"}
    G -->|yes| DEF["set pending_rejection and defer"]
    G -->|no| REJ0["reject at current pos and stop"]
    DEF --> W{"all next W drafts natively accepted?"}
    W -->|yes| OK["accept deferred span"]
    W -->|no| REJ["roll back to pending_rejection and stop"]
```

> **读图方法：** 先追左侧“native 接受 → 延长 `accepted_length`”的标准路径，再看拒绝分支里多出的两道菱形：不满足推迟条件时在当前位置直接拒绝；满足条件后若后续窗口内某步失败，则回退到 `pending_rejection` 处截断停止。

配置约束要求 `num_speculative_tokens >= 2` 且 `fly_window_size < num_speculative_tokens`（未指定时默认取 `min(6, num_speculative_tokens - 1)`）。官方明确警示：FLy 是**有意有损**的近似验证策略，**不严格保持**目标模型分布，换取的是更高接受长度与吞吐。

[源码] `vllm/v1/worker/gpu/spec_decode/fly.py` - `compute_fly_entropy`

[源码] `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` - `rejection_sample`、`_rejection_kernel`

[源码] `vllm/config/speculative.py` - `rejection_sample_method`、`fly_window_size`、`fly_entropy_threshold`、`fly_entropy_top_k`

[设计] `docs/features/speculative_decoding/fly.md` - “FLy Verification”

## 7.23 一次完整 step

> **本节先看：** 下面把全章所有组件串回同一张端到端时序图。第一遍只从上向下追“普通文本生成”的完整一次迭代，把前面分散的知识点拼成整体。

```mermaid
sequenceDiagram
    participant EC as EngineCore
    participant S as Scheduler
    participant E as Executor
    participant W as Worker ranks
    participant R as Model Runner
    participant M as Model
    participant P as Sampler
    EC->>S: schedule()
    S-->>EC: SchedulerOutput
    EC->>E: execute_model(SchedulerOutput, non_block=True)
    E->>W: broadcast same step
    E-->>EC: Future
    EC->>S: get_grammar_bitmask()
    S-->>EC: GrammarOutput
    W->>R: execute_model(step, PP input)
    R->>R: update state and prepare tensors
    R->>M: forward under forward context
    M-->>R: hidden states / intermediates
    R-->>EC: return None via Worker / Executor
    EC->>E: sample_tokens(GrammarOutput)
    E->>W: broadcast sampling call
    W->>R: sample_tokens(grammar)
    R->>P: mask, process logits, and sample
    P-->>R: tokens and logprobs
    R-->>W: AsyncOutput or sync output
    W-->>E: selected rank reply
    E-->>EC: ModelRunnerOutput
    EC->>S: update_from_output()
    S->>S: append, finish, free, reschedule
```

> **读图方法：** 从左到右有七个参与者，从上到下恰好走完“调度 → 派发前向（同时算语法掩码） → 模型前向 → 派发采样 → 回收输出 → 调度结算”一个闭环。若某些路径（如零工作或 pooling）在 `execute_model` 已直接产出完整输出，EngineCore 不会再调 `sample_tokens`。

把整张图浓缩成五次语义转换，就是模型执行栈的本质：

```text
request policy
-> SchedulerOutput delta
-> per-rank execution command
-> flat GPU tensors and forward context
-> per-request sampled outputs (ModelRunnerOutput)
```

## 7.24 随书教学模型

> **本节先看：** 随书纯 Python 教学程序保留了本章的核心契约，不需要 GPU 就能在几毫秒内跑通并单步调试。

```bash
python3 examples/ch07_execution_pipeline.py
python3 -m unittest tests.test_ch07_execution_pipeline -v
```

`examples/ch07_execution_pipeline.py` 模拟了执行器与加载器分发、跨 Worker 广播与唯一回复 rank、持久请求槽位、抢占重入、非齐整（ragged）张量打平、`execute` 与 `sample` 临时状态交接、PP 中间张量传递，以及按序执行的采样流水线。注意一个小差异：为了在单元测试里把违反两阶段契约的错误立刻暴露出来，教学模拟器在未调用 `sample_tokens()` 时再次调用 `execute_model()` 会主动抛出 `RuntimeError`；而上游 `GPUModelRunner.execute_model()` 目前不会为此显式抛错，只会覆盖旧的 `execute_model_state`（见 7.16）。

```mermaid
flowchart LR
    REAL["real vLLM contracts"] --> MINI["teaching model"]
    MINI --> TEST["14 CPU unit tests"]
    TEST --> PROOF["shape / state / order invariants"]
    REAL -. "CUDA kernels omitted" .-> LIMIT["runtime boundary"]
```

> **读图方法：** 从左向右看教学模型的验证范围：它验证接口与状态不变量，虚线明确提醒它省略了真实 Transformer 算子、KV 显存池、CUDA stream、集合通信与 connector 数据面。

## 7.25 测试与实验

`tests/test_ch07_execution_pipeline.py` 的 14 个 CPU 单元测试覆盖：

- Executor、registry、loader 选择；
- ragged flatten、zero-work、preemption/re-add；
- execute 状态必须被消费（教学模拟器以 `RuntimeError` 强制拦截重复 `execute_model`）与 PP intermediate 传递；
- greedy、penalties、top-k 与 seeded sampling；
- 全 Worker 执行同一步与 selected-rank 唯一回复。

上游源码的对应测试锚点包括 `tests/distributed/test_multiproc_executor.py`、`tests/v1/worker/test_gpu_worker.py`、`tests/v1/worker/test_gpu_model_runner.py`、`tests/basic_correctness/models/test_basic_correctness.py` 与 `tests/test_config.py`。

完整的 GPU 分层验证协议见 `experiments/ch07-execution-pipeline.md`，按成本由低到高依次推进：

```mermaid
flowchart LR
    CPU["CPU contract tests"] --> CFG["config probes"]
    CFG --> SG["single-GPU trace"]
    SG --> CMP["golden-output regression"]
    CMP --> DIST["distributed trace"]
    DIST --> PROF["performance attribution"]
```

> **读图方法：** 从左向右逐步提高验证成本，先确保单机契约和配置无误，再进多卡与性能归因。测性能时必须把 request update、input prepare、forward、sampling、D2H、RPC 和 Scheduler update 拆开记录，不能把端到端 step 延迟笼统称作 kernel time。

## 7.26 常见误解修正

> **本节先看：** 下面把初学者在执行栈中最容易踩的坑集中纠偏，读完后可对照检验自己的理解。

1. **Executor 负责跑模型计算。** 错。Executor 只编排 Worker 和 RPC；真正组织设备计算的是 Runner 与 Model。
2. **UniProc 模式没有 Worker。** 错。它照样创建 `WorkerWrapperBase` 和 GPU Worker，只是不走跨进程队列。
3. **只有 `output_rank` 会执行前向。** 错。所有参与 rank 都必须执行计算和集合通信，`output_rank` 只决定谁把结果发回 Executor。
4. **`rpc_rank`、global `rank`、`local_rank` 永远相等。** 错。它们分别对应 RPC 列表下标、分布式全局编号与本机设备坐标。
5. **模型类就是 loader。** 错。`ModelRegistry` 决定用哪个 Python 类，`load_format` 决定用哪个 loader 读权重，二者正交。
6. **TP 下每张卡先完整加载整个模型再切分。** 错。本地参数按分片尺寸建好，由分片感知 `weight_loader` 直接填充本卡 shard。
7. **`gpu_memory_utilization` 划出的显存全归 KV Cache。** 错。必须先扣除非 KV 占用峰值与生效的 CUDA Graph 估算（或开启可扩展 KV Cache 时按实测剩余显存定容）。
8. **`profile_run()` 是性能 benchmark。** 错。它只用于容量规划与触发首次编译。
9. **一个 `batch_size` 就能描述全部首维。** 错。请求数、展平 token 数、logits 行数与最终生成 token 数是四个不同的数。
10. **模型的全部输入都在 `forward()` 参数签名里。** 错。attention metadata 等运行期上下文经 `set_forward_context` 传入。
11. **非末 PP rank 也要采样。** 错。它只向下一 stage 传递 `IntermediateTensors`，采样只在末 rank 发生，再由 `PPHandler` 广播回传。
12. **`execute_model()` 返回 `None` 代表执行失败。** 错。正常两阶段文本生成就是返回 `None`，紧接着调用 `sample_tokens()`。
13. **Sampling 就是取 argmax。** 错。模型屏蔽词、grammar bitmask、bias、penalties、thinking budget、temperature、top-k/top-p 与 Gumbel 噪声都会改变结果。
14. **返回 `AsyncModelRunnerOutput` 说明 GPU 还没开始前向。** 错。通常只是主机可读的 D2H 拷贝仍在侧流进行中。
15. **旧文章提到的 MRV1 和 MRV2 在当前代码中并存并会自动回退。** 错。早期的 MRV1 已经移除，当前 vLLM 只有统一的 `GPUModelRunner`（旧文常称 MRV2），不支持的功能组合会由 `_validate_model_runner` 直接抛 `ValueError`，不会回退。
16. **空的 `ModelRunnerOutput` 一定是异常。** 错。zero-work、connector-only 或非末 PP rank 都可以合法返回空输出。

## 7.27 源码追踪练习

> **本节先看：** 这些练习留作第二遍精读源码时动手验证，每一题都对应一条真实调用链。

1. 从 `MultiprocExecutor.execute_model()` 追到 `WorkerProc._execute_worker_rpc`，验证广播与唯一回复为什么是两件独立的事，并定位启用 `kv_output_aggregator` 时 `output_rank` 的变化。
2. 沿 `Worker.init_device()` 画出分布式初始化、cuBLAS 预热、`MemorySnapshot`、workspace 与 Runner 构造的先后顺序，再对比 `Qwen3ForCausalLM` 与 `LlamaForCausalLM` 经 `ModelRegistry.resolve_model_cls` 到 `load_weights()` 的路径差异。
3. 假设 $M_{\mathrm{req}}=70\ \mathrm{GiB}$、$M_{\mathrm{nonKV}}=18\ \mathrm{GiB}$、$M_{\mathrm{graph}}=3\ \mathrm{GiB}$，手算 $M_{\mathrm{KV}}$；再对 3 个请求分别调度 4、1、2 个 token，写出对应的 flat `input_ids`、`positions`、`query_start_loc` 与 `logits_indices`。
4. 追一遍 PP 下 `Worker.execute_model()` 调用 `PPTransport.wait_sends`、`recv`、`send` 以及 `PPHandler` 侧流广播的完整路径，并核对 CUDA Copy Engine 与 ROCm SDMA 在广播与跨节点上的差异。
5. 对照 `GPUModelRunner.sample()` 与 `Sampler.apply_sampling_params()`，列出 `masked_token_ids`、grammar bitmask、penalties、thinking budget、temperature 和 top-k/top-p 的精确顺序，再阅读 `_get_model_runner_unsupported_features()` 构造一个会在配置阶段立刻抛 `ValueError` 的组合。

## 7.28 设计题

> **本节先看：** 下面这些问题没有唯一标准代码，用来检验你是否理解执行栈背后的工程取舍。

1. 如果 TP 下每个 rank 都把完整 `ModelRunnerOutput` 回传给 Executor，会引入哪些无效开销？在什么情况下却必须收集所有 rank 的回复？
2. 持久槽位（permanent rows）免去了每步搬动状态，但按 `max_num_seqs` 预分配带来什么显存权衡？为什么 `all_token_ids` 默认放在 UVA 而非 GPU，又在什么投机解码条件下会搬回 GPU？
3. 如果把 grammar mask 完全搬到 GPU 上算，是否就能彻底取消 `execute_model` / `sample_tokens` 两阶段接口？如果未来允许多个 step 的 `ExecuteModelState` 同时在途，应如何避免跨步串数据？
4. `UvaBufferPool` 用轮转多槽复用 pinned 内存，它的深度 `max_concurrency` 如果小于引擎最大在途批次数会发生什么数据竞争？
5. 如何为 `Sampler` 设计一套可重复的 golden-output 回归测试（固定 seed 与已知 logits），在不依赖对照实现的情况下验证 logits 处理顺序与采样正确性？

## 7.29 调试清单

> **本节先看：** 线上或本地遇到卡死、OOM 或生成乱码时，按下面由粗到细的排查顺序缩小定位范围，最后再钻进具体 kernel。

1. 固定 commit、Executor backend 与关键启动参数。
2. 核对每个进程的 `rpc_rank`、global `rank`、`local_rank`、可见设备与并行组。
3. 确认所有参与 rank 收到了同一个 logical step（排查 collective 卡死）。
4. 区分 `output_rank` 与 PP last rank。
5. 验证 `MemorySnapshot` 确实发生在通信与 cuBLAS 初始化之后。
6. 拆开权重、瞬时激活峰值、CUDA Graph 池与 KV 显存四笔账。
7. 检查持久行号 `req_id_to_index` 与本轮映射 `idx_mapping` 是否一致。
8. 手算最小 batch 的 `input_ids`、`positions`、`query_start_loc`、`block_tables` 与 `slot_mappings`。
9. 确认 `forward context` 与当前模型前向属于同一步。
10. PP 下检查 `PPTransport` 类型、`IntermediateTensors` 的键/shape/dtype 及上一轮 `wait_sends()`。
11. 确认上一步 `ExecuteModelState` 已被 `sample_tokens` 消费清空。
12. 先用 greedy、关闭投机解码与结构化输出缩小采样问题。
13. 分段对比 raw logits、masked/processed logits 与最终采样 token。
14. 将 GPU 计算、D2H 拷贝与 CPU 输出序列化分开计时。
15. 以上全部排除后，再进入具体算子 kernel 或 NCCL trace。

```mermaid
flowchart TD
    BAD["hang, OOM, or wrong token"] --> CFG["config and validation gates"]
    CFG --> RANK["rank and device mapping"]
    RANK --> RPC["same step across ranks"]
    RPC --> MEM["memory accounting"]
    MEM --> STATE["persistent / step rows"]
    STATE --> INPUT["inputs and metadata"]
    INPUT --> PP["PP transport and collectives"]
    PP --> SAMPLE["sampling pipeline"]
    SAMPLE --> COPY["D2H and output"]
    COPY --> KERNEL["kernel / NCCL trace"]
```

> **读图方法：** 从上向下逐级排除问题，越靠上的检查成本越低、收益越大，避免一上来就扎进底层 kernel trace。

## 7.30 本章源码索引

> **本节先看：** 本节按模块汇总本章涉及的全部核心源码路径与关键符号，方便边读边跳转查阅。

### Executor 与 Worker

以下文件覆盖 Executor 选型、进程广播、Worker 生命周期、PP 传输与显存预算计算：

- `vllm/v1/executor/abstract.py`：`Executor`、`get_class`、`collective_rpc`、`execute_model`、`sample_tokens`。
- `vllm/v1/executor/uniproc_executor.py`：`UniProcExecutor`、`AsyncOutputFuture`、`ExecutorWithExternalLauncher`。
- `vllm/v1/executor/multiproc_executor.py`：`MultiprocExecutor`、`collective_rpc`、`WorkerProc`、`async_output_busy_loop`。
- `vllm/v1/executor/ray_executor_v2.py`：`RayExecutorV2`、`RayWorkerProc`。
- `vllm/v1/worker/worker_base.py`：`WorkerBase`、`WorkerWrapperBase`。
- `vllm/v1/worker/gpu_worker.py`：`Worker`、`_validate_triton`、`init_device`、`_init_workspace_and_model_runner`、`_make_model_runner`、`load_model`、`determine_available_memory`、`initialize_from_config`、`compile_or_warm_up_model`、`execute_model`、`sample_tokens`。
- `vllm/distributed/pp_transport/__init__.py`、`vllm/distributed/pp_transport/copy_engine.py`：`PPTransport`、`NcclTransport`、`CopyEngineTransport`、`AsyncIntermediateTensors`、`create_pp_transport`。
- `vllm/v1/worker/utils.py`：`request_memory`、`AttentionGroup`。
- `vllm/utils/watch_dog.py`、`vllm/config/watchdog_config.py`：`ThreadedWatchDog`、`WatchdogConfig`。
- `vllm/v1/engine/core.py`：`EngineCore._initialize_kv_caches`。

### Model 与权重

以下文件覆盖架构解析、模型实例化与分片权重加载：

- `vllm/model_executor/model_loader/__init__.py`：`get_model_loader`、`get_model`、`register_model_loader`。
- `vllm/model_executor/model_loader/utils.py`：`get_model_architecture`、`initialize_model`、`process_weights_after_loading`。
- `vllm/model_executor/model_loader/default_loader.py`：`DefaultModelLoader`、`get_all_weights`、`load_weights`。
- `vllm/model_executor/models/registry.py`：`_ModelRegistry`、`resolve_model_cls`。
- `vllm/model_executor/models/qwen3.py`、`vllm/model_executor/models/llama.py`、`vllm/model_executor/models/transformers/causal.py`：原生模型类与 Transformers modeling backend 的 `load_weights`。

### Runner、Sampling 与输出

以下文件覆盖持久批状态、UVA 增量写、采样流水线、输出结构、配置校验与投机解码扩展：

- `vllm/v1/worker/gpu/model_runner.py`：`GPUModelRunner`、`ExecuteModelState`、`execute_model`、`sample`、`sample_tokens`。
- `vllm/v1/worker/gpu/input_batch.py`、`vllm/v1/worker/gpu/states.py`：`InputBatch`、`RequestState`、`apply_staged_writes`。
- `vllm/v1/worker/gpu/buffer_utils.py`、`vllm/v1/worker/gpu/block_table.py`：`UvaBuffer`、`NonUvaBuffer`、`UvaBufferPool`、`StagedWriteTensor`、`FusedStagedWriter`、`BlockTables`。
- `vllm/v1/worker/gpu/pp_utils.py`：`PPHandler`。
- `vllm/v1/worker/gpu/mm/encoder_cache.py`：`EncoderCache.update_encoder_inputs`。
- `vllm/v1/worker/gpu/sample/sampler.py`、`vllm/v1/worker/gpu/sample/gumbel.py`、`vllm/v1/worker/gpu/sample/thinking_budget.py`：`Sampler`、`apply_sampling_params`、`gumbel_sample`、`ThinkingBudgetState`。
- `vllm/v1/worker/gpu/async_utils.py`：`AsyncOutput`。
- `vllm/v1/outputs.py`、`vllm/sequence.py`：`ModelRunnerOutput`、`AsyncModelRunnerOutput`、`SamplingMaskLists`、`IntermediateTensors`。
- `vllm/config/vllm.py`、`vllm/platforms/interface.py`：`_validate_model_runner`、`_get_model_runner_unsupported_features`、`Platform.validate_environ`。
- `vllm/v1/worker/gpu/spec_decode/__init__.py`、`vllm/v1/worker/gpu/spec_decode/speculator_config.py`、`vllm/v1/worker/gpu/spec_decode/utils.py`、`vllm/v1/worker/gpu/spec_decode/draft_early_exit.py`：投机解码插件化构造、`DraftTokensHandler` 与 `DraftEarlyExit`。
- `vllm/v1/worker/gpu/spec_decode/fly.py`、`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py`、`vllm/v1/worker/gpu/spec_decode/xpress/speculator.py`、`vllm/v1/worker/gpu/spec_decode/xpress/config.py`、`vllm/config/speculative.py`：XPress 与 FLy。
- `docs/design/model_runner_v2.md`、`docs/features/speculative_decoding/fly.md`：Runner 与 FLy 官方设计文档。

## 7.31 与前后章节的接口

> **本节先看：** 下图展示第 07 章在全书知识图谱中的承上启下位置。

```mermaid
flowchart LR
    C4["第04章：调度决策 schedule"] --> C7["第07章：模型执行栈 execute"]
    C5["第05章：KV 所有权 own KV"] --> C7
    C6["第06章：KV 寻址 address KV"] --> C7
    C7 --> C8["第08章：编译与 CUDA Graph"]
    C7 --> C9["第09章：多卡分布式"]
    C8 --> C10["第10章：实验与优化"]
    C9 --> C10
```

> **读图方法：** 从左向右看：第 04–06 章产出调度决策与 KV 寻址规则，第 07 章把它们装进完整的单步执行栈，第 08 章在此基础上展开异步调度、编译与 CUDA Graph，第 09 章展开多卡通信拓扑，第 10 章对各阶段耗时做实验测量。

## 本章小结

一次模型 step 的稳定心智模型可以浓缩为 12 句话：

1. Scheduler 生成增量 `SchedulerOutput`；
2. Executor 向全部参与 Worker 广播命令，默认只收集 `output_rank` 的回复；
3. Worker 管好设备与分布式环境，并在通信与 cuBLAS 初始化之后拍摄显存快照；
4. `ModelRegistry` 解析模型类，loader 负责读权重，分片感知 `weight_loader` 填充本地参数；
5. KV 显存预算由 $M_{\mathrm{req}}$ 扣除非 KV 峰值与生效的 CUDA Graph 估算得到（可扩展 KV Cache 则在 warmup 后按实测显存定容）；
6. `GPUModelRunner` 用固定持久槽位 + `idx_mapping` gather + UVA 轮转增量写维护活跃请求状态；
7. 请求切片被展平成一维 ragged batch（`input_ids`、`positions`、`query_start_loc`）；
8. `set_forward_context` 把 attention metadata 等运行期上下文递给底层模型层；
9. PP 下由 `PPTransport`（`CopyEngineTransport` 或 `NcclTransport`）接力传输 `IntermediateTensors`，末 rank 采样后由 `PPHandler` 侧流广播回传；
10. `execute_model()` 与 `sample_tokens()` 通过 `ExecuteModelState` 交接，使模型前向与语法掩码计算并行重叠；
11. Sampling 按模型屏蔽、grammar mask、bias/penalties/bad words/custom、thinking budget、temperature、min-p、top-k/top-p 与 Gumbel/融合采样固定顺序推进；
12. `AsyncOutput` 在侧流重叠 D2H 拷贝，最终以 `ModelRunnerOutput` 回到 Scheduler 完成闭环。

本章正文、图示、随书教学模型、实验协议和 14 个 CPU 契约测试已完成，`content_complete=true`。当前机器无可用 NVIDIA GPU runtime，未执行真实模型加载、NCCL/PP、CUDA 显存 profiling 与异步 D2H trace，因此 `runtime_verified=false`，状态保持 `draft`。

## 第一遍自检

先用自己的话回答下面三个问题，再展开线索核对。前面的源码追踪练习和设计题留作第二遍精读时完成。

1. `execute_model()` 返回 `None`，下一步应怎样判断这是正常两阶段执行还是出错了？
2. 某个 TP rank 不负责回传结果，能否让它跳过本步模型前向？
3. 为什么 GPU Worker 在 `init_device()` 里必须先初始化分布式通信组和 cuBLAS/cuBLASLt 句柄，之后才拍摄 `MemorySnapshot`？

<details>
<summary>答题线索</summary>

1. 先按两阶段契约调用 `sample_tokens()`，检查待采样状态与执行异常；在正常文本生成路径下，返回 `None` 本身就是把前向与采样解耦的预期行为，不能单凭 `None` 断定失败。
2. 不能。回复选择与计算参与是两回事；非回复 rank 仍必须运行分片计算并参与 TP 集合通信，否则其余 rank 会永久阻塞。
3. NCCL 通信缓冲区与 cuBLAS/cuBLASLt 句柄直接向 CUDA 驱动申请显存，PyTorch 缓存分配器感知不到也不会自动回收；若先拍快照再初始化，会把这部分本该扣除的基线占用误算进可用 KV 显存，进而导致后续分配或运行期 OOM。

</details>
