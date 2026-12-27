---
title: "第03章 Engine 与 EngineCore"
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
scope: "V1 Engine 前后端边界、EngineCore 生命周期、主循环、批队列与 IPC"
prerequisites:
  - 第02章
---

# 第03章 Engine 与 EngineCore

> Engine 如何把持续到来的请求，变成一轮轮可执行、可取消、可排空的 GPU 工作？

## 本章定位

第 02 章沿着一次请求走完了端到端路径。本章聚焦中间的控制面：

```text
LLMEngine / AsyncLLM
        <-> EngineCoreClient
        <-> EngineCore / EngineCoreProc
        <-> Scheduler + Executor
```

这一层不做 Transformer 数学，也不把 token 拼成最终文本；它负责配置汇合、前后端隔离、
主循环推进、取消竞态、多 batch 在途以及故障与退出传播。

本章绑定源码 revision `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`（vLLM `main`，提交日期
2026-12-25）。文中区分：

- **源码事实**：可在固定 revision 的实现或测试中直接定位。
- **设计含义**：由多处源码事实推导出的工程解释。
- **教学模型**：随书最小实现，只验证控制流，不等价于完整 vLLM。

## 阅读目标

读完本章后，你应该能够：

1. 区分 `LLMEngine`、`AsyncLLM`、`EngineCoreClient`、`EngineCore` 和 `EngineCoreProc`。
2. 解释 `EngineArgs -> VllmConfig -> Executor -> EngineCore` 初始化链，以及启动后为何还要回写配置。
3. 根据 multiprocessing、asyncio 和 data parallel 配置判断 client 类型。
4. 逐步解释 `EngineCore.step()` 的 schedule、execute、wait/sample、abort、update。
5. 说明 `non_block=True` 为何不等于调用者不阻塞，以及 `_wait_for_output()` 在等待期间做什么。
6. 画出 input thread、busy loop、output thread 的协作关系，以及两跳通信各自的通道。
7. 解释 batch queue 的 FIFO 结算与 `async_scheduling_depth` 容量规则。
8. 区分 abort、pause、sleep、shutdown、executor failure 以及 `/health` 与 `/health_generate`。
9. 说明 Ray `EngineCoreActor` 复用了什么，又替换了什么。

## 如何阅读本章

初读 vLLM 最容易被一堆带 “Engine” 的类名绕晕。可以先借一个餐厅分工建立全局画面：

- **前端（`LLMEngine` / `AsyncLLM`）像接待台**：接单、分词、把结果拼回给用户。
- **客户端（`EngineCoreClient`）像传话员**：同进程时直接递交，多进程时经 ZMQ（ZeroMQ，轻量级消息通信库）跨进程收发。
- **内核（`EngineCore` / `EngineCoreProc`）像主控台**：循环做三件事——收新请求、问 Scheduler 这轮算什么、派给 Executor 并结算结果。
- **执行层（`Executor` / `Worker`）像 GPU 后厨**：加载权重、分配显存并跑模型前向。

类比只帮助先看清职责边界；进程隔离、异步 `Future`、背压和故障传播仍要回到各节源码。

读队列与状态机代码时，建议在纸上画三栏：**新输入、在途 batch、已返回结果**，每次看到
enqueue、schedule 或 update 就把对象在三栏间挪动。另外记住四个高频词：`Future` 是取货凭证，
拿到它不代表结果已算好；`FIFO` 是先进先出；`IPC` 是进程间通信；`RPC` 是跨边界请求对方调用方法。

**第一遍走法：** 读 3.1、3.3–3.5、3.8–3.11，再运行 3.18；配置回写、pause、看门狗和 Ray 留作第二遍。
**停下来想：** 前端 `LLMEngine.step()` 正在等结果时，后端还能继续算吗？默认 `SyncMPClient` 可以（后台有独立 busy loop），`InprocClient` 则由同一调用链逐步推进。

## 3.1 Engine 不是 EngineCore

源码里五个带 “Engine” 的核心类名字相近，但职责分层非常清楚：

| 组件 | 面向谁 | 持有的核心状态 | 不负责什么 |
|---|---|---|---|
| `LLMEngine` | 同步离线调用者 | Renderer、输入/输出处理器、client | 不直接运行 Scheduler 算法 |
| `AsyncLLM` | 在线 asyncio 服务 | collector、output handler、client | 不直接轮询 ZMQ socket |
| `EngineCoreClient` | Engine 前端 | IPC、进程管理、输出接收、utility RPC | 不决定本轮算哪些 token |
| `EngineCore` | 控制面内核 | Scheduler、Executor、KV 配置、batch queue | 不做 tokenization、SSE（Server-Sent Events，服务端向客户端单向推送流式文本的 HTTP 协议） |
| `EngineCoreProc` | 多进程运行壳 | ZMQ 线程、队列、busy loop、shutdown state | 不替代 EngineCore 算法 |

```mermaid
flowchart LR
    subgraph Frontend[前端进程]
        API[Python API / HTTP]
        FE[LLMEngine 或 AsyncLLM]
        IP[InputProcessor]
        OP[OutputProcessor]
        CL[EngineCoreClient]
        API --> FE
        FE --> IP
        OP --> FE
        FE <--> CL
    end
    subgraph CoreSide[EngineCore 所在进程]
        PROC[EngineCoreProc 可选]
        CORE[EngineCore]
        SCH[Scheduler]
        EX[Executor]
        PROC --> CORE
        CORE <--> SCH
        CORE <--> EX
    end
    CL <-->|多进程: ZMQ| PROC
    CL -. in-process .-> CORE
```

> **读图方法：** 从左向右看清进程边界。左边都在前端进程，管协议、分词和输出拼装；右边在内核侧，管调度和执行。实线 `ZMQ` 是多进程默认路径；虚线 `in-process` 表示同进程直调，没有 `EngineCoreProc`。

**源码事实：** `LLMEngine` 的类注释写着 “Legacy LLMEngine for backwards compatibility”。
这里 Legacy 指同步兼容门面，**不是**旧 V0 内核——它内部依然创建 V1 的 `InputProcessor`、
`OutputProcessor` 和 `EngineCoreClient`。

### 3.1.1 在线路径为什么把 EngineCore 放在独立进程？

把 Scheduler 循环塞进 `asyncio.create_task()` 并不会让同步 CPU 调度自动让出事件循环。
拆成前端进程和 EngineCore 进程后，两侧可以独立推进，也在 CPython GIL（Global Interpreter Lock，全局解释器锁）环境下减少互相抢锁。
**推断：** 这是进程隔离的工程动机；具体吞吐与延迟收益仍需实测。离线调试则仍保留同进程的 `InprocClient`。

进程隔离同时划出了故障边界，但**不等于自动重启恢复**。`MPClient.start_engine_core_monitor()`
发现内核意外退出后，会标记 `engine_dead` 并触发清理，后续调用抛 `EngineDeadError`。
API 层可向新请求报错（已开始推送的 SSE 无法再把状态码改回 500），而默认错误处理
`terminate_if_errored()` 会置 `server.should_exit = True` 让服务退出，而不是原地重建引擎。

[源码] `vllm/v1/engine/core_client.py` - `MPClient.start_engine_core_monitor`

[源码] `vllm/entrypoints/serve/exception_handling/handlers/vllm_error.py` - `engine_error_handler`

[源码] `vllm/entrypoints/launchers/launcher.py` - `terminate_if_errored`

## 3.2 配置对象怎样诞生

CLI 和 Python 入口有几百个零散参数，内核不可能层层透传。`EngineArgs.create_engine_config()`
把它们收敛成一个结构化的 `VllmConfig` 聚合对象。

### 3.2.1 不是把字典塞进 dataclass

`create_engine_config()` 按顺序做五件事：调用 platform 预注册参数并校验环境变量 -> 构造
`ModelConfig` 推导模型元数据 -> 构造各领域子配置 -> 按硬件和 usage context 补默认值 ->
构造 `VllmConfig` 并在 `__post_init__()` 中执行跨配置一致性检查。

```mermaid
flowchart TB
    A[CLI / Python EngineArgs] --> P[platform 预处理与环境校验]
    P --> M[ModelConfig]
    M --> D[推导默认值]
    D --> C1[CacheConfig]
    D --> C2[ParallelConfig]
    D --> C3[SchedulerConfig]
    D --> C4[CompilationConfig]
    D --> C5[其他子配置]
    C1 --> V[VllmConfig]
    C2 --> V
    C3 --> V
    C4 --> V
    C5 --> V
    V --> X[__post_init__ 跨配置校验]
```

> **读图方法：** 从上向下看参数怎样收敛：散落参数先经 platform 和模型元数据归一化，再按领域分组装入 `VllmConfig`，最后由 `__post_init__` 拦截不兼容的功能组合。

| 子配置 | 主要回答的问题 |
|---|---|
| `ModelConfig` | 加载什么模型、长度上限和架构是什么 |
| `CacheConfig` | KV 占多少显存、block 多大、是否 prefix cache |
| `ParallelConfig` | TP/PP/DP/EP 等并行拓扑如何组织 |
| `SchedulerConfig` | 每步最多多少请求和 token、异步调度深度是多少 |
| `CompilationConfig` | eager、compile、CUDA Graph 如何配置 |
| `ObservabilityConfig` | trace、metrics 和迭代详情如何采集 |

[源码] `vllm/engine/arg_utils.py` - `EngineArgs.create_engine_config`

[源码] `vllm/config/vllm.py` - `VllmConfig.__post_init__`

### 3.2.2 启动后配置还会回写

前端创建 `VllmConfig` 时模型还没上 GPU，根本不知道最终还剩多少显存给 KV cache。因此
`EngineCore._initialize_kv_caches()` 实测显存后，可能因 auto-fit 缩小 `max_model_len`，并触发两路回写：

- **向 Worker / Speculator 回写**：若 auto-fit 改小了 `max_model_len`，EngineCore 调用
  `collective_rpc("update_max_model_len", ...)` 同步到 Worker -> `GPUModelRunner.update_max_model_len()`
  -> `speculator.update_max_model_len()`。在 `DraftModelSpeculator` 里，除了动态读取配置属性外，
  还会对 CUDA Graph 使用的 GPU 标量 `max_model_len_gpu` 执行 `fill_`——因为若启用可扩展 KV 缓存（`extensible_kv_cache`），`max_model_len` 在 warmup 与 CUDA Graph capture 之后还可能发生第二次缩小（见 3.6.2 与第 08 章），原位更新标量即可保证 graph replay 同样生效。
- **向前端回写**：多进程下 `EngineCoreProc._make_ready_response()` 发送 `EngineCoreReadyResponse`，
  把定稿的 `max_model_len`、`num_gpu_blocks`、`block_size`、`mamba_block_size`（Mamba 为状态空间模型架构，其缓存块大小独立于标准 Attention）、
  `effective_attention_block_size` 及并行/协调器信息回传给 `MPClient._apply_ready_response()`。
  其中 `effective_attention_block_size` 取自 Scheduler 中所有 `FullAttentionManager` 的 block size 集合：
  仅当恰好一致时给整数，否则为 `None`（`None` 不表示“没有 KV cache”）。

```mermaid
sequenceDiagram
    participant F as Frontend
    participant C as MPClient
    participant E as EngineCoreProc
    participant W as Executor / Worker
    F->>C: 初始 VllmConfig
    C->>E: 启动并握手
    E->>W: 加载模型 / profile memory
    W-->>E: available GPU memory
    E->>E: 规划 KVCacheConfig 与 auto-fit
    opt max_model_len 被 auto-fit 缩小
        E->>W: collective_rpc update_max_model_len
    end
    E-->>C: EngineCoreReadyResponse
    C->>F: 回写最终容量字段
```

> **读图方法：** 从上到下看一次配置定稿。第一遍走主线：前端交出初始配置，内核测完显存后用 `EngineCoreReadyResponse` 回写最终容量；第二遍看中间的 `opt` 分支，auto-fit 缩小时还会先同步给 Worker。记住：“配置已构造”不等于“容量已定值”。

[源码] `vllm/v1/engine/core.py` - `EngineCore._initialize_kv_caches`、`_initialize_effective_attention_block_size`、`EngineCoreProc._make_ready_response`

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.update_max_model_len`

[源码] `vllm/v1/worker/gpu/spec_decode/speculator.py` - `DraftModelSpeculator.update_max_model_len`

[源码] `vllm/v1/engine/core_client.py` - `MPClient._apply_ready_response`

[源码] `vllm/v1/engine/__init__.py` - `EngineCoreReadyResponse`

## 3.3 两个前端门面怎样驱动内核

离线脚本习惯同步循环拉结果，在线服务需要成百上千条协程并发等自己的流。vLLM 为此提供
`LLMEngine` 和 `AsyncLLM` 两个前端门面。

### 3.3.1 同步 `LLMEngine`

调用线程自己循环拉取输出；在默认多进程下，后台 EngineCore 独立推进计算：

```text
add_request(...)
while has_unfinished_requests():
    outputs = llm_engine.step()
```

`LLMEngine.step()` 不做模型推理，只做四步：

1. 调用 `engine_core.get_output()` 拿到 `EngineCoreOutputs`（`InprocClient` 直接推进 `step_fn()`，`SyncMPClient` 阻塞等本地 `outputs_queue`）。
2. 交给 `OutputProcessor.process_outputs()` 组装用户输出（若带 `mm_cache_miss_hashes` 则同步失效本地多模态缓存）。
3. 将命中 stop string 等前端终止条件的 `reqs_to_abort` 发回内核。
4. 记录 scheduler 与 iteration 统计指标。

```mermaid
sequenceDiagram
    participant U as Offline loop
    participant L as LLMEngine.step
    participant C as EngineCoreClient
    participant O as OutputProcessor
    U->>L: step()
    L->>C: get_output()
    C-->>L: EngineCoreOutputs
    L->>O: process_outputs(...)
    O-->>L: RequestOutputs + reqs_to_abort
    L->>C: abort_requests(reqs_to_abort)
    L-->>U: RequestOutput list
```

> **读图方法：** 从上到下追踪同步前端的一轮 `step()`：它只负责从 client 取结果、交给 `OutputProcessor` 转文本、再把前端触发的取消送回内核，不触碰 Scheduler。

[源码] `vllm/v1/engine/llm_engine.py` - `LLMEngine.from_engine_args`、`LLMEngine.step`

### 3.3.2 异步 `AsyncLLM`

在线服务不能让每个 HTTP 协程各自去拉全局输出。`AsyncLLM` 采用“唯一后台分拣员 + 每请求独立收件箱”：

- `generate()` 为请求建好 `RequestOutputCollector`，并经 `AsyncMPClient` 提交给后台内核进程。
- 后台唯一协程 `output_handler`（`_run_output_handler()`）持续 `await engine_core.get_output_async()`，经 `OutputProcessor` 把同一批结果投递到各自的 collector。
- 每条 `generate()` 协程只消费自己的 collector 并 `yield` 给 SSE 响应。

```mermaid
flowchart LR
    G1[generate req-A] --> Q1[(collector A)]
    G2[generate req-B] --> Q2[(collector B)]
    MP[AsyncMPClient] --> H[单个 output handler]
    H --> OP[OutputProcessor]
    OP --> Q1
    OP --> Q2
    Q1 --> S1[SSE A]
    Q2 --> S2[SSE B]
```

> **读图方法：** 从中间的 `output handler` 看起：它独占 ZMQ 输出读取，再把结果拆到每个请求的 `collector` 里；各请求协程彼此隔离，不直接和内核通信。

`output_handler` 有两处时序细节：一是大输出批次按 `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE`（默认 128）切片并在片间
`await asyncio.sleep(0)`，避免 CPU 后处理长时间独占事件循环；二是若内核带回多模态缓存漂移标记
`mm_cache_miss_hashes`，会在调用 `process_outputs()` **之前**先执行 `renderer.queue_mm_cache_invalidations()`，
让排队中的渲染任务立刻感知失效。

异常处理上，`generate()` 与 `encode()` 都把 `VLLMClientError`、`GracefulHTTPError` 和 `GenerationError`
（含 `RetryableRequestError`）当作**请求级失败**原样抛出，不标记引擎死亡；区别在于 `generate()` 在该分支还会
`abort(q.request_id, internal=True)`，以便 `n > 1` 时回收其余同胞子请求，`encode()` 则不做这一步。

[源码] `vllm/v1/engine/async_llm.py` - `AsyncLLM._run_output_handler`、`AsyncLLM.generate`、`AsyncLLM.encode`

## 3.4 Client 工厂：四种组合，三条有效路径

`EngineCoreClient.make_client()` 根据 `multiprocess_mode` 与 `asyncio_mode` 选择具体客户端：

| multiprocessing | asyncio | 结果 |
|---:|---:|---|
| false | false | `InprocClient` |
| true | false | `SyncMPClient` |
| true | true | `AsyncMPClient` 或 DP 变体 |
| false | true | 不支持，抛出 `NotImplementedError` |

```mermaid
flowchart TD
    A{asyncio_mode?}
    A -- 否 --> B{multiprocess_mode?}
    B -- 否 --> I[InprocClient]
    B -- 是 --> S[SyncMPClient]
    A -- 是 --> C{multiprocess_mode?}
    C -- 否 --> X[NotImplementedError]
    C -- 是 --> D{DP size > 1?}
    D -- 否 --> AM[AsyncMPClient]
    D -- 外部 LB --> DP[DPAsyncMPClient]
    D -- 内部 LB --> LB[DPLBAsyncMPClient]
```

> **读图方法：** 从顶部 `asyncio_mode?` 向下看。左边两条是同步离线分支，右边异步在线必须搭配多进程；当 `DP size > 1` 时，再按外部或内部负载均衡分叉到 `DPAsyncMPClient` 或 `DPLBAsyncMPClient`。

随书教学模型用 `examples/ch03_engine_core_loop.py` 中的 `select_client` 复现了前三条基础分支。

[源码] `vllm/v1/engine/core_client.py` - `EngineCoreClient.make_client`、`make_async_mp_client`

### 3.4.1 `InprocClient`

在当前进程直接持有 `EngineCore`，没有 busy loop 也没有 ZMQ：

```text
add_request -> preprocess_add_request -> EngineCore.add_request
get_output  -> EngineCore.step_fn -> post_step
```

调用者不调 `get_output()`，内核就不推进。资源释放通过 `weakref.finalize(self, self.engine_core.shutdown)`
兜底（显式 `shutdown()` 会先 detach 避免重复执行），`LLMEngine` 在同进程下还会注册 finalizer 移除编译模型的
bytecode hook；但仍不应依赖 GC 时机释放 GPU 显存。

### 3.4.2 `SyncMPClient`

在后台启动或连接 `EngineCoreProc`：输入经 ZMQ 发送，输出由后台线程 `EngineCoreOutputQueueThread` 接收并推入本地
`queue.Queue`。调用者阻塞等待的是这个本地队列，而非直接卡在 GPU 上。

### 3.4.3 `AsyncMPClient`

使用 `zmq.asyncio` 与 `asyncio.Queue`。提交请求前写入 `client_index`，让多前端共享内核时结果能准确回到原前端；
utility RPC 用 `call_id -> asyncio.Future` 映射表唤醒对应协程。

### 3.4.4 DP 变体：wave 由谁唤醒

在 MoE 模型的数据并行（DP）部署中，所有 DP rank 必须在同一个 **wave**（各 rank 步调一致推进的一轮运行周期）里同步前向，因为 MoE 要做跨 rank 的 all-to-all。当全部引擎空闲、某一个 rank 收到新请求时，必须叫醒其余 rank。

**源码事实：** wave **只由引擎侧发起**，不由前端判断（前端缓存的运行态可能滞后，且暂停中的引擎会丢弃
`START_DP_WAVE`）。前端 `DPAsyncMPClient` / `DPLBAsyncMPClient` 只管发 `ADD`；收到请求的
`DPEngineCoreProc.add_request()` 若发现自己空闲且调度器处于 `UNPAUSED`，就置 `engines_running = True`
并向 `DPCoordinatorProc` 发送 `EngineCoreOutputs(start_wave=current_wave)`，由协调器向其他 rank 广播 `START_DP_WAVE`。

```mermaid
sequenceDiagram
    participant F as DPAsyncMPClient
    participant E1 as 收到请求的 DP engine
    participant C as DPCoordinatorProc
    participant E2 as 其余 DP engines
    F->>E1: ADD(request)
    E1->>E1: 空闲且未暂停则 engines_running=True
    E1->>C: EngineCoreOutputs(start_wave=current_wave)
    C->>E2: START_DP_WAVE
    E2->>E2: 空闲则进入运行态，暂停态忽略
```

> **读图方法：** 从上到下看冷启动唤醒链路。前端只投递 `ADD`，由收到请求的 DP 引擎通知 `DPCoordinatorProc`，再广播唤醒其余空闲 rank。

另有两个部署边界：`DPLBAsyncMPClient` 维护 `streaming_reqs` 集合，取消流式输入会话时会把 `ABORT` 发给**所有**引擎（防止在途 chunk 在别的引擎上重建会话）；外部 LB 的 `DPAsyncMPClient` 若启用 Elastic EP 扩缩容，其退役 rank 保持健康并平稳退出的协调机制见第 09 章 9.8.6。

[源码] `vllm/v1/engine/core_client.py` - `DPAsyncMPClient`、`DPLBAsyncMPClient`

[源码] `vllm/v1/engine/core.py` - `DPEngineCoreProc.add_request`

[源码] `vllm/v1/engine/coordinator.py` - `DPCoordinatorProc`

[测试] `tests/v1/engine/test_engine_core.py` - `test_idle_dp_rank_announces_wave_for_new_work`、`test_paused_dp_rank_ignores_start_wave`

## 3.5 多进程拓扑与三条 CPU 通道

普通在线路径下，`EngineCoreProc` 进程内部拆成三条 CPU 通道，中间用两个进程内队列解耦：

1. **input socket thread**：轮询 ZMQ、反序列化、预处理 `ADD`，推入 `input_queue`（`ABORT` 同时进 `aborts_queue`）。
2. **core main thread**：唯一修改 `Scheduler` 核心状态的线程，运行 busy loop 和 step。
3. **output socket thread**：从 `output_queue` 取输出、序列化并经 ZMQ 发回前端。

```mermaid
flowchart LR
    subgraph Frontend[Frontend process]
        FC[AsyncMPClient]
        OH[output handler]
    end
    subgraph CoreProc[EngineCore process]
        IS[input socket thread]
        IQ[(input_queue)]
        BL[main thread / busy loop]
        OQ[(output_queue)]
        OS[output socket thread]
        SCH[Scheduler]
        EX[Executor]
        IS --> IQ --> BL
        BL <--> SCH
        BL <--> EX
        BL --> OQ --> OS
    end
    FC -->|ROUTER / DEALER| IS
    OS -->|PUSH / PULL| FC
    FC --> OH
```

> **读图方法：** 从左向右沿箭头追完一条请求的往返。核心设计在于“IO 放两侧、调度归单线程”：网络读写和编解码能与 GPU 计算重叠，而 `Scheduler` 状态始终只由中间主线程修改，无需到处加锁。

### 3.5.1 ADD 为什么在 input thread 预处理

`process_input_sockets()` 解码 `EngineCoreRequest` 后，立即在输入线程调用 `preprocess_add_request()`
完成多模态接收缓存更新、请求参数校验（如 `lora_config.validate_prompt_logprobs`）、前缀 hash 计算与
structured output grammar 异步编译。这样做既与主线程计算重叠，又把**单请求异常拦截在主循环之外**：

- `MultiModalCacheMissError` -> `_handle_mm_cache_miss()` 返回带 `mm_cache_miss_hashes` 的可重试错误。
- `VLLMValidationError` -> `_handle_request_validation_error()` 返回 `FinishReason.ERROR` 与 `RequestError(code="validation_error")`，前端经 `RequestError.to_exception()` 还原为参数错误。
- 其他异常 -> `_handle_request_preproc_error()` 仅失败该请求，不拖垮整个引擎。

[源码] `vllm/v1/engine/core.py` - `EngineCore.preprocess_add_request`、`EngineCoreProc.process_input_sockets`、`_handle_request_validation_error`

### 3.5.2 ABORT 为什么同时进入两个队列

input thread 收到 `ABORT` 后会同时放入 `aborts_queue`（快车道：GPU 返回后、update 前立即消费）和
`input_queue`（保序车道：排在同源 `ADD` 之后，避免 `ABORT` 跑过 `ADD` 造成请求泄漏）。Scheduler abort 是幂等的，重复消费一次安全无害。

```mermaid
flowchart TB
    Z[ZMQ ABORT] --> IT[input socket thread]
    IT --> AQ[(aborts_queue)]
    IT --> IQ[(input_queue)]
    AQ --> FAST[GPU 返回后、update 前立即处理]
    IQ --> ORDER[busy loop 按消息顺序处理]
    FAST --> S[Scheduler.finish_requests]
    ORDER --> S
```

> **读图方法：** 从上向下看两条通道的分工：左路抢在结算前生效，右路保证相对 `ADD` 的先后顺序，最终汇合到幂等的 `Scheduler.finish_requests`。

### 3.5.3 IPC 套接字与共享内存开关的区别

新人常把前端的 `ipc://` 套接字和共享内存开关 `enable_shm_tensor_arena` 混成一件事，其实它们位于**两跳完全不同的通信边界**：

- **第一跳（API Server <-> EngineCore）**：永远走 ZMQ（`MPClient` 端 bind `ROUTER`/`PULL`，经 `zmq.LAST_ENDPOINT` 保存真实 `input_address`/`output_address`；`EngineCoreProc` 端连 `DEALER`/`PUSH`）。`client_local_only` 为真时用本机 `ipc://`，否则用 `tcp://host:port`，与共享内存无关。
- **第二跳（EngineCore -> Worker，仅 `MultiprocExecutor`）**：`UniProcExecutor` 在同进程直调，没有这一跳。`MultiprocExecutor` 通过 `rpc_broadcast_mq = MessageQueue(...)` 广播调度指令：只要有本机 Worker，**默认就走** `ShmRingBuffer` 共享内存环形缓冲（单槽上限 `max_chunk_bytes = VLLM_MQ_MAX_CHUNK_BYTES_MB * 1 MiB`，默认 16 MiB，共 `max_chunks = 10` 槽）。
- **`ParallelConfig.enable_shm_tensor_arena`（默认 `False`）**：仅作用于第二跳且全部 reader 在本节点（`n_remote_reader == 0`）时，用 `_ArenaPickler.reducer_override` 把 `>= 8 MiB` 的连续无梯度 CPU tensor 写入 `/dev/shm` 槽位并在 pickle 流留小 stub；关掉它时，小消息照样走 ring buffer。

```mermaid
flowchart TB
    subgraph HOP1["第一跳 API Server 与 EngineCore：ZMQ 套接字"]
        CL["MPClient：ROUTER 与 PULL bind"]
        ADDR{"client_local_only?"}
        IPC["ipc:// 本机 Unix socket"]
        TCP1["tcp://host:port"]
        EC["EngineCoreProc：DEALER 与 PUSH 连接"]
        CL --> ADDR
        ADDR -- "是" --> IPC
        ADDR -- "否" --> TCP1
        IPC --> EC
        TCP1 --> EC
    end
    subgraph HOP2["第二跳 EngineCore 到 Worker（仅 MultiprocExecutor）：MessageQueue.enqueue"]
        ENQ["rpc_broadcast_mq.enqueue 先 pickle"]
        ARENA{"enable_shm_tensor_arena 为 True 且全本机 reader?"}
        AY["大于等于 8 MiB 连续 CPU tensor 进 /dev/shm arena，pickle 留 stub"]
        AN["默认 pickle 路径（1 MiB 以上作 out-of-band buffer）"]
        SIZE{"序列化总字节大于等于 max_chunk_bytes?"}
        RING["写 ShmRingBuffer 槽 flag=0，本机 Worker 读共享内存"]
        OVER["写 overflow 标记 flag=1，数据改走本机 ipc:// XPUB"]
        REM{"有跨节点 reader?"}
        TCP2["另发一份 multipart 经 tcp:// XPUB 给远端 Worker"]
        ENQ --> ARENA
        ARENA -- "是" --> AY
        ARENA -- "否" --> AN
        AY -- "n_local_reader > 0" --> SIZE
        AN -- "n_local_reader > 0" --> SIZE
        SIZE -- "否" --> RING
        SIZE -- "是" --> OVER
        AN --> REM
        REM -- "是" --> TCP2
    end
    EC --> ENQ
```

> **读图方法：** 上框看第一跳（永远是 ZMQ，仅按是否同机选 `ipc://` 或 `tcp://`）；下框只适用于 `MultiprocExecutor`，第一遍沿默认路径走（arena 关 -> `n_local_reader > 0` 且未超限 -> 写 `ShmRingBuffer`），第二遍再看三处分叉（大 CPU tensor 走 arena、整条超限走本地 `XPUB`、以及在默认 pickle 路径后遇跨节点 reader 额外走 `tcp://` `XPUB`——因存在远端 reader 时会禁用 tensor arena）。

补充一点：单节点下每个 Worker 回程另建独立的 `MessageQueue(1, 1)` 作为 `worker_response_mq`。

[源码] `vllm/v1/engine/utils.py` - `get_engine_zmq_bind_addresses`

[源码] `vllm/v1/engine/core_client.py` - `MPClient.__init__`

[源码] `vllm/config/parallel.py` - `ParallelConfig.enable_shm_tensor_arena`

[源码] `vllm/v1/executor/multiproc_executor.py` - `MultiprocExecutor._init_executor`

[源码] `vllm/distributed/device_communicators/shm_broadcast.py` - `MessageQueue`

[源码] `vllm/distributed/device_communicators/shm_tensor_arena.py` - `_ArenaPickler.reducer_override`

## 3.6 EngineCore 初始化：顺序就是契约

`EngineCore.__init__()` 的初始化顺序环环相扣，每一步产出下一步所需的契约：

```text
load plugins -> create Executor -> register failure callback
-> measure_encoder_output_widths & _initialize_kv_caches
   (若此阶段抛异常，先 shutdown Executor 再重抛)
-> create StructuredOutputManager -> create Scheduler
-> _initialize_effective_attention_block_size
-> init KV/EC aggregators & _set_kv_connector_handshake_metadata
-> configure batch_queue, deferred_step, request_block_hasher & prefix_hash_config
-> bind step_fn -> freeze_gc_heap() & enable_envs_cache()
```

```mermaid
flowchart TD
    P[加载 plugins] --> E[创建 Executor 与 failure callback]
    E --> K1[收集每层 KV 配置并对齐 Mamba block size]
    K1 --> K2[解析 layout、全局分组与 DCP interleave]
    K2 --> K3[profile 可用显存]
    K3 --> K4[规划 KVCacheConfig 与跨 stage 元数据]
    K4 --> K5[worker 分配 cache 并 compile / warmup]
    K5 --> KN[notify_kv_cache_ready]
    KN --> SO[StructuredOutputManager]
    SO --> S[创建 Scheduler]
    S --> BS[确定 effective_attention_block_size]
    BS --> B[配置 batch queue、deferred_step 与 block hasher]
    B --> SF[绑定 step_fn]
```

> **读图方法：** 从上向下抓一道核心分水岭：必须先建好 `Executor` 并跑完整个 KV 初始化流程，才能创建 `Scheduler`；之后才定 `effective_attention_block_size`、批队列和 `step_fn`。

### 3.6.1 Executor 必须先于 Scheduler

模型加载后才能知道每层真实的 KV 规格和剩余可用显存，而 `Scheduler` 需要定稿的 `KVCacheConfig`
才能创建 block manager。所以 Executor 必须先就位，不能倒过来让 Scheduler 猜容量。

### 3.6.2 KV 初始化不只是分配 tensor

`EngineCore._initialize_kv_caches()` 按四段推进，每段依次敲定一类约束：

1. **一、收集与解析（未碰显存）**：从各 worker 收集每层 KV 规格（`get_kv_cache_layer_configs()`），合并全局分组（`get_global_kv_cache_groups()`）并确定、下发物理 layout（`set_kv_cache_layout()`）。
2. **二、测量**：调用 `determine_available_memory()` 实测模型前向峰值之后剩余的可用显存（attention-free 模型记 0）。
3. **三、规划**：调用 `plan_kv_cache()`，一次得到 Scheduler 用的汇总配置和每个 worker 的配置。它按 PP stage 投影全局分组，取各 stage 最小 `num_blocks`，并把 `pipeline_stages` 写进 `KVCacheConfig`。若 auto-fit 缩小 `max_model_len`，立刻 `collective_rpc("update_max_model_len", ...)` 同步给 worker；随后回写 `num_gpu_blocks`、`block_size`、`hash_block_size` 与 `cache_hit_alignment_tokens`。
4. **四、落地**：调用 `initialize_from_config()` 分配物理 KV tensor，再运行 `compile_or_warm_up_model()` 完成编译与热身，最后返回定稿的 `KVCacheConfig` 供后续创建 Scheduler。

> **进阶分支（初读可跳过）：**
> - **Mamba 对齐**：跨 pipeline stage 的 Mamba block size 不一致时，第一段会经 `resolve_mamba_block_size()` 按前缀可缓存 attention 层的最大公约数统一并重新拉取层配置。
> - **DCP（Decode Context Parallelism，解码上下文并行）与 NIXL（NVIDIA 推理传输库，用于跨实例 KV 传输）**：第一段在 profile 前即调用 `adjust_dcp_kv_cache_interleave_size()` 并下发 layout，让 NIXL 等组件在测量阶段就看到最终 layout 与 DCP interleave；若实例参与 KV 传输（`is_kv_transfer_instance`），第四段末尾再调 `collective_rpc("notify_kv_cache_ready")` 同步设备并通知 connector 就绪。
> - **可扩展 KV 缓存（`extensible_kv_cache`）**：第一段先检查支持性；非 extensible 时第三段直接调 `update_kv_cache_capacity()` 记录容量；开启 extensible 时，第四段在 `compile_or_warm_up_model()` 之后再经 `finalize_extensible_kv_cache()` 定稿 block 数（必要时二次同步 `max_model_len`）并调用 `extend_kv_cache()`。

```mermaid
flowchart TB
    subgraph P1["一 收集与解析（尚未碰显存）"]
        direction LR
        A1["get_kv_cache_layer_configs 与 resolve_mamba_block_size"] --> A2["resolve_kv_cache_layout"]
        A2 --> A3["get_global_kv_cache_groups"]
        A3 --> A4["adjust_dcp_kv_cache_interleave_size 与 set_kv_cache_layout"]
    end
    subgraph P2["二 测量"]
        B1["determine_available_memory：profile 可用显存"]
    end
    subgraph P3["三 规划（auto-fit 缩小时同步 max_model_len）"]
        direction LR
        C1["plan_kv_cache：Scheduler 配置 + 每 worker 配置，并写入 pipeline_stages"] --> C2["回写 num_gpu_blocks 与 block_size"]
        C2 --> C3["update_kv_cache_capacity（非 extensible），再解析并回写 hash_block_size 与 cache_hit_alignment_tokens"]
    end
    subgraph P4["四 落地"]
        direction LR
        D1["initialize_from_config 分配 KV"] --> D2["compile_or_warm_up_model"]
        D2 --> DE["finalize_extensible_kv_cache / extend_kv_cache（仅 extensible）"]
        DE --> DN["notify_kv_cache_ready（仅 KV transfer 实例）"]
    end
    P1 --> P2 --> P3 --> P4
    P4 --> S["返回 KVCacheConfig，之后才创建 Scheduler"]
```

> **读图方法：** 第一遍从上向下走四段（收集解析 -> 测量 -> 规划 -> 落地），每段内部从左向右。第二遍留意三点：第一段的全局分组会被第三段直接复用；第三段 auto-fit 缩小 `max_model_len` 时会向 worker 同步；第四段里的 extensible 和 `notify_kv_cache_ready` 为条件步骤，整体返回后才创建 Scheduler。

[源码] `vllm/v1/engine/core.py` - `EngineCore._initialize_kv_caches`

[源码] `vllm/v1/core/kv_cache_planning.py` - `resolve_mamba_block_size`、`get_global_kv_cache_groups`、`plan_kv_cache`、`finalize_extensible_kv_cache`

[源码] `vllm/v1/worker/worker_base.py` - `WorkerBase.notify_kv_cache_ready`

### 3.6.3 `step_fn` 在启动时绑定

`EngineCore.__init__()` 读取 `VllmConfig.max_concurrent_batches` 作为 `batch_queue_size`：值为 1 时绑定
`self.step`，大于 1 时创建有界 `deque` 并绑定 `self.step_with_batch_queue`。队列容量按以下规则计算：

$$
\mathtt{max\_concurrent\_batches}=
\begin{cases}
\mathrm{PP}, & \mathtt{async\_scheduling}=\mathrm{False},\\
\mathrm{PP}+\mathtt{async\_scheduling\_depth}-1, & \mathtt{async\_scheduling}=\mathrm{True}.
\end{cases}
$$

**白话：** 这个数决定队列里最多同时挂着几个已提交、尚未结算的 batch。流水线并行至少要 $\mathrm{PP}$ 个在途 batch 才能填满各 stage；再开异步调度时，CPU 提前多排 $\mathtt{async\_scheduling\_depth}-1$ 步去和 GPU 重叠（默认深度 2，即多排 1 步）。

**其中：** $\mathrm{PP}$ 是 pipeline stage 数（`pipeline_parallel_size`，无单位正整数，$\ge 1$）；`async_scheduling` 是异步调度开关；`async_scheduling_depth` 是 `SchedulerConfig.async_scheduling_depth`（无单位整数，默认 2，最小 2，关闭异步调度时忽略）；$\mathtt{max\_concurrent\_batches}$ 直接沿用源码属性名（单位：个 batch）。

**怎么算出来：** 源码定义式直接返回 `pp_size`（关闭异步时）或 `pp_size + async_scheduling_depth - 1`（开启异步时）。逐组代入：

| $\mathrm{PP}$ | `async_scheduling` | `async_scheduling_depth` | 容量 | `step_fn` |
|---|---|---|---|---|
| 1 | 关闭 | 忽略 | $1$ | `step`，不建 batch queue |
| 1 | 开启 | 2（默认） | $1+2-1=2$ | `step_with_batch_queue`（见 3.11.2） |
| 1 | 开启 | 3 | $1+3-1=3$ | `step_with_batch_queue`（最多提前 2 步） |
| 4 | 关闭 | 忽略 | $4$ | `step_with_batch_queue`（容量 4） |
| 4 | 开启 | 2（默认） | $4+2-1=5$ | `step_with_batch_queue`（容量 5，非固定 2） |

**核对：** `EngineCore.__init__` 用该属性设置 `self.batch_queue_size` 并建 `deque(maxlen=self.batch_queue_size)`；`step_with_batch_queue` 用 `len(batch_queue) < self.batch_queue_size` 判未满。

[源码] `vllm/config/vllm.py` - `VllmConfig.max_concurrent_batches`

[源码] `vllm/config/scheduler.py` - `SchedulerConfig.async_scheduling_depth`

[源码] `vllm/v1/engine/core.py` - `EngineCore.__init__`

## 3.7 请求消息与 Utility RPC

`EngineCoreRequestType` 使用单字节编码区分前端发给内核的消息类型：

| 类型 | 用途 | 普通用户路径 |
|---|---|---|
| `ADD` | 提交请求 | 是 |
| `ABORT` | 取消请求 | 是 |
| `START_DP_WAVE` | DP wave 协调 | 否 |
| `UTILITY` | profile、LoRA、sleep、pause、cache reset、健康探针等 RPC | 间接 |
| `EXECUTOR_FAILED` | executor 失败回调投递的进程内哨兵 | 否 |
| `WAKEUP` | shutdown 时唤醒阻塞 `input_queue` 的哨兵 | 否 |
| `FT_PAUSE` | 在 busy-loop 的 step 边界进入故障恢复暂停 | 否 |

同步 client 为 utility RPC 创建 `concurrent.futures.Future`，异步 client 创建 `asyncio.Future`，以 `call_id` 关联返回结果。若内核侧方法返回的是 `Future`（如等待排空的 `pause_scheduler`），`EngineCoreProc._invoke_utility_method()` 会挂上 done callback 而不阻塞主线程。

```mermaid
sequenceDiagram
    participant C as Client
    participant E as EngineCoreProc
    participant X as Executor / Core method
    C->>C: future[call_id] = Future()
    C->>E: UTILITY(call_id, method, args)
    E->>X: getattr(method)(*args)
    X-->>E: value / Future / exception
    E-->>C: UtilityOutput(call_id, result or failure)
    C->>C: resolve Future
```

> **读图方法：** 从上到下看一次 Utility RPC 往返：客户端用 `call_id` 记住等待中的 `Future`，内核反射执行目标方法并把结果或异常包进 `UtilityOutput` 送回。

[源码] `vllm/v1/engine/__init__.py` - `EngineCoreRequestType`、`UtilityOutput`

[源码] `vllm/v1/engine/core.py` - `EngineCoreProc._invoke_utility_method`

### 3.7.1 多 Engine utility 结果的汇总策略

管理多个 EngineCore 的 `AsyncMPClient` 提供两个汇总 helper：`call_utility_all_async` 收集所有管理的 engine 结果（如 `reset_prefix_cache_async`、`wake_up_async` 取 `all(...)`）；`call_utility_consensus_async` 额外要求所有 rank 返回值一致，否则抛 `RuntimeError`（如 `is_sleeping_async`、`is_scheduler_paused_async`、`get_weight_version_async`）。

[源码] `vllm/v1/engine/core_client.py` - `AsyncMPClient.call_utility_all_async`、`call_utility_consensus_async`

## 3.8 普通 `EngineCore.step()` 的精确顺序

当 `max_concurrent_batches == 1` 时，内核运行 `EngineCore.step()`（以下伪代码省略了异常 dump、统计和 `weight_version` 附加，保留精确时序）：

```python
if not self.scheduler.has_requests():
    return {}, False

scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
if scheduler_output.total_num_scheduled_tokens > 0:
    self.num_executed_steps += 1
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
model_output = self._wait_for_output(future)
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)

self._process_aborts_queue()
outputs = self.scheduler.update_from_output(scheduler_output, model_output)
return outputs, scheduler_output.total_num_scheduled_tokens > 0
```

```mermaid
sequenceDiagram
    participant EC as EngineCore
    participant S as Scheduler
    participant E as Executor
    EC->>S: has_requests()
    EC->>S: schedule(throttle_prefills)
    S-->>EC: SchedulerOutput
    EC->>E: execute_model(non_block=True)
    E-->>EC: Future
    EC->>S: get_grammar_bitmask(...)
    EC->>EC: _wait_for_output(future)
    opt execute_model 未返回采样结果
        EC->>E: sample_tokens(grammar_output)
        E-->>EC: ModelRunnerOutput
    end
    EC->>EC: _process_aborts_queue()
    EC->>S: update_from_output(...)
    S-->>EC: EngineCoreOutputs by client index
```

> **读图方法：** 从上到下记牢六拍：调度拿快照 -> 发给 Executor 拿 Future -> 算 grammar bitmask -> `_wait_for_output`（若无采样结果再调 `sample_tokens`）-> 清 `aborts_queue` -> `update_from_output` 结算。

### 3.8.1 `SchedulerOutput` 是执行契约

`SchedulerOutput` 是一份本轮执行快照，写明每个请求的 token 数、KV block 变化和各类元数据。EngineCore 交付这份快照，而不是把 Scheduler 内部可变状态直接暴露给 Worker。

### 3.8.2 `non_block=True` 与 `_wait_for_output` 的真实边界

`non_block=True` 只意味着 executor 以 `Future` 形式返回结果（例如 `UniProcExecutor` 仍在当前线程跑 `run_method`，再把结果包进 `Future`），而普通 `step()` 紧接着就调用 `_wait_for_output(future)` 等待它完成——所以 **`non_block=True` 不等于 `step()` 不阻塞**。

但多进程 `EngineCoreProc` 并没有白等：它的 `_handle_inputs_while_waiting(future)` 会在等待步结果的最多 1 秒（`_INPUT_SPIN_DURATION_S`）内继续消费 `input_queue` 里步内安全的消息（`ADD`、`ABORT`、`EXECUTOR_FAILED`、`WAKEUP`），而把 `UTILITY` 等不安全消息暂存进 `_deferred_inputs`，等本步结束后再处理。真正让多个模型 batch 同时在途的，则是 3.11 节的 batch queue。

[源码] `vllm/v1/engine/core.py` - `EngineCore.step`、`_wait_for_output`、`EngineCoreProc._handle_inputs_while_waiting`

### 3.8.3 `sample_tokens` 为什么可能是第二阶段

部分 executor 在 `execute_model()` 直接返回 `ModelRunnerOutput`；另一些路径把 forward 和 sampling 拆开，forward 返回 `None`，由内核随后调用 `sample_tokens(grammar_output)` 并接入 structured output 掩码。

### 3.8.4 `model_executed` 不等于“有用户输出”

`model_executed` 在普通 `step()` 中由 `total_num_scheduled_tokens > 0` 决定（而在 `step_with_batch_queue()` 中，纯多模态编码实例 `is_mm_encoder_only=True` 会把 `model_executed` 保持为 `False` 以跳过采样阶段）：某步可能只推进 connector 或空控制状态而不跑 token；反之跑了 prefill chunk 也不一定立刻产出文本。因此不能用“输出列表非空”代替它。

## 3.9 Abort 竞态：为什么必须在 update 前处理

假设 GPU 正在算请求 R 的最后一个 token，客户端此时断开、`ABORT` 到达，紧接着 GPU 返回。若先调用 `update_from_output()`，R 就会被错判为正常结束。因此内核固定在拿到模型输出后、进入 `update_from_output()` 前先排空 `aborts_queue`。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant G as GPU Future
    participant I as input thread
    participant E as EngineCore
    E->>S: schedule R
    E->>G: launch
    I-->>E: ABORT R -> aborts_queue
    G-->>E: token result
    E->>S: finish R as FINISHED_ABORTED
    E->>S: update_from_output
    Note over S: 已 abort 的 R 不按正常 token 结算
```

> **读图方法：** 重点看下半段顺序：GPU 返回后先执行 `finish R as FINISHED_ABORTED`，再进 `update_from_output`，从而拦截“最后一步中途取消”的竞态。

[源码] `vllm/v1/engine/core.py` - `EngineCore._process_aborts_queue`

[测试] `tests/v1/engine/test_abort_final_step.py` - `test_abort_during_final_step`

## 3.10 Busy loop：空闲时等待，工作时推进

后台 `EngineCoreProc.run_busy_loop()` 不断重复四步，直到 `_handle_shutdown()` 返回 `False`：

```text
while self._handle_shutdown():
    self._process_input_queue()
    self._maybe_publish_request_counts()
    self._process_engine_step()
    self._maybe_publish_request_counts()
raise SystemExit
```

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Idle: 阻塞等待 input_queue
    Idle --> Active: ADD / DP work / queued batch
    Active --> Active: process input + step + output
    Active --> Idle: not has_work()（三项均空）
    Idle --> ShuttingDown: shutdown request
    Active --> ShuttingDown: shutdown request
    ShuttingDown --> ShuttingDown: drain 尚有工作（拒收新请求，继续 step）
    ShuttingDown --> [*]: 无剩余工作
```

> **读图方法：** 先看 `Idle` 与 `Active` 之间的往返条件（只有 `has_work()` 的三项条件全空时才回到 `Idle`），再看底部 `ShuttingDown`：收到退出请求后**不会**退回 `Active`，而是在 `ShuttingDown` 态内拒收新请求并持续 step 排空在途工作，直到 `has_work()` 为假才退出。

[源码] `vllm/v1/engine/core.py` - `EngineCoreProc.run_busy_loop`、`_process_input_queue`、`_process_engine_step`

### 3.10.1 `has_work()` 不只看 Scheduler

`has_work()` 返回 `self.engines_running or self.scheduler.has_requests() or bool(self.batch_queue)`。只要队列里还有在途 batch 或 DP wave 未结束，即使 Scheduler 暂时无新请求可排，主循环也不能进入空闲阻塞。

### 3.10.2 空闲等待为什么使用 `input_queue`

`_process_input_queue()` 先消化上一轮暂存的 `_deferred_inputs`；若 `not has_work() and is_running()`，就触发 `_notify_idle_state_callbacks()`、清空冗余的 `aborts_queue`，再阻塞在 `input_queue.get()` 上避免空转。退出信号经 `SignalCallback` 投入 `WAKEUP` 哨兵唤醒主线程，不直接在 signal handler 中碰 queue 锁。

### 3.10.3 没有模型执行时为什么短暂 sleep

若 `_process_engine_step()` 中 `model_executed` 为 `False` 但 `scheduler.has_requests()` 仍为真（例如等远端 KV 或延迟释放），主循环会 `time.sleep(0.001)` 让出 GIL，给后台传输线程推进机会。

### 3.10.4 Watchdog：卡住时留下线程栈

为了定位生产环境中的“无响应/死锁”，vLLM 提供可选的栈转储看门狗（**默认关闭**）：`WatchdogConfig.dump_dir` 为空时返回 `NoopWatchDog`；配置目录后启用 `faulthandler.enable(all_threads=True)` 并启动 `ThreadedWatchDog` 后台线程。

看门狗围绕三个动作运行：`_process_engine_step()` 每次进入先 `feed()`；`_process_input_queue()` 阻塞等输入时包在 `with get_watch_dog().disable():` 里避免把正常空闲算成卡顿；超时或收到 `SIGTERM` 时，`handle_failure(reason)` 调用 `dump_stack()`，通过 `sys._current_frames()` 与 `traceback.print_stack()` 将所有线程栈（标出 `(Main)`）追加写入 `VLLM_STACK_DUMP_for_<name>_<pid>.log`。

```mermaid
flowchart LR
    subgraph MAIN[主线程]
        S[start_watch_dog engine_N] --> L[busy loop]
        L --> I{阻塞等 input_queue?}
        I -- 是 --> D[disable: 计时暂停]
        I -- 否 --> F[_process_engine_step: feed]
        D --> L
        F --> L
    end
    subgraph BG[后台线程与信号]
        T[每 check_interval 秒检查] --> C{距上次喂狗超过 timeout 且本次卡顿未转储?}
        C -- 是 --> H[handle_failure: 用 sys._current_frames 写线程栈]
        SIG[收到 SIGTERM] --> H
    end
```

> **读图方法：** 左边主线程只管“干活前喂狗、空闲时暂停计时”；右边后台线程定时检查是否超时，超时或收到 `SIGTERM` 就落盘线程栈。看门狗只留现场，不重启也不杀进程。

后台线程的超时判定式为：

$$
\Delta t_{\mathrm{silent}}=t_{\mathrm{now}}-t_{\mathrm{feed}},\qquad
\mathrm{dump}\iff\bigl(\Delta t_{\mathrm{silent}}>\Delta t_{\mathrm{timeout}}\bigr)\wedge\bigl(t_{\mathrm{log}}<t_{\mathrm{feed}}\bigr)
$$

**白话：** 后台线程定期算主线程多久没喂狗；超过阈值就写一次栈，且同一次卡顿只写一次，等主线程再次喂狗后才恢复资格。

**其中：** $\mathrm{dump}$ 为是否转储的布尔量，$\wedge$ 为逻辑与；$t_{\mathrm{now}}$、`last_feed_time`（$t_{\mathrm{feed}}$）与 `last_timeout_log`（$t_{\mathrm{log}}$，初值 0）是同一单调时钟读数（秒）；$\Delta t_{\mathrm{silent}}$ 为沉默时长（秒），$\Delta t_{\mathrm{timeout}}$ 为 `WatchdogConfig.timeout`（正整数秒，默认 300）。`WatchdogConfig.check_interval`（默认 10 秒）只控检查频率。

**单位检查：** 三个时刻与两个时长单位均为秒，相减与比较均合法。

**怎么算出来：** 直接对应 `ThreadedWatchDog._check_loop()`：`disable()` 期间 `active` 为假，后台线程持续把 $t_{\mathrm{feed}}$ 刷成 $t_{\mathrm{now}}$ 使恢复后从零计时；否则按上式判断，成立时置 $t_{\mathrm{log}}\leftarrow t_{\mathrm{now}}$ 并调 `handle_failure("feed timeout")`。以教学数字 $\Delta t_{\mathrm{timeout}}=60$、$t_{\mathrm{log}}=0$ 演示：

| 时刻 $t_{\mathrm{now}}$（秒） | 事件 | $t_{\mathrm{feed}}$ | $\Delta t_{\mathrm{silent}}$ | $t_{\mathrm{log}}<t_{\mathrm{feed}}$ | 结果 |
|---|---|---|---|---|---|
| 100 | 主线程喂狗后卡住 | 100 | 0 | — | 不转储 |
| 161 | 检查 | 100 | 61 | $0<100$ 成立 | $61>60$，转储，$t_{\mathrm{log}}\leftarrow161$ |
| 170 | 检查 | 100 | 70 | $161<100$ 不成立 | 同一次卡顿，不重复转储 |
| 200 | 主线程恢复并喂狗 | 200 | 0 | — | 重新具备转储资格 |

**核对：** 对应 `ThreadedWatchDog._check_loop()`、`feed()`、`disable()` 与 `dump_stack()`；`MultiprocExecutor` 的 `WorkerProc` 也会用同样方式启动 `worker_<rank>` 看门狗。

[源码] `vllm/utils/watch_dog.py` - `ThreadedWatchDog`、`dump_stack`、`start_watch_dog`、`get_watch_dog`

[源码] `vllm/config/watchdog_config.py` - `WatchdogConfig`

[源码] `vllm/v1/engine/core.py` - `EngineCoreProc.run_engine_core`、`_process_input_queue`、`_process_engine_step`

[源码] `vllm/v1/executor/multiproc_executor.py` - `WorkerProc` 启动 watchdog

## 3.11 Batch queue：把提交与结算拆开

`max_concurrent_batches > 1` 时，内核运行 `step_with_batch_queue()`。队列中每项为三元组：

```text
(sampling_or_execute_future, scheduler_output, execute_model_future)
```

额外保留原始 `execute_model_future`，是为了在 `sample_tokens()` 返回 `None` 暗示上游出错时，通过 `exec_model_fut.result()` 还原真实的 forward 异常。

### 3.11.1 三条核心规则与两处并发保护

先记住三条主规则：

1. **填队列优先**：只要没有未提交采样的 `self.deferred_step` 且 `self.scheduler.should_schedule()` 为真（纯 PP 下会避开已有在途空步时的重复调度），就先调度并提交新 batch（纯多模态编码实例 `is_mm_encoder_only=True` 时 `model_executed` 保持 `False`，跳过采样并直接把 `exec_future` 入队）。
2. **未满先返回**：若新 batch 无 grammar 依赖、已 `appendleft()` 入队，且队列仍未满并满足 `model_executed or self.scheduler.should_schedule()`，直接返回 `(None, model_executed)` 继续填下一批。
3. **满队或无新活时 FIFO 结算**：从右端 `pop()` 最老的 batch，`_wait_for_output()` -> `_process_aborts_queue()` -> `update_from_output()`。

再看两处面向真实并发的保护机制：

- **PP 空槽抢先接新请求（`_wait_for_new_request`）**：纯流水线并行（`_pp_admission` 为真：`batch_queue_size > 1`、`PP > 1`、`DP == 1`）、无 `deferred_step` 且队列还有空位时，会在阻塞结算前监听 `input_queue`；若新 `ADD` 先于最老 batch 完成到达，立刻返回 `(None, model_executed)` 让下轮循环把新请求填进空闲 PP 槽位。
- **跨步依赖的延迟采样（`self.deferred_step`）**：当新 batch 的 structured output grammar 依赖前序未结算 token 时，内核暂不调 `sample_tokens()`，而是把 `(scheduler_output, exec_future)` 存在实例字段 `self.deferred_step` 并暂停调度新 batch（worker 必须先收到该步采样）。每次结算最老 batch 后，内核检查队列里是否已无共享请求（`not any(so.shares_requests_with(self.deferred_step[0]) for _, so, _ in batch_queue)`），满足后才算 grammar bitmask、提交异步采样并入队——这保证了 `async_scheduling_depth > 2` 时跨多步的语法状态依然严格正确。

```mermaid
flowchart TD
    A[进入 step_with_batch_queue] --> B{无 deferred_step 且 should_schedule?}
    B -- 是 --> C[schedule + execute_model non-block]
    C --> DEP{采样依赖前序未结算 token?}
    DEP -- 否 --> D[appendleft 执行或采样 Future]
    DEP -- 是 --> HOLD[存入 self.deferred_step]
    HOLD --> P
    D --> E{"queue 未满且 (model_executed 或 should_schedule)?"}
    E -- 是 --> R[返回 None，继续填队列]
    E -- 否 --> PP{PP 空槽等待新请求命中 ADD?}
    B -- 否且 queue 非空 --> PP
    B -- 否且 queue 为空 --> N[返回 None, False]
    PP -- 是 --> R2[返回 None，优先调度新请求]
    PP -- 否 --> P[pop 最老 Future]
    P --> W[_wait_for_output]
    W --> AB[_process_aborts_queue]
    AB --> U[update_from_output]
    U --> DEFER{有 deferred_step 且队中已无共享请求?}
    DEFER -- 是 --> SAMPLE[补算 grammar mask 后 sample_tokens 并 appendleft]
    DEFER -- 否 --> RET[返回最老 batch 输出]
    SAMPLE --> RET
```

> **读图方法：** 第一遍跳过 `DEP` 和 `PP` 两个菱形，只追主干：有活且队未满就填队返回 `None`，满队或无新活就 `pop` 最老 batch 结算。第二遍再看两处保护：`self.deferred_step` 保证结构化输出正确性优先于重叠；`_wait_for_new_request` 让纯 PP 空槽能及时接纳新请求。

[源码] `vllm/v1/engine/core.py` - `EngineCore.step_with_batch_queue`、`_wait_for_new_request`

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler.should_schedule`

[测试] `tests/v1/engine/test_engine_core.py` - `step_with_batch_queue` 相关用例

[测试] `tests/v1/engine/test_batch_queue_pp_admission.py` - PP 空槽准入测试

### 3.11.2 容量为 2 的时间线

用教学模型看队列容量为 2（对应 `PP=1`、默认 `async_scheduling_depth=2`）处理 3 个顺序 batch 的过程。真实自回归生成因相邻 token 存在依赖，还需配合第 08 章的 async placeholder 和 Worker 内部 token 回填才能连续提前提交。

| 调用 | 新提交 | 调用后在途 | 本次结算 | 返回 |
|---|---|---|---|---|
| 1 | batch 1 | batch 1 | 无 | `None` |
| 2 | batch 2 | batch 2 | batch 1 | token 0 |
| 3 | batch 3 | batch 3 | batch 2 | token 1 |
| 4 | 无 | 空 | batch 3 | token 2 / finished |

```mermaid
sequenceDiagram
    participant EC as EngineCore
    participant Q as batch_queue size=2
    participant E as Executor
    EC->>E: launch B1
    EC->>Q: appendleft B1
    Note over EC: return None
    EC->>E: launch B2
    EC->>Q: appendleft B2
    EC->>Q: pop B1
    Q-->>EC: settle B1
    EC->>E: launch B3
    EC->>Q: appendleft B3
    EC->>Q: pop B2
    Q-->>EC: settle B2
    EC->>Q: pop B3
    Q-->>EC: settle B3
```

> **读图方法：** 对照上表从上到下看四次调用：第 1 轮只填队返回 `None`；第 2、3 轮边提交新批边结算旧批；第 4 轮只排空队列。注意 `None` 表示尚未结算任何批次，而 `{}` 表示已结算但本步无请求级输出。

## 3.12 Pause、Sleep 与 Resume

Pause 是受控的调度暂停，用于在线更新权重、休眠或做进程快照，不等于退出进程。下表对比三种模式（按普通非 DP 的 `EngineCoreProc` 路径）：

| mode | 已在途请求 | 新请求（`pause_generation`） | 新请求（`pause_scheduler`） | Core 完成边界 |
|---|---|---|---|---|
| `abort` | 立即 abort，结束输出入队 | 以 503 可重试错误拒绝 | 入队但不调度 | `not has_work()` 后同步设备 |
| `wait` | running 与持有 KV 的 `kv_holding_waiting` 继续 drain | 以 503 可重试错误拒绝 | 未持有 KV 的新请求暂停准入 | 可推进请求与在途 batch 排空 |
| `keep` | 冻结保留；`clear_cache=True` 会重置 running，但用户暂停保留多模态处理器缓存 | 入队但不调度 | 入队但不调度 | 在途工作结算后同步设备 |

`_pause_complete()` 检查 `not self.has_work()`（不直接等待前端消费完 ZMQ 输出），DP 模式下 `DPEngineCoreProc._pause_complete()` 还会先通过两阶段 all-reduce 在各 rank 间达成暂停共识。另注意 `PAUSED_NEW` 并非简单“放行 running、拦住 waiting”：Scheduler 会优先 drain 持有 KV block 的 `kv_holding_waiting`，`get_num_unfinished_requests()` 也只统计 `running` 和 `kv_holding_waiting` 并扣除等待流式输入者。

```mermaid
stateDiagram-v2
    [*] --> UNPAUSED
    UNPAUSED --> PAUSED_NEW: pause_scheduler abort 或 wait
    UNPAUSED --> PAUSED_NEW_REJECT: pause_generation abort 或 wait
    UNPAUSED --> PAUSED_ALL: keep
    PAUSED_NEW --> UNPAUSED: resume
    PAUSED_NEW_REJECT --> UNPAUSED: resume
    PAUSED_ALL --> UNPAUSED: resume
    PAUSED_NEW --> PAUSED_NEW: 新请求只排队
    PAUSED_NEW_REJECT --> PAUSED_NEW_REJECT: 新请求被拒绝
    PAUSED_ALL --> PAUSED_ALL: 新旧请求均不 step
```

> **读图方法：** 从 `UNPAUSED` 向外看三条分支。`PAUSED_NEW_REJECT` 是“`PAUSED_NEW` 且 `reject_new_requests=True`”的组合状态，不是 Scheduler 的新枚举值；所有暂停态在 `resume_scheduler()` 后回到 `UNPAUSED`。

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler.schedule`、`get_num_unfinished_requests`

### 3.12.1 用户暂停与内部暂停的分叉

用户调用 `AsyncLLM.pause_generation()` 走的是 `EngineCoreProc.pause_generation()`，它与 `sleep` 等内部路径直接调用的 `pause_scheduler()` 有两处分叉：

1. **拒收新请求**：`pause_generation()` 调完 `pause_scheduler()` 后设置 `reject_new_requests = (mode != "keep")`，`resume_scheduler()` 再将其复位。新 `ADD` 统一走 `_reject_add()`：引擎正在 shutdown 时返回 `engine_shutting_down`，用户暂停且 `reject_new_requests` 为真时返回 `engine_paused`。它只豁免 `abort_immediately` 清理标记和已打开的流式会话后续输入；其余新请求收到 `FinishReason.ERROR` + 可重试 `RequestError`，前端还原为 HTTP 503 的 `RetryableRequestError`（若带 `kv_transfer_params` 还会以 `abort_immediately` 送入 Scheduler 释放远端 KV）。
2. **`mode="keep"` 保留多模态处理器缓存**：`AsyncLLM.pause_generation()` 只在 `clear_cache and mode != "keep"` 时清理前端 renderer 缓存，`EngineCoreProc.pause_generation()` 同步传 `reset_mm_cache=(mode != "keep")`，因为被冻结的请求恢复后仍可能读取不依赖模型权重的多模态处理器缓存（prefix cache 与 encoder cache 仍按 `clear_cache` 清理）。

```mermaid
sequenceDiagram
    participant U as 调用者
    participant A as AsyncLLM
    participant E as EngineCoreProc
    participant S as Scheduler
    U->>A: pause_generation(mode)
    A->>E: utility pause_generation
    E->>S: pause_scheduler(mode, clear_cache, reset_mm_cache)
    E->>E: reject_new_requests = (mode 不是 keep)
    U->>A: generate(新请求)
    A->>E: ADD
    E->>E: _reject_add
    E-->>A: EngineCoreOutput(ERROR, engine_paused, retryable)
    A-->>U: RetryableRequestError (503)
    U->>A: resume_generation()
    A->>E: utility resume_scheduler
    E->>S: set_pause_state(UNPAUSED)
    E->>E: reject_new_requests = False
```

> **读图方法：** 从上到下看一次用户暂停：前半段同时改调度态和拒收开关，中间新来的 `ADD` 被内核直接转成可重试的 503 错误，最后经 `resume_scheduler` 把调度态恢复为 `UNPAUSED` 并复位拒收开关。

[源码] `vllm/v1/engine/core.py` - `EngineCoreProc.pause_generation`、`resume_scheduler`、`_reject_add`

[源码] `vllm/v1/engine/async_llm.py` - `AsyncLLM.pause_generation`

[测试] `tests/v1/engine/test_engine_core.py` - `test_pause_or_shutdown_rejects_new_requests`

### 3.12.2 完成边界、Sleep 与只释放 KV 物理内存

基础 `EngineCore.pause_scheduler()` 不支持同进程 `wait`；多进程下若尚未排空会返回 `Future` 挂入 `_idle_state_callbacks`。收尾函数 `_finish_pause()` 的成功顺序严格固定为：

```text
synchronize_device -> _reset_caches (if clear_cache) -> Future complete
```

必须先 `synchronize_device` 再清缓存，避免 GPU 还在读即将释放的 KV。`_reset_caches()` 检查 `reset_prefix_cache()` 返回值，失败时抛 `RuntimeError` 并经 `Future` 传回调用者；要暂停后保留原 KV 继续算，必须同时满足 `mode="keep"` 与 `clear_cache=False`。

- **Sleep 与 Wake up**：level 0 只暂停调度；level 1 offload 权重并丢弃 KV；level 2 丢弃权重和 KV（不保证显存占用归零）。`wake_up(tags)` 若包含 `"kv_cache"` 或 `tags is None`，会重新调用 `_set_kv_connector_handshake_metadata()` 把新注册后的 `{(pp_rank, tp_rank): metadata}` 同步给 Scheduler 侧 connector；仅在 `not model_executor.is_sleeping` 时才恢复调度并返回 `fully_awake=True`。
- **只释放 KV 物理内存（`release_kv_cache_memory`）**：要求 pause 已完成、无待推进工作、batch queue 已空且 Executor 未休眠（源码检查 `is_scheduler_paused() and not scheduler.has_requests() and not batch_queue` 与 `not model_executor.is_sleeping`；`keep` 模式下 `get_num_unfinished_requests()` 返回 0，故冻结中的逻辑请求不会触发失败），否则直接抛 `RuntimeError`。满足后先 `_reset_caches(reset_connector=reset_connector)`，再 `model_executor.discard(("kv_cache",))`（会将 `"kv_cache"` 标入 `sleeping_tags`，恢复时需走 `wake_up(["kv_cache"])` 而非仅 `resume_scheduler()`）；被 `keep` 保留的逻辑请求唤醒后需重算。

[源码] `vllm/v1/engine/core.py` - `EngineCore._finish_pause`、`_reset_caches`、`sleep`、`wake_up`、`_set_kv_connector_handshake_metadata`、`release_kv_cache_memory`

[测试] `tests/v1/engine/test_engine_core.py` - `test_pause_synchronizes_device_before_cache_reset`、`test_wake_up_republishes_kv_connector_handshake_metadata`

## 3.13 Shutdown：立即 abort 与优雅 drain

`EngineCoreProc` 的退出状态机为 `RUNNING -> REQUESTED -> SHUTTING_DOWN`。信号处理器在构造
`EngineCoreProc` 前就会装好：收到 `SIGTERM`（不含 `SIGINT`）时先触发 `get_watch_dog().handle_failure(signal_name)`
留下现场栈；再用局部变量 `shutdown_requested` 承接初始化窗口内的信号，避免丢失；待 `input_queue` 就绪后才安装
`SignalCallback` 投递 `WAKEUP` 哨兵。

```mermaid
flowchart TD
    S[SIGTERM / SIGINT] --> R[REQUESTED]
    R --> W[WAKEUP input_queue]
    W --> H[_handle_shutdown]
    H --> T{shutdown_timeout == 0?}
    T -- 是 --> A[abort 全部未完成请求并发送 abort outputs]
    T -- 否 --> D[drain 已有请求]
    A --> SD[SHUTTING_DOWN]
    D --> SD
    SD --> Q{has_work?}
    Q -- 是 --> L[继续 busy loop]
    Q -- 否 --> X[SystemExit -> teardown]
```

> **读图方法：** 从上向下看两条退出策略：`shutdown_timeout == 0` 立即中止在途请求，大于 0 时允许排空；进入 `SHUTTING_DOWN` 后均拒收新 `ADD`（返回 abort output）和新 `UTILITY`（返回 `"Server shutting down"`），待 `has_work()` 为假才退出清理。

注意 `VllmConfig.shutdown_timeout` 是请求 drain 宽限期，与进程管理器的 join timeout 不是同一个值。退出时
`EngineCore.shutdown()` 清理 structured output backend、executor 和 scheduler，调用 `gc.unfreeze()`
撤销启动堆冻结并执行 `cleanup_dist_env_and_memory()`（ROCm 上零超时干净退出时清理后会再 `gc.freeze()`
跳过缓慢的退出期 GC）。

[源码] `vllm/v1/engine/core.py` - `EngineCoreProc.run_engine_core`、`_handle_shutdown`、`EngineCore.shutdown`

[测试] `tests/v1/engine/test_startup_watch_processes.py` - `test_engine_core_process_shutdown_timeout`

## 3.14 Executor failure：请求错误、进程错误与健康检查

单请求参数或缓存错误会变成单条错误输出；Executor 整体失败则会破坏 GPU/worker 状态，必须沿致命路径通知前端：

```text
executor failure callback -> input_queue.put(EXECUTOR_FAILED)
-> busy loop raise RuntimeError("Executor failed.")
-> run_engine_core 写 output_queue ENGINE_CORE_DEAD
-> output thread 发送哨兵 -> MPClient 标记 engine_dead -> 后续操作抛 EngineDeadError
```

```mermaid
sequenceDiagram
    participant W as Worker / Executor
    participant IQ as input_queue
    participant EC as EngineCoreProc
    participant OT as output thread
    participant C as MPClient
    W-->>IQ: EXECUTOR_FAILED
    IQ-->>EC: sentinel
    EC->>EC: raise fatal RuntimeError
    EC-->>OT: ENGINE_CORE_DEAD
    OT-->>C: dead sentinel
    C->>C: engine_dead = True
    C-->>C: raise EngineDeadError
```

> **读图方法：** 从左到右追踪致命错误怎样跨线程、跨进程上报：先借 `EXECUTOR_FAILED` 中断主循环，再发 `ENGINE_CORE_DEAD` 给前端，最终让所有后续调用统一抛出 `EngineDeadError`。

若内核被系统直接强杀、来不及发哨兵，`MPClient.start_engine_core_monitor()` 的后台线程会经
`CoreEngineProcManager.monitor_engine_liveness()` 发现进程退出（并用不回收子进程的 `_exited_cleanly()` 检查退出码，把最终回收留给 `shutdown()`），构成“消息内 + 进程外”双保险。

[源码] `vllm/v1/engine/core.py` - `EngineCoreProc._send_engine_dead`、`run_engine_core`

[源码] `vllm/v1/engine/core_client.py` - `MPClient.start_engine_core_monitor`、`BackgroundResources.validate_alive`

[源码] `vllm/v1/engine/utils.py` - `CoreEngineProcManager.monitor_engine_liveness`

### 3.14.1 `/health` 与 `/health_generate` 的区别

在线服务提供两个层级不同的健康端点：

- **`/health`（本地存活检查）**：调用 `AsyncLLM.check_health()`，只看前端本地 `self.errored` 标志，几乎零开销，但查不出“进程活着却卡死在主循环或 GPU 上”的假活状态。
- **`/health_generate`（生成就绪探针）**：调用 `AsyncLLM.check_health_generate(timeout_s)`，向每个管理的 EngineCore rank 发送 `check_health_generate` utility RPC（并发探针通过 `_health_probe_tasks` 按 rank 去重复用）。内核在步骤间隙返回 `EngineHealthState`：休眠或暂停返 `SLEEPING`（HTTP 503 `EngineSleepingError`）；正在忙（`has_work()`）返 `BUSY`（不加 GPU 负担，HTTP 200）；完全空闲时执行 `_probe_forward()` 后返 `OK`（普通引擎在 worker 上跑一次轻量 dummy forward，`DPEngineCoreProc._probe_forward()` 为空操作以防在 DP wave 外死锁）。超时或异常则返回 HTTP 503 `EngineUnhealthyError`。

[源码] `vllm/entrypoints/serve/instrumentator/health.py` - `health`、`health_generate`

[源码] `vllm/v1/engine/async_llm.py` - `AsyncLLM.check_health`、`check_health_generate`

[源码] `vllm/v1/engine/core.py` - `EngineCoreProc.check_health_generate`、`DPEngineCoreProc._probe_forward`

[源码] `vllm/v1/engine/__init__.py` - `EngineHealthState`

[测试] `tests/v1/engine/test_async_llm_health.py` - `test_check_health_generate_aggregates_engine_ranks`

## 3.15 Ray EngineCoreActor 改变了什么

Ray 部署没有重写一套内核，而是用多重继承组合：`EngineCoreActor(EngineCoreActorMixin, EngineCoreProc)`（MoE DP 使用 `DPMoEEngineCoreActor(EngineCoreActorMixin, DPEngineCoreProc)`）。

- **复用部分**：EngineCore 初始化、Scheduler、Executor、两种 step、batch queue、ZMQ 收发线程、busy loop、pause、shutdown 与 utility dispatch。
- **替换部分**：生命周期交由 Ray actor 管理；地址创建前已知，因此 `_perform_handshakes()` 直接 `yield self.addresses`；在 `__init__` 尽早设置分配到的物理 GPU；用空方法 `wait_for_init()` 供 `ray.get()` 等待初始化完成。

```mermaid
classDiagram
    class EngineCore {
      +step()
      +step_with_batch_queue()
      +shutdown()
    }
    class EngineCoreProc {
      +run_busy_loop()
      +process_input_sockets()
      +process_output_sockets()
    }
    class EngineCoreActorMixin {
      +_set_visible_devices()
      +_perform_handshakes()
      +wait_for_init()
      +run()
    }
    class EngineCoreActor
    EngineCore <|-- EngineCoreProc
    EngineCoreProc <|-- EngineCoreActor
    EngineCoreActorMixin <|-- EngineCoreActor
```

> **读图方法：** 类图表示继承组装而非调用顺序：主链 `EngineCore -> EngineCoreProc` 保留全部运行时机制，`EngineCoreActorMixin` 只覆盖部署、GPU 可见性和握手入口。

[源码] `vllm/v1/engine/core.py` - `EngineCoreActorMixin`、`EngineCoreActor`、`DPMoEEngineCoreActor`

## 3.16 四条完整调用链

把前面拆开的模块重新串起来，下面四条主路径覆盖了控制面最常见的使用方式。阅读时注意分辨每条箭头有没有跨线程或跨进程。

### 3.16.1 离线 in-process

同进程模式下由调用线程一路执行到底，没有后台 busy loop 和 ZMQ：

```text
OfflineInferenceMixin._run_engine  [vllm/entrypoints/common/offline.py]
-> LLMEngine.step -> InprocClient.get_output -> EngineCore.step_fn
-> Scheduler.schedule -> Executor.execute_model(non_block=True)
-> _wait_for_output (若 None 再 sample_tokens)
-> _process_aborts_queue -> Scheduler.update_from_output
-> OutputProcessor.process_outputs
```

### 3.16.2 离线 multiprocess

离线默认多进程下，前端同步阻塞等本地队列，内核在独立进程中持续推进：

```text
LLMEngine.step -> SyncMPClient.get_output -> local outputs_queue.get
<- SyncMPClient output thread <- ZMQ PULL
<- EngineCoreProc output thread <- output_queue <- busy loop step
```

### 3.16.3 在线 async multiprocess

在线服务把请求提交与输出分拣完全解耦，由单条 `output_handler` 协程统一分发：

```text
AsyncLLM.generate -> AsyncMPClient.add_request_async -> ZMQ ROUTER / DEALER
-> EngineCoreProc input thread (preprocess_add_request) -> input_queue
-> busy loop step -> output_queue -> EngineCoreProc output thread
-> ZMQ PUSH / PULL -> AsyncMPClient output task -> AsyncLLM output handler
-> per-request RequestOutputCollector -> generate yields RequestOutput
```

### 3.16.4 Utility call

管理类控制命令（pause、sleep、profile、LoRA、健康探针等）经同一 RPC 通道往返：

```text
frontend method -> client call_utility[_async] (call_id -> Future)
-> UTILITY(call_id, method, args) -> EngineCoreProc._invoke_utility_method
-> UtilityOutput(call_id, result or failure) -> client resolves Future
```

## 3.17 调试方法

遇到控制面异常时，可按以下四类常见症状逐段定位。

### 3.17.1 请求提交后没有输出

沿 3.16.3 逐跳排查：`OutputProcessor` 是否已登记请求 -> client 是否发出 `ADD` -> input thread 预处理是否报错 -> Scheduler 是否有请求且未 pause -> `step_with_batch_queue` 是否仅处于填队期返回 `None` -> output thread 与前端 `output_handler` 是否存活。

### 3.17.2 CPU 高但 GPU 没工作

依次检查 `model_executed` 是否持续为 `False`、Scheduler 是否卡在远端 KV 等待或延迟释放、pause/DP wave 是否让 `has_work()` 恒为真，必要时配置 `WatchdogConfig.dump_dir`（3.10.4）抓取线程栈。

### 3.17.3 服务卡在启动

先区分停在 `HELLO`/`READY` 握手、模型加载与 KV profile/warmup，还是 MPClient 等各 rank 发回 `EngineCoreReadyResponse`。`VLLM_ENGINE_READY_TIMEOUT_S` 单位为秒（默认 600，poll 时换算毫秒），切忌只靠加长超时掩盖内核已崩溃。

### 3.17.4 关闭时状态异常

同时核对 `VllmConfig.shutdown_timeout`、`shutdown_state`、新 `ADD` 是否被拒、`batch_queue` 是否有未完成 Future，以及 `output_queue` 是否发完 abort/final 输出。

## 3.18 可运行教学实验

教学模型位于 [`examples/ch03_engine_core_loop.py`](../../examples/ch03_engine_core_loop.py)，纯 Python 标准库实现，无需 GPU 即可本地验证本章核心控制流：

```bash
python3 examples/ch03_engine_core_loop.py
python3 -m unittest tests/test_ch03_engine_core_loop.py
```

示例核心输出：

```text
tick=0 launched=True queue=1 outputs=None
tick=1 launched=True queue=1 outputs=(EngineCoreOutput(request_id='req-0', token_ids=(100,), finish_reason=None),)
tick=2 launched=True queue=1 outputs=(EngineCoreOutput(request_id='req-0', token_ids=(101,), finish_reason=None),)
tick=3 launched=False queue=0 outputs=(EngineCoreOutput(request_id='req-0', token_ids=(102,), finish_reason='length'),)
```

| 教学不变量 | 对应上游行为 |
|---|---|
| async + no multiprocessing 被拒绝 | `EngineCoreClient.make_client` |
| 普通 step 同轮等待 Future | `EngineCore.step` |
| abort 在 update 前处理 | `EngineCore._process_aborts_queue` |
| batch queue 先填后排、FIFO | `appendleft` + `pop` |
| keep pause 冻结调度 | `PauseState.PAUSED_ALL` |
| executor failure 为 fatal | `EXECUTOR_FAILED` dispatch |
| 零秒 shutdown 立即 abort 请求 | `EngineCoreProc._handle_shutdown` |

**边界说明：** 教学模型的 `step_with_batch_queue()` 已对齐上游队列未满时的早返回条件（`model_executed or can_schedule()`），但未模拟 `deferred_step` 与 PP 空槽准入 `_wait_for_new_request()`；此外模型不区分 `kv_holding_waiting` 与普通 `waiting`，token 直接按位置生成，且未模拟 token budget、KV block、structured output、ZMQ、CUDA stream 与 collective，只验证控制流顺序，不代表性能。

## 3.19 推荐源码阅读路线

按“从外到内、先主干后异常”的顺序通读控制面源码：

1. `LLMEngine.__init__` 与 `step`；`AsyncLLM.__init__`、`generate` 与 `_run_output_handler`。
2. `EngineCoreClient.make_client` 与三种 client 的 `add_request`/`get_output`。
3. `EngineCore.__init__` 与 `_initialize_kv_caches`。
4. `EngineCore.step` 对照 `step_with_batch_queue`。
5. `EngineCoreProc.run_busy_loop`、`_process_input_queue`、`_process_engine_step` 及两个 socket 线程。
6. pause、sleep、shutdown、watchdog、engine dead 与 `check_health_generate`。
7. 最后扫一遍 `EngineCoreActorMixin`，只记覆盖点。

每读一个方法，顺手标四项：**所在进程/线程、输入类型、输出类型、改写的持久状态**。

## 3.20 常见误解与修正

初读本层代码时最常见的 8 个误区：

1. **`LLMEngine` 是旧 V0 内核。** Legacy 只指同步兼容门面，内核仍是 V1 `EngineCore`。
2. **`AsyncLLM` 自己跑 step loop。** 主循环在独立进程 `EngineCoreProc`，`AsyncLLM` 负责提交与分发输出。
3. **`non_block=True` 后 step 立刻返回。** 普通 `step()` 紧接着会 `_wait_for_output(future)` 等待完成。
4. **input thread 直接改 Scheduler。** 它只做 IO 与预处理，Scheduler 主状态归主线程独占。
5. **关掉 `enable_shm_tensor_arena` 就不用共享内存。** `MultiprocExecutor` 的 `MessageQueue` 默认就用 `ShmRingBuffer` 传本机小消息，arena 只额外优化 `>= 8 MiB` 的连续 CPU tensor。
6. **batch queue 是用户请求队列。** 它放的是已提交执行的 batch Future，不是等待准入的请求队列。
7. **pause 就是 shutdown。** pause 可保留模型并 resume；shutdown 不可逆。
8. **所有错都变 `EngineDeadError` / Ray Actor 重写了内核。** 单请求错可局部返回，致命故障才标 `engine_dead`；Ray Actor 仅靠 mixin 替换部署、GPU 可见性与握手。

## 3.21 本章小结

前后端分离使 vLLM 在保持同一套 Scheduler 算法的前提下，同时支撑同步离线、异步在线、同进程调试、多进程隔离、DP 与 Ray 部署。普通 `step()` 始终守住“schedule -> execute -> wait/sample -> process aborts -> update -> emit”的顺序；`EngineCoreProc` 用三条 CPU 通道把网络 IO 与调度解耦；`batch_queue` 按 `PP + async_scheduling_depth - 1`（开启异步调度时）把提交与结算拆开。

下一章深入 `Scheduler` 内部，看每个 step 怎样选请求、切 token 预算，以及 continuous batching 如何自然涌现。

## 3.22 自检问题

第一遍先完成前 4 题，后 4 题留作第二遍对照练习；建议合上正文用自己的话作答并画出数据流。

1. 为什么 `LLMEngine` 叫 Legacy 却仍属于 V1 路径？`InprocClient.get_output()` 与 `SyncMPClient.get_output()` 分别在等什么？
2. 为什么 EngineCore 必须先建 Executor 并测完显存、初始化 KV，再建 Scheduler？启动后还会有哪些配置回写？
3. 为什么在线 `asyncio` 模式下必须搭配多进程（同进程异步会直接抛出 `NotImplementedError`）？进程隔离解决了什么问题，又不能自动解决什么？
4. `non_block=True` 为何不代表普通 `step()` 不阻塞？`_wait_for_output()` 在多进程下还会顺带做什么，又为何把 `UTILITY` 暂存到 `_deferred_inputs`？
5. `ABORT` 为什么同时进入 `aborts_queue` 和 `input_queue`？若把 `_process_aborts_queue()` 挪到 `update_from_output()` 之后会产生什么竞态？
6. `batch_queue` 为何用 `appendleft()` 配 `pop()`？容量公式里为何出现 `PP + async_scheduling_depth - 1`？`model_executed` 又为何不等价于“返回用户 token”？
7. 对比 pause 的 `wait` 与 `keep` 模式、以及 `pause_generation` 与 `pause_scheduler` 的差异；再对比 `shutdown_timeout == 0` 与优雅 drain。
8. 请求级错误与 executor 致命故障的传播路径有何不同？在线服务为何在 `/health` 之外还提供 `/health_generate`？

## 3.23 源码追踪题

把概念落回代码，逐题从入口追到状态变化与进程/线程边界：

1. 从 `LLMEngine.from_engine_args()` 追到 `VllmConfig`、`EngineCoreClient.make_client()` 和 `Executor.get_class()`。
2. 在 `EngineCore._initialize_kv_caches()` 中标出四段初始化流程、auto-fit 回写 `update_max_model_len`，以及 `EngineCoreProc._make_ready_response()` 向前端的回写。
3. 定位 `VllmConfig.max_concurrent_batches`，并对照普通 `EngineCore.step()` 与 `step_with_batch_queue()`，追踪 FIFO、`self.deferred_step` 与 `_wait_for_new_request()`。
4. 从 ZMQ `ABORT` 帧一路追到 `aborts_queue` / `input_queue` 与 `Scheduler.finish_requests()`，并对照 `test_abort_during_final_step`。
5. 追踪 `pause_generation()`、`resume_scheduler()` 与 `_finish_pause()`，并从 `executor_fail_callback` 追到前端抛出 `EngineDeadError`。
6. 对比普通 `EngineCoreProc._perform_handshakes()` 与 `EngineCoreActorMixin._perform_handshakes()`，确认 Ray `EngineCoreActor` 复用与替换的边界。

## 3.24 参考答案

先独立思考上面的自检问题，再展开以下要点对照。

<details>
<summary>1. Legacy 含义与两个 get_output</summary>

`LLMEngine` 的 Legacy 指兼容同步离线 API，内部创建的仍是 V1 `InputProcessor`、`OutputProcessor` 与 `EngineCoreClient`。`InprocClient.get_output()` 直接在当前线程推进 `EngineCore.step_fn()` 等待 executor Future；`SyncMPClient.get_output()` 阻塞等待输出线程从 ZMQ 收入本地 `outputs_queue` 的结果。
</details>

<details>
<summary>2. 初始化顺序与启动后回写</summary>

只有 Executor 加载模型并实测可用显存后，才能规划出定稿的 `KVCacheConfig` 供 Scheduler 创建 block manager。启动后若 auto-fit（或 `extensible_kv_cache` 阶段）缩小 `max_model_len`，会经 `update_max_model_len` 回写到 Worker 与 Speculator；多进程下还会通过 `EngineCoreReadyResponse` 向前端回写最终的 `max_model_len`、`num_gpu_blocks`、`block_size`、`mamba_block_size` 与 `effective_attention_block_size`。
</details>

<details>
<summary>3. 为什么 asyncio 必须搭配多进程</summary>

`EngineCore` 主循环里的调度、KV 管理与同步提交属于 CPU 密集同步代码，塞进同进程 `asyncio` 事件循环既不会自动让出协程，还会在 CPython GIL 下与前端 HTTP/SSE、分词和输出处理互相阻塞；拆成独立进程才能让两端独立推进并划清故障边界（因此 `asyncio_mode=True, multiprocess_mode=False` 直接抛 `NotImplementedError`）。但进程隔离不等于自动重启：内核崩溃后 `MPClient` 标 `engine_dead`、抛 `EngineDeadError`，默认错误处理会令服务退出而非原地重建引擎。
</details>

<details>
<summary>4. non_block 与 _wait_for_output 边界</summary>

`non_block=True` 只表示 executor 返回 `Future`，普通 `step()` 紧接着就会 `_wait_for_output(future)` 等待完成。多进程下等待期间会通过 `_handle_inputs_while_waiting()` 短时轮询处理步内安全的 `ADD`/`ABORT`/`EXECUTOR_FAILED`/`WAKEUP`，而将可能改变全局状态或需要步间隙执行的 `UTILITY` 暂存到 `_deferred_inputs`，待本步结束后再处理。
</details>

<details>
<summary>5. Abort 双队列与竞态顺序</summary>

`aborts_queue` 是快车道，确保在 GPU 返回后、`update_from_output()` 之前立即将请求标为 `FINISHED_ABORTED`；`input_queue` 是保序车道，防止 `ABORT` 跑过同源 `ADD` 导致泄漏，且 Scheduler abort 幂等故双路安全。若把 `_process_aborts_queue()` 挪到 `update_from_output()` 之后，在最后一步执行期间取消的请求会被错判为正常生成结束。
</details>

<details>
<summary>6. Batch queue、容量公式与 model_executed</summary>

新 Future 从左端 `appendleft()`、结算从右端 `pop()` 形成 FIFO。开启异步调度时容量为 `PP + async_scheduling_depth - 1`：流水线至少需要 `PP` 个在途 batch 填满各 stage，异步调度再提前多排 `async_scheduling_depth - 1` 步与 GPU 重叠。`model_executed` 在普通 `step()` 中表示 `total_num_scheduled_tokens > 0`（`step_with_batch_queue()` 中纯多模态编码实例保持 `False`）：空步或仅推进 connector 时未执行 token，而执行了 prefill chunk 也不一定立刻输出文本。
</details>

<details>
<summary>7. Pause 模式、双入口与 Shutdown 策略</summary>

`wait` 允许 `running` 与 `kv_holding_waiting` 继续 drain，`keep` 冻结调度（若 `clear_cache=True` 会重置 running）。用户入口 `pause_generation` 在 `abort`/`wait` 下置 `reject_new_requests=True` 以 503 拒收新请求，在 `keep` 下保留多模态处理器缓存；内部 `pause_scheduler` 不开启拒收开关。Shutdown 不可逆：`shutdown_timeout == 0` 立刻把全部未完成请求标为 `FINISHED_ABORTED` 并发送 abort outputs，大于 0 时允许在 `SHUTTING_DOWN` 态内拒收新请求并排空在途工作，直到 `has_work()` 为假后退出。
</details>

<details>
<summary>8. 两类错误与两个健康检查</summary>

单请求预处理或参数校验失败经 `_handle_request_validation_error()` / `_handle_request_preproc_error()` 仅失败该请求，不拖垮引擎；executor 致命故障经 `EXECUTOR_FAILED` 中断主循环、发 `ENGINE_CORE_DEAD`（并由 liveness monitor 兜底），使前端置 `engine_dead` 并统一抛 `EngineDeadError`。`/health` 只检查前端本地 `errored` 标志，无法发现内核假活；`/health_generate` 经 utility RPC 探查每个 rank（忙碌返 `BUSY` 不加压，空闲跑 `_probe_forward()`，DP 下为空操作防死锁）。
</details>

## 3.25 源码与资料索引

按主题列出本章核心源码、测试与教学实验入口（优先按路径与符号定位）：

- `vllm/engine/arg_utils.py`：`EngineArgs.create_engine_config`
- `vllm/config/vllm.py`、`vllm/config/scheduler.py`、`vllm/config/parallel.py`：`VllmConfig.__post_init__`、`max_concurrent_batches`、`async_scheduling_depth`、`enable_shm_tensor_arena`
- `vllm/config/watchdog_config.py`、`vllm/utils/watch_dog.py`：`WatchdogConfig`、`ThreadedWatchDog`、`dump_stack`
- `vllm/v1/engine/llm_engine.py`、`vllm/v1/engine/async_llm.py`：`LLMEngine`、`AsyncLLM`、`generate`、`_run_output_handler`、`pause_generation`、`check_health_generate`
- `vllm/v1/engine/core_client.py`：`EngineCoreClient.make_client`、`InprocClient`、`SyncMPClient`、`AsyncMPClient`、`DPAsyncMPClient`、`DPLBAsyncMPClient`、`start_engine_core_monitor`、`call_utility_all_async`、`call_utility_consensus_async`
- `vllm/v1/engine/core.py`：`EngineCore`、`_initialize_kv_caches`、`step`、`step_with_batch_queue`、`_wait_for_new_request`、`EngineCoreProc`、`DPEngineCoreProc`、`EngineCoreActorMixin`、`EngineCoreActor`
- `vllm/v1/engine/__init__.py`、`vllm/v1/engine/coordinator.py`：`EngineCoreReadyResponse`、`EngineCoreRequestType`、`EngineHealthState`、`DPCoordinatorProc`
- `vllm/distributed/device_communicators/shm_broadcast.py`、`vllm/distributed/device_communicators/shm_tensor_arena.py`：`MessageQueue`、`_ArenaPickler`
- `vllm/v1/worker/gpu/spec_decode/speculator.py`、`vllm/entrypoints/serve/instrumentator/health.py`：`DraftModelSpeculator.update_max_model_len`、`health_generate`
- `tests/v1/engine/test_engine_core.py`、`tests/v1/engine/test_batch_queue_pp_admission.py`、`tests/v1/engine/test_abort_final_step.py`、`tests/v1/engine/test_startup_watch_processes.py`、`tests/v1/engine/test_async_llm_health.py`、`tests/v1/engine/test_engine_core_client.py`
- [本项目第 3 章教学模型](../../examples/ch03_engine_core_loop.py)、[第 3 章测试](../../tests/test_ch03_engine_core_loop.py)、[第 3 章实验记录](../../experiments/ch03-engine-core-loop.md)

## 完成状态

这里区分正文完成、静态源码核对和真实 GPU 运行验证。尚未实测的项目不会因为正文完整而被标成已验证。

- [x] 解释 Engine 前端、client、EngineCore 与 EngineCoreProc 边界。
- [x] 追踪 `EngineArgs -> VllmConfig -> Executor/EngineCore` 初始化链与配置回写。
- [x] 覆盖 Inproc、同步 MP、异步 MP 与 DP client 分支。
- [x] 逐阶段解释普通 `step()` 与 `step_with_batch_queue()`（含 `async_scheduling_depth`、`deferred_step` 与 PP 空槽准入）。
- [x] 画出 input thread、busy loop、output thread、ZMQ 与 `MessageQueue` 共享内存边界。
- [x] 覆盖 abort、pause、sleep、shutdown、watchdog、executor failure 与 `/health_generate`。
- [x] 解释 Ray `EngineCoreActor` 的复用边界。
- [x] 提供标准库教学模型、8 个单元测试和实验记录。
- [ ] 在真实 NVIDIA GPU 上采集 Future、CUDA stream 与 batch queue 时间线。
- [ ] 启动真实在线服务验证信号、ZMQ、`/health_generate` 和 `EngineDeadError` 传播。

本章正文已经完整，`content_complete=true`。当前环境缺少可用 vLLM GPU runtime，
因此 `runtime_verified=false`，待 GPU 动态验证，状态为 `draft`。
