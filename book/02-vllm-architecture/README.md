---
title: "第02章 vLLM 全景与一次请求的生命周期"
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
scope: "V1 文本生成主链；覆盖离线 LLM.generate 和 OpenAI-compatible 在线 chat 入口"
prerequisites:
  - 第01章
---

# 第02章 vLLM 全景与一次请求的生命周期

> 调用 `LLM.generate()` 或发送一条 HTTP 请求后，数据究竟经过哪些对象、线程、
> 进程和设备？

## 本章定位

第 01 章解释了一个 decoder-only Transformer 怎样预测下一个 token。本章把镜头拉远：
模型只是 vLLM 的一个执行部件。一个可用的推理系统还要接收请求、渲染 chat template、
做 tokenization、检查参数、管理并发、选择当前要算的 token、组织 GPU 输入、把 token
重新解码成文本，并在客户端断开时及时释放状态。

本章先建立全书最重要的一张地图。后续章节会分别放大其中的局部：

- 第 03 章：Engine、EngineCore、IPC 和主循环。
- 第 04 章：Scheduler 与 Continuous Batching。
- 第 05 章：KV Cache block 的生命周期。
- 第 06 章：block table 怎样变成 attention 的真实寻址。
- 第 07 章：Executor、Worker、Model Runner 和 Sampler。

本章以当前固定 revision 的 **V1 文本生成路径**为准。多模态、pooling、beam search、
structured output、speculative decoding 和分离式 prefill/decode 只在它们改变主链边界时
指出，不展开内部算法。

本章绑定源码 revision `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`（vLLM `main`，2026-12-25 核对源码）。

## 阅读目标

读完本章后，你应该能够：

1. 分清 offline `LLM.generate()` 和 online OpenAI-compatible API 的前端差异。
2. 解释 Renderer、InputProcessor、Engine client、EngineCore、Scheduler、Executor、
   OutputProcessor 各自负责什么。
3. 画出一个请求从 JSON 或 Python 对象到 GPU，再回到文本的完整路径。
4. 区分 `EngineInput`、`EngineCoreRequest`、`Request`、`SchedulerOutput`、
   `ModelRunnerOutput`、`EngineCoreOutput` 和 `RequestOutput`。
5. 指出哪些边界是普通函数调用，哪些是 asyncio queue、线程队列、ZMQ 或 GPU 执行。
6. 解释客户端取消后 abort 为什么必须同时清理前端状态和 EngineCore 状态。
7. 不再把 `LLMEngine`、`AsyncLLM`、`EngineCore`、Worker 和模型混成一个“引擎”。

## 如何阅读本章

这一章最容易卡壳的地方不是数学，而是类名太多。不要尝试一次记住所有对象；先把
一次请求当成一张工单，观察它如何经过“接单、标准化、排队、执行、交付”五个阶段。
之后再把 Renderer、EngineCore、Scheduler、Worker 和 OutputProcessor 放回对应阶段。

第一次阅读只追一条普通文本生成的 happy path，看到多模态、structured output、DP
或异常分支时先知道它挂在哪里即可。第二次阅读再区分函数调用、线程队列、ZMQ 和 GPU
边界，因为同一个 Python 方法名跨过这些边界后，性能和失败传播方式会完全不同。

本章不要求你理解 attention kernel。你需要建立的是系统地图：谁拥有请求状态，谁拥有
调度权，谁拥有设备内存，谁把 token 还原成用户看到的文本。后续章节都是对这张地图的
局部放大。

**先分清三种并发对象。** 进程拥有自己的内存空间；线程共享所在进程的内存；
asyncio task 是事件循环调度的一段协程，在 `await` 等待时允许其他 task 继续。
ZMQ 负责进程间 IPC 消息传递，SSE 负责向前端 HTTP 客户端持续推送事件；它们解决的是系统层通信与异步并发，不参与模型内部张量的数值并行计算。

**第一遍走法：** 读 2.1–2.12，再运行 2.17 的模拟器；用 2.14 检查取消路径。
**停下来追：** token ID 已从 GPU 返回，为什么用户还没看到文字？先查 OutputProcessor
的增量解码，再查 collector 与 SSE；模型输出不直接等于 HTTP 输出。

## 2.1 为什么模型外面还需要一套系统

只看单个请求，推理循环似乎很简单：

```text
prompt -> tokenize -> model.forward -> sample -> decode -> text
```

但服务面对的是持续到达、长度不同、参数不同的许多请求。一个请求可能有 2,000 个
prompt token，只生成 8 个 token；另一个 prompt 很短，却要生成 1,000 个 token。它们
到达时间不同，也可能中途取消。如果每个请求独占 GPU 直到结束，就会出现三个问题：

1. **GPU 利用率低。** Decode 每步通常只有少量新 token，单请求难以填满 GPU。
2. **KV Cache 浪费。** 按最大长度为每个请求连续预留显存，会产生大量空洞。
3. **延迟失控。** 一个长请求会阻塞后到达的短请求，流式响应和取消也很难处理。

vLLM 的系统价值可以先压缩为一句话：

> 前端把不同形式的用户请求统一成内部请求；EngineCore 在每个 step 重新决定算谁；
> 执行层把这一轮 token 工作变成 GPU 计算；输出层再把增量 token 还原成用户协议。

```mermaid
flowchart LR
    U["用户输入"] --> F["Frontend\n协议与输入处理"]
    F --> C["EngineCore\n调度与资源协调"]
    C --> E["Executor / Worker\n模型执行"]
    E --> G[("GPU")]
    G --> E
    E --> C
    C --> O["OutputProcessor\n增量解码与完成判断"]
    O --> U2["Python 对象或 SSE"]
```

> **读图方法：** 从左到右看一条请求如何穿越四个环节：前端把输入标准化后交给 EngineCore，EngineCore 协调执行层把任务送上 GPU，拿到新 token 后再交回 OutputProcessor 还原成文本或 SSE。第一遍先记住“GPU 只见执行层、用户只见前端”，第二遍再把具体类名填入对应方框。

这张图有两个重要含义：

- 模型并不理解 HTTP、chat message、SSE 或用户提供的 request ID。
- API Server 不直接决定 GPU 当前计算哪些 token；这个决定属于 Scheduler。

## 2.2 三层心智模型：协议面、控制面、数据面

为了避免被类名淹没，可以先把整个系统分成三层。

### 协议面

协议面面对用户，处理 Python API、HTTP、OpenAI-compatible schema、chat template、
tokenization、流式 JSON、tool/reasoning parser 等问题。

典型对象：

- `LLM`
- `OpenAIServingChat`
- `OnlineRenderer` / `BaseRenderer`
- `InputProcessor`
- `OutputProcessor`

### 控制面

控制面维护请求状态和资源决策。它传递的主要是 request metadata、token 预算、block
ID、完成状态，而不是模型的大型 activation tensor。

典型对象：

- `EngineCoreClient`
- `EngineCore`
- `Scheduler`
- `KVCacheManager`
- `SchedulerOutput`

### 数据面

数据面把调度结果变成 device tensor 和 kernel 执行，包括模型权重、hidden states、
KV Cache、attention、sampling 以及必要的 collective。

典型对象：

- `Executor`
- `Worker`
- `GPUModelRunner`
- 模型 `torch.nn.Module`
- attention backend 和 CUDA/Triton kernel

### 生活化类比：现代餐厅运作系统

初学者在第一次面对 `Renderer`、`InputProcessor`、`EngineCoreClient`、`EngineCore`、`Scheduler`、`Worker`、`ModelRunner`、`OutputProcessor` 等十几个类时，很容易掉进“类名迷宫”。先把 vLLM 想象成一家高度工业化的现代中餐厅，就能快速对齐角色：

| 餐厅角色与运作流程 | vLLM 对应组件 | 在系统中所处的责任面 |
|---|---|---|
| **顾客点单与菜品清单** | 用户 HTTP API / OpenAI 格式输入 | 外部输入 |
| **前厅接待与点菜员** | `Renderer` & `InputProcessor` | **协议面**：把顾客口语化的点单转换成后厨能认的标准工单（`EngineCoreRequest`），并校验规格与忌口 |
| **前厅对讲机 / 传菜铃** | `EngineCoreClient`（IPC 通信） | **协议与控制面边界**：在多进程路径传递工单；同步/异步等待方式取决于 client 类型 |
| **后厨调度总管 / 领班** | `EngineCore` & `Scheduler` | **控制面**：根据请求进度、token 预算与 KV 容量，在每一个出菜节拍决定本轮计算哪些请求（`SchedulerOutput`） |
| **调料库管员** | `KVCacheManager` | **控制面**：管理公用酱料与已腌制好的半成品（KV Block），告诉总管还能不能接新菜、哪些桌可以复用老汤（Prefix Cache） |
| **各灶台大厨工位** | `Executor` & `Worker` | **数据面**：管理特定的一台或多台燃气灶（GPU），负责提前把锅烧热、准备设备执行环境 |
| **炒锅与装盘托盘** | `GPUModelRunner` | **数据面**：把总管派来的单子倒进锅里，装配成火候所需的数据结构（Tensor），驱动锅内翻炒（Model Forward） |
| **出菜检验打包装盒员** | `OutputProcessor` | **协议面交付层**：从后厨接过刚出锅的菜，核对是否上齐，把 token 逐个转换回人类可读的文字，流式交付给顾客（SSE 响应） |

类比只用来建立职责分工的直觉，不代表真实对象一一对应独立进程：Model Runner 负责组织计算，模型与 GPU 算子负责数值运算；OutputProcessor 生成用户层输出，SSE 格式由 API 层包装。

### 软件工程基础：进程、线程与协程边界

在深入具体类之前，需要先分清三类并发抽象，因为它们在 vLLM 中承担着完全不同的职责：

- **进程**：拥有独立的虚拟地址空间；多个进程仍可映射同一共享内存。常见启用 GIL
  的 CPython 部署中，各进程的解释器锁独立，能减少前后端争用；但资源竞争和故障传播
  仍可能跨进程发生，不能假设后端崩溃对服务没有影响。
- **线程**：共享所在进程的地址空间，但有自己的执行栈。启用 GIL 的 CPython 中，
  同一解释器通常不能让多个线程同时执行 Python 字节码；释放 GIL 的扩展与阻塞 I/O
  可以重叠。不能把这个限制推广到所有 Python 实现或 free-threaded 构建。
- **异步协程/task**：在事件循环内协作推进，等待尚未就绪的操作时可让出执行机会。
  切换 task 不需要每次都切换 OS 线程，但事件循环仍有调度成本；并非遇到任意
  `await` 都一定让出执行。直接在协程中执行长时间同步计算仍会阻塞该事件循环。

[Python 官方说明](https://docs.python.org/3/howto/free-threading-python.html)区分了启用
GIL 与 free-threaded 构建；本书常见部署的 GIL 解释都基于默认启用 GIL 的 CPython。

```mermaid
flowchart TB
    subgraph P["协议面 (CPU)"]
        API["Python / HTTP API"]
        R["Renderer"]
        IP["InputProcessor"]
        OP["OutputProcessor"]
    end
    subgraph C["控制面 (CPU)"]
        CL["EngineCoreClient"]
        EC["EngineCore"]
        S["Scheduler"]
        KVM["KV Cache metadata"]
    end
    subgraph D["数据面: CPU 派发与 GPU 计算"]
        EX["Executor"]
        W["Worker / Model Runner"]
        M["Model + Sampler"]
        KV[("GPU KV tensors")]
    end
    API --> R --> IP --> CL --> EC
    EC --> S
    S <--> KVM
    S -->|"调度结果交回 EngineCore"| EC
    EC --> EX --> W --> M
    M <--> KV
    M --> W --> EX --> EC --> CL --> OP --> API
```

> **读图方法：** 这张图把全系统分成协议面、控制面、数据面三块。第一遍从顶部的 `API` 往下追一条去程路径，经 `Renderer -> InputProcessor -> EngineCoreClient -> EngineCore -> Scheduler`，再进入 `Executor -> Worker -> Model`；第二遍看回程箭头如何经 `Model -> Worker -> Executor -> EngineCore -> EngineCoreClient -> OutputProcessor` 回到 `API`，同时记住每个方框之间的跨层边界可能是函数调用，也可能是 IPC 或 GPU 派发。

注意：这是**职责分层**，不等于固定的进程分层。`UniProcExecutor` 会让逻辑 Worker
对象与 EngineCore 位于同一个操作系统进程；`MultiprocExecutor` 或 Ray 才会把 Worker
放到其他进程。2.7 节会专门拆清这一点。

## 2.3 两个主要入口

> **本节先看：** vLLM 最常用的两条入口是离线 Python API（`LLM.generate()`）和在线 HTTP 服务（OpenAI-compatible chat API）。它们在前端形态上差异很大，但在进入 `EngineCoreClient` 后会汇合到同一套控制面和数据面。

### 离线入口：`LLM.generate()`

离线推理适合脚本、评测、批处理和数据生成。调用者提交一组 prompt，函数通常等到
全部请求结束后返回 `list[RequestOutput]`。

```python
from vllm import LLM, SamplingParams

llm = LLM(model="your-model")
outputs = llm.generate(
    ["Explain KV cache", "Explain continuous batching"],
    SamplingParams(temperature=0, max_tokens=64),
)
```

当前源码中的主干是：

```text
LLM.generate
  -> OfflineInferenceMixin._run_completion
  -> OfflineInferenceMixin._add_completion_requests
  -> OfflineInferenceMixin._preprocess_cmpl_one -> BaseRenderer.render_cmpl
  -> OfflineInferenceMixin._add_request -> LLMEngine.add_request
  -> OfflineInferenceMixin._run_engine
       while has_unfinished_requests():
           LLMEngine.step()
```

`LLM.generate()` 自己没有写模型循环。它先检查 `runner_type` 是否为 `"generate"`、补默认
`SamplingParams`，然后交给 `OfflineInferenceMixin._run_completion()`。`_add_request()` 会把
`SamplingParams.output_kind` 设为 `FINAL_ONLY` 并分配递增数字 ID；`_run_engine()` 持续调用
`LLMEngine.step()`，只收集 `output.finished` 的结果，最后按 `int(x.request_id)` 排序，
保证返回顺序与输入顺序一致，即使短请求先完成。

[源码] `vllm/entrypoints/llm.py` - `LLM.generate`

[源码] `vllm/entrypoints/common/offline.py` -
`OfflineInferenceMixin._run_completion`、`_add_completion_requests`、`_add_request`、`_run_engine`

### 在线入口：OpenAI-compatible chat API

在线服务面对的是 HTTP 请求和异步并发。以 chat completion 为例，入口接收到
`ChatCompletionRequest` 后，要先校验模型、渲染消息、计算 `max_tokens`、构造
`SamplingParams`，再从 `AsyncLLM.generate()` 得到一个异步生成器。

```text
POST /v1/chat/completions
  -> OpenAIServingChat.create_chat_completion
  -> OpenAIServingChat._create_chat_completion
  -> OpenAIServingChat.render_chat_request
  -> OnlineRenderer.render_chat
  -> AsyncLLM.generate
  -> per-request RequestOutputCollector
  -> stream generator / full generator
  -> JSON or data: ...\n\n
```

当 `stream=true` 时，API 层遍历 `RequestOutput`，组装
`ChatCompletionStreamResponse`，最终写成 SSE：

```text
data: {"id":"chatcmpl-...","choices":[...]}

data: [DONE]
```

这里有两层“流”，而且第二层本身又分成“对象流”和“SSE 文本序列化”两段：

1. `AsyncLLM.generate()` 产生 vLLM 内部的 `RequestOutput` 异步流。
2. `chat_completion_stream_generator_raw()` 消费 `RequestOutput`，交给 reasoning/tool
   解析器（每个 choice 一个 `ChatStreamProcessor`），产出 `ChatCompletionStreamResponse` 或
   `ErrorResponse` 对象，不直接拼接 SSE 文本；外层 `chat_completion_stream_generator()`
   再把每个对象序列化为 `data: ...\n\n`，序列化出错时输出错误 chunk，最后统一补
   `data: [DONE]`。其他兼容端点（如 Cohere、Anthropic）可以复用同一个 raw 对象流并自行序列化。
3. 非流式路径 `chat_completion_full_generator()` 则调用公共函数 `assemble_chat_message_fields()`
   拼装最终消息字段，避免各处重复实现 tool-choice 与 reasoning 组装逻辑。

模型和 EngineCore 都不负责 JSON 序列化。

```mermaid
flowchart LR
    GEN["AsyncLLM.generate\nRequestOutput 异步流"] --> RAW["chat_completion_stream_generator_raw\nreasoning/tool 解析\n产出对象流"]
    RAW --> SER["chat_completion_stream_generator\nmodel_dump_json 并加 data: 前缀"]
    SER --> SSE["SSE 响应\ndata: JSON 若干条\n最后 data: [DONE]"]
    RAW -.-> OTH["Cohere / Anthropic 等端点\n复用对象流并自行序列化"]
    FULL["chat_completion_full_generator"] --> ASM["assemble_chat_message_fields\n组装非流式消息字段"]
```

> **读图方法：** 先沿上方实线从左向右看：一条流式响应依次经过 `AsyncLLM.generate`、raw 对象生成、JSON/SSE 包装到达客户端；中间的虚线说明其他协议端点复用 raw 对象流而不重复写解析逻辑；下方单独一行是非流式路径使用的消息组装函数。

[源码] `vllm/entrypoints/openai/chat_completion/serving.py` -
`OpenAIServingChat.create_chat_completion`、`_create_chat_completion`、
`chat_completion_stream_generator`、`chat_completion_stream_generator_raw`、
`chat_completion_full_generator`

[源码] `vllm/entrypoints/openai/chat_completion/message_assembly.py` -
`assemble_chat_message_fields`

[源码] `vllm/v1/engine/async_llm.py` - `AsyncLLM.generate`

### 两条路径的共享与分叉

> **本节先看：** 下表横向对比离线与在线两条入口。阅读时先看前六行的前端差异，再看最后一行：不管前面长什么样，进入 `EngineCoreClient` 之后的后端完全共享。

| 问题 | 离线 `LLM.generate` | 在线 chat serving |
|---|---|---|
| 用户输入 | Python prompt/list | HTTP JSON messages |
| chat template | `LLM.chat` 时使用 | `OnlineRenderer.render_chat` |
| 请求推进 | 前端循环 `LLMEngine.step()` 取结果；默认后端有独立 busy loop | EngineCore 后台 busy loop |
| 常见 client | 默认 `SyncMPClient`；显式关闭 MP 时为 `InprocClient` | `AsyncMPClient` 或 DP 变体 |
| 输出交付 | 返回最终 `list[RequestOutput]` | 每请求异步 collector，再转 SSE/JSON |
| 取消来源 | 调用方显式 abort | HTTP 断开、task cancel、显式 abort |
| 共同后端 | EngineCore、Scheduler、Executor、Worker、Model Runner | 同左 |

```mermaid
flowchart LR
    subgraph OFF["Offline"]
        PY["LLM.generate"] --> OR["Renderer"]
        OR --> LE["LLMEngine"]
    end
    subgraph ON["Online"]
        HTTP["OpenAI HTTP"] --> OAI["OpenAIServingChat"]
        OAI --> ORE["OnlineRenderer"]
        ORE --> AL["AsyncLLM"]
    end
    LE --> CC["EngineCoreClient"]
    AL --> CC
    CC --> CORE["EngineCore"]
    CORE --> EXEC["Executor / Worker / GPU"]
    EXEC --> CORE
    CORE --> CC
    CC --> OP["OutputProcessor"]
    OP --> RET["最终列表或流式输出"]
```

> **读图方法：** 先分别看左侧上下两个子图（Offline 与 Online），确认它们的入口类和渲染封装不同；再看两条路径在 `EngineCoreClient` 处汇合，之后共用同一条 `EngineCore <-> Executor/Worker/GPU` 与 `OutputProcessor` 主链。

### 协议面扩展入口一览

在线 API Server 通过 `register_api_routers()`（`vllm/entrypoints/launchers/api_server/routers.py`）挂载路由；除了自由文本生成外，还会按模型能力挂载 pooling/embedding、speech-to-text、responses 以及结构化判别接口（`POST /v1/decisions` 与 `POST /v1/systemone`，分别由 `OpenAIServingDecisions` 和 `ServingStructuredDecisions` 处理；当模型不支持时，对应的 FastAPI 路由 `vllm/entrypoints/openai/decisions/api_router.py::create_decision` 与 `vllm/entrypoints/generate/structured_decisions/api_router.py::create_structured_decision` 在检测到 `handler is None` 时抛出 `NotImplementedError`，最终映射为 HTTP 501）。这些入口都停留在**协议面**，把不同 HTTP schema 翻译成引擎调用后，底层仍通过 `EngineClient` / `AsyncLLM` 复用同一套调度与执行内核。

## 2.4 Renderer 与 InputProcessor 不是同一个阶段

初学者常把“输入处理”理解成一个 tokenize 函数。当前 V1 实际上有两层：Renderer 面向用户语义，InputProcessor 面向 EngineCore 契约。

### Renderer：从用户语义到 `EngineInput`

`BaseRenderer`（`vllm/renderers/base.py`）处理靠近用户协议的工作：解析文本/chat messages、套用 chat template（在线路径的 `OnlineRenderer` 还会处理 tool-choice 与 parser 适配）、执行分词与截断、并在入口记录整批共用的 `arrival_time`，最终封装出 `EngineInput`：

```mermaid
flowchart TB
    IN["render_cmpl: prompts\nrender_chat: messages"] --> AT["记录 arrival_time"]
    AT --> KIND{"入口类型"}
    KIND -- "render_cmpl" --> RP["render_prompts\n标准化文本或 token 输入"]
    KIND -- "render_chat" --> RM["render_messages\n套用 chat template"]
    RP --> TK["tokenize_prompts\n分词与截断"]
    RM --> TK
    TK --> PE["process_for_engine\n封装 EngineInput"]
    PE --> OUT["EngineInput\n附 arrival_time"]
```

> **读图方法：** 从上到下沿主干看普通文本与对话输入的共线：先记录 `arrival_time`，按入口类型分别做 prompt 标准化或 chat template 渲染，随后汇合到 `tokenize_prompts` 分词截断，最后由 `process_for_engine` 产出 `EngineInput`。

针对扩展输入形态，这条主链在同一框架内挂接分支：已是 token IDs 的输入跳过分词，需要回显文本（如 echo）且发生截断时会按截断后的 token 反解；多模态请求额外并入 `media_io_kwargs`、执行 multimodal processor 并在展开 placeholder 后做安全截断（不切碎单个媒体片段）；`prompt_embeds` 和 encoder-decoder 则在 `process_for_engine` 中走专用分支。渲染阶段的非法输入统一抛出 `VLLMValidationError`（在线服务归为 4xx）。

[源码] `vllm/renderers/base.py` - `BaseRenderer.render_cmpl`、`render_chat`、`tokenize_prompts`、`process_for_engine`、`validate_token_ids`

[源码] `vllm/renderers/online_renderer.py` - `OnlineRenderer.render_chat`

### InputProcessor：从 `EngineInput` 到 `EngineCoreRequest`

`InputProcessor.process_inputs()` 面向 EngineCore 契约完成准入与封装：

1. 校验 `SamplingParams` / `PoolingParams`、自定义 logits processors、LoRA 与 DP rank。
2. 检查平台限制、prompt 长度与 token ID 范围（`BaseRenderer.validate_token_ids()` 拒绝负数和越界 ID，即使无 tokenizer 也按词表上界检查）。
3. 克隆并补全 request-local 参数（如未指定 `max_tokens` 时按 `max_model_len - prompt_len` 补齐、校验 `min_tokens` 不越界）。
4. 整理多模态 feature（若有），构造可跨进程序列化的 `EngineCoreRequest`。

因此推荐心智模型是两段式：`用户输入 --Renderer--> EngineInput --InputProcessor--> EngineCoreRequest`（若在线路径仍遇到已弃用的 raw prompt 兼容入口，`AsyncLLM` 会通过 `process_inputs_async()` 放到线程池执行，避免阻塞事件循环）。

[源码] `vllm/v1/engine/input_processor.py` - `InputProcessor.process_inputs`、`_validate_prompt_len`

```mermaid
flowchart TD
    A["Chat messages / prompt / token IDs"] --> B["Renderer"]
    B --> C["template + tokenize"]
    C --> D["EngineInput"]
    D --> E["InputProcessor"]
    E --> F{"参数与长度校验"}
    F -->|"失败"| G["VLLMValidationError"]
    F -->|"通过"| H["clone / 补全 params"]
    H --> I["EngineCoreRequest"]
```

> **读图方法：** 从上到下看一条输入经过两层处理：上半段 `Renderer` 产出 `EngineInput`，下半段 `InputProcessor` 在校验通过后才构造可跨进程发送的 `EngineCoreRequest`；任意校验失败都会在进入 EngineCore 之前直接抛出 `VLLMValidationError`。

## 2.5 Request ID 为什么有两份

`InputProcessor.assign_request_id()` 会把用户提供的 ID 保存到
`external_req_id`，并默认给内部 `request_id` 追加 8 个随机字符：

```text
external_req_id = "chatcmpl-42"
internal request_id = "chatcmpl-42-a1b2c3d4"
```

这样做不是装饰。多个调用方可能重复使用同一个外部 ID；若内部 Scheduler、KV Cache
和输出状态直接以它为唯一键，就会互相覆盖。随机化后的 ID 用于内部所有权和资源
管理，外部 ID 用于返回用户、日志关联以及 `abort(internal=False)`。

`OutputProcessor` 维护两张映射表：

```text
external_req_id -> [internal_req_id, ...]
internal_req_id -> RequestState
```

当 `n > 1`（并行采样多条候选）时，一个父请求还会 fan out 成多个 child request。
这说明“一次 HTTP 请求”“一个外部 request ID”“一个 Scheduler request”并不总是一一对应。

在线 `AsyncLLM.add_request()` 处理 `n > 1` 时，先构造全部 child，按 `n` 做一次准入检查
（而不是把每个 child 当独立请求重复准入），然后在第一次跨进程 `await` 之前把全部 child
注册到 `OutputProcessor`，最后才逐个通过 client 发送。这样即使发送中途被取消或失败，
本地也已经知道整个父请求包含哪些 child；异常分支用父请求的内部 ID 执行 `abort` 并重新抛出。

[源码] `vllm/v1/engine/async_llm.py` - `AsyncLLM.add_request`

[源码] `vllm/v1/engine/input_processor.py` - `InputProcessor.assign_request_id`

[源码] `vllm/v1/engine/output_processor.py` - `OutputProcessor.add_request`、
`abort_requests`

```mermaid
flowchart LR
    E["external id\nchatcmpl-42"] --> I1["internal child 0"]
    E --> I2["internal child 1"]
    I1 --> S1["RequestState 0"]
    I2 --> S2["RequestState 1"]
    I1 --> K1["Scheduler / KV state"]
    I2 --> K2["Scheduler / KV state"]
```

> **读图方法：** 从左向右看 `n = 2` 时的 ID 扇出：一个外部 ID 对应两个互不冲突的内部 child ID，每个内部 ID 分别在前后端拥有各自的 `RequestState` 与 Scheduler/KV 状态；排查问题或执行内部取消时都要追踪内部 ID。

## 2.6 EngineCoreClient：相同接口，不同边界

前端不应因为 EngineCore 是否同进程而重写业务逻辑，因此 V1 用
`EngineCoreClient` 抽象请求的发送与结果拉取：

- **`InprocClient`**：直接在当前进程构造 `EngineCore`；`add_request()` 和 `get_output()` 直接做本地函数调用，没有 ZMQ 也没有后台 busy loop。只有在显式设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0` 时才启用；默认同步 `LLMEngine` 使用 `SyncMPClient`。
- **`SyncMPClient`**：同步多进程 client，通过 ZMQ 向后台 `EngineCoreProc` 发送请求，并用输出线程把消息放入本地 `outputs_queue`，`get_output()` 阻塞读取。
- **`AsyncMPClient`**：异步多进程 client，同样使用 ZMQ，由异步接收任务写入 `asyncio.Queue` 供 `AsyncLLM` 的 `output_handler` await；`add_request_async()` 会附带 `client_index`，确保多 API Server 下输出准确回到对应前端。
- **DP 变体**：当 `data_parallel_size > 1` 时，按外部/内部负载均衡选择 `DPAsyncMPClient` 或 `DPLBAsyncMPClient`，保持相同提交与回传契约（DP 多引擎路由与波次协调细节见第 09 章）。

[源码] `vllm/v1/engine/core_client.py` - `EngineCoreClient.make_client`、
`make_async_mp_client`、`InprocClient`、`SyncMPClient`、`AsyncMPClient`、
`DPAsyncMPClient`、`DPLBAsyncMPClient`

```mermaid
flowchart TD
    A{"asyncio_mode?"} -->|"否"| B{"multiprocess_mode?"}
    A -->|"是"| C{"multiprocess_mode?"}
    B -->|"否"| D["InprocClient"]
    B -->|"是"| E["SyncMPClient"]
    C -->|"否"| X["raise NotImplementedError"]
    C -->|"是"| F{"DP size > 1?"}
    F -->|"否"| G["AsyncMPClient"]
    F -->|"是, external LB"| H["DPAsyncMPClient"]
    F -->|"是, internal LB"| I["DPLBAsyncMPClient"]
```

> **读图方法：** 这是一张 `EngineCoreClient.make_client` 的选择决策树。从顶部 `asyncio_mode` 开始向下判断：同步路径（离线 `LLMEngine`）按是否开启多进程落在 `InprocClient` 或 `SyncMPClient`；异步路径（在线 `AsyncLLM`）必须多进程（关闭时会抛出 `NotImplementedError`），再按 DP 与负载均衡模式选出 `AsyncMPClient` 或两种 DP 变体。

## 2.7 当前进程拓扑：不要把逻辑对象等同于进程

> **本节先看：** 很多初学者一看到架构图里的“API、EngineCore、Worker”，就默认它们一定是三个独立进程。实际进程数取决于三个条件的组合：入口类型、client 类型、executor backend。

### 单 GPU 在线服务的常见拓扑

在线 `AsyncLLM` 必须使用 multiprocessing client，因此 API 前端与 EngineCore 通常是
两个进程。但当 `world_size == 1` 且未显式指定其他后端时，`ParallelConfig.__post_init__()`
默认把 `distributed_executor_backend` 设为 `"uni"`，`Executor.get_class()` 随之选择
`UniProcExecutor`。

`UniProcExecutor._init_executor()` 在当前 EngineCore 进程里直接创建
`WorkerWrapperBase`、初始化设备并加载模型。于是常见单 GPU 在线服务的真实拓扑是两个进程：

```mermaid
flowchart LR
    subgraph P0["进程 0: API Server"]
        H["HTTP / asyncio"]
        R["OnlineRenderer"]
        A["AsyncLLM"]
        OP["OutputProcessor"]
    end
    subgraph P1["进程 1: EngineCoreProc"]
        IT["ZMQ input thread"]
        LOOP["EngineCore busy loop"]
        OT["ZMQ output thread"]
        U["UniProcExecutor"]
        W["Worker + Model Runner"]
    end
    GPU[("GPU 0")]
    A -->|"ZMQ request"| IT --> LOOP --> U --> W --> GPU
    GPU --> W --> U --> LOOP --> OT -->|"ZMQ output"| OP
```

> **读图方法：** 先看两个外框 `进程 0` 与 `进程 1`：跨进程只有两条 ZMQ 通道（去程 request、回程 output）。再看 `进程 1` 内部：`UniProcExecutor` 和 `Worker + Model Runner` 都在 EngineCore 进程里，没有额外再派生一个 Worker 子进程。

这里有一个对源码阅读非常重要的修正：

> “每个 GPU 都有一个逻辑 Worker”是成立的；“每个 GPU 必然有一个额外的独立 Worker
> 进程”在当前代码中并不成立。单 rank 的 `UniProcExecutor` 把 Worker 放在
> EngineCore 进程内。

官方 `docs/design/arch_overview.md` 中的进程计数把 Worker 概括为独立进程，适合作为
多卡部署的宏观直觉，但落到具体源码时必须结合 executor backend 核对。

[源码] `vllm/config/parallel.py` - `ParallelConfig.__post_init__`

[源码] `vllm/v1/executor/abstract.py` - `Executor.get_class`

[源码] `vllm/v1/executor/uniproc_executor.py` - `UniProcExecutor._init_executor`

[设计] `docs/design/arch_overview.md`

### 多 GPU 多 rank 路径

当需要多张 GPU 并行推理（例如 Tensor Parallel 或 Pipeline Parallel）且 backend 为 `mp` 时，`MultiprocExecutor` 会按本引擎的 `world_size` 派生多个独立 Worker 进程，通过共享内存队列广播 `SchedulerOutput` 并收集结果。此时才形成“API 进程 + EngineCore 进程 + 多个 Worker 进程”的三类进程结构（跨 TP/PP/DP/上下文并行与多节点的精确 rank 映射见第 09 章）。

[源码] `vllm/v1/executor/multiproc_executor.py` - `MultiprocExecutor._init_executor`

### 离线 in-process 路径

显式设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0` 时，离线 `LLMEngine` 使用
`InprocClient`。配合单 rank 的 `UniProcExecutor`，此时 EngineCore 和 Worker
都在调用者进程内，`LLM.generate()` 的调用线程直接推进每一次 step：

```mermaid
flowchart LR
    subgraph ONE["同一 Python 进程"]
        L["LLM.generate"] --> LE["LLMEngine"]
        LE --> IC["InprocClient"]
        IC --> EC["EngineCore"]
        EC --> UE["UniProcExecutor"]
        UE --> W["Worker / Model Runner"]
    end
    W <--> G[("GPU")]
```

> **读图方法：** 所有 Python 组件都在同一个方框（同一进程）内通过普通函数调用相连，只有最右端的 `Worker / Model Runner` 与 `GPU` 存在设备边界。这种模式适合单卡本地调试，但不是开启多进程时的默认路径。

因此，讨论任何进程拓扑图时，都必须同时标明三个条件：入口、EngineCore client 类型、executor backend。

## 2.8 在线请求怎样跨过 ZMQ 边界

以 `AsyncMPClient` 和 `EngineCoreProc` 为主线，一条在线请求穿过进程边界的步骤如下：

1. `AsyncLLM._add_request()` 先在前端 `OutputProcessor` 注册 `RequestState`。
2. 然后 `await engine_core.add_request_async(request)`。
3. client 用 msgpack 编码 `EngineCoreRequest`，通过 ZMQ multipart 发送。
4. EngineCore 的 input socket thread 收到消息并反序列化。
5. input thread 调用 `preprocess_add_request()`，把传输对象变成内部 `Request`。
6. 处理后的 `(request_type, request)` 进入线程安全的 `input_queue`。
7. busy loop 从队列取出 `ADD`，调用 `EngineCore.add_request()`。
8. `EngineCore.add_request()` 最终交给 `Scheduler.add_request()`。

为什么先在前端注册、再做第一次 `await`？并发 task 必须在请求跨进程前就能看见该请求，避免输出或取消到来时本地还没有对应的 `RequestState`。

```mermaid
sequenceDiagram
    participant G as AsyncLLM.generate
    participant OP as OutputProcessor
    participant C as AsyncMPClient
    participant Z as ZMQ
    participant IT as EngineCore input thread
    participant Q as input_queue
    participant EC as EngineCore busy loop
    participant S as Scheduler

    G->>OP: add_request(RequestState)
    G->>C: add_request_async(EngineCoreRequest)
    C->>Z: msgpack multipart
    Z->>IT: receive + decode
    IT->>IT: preprocess_add_request -> Request
    IT->>Q: put(ADD, Request)
    EC->>Q: get()
    EC->>S: add_request(Request)
```

> **读图方法：** 从上到下追踪时间线，特别留意两条跨界线：`AsyncMPClient -> ZMQ -> input thread` 是跨进程通信，`input thread -> input_queue -> busy loop` 是 EngineCore 进程内的跨线程交接。注意第 1 条消息 `OP.add_request` 一定发生在第 2 条跨进程发送之前。

### 为什么在 input thread 中构造 `Request`

`preprocess_add_request()` 承担可与 GPU forward 并行的纯 CPU 初始化工作（读取多模态 receiver cache、后端配置校验、计算 prefix block hash、异步触发 structured-output grammar 编译），从而减轻 busy loop 主线程的串行开销；而真正修改 Scheduler 队列仍只发生在 busy loop 主线程，避免多线程竞态。

input thread 里的预处理失败不会拖垮整个引擎，而是直接经 `output_queue` 回送单请求错误：`VLLMValidationError` 由 `_handle_request_validation_error()` 返回 `finish_reason=ERROR` 与 `RequestError(code="validation_error")` 拒绝入队；多模态 receiver cache 失配时，`_handle_mm_cache_miss()` 回送 `finish_reason=ERROR` 并携带 `mm_cache_miss_hashes`，让前端在 `process_outputs()` 之前先使对应 sender cache 失效（pooling 请求还会附带可重试 `RequestError`）；其他未预期异常由 `_handle_request_preproc_error()` 记录日志并回送请求级错误。

[源码] `vllm/v1/engine/core.py` - `EngineCore.preprocess_add_request`、
`EngineCoreProc.process_input_sockets`、`_handle_mm_cache_miss`、
`_handle_request_validation_error`、`_handle_request_preproc_error`

[源码] `vllm/v1/engine/async_llm.py` - `AsyncLLM._run_output_handler`

## 2.9 一次 EngineCore step 的骨架

当 Scheduler 有请求时，`EngineCore.step()` 的主线非常短，却串起了整套系统：

```text
if not scheduler.has_requests():
    return {}, False

scheduler_output = scheduler.schedule(...)
future = model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = scheduler.get_grammar_bitmask(scheduler_output)
model_output = _wait_for_output(future)
if model_output is None:
    model_output = model_executor.sample_tokens(grammar_output)

_process_aborts_queue()
engine_outputs = scheduler.update_from_output(scheduler_output, model_output)
return engine_outputs, model_was_executed
```

在 `EngineCoreProc` 下，`_wait_for_output(future)` 等待 GPU 完成的间隙还会顺手处理新到达的 `ADD` 与 `ABORT`（其余控制命令延后到本步结束再处理，详见第 03 章）。一次 step 可拆成五个阶段：

| 阶段 | 所有者 | 输入 | 输出 |
|---|---|---|---|
| 选择工作 | Scheduler | waiting/running 请求、token/KV 预算 | `SchedulerOutput` |
| 执行模型 | Executor/Worker | `SchedulerOutput` | future / `ModelRunnerOutput` |
| 必要时采样 | Worker/Sampler | logits、grammar mask | sampled token |
| 处理并发 abort | EngineCore | `aborts_queue` | 被终止的 Scheduler request |
| 更新状态 | Scheduler | 调度快照 + 模型输出 | `EngineCoreOutputs` |

```mermaid
sequenceDiagram
    participant EC as EngineCore
    participant S as Scheduler
    participant EX as Executor
    participant W as Worker / ModelRunner
    participant AQ as aborts_queue

    EC->>S: schedule()
    S-->>EC: SchedulerOutput
    EC->>EX: execute_model(non_block=True)
    EX->>W: execute_model
    W-->>EX: ModelRunnerOutput / future
    EX-->>EC: _wait_for_output: output 或 None
    opt output 为 None, 需要单独采样
        EC->>EX: sample_tokens(grammar_output)
        EX->>W: sample_tokens
        W-->>EC: ModelRunnerOutput 经 Executor 返回
    end
    EC->>AQ: _process_aborts_queue()
    EC->>S: update_from_output(...)
    S-->>EC: EngineCoreOutputs
```

> **读图方法：** 第一遍从上往下追实线：调度 -> 异步派发模型执行 -> 拿到 `ModelRunnerOutput` -> 交给 `update_from_output` 生成本步输出。第二遍留意两个关键设计：`opt` 框表示当 `execute_model` 只算完 forward 未采样（例如需要配合 structured output grammar bitmask）时才补一次 `sample_tokens`；而 `_process_aborts_queue()` 刻意插在 `update_from_output()` 之前。

### 为什么 abort 要在 `update_from_output()` 前处理

假设一个请求的最后一步正在 GPU 上执行，此时客户端取消。如果先让
`update_from_output()` 把它标成 `FINISHED_LENGTH_CAPPED`，再处理 abort，KV connector
等资源清理逻辑可能看到错误的完成原因。当前代码在模型结果返回后、Scheduler 消费
结果前调用 `_process_aborts_queue()`，让取消优先；上游测试 `test_abort_during_final_step` 专门校验 connector 观察到的是 `FINISHED_ABORTED`。

[源码] `vllm/v1/engine/core.py` - `EngineCore.step`、`_wait_for_output`、
`_process_aborts_queue`

[测试] `tests/v1/engine/test_abort_final_step.py` -
`test_abort_during_final_step`

## 2.10 数据形态怎样逐层变化

同一个请求在不同层不是同一个 Python 对象，每次转换都在收窄责任边界：

```mermaid
flowchart TD
    A["HTTP JSON / Python Prompt"] --> B["EngineInput"]
    B --> C["EngineCoreRequest"]
    C --> D["Request"]
    D --> E["SchedulerOutput"]
    E --> F["GPU input tensors"]
    F --> G["ModelRunnerOutput"]
    G --> H["EngineCoreOutputs / Output"]
    H --> I["RequestOutput"]
    I --> J["SSE JSON / Python return"]
```

> **读图方法：** 从顶到底沿着箭头数一遍数据对象的接力棒：上半段（`EngineInput -> EngineCoreRequest -> Request -> SchedulerOutput -> GPU tensors`）不断剥离协议外壳、聚焦到调度与张量计算；下半段（`ModelRunnerOutput -> EngineCoreOutputs -> RequestOutput -> SSE/Python`）再把 token 逐步还原成用户语义。

七种核心数据形态的分工如下：

- **`EngineInput`**：Renderer 产出，已完成模板化与 tokenization（支持纯 token、多模态、embeds 或 encoder-decoder 变体）。
- **`EngineCoreRequest`**：前端到 EngineCore 的消息契约（`msgspec.Struct`，适合 msgpack 传输），携带内外部 ID、prompt token IDs、`SamplingParams` / `PoolingParams`、优先级、LoRA、`client_index` 等提交信息。
- **`Request`**：EngineCore 内部长期存活的可变运行状态，持续维护 `RequestStatus`、`num_computed_tokens`、输出 token 列表、block hashes、preemption 与在途计数；`EngineCoreRequest` 是“提交消息”，`Request` 才是“被持续推进的实体”。
- **`SchedulerOutput`**：单步执行清单（可变 `dataclass`），包含 `scheduled_new_reqs`、`scheduled_cached_reqs`、每请求本步 token 数与新分配 block IDs，回答“这一轮 Worker 应该算什么”。
- **`ModelRunnerOutput`**：执行侧返回的模型级结果，包含采样 token、logprobs、pooling output 与 connector 元数据，还不是用户文本。
- **`EngineCoreOutputs` 与 `EngineCoreOutput`**：前者是按 client 组织的批次输出容器（包含本轮有进展的 `outputs` 列表、调度统计以及批次打包的 `packed_logprobs` 以减少逐请求序列化开销；MP 与 `InprocClient` 均返回该类型），后者是其中的单请求输出单元（`new_token_ids`、`finish_reason`、`stop_reason` 等）。
- **`RequestOutput`**：`OutputProcessor` 完成增量 detokenize、stop string 和 logprobs 处理后交付的用户层结果。

| 数据 | 主要所有者 | 是否跨 ZMQ | 是否含文本 | 生命周期 |
|---|---|---:|---:|---|
| `EngineInput` | Renderer / frontend | 通常不直接跨 | 可保留 prompt | 单次预处理 |
| `EngineCoreRequest` | InputProcessor / client | 是，MP 路径 | 通常以 token 为主 | 提交消息 |
| `Request` | EngineCore / Scheduler | 否 | 否 | 整个推理请求 |
| `SchedulerOutput` | Scheduler / Worker | Executor 决定 | 否 | 一个 step |
| `ModelRunnerOutput` | Worker / EngineCore | Executor 决定 | 否 | 一个 step |
| `EngineCoreOutputs` / `Output` | Scheduler / frontend | 是，MP 路径 | 否 | 一个 step/请求 |
| `RequestOutput` | OutputProcessor / API | 否 | 是 | 增量或最终输出 |

[源码] `vllm/v1/engine/__init__.py` - `EngineCoreRequest`、`EngineCoreOutputs`、`EngineCoreOutput`

[源码] `vllm/v1/core/sched/output.py` - `SchedulerOutput`

## 2.11 OutputProcessor 怎样把 token 变回用户输出

EngineCore 返回 token ID 后，前端 `OutputProcessor.process_outputs()` 完成四步收尾：

1. **查状态与拒单短路**：按内部 `request_id` 找到 `RequestState`（已被 abort 删除的直接跳过）。若 `EngineCoreOutput.error` 非空且请求带有 collector，说明请求在到达 EngineCore 时就被拒绝（如后端校验失败或引擎暂停，见 2.8、2.14），此时直接把 `error.to_exception()` 写入 collector 并结束该请求，不再做统计和 detokenize。
2. **增量解码与 stop string 检查**：用 `IncrementalDetokenizer.update()` 把新 token 拼成文本并检查 stop string。如果一次输出包含多个 token（例如 speculative decoding 一轮接受多个 token）且 stop string 命中在中间位置，`OutputProcessor._trim_surplus_tokens()` 会同步裁剪多余的 `new_token_ids`，随后 `LogprobsProcessor.update_from_output()` 从批次级 `packed_logprobs` 切片时也按裁剪后的长度对齐。
3. **构造 `RequestOutput`**：整理 `CompletionOutput`（或 pooling 输出）并送入每请求 collector（在线）或返回列表（离线）。
4. **完成清理与反向 abort**：请求结束时删除前端 `RequestState`（`n > 1` 时所有 child 均结束才释放 parent）。若 stop string 由前端发现而后端尚未结束，就把内部 ID 放入 `reqs_to_abort` 通知 EngineCore 清理。（多段流式输入会话的 chunk 边界与 `StreamingInputOutputCollector` 等扩展机制留到第 03 章展开。）

### 离线输出与在线输出

离线 `LLMEngine.step()` 调用 `engine_core.get_output()` 与 `output_processor.process_outputs()`，因 `RequestState.queue is None`，结果直接收集到返回列表。

在线 `AsyncLLM` 则由长期运行的 `output_handler` task 持续 await `EngineCoreClient.get_output_async()`，分片交给 `OutputProcessor.process_outputs()`，再写入每请求专属的 `RequestOutputCollector` 供 `AsyncLLM.generate()` 读取。`RequestOutputCollector` 不是无限队列，它只维护一个当前 `output` 槽位：在 `DELTA` 模式下若生产者快于消费者，后续 delta 会合并进已有 `RequestOutput`（同时保留 `n > 1` 的不同 choice index），避免前端积压。

[源码] `vllm/v1/engine/output_processor.py` - `RequestOutputCollector`、`OutputProcessor.process_outputs`、`_trim_surplus_tokens`

[源码] `vllm/v1/engine/logprobs.py` - `LogprobsProcessor.update_from_output`

[测试] `tests/v1/engine/test_output_processor.py` - `test_abort_requests`

```mermaid
sequenceDiagram
    participant OT as EngineCore output thread
    participant C as AsyncMPClient
    participant H as AsyncLLM output_handler
    participant OP as OutputProcessor
    participant Q as RequestOutputCollector
    participant G as generate task
    participant API as SSE formatter

    OT->>C: EngineCoreOutputs over ZMQ
    C->>H: asyncio.Queue
    H->>OP: process_outputs(slice)
    OP->>Q: put(RequestOutput)
    G->>Q: get_nowait() or await get()
    G-->>API: yield RequestOutput
    API-->>API: format data: JSON
```

> **读图方法：** 从左到右看一次 token 结果如何跨越四段交接回到用户：ZMQ 输出线程发给 `AsyncMPClient`、经 `asyncio.Queue` 交给后台 `output_handler` 分块解码、放入该请求专属的 `RequestOutputCollector`、最后由对应请求的 `generate` task 取出并交给 SSE 序列化。

## 2.12 从请求到输出的完整在线时序

下面把前面所有局部拼成一条最小 happy path。为了保持清晰，图中省略 DP、multi-modal
cache 和 speculative decoding。

```mermaid
sequenceDiagram
    actor User
    participant API as OpenAIServingChat
    participant R as OnlineRenderer
    participant A as AsyncLLM
    participant IP as InputProcessor
    participant C as AsyncMPClient
    participant EC as EngineCoreProc
    participant S as Scheduler
    participant W as Executor/Worker
    participant OP as OutputProcessor

    User->>API: POST chat messages
    API->>R: render_chat(request)
    R-->>API: conversation + EngineInput
    API->>A: generate(EngineInput, SamplingParams)
    A->>IP: process_inputs
    IP-->>A: EngineCoreRequest
    A->>OP: register RequestState
    A->>C: add_request_async
    C->>EC: ZMQ ADD
    EC->>S: add_request

    loop until finished
        EC->>S: schedule
        S-->>EC: SchedulerOutput
        EC->>W: execute_model
        W-->>EC: output 或 None
        opt output 为 None
            EC->>W: sample_tokens(grammar_output)
            W-->>EC: ModelRunnerOutput
        end
        EC->>S: update_from_output
        S-->>EC: EngineCoreOutputs
        EC->>C: ZMQ output
        C-->>A: get_output_async
        A->>OP: process_outputs
        OP-->>A: per-request collector
        A-->>API: yield RequestOutput
        API-->>User: SSE chunk
    end
```

> **读图方法：** 这是全章的总装图，分上下两段读。上半段（`loop` 之前）只发生一次：请求完成渲染、校验、前端登记并跨 ZMQ 进 Scheduler；下半段（`loop` 内部）每个推理 step 重复一次：调度、执行、回传 token、前端增量解码并吐出 SSE chunk，直到满足停止条件退出。

图中以 `EngineCore.step` 的非队列路径展开执行与采样；启用异步调度或流水线并行等配置时会选择
`step_with_batch_queue`，第 03、08 章再解释多批次在途。不要由本图推断每次提交后
CPU 都必须等到 GPU 完成才允许下一次调度。

这里最容易忽略的是：一次用户请求通常经历许多次 loop。只有 prefill 和若干次 decode
全部完成，或者遇到 EOS、stop、length、abort、error 等结束条件，生命周期才终止。

## 2.13 Busy loop、线程与队列

`EngineCoreProc` 是 EngineCore 的多进程 ZMQ 包装器。它在初始化时建立三条执行线：

- **input socket thread**：Socket -> decode / `preprocess_add_request` -> `input_queue`
- **output socket thread**：`output_queue` -> encode -> Socket
- **主线程 busy loop**：消费 `input_queue`、推进 `EngineCore` step、投递 `output_queue`

拆出输入/输出线程是因为 ZMQ I/O 会释放 GIL，序列化/反序列化也能与 GPU 执行部分重叠，减少主循环等待通信的时间。

当没有 work 时，`_process_input_queue()` 阻塞等待新消息；一旦有 work，每次 step 前仍先用 `get_nowait()` 排空队列中已到达的 `ADD`、`ABORT`、`UTILITY`，再推进 `step_fn`（连续批处理和运行中取消正依赖这种非阻塞排空）。空闲让出、看门狗监控与多批次主循环等工程细节见第 03 章。

[源码] `vllm/v1/engine/core.py` - `EngineCoreProc.run_busy_loop`、`_process_input_queue`、`_process_engine_step`

```mermaid
flowchart TD
    A["busy loop"] --> B{"shutdown?"}
    B -->|"继续"| C{"has_work?"}
    C -->|"否"| D["阻塞读取 input_queue"]
    D --> E["处理 ADD / ABORT / UTILITY"]
    E --> C
    C -->|"是"| DRAIN["非阻塞排空已有 input_queue 消息"]
    DRAIN --> F["执行 step_fn"]
    F --> G["outputs -> output_queue"]
    G --> H["post_step"]
    H --> A
    B -->|"退出"| I["shutdown resources"]
```

> **读图方法：** 从顶部 `busy loop` 往下看两条支路：空闲时（`has_work` 为否）在左侧阻塞等待新消息，不空转烧 CPU；有活时走右侧，每次 step 前仍先非阻塞排空队列里的最新请求与取消，再执行 `step_fn` 并将结果送往 `output_queue`。

## 2.14 取消、stop string 与异常传播

> **本节先看：** 正常生成路径只覆盖一半的工程复杂度。客户端断开、前端 stop string、引擎暂停拒单以及后端崩溃四类异常路径，决定了系统会不会泄漏显存或卡死协程。

### 客户端断开

在线调用者断开连接时，处理 HTTP 的 task 或 `AsyncLLM.generate()` generator 会被取消。`generate()` 捕获 `asyncio.CancelledError` / `GeneratorExit` 后调用 `AsyncLLM.abort(internal=True)`，先后清理前端 `OutputProcessor` 状态，再通过 `EngineCoreClient.abort_requests_async` 发送 ZMQ `ABORT`，最终由 `Scheduler.finish_requests(FINISHED_ABORTED)` 释放后端请求和 KV 占用。

前端清理和后端清理缺一不可：**只清前端**会让 GPU 与 KV Cache 继续做无用功，**只清后端**则会泄漏前端 collector、detokenizer 与 ID 映射。

```mermaid
sequenceDiagram
    actor User
    participant G as generate task
    participant OP as OutputProcessor
    participant C as EngineCoreClient
    participant EC as EngineCore
    participant S as Scheduler

    User -x G: disconnect / cancel
    G->>OP: abort_requests(internal id)
    OP-->>G: 清理前端 state 并返回待取消 internal ids
    G->>C: abort_requests_async(ids)
    C->>EC: ZMQ ABORT
    EC->>S: finish_requests(FINISHED_ABORTED)
    S-->>EC: 释放 request 与 KV 占用
```

> **读图方法：** 从左上方客户端断开开始，沿实线追踪取消如何分两步落地：先在左侧 `OutputProcessor` 释放前端状态并解析出全部内部 ID（包括 `n > 1` 的所有 child），再经 ZMQ 发往 `EngineCore` 与 `Scheduler` 释放后端请求和 KV 显存。

### stop string 由前端发现

token 级 EOS 和 `stop_token_ids` 由 EngineCore 在 `check_stop()` 里直接判定，但任意字符串 stop 依赖增量 detokenize 后的文本。若 `OutputProcessor` 发现 stop string 而 `EngineCoreOutput.finished` 仍为 `False`，它先裁剪多余 token（见 2.11）并向用户交付完成输出，再把内部 ID 放入 `reqs_to_abort`，通知后端清理剩余状态。

### 暂停拒单与后端异常传播

除了正常取消与 stop string，系统还会面对两类后端级异常或控制面拒单：

- **暂停期间拒单**：调用 `AsyncLLM.pause_generation(mode)` 暂停生成时，`abort` 和 `wait` 模式会令 EngineCore 拒绝新到达的请求，直接经输出通道回送可重试错误，前端转为 `RetryableRequestError`（HTTP 503，且 `n > 1` 时取消同父请求其余 child）；`keep` 模式则继续排队。完整的暂停/恢复状态机与缓存重置细节见第 03 章。
- **EngineCore 或 output handler 崩溃**：如果后端进程异常退出或 `output_handler` 抛出未捕获异常，`AsyncLLM._run_output_handler()` 会调用 `OutputProcessor.propagate_error()`，把异常广播到所有活跃请求的 `RequestOutputCollector`，让等待中的 `generate()` task 立刻抛出异常，避免永久挂起。

[源码] `vllm/v1/engine/async_llm.py` - `AsyncLLM.generate`、`abort`、`pause_generation`、`_run_output_handler`

[源码] `vllm/v1/engine/output_processor.py` - `abort_requests`、`propagate_error`

[测试] `tests/v1/engine/test_async_llm.py` - `test_abort`

## 2.15 背压和队列不是同一回事

在线系统里至少有六种不同含义的“队列”或缓冲结构：

| 队列/集合 | 所在层 | 作用 |
|---|---|---|
| API 并发 task | API Server | 等待/处理 HTTP 请求 |
| `RequestOutputCollector` | 每请求前端 | 交付增量输出，并可合并 delta |
| client `outputs_queue` | EngineCoreClient | 接收跨进程 `EngineCoreOutputs` |
| EngineCore `input_queue` | EngineCoreProc | input socket thread 向 busy loop 交接消息 |
| EngineCore `output_queue` | EngineCoreProc | busy loop 向 output socket thread 交接结果 |
| Scheduler waiting/running | EngineCore | 决定请求何时获得 token/KV 预算 |

下图把这几处放到同一张拓扑里，回答工程排查中最常见的问题：请求和输出究竟在哪里排队、哪一处有容量上限、哪一处会拒绝、哪一处只会默默积压。

```mermaid
flowchart TB
    subgraph API["API Server 进程 (asyncio)"]
        H["generate 并发 task\nHTTP 请求"] --> ADM{"check_admission\n唯一的容量拒绝点"}
        ADM -- "超限" --> REJ["QueueOverflowError\nMaxQueuedTokensError"]
        ADM -- "通过" --> OP["OutputProcessor\nrequest_states"]
        OP --> CL["AsyncMPClient\nadd_request_async"]
        CQ["client outputs_queue\n无 maxsize"] --> OH["output_handler task"]
        OH --> OP
        OP -- "put 并入" --> COL["RequestOutputCollector\n每请求单槽"]
        COL --> H
    end
    subgraph CORE["EngineCore 进程"]
        IT["input socket thread"] --> IQ["input_queue\n无 maxsize"]
        IQ --> BL["busy loop\nstep_fn"]
        BL <--> SCH["Scheduler\nwaiting / running"]
        BL --> OQ["output_queue\n无 maxsize"]
        OQ --> OT["output socket thread"]
        BL -- "SchedulerOutput" --> RB["Executor 到 Worker\nShmRingBuffer 默认 10 槽"]
    end
    CL -. "ZMQ ROUTER/DEALER\nHWM=0 (RCVHWM=SNDHWM=0)" .-> IT
    OT -. "ZMQ PUSH/PULL\nHWM=0" .-> CQ
    OP -. "读请求数与排队 token 数" .-> ADM
    classDef gate fill:#ffe9e9,stroke:#c0392b;
    classDef bounded fill:#fff6dd,stroke:#b9770e;
    classDef unbounded fill:#e8f4fd,stroke:#2e86c1;
    class ADM,REJ gate;
    class SCH,RB,COL bounded;
    class CQ,IQ,OQ unbounded;
```

> **读图方法：** 先沿实线走去程：顶部 `generate` task 过 `check_admission`（超限即拒），通过后登记 `OutputProcessor`、经 ZMQ 虚线进 EngineCore 的 `input_queue`，由 busy loop 交给 Scheduler。再看回程：`output_queue` -> ZMQ -> `outputs_queue` -> `output_handler` -> `RequestOutputCollector` -> `generate`。颜色表示容量语义：红色是容量拒绝点；蓝色是无上限队列（满载时内存增长、延迟变长但不报错）；黄色是有界约束（Scheduler 受 token/KV 预算约束，Collector 单槽合并，ShmRingBuffer 写满时写端等待读端）。

图中五类边界对应四套容量语义：

- **唯一的容量拒绝点**：`AsyncLLM.check_admission()` 按 `max_num_queued_reqs` 和 `max_num_queued_tokens` 准入，超限时抛出 `QueueOverflowError` 或 `MaxQueuedTokensError`（HTTP 503；多 API 进程共享计数与故障准入细节见第 03 章）。
- **无上限队列与无水位线 ZMQ**：EngineCore 的 `input_queue`、`output_queue` 与 client 的 `outputs_queue` 均未设 `maxsize`；`make_zmq_socket()` 同时将 `RCVHWM` 与 `SNDHWM` 设为 `0`（不设高水位线），因此 ZMQ 通道本身不会丢包或触发阻塞背压。
- **单槽合并**：`RequestOutputCollector` 只保留一个 `output` 槽位，生产者领先时通过 `RequestOutput.add()` 合并 delta。
- **写端等待的共享内存环形队列**：多进程 Executor 向 Worker 广播走 `MessageQueue`（`ShmRingBuffer` 默认 `max_chunks = 10`），写满时 `acquire_write()` 等待读端消费，是图中唯一真正让写端停下来等的位置。

排查“请求变慢或报错”时，不要把 admission 拒单、Scheduler waiting 队列和前端 output 队列混为一谈：它们的容量上限、所有者和拥塞表现完全不同。

[源码] `vllm/v1/engine/async_llm.py` - `AsyncLLM.check_admission`

[源码] `vllm/v1/engine/output_processor.py` - `RequestOutputCollector`

[源码] `vllm/utils/network_utils.py` - `make_zmq_socket`

[源码] `vllm/distributed/device_communicators/shm_broadcast.py` - `MessageQueue`、`ShmRingBuffer`

## 2.16 配置怎样贯穿全系统

入口层接收大量 Python 参数或 CLI flags，最终汇聚到 `VllmConfig`。各层保存自己关心的
子配置引用：

```mermaid
flowchart LR
    A["CLI / LLM kwargs"] --> B["EngineArgs / AsyncEngineArgs"]
    B --> C["create_engine_config"]
    C --> V["VllmConfig"]
    V --> M["ModelConfig"]
    V --> S["SchedulerConfig"]
    V --> K["CacheConfig"]
    V --> P["ParallelConfig"]
    V --> CP["CompilationConfig"]
    V --> O["ObservabilityConfig"]
```

> **读图方法：** 从左向右看配置对象的收敛与分发：外部参数先统一封装进 `EngineArgs`/`AsyncEngineArgs`，经 `create_engine_config` 派生并校验成单个 `VllmConfig`，再按子配置分发给模型、调度、缓存、并行、编译与可观测性模块。

这种设计让 Model Runner 可以直接读取 compilation config，Scheduler 可以读取 cache
和 parallel 约束，而不必在每层 constructor 上不断增加参数。代价是：一个配置字段
可能在很远的模块才真正生效，读源码时必须同时追踪“字段定义、默认值推导、校验、
消费位置”。第 03 章会完整展开配置初始化顺序。

## 2.17 最小可运行生命周期模拟器

本项目提供一个不依赖 PyTorch、CUDA 或 vLLM 安装的教学模拟器：

- [源码](../../examples/ch02_request_lifecycle.py)
- [测试](../../tests/test_ch02_request_lifecycle.py)

它保留了以下真实边界：

```text
raw prompt
  -> EngineInput
  -> EngineCoreRequest
  -> CoreRequestState
  -> SchedulerOutput
  -> ModelRunnerOutput
  -> EngineCoreOutput
  -> RequestOutput
```

它故意省略真实模型、KV Cache、batch packing 和 ZMQ，只用确定性的 token plan 展示：

- 离线请求怎样持续 step 并只返回最终结果。
- 在线请求怎样每 step 返回 delta。
- internal ID 怎样用于 core，external ID 怎样返回用户。
- abort 怎样产生最终完成状态。
- 前端为什么应在提交到 core 前注册本地 state。

运行命令：

```bash
python3 examples/ch02_request_lifecycle.py
python3 -m unittest tests/test_ch02_request_lifecycle.py
```

2026-12-25 在本项目环境中的输出（12 个测试全部通过）：

```text
offline final outputs:
  req-A: 它让推理 (length)
  req-B: 它让推理更高效。 (length)
online stream:
  step 1: ['它']
  step 2: ['让']
  step 3: ['推理']
  abort: [('', 'abort')]
```

12 个单元测试覆盖以下边界：

1. 离线结果保持提交顺序，外部 ID 的字典顺序不决定返回顺序；重复外部 ID 也不会混淆顺序。
2. 在线结果按 token delta 交付。
3. core 使用内部 ID，用户仍看到外部 ID；最后一个请求取消后，仍交付 abort 输出并清理前端状态。
4. 通过拦截 `core.add_request` 断言前端 state 在进入后端提交前已经注册。
5. `max_tokens` 超过六个 token 的初始响应计划时，不会被提前截断。
6. 长度与窗口校验：非正 `max_tokens` 被拒绝；prompt 超过或占满 `max_model_len` 时被拒绝；留有空间时允许大 `max_tokens`，并在请求上限或剩余窗口先到达时停止。

真实 `LLM.generate()` 用递增数值 ID 记录输入顺序并在结束时排序；教学程序允许自定义外部 ID，因此另记提交序号，目标一致。

[源码] `vllm/entrypoints/common/offline.py` - `OfflineInferenceMixin._add_request`、`_run_engine`

关于输出上限与上下文窗口的关系，真实源码分成三处边界：入口只校验 prompt 本身不超过（且生成任务下不占满）上下文窗口；在线路径用 `get_max_tokens()` 计算输出上限；执行侧 `check_stop()` 按长度结束。随书模拟器把后两处收成同一个教学上限：

$$
\min\bigl(\mathtt{max\_tokens},\,\mathtt{max\_model\_len}-\texttt{prompt\_len}\bigr)
$$

**白话：** 一次生成最多能写出多少个新 token，取决于“请求自己要多少”和“窗口里还剩多少”里更小的那个。窗口装不下完整请求上限时，不会在入口按 $\texttt{prompt\_len}+\mathtt{max\_tokens}$ 直接拒绝，而是把输出上限削到剩余窗口。

**其中：** $\mathtt{max\_tokens}$ 是请求（或默认）给出的输出数量上限（个 token）；$\mathtt{max\_model\_len}$ 是模型上下文窗口（个 token）；$\texttt{prompt\_len}$ 是已经占用窗口的 prompt 长度（个 token），三者均为非负整数。

**怎么算出来：** 执行侧 `check_stop()` 分别检查总 token 数是否达到 `max_model_len`、输出 token 数是否达到请求上限，任一成立就结束；在线 `get_max_tokens()` 还会纳入 `override_max_tokens` 与平台上限，离线 `InputProcessor.process_inputs()` 则在未指定 `max_tokens` 时补成 `max_model_len - prompt_len`。算例（教学数字）：窗口为 5、prompt 为 4、请求 $\mathtt{max\_tokens}=100$，则 $\min(100,\,5-4)=1$，最多生成 1 个 token。

**单位检查：** 三项均为 token 个数，相减与取最小后单位仍为 token 个数。

**核对：** 入口 `InputProcessor._validate_prompt_len()` 只拒绝 prompt 超过窗口或在生成路径上占满窗口（`prompt_len == max_model_len`）；执行侧 `check_stop()` 检查 `request.num_tokens >= max_model_len or request.num_output_tokens >= request.max_tokens`。模拟器保留原请求上限并在响应计划中取二者最小值，属于等价的教学简化，不代表真实性能或完整异步停止路径。

[源码] `vllm/entrypoints/serve/utils/api_utils.py` - `get_max_tokens`

[源码] `vllm/v1/engine/input_processor.py` - `InputProcessor._validate_prompt_len`、`process_inputs`

[源码] `vllm/v1/core/sched/utils.py` - `check_stop`

## 2.18 源码逐跳核对

下面把在线 happy path 的每条边落实到当前 revision 的真实函数：

| 跳转 | 源码证据 | 关键观察 |
|---|---|---|
| HTTP request -> render | `OpenAIServingChat._create_chat_completion` | 调用 `render_chat_request`，生成 `engine_inputs` |
| render -> `EngineInput` | `OnlineRenderer.render_chat`、`BaseRenderer.render_chat_async` | chat template、tokenize、`process_for_engine` |
| `EngineInput` -> engine generator | `OpenAIServingChat._create_chat_completion` | 调用 `engine_client.generate(...)` |
| generator -> `EngineCoreRequest` | `AsyncLLM.add_request`、`InputProcessor.process_inputs` | 校验并构造 `EngineCoreRequest` |
| 注册前端 state | `AsyncLLM._add_request` | 第一次 `await` 前调用 `OutputProcessor.add_request` |
| request 跨进程 | `AsyncMPClient.add_request_async` | msgpack + ZMQ multipart |
| wire request -> `Request` | `EngineCoreProc.process_input_sockets`、`preprocess_add_request` | input thread 中完成反序列化与初始化 |
| `Request` -> Scheduler | `EngineCore.add_request` | `scheduler.add_request(request)` |
| Scheduler -> Worker | `EngineCore.step` | `schedule()` 后 `execute_model(non_block=True)` |
| Worker -> Scheduler | `EngineCore.step` | `_process_aborts_queue()` 后 `update_from_output(...)` |
| core output 跨进程 | `EngineCoreProc.process_output_sockets` | msgpack/ZMQ，按 `client_index` 发送 |
| output -> text | `OutputProcessor.process_outputs` | detokenize、stop、`_trim_surplus_tokens`、logprobs、完成清理 |
| text -> per-request stream | `AsyncLLM._run_output_handler` | `RequestOutputCollector.put()` |
| stream -> SSE | `chat_completion_stream_generator_raw`、`chat_completion_stream_generator` | 解析对象流后再序列化为 `data: JSON\n\n` |

## 2.19 设计取舍

> **本节先看：** 下面不只说明代码怎样写，还解释为什么采用这种边界。理解这些取舍后，再看后续章节里的参数和数据结构就会顺理成章。

### 为什么 tokenization 留在前端

把 tokenization 和模板渲染留在 API Server 而不是塞进 EngineCore，核心目的是保护 GPU 调度主循环不被变长 CPU 预处理拖慢：

- API Server 已经拥有 tokenizer 和用户协议上下文，且多 API Server 可水平扩展 CPU 预处理能力。
- 阻塞预处理可以放进前端线程池，EngineCore 只需接收更稳定的 token/request 契约。

代价是 tokenizer、Renderer cache 和 OutputProcessor state 占用前端 CPU/内存，多前端时还需要 request 路由与 `client_index`。

### 为什么 Scheduler 与模型执行分层

Scheduler 操作 request 状态、预算和 block metadata；Model Runner 操作 tensor 和 device 执行。分层使调度算法可以在 CPU 上快速演进，也让不同 accelerator/backend 复用同一套请求语义。

### 为什么输出处理回到前端

把增量解码、stop string 和流式序列化拉回前端，是为了让 EngineCore 保持轻量的 token 吞吐循环：

- detokenization、stop string 和 tool/reasoning 解析都属于字符串与协议层问题。
- 在线输出需要每请求异步 collector 和 HTTP streaming，留在前端可避免拖慢后端主循环。

代价是 EngineCore 和前端各自维护一份请求状态，abort 和完成必须双边一致清理。

### 为什么新请求与 cached request 在 `SchedulerOutput` 中分开

Worker 会缓存请求的稳定数据。第一次调度发送完整 `NewRequestData`，后续 step 只发送 token、block 和计数差异（`CachedRequestData`），降低 CPU 序列化及进程通信成本（第 07 章展开）。

## 2.20 常见误解

下面集中修正初学者最容易由类名或旧资料产生的八个误解：

- **误解：`LLMEngine` 就是 Scheduler。** 不是。`LLMEngine` 是同步前端门面，持有 `InputProcessor`、`OutputProcessor` 和 `EngineCoreClient`；Scheduler 位于 EngineCore 内部。
- **误解：API Server 只是 HTTP 转发器。** 不是。它承担模型检查、chat template、tokenization、多模态预处理、准入控制、参数转换、tool/reasoning parsing、streaming 和取消传播。
- **误解：一次请求只调用一次模型。** 通常不是。请求至少经历 prefill，随后每个 decode step 再次参与调度和执行，直到满足停止条件。
- **误解：所有在线对象都在一个 asyncio event loop。** 不是。API Server 运行 asyncio task；`EngineCoreProc` 是独立进程，拥有 input/output 线程和主线程 busy loop；Worker 是否独立进程取决于 executor backend；GPU kernel 在 device 上执行。
- **误解：每张 GPU 必然对应一个额外 Worker 进程。** 单 rank 默认 `UniProcExecutor` 直接在 EngineCore 进程内创建 Worker，应区分“逻辑 Worker”和“独立操作系统进程”。
- **误解：`EngineCoreOutput` 已经是最终文本。** 不是。它的核心仍是 `new_token_ids`；`OutputProcessor` 才做增量 detokenization 和文本 stop 检查。
- **误解：abort 只需要停止 HTTP stream。** 不够。必须同时释放前端 `OutputProcessor` 状态，以及后端 Scheduler request、KV block 与相关 connector 资源。
- **误解：官方设计文档永远等同于当前代码。** 设计文档表达总体意图，但可能保留历史类名或概括部署；具体行为须以当前锁定 revision 的构造与调用链为准。

## 2.21 阅读与调试指南

遇到一次请求“卡住”“没有输出”或“取消后仍占显存”，不要一开始就扎进 CUDA kernel，按数据形态逐层定位最快：

| 观察点 | 要确认什么 | 典型源码 |
|---|---|---|
| API 入口 | schema、model、`max_tokens` 是否通过 | `vllm/entrypoints/openai/chat_completion/serving.py` |
| Renderer | chat template、截断与 prompt/token 是否正确 | `vllm/renderers/base.py`、`vllm/renderers/online_renderer.py` |
| InputProcessor | 长度、token 范围、params、internal ID | `vllm/v1/engine/input_processor.py` |
| 准入控制 | 是否被 `max_num_queued_reqs`/`tokens` 拒绝 | `vllm/v1/engine/async_llm.py` |
| EngineCoreClient | `ADD` 是否发送、client 是否存活 | `vllm/v1/engine/core_client.py` |
| Engine input thread | 是否 decode/preprocess 并入队 | `vllm/v1/engine/core.py` - `process_input_sockets` |
| Scheduler | request 在 waiting / running / finished 哪一处 | 第 04 章 |
| Executor | `SchedulerOutput` 是否被执行 | 第 07 章 |
| Engine output thread | output 是否按 `client_index` 发回 | `vllm/v1/engine/core.py` - `process_output_sockets` |
| OutputProcessor | state 是否存在、是否被 stop/abort/error 终结 | `vllm/v1/engine/output_processor.py` |
| SSE formatter | 是否产生 JSON chunk 与 `[DONE]` | `vllm/entrypoints/openai/chat_completion/serving.py` |

一个实用调试习惯：排查日志时始终跟踪同一个 **internal request ID**。一个外部 ID 可能映射到多次提交或 `n > 1` 的多个 child，只看外部 ID 很难区分并发状态。

## 2.22 静态验证与运行限制

本章完成了三类验证：

1. **源码静态核对**：基于 commit `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`，从离线与在线两个入口逐跳核对至 EngineCore、执行层和输出层。
2. **上游测试交叉验证**：核对 collector merge、abort、pause 拒单、final-step abort 竞争等测试锚点。
3. **CPU 教学实验**：运行生命周期模拟器及 12 个单元测试，全部通过。

当前环境没有安装可用的 PyTorch/CUDA/vLLM GPU runtime，因此未完成真实 OpenAI-compatible server 进程/ZMQ 拓扑采集、真实模型跨进程时间线追踪、GPU forward 中途取消显存观测以及三种 client 的真机调用栈对比。本章 `content_complete=true`、`runtime_verified=false`，状态保持 `draft`。

## 2.23 本章小结

一个生成请求不是“调用模型然后返回字符串”，而是一条跨层生命周期：

```text
用户协议 -> Renderer -> EngineInput -> InputProcessor -> EngineCoreRequest
  -> EngineCoreClient / IPC -> Request / Scheduler -> SchedulerOutput
  -> Executor / Worker / GPU -> ModelRunnerOutput -> EngineCoreOutputs
  -> OutputProcessor -> RequestOutput -> Python return 或 SSE
```

离线与在线路径共享 EngineCore 之后的大部分后端。默认两者的 `EngineCoreProc` 都在后台推进：离线前端循环调用 `LLMEngine.step()` 同步取结果，在线前端用异步 `output_handler` 分发结果；只有显式关闭多进程的离线 `InprocClient` 路径，调用线程才直接执行 `EngineCore.step_fn()`。协议面其他扩展端点同样经 `EngineClient` 汇入这套后端。

[源码] `vllm/v1/engine/llm_engine.py` - `LLMEngine.from_engine_args`、`step`

[源码] `vllm/v1/engine/core_client.py` - `InprocClient.get_output`、`SyncMPClient.get_output`

以后读 vLLM 任何模块源码时，都可以先问四个问题：**当前对象拥有什么状态、运行在哪个并发边界、输入输出是什么数据形态、完成或取消时由谁清理**。带着这四个问题，类名就不再是负担。

## 2.24 自检问题

第一遍先完成前 5 题，余下题目适合第二遍源码阅读时检验：

1. Renderer 与 InputProcessor 的职责差异是什么？
2. 为什么 `EngineCoreRequest` 到 EngineCore 后还要转成 `Request`？
3. `LLM.generate()` 为什么能保持输入顺序，即使请求完成顺序不同？
4. 在线路径为什么先注册 OutputProcessor state，再 `await` 跨进程提交？
5. `InprocClient` 与 `AsyncMPClient` 的核心差异是什么？
6. 为什么不能断言“一张 GPU 一定多一个 Worker 进程”？
7. `SchedulerOutput` 与 `EngineCoreOutputs` 分别描述哪个方向的数据？
8. OutputProcessor 在什么情况下会反向要求 EngineCore abort？
9. 客户端取消时为什么需要前后端双边清理？
10. `RequestOutputCollector` 为什么会合并 `DELTA` 输出？

## 2.25 源码追踪题

下面 6 个追踪任务要求你打开 `../vllm` 按入口落到真实调用链，并记录对象、状态和边界：

1. 从 `LLM.generate()` 出发，找到真正的 `while has_unfinished_requests()` 循环。
2. 从 `OpenAIServingChat._create_chat_completion()` 出发，找到 `AsyncLLM.generate()` 的调用点。
3. 追踪一个 `EngineCoreRequest` 如何被 msgpack 编码、在 input thread 解码并转成 `Request`。
4. 找到 `EngineCore.step()` 中处理 abort 与 `update_from_output()` 的先后顺序，并说明对应测试。
5. 找到 `OutputProcessor.process_outputs()` 中在线 queue 与离线 return list 的分叉。
6. 从 `ParallelConfig` 找到单 rank 默认 `"uni"`，再追踪到 `UniProcExecutor._init_executor()`。

## 2.26 参考答案

点击下方各题展开参考思路，对照自己的回答查漏补缺。

<details>
<summary>1. Renderer 与 InputProcessor</summary>

Renderer 面向用户语义，负责模板化、tokenization 与多模态/扩展输入渲染，产出 `EngineInput`。InputProcessor 面向 EngineCore 契约，负责参数与长度校验、request-local 参数补全以及构造 `EngineCoreRequest`。
</details>

<details>
<summary>2. 为什么还要构造 Request</summary>

`EngineCoreRequest` 是可序列化的提交消息；`Request` 是 EngineCore 内持续变化的运行状态，包含 status、computed/output token、block hash、preemption、in-flight token 等。
</details>

<details>
<summary>3. 离线返回顺序</summary>

`OfflineInferenceMixin._run_engine()` 只收集 finished output，循环结束后按整数 request ID 排序；request ID 按输入遍历顺序由 counter 生成。
</details>

<details>
<summary>4. 为什么先注册前端状态</summary>

这样并发 task、取消逻辑和可能很快返回的 output 都能找到本地 `RequestState`；源码明确要求在第一次 `await` 前完成注册。
</details>

<details>
<summary>5. Client 差异</summary>

`InprocClient` 直接调用同进程 `EngineCore`，并由调用者触发 step；`AsyncMPClient` 使用 msgpack/ZMQ 与后台 `EngineCoreProc` 通信，通过 `asyncio.Queue` 异步接收输出。
</details>

<details>
<summary>6. Worker 进程边界</summary>

单 rank 默认 `UniProcExecutor`，它在 EngineCore 进程内实例化 `WorkerWrapperBase`。只有 `mp`、Ray 等 backend 才把 Worker 放进其他进程。
</details>

<details>
<summary>7. 两个 Output</summary>

`SchedulerOutput` 从控制面发往执行侧，描述本 step 要算哪些 request/token/block；`EngineCoreOutputs`（含逐请求 `EngineCoreOutput`）从 EngineCore 发回前端，描述各请求新产生的 token 和完成状态。
</details>

<details>
<summary>8. 前端触发 abort</summary>

当增量 detokenization 发现 stop string 而 EngineCore 尚未把请求标记 finished 时，`OutputProcessor` 会把内部 ID 放入 `reqs_to_abort`，通知后端清理（流式输入会话的终态清理见第 03 章）。
</details>

<details>
<summary>9. 双边清理</summary>

前端拥有 collector、detokenizer 和 ID mapping；后端拥有 Scheduler、KV Cache 和 Worker 状态。只清理一侧都会产生泄漏或无效计算。
</details>

<details>
<summary>10. DELTA 合并</summary>

当 producer 快于 consumer 时，合并多个 delta 能限制前端输出积压和 task 切换，同时保留已经生成的文本、token、logprobs 以及不同 choice index。
</details>

## 2.27 源码与资料索引

下面按主题整理本章使用的核心证据入口；复核结论时优先按路径和符号定位，不依赖行号：

- `vllm/entrypoints/llm.py`（`LLM.generate`）、`vllm/entrypoints/common/offline.py`（`OfflineInferenceMixin`）
- `vllm/entrypoints/openai/chat_completion/serving.py`（`OpenAIServingChat`）、`vllm/entrypoints/openai/chat_completion/message_assembly.py`（`assemble_chat_message_fields`）
- `vllm/entrypoints/launchers/api_server/routers.py`（`register_api_routers`）、`vllm/entrypoints/openai/decisions/api_router.py`（`create_decision`）、`vllm/entrypoints/openai/decisions/serving.py`（`OpenAIServingDecisions`）、`vllm/entrypoints/generate/structured_decisions/api_router.py`（`create_structured_decision`）、`vllm/entrypoints/generate/structured_decisions/serving.py`（`ServingStructuredDecisions`）
- `vllm/renderers/base.py`（`BaseRenderer`）、`vllm/renderers/online_renderer.py`（`OnlineRenderer`）
- `vllm/v1/engine/input_processor.py`（`InputProcessor.process_inputs`、`_validate_prompt_len`、`assign_request_id`）
- `vllm/v1/engine/llm_engine.py`（`LLMEngine`）、`vllm/v1/engine/async_llm.py`（`AsyncLLM.check_admission`、`add_request`、`_add_request`、`generate`、`_run_output_handler`、`abort`、`pause_generation`）
- `vllm/v1/engine/core_client.py`（`EngineCoreClient.make_client`、`InprocClient`、`SyncMPClient`、`AsyncMPClient`、`DPAsyncMPClient`、`DPLBAsyncMPClient`）
- `vllm/v1/engine/__init__.py`（`EngineCoreRequest`、`EngineCoreOutputs`、`EngineCoreOutput`、`packed_logprobs`）
- `vllm/v1/engine/core.py`（`EngineCore.preprocess_add_request`、`add_request`、`step`、`_wait_for_output`、`_process_aborts_queue`；`EngineCoreProc.run_busy_loop`、`process_input_sockets`、`process_output_sockets`、`_handle_mm_cache_miss`、`_handle_request_validation_error`、`_handle_request_preproc_error`）
- `vllm/v1/engine/output_processor.py`（`RequestOutputCollector`、`OutputProcessor.process_outputs`、`_trim_surplus_tokens`、`abort_requests`、`propagate_error`）
- `vllm/v1/engine/logprobs.py`（`LogprobsProcessor.update_from_output`）
- `vllm/v1/request.py`（`Request`、`RequestStatus`）、`vllm/v1/core/sched/output.py`（`SchedulerOutput`）、`vllm/v1/core/sched/utils.py`（`check_stop`）、`vllm/entrypoints/serve/utils/api_utils.py`（`get_max_tokens`）
- `vllm/config/parallel.py`（`ParallelConfig.__post_init__`）、`vllm/v1/executor/abstract.py`（`Executor.get_class`）、`vllm/v1/executor/uniproc_executor.py`（`UniProcExecutor._init_executor`）、`vllm/v1/executor/multiproc_executor.py`（`MultiprocExecutor._init_executor`）
- `vllm/utils/network_utils.py`（`make_zmq_socket`）、`vllm/distributed/device_communicators/shm_broadcast.py`（`MessageQueue`、`ShmRingBuffer`）
- `tests/v1/engine/test_output_processor.py`、`tests/v1/engine/test_async_llm.py`、`tests/v1/engine/test_abort_final_step.py`
- `docs/design/arch_overview.md`
- [本项目第 2 章模拟器](../../examples/ch02_request_lifecycle.py)、[测试](../../tests/test_ch02_request_lifecycle.py)、[实验记录](../../experiments/ch02-request-lifecycle.md)

## 完成状态

这里区分正文完成、静态源码核对和真实 GPU 运行验证；没有在 GPU 上实际执行过的实验不会提前标为已验证：

- [x] 对比 offline 与 online 两条入口，并标出协议面扩展入口。
- [x] 逐跳追踪 Renderer、InputProcessor、EngineCoreClient、EngineCore 和 OutputProcessor。
- [x] 区分七种关键数据形态（含 `EngineCoreOutputs.packed_logprobs`）并标出并发、ZMQ 与进程边界。
- [x] 修正单 GPU `UniProcExecutor` 下 Worker 并非独立进程的过度概括。
- [x] 覆盖 stop string、多 token 停止边界、client cancel、final-step abort、pause 拒单与 output handler error。
- [x] 提供可运行生命周期模拟器和 12 个单元测试（含 `core.add_request` 拦截断言）。
- [ ] 在真实 NVIDIA GPU 上采集 online/offline 运行 trace。

本章内容已经完整，`content_complete=true`。由于当前环境没有真实 vLLM GPU runtime，`runtime_verified=false`，待 GPU 动态验证，状态为 `draft`。
