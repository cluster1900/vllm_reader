---
title: "第08章 异步执行、torch.compile 与 CUDA Graph"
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
scope: "V1 Engine 的异步调度与 batch queue、vLLM compile、piecewise/full CUDA Graph、GPUModelRunner `CudaGraphManager` 的 dispatch、capture、replay 和 fallback"
prerequisites:
  - 第04章
  - 第06章
  - 第07章
---

# 第08章 异步执行、torch.compile 与 CUDA Graph

> 当一次模型 forward 已经缩短到几毫秒，性能瓶颈往往不再只是“GPU 算得够不够快”，
> 而是 CPU 能否及时准备下一批输入、Python 能否少做重复工作，以及成百上千个短小 kernel
> 能否减少每次前向传播的发射与提交开销（kernel launch/dispatch overhead）。

## 本章定位

第 07 章已经走通 `SchedulerOutput -> Worker -> Model Runner -> Model -> Sampler`。本章不改变
模型的数学计算，而是回答一个工程问题：如何让这条执行路径少等待、少重复解释、少逐个发射 kernel。

初学者最容易把本章的三个优化混成同一件事，先把它们拆成三条彼此独立的轴：

| 优化轴 | 核心组件 | 要减少的成本 | 不直接解决什么 |
|---|---|---|---|
| 调度与输出异步化 | `AsyncScheduler`、batch queue、copy stream | CPU 与 GPU 相互等待、D2H（Device-to-Host，显存到主机拷贝）阻塞 | 不减少 Transformer FLOPs（浮点运算次数） |
| `torch.compile` | Dynamo、FX、`VllmBackend`、Inductor、passes | Python 解释开销、算子边界与中间访存 | 不自动等于 CUDA Graph replay |
| CUDA Graph | `CudaGraphManager`、static buffer、capture/replay | CPU 逐个提交 kernel 的 launch 开销 | 不减少单个 kernel 内部的计算量 |

```mermaid
flowchart LR
    R["同一个推理 step"] --> A["异步调度\n让 CPU 与 GPU 重叠工作"]
    R --> C["torch.compile\n改写与编译计算图"]
    R --> G["CUDA Graph\n录制并重放 launch 序列"]
    A --> P["更短的空闲间隙"]
    C --> P
    G --> P
```

> **读图方法：** 从左到右看同一个 step 如何同时受益于三条优化轴。三者各自切掉一类开销，可以叠加，但不是同一个开关；排查性能问题时，必须先判断收益或回退来自哪一条轴。

**核心结论：** 异步调度、`torch.compile` 和 CUDA Graph 可以协同，但互不替代。判断性能变化时，不能只看总吞吐数字，必须拆开确认每一层是否生效。

本章绑定源码 revision `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`（vLLM `main`，提交日期 2026-12-25），文中沿用以下标签区分结论强度：

- **源码事实**：当前 revision 下可直接定位到的代码行为。
- **设计意图**：源码注释或同 revision 设计文档给出的目标。
- **设计含义**：结合多处源码机制归纳出的工程解释。
- **教学模型**：随书纯 Python 示例，只验证状态与选择契约，不模拟真实 CUDA 性能。

## 阅读目标

读完本章后，你应该能够：

1. 把一个 step 的 CPU preparation、H2D、GPU forward、sampling、D2H 和 scheduler update 分开看。
2. 区分 batch queue 与 `AsyncScheduler` 各自解决的问题，并理解 `async_scheduling_depth` 的作用。
3. 解释 `num_output_placeholders`、`num_output_placeholder_steps` 与确认边界，以及 stale output 为什么不能重复扣减。
4. 区分 `CompilationMode` 与 `CUDAGraphMode`，以及配置模式与运行时模式的区别。
5. 从 `@support_torch_compile` 追到 Dynamo、`VllmBackend`、切图、`PiecewiseBackend` 和编译缓存。
6. 解释为什么 CUDA Graph 要求地址、shape 和 workspace 生命周期稳定。
7. 沿 `GPUModelRunner` 与 `CudaGraphManager` 追完一次 batch 的查表、compatibility 检查、capture、replay 与 fallback。
8. 解释 prefill token 列表与 decode 请求数列表分离的原因，以及显存预算中 graph profiling 与 KV Cache 的竞争关系。
9. 设计同时报告冷启动、稳定态、graph 命中率、padding 与显存容量的对照实验。

## 如何阅读本章

这一章围绕三个相互独立的问题展开：CPU 与 GPU 能不能重叠干活（8.1–8.5）、PyTorch 计算图能不能提前编译优化（8.6–8.8）、GPU kernel 启动序列能不能录下来整包重放（8.9–8.17）。接着讲如何看懂 profile、排查故障和设计实验（8.18–8.21，后续 8.22–8.25 为练习、误解、小结与索引）。

阅读本章不需要预先学过编译器或 CUDA 驱动内部。可以先记住下面五个常见词的直觉含义：

- **eager**：像普通 Python 代码一样，跑到哪一行就立刻向 GPU 提交哪一个算子。
- **计算图 / Dynamo / FX / Inductor**：把一段模型 forward 里的运算和依赖抽成一张图；Dynamo 负责从 Python 抓图，FX 是图的数据结构，Inductor 把图生成更紧凑的底层代码。
- **pass 与 guard**：pass 是对图做的一次改写（比如把相邻算子融合）；guard 是复用编译结果前的条件检查（比如检查输入维度和类型是否变了）。
- **CUDA Graph**：把一连串 GPU kernel 的提交关系和内存地址提前录成“操作清单”（capture），后面每次执行只发一次 `replay()`。
- **padding**：录好的 CUDA Graph 只认固定大小；实际批比图小一点时，补上空行凑齐尺寸再重放，最后只取真实那几行的输出。

**推荐两遍读法：** 第一遍读 8.1–8.2、8.6、8.9–8.11、8.15 和 8.20，先把三条优化轴的直觉和关系建立起来；第二遍再细读 8.3–8.5 的异步账本与 8.12–8.14、8.17 的 `CudaGraphManager` 内部细节。**停下来算：** 实际 3 个 token 命中 4-token graph，多算 1 个 padding 行，输入地址也必须与 capture 时一致；graph 命中并不等于零额外开销。

## 8.1 先建立正确的时间成本模型

要看懂后面三类优化各自在省什么时间，先得把“一个推理 step 里到底发生了哪些事”拆成时间账本，再看清 decode 为什么格外容易暴露 CPU 提交开销，以及冷启动、稳定态、显存三张账之间的权衡。

### 8.1.1 “GPU utilization 低”不只说明算子慢

一次 decode step 从调度到更新状态，可以拆成下面这串阶段：

```mermaid
flowchart TD
    S["Scheduler\n选请求和 token"] --> U["更新持久状态"]
    U --> I["准备 input / metadata"]
    I --> H["H2D copy"]
    H --> F["model forward"]
    F --> L["logits / sample"]
    L --> D["D2H copy"]
    D --> O["Scheduler update"]
```

> **读图方法：** 从上到下看一次 step 的全流程。上面三框和最后一框主要跑在 CPU 上，中间两框（forward、sample）跑在 GPU 上，H2D 与 D2H 是两者之间的数据搬运；只要各框串行等待，CPU 侧耗时就会在 GPU 上留下空闲空隙。

先看一个完全串行、互不重叠的教学模型。下面每个 $\Delta t$ 都代表一段耗时（单位为 ms），下标分别对应调度、准备、主机到设备拷贝（H2D）、模型前向、采样、设备到主机拷贝（D2H）和结算：

$$
\begin{aligned}
\Delta t_{\mathrm{step}}={}&\Delta t_{\mathrm{sched}}+\Delta t_{\mathrm{prepare}}+\Delta t_{\mathrm{H2D}}\\
&+\Delta t_{\mathrm{forward}}+\Delta t_{\mathrm{sample}}+\Delta t_{\mathrm{D2H}}+\Delta t_{\mathrm{update}}.
\end{aligned}
$$

**白话：** 完全串行时，一步的总耗时就是上面每个阶段耗时的简单相加，因为每一段都要等上一段彻底结束才开始。异步执行的目标不是把各项变成零，而是在数据依赖允许时让 CPU 与 GPU 同时干活。

**其中：** $\Delta t_{\mathrm{step}}$ 是单步墙钟耗时；右侧七项依次为调度、准备（合并了上图的“更新持久状态”与“准备 input / metadata”）、H2D、前向、采样、D2H 与调度器结算，单位均为 ms。

**怎么算出来：** 互不重叠的阶段首尾相接，总时长等于各项之和。举一组教学数字（非实测）：

$$
\Delta t_{\mathrm{step}}=0.5+1.0+0.3+6.0+0.4+0.2+0.6=9.0\ \mathrm{ms}
$$

其中 forward 占 $6.0/9.0\approx67\%$；调度、准备、结算三段 CPU 工作合计 $0.5+1.0+0.6=2.1\ \mathrm{ms}$（约 23%）。如果 CPU 工作能完全被 GPU 执行盖住，单步墙钟最多降到 $9.0-2.1=6.9\ \mathrm{ms}$——这只是重叠上限的直觉，实际还要受依赖和同步点约束。单位检查：七项均为 ms，相加仍为 ms。

**核对：** 这是教学模型，没有对应的源码公式；各框对应的真实代码阶段见 8.2、8.3 和 8.5 节。

### 8.1.2 为什么 decode 更容易暴露 launch 开销

Prefill 一次处理成百上千个 prompt token，单个矩阵运算本身耗时较长，CPU 提交开销很容易被盖住；而普通 decode 每个请求每步只推进 1 个（或开启投机解码时几个）token。模型越小、batch 越小、每个 kernel 越短，GPU 消化算子的速度就越容易追上 CPU 发射速度，Python 调度与 kernel launch 在总时间里的占比随之上升。

**设计含义：** CUDA Graph 对短小、重复、shape 集中的 decode batch 往往更有吸引力；但这不是“decode 开了 CUDA Graph 就一定更快”的无条件结论，实际收益还取决于模型、硬件、batch 分布、attention backend 和图命中率。

### 8.1.3 延迟、吞吐和冷启动是三张账

评估编译与 CUDA Graph 时，不能只盯着稳定态 token/s，必须同时算清三张账：**冷启动账**（首次编译、profiling 与图捕获耗时）、**稳定态账**（重叠与 replay 带来的 TPOT（Time Per Output Token，单输出 token 时延）与吞吐改善）以及**显存与磁盘账**（编译缓存、graph pool、静态缓冲区对 KV Cache 的挤占，加上未命中时的 eager fallback 与 padding 多算的无效行）。

## 8.2 同步 step 与 batch queue

先把“引擎主循环如何让多个 step 同时在途”看清楚。这一节从普通的同步 `EngineCore.step` 出发，引出支持多批次并发的 `step_with_batch_queue`，说明队列深度 `max_concurrent_batches` 如何由流水线并行（PP）和 `async_scheduling_depth` 决定，并用一个两级流水小例子算清重叠收益的上限。

### 8.2.1 普通 `EngineCore.step`

普通路径先调用 `scheduler.schedule()`，再以 `non_block=True` 发起 `execute_model()`；在 Worker 执行前向的同时，CPU 顺便计算结构化输出的 grammar bitmask，随后在 `_wait_for_output(future)` 等待结果。如果 `execute_model()` 只准备好待采样状态而返回 `None`，再调用 `sample_tokens()`，最后处理中途取消请求并调用 `scheduler.update_from_output()`。

[源码] `vllm/v1/engine/core.py` - `EngineCore.step`

```mermaid
sequenceDiagram
    participant E as EngineCore
    participant S as Scheduler
    participant W as Executor/Worker
    E->>S: schedule()
    E->>W: execute_model(non_block=True)
    E->>S: get_grammar_bitmask()
    E->>W: _wait_for_output(future)
    alt execute_model 返回 None
        E->>W: sample_tokens(grammar_output)
    end
    E->>S: update_from_output()
```

> **读图方法：** 从上到下沿时间顺序追一条普通 step。`execute_model(non_block=True)` 和 `get_grammar_bitmask()` 之间已经有局部重叠，但本步结束前必须等到结果返回，才能进入下一轮 `schedule()`。

### 8.2.2 batch queue 先填队列，再取最老结果

当 `vllm_config.max_concurrent_batches > 1` 时，`EngineCore` 构造容量为 `batch_queue_size` 的双端队列，并走 `step_with_batch_queue()`。主逻辑很简单：**能往队列里塞新 batch 就先通过 `appendleft()` 塞入并立刻返回，等队列满或暂时没有可调度请求时，再从队尾 `pop()` 阻塞等待最早提交的那个 batch 的结果并调用 `update_from_output()`。**

唯一会打断“先塞再等”的边界是结构化输出（structured output）依赖上一轮尚未返回的真实 token（`pending_structured_output_tokens` 为真）：此时 `EngineCore` 将本步暂存进 `self.deferred_step`、暂停新调度，等冲突的在途 batch 全部结算后再恢复采样——完整流程见 8.3.4 节与第 03 章 3.11.1 节。

[源码] `vllm/v1/engine/core.py` - `EngineCore.__init__`、`EngineCore.step_with_batch_queue`

### 8.2.3 `max_concurrent_batches` 从哪里来

队列能同时容纳多少个在途 batch，由 `VllmConfig.max_concurrent_batches` 决定：开启 Pipeline Parallelism（$\mathrm{PP}$ 个阶段）时至少需要 $\mathrm{PP}$ 个并发 batch 填满各级流水；开启 `scheduler_config.async_scheduling` 后再多留 `async_scheduling_depth - 1` 个槽位，得到 `pp_size + async_scheduling_depth - 1`。

`SchedulerConfig.async_scheduling_depth` 默认为 `2`（且要求 $\ge 2$）：默认 1 步在 GPU 上跑、1 步在 CPU 上提前准备，队列长度为 $\mathrm{PP} + 1$。若主机往返耗时大于单步 GPU 计算（如跨节点、小 batch 投机解码），可将其调大到 3 或更高让 CPU 提前多备几步：

| $\mathrm{PP}$ | `async_scheduling` | `async_scheduling_depth` | `max_concurrent_batches` | 直观含义 |
|---:|---|---:|---:|---|
| 1 | 关闭 | 忽略 | 1 | 同步执行，一次只跑 1 步 |
| 1 | 开启 | 2（默认） | 2 | GPU 跑 1 步，CPU 提前备 1 步 |
| 1 | 开启 | 3 | 3 | GPU 跑 1 步，CPU 最多提前备 2 步 |
| 4 | 关闭 | 忽略 | 4 | 填满 4 级 PP 流水线 |
| 4 | 开启 | 2（默认） | 5 | 4 级 PP 再加 1 步异步重叠 |

[源码] `vllm/config/vllm.py` - `VllmConfig.max_concurrent_batches`

[源码] `vllm/config/scheduler.py` - `SchedulerConfig.async_scheduling`、`SchedulerConfig.async_scheduling_depth`

[测试] `tests/test_config.py` - `test_async_scheduling_depth_sets_concurrent_batches`、`test_async_scheduling_depth_below_two_is_rejected`

至于 `async_scheduling` 能否开启，由 `VllmConfig` 后处理统一判定：用户显式开启时，若遇到 ROCm DeepEP（DeepSeek 专家并行通信库）high-throughput + DBO（Dual-Batch Overlap，双批次重叠微批执行）或当前 executor 不支持异步调度，会直接抛出 `ValueError`；未显式指定（`None`）时，pooling 模型、不支持的 executor 或 ROCm DeepEP-HT + DBO 会自动关闭，其余默认开启。

**纠正：** batch queue 不等于 `AsyncScheduler`。PP 即使不开异步调度也需要 `pp_size` 个并发 batch 填满流水线；`AsyncScheduler` 更进一步，允许**同一个请求**在上一轮输出还没回到 CPU 时继续被排进下一步。

### 8.2.4 一个两级流水教学模型

用最小数字感受重叠上限：设每步 CPU 准备 $\Delta t_{\mathrm{prepare}}=2\ \mathrm{ms}$、GPU 执行 $\Delta t_{\mathrm{forward}}=5\ \mathrm{ms}$，连续跑 $n_{\mathrm{step}}=4$ 步。完全串行时，每步都要等 GPU 彻底完成才准备下一步：

$$
n_{\mathrm{step}}\,(\Delta t_{\mathrm{prepare}}+\Delta t_{\mathrm{forward}})=4\times(2+5)=28\ \mathrm{ms}
$$

**白话：** 同步模式下每一步都要“先准备、再跑完 GPU”，4 步就是把 7 ms 重复 4 次。

**其中：** $n_{\mathrm{step}}$ 是连续执行的步数（4），$\Delta t_{\mathrm{prepare}}$、$\Delta t_{\mathrm{forward}}$ 单位为 ms。

**怎么算出来：** 单步 $2+5=7\ \mathrm{ms}$，四步首尾相接，$4\times7=28\ \mathrm{ms}$。单位检查：无量纲步数乘 ms 仍为 ms。

开启默认的 `async_scheduling_depth = 2`（最多 2 步同时在途：GPU 跑当前步，CPU 提前备下一步）后，总耗时降到 22 ms：

```mermaid
sequenceDiagram
    participant C as CPU
    participant G as GPU
    Note over C,G: 同步执行：每步都等 GPU 完成再准备下一步（共 28 ms）
    C->>C: S0 prepare (0-2 ms)
    C->>G: 提交 S0
    G->>G: S0 run (2-7 ms)
    G-->>C: S0 完成
    C->>C: S1 prepare (7-9 ms)
    C->>G: 提交 S1
    G->>G: S1 run (9-14 ms)
    G-->>C: S1 完成
    C->>C: S2 prepare (14-16 ms)
    C->>G: 提交 S2
    G->>G: S2 run (16-21 ms)
    G-->>C: S2 完成
    C->>C: S3 prepare (21-23 ms)
    C->>G: 提交 S3
    G->>G: S3 run (23-28 ms)
    G-->>C: S3 完成
```

> **读图方法：** 对照上下两张图的时间刻度。上面这张同步图里，每当 CPU 在 prepare（2 ms）时 GPU 都在空等，GPU 在 run（5 ms）时 CPU 也在空等。

```mermaid
sequenceDiagram
    participant C as CPU
    participant G as GPU
    Note over C,G: 重叠执行（depth=2）：GPU 跑当前步时 CPU 备下一步（共 22 ms）
    C->>C: S0 prepare (0-2 ms)
    C->>G: 提交 S0
    par GPU 跑 S0 (2-7 ms)
        G->>G: S0 run (2-7 ms)
    and CPU 备 S1 (2-4 ms)
        C->>C: S1 prepare (2-4 ms)
        C->>G: 提交 S1
    end
    G-->>C: S0 完成 (7 ms，腾出队位)
    par GPU 跑 S1 (7-12 ms)
        G->>G: S1 run (7-12 ms)
    and CPU 备 S2 (7-9 ms)
        C->>C: S2 prepare (7-9 ms)
        C->>G: 提交 S2
    end
    G-->>C: S1 完成 (12 ms，腾出队位)
    par GPU 跑 S2 (12-17 ms)
        G->>G: S2 run (12-17 ms)
    and CPU 备 S3 (12-14 ms)
        C->>C: S3 prepare (12-14 ms)
        C->>G: 提交 S3
    end
    G-->>C: S2 完成 (17 ms)
    G->>G: S3 run (17-22 ms)
    G-->>C: S3 完成 (22 ms)
```

> **读图方法：** 按 `depth=2` 的真实队容节奏读：S0 在 2–7 ms 运行时 CPU 在 2–4 ms 备好 S1，队列满 2 个后 CPU 等 S0 在 7 ms 返还队位再备 S2（7–9 ms），以此类推；GPU 从 2 ms 起连续跑完 S0–S3 没有任何停顿，总时长从 28 ms 缩短到 22 ms。

重叠后的总耗时公式为：

$$
\Delta t_{\mathrm{prepare}}+(n_{\mathrm{step}}-1)\max(\Delta t_{\mathrm{prepare}},\Delta t_{\mathrm{forward}})+\Delta t_{\mathrm{forward}}=2+3\times5+5=22\ \mathrm{ms}
$$

**白话：** 第 0 步的 CPU 准备和最后一步的 GPU 执行都躲不掉；中间每多一步，墙钟只增加“CPU 和 GPU 里较慢那一方”的耗时。

**其中：** 符号与同步式相同，单位均为 ms。

**怎么算出来：** 0–2 ms 是 S0 准备；之后 CPU（2 ms）总比 GPU（5 ms）快，中间 3 步每步只需等较慢的 5 ms，最后一步 GPU 再跑 5 ms，合计 $2+3\times5+5=22\ \mathrm{ms}$，比同步省下 6 ms。若反过来 CPU 更慢（如准备 5 ms、GPU 2 ms），瓶颈换成 CPU，仍是较慢者主导。单位检查：各项均为 ms。

**核对：** $n_{\mathrm{step}}=1$ 时公式退化为 $\Delta t_{\mathrm{prepare}}+\Delta t_{\mathrm{forward}}$，与同步一致；随书函数 `overlapped_timeline()`（`examples/ch08_async_compile_graph.py`）省略了 `depth=2` 的队容上限（CPU 连续备完 S1–S3），但因 GPU 是瓶颈，两者的总耗时完全相同，均与 `tests/test_ch08_async_compile_graph.py` 中 `TimelineTest`（28 ms vs 22 ms）一致。真实系统里还有 scheduler 状态依赖、H2D/D2H stream、PP、DP 同步与采样依赖，不能把该教学公式直接当生产预测值。

## 8.3 `AsyncScheduler`：用 placeholder 表示尚未知的 token

batch queue 只是允许多个步同时在途；如果同一个请求上一轮采出的 token 还没传回 CPU，下一轮调度凭什么知道它“算到哪了”？`AsyncScheduler` 引入占位计数（placeholder）把“乐观推进”和“已确认位置”分开记账，既让单请求也能连续重叠，又守住缓存与终止条件的正确性。

### 8.3.1 同一请求为何能提前进入下一步

同步调度器等输出回到 CPU 后才更新请求进度；异步调度器必须在结果仍在 GPU/Worker 时继续给同一请求排下一步，因此把请求的进度拆成两条线：

- **乐观进度**：已经排进在途计算，但输出尚未返回确认的位置（`request.num_computed_tokens`）。
- **确认进度**：即使所有在途投机 token 全部被拒绝也不会回退的位置。

[源码] `vllm/v1/core/sched/async_scheduler.py` - `AsyncScheduler._update_after_schedule`

围绕在途工作，源码使用了两条保守边界，分别回答不同问题：

$$
N_{\mathrm{confirmed}}=N_{\mathrm{computed}}-N_{\mathrm{placeholders}}
$$

$$
N_{\mathrm{cacheable}}=N_{\mathrm{computed}}-N_{\mathrm{in\ flight}}
$$

**白话：** 第一条回答“输出序列里哪些位置已经敲定”，可恢复流式请求停止后据此确定续跑起点（`Scheduler._handle_stopped_request` 的 `safe_frontier`），也用于判断多模态 encoder 缓存能否安全释放；第二条回答“哪些 token 的 KV 已经不在途、可以放心登记 prefix cache”，在 `Scheduler.update_from_output` 结算输出时传给 `kv_cache_manager.cache_blocks()`（见 8.4.3）。注意 prompt 的 block 另在调度分配 `allocate_slots` 时就会按已知 token 数登记，不受第二条限制。

**其中：** 单位均为 token。
- $N_{\mathrm{computed}}$：`request.num_computed_tokens`，调度器乐观推进的位置（不是 GPU 已算完的位置）；
- $N_{\mathrm{placeholders}}$：`request.num_output_placeholders`，已排进在途 step、输出尚未确认的 token 数；
- $N_{\mathrm{in\ flight}}$：`request.num_in_flight_tokens`，所有已调度但输出尚未返回的 token 数，既包括 decode 输出位置，也包括 prefill chunk。

**怎么算出来：** 每次调度完，`Scheduler._update_after_schedule` 同时把本步调度的 token 数加到 `num_computed_tokens` 和 `num_in_flight_tokens`；随后 `AsyncScheduler._update_after_schedule` 只给**非 prefill chunk** 的请求增加 `num_output_placeholders`。两条边界都是“先乐观往前加，需要安全边界时再扣掉未落地部分”。看两种典型情形（教学数字）：

| 情形 | $N_{\mathrm{computed}}$ | $N_{\mathrm{placeholders}}$ | $N_{\mathrm{in\ flight}}$ | $N_{\mathrm{confirmed}}$ | $N_{\mathrm{cacheable}}$ |
|---|---:|---:|---:|---:|---:|
| A. 稳态 decode：已确认 100 个，2 步 decode 在途 | 102 | 2 | 2 | $102-2=100$ | $102-2=100$ |
| B. 100-token prompt 的首个 prefill chunk（64 token）刚调度 | 64 | 0 | 64 | $64-0=64$ | $64-64=0$ |

情形 A 中在途的都是 decode 输出位置，两条边界重合在 100；情形 B 是 prefill chunk，不产生输出 placeholder，所以按 $N_{\mathrm{computed}}-N_{\mathrm{in\ flight}}$ 算出的在途 KV 边界是 0。表里展示的是“刚调度完”的瞬时快照；真实源码在 `Scheduler.update_from_output` 里先扣掉刚返回这一步的 `num_in_flight_tokens`，再按剩余差值调用 `cache_blocks`。

```mermaid
flowchart TB
    subgraph DEC["情形 A：稳态 decode，N_computed = 102"]
        direction LR
        A1["位置 0 到 99\n已确认，KV 已落地\n边界：100"] --> A2["位置 100 到 101\n2 个在途 token\n= 2 个 placeholder"]
    end
    subgraph PRE["情形 B：prompt 100 token，首个 chunk，N_computed = 64"]
        direction LR
        B0["computed - in_flight 边界：0"] --> B1["位置 0 到 63\n64 个在途 token\n无 placeholder"] --> B2["位置 64 到 99\n尚未调度"]
    end
    DEC ~~~ PRE
```

> **读图方法：** 上下两个子图对应上表 A、B 两行。对比两行中“安全边界”落在哪里：稳态 decode 里两条边界重合；prefill chunk 没有 placeholder，但整段 chunk 仍在途，所以 `computed - in_flight` 为 0。

**核对：** 随书示例 `examples/ch08_async_compile_graph.py` 的 `AsyncRequestState.confirmed_tokens` 与测试 `tests/test_ch08_async_compile_graph.py` 的 `PlaceholderTest` 验证了第一条边界；第二条对应 `vllm/v1/core/sched/scheduler.py` - `Scheduler.update_from_output` 中的 `cache_blocks(request, request.num_computed_tokens - request.num_in_flight_tokens)`。切记：这些差值是调度器用来限制缓存和资源回收的逻辑边界，不等同于 GPU 执行完成信号；释放在途 KV block 时还需配合 step fence（见第 04 章）。

### 8.3.2 schedule 后 placeholder 如何增加

对于非 prefill chunk，请求在本轮调度后的输出 placeholder 数量更新为：

$$
N_{\mathrm{placeholders}}'=N_{\mathrm{placeholders}}+N_{\mathrm{sampled}}+N_{\mathrm{spec}}
$$

**白话：** 一步 decode 会产出一个正常采样位置，外加若干投机草稿（draft）位置；这些位置都要等 Worker 返回后才揭晓，因此先全部记成 placeholder。

**其中：** 单位均为 token。$N_{\mathrm{placeholders}}$ 与 $N_{\mathrm{placeholders}}'$ 是调度前后的 `num_output_placeholders`；$N_{\mathrm{sampled}}$ 是 `num_sampled_tokens_per_step`（普通自回归模型为 1，无 bonus token 的 diffusion 模型为 0）；$N_{\mathrm{spec}}$ 是本步为该请求调度的投机 token 数（`len(spec_decode_tokens.get(req_id, ()))`）。

**怎么算出来：** 源码就是一次加法：`request.num_output_placeholders += self.num_sampled_tokens_per_step + cur_num_spec_tokens`。算例：调度前 $N_{\mathrm{computed}}=10$、$N_{\mathrm{placeholders}}=0$，本步 $N_{\mathrm{sampled}}=1$、$N_{\mathrm{spec}}=3$，则 $N_{\mathrm{placeholders}}'=0+1+3=4$；同时 $N_{\mathrm{computed}}$ 加上 4 变为 14，因此 $N_{\mathrm{confirmed}}=14-4=10$ 保持不变——乐观前沿前移了，确认边界没动。

**核对：** 与 `examples/ch08_async_compile_graph.py` 的 `AsyncRequestState.schedule_decode` 及测试 `test_schedule_moves_optimistic_not_confirmed_boundary`（14、4、10）一致。

在 `AsyncScheduler._update_after_schedule` 中，除了累加 `num_output_placeholders`，还会同步更新三件事：

1. **按步计数 `request.num_output_placeholder_steps += 1`**：记录“有几个产生输出的在途 step”。当 `async_scheduling_depth > 2` 让多个 step 同时在途时，`Scheduler._min_in_flight_output_tokens` 利用 `max(1, num_output_placeholder_steps * num_sampled_tokens_per_step)` 估算“即使所有 draft 全被拒绝，在途 step 至少也会产出几个 token”，避免超过 `max_tokens` 后白排多余步。
2. **临时占位草稿列表**：把 `request.spec_token_ids` 设为长度为 `scheduler_output.num_spec_tokens_to_schedule` 的 `-1` 列表，真正草稿 token ID 由 Worker 在设备侧更新。
3. **设置下次可调度步**：把 `request.next_decode_eligible_step` 设为 `current_step + decode_stagger`（默认 `decode_stagger = pp_size`；仅 XPU 关闭 `VLLM_XPU_PP_MICROBATCH` 时为 1），保证 PP 场景下的微批次交错节奏。

[源码] `vllm/v1/core/sched/async_scheduler.py` - `AsyncScheduler.__init__`、`AsyncScheduler._update_after_schedule`

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler._min_in_flight_output_tokens`

[测试] `tests/v1/core/test_async_scheduler.py` - `test_no_steps_past_max_tokens_with_deep_batch_queue`

```mermaid
sequenceDiagram
    participant S as AsyncScheduler
    participant R as Request
    participant W as Worker
    S->>R: 调度 sampled + spec 位置
    S->>R: placeholders += 本步占位，placeholder_steps += 1
    S->>R: spec_token_ids = [-1, ...]
    S->>W: 发送 SchedulerOutput
    W-->>S: 稍后返回真实 sampled / spec 结果
```

> **读图方法：** 从上到下看一次异步 decode 调度的状态写入：Scheduler 先把“账”记在 `Request` 上（token 占位、步数占位和 `-1` 草稿占位），再发给 Worker；真实 token 值稍后异步回来对账。

### 8.3.3 placeholder 不是 token ID

初学者常混淆两类字段：`spec_token_ids` 里的 `-1` 列表（例如 `[-1, -1, -1]`）是尚未拿到真实 draft token ID 时的临时占位符，不能当作合法词表 ID 送进模型；`num_output_placeholders` 与 `num_output_placeholder_steps` 则是请求级的未确认计数（记“还有多少个位置、多少个步尚未揭晓”），也不是具体的 token 内容。

### 8.3.4 structured output 为什么可能延迟 sampling

开启结构化输出（如 JSON Schema 约束）时，下一轮合法 token 的 bitmask 取决于上一轮实际采出的 token。如果请求还有未确认的 placeholder（`request.num_output_placeholders > 0`），`AsyncScheduler` 会把 `scheduler_output.pending_structured_output_tokens` 置为真。`EngineCore.step_with_batch_queue` 看到这个标记后，先提交 `execute_model()`，但不立即 `sample_tokens()`，而是把 `(scheduler_output, exec_future)` 存进 `self.deferred_step`；等队列里所有与该步共享请求的旧 batch 都返回并更新了真实 token（必要时还更新 `has_structured_output_spec_decode` 对应的 draft token ID），再生成 grammar bitmask 并异步调用 `sample_tokens()`。

[源码] `vllm/v1/core/sched/async_scheduler.py` - `AsyncScheduler._update_after_schedule`

[源码] `vllm/v1/engine/core.py` - `EngineCore.step_with_batch_queue`

[测试] `tests/v1/fault_tolerance/test_engine_core_sentinel.py` - `test_drain_batch_queue_clears_deferred_step`

```mermaid
flowchart TD
    A["新 batch 发起 execute_model"] --> B{"pending_structured_output_tokens?"}
    B -- 否 --> C["立刻算 grammar 并异步 sample_tokens"]
    B -- 是 --> D["存入 self.deferred_step，暂停新调度"]
    D --> E["pop 并结算队列里的旧 batch"]
    E --> F{"队列中仍有共享请求的旧 batch?"}
    F -- 是 --> E
    F -- 否 --> G["生成 grammar bitmask 并异步 sample_tokens"]
```

> **读图方法：** 重点看右侧循环：队列深度大于 2 时，可能需要连续结算多个旧 batch，直到没有冲突请求留在队列中，才会恢复 `deferred_step` 的采样。

这说明异步执行并非无视数据依赖，而是把无依赖的工作提前，把有依赖的采样明确延后到上游结果落地之后。

## 8.4 stale output、抢占与确认边界

只要有多个步同时在途，就必然要面对一个经典并发问题：如果某个请求中途因为显存紧张被抢占（preempt）并回滚了状态，但更早提交给 GPU 的那一步随后把结果送回来了，调度器该怎么处理这份“过期的输出”？

### 8.4.1 为什么会有 stale output

batch queue 中可能同时有 step $N$ 和 step $N+1$ 在 GPU 上运行。假如请求 A 在 step $N+1$ 返回前因 KV 压力被抢占，调度器会回滚它的状态并放回等待队列；但已经提交到 GPU 的计算不会凭空消失，它的输出仍会在稍后送回。相对于已经回滚或重新准入的请求状态，这份迟到的结果就是 **stale output**。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant W as Worker
    S->>W: step N (request A)
    S->>W: step N+1 (request A)
    S->>S: A 因 KV 压力被抢占并回滚
    alt 普通抢占（保留旧输出）
        W-->>S: 旧 step N+1 返回，标记为 stale 结算
        S->>W: 旧输出排空后重新准入 A
    else drop_stale_output = True
        S->>W: A 提前重新准入
        W-->>S: 旧结果返回后整份丢弃
    end
    Note over S: 迟到的输出相对新状态已过期
```

> **读图方法：** 先看上半段：在途请求被抢占后，旧计算结果仍会回来。再对比下面两个分支：普通抢占保留旧输出的 token 内容但不动已清零的 placeholder；`drop_stale_output=True`（如流式续跑或同一步恢复）则直接整份丢弃过期结果。

### 8.4.2 stale output 为什么不能扣 placeholder

抢占发生时，`Scheduler._preempt_request` 已经把该请求的 `num_output_placeholders` 和 `num_output_placeholder_steps` 全部清零，同时把 `num_stale_output_tokens` 设为当前的 `num_in_flight_tokens`。如果旧输出返回后再照常做 `num_output_placeholders -= len(new_token_ids)`，计数就会直接下溢成负数。

`Scheduler.update_from_output` 与 `Scheduler._update_request_with_output(request, new_token_ids, is_stale=False)` 由同步与异步调度共用，收到输出时按严格顺序结算：

1. 扣减 `request.num_in_flight_tokens -= num_tokens_scheduled`。
2. 若 `request.num_stale_output_tokens > 0`，同步扣减相同数量并把本次输出标记为 `output_is_stale = True`。
3. 若 `output_is_stale` 且 `request.drop_stale_output` 为真，直接丢弃整份输出。
4. 仅在**非 stale** 时，按需扣减 `num_output_placeholder_steps` 并回滚被拒绝的投机 token 计数。
5. 调用 `_update_request_with_output(..., is_stale=output_is_stale)`：逐个追加 token 并检查 stop 条件；命中 stop 时修剪多余 token，仅在非 stale 时回退 `num_computed_tokens`；最后只在**非 stale 且 `num_output_placeholders > 0`** 时按本次返回的全部 token 数（含因 stop 被修剪的）扣减 `num_output_placeholders` 并断言其非负。

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler._preempt_request`、`Scheduler.update_from_output`、`Scheduler._update_request_with_output`

[测试] `tests/v1/core/test_async_scheduler.py` - `test_kv_pressure_preemption_with_inflight_output`

```mermaid
flowchart TD
    O["收到 Worker 输出"] --> F["in_flight -= scheduled\n同步扣减 stale 份额"]
    F --> DR{"is_stale 且 drop_stale_output?"}
    DR -- 是 --> X["整份输出丢弃"]
    DR -- 否 --> S{"output_is_stale?"}
    S -- 否 --> D["扣减 placeholder_steps 与 placeholders\n断言 placeholders >= 0"]
    S -- 是 --> K["不动已清零的 placeholder 计数"]
```

> **读图方法：** 从上向下追踪一次输出到达后的分支。先扣在途账，再看是否处于丢弃模式，最后只有非 stale 输出才扣减 placeholder，从而彻底避免下溢。

### 8.4.3 KV cache 只能推进到确认边界

在 `Scheduler.update_from_output` 中，收到非空 `new_token_ids` 后，只有同时满足以下三项才会向 KV Cache 登记已落地的 block（其中 `has_output_placeholders` 必须在 `_update_request_with_output` 扣减它**之前**记录）：

1. 输出**不是** stale（`not output_is_stale`）；
2. 在更新停止状态之前，请求处于 `RUNNING` 状态；
3. 以下三者至少成立一项：更新前 `num_output_placeholders > 0`；配置了投机解码（`self.num_spec_tokens > 0`）；或者模型含 Mamba（状态空间模型）层、未开异步调度且开启了 prefix caching（让同步调度下的 Mamba 状态也能在完成前发布）。

登记边界使用 8.3.1 的 $N_{\mathrm{cacheable}}$：`cache_blocks(request, request.num_computed_tokens - request.num_in_flight_tokens)`。

```mermaid
flowchart TD
    U["update_from_output: 收到非空 new_token_ids"] --> H["先记录 has_output_placeholders"]
    H --> UP["调用 _update_request_with_output"]
    UP --> C1{"output_is_stale?"}
    C1 -- 是 --> N["跳过 cache_blocks"]
    C1 -- 否 --> C2{"更新前为 RUNNING?"}
    C2 -- 否 --> N
    C2 -- 是 --> C3{"有 placeholder，或 num_spec_tokens > 0，\n或 Mamba + 同步调度 + prefix caching?"}
    C3 -- 否 --> N
    C3 -- 是 --> CB["cache_blocks(request, computed - in_flight)"]
```

> **读图方法：** 依次过三个判断菱形：只要是 stale 或更新前已非 RUNNING 就直接跳过；三关全过才会按 `computed - in_flight` 登记 prefix cache。

[源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler.update_from_output`、`Scheduler._free_encoder_inputs`

[测试] `tests/v1/core/test_scheduler.py` - `test_free_encoder_inputs_respects_unconfirmed_placeholders`

同样的确认边界（`num_computed_tokens - num_output_placeholders`）还保护多模态 encoder input 缓存：只要在途投机拒绝仍可能回滚到某张图片对应的 token 区间，`Scheduler._free_encoder_inputs` 就不会提前释放它的 encoder cache。

### 8.4.4 异步正确性的本质

把 8.3 和 8.4 合起来看，异步调度并没有魔法，它的工程本质是“双边界状态机”：乐观调度拉大了 CPU 与 GPU 的重叠窗口，同时引入回滚与 stale output 风险；`num_output_placeholders`、`num_output_placeholder_steps` 与 `num_in_flight_tokens` 围栏把请求状态机从“单一已算位置”升级为“已确认前沿 + 在途工作账本”，保证系统只在确认边界登记缓存或释放资源。

## 8.5 输出异步拷贝：另一个重叠层

除了调度器与执行器之间的重叠，Worker 把采样结果从 GPU 搬回 CPU（D2H）也藏着一层独立异步化。如果每步采样完都立刻在主计算流上同步等待 D2H 完成，GPU 同样会产生停顿。

### 8.5.1 `GPUModelRunner` 的 `AsyncOutput`

Sampler 算出的 token ID、logprobs 等结果都在 GPU 显存里。`AsyncOutput` 使用平台无关的加速器流接口（`torch.Stream`、`torch.Event(blocking=True)`）：让独立的 `copy_stream` 先等待 `main_stream` 完成本步前向与采样，再把 `sampled_token_ids`、logprobs、`num_nans`、`num_sampled_tokens`、投机统计（`num_drafted_tokens_per_req` / `num_verified_tokens_per_req`）与 sampling mask 等以 `non_blocking=True` 拷贝到 CPU，并在 `copy_stream` 上记录一个 blocking event。辅助输出则通过 `pending_aux_output.enqueue_cpu_copy()` 排队。

CPU 真正消费结果时调用 `AsyncOutput.get_output()`：先 `copy_event.synchronize()`（并在 `finally` 中调用 `take_kv_transfer_results` 汇总本步已完成的 KV 传输结果），再把 NumPy 数组转成输出对象，最后处理辅助输出（`process_output()` 与 `take_dropped_objects()`）。若主计算流后面还有额外收尾工作，也可以通过 `wait_for_stream(main_stream)` 延后就绪事件。

[源码] `vllm/v1/worker/gpu/async_utils.py` - `AsyncOutput.__init__`、`AsyncOutput.wait_for_stream`、`AsyncOutput.get_output`、`async_copy_to_np`

```mermaid
sequenceDiagram
    participant M as Main stream
    participant C as Copy stream
    participant CPU as CPU consumer
    M->>M: forward + sample
    C->>M: wait_stream(main)
    C->>C: non-blocking D2H copies
    C->>C: record blocking copy_event
    CPU->>C: get_output() -> copy_event.synchronize()
    C-->>CPU: NumPy / ModelRunnerOutput 就绪
```

> **读图方法：** 重点看三条时间线的职责分离：Main stream 算完后立刻可以去跑下一步，D2H 拷贝交给 Copy stream，CPU 直到真正读结果时才等 `copy_event`。

`AsyncOutput` 必须持有源 GPU tensor 的引用直到拷贝完成：因为拷贝发生在另一个 stream 上，如果源 tensor 提前被 Python 回收，PyTorch caching allocator 可能把同一块显存复用给下一步，造成静默读脏。

### 8.5.2 `non_blocking=True` 不是自动异步

代码里写了 `.to("cpu", non_blocking=True)` 并不自动意味着零阻塞。真正实现 D2H 重叠需要同时过两关：硬件与内存条件决定“快不快”（需要 pinned memory 等可异步传输的 host buffer，否则会退化为同步或收益很小），而正确的 stream 等待关系（`wait_stream`）、覆盖拷贝全程的源 tensor 生命周期以及消费端等待 `copy_event` 决定“对不对”（缺一不可，否则会产生数据竞争或读到被复用的显存）。

### 8.5.3 staged write 与 async scheduling 的关系

`GPUModelRunner` 在 CPU/GPU 之间维护持久状态表，使用 `StagedWriteTensor` 先把来自 `SchedulerOutput` 的多处零散增量变更暂存在缓冲区里，再在 forward 前的安全边界通过 `apply_staged_writes()` 一次性提交。它是降低零碎拷贝开销、避免写后读竞争的基础设施，与 `AsyncScheduler` 相互配合但职责不同。

[源码] `vllm/v1/worker/gpu/buffer_utils.py` - `StagedWriteTensor`、`UvaBuffer`、`UvaBufferPool`

[源码] `vllm/v1/worker/gpu/states.py` - `RequestState.apply_staged_writes`

## 8.6 `torch.compile` 到底编译什么

现在进入第二条优化轴：`torch.compile`。这一节先讲清楚从 Python `model.forward` 到编译产物要经过哪几站，再区分 vLLM 的四种 `CompilationMode`，最后说明为什么实际生效的配置不是写死在单个默认值里，而是由 `optimization_level` 推导出来的。

### 8.6.1 从 Python `forward` 到 compiled callable

把 `torch.compile` 放在 vLLM 中看，主干流水线是这样五步：

```mermaid
flowchart TD
    P["Python model.forward"] --> D["TorchDynamo 抓图"]
    D --> FX["FX 计算图"]
    FX --> VB["VllmBackend"]
    VB --> Pass["自定义 fusion passes / 切图"]
    Pass --> I["Inductor 或配置的后端"]
    I --> K["compiled callable"]
```

> **读图方法：** 从上往下记住每层的分工：Dynamo 从 Python 提取出 FX 图，`VllmBackend` 负责融合与切图，Inductor 把切好的子图编成高效代码。真实路径还包含 fake tensor（仅携带 shape/dtype 元数据而不分配显存的假张量）、AOTAutograd（提前将前向/反向追踪成静态 FX 图的 PyTorch 组件）、编译缓存与动态 shape。

### 8.6.2 四种 `CompilationMode`

vLLM 用独立枚举 `CompilationMode` 控制编译层（与后面的 `CUDAGraphMode` 相互独立）：

| 模式 | 枚举值 | 含义 |
|---|---:|---|
| `NONE` | 0 | 不应用 `torch.compile`，模型直接 eager 执行（是否用 CUDA Graph 由另行配置决定） |
| `STOCK_TORCH_COMPILE` | 1 | 走标准 PyTorch `torch.compile` 流程（不经过 vLLM 自定义切图与缓存，且会关闭 CUDA Graph，见 8.15.3） |
| `DYNAMO_TRACE_ONCE` | 2 | 只做一次 Dynamo trace 并跳过 guard，避免反复重编，要求模型控制流适配动态 shape |
| `VLLM_COMPILE` | 3 | vLLM 自定义 Inductor 后端，支持缓存、piecewise 切图、shape 特化和自定义融合 passes |

[源码] `vllm/config/compilation.py` - `CompilationMode`、`CompilationConfig.mode`

### 8.6.3 默认配置由 `optimization_level` 填充

`CompilationConfig.mode` 和 `cudagraph_mode` 初始可以为 `None`，由 `VllmConfig.__post_init__` 根据 `optimization_level`（默认 `O2`）填入默认值：`O0` 关闭编译与图捕获（`NONE` + `NONE`，常用于调试）；`O1` 开启 `VLLM_COMPILE` + `PIECEWISE` 与基础融合 passes；`O2`（默认）与 `O3` 均开启 `VLLM_COMPILE` + `FULL_AND_PIECEWISE` 与更完整的融合 passes。`optimization_level` 只填补留空字段，不覆盖用户显式指定的参数，因此实验记录必须给出最终解析后的 `CompilationConfig`。

[源码] `vllm/config/vllm.py` - `OptimizationLevel`、`OPTIMIZATION_LEVEL_TO_CONFIG`、`VllmConfig.__post_init__`

## 8.7 `@support_torch_compile` 与一次 trace

为什么 vLLM 里的模型类大多在类定义上面挂一个 `@support_torch_compile`？这一节看这个装饰器怎样改写模型调用、为什么要跳过 PyTorch 默认的 guard 检查，以及动态维度（dynamic shape）能覆盖什么、不能覆盖什么。

### 8.7.1 装饰器怎样改变模型类

`@support_torch_compile` 会把 `TorchCompileWithNoGuardsWrapper` 混入模型类的基类，并包装其 `__init__` 和 `__call__`。当 `mode` 为 `NONE` 或 `STOCK_TORCH_COMPILE`（或该模型被显式排除）时，装饰器把实例的 `do_not_compile` 置为真，跳过内部包装路径——其中 `STOCK_TORCH_COMPILE` 改由 `GPUModelRunner` 在权重加载完成后统一调用 `compile_model_with_stock_torch()` 处理。

装饰器还提供 `use_aot_compile` 参数（默认 `True`）：当某个模型类设为 `False` 时，会关闭该类的模型级 AOT（Ahead-of-Time，提前编译）缓存路径（与环境变量 `VLLM_USE_AOT_COMPILE` 取逻辑与），回退到底层 PyTorch 图缓存，但不会改变 piecewise 切图本身。另外，模型卸载或清理时可通过 `remove_bytecode_hooks(model)` 移除注册在 Dynamo 上的全局 bytecode hook，避免这些 hook 一直持有模型与权重引用导致无法回收。

[源码] `vllm/compilation/decorators.py` - `support_torch_compile`、`_support_torch_compile`

[源码] `vllm/compilation/wrapper.py` - `TorchCompileWithNoGuardsWrapper`、`compile_model_with_stock_torch`、`remove_bytecode_hooks`

```mermaid
classDiagram
    class ModelClass {
      +forward()
    }
    class TorchCompileWithNoGuardsWrapper {
      +_compiled_callable
      +__call__()
      +cleanup()
    }
    ModelClass --|> TorchCompileWithNoGuardsWrapper : 装饰器注入基类
```

> **读图方法：** 类图表示继承注入关系：经过 `@support_torch_compile` 装饰后，调用模型会先进入 `TorchCompileWithNoGuardsWrapper.__call__`，由它决定执行编译后的图还是直接调用原 `forward`。

### 8.7.2 为什么强调 trace once 与 guard

标准 TorchDynamo 会为输入 shape、类型和 Python 变量生成大量 guard；每次调用先逐条检查 guard，一旦不匹配就会触发重新 trace/compile。在推理热路径里，每次 forward 都检查或意外重编代价很高。因此在非 `STOCK_TORCH_COMPILE` 模式下，`TorchCompileWithNoGuardsWrapper` 默认通过 `torch.compiler.skip_all_guards_unsafe` 跳过 guard：首次调用标记动态维度并编译一次，后续直接复用。

```mermaid
flowchart TD
    F["首次调用"] --> T["标记 dynamic dims"]
    T --> D["Dynamo trace"]
    D --> C["compile 生成 callable"]
    C --> R["直接复用 compiled callable"]
    N["后续调用"] --> G{"是否保留 guard?"}
    G -- 跳过 guard --> R
    G -- 保留且失败 --> X["触发重编或报错"]
```

> **读图方法：** 上半段是启动期的“只编一次”，下半段是运行期的复用逻辑。跳过 guard 换来极低的调度开销，但前提是模型 `forward` 不能包含依赖具体 batch 数值的 Python 分支，否则第一次 trace 选中的路径会被错误地复用到其他输入。

### 8.7.3 dynamic shape 不等于任意 shape

`DynamicShapesConfig` 支持 `backed`、`unbacked`、`backed_size_oblivious` 等动态维度策略，让同一份编译图能覆盖一整个连续区间的 token 数。但**动态维度并不意味着“什么尺寸都走同一条路”**：编译层的 compile range 管“编译代码能覆盖多大区间”，CUDA Graph 层的 capture size 只认离散的 padded 尺寸，两套形状规则同时起作用，彼此互补而不能混为一谈。

## 8.8 vLLM compile：切图、compile ranges 与 cache

直接把整个 Transformer（包括 PagedAttention 和 KV Cache 原地更新）丢给 Inductor 编译，往往会撞上动态 metadata 和不可捕获操作。vLLM 的 `VllmBackend` 用“按边界切图 + 按范围预编译 + 源码感知缓存”三板斧解决这个问题。

### 8.8.1 为什么需要 splitting ops

Attention、KV Cache 写入、Mamba/线性注意力等算子往往依赖动态运行时 metadata 或修改外部状态，难以作为一个整体直接纳入静态图或统一融合。`CompilationConfig._attention_ops` 列出了这些边界算子，由 `set_splitting_ops_for_v1()` 填入 `splitting_ops`；`split_graph()` 据此把完整 FX 图按原节点顺序切成若干段（避免带原地修改的算子被重排）：边界算子留在独立子图，前后纯计算部分（norm、linear、MLP、residual）各自成为可编译、可做 piecewise CUDA Graph 的安全子图。

```mermaid
flowchart LR
    G0["embedding / norm / linear"] --> A0["attention 切分点"]
    A0 --> G1["MLP / residual"]
    G1 --> A1["attention 切分点"]
    A1 --> G2["后续子图"]
```

> **读图方法：** 从左到右看一条 Transformer 前向如何被切开：attention 像“断点”一样留在中间，被它隔开的普通计算段各自编译和优化。

[源码] `vllm/config/compilation.py` - `CompilationConfig._attention_ops`、`CompilationConfig.set_splitting_ops_for_v1`

[源码] `vllm/compilation/backends.py` - `split_graph`、`PiecewiseCompileInterpreter`、`VllmBackend`

### 8.8.2 piecewise compilation 与 Inductor graph partition

切图有两种时机：默认的 Dynamo/FX 层切图先用 `split_graph()` 拆子图，再把安全子图交给 `PiecewiseBackend` 编译；如果开启 `use_inductor_graph_partition`，则先让 passes 和融合看到整张图，推迟到 Inductor 代码生成阶段再把标记为 cudagraph-unsafe 的算子切出 graph 之外。

```mermaid
flowchart TB
    FX["完整 FX 图"] --> A{"use_inductor_graph_partition?"}
    A -- 否 --> D["Dynamo/FX 层先切图"]
    D --> I1["逐个编译安全子图"]
    A -- 是 --> I2["整图先跑 passes / 融合"]
    I2 --> P["Inductor 代码生成期再分区"]
```

> **读图方法：** 比较左右两条路径的先后顺序：左边“先切再融”，右边“先融再切”，后者能让跨边界的融合（例如 RoPE（旋转位置编码）+ KV 更新融合）看到更多上下文。

### 8.8.3 compile size 与 capture size 不是一回事

很多初学者会把下面两组配置搞混：

- **编译层**：`compile_sizes` 针对少数热点尺寸生成特化内核；`compile_ranges_endpoints` 把 token 数切成若干动态范围（例如由 `VllmConfig._set_compile_ranges` 按 `max_num_batched_tokens` 和融合阈值算出）。
- **CUDA Graph 层**：`prefill_cudagraph_capture_token_sizes`（非均匀 decode 批，按 token 数）和 `decode_cudagraph_capture_request_sizes`（均匀 decode 批，按请求数）决定实际录制哪些 graph；解析后的 `cudagraph_capture_sizes` 汇总保存所有已捕获 graph 的 token 数（细节见 8.14.7）。

[源码] `vllm/config/compilation.py` - `CompilationConfig.compile_sizes`、`CompilationConfig.compile_ranges_endpoints`、`CompilationConfig.cudagraph_capture_sizes`

```mermaid
flowchart LR
    Runtime["运行时 13 个 token"] --> CR["命中编译区间 9..16"]
    Runtime --> Pad["CUDA Graph padding 到 16"]
    CR --> Kernel["选定 compiled runnable"]
    Pad --> Replay["选定 captured graph"]
```

> **读图方法：** 同一个 13-token 批在两条线上的映射不同：编译层看它落在哪个 range，CUDA Graph 层看它需要 pad 到哪个已捕获尺寸。

把 `compile_sizes` 选在已捕获尺寸集合内是常见调优习惯，但 `CudaGraphManager` 不会在启动期对此做强制报错。

### 8.8.4 `PiecewiseBackend` 在启动期编译全部范围

每个可编译子图都会包装成一个 `PiecewiseBackend` 实例，为普通动态区间和显式 `compile_sizes` 构造 `RangeEntry`。存在 FX 图时在启动期调用 `compile_all_ranges()` 一次编完，命中缓存时则调用 `load_all_ranges()` 直接加载。运行时 `_find_range_for_shape()` 优先匹配精确特化尺寸，未命中再匹配包含该形状的区间，避免真实用户请求到达时突然撞上漫长编译。

[源码] `vllm/compilation/piecewise_backend.py` - `PiecewiseBackend`、`compile_all_ranges`、`load_all_ranges`、`_find_range_for_shape`

```mermaid
flowchart TD
    P["PiecewiseBackend 初始化"] --> E["构造 RangeEntry 集合"]
    E --> C["启动期 compile_all_ranges / load_all_ranges"]
    C --> R["运行时 shape 到达"]
    R --> S["优先精确匹配 compile_sizes"]
    S --> F["否则匹配所属动态区间"]
    F --> Call["调用已编译 runnable"]
```

> **读图方法：** 上半段在服务启动前完成，下半段在每次 forward 热路径中只做轻量查表。

### 8.8.5 编译缓存为什么必须包含源码因素

编译缓存复用之前的磁盘产物来大幅缩短重启时间，但只要影响计算图的配置、环境变量或被 trace 的源码文件变了，旧缓存就必须失效。`CompilationConfig.compile_factors()` 列出所有会影响图结构的字段（忽略 debug 路径、已废弃的 `cudagraph_copy_inputs` 等无关项），经 `get_compile_factors` 与 `hash_factors` 计算摘要；装饰器同时收集 Dynamo 追踪到的 `traced_files` 一起参与缓存键计算。

[源码] `vllm/config/compilation.py` - `CompilationConfig.compile_factors`；`vllm/config/utils.py` - `get_compile_factors`、`hash_factors`

[源码] `vllm/compilation/caching.py` - `aot_compile_hash_factors`；`vllm/compilation/decorators.py` - `_support_torch_compile`（`traced_files`）

只要影响图结构的配置、被 trace 的源码文件、编译相关环境变量或模型 forward 标识四者之一发生变化，缓存键就会切到新目录。设置 `VLLM_DISABLE_COMPILE_CACHE=1` 可以关闭缓存读写；如果模型声明了 `use_aot_compile=False`（见 8.7.1），则不走 vLLM 自身的 AOT 缓存目录，只依赖底层 PyTorch 图缓存。因此测冷启动时间时必须明确区分 cold cache 与 warm cache。

## 8.9 CUDA Graph：复用的是 launch 序列

进入第三条优化轴：CUDA Graph。**生活化类比——预先编排的操作清单：** 可以把 CUDA Graph 想象成一张提前排好的操作清单：CPU 不必每轮逐条向 GPU 下达“先做矩阵乘、再做归一化、再做激活……”，而是直接启动已经编排好依赖关系的可执行图。要注意，它录制的是**操作序列和内存地址关系**，不是缓存上一轮的计算答案——每轮真实输入内容仍要写进固定缓冲区，GPU 每次也仍要重新计算。

当 kernel 很短、CPU 提交跟不上 GPU 消化速度时，整包重放能缩小 GPU 空隙（但 eager 提交本身也能与 GPU 执行重叠，是否真的卡在 launch 上需看本机 trace；[NVIDIA 官方博客](https://developer.nvidia.com/blog/cuda-graphs/) 对比了逐次同步、重叠提交与 graph replay，但其中数字只适用于文中的测试条件）。这个类比的边界是：**只有被捕获且运行时条件匹配的区域才能重放**——批形状、输入地址、attention backend 或功能组合变化时，vLLM 会切换 descriptor 或回退 eager；图外的输入准备与采样也不在整图重放之内，因此不能把整个 step 笼统说成“只有一次启动”。下面依次说明它省了什么、为什么必须先 warmup 再 capture、以及地址和 workspace 稳定性契约。

[源码] `vllm/v1/worker/gpu/cudagraph_utils.py` - `CudaGraphManager.dispatch`；`vllm/compilation/cuda_graph.py` - `CUDAGraphWrapper.__call__`

### 8.9.1 eager launch 的重复成本

在 eager 模式下，每一轮 forward 都要由 CPU 逐个向 GPU 发射几十到上千个 kernel：

```mermaid
sequenceDiagram
    participant CPU
    participant GPU
    CPU->>GPU: launch kernel 1
    CPU->>GPU: launch kernel 2
    CPU->>GPU: launch kernel 3
    CPU->>GPU: launch kernel ...
    CPU->>GPU: launch kernel N
```

> **读图方法：** 箭头数量代表 CPU 侧的逐次发射工作。单看每个 kernel 发射只需几微秒，但乘以模型层数与算子数后，在短小 decode 步里就会变得非常可观。

使用 CUDA Graph 后，整段已录制好的计算图只需要 CPU 发一次 `graph.replay()`：

```mermaid
sequenceDiagram
    participant CPU
    participant GPU
    CPU->>GPU: graph.replay()
    GPU->>GPU: 按录制拓扑依次执行 kernel 1 -> 2 -> ... -> N
```

> **读图方法：** 对比上一张图：CPU 到 GPU 的通信变成一次提交，后续依赖完全在 GPU 侧推进。注意每个 kernel 内部的计算量（FLOPs）并没有变少。

### 8.9.2 capture、warmup、replay

一条 CUDA Graph 从建立到使用要经历清晰的状态流转：

```mermaid
stateDiagram-v2
    [*] --> Warmup
    Warmup --> Capture
    Capture --> Stored
    Stored --> Replay
    Replay --> Replay
    Stored --> Fallback: descriptor 未命中
```

> **读图方法：** 重点看第一步不是直接 `Capture` 而是 `Warmup`。如果直接把第一次运行录进图，懒初始化、编译、autotune 或临时分配都会把不可捕获的操作带进图里导致失败。

### 8.9.3 为什么地址必须稳定

被捕获的每个 kernel 参数里写死了输入输出 tensor 的显存指针（`data_ptr()`）。如果下一次 replay 新建了一个相同 shape 的 tensor，它的指针地址变了，graph 依然会去读旧地址上的数据。

```mermaid
flowchart LR
    C["capture 时"] --> P["记录输入指针 = 0xAAA"]
    R1["replay 复用同一持久 buffer"] --> P2["指针仍是 0xAAA"]
    R2["新建同 shape tensor"] --> P3["指针变成 0xBBB"]
    P2 --> OK["契约成立"]
    P3 --> Bad["违反 captured pointer 契约"]
```

> **读图方法：** 同 shape 不等于同地址。图能正确重放的前提是“每次把新数据写进旧地址”。

因此 `GPUModelRunner` 不会每步临时分配输入张量，而是启动时预分配持久输入缓冲区（`InputBuffers`），每步把本轮真实输入写到缓冲区前缀、剩余位置填 padding 凑满捕获尺寸，再在同一稳定地址上执行 `replay()`。也正因如此，旧配置项 `CompilationConfig.cudagraph_copy_inputs` 已经废弃且不再产生效果。核心套路一句话就能记住：**数据每步都在变，但容器（显存地址）不变**。

### 8.9.4 固定地址还不够

除了输入指针稳定，CUDA Graph 还要求 kernel 拓扑与控制流固定、shape 命中已捕获 descriptor、stream/event 依赖闭合、attention backend 与通信算子支持捕获，以及临时 workspace 在 capture 之后**不能再被 resize 或释放**。为此，`GPUModelRunner.capture_model` 在正式 capture 完成后会调用 `lock_workspace()` 锁住工作区，防止运行期重分配让图内指针悬空。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.capture_model`

## 8.10 配置模式与运行时模式

读日志和配参数时最容易踩的坑，是把“全局配置模式”和“某一步的运行时模式”当成一回事。这一节把 `CUDAGraphMode` 的 5 个配置值与 3 个合法运行时值彻底分清。

### 8.10.1 `CUDAGraphMode` 的五个配置值

下表列出 `CUDAGraphMode` 的五个枚举值，分别说明它们对均匀 decode 批和混合/prefill 批采用什么策略：

| 配置值 | 均匀 decode 路径（`decode_mode()`） | 混合 / prefill 路径（`mixed_mode()`） |
|---|---|---|
| `NONE` | `NONE` | `NONE` |
| `PIECEWISE` | `PIECEWISE` | `PIECEWISE` |
| `FULL` | `FULL` | `FULL` |
| `FULL_DECODE_ONLY` | `FULL` | `NONE` |
| `FULL_AND_PIECEWISE` | `FULL` | `PIECEWISE` |

[源码] `vllm/config/compilation.py` - `CUDAGraphMode`

### 8.10.2 只有三个合法运行时值

`FULL_DECODE_ONLY` 和 `FULL_AND_PIECEWISE` 都是由两个具体模式组成的策略组合（`separate_routine()` 为真），绝不会直接作为 `ForwardContext.cudagraph_runtime_mode` 运行。合法的运行时模式只有 `NONE`、`PIECEWISE`、`FULL` 三种，`ForwardContext.__post_init__()` 会对此做显式断言。看到启动日志写着 `cudagraph_mode=FULL_AND_PIECEWISE`，不代表每一步都以这个名字运行；某一步具体走了 `FULL`、`PIECEWISE` 还是回退到了 `NONE`，要看该步的运行时 dispatch 结果。

[源码] `vllm/forward_context.py` - `ForwardContext`、`set_forward_context`

### 8.10.3 四种执行层级

把编译和 CUDA Graph 两条轴组合起来，每一步前向实际落在下面四种层级之一（从上到下静态化程度逐步提高）：

| 执行层级 | 实际行为 |
|---|---|
| `compile NONE` + `CG NONE` | 纯 eager：不编译也不做 graph replay |
| `compiled` + `CG NONE` | 运行已编译内核，但仍逐次提交 kernel |
| `PIECEWISE` | 安全子图做 graph replay，attention 等切分点走 eager |
| `FULL` | 整段前向（含 attention）整包 replay |

注意“只编译不开图”和“不开 `torch.compile` 但开 FULL 图（或 breakable piecewise 图）”都是合法组合。默认的 piecewise 路径依赖 `VLLM_COMPILE` 切出的编译子图，部分模型架构（如 `default_breakable_cudagraph_architectures()` 覆盖的架构）也支持不经过 `torch.compile` 的 breakable CUDA Graph 路径（见 8.14.6）。

## 8.11 Padding、优先级与批描述直觉

在深入 `CUDAGraphWrapper` 和 `CudaGraphManager` 源码之前，先建立三个贯穿后面所有章节的基础直觉：**为什么按桶 padding、FULL 与 PIECEWISE 谁优先、以及 `ForwardContext` 如何传递批信息**。

假设系统为 token 键的图捕获了 `[1, 2, 4, 8]` 四个尺寸。运行时来了一个批，就会按“不小于实际 token 数的最小已捕获尺寸”向上对齐；超过最大捕获尺寸 8 就无法重放，直接回退 `NONE`（eager）：

```mermaid
flowchart LR
    T1["1 token"] --> C1["命中 graph 1"]
    T2["2 tokens"] --> C2["命中 graph 2"]
    T3["3 tokens"] --> C4["pad 1 行 -> graph 4"]
    T5["5..8 tokens"] --> C8["pad 到 8 -> graph 8"]
    T9["9 tokens"] --> None["超过上限 -> 回退 NONE"]
```

> **读图方法：** 从左到右看实际 token 数如何落进固定尺寸桶里。捕获桶越密，padding 浪费越少，但启动 capture 时间和 graph 显存占用越高——后面 8.14.7 的网格设计正是在这两者之间找平衡。

除了 token 数对齐，还有两条贯穿 `CudaGraphManager` 的核心规则：

1. **优先级永远是 `FULL -> PIECEWISE -> NONE`**：同一个批若同时兼容 FULL 图和 PIECEWISE 图，优先选 FULL（即使 PIECEWISE 的 padding 行数更少）；两者都不兼容才退回 `NONE`。
2. **FULL 约束请求数，PIECEWISE 不约束请求数**：捕获一张 `num_tokens` 的混合 FULL 图时，attention metadata 也要一并录进图里，因此必须定下最大请求槽位 `num_reqs = min(num_tokens, max_num_reqs)`（最坏情况每请求 1 个 token，同时不超过 `max_num_seqs`）；而 PIECEWISE 图在 attention 处断开，回放时对请求数没有限制，所以 `num_reqs = None`。

在 `ForwardContext` 层面，`BatchDescriptor`（`vllm/forward_context.py`，字段为 `num_tokens`、`num_reqs`、`uniform`、`num_active_loras`）承载当前步的批描述供内部 wrapper 查表。调用 `set_forward_context()` 时，只要传入了 `num_tokens` 而未显式传 `batch_descriptor`，就会自动补一个 `BatchDescriptor(num_tokens=num_tokens)`，用于在模型级 sequence parallelism 切分之前保留原始批大小。

[源码] `vllm/v1/worker/gpu/cudagraph_utils.py` - `CudaGraphManager._init_candidates`、`CudaGraphManager.dispatch`；`vllm/forward_context.py` - `BatchDescriptor`、`set_forward_context`

## 8.12 `CUDAGraphWrapper`：捕获与 replay 的通用契约

`CUDAGraphWrapper` 是包裹可调用子图（如 piecewise 子图）的通用外衣。理解它只要抓住三条契约：**信任上游决策、不管输入缓冲、支持内外嵌套**。

### 8.12.1 wrapper 信任上游给出的模式与 descriptor

`CUDAGraphWrapper.__call__` 自己不重新校验 shape 是否合法，而是直接从 `ForwardContext` 读取 `cudagraph_runtime_mode` 和 `batch_descriptor`：不在 `ForwardContext` 中、或 `runtime_mode` 为 `NONE` / 与自身模式不匹配时直接调用 `runnable`；模式匹配时，未录过则 capture 并缓存图与输出弱引用，已录过则直接 `graph.replay()`。

[源码] `vllm/compilation/cuda_graph.py` - `CUDAGraphWrapper.__call__`

```mermaid
flowchart TD
    Call["调用 wrapper"] --> FC{"存在 ForwardContext?"}
    FC -- 否 --> Direct["直接调用 runnable"]
    FC -- 是 --> Match{"runtime_mode == wrapper.runtime_mode?"}
    Match -- 否 --> Direct
    Match -- 是 --> Key{"batch_descriptor 已捕获?"}
    Key -- 否 --> Cap["capture 并登记 entry"]
    Key -- 是 --> Rep["graph.replay()"]
```

> **读图方法：** 从上到下看四条出口。最关键的直觉是：wrapper 本身“无脑执行”上游在 `ForwardContext` 里写好的决定。

### 8.12.2 wrapper 不拥有持久输入 buffer

`CUDAGraphWrapper` 的 docstring 明确声明：它不分配持久输入缓冲区，也不会自动把输入张量拷贝进去。三者分工很明确：`GPUModelRunner` 维护持久 `InputBuffers` 保证输入地址稳定；`CudaGraphManager` 选出合法 descriptor；`CUDAGraphWrapper` 只按指令执行 capture 或 replay（开启 `DEBUG` 日志时会核对每次 replay 的输入 `data_ptr()`，辅助排查地址漂移）。不要把它理解成“包上就能自动静态化任意 Python 函数”的黑盒。

### 8.12.3 nested wrappers 如何共存

当外层是 FULL 捕获、内层编译子图又带有 PIECEWISE wrapper 时，两层靠 `runtime_mode` 匹配互不干扰：

```mermaid
flowchart TB
    Full["外层 FULL 执行/捕获"] --> Model["compiled model"]
    Model --> PW1["内层 PIECEWISE wrapper 1"]
    Model --> Attn["attention 切分点"]
    Model --> PW2["内层 PIECEWISE wrapper 2"]
    RF["runtime = FULL"] --> Full
    RP["runtime = PIECEWISE"] --> PW1
    RP --> PW2
```

> **读图方法：** 看底部两个运行时模式箭头。跑 FULL 时内层 PIECEWISE wrapper 看到模式不匹配就会透明直通，由外层把整次前向录进一张大图；跑 PIECEWISE 时外层不捕获，内层各 PIECEWISE wrapper 各自录放安全子图。

## 8.13 capture 顺序与显存

启动阶段往往要捕获几十上百张不同大小的图。这一节说明为什么要规定捕获顺序、为什么每张图都先跑 warmup，以及为什么图数量会迅速放大显存和启动时间。

### 8.13.1 为什么 PIECEWISE 先于 FULL、从大到小

`CudaGraphManager.capture` 严格按照 **先 `PIECEWISE`、再 `FULL`** 的顺序捕获，且同一模式内按 `num_tokens` **从大到小**排列（`_capture_descs` 降序排序）。原因很实在：所有图共享同一个 CUDA graph memory pool，先把较宽的 PIECEWISE 图录完、在 pool 里撑开足够大的临时激活缓冲区，随后不宽于它的 FULL 图就能直接复用 pool 里已分配好的显存块，避免反复扩容和碎片化。

[源码] `vllm/v1/worker/gpu/cudagraph_utils.py` - `CudaGraphManager._init_candidates`、`CudaGraphManager.capture`

```mermaid
flowchart LR
    PBig["PIECEWISE 最大尺寸"] --> PSmall["PIECEWISE 较小尺寸"]
    PSmall --> FBig["FULL 最大尺寸"]
    FBig --> FSmall["FULL 较小尺寸"]
    PBig --> Pool["先撑开可复用的 graph pool 缓冲区"]
```

> **读图方法：** 从左到右是启动期 capture 的真实顺序；底部箭头表示最大尺寸最先在共享 pool 里占位，后面的小图顺势复用。

### 8.13.2 每个 descriptor 都先 warmup

在 `CudaGraphManager.capture` 中，对每个 descriptor 的捕获固定走下面几步：

1. 调用工厂 `forward_fn = create_forward_fn(desc)` 在图外准备 dummy 输入与 attention metadata。
2. 调用 `_warmup_for_capture(forward_fn)`，以 `CUDAGraphMode.NONE` 跑一次 eager warmup。
3. 若是编译型 PIECEWISE（`desc.cg_mode == PIECEWISE` 且未开 breakable CUDA Graph），直接调用 `forward_fn(CUDAGraphMode.PIECEWISE)`，让内部各 `CUDAGraphWrapper` 完成分段捕获。
4. 否则（FULL 或 breakable PIECEWISE），再次调用 `create_forward_fn(desc)` 生成干净的 attention 状态（避免 warmup 阶段对 metadata 的懒修改污染捕获）；breakable PIECEWISE 直接跑 `forward_fn(CUDAGraphMode.PIECEWISE)`，而 FULL 则在 `torch.cuda.graph(graph, pool, stream=...)` 上下文中以 **`forward_fn(CUDAGraphMode.FULL)`** 完成整图捕获，并将 `graph` 存入 `self.graphs[desc]`。

[源码] `vllm/v1/worker/gpu/cudagraph_utils.py` - `CudaGraphManager._warmup_for_capture`、`CudaGraphManager.capture`

```mermaid
sequenceDiagram
    participant M as CudaGraphManager
    participant F as create_forward_fn
    participant Run as forward_fn
    M->>F: create_forward_fn(desc)
    F-->>M: forward_fn
    M->>Run: _warmup_for_capture -> forward_fn(NONE)
    alt 编译型 PIECEWISE
        M->>Run: forward_fn(PIECEWISE)
    else breakable PIECEWISE 或 FULL
        M->>F: create_forward_fn(desc) 重新准备干净 metadata
        F-->>M: fresh forward_fn
        alt breakable PIECEWISE
            M->>Run: forward_fn(PIECEWISE)
        else FULL
            M->>Run: torch.cuda.graph 内执行 forward_fn(FULL)
        end
    end
```

> **读图方法：** 先看上半段所有模式共用的 warmup，再沿下方的 `alt` 分清三条捕获分支：编译型 PIECEWISE 直接在原 `forward_fn` 上录分段图；breakable PIECEWISE 与 FULL 先重造一份干净的 attention metadata，FULL 最终在 `torch.cuda.graph` 中以 `CUDAGraphMode.FULL` 录制。

### 8.13.3 capture size 数量为什么会消耗显存

需要捕获的 descriptor 总数是多个维度的乘积：prefill token 网格与 decode 请求数网格、LoRA 情形数、decode query 长度数、DBO 微批孪生，以及 `FULL` 与 `PIECEWISE` 两类模式。乘积越大，启动期 capture 时间越长，驱动元数据、graph pool 和持久输出缓冲区占用的显存也越多。因此“多捕尺寸就能更快”并不成立，合理做法是让网格贴合真实业务 batch 分布，而非追求零 padding。

## 8.14 `CudaGraphManager`：descriptor、查表与双套网格

这一节是整个 CUDA Graph 机制的核心实现。我们按“数据结构 -> 兼容规则 -> 热路径两张查找表 -> 运行时三条执行分支 -> 输出持久化 -> piecewise 两种来源 -> prefill/decode 双套网格”七个小节拆解 `vllm/v1/worker/gpu/cudagraph_utils.py`。第一遍先抓每小节的图和结论，第二遍再核对公式与算例。

### 8.14.1 `BatchExecutionDescriptor` 的七个字段与 padding

`GPUModelRunner` 用 `BatchExecutionDescriptor` 统一描述“一张已捕获的图”和“运行时选出的执行方案”，它有七个字段（可为 `None` 的三个字段在兼容性判断里代表“图在这一维度上不挑剔”）：

| 字段 | 含义 | 可否为 `None` |
|---|---|---|
| `cg_mode` | 运行时模式：`FULL`、`PIECEWISE` 或 `NONE` | 否 |
| `num_tokens` | 图的捕获 token 数（padding 后），或实际批的 token 数 | 否 |
| `num_reqs` | 请求槽位数；`None` 表示不需要 request padding（PIECEWISE 图） | 是 |
| `uniform_token_count` | 均匀 decode 中每请求的 query token 数；`None` 表示不约束 | 是 |
| `max_query_len` | 每请求 query 长度上界，仅 varlen decode 图（自适应验证）设置 | 是 |
| `num_active_loras` | 对应的活跃 LoRA 情形（0 表示无 LoRA） | 否 |
| `num_ubatches` | 双批次重叠（DBO）切成的微批数；1 表示不切分 | 否 |

[源码] `vllm/v1/worker/gpu/cudagraph_utils.py` - `BatchExecutionDescriptor`、`make_cudagraph_stats`

本节公式同时涉及“这一批”和“命中的那张图”，先约定对应记号：

| 代码字段 | 运行时批（`dispatch` 输入） | 图（descriptor 字段） |
|---|---|---|
| `num_tokens` | $T$（token） | $N_{\mathrm{graph}}$（token，padding 后） |
| `num_reqs` | $R$（请求） | $R_{\mathrm{graph}}$（请求） |
| `uniform_token_count` | $N_{\mathrm{uni}}$（token/请求），空值写 $\varnothing$ | `desc.uniform_token_count` |
| `num_ubatches` | $n_{\mathrm{ub}}$（个） | `desc.num_ubatches` |

沿用全书约定，$T=\sum_r N_{q,r}$（$N_{q,r}$ 是请求 $r$ 本步的 query token 数）。命中一张图后多补的空行数就是 padding：

$$
N_{\mathrm{pad}}=N_{\mathrm{graph}}-T
$$

**白话：** 图的尺寸是固定的，批比图小就要补空行；补出来的 $N_{\mathrm{pad}}$ 行也会被计算，越大越浪费。

**其中：** $T$ 是实际批 token 数，$N_{\mathrm{graph}}$ 是选中 descriptor 的 `num_tokens`，单位均为 token；未命中任何图（`NONE`）时不补行，$N_{\mathrm{pad}}=0$。

**怎么算出来：** 一次相减。例如批有 $T=5$ 个 token，命中 $N_{\mathrm{graph}}=8$ 的图，则 $N_{\mathrm{pad}}=8-5=3$，多算的空行占图宽度的 $3/8=37.5\%$。单位检查：token 减 token 仍是 token。

**核对：** `make_cudagraph_stats` 将 `num_paddings` 记为 `batch_desc.num_tokens - num_tokens`。`GPUModelRunner.execute_model` 在**非 dummy** step 都会生成这份统计，并不等待 `observability_config.cudagraph_metrics`。该开关只控制每个日志间隔是否打印 CUDA Graph 覆盖摘要；只要 stats logging 开启，Prometheus 仍会导出 `vllm:cudagraph_step_tokens` 与 `vllm:cudagraph_padding_tokens`。

### 8.14.2 compatibility 不是简单相等

一张已捕获的图可以服务比它小的批，但必须**同时满足六项条件**（`_is_compatible`），缺一不可：

$$
\begin{aligned}
\mathrm{compat}\;=\;&\bigl(\mathtt{desc.uniform\_token\_count}=\varnothing\ \lor\ \mathtt{desc.uniform\_token\_count}=N_{\mathrm{uni}}\bigr)\\
\land\;&\bigl(\mathtt{desc.max\_query\_len}=\varnothing\ \lor\ (\mathtt{max\_query\_len}\neq\varnothing\ \land\ \mathtt{desc.max\_query\_len}\ge\mathtt{max\_query\_len})\bigr)\\
\land\;&\bigl(R_{\mathrm{graph}}=\varnothing\ \lor\ R_{\mathrm{graph}}\ge R\bigr)\\
\land\;&N_{\mathrm{graph}}\ge T\\
\land\;&\mathtt{desc.num\_active\_loras}=\mathtt{num\_active\_loras}\\
\land\;&\mathtt{desc.num\_ubatches}=n_{\mathrm{ub}}
\end{aligned}
$$

**白话：** 依次检查六件事：均匀 decode 形状对不对、单请求 query 长度超没超、请求槽位够不够、token 总行数够不够、LoRA 情形是否一致、DBO 微批数是否一致。图一侧的空值 $\varnothing$ 表示“不限制”。

**其中：** $\varnothing$ 表示 `None`；$\mathtt{max\_query\_len}$ 是运行时批的最大单请求 query 长度（Runner 对含真正 prefill 的批故意传 $\varnothing$，防止短 prefill 块误入 varlen decode 图）。注意前两行的不对称性：图一侧为空代表“宽容”，批一侧为空却会被有约束的图**拒绝**。

**怎么算出来：** 逐项对应 `_is_compatible` 中六个用 `and` 连接的布尔表达式。看几组教学例子：

| 候选图 | 运行时批 | 结果 | 原因 |
|---|---|---|---|
| FULL，$N_{\mathrm{graph}}=8$，$R_{\mathrm{graph}}=8$，`uniform_token_count=1` | $T=5$，$R=5$，$N_{\mathrm{uni}}=1$ | 命中 | 六项全满足，$N_{\mathrm{pad}}=3$ |
| 同上 | $T=5$，$R=2$（4-token prefill + 1 decode），$N_{\mathrm{uni}}=\varnothing$ | 拒绝 | 第 1 项：图要求均匀 1-token decode |
| FULL，$N_{\mathrm{graph}}=12$，$R_{\mathrm{graph}}=12$，`max_query_len=3` | $T=7$，$R=4$，`max_query_len=3` | 命中 | 第 2–4 项均满足 |
| 同上 | $T=7$，$R=4$，`max_query_len=4` | 拒绝 | 第 2 项：$3 \ge 4$ 不成立 |
| 同上 | $T=7$，$R=4$，`max_query_len` 为 $\varnothing$ | 拒绝 | 第 2 项：图有长度约束而批传空 |

单位检查：前四项分别在 token 与请求同量纲内比较；后两项是无单位计数。

**核对：** 逐项对应 `vllm/v1/worker/gpu/cudagraph_utils.py` - `_is_compatible`；Runner 将非 decode-eligible 批的 `max_query_len` 置空位于 `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.execute_model`。

```mermaid
flowchart TD
    C["候选 descriptor"] --> T{"num_tokens 足够?"}
    T -- 否 --> X["拒绝"]
    T -- 是 --> R{"num_reqs 足够或为 None?"}
    R -- 否 --> X
    R -- 是 --> Q{"uniform_token_count 兼容?"}
    Q -- 否 --> X
    Q -- 是 --> PREFILL{"max_query_len 兼容?\n(图有约束时拒批传 None)"}
    PREFILL -- 否 --> X
    PREFILL -- 是 --> L{"LoRA 情形与 num_ubatches 相同?"}
    L -- 否 --> X
    L -- 是 --> Hit["命中该图"]
```

> **读图方法：** 六项条件逐关放行才会命中；其中 `Q` 检查均匀 decode 约束，`PREFILL` 专门检查 `max_query_len`（并在图有约束、批传 `None` 时拒绝短 prefill 块误入 varlen decode 图）。

[源码] `vllm/v1/worker/gpu/cudagraph_utils.py` - `_is_compatible`

### 8.14.3 candidate table 把 dispatch 变成热路径查找

为了不在每次 forward 时遍历所有已捕获的图，`CudaGraphManager._init_candidates` 在初始化阶段就把候选预建成两张 $O(1)$ 查找表：

- **token 表** `_candidates`：键为 `(num_tokens, 生效 LoRA 情形)`，值为候选 descriptor 列表；
- **decode 表** `_decode_descs`：键为 `(uniform_token_count, 生效 LoRA 情形, num_ubatches)`，值为按请求数下标直接索引的 descriptor 列表。

活跃 LoRA 数量也会通过 `_build_lora_dispatch_map` 预先映射到最小可容纳的已捕获 LoRA 情形（超出最大情形则钳位到最大情形），让查表完全不含运行期二分查找。下面依次看：什么批算均匀 decode、两张表怎么建和查，以及 DBO 微批孪生怎么挂进去。

#### 哪些批算均匀 decode

Runner 在 `gather_batch_req_state` 里先算 $N_{\mathrm{uni}}$：

$$
N_{\mathrm{uni}}=
\begin{cases}
\max_r N_{q,r}, & \text{if } \mathtt{decode\_graph\_eligible}\ \text{and}\ R>0\ \text{and}\ T=R\cdot\max_r N_{q,r}\\
\varnothing, & \text{otherwise}
\end{cases}
$$

**白话：** 只有当批里所有请求这一步算的 query token 数完全一样长（例如都算 1 个，或开启 2-draft 投机解码时都算 3 个），且没有真正的 prefill 混在里面时，才叫均匀 decode。

**其中：** $N_{q,r}$ 是请求 $r$ 的 query 长度，$T=\sum_r N_{q,r}$，$R$ 是请求数；$\mathtt{decode\_graph\_eligible}$ 表示“不含 prefill，或批里每个 prefill 请求都只在已有上下文上推进 1 个新 token（`one_token_ext`，运行时等价于 decode，且未开 PCP（Prefill Context Parallelism，预填充上下文并行，见第 09 章））”。开启自适应验证时 $T$ 由 `adaptive_verification.get_num_tokens` 给出。

**怎么算出来：** 设最长 query 为 $m=\max_r N_{q,r}$。由于每个请求都不超过 $m$，总和 $T=R\cdot m$ 当且仅当每个请求都**恰好**等于 $m$（且 $R>0$）。例如 8 个 1-token 请求得 $N_{\mathrm{uni}}=1$；4 个 3-token 请求得 $N_{\mathrm{uni}}=3$；8 个请求里若有一个算 2 个、其余算 1 个，则 $T=9 \ne 8\times2$，得 $N_{\mathrm{uni}}=\varnothing$。单位检查：token/请求 $\times$ 请求 = token。

**核对：** 对应 `vllm/v1/worker/utils.py` - `is_uniform_query_len`、`get_uniform_decode_token_count`，以及 `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.gather_batch_req_state`。

#### token 表：每个 token 数只指向“刚好够大”的那一组

对 token 键的图（PIECEWISE、混合 FULL 或 varlen decode），同一模式与 LoRA 情形下按 `num_tokens` 升序分组，每个实际 token 数 $t$ 只指向“不小于 $t$ 的最小已捕获组”：

$$
N_{\mathrm{pick}}(t)=\min\{\,N_{\mathrm{graph}}\in\mathcal S_{\mathrm{mode}}\ :\ N_{\mathrm{graph}}\ge t\,\}
$$

**白话：** 有 $t$ 个 token 就向上凑到最近那张图，使 padding 尽量小；超出最大图宽度的 $t$ 在表里无键。

**其中：** $\mathcal S_{\mathrm{mode}}$ 是该模式与 LoRA 情形下已生成的 token 键图的 `num_tokens` 集合（token）；同一 $N_{\mathrm{graph}}$ 下可能有多个 descriptor（如 DBO 孪生）。

**怎么算出来：** `_init_candidates` 将各组 token 数按 $u_1<u_2<\cdots$ 排序，让第 $k$ 组填满区间 $[u_{k-1}+1,\ u_k]$（首组从 0 起）。例如 PIECEWISE 尺寸为 $\{8,16,32,64\}$ 时，0–8 指向 8，9–16 指向 16，17–32 指向 32，33–64 指向 64；$t=20$ 命中 $N_{\mathrm{pick}}=32$（$N_{\mathrm{pad}}=12$），$t=65$ 查不到键。外层循环先放 `FULL` 再放 `PIECEWISE`，因此同一键的候选列表永远是 **FULL 在前、PIECEWISE 在后**。

再看“FULL 优先而非 padding 最小优先”的例子（教学数字）：varlen decode FULL 尺寸 $\{3,6,12,24\}$（`max_query_len=3`），PIECEWISE 尺寸 $\{8,16,32\}$，`max_num_reqs=16`：

| 运行时批 | token 表候选（先 FULL 后 PIECEWISE） | 最终选中 | $N_{\mathrm{pad}}$ |
|---|---|---|---|
| $T=7$，$R=4$，`max_query_len=3` | FULL 12，PIECEWISE 8 | FULL 12 | $12-7=5$ |
| $T=7$，$R=4$，`max_query_len` 为空（含 prefill） | 同上 | FULL 12 被拒，选 PIECEWISE 8 | $8-7=1$ |
| $T=30$，$R=15$，`max_query_len=3` | 仅 PIECEWISE 32（FULL 上限 24） | PIECEWISE 32 | $2$ |

第一行即使 PIECEWISE 8 只补 1 行，依然先命中 FULL 12，因为 `dispatch` 返回第一个兼容候选。

**核对：** 对应 `vllm/v1/worker/gpu/cudagraph_utils.py` - `CudaGraphManager._init_candidates` 中的 `current_range_start` 循环。

#### decode 表：按请求数当下标

均匀 decode 图按“请求数 $n$ 个、每请求 $q$ 个 token”捕获，因此 `_decode_descs` 直接用请求数作数组下标：

$$
R_{\mathrm{key}}=\left\lceil\frac{T}{N_{\mathrm{uni}}}\right\rceil,\qquad
\mathrm{tbl}[j]=\operatorname{arg\,min}\bigl\{R_{\mathrm{graph}}\ :\ R_{\mathrm{graph}}\ge j\bigr\}
$$

**白话：** 先把批的总 token 数除以每请求 token 数，折算出“相当于多少个请求”，再直接用它做下标取出“装得下这么多请求的最小 decode 图”。

**其中：** $R_{\mathrm{key}}$ 是查表请求数（源码变量 `n`）；$\mathrm{tbl}$ 是 `_decode_descs[(N_uni, LoRA, num_ubatches)]` 列表，$j$ 为下标；$\operatorname{arg\,min}$ 取使 $R_{\mathrm{graph}}\ge j$ 最小的 descriptor。

**怎么算出来：** 建表时按 `num_tokens` 升序遍历同组 decode descriptor，逐个执行 `table.extend([desc] * (desc.num_reqs + 1 - len(table)))`。以 $N_{\mathrm{uni}}=1$、请求数集合 $\{1,2,4,8\}$ 为例，依次填充后表为 `[1, 1, 2, 4, 4, 8, 8, 8, 8]`（下标 0–8）：$T=5$ 时 $R_{\mathrm{key}}=5$，`tbl[5]` 命中 $R_{\mathrm{graph}}=8$（$N_{\mathrm{pad}}=3$）；$T=9$ 超出表长 9，退回查 token 表。单位检查：token 除以 token/请求得请求数。

**为什么不用真实请求数 $R$ 而用 $\lceil T/N_{\mathrm{uni}}\rceil$：** 开启 Data Parallelism（DP）时，各 rank 的 token 数会先同步到全局最大值再 dispatch（`vllm/v1/worker/gpu/dp_utils.py`），此时本 rank 的 $T$ 可能大于自己的 $R\cdot N_{\mathrm{uni}}$；用 $\lceil T/N_{\mathrm{uni}}\rceil$ 查表能保证各 rank 选到足够大的图，`_is_compatible` 仍会用真实 $R$ 校验 $R_{\mathrm{graph}}\ge R$。

综合示例（`FULL_AND_PIECEWISE`，PIECEWISE $\{8,16,32,64\}$，decode 请求数 $\{1,2,4,8\}$，`max_num_reqs=16`，$N_{\mathrm{uni}}=1$）：

| 运行时批 | 查找路径 | 选中结果 | $N_{\mathrm{pad}}$ |
|---|---|---|---|
| $T=5$，$R=5$，$N_{\mathrm{uni}}=1$ | decode 表 `tbl[5]` | FULL，$N_{\mathrm{graph}}=8$，$R_{\mathrm{graph}}=8$ | 3 |
| $T=9$，$R=9$，$N_{\mathrm{uni}}=1$ | decode 表越界 -> token 表 9->16 | PIECEWISE 16 | 7 |
| $T=20$，$R=3$，$N_{\mathrm{uni}}=\varnothing$ | token 表 20->32 | PIECEWISE 32 | 12 |
| $T=70$，$R=3$，$N_{\mathrm{uni}}=\varnothing$ | 两表均无候选 | `NONE`（不 padding） | 0 |

**核对：** 对应 `vllm/v1/worker/gpu/cudagraph_utils.py` - `CudaGraphManager._init_candidates` 与 `CudaGraphManager.dispatch`；只有 `_graphs_captured` 为真且 `num_tokens > 0` 时才会查表，否则直接返回 `cg_mode=NONE`。

```mermaid
flowchart TD
    B["输入: num_tokens, num_reqs, uniform_token_count, max_query_len, LoRA, num_ubatches"] --> G{"已捕获且 num_tokens > 0?"}
    G -- 否 --> NONE["返回 cg_mode=NONE，不 padding"]
    G -- 是 --> TK["先取 token 表候选：FULL 在前，PIECEWISE 在后"]
    TK --> U{"uniform_token_count 非空?"}
    U -- 否 --> SCAN
    U -- 是 --> K["R_key = ceil(num_tokens / uniform_token_count)"]
    K --> D{"R_key < len(decode 表)?"}
    D -- 否 --> SCAN
    D -- 是 --> F["把 decode 表[R_key] 插到候选最前面"]
    F --> SCAN["依次检查 _is_compatible，首个通过即胜出"]
    SCAN -- 命中 --> HIT["返回 descriptor，N_pad = desc.num_tokens - num_tokens"]
    SCAN -- 全拒 --> NONE
```

> **读图方法：** 主路径从上到下非常短：先拿 token 表候选；如果是均匀 decode 且在 decode 表范围内，就把对应的 FULL decode 图插到最前面；最后交给 `SCAN` 顺次过六项兼容检查，第一个通过的直接胜出。

#### DBO：FULL descriptor 的微批孪生

开启 Dual-Batch Overlap（DBO，双批次重叠微批执行）时，如果一张 FULL 图的 token 数恰好能被请求数整除且满足 DBO 阈值，`_maybe_ubatch_twin()` 会为它生成一个 `num_ubatches > 1` 的微批孪生 descriptor：

$$
N_{\mathrm{uni}}=\left\lfloor\frac{N_{\mathrm{graph}}}{R_{\mathrm{graph}}}\right\rfloor,\qquad N_{\mathrm{graph}}\bmod R_{\mathrm{graph}}=0
$$

**白话：** 只有每个请求的 token 数完全相等（整除无余数），微批切分才能沿用原图的请求划分，所以除不尽的图没有孪生。

**其中：** $N_{\mathrm{graph}}$、$R_{\mathrm{graph}}$ 是原 FULL 图的 token 数与请求数；此外还要求 $N_{\mathrm{graph}}\ge n_{\mathrm{ub}}$ 且达到 `dbo_decode_token_threshold`（统一按 decode 阈值判断，保证 DP 各 rank 候选一致）。

**怎么算出来：** 源码调用 `divmod(desc.num_tokens, desc.num_reqs)`，余数非零即返回 `None`。例如 $N_{\mathrm{graph}}=24, R_{\mathrm{graph}}=8$ 整除得商 3，生成 `uniform_token_count=3` 的孪生；若 $N_{\mathrm{graph}}=12, R_{\mathrm{graph}}=8$ 余 4，则无孪生。单位检查：token 除以请求得 token/请求。

**核对：** 对应 `vllm/v1/worker/gpu/cudagraph_utils.py` - `_maybe_ubatch_twin`，以及 `vllm/v1/worker/ubatch_utils.py` - `get_num_ubatches`、`check_ubatch_thresholds`。

当前 `dbo_schedule` 有两条清晰分工的模式，不可混为一谈：

- **`dispatch-combine-overlap`**：用于多 DP / 专家并行重叠 expert all-to-all，`maybe_build_ubatch_runner` 要求 `dp_size > 1`，经由 DP 握手协同决定切分，并可 dispatch 微批 **FULL** CUDA Graph（不支持 `PIECEWISE`）。
- **`all-reduce-overlap`**：仅适用于纯 TP（`tensor_parallel_size > 1`、`data_parallel_size == 1` 且 `not enable_expert_parallel`，见 `vllm/config/parallel.py`），在单 DP rank 上本地按阈值决定切分，且**切分后的 step 在 eager 模式（`CUDAGraphMode.NONE`）下执行**（`dispatch_cg_and_sync_dp` 直接返回 `BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, ..., num_ubatches=...)`）。

两种模式下，微批线程都会传递各微批的起始 `token_offsets`（防止 routed-experts 记录互相覆盖），并在出错时优先报告最先记录到的异常。

[源码] `vllm/v1/worker/gpu/ubatch_utils.py` - `UBatchRunner`、`maybe_build_ubatch_runner`；`vllm/v1/worker/gpu/dp_utils.py` - `dispatch_cg_and_sync_dp`

### 8.14.4 `GPUModelRunner` 的三条执行分支

完成 `dispatch_cg_and_sync_dp()`、padding 和输入/attention 准备后，`GPUModelRunner.execute_model` 按 `batch_desc.cg_mode` 分三条路径执行前向：

- **`FULL`**：输入已就位在持久缓冲区中，先调 `kv_connector.pre_forward()`，再直接调 `cudagraph_manager.run_fullgraph(batch_desc)`——**无需再建 `set_forward_context`**，也不再传普通模型参数。
- **`PIECEWISE`**：建立 `set_forward_context(..., cudagraph_runtime_mode=PIECEWISE)`，调用 `cudagraph_manager.run_pw_graph(model, model_inputs)`。
- **`NONE`**：同样建立 `set_forward_context(..., cudagraph_runtime_mode=NONE)`，直接调用 `model(**model_inputs)`。

在非 `FULL` 路径内部还有一个前置特例：如果本步启用了 DBO 微批（`ubatch_state is not None`，包括 `all-reduce-overlap` 的切分步或 `dispatch-combine-overlap` 未命中 FULL 孪生的步），就会转交 `ubatch_runner.run()` 按微批 eager 执行。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.execute_model`

```mermaid
flowchart TD
    D["BatchExecutionDescriptor"] --> M{"cg_mode == FULL?"}
    M -- 是 --> F["kv_connector.pre_forward\nrun_fullgraph(desc)"]
    M -- 否 --> C["set_forward_context\nkv_connector.pre_forward"]
    C --> U{"ubatch_state 非空?"}
    U -- 是 --> B["ubatch_runner.run\n(DBO eager 微批)"]
    U -- 否 --> P{"cg_mode == PIECEWISE?"}
    P -- 是 --> PW["run_pw_graph(model, model_inputs)"]
    P -- 否 --> E["model(**model_inputs)"]
```

> **读图方法：** 分支顺序与 `GPUModelRunner.execute_model` 的 `if/else` 完全一致。先判 FULL（不建 forward context），其余进入 forward context 后再依次判 DBO 微批、PIECEWISE 和纯 eager。

### 8.14.5 full graph 的输出也要持久化

不仅输入需要固定地址，FULL graph 的输出同样不能直接把 graph pool 里的临时张量交出去。`ModelCudaGraphManager.capture()` 会在捕获期间把模型输出（hidden states、可选的 aux hidden states，或非最后 PP stage 的 `IntermediateTensors`）拷贝进 manager 持有的持久输出缓冲区，并且把这次拷贝本身也录进图里；运行期 `run_fullgraph(desc)` 重放完后，直接返回持久缓冲区的切片：

```mermaid
flowchart LR
    subgraph Capture["capture 时 (torch.cuda.graph 内)"]
        FW["model forward"] --> OUT["graph pool 临时输出"]
        OUT --> CP["copy 到持久 buffer 前缀"]
    end
    subgraph Replay["replay 时"]
        RP["graph.replay 重放含 copy 的整图"] --> PB["持久 buffer 被刷新"]
        PB --> SL["返回对应行数切片"]
    end
    CP -. "同一块显存地址" .-> PB
```

> **读图方法：** 左右分别是 capture 和 replay 两个时刻。虚线表示两边操作的是同一块持久显存：copy 被录进了图里，所以每次 replay 自动刷新持久 buffer，调用方只拿切片。

持久输出缓冲区在首次保存输出时按需分配，大小按**所有已规划 descriptor 中最宽的那张**（含 PIECEWISE 和 decode）来定，避免最先 warmup 的 PIECEWISE 图比最宽 decode 图窄而装不下：

$$
N_{\mathrm{buf}}=\max_{\mathrm{desc}}N_{\mathrm{graph}},\qquad M_{\mathrm{buf}}=N_{\mathrm{buf}}\,D\,b_{\mathrm{elem}}
$$

**白话：** 所有图共用一块持久输出缓冲，因此行数必须按最宽那张图来开；字节数等于“行数 × 隐藏维度 × 每元素字节数”。

**其中：** $N_{\mathrm{buf}}$ 是缓冲行数（token），取遍 `_capture_descs` 全部模式的最大 `num_tokens`；$D$ 是 hidden size（元素），$b_{\mathrm{elem}}$ 是每元素字节数；$M_{\mathrm{buf}}$ 是单份 `[N_buf, D]` 缓冲区的字节数（开启 aux hidden states 或非最后 PP rank 时，每个输出张量各持有一份）。

**怎么算出来：** 设最宽图 $N_{\mathrm{buf}}=8192$、$D=4096$、bf16（$b_{\mathrm{elem}}=2$）：

$$
8192\times4096\times2=2^{13}\times2^{12}\times2=2^{26}\ \mathrm{byte}=64\ \mathrm{MiB}
$$

单位检查：token $\times$ 元素/token $\times$ byte/元素 = byte；$2^{26}/2^{20}=64\ \mathrm{MiB}$。

**核对：** 对应 `vllm/v1/worker/gpu/cudagraph_utils.py` - `ModelCudaGraphManager.capture`（`persistent_like` 与 `store_capture_output`）及 `ModelCudaGraphManager.run_fullgraph`。

捕获 dummy 输入与切片输出时，源码还处理了四个容易踩坑的边界细节：

- **SP（Sequence Parallelism，序列并行）+ PP 下按实际行数切片**：非最后 PP rank 在序列并行下输出的中间张量行数可能少于 `desc.num_tokens`。`ModelCudaGraphManager` 在 `store_capture_output` 时记录每个张量的真实行数 `self.intermediate_tensor_rows[desc]`，拷贝和 `run_fullgraph` 返回时按 `[: rows[k]]` 精确切片。
- **PP 跨 stage 输入与多模态嵌入**：非首 PP rank 捕获时通过 `pp_handler.intermediate_tensor_inputs()` 准备上游中间张量，且仅当 `requires_raw_input_tokens(model)` 为假时才把 `input_ids` 置空；首 PP rank 若支持多模态或 prompt embeddings，会通过 `model_state.dummy_inputs_embeds(num_tokens)` 准备嵌入输入。
- **DCP（Decode Context Parallelism，解码上下文并行，见第 09 章）FULL 图带 KV 上下文捕获**：`set_dcp_capture_context` 在 `block_tables.cp_size > 1` 且捕获 FULL 图时通过 `set_dummy_context` 构造带 KV 的上下文（借用 null block（预留的哑元 KV block 槽位，见第 05 章）`[1] * len(input_block_tables)`，兼容可扩展 KV Cache），防止主机侧“跳过 DCP context attention”的分支被写死进图。
- **混合 FULL 图的 `max_query_len`**：当 FULL 图没有固定 `max_query_len` 时，`prepare_inputs_to_capture` 将其设为 `num_tokens`，防止单请求长 prefill 占满整批时 metadata 不匹配。

### 8.14.6 piecewise 有两种实现来源

`CudaGraphManager.run_pw_graph()` 背后有两种 piecewise 实现：默认路径直接调 `model(**model_inputs)`，由编译子模块内部的 `CUDAGraphWrapper` 完成分段捕获与重放；如果启用 breakable CUDA Graph，则交由 `BreakableCUDAGraphWrapper`（以 `runtime_mode=CUDAGraphMode.PIECEWISE` 初始化）在模型层按断点分段。

启动初始化阶段，`GPUModelRunner` 会检查 `piecewise_capture_available = is_breakable_cudagraph_enabled(...) or has_compiled_submodule(model)`，传给 `CompilationConfig.resolve_cudagraph_mode_and_sizes()`。若两种来源都不可用，就用 `CUDAGraphMode.without_piecewise()` 自动降级（`PIECEWISE -> NONE`，`FULL_AND_PIECEWISE -> FULL_DECODE_ONLY`，其余不变；开启自适应验证时会先调 `resolve_adaptive_cudagraph_mode()` 做前置解析；`ModelCudaGraphManager.capture` 内部也保留了防御性 `RuntimeError`）。

```mermaid
flowchart TD
    A["启动期检查：开了 breakable 或存在已编译子模块?"] --> Q{"模式需要 PIECEWISE?"}
    Q -- 否 --> KEEP["保持模式"]
    Q -- 是 --> AV{"piecewise_capture_available?"}
    AV -- 否 --> DG["without_piecewise:\nPIECEWISE->NONE, FULL_AND_PIECEWISE->FULL_DECODE_ONLY"]
    AV -- 是 --> RUN["运行期 run_pw_graph"]
    RUN --> BR{"use_breakable_cg?"}
    BR -- 否 --> CM["model(**inputs)\n内部 CUDAGraphWrapper 分段执行"]
    BR -- 是 --> BK["BreakableCUDAGraphWrapper(**inputs)"]
```

> **读图方法：** 上半段在启动期做能力兜底，下半段在运行期根据 `use_breakable_cg` 二选一。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.initialize_kv_cache`；`vllm/config/compilation.py` - `CUDAGraphMode.without_piecewise`、`CompilationConfig.resolve_cudagraph_mode_and_sizes`

[源码] `vllm/v1/worker/gpu/cudagraph_utils.py` - `has_compiled_submodule`、`CudaGraphManager.run_pw_graph`

[测试] `tests/test_config.py` - `test_resolve_cudagraph_mode_uses_loaded_piecewise_provider`

### 8.14.7 capture size 为什么拆成 prefill 与 decode 两套

> **阅读提示：8.14.7 属于捕获集合生成细节，第一遍可先跳过**，先记住“prefill 按 token 列表、均匀 decode 按请求数列表”即可，第二遍再细读网格公式与平台默认值。

很多人第一次看配置会疑惑：为什么不统一给一张 token 数列表，而要拆成两套？

- **prefill token 列表**（`prefill_cudagraph_capture_token_sizes`）：给非均匀 decode 批（含 prefill 或变长批）用，按总 token 数 $T$ 对齐。
- **decode 请求数列表**（`decode_cudagraph_capture_request_sizes`）：给均匀 decode 批用，按请求数 $R$ 对齐，图的 token 数是“请求数 $\times$ 每请求 query 长度”。

拆开的原因非常直观：均匀 decode 批的总 token 数一定是 $N_{\mathrm{uni}}$ 的整数倍。开启投机解码后，例如每请求 17 个 token（1 个主 token + 16 个 draft），如果按固定 token 步长取网格，网格里的 560 向上取整到 17 的倍数是 561，根本对不上，dispatch 只能拒绝；把 token 网格硬拉到最宽 decode（`max_num_seqs=512`）要生成 581 个尺寸，而按请求数取网格只需约 100 个，且**每一项乘上 $N_{\mathrm{uni}}$ 都是合法倍数、全都能用**。

按 8.10.1 节的 `decode_mode()` / `mixed_mode()` 规则，带独立 decode 路径的模式（`FULL_DECODE_ONLY` 与 `FULL_AND_PIECEWISE`）对均匀 decode 批使用 decode 请求数列表；其余图路径（`PIECEWISE`、混合 `FULL`，以及 `FULL_AND_PIECEWISE` 的混合路径）使用 prefill token 列表；`NONE` 走 eager。开启自适应验证（varlen decode）时，target 模型的 decode 图改用 `get_varlen_decode_cudagraph_token_sizes` 生成带 `max_query_len` 的 token 键 FULL 图，decode 请求数列表留给 draft 模型使用；`CudaGraphManager._init_candidates` 还会自动过滤超过 `max_num_seqs * max_model_len` 的 prefill 尺寸（并打印警告）。

[源码] `vllm/config/vllm.py` - `VllmConfig._set_cudagraph_sizes`、`VllmConfig._split_cudagraph_capture_sizes`

[测试] `tests/v1/cudagraph/test_cudagraph_manager.py` - `test_decode_capture_sizes_are_request_counts`、`test_uniform_decode_pads_up_to_full_graph`、`test_cudagraph_candidates_skip_sizes_exceeding_max_model_len`

#### 一个 query 长度要捕获哪些 `(请求数, query 长度)`

拿到升序的 decode 请求数列表 $\mathcal L_{\mathrm{dec}}$（元素记为 $R_j$）后，对每个 query 长度 $N_{\mathrm{uni}}$，真正生成的捕获形状受两重上限约束——记录的最大 token 数与 decode token 预算：

$$
\begin{aligned}
N_{\mathrm{dec,cap}}&=\min\bigl(N_{\mathrm{cap}},\ N_{\mathrm{dec,budget}}\bigr)\\
R_{\mathrm{lim}}&=\min\Bigl(R_{\mathrm{uni,max}},\ \Bigl\lfloor\frac{N_{\mathrm{dec,cap}}}{N_{\mathrm{uni}}}\Bigr\rfloor\Bigr)\\
\mathcal E(N_{\mathrm{uni}})&=\bigl\{\bigl(\min(R_j,\,R_{\mathrm{lim}}),\ N_{\mathrm{uni}}\bigr)\ :\ R_j\in\mathcal L_{\mathrm{dec}},\ R_j\le R_{j^\ast}\bigr\},\qquad R_{j^\ast}=\min\{R_j\ge R_{\mathrm{lim}}\}
\end{aligned}
$$

**白话：** 先算出 decode 图最多能装多少 token，再除以每请求 token 数得到最多装多少个请求（不能超过该 query 长度允许的最大请求数）；最后保留列表中直到“第一个不小于上限的数”并把它压到上限本身，更大的直接丢弃，确保上限本身一定可达。

**其中：** $N_{\mathrm{cap}}$ 是配置解析后记录的 `max_cudagraph_capture_size`（attention backend 按它给 buffer 定尺寸，因此 decode 图不能超它）；$N_{\mathrm{dec,budget}}$ 是 `max_decode_cudagraph_capture_tokens`（未设时等于 $N_{\mathrm{cap}}$）；$R_{\mathrm{uni,max}}$ 是该 query 长度的最大请求数（无动态投机解码时为 `max_num_seqs`）；$R_{\mathrm{lim}}<1$ 时 $\mathcal E$ 为空。每个元素 $(R_{\mathrm{graph}}, N_{\mathrm{uni}})$ 生成 `num_tokens = R_graph * N_uni` 的 descriptor。

**怎么算出来：** 对应 `decode_cudagraph_capture_shapes` 的 `bisect_left(sizes, limit) + 1` 截断与 `min(n, limit)` 钳位。例如 $\mathcal L_{\mathrm{dec}}=\{1,2,4,8,16\}$、$N_{\mathrm{uni}}=3$、$R_{\mathrm{uni,max}}=100$：

| $N_{\mathrm{dec,cap}}$（token） | $R_{\mathrm{lim}}=\min(100,\lfloor N_{\mathrm{dec,cap}}/3\rfloor)$ | 捕获的 $(R_{\mathrm{graph}}, N_{\mathrm{uni}})$ | $N_{\mathrm{graph}}$（token） |
|---:|---:|---|---|
| 24 | 8 | (1,3), (2,3), (4,3), (8,3) | 3, 6, 12, 24 |
| 20 | 6 | (1,3), (2,3), (4,3), (6,3)（8 压成 6） | 3, 6, 12, 18 |

单位检查：token 除以 token/请求得请求数，乘回 $N_{\mathrm{uni}}$ 仍为 token。

**核对：** 对应 `vllm/config/compilation.py` - `decode_cudagraph_capture_shapes`、`decode_cudagraph_capture_max_tokens`。

#### 两套列表的默认网格

未手动指定列表时，prefill 和 decode 的默认网格都用 `_walk_grid` 生成：从 1 开始，按当前位置算出目标步长，向下取成 2 的幂作为实际步长，跳到下一个整数倍，直到上限 `limit`（并补上 `limit`）：

$$
x_{\mathrm{next}}=\bigl(\lfloor x/\mathrm{stride}(x)\rfloor+1\bigr)\,\mathrm{stride}(x),\qquad
\mathrm{stride}(x)=2^{\max\left(0,\ \left\lfloor\log_2\max\left(1,\ \mathrm{step}(x)\right)\right\rfloor\right)}
$$

其中 decode 请求数网格的 $\mathrm{step}(x)=0.65\,x^{2/3}$，prefill token 网格的 $\mathrm{step}(x)=\min\bigl(x,\ \max(8,\ x/4),\ 0.07\max(x,4096)\bigr)$。

**白话：** 批越小，网格越密（1, 2, 3, ...），减少小批 padding；批越大，步长按 2 的幂逐步放宽，控制总图数不爆炸。

**其中：** $x$ 为当前位置（decode 为请求数，prefill 为 token 数）；$\mathrm{step}(x)$ 为目标步长，$\mathrm{stride}(x)$ 为不超过它的最大 2 的幂（至少为 1）。

**怎么算出来：** 以 decode 网格、`limit=16` 为例：1–6 步长为 1（`0.65 * 5^(2/3) = 1.90 -> stride 1`），到 $x=6$ 时 `0.65 * 6^(2/3) = 2.15 -> stride 2`，下一个是 8，接着 10、12、14、16，共 11 个点 `[1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16]`。规模上，`limit=1024` 的 decode 网格有 64 个点；`limit=8192` 的 prefill 网格有 54 个点（`performance_mode="interactivity"` 时补齐 1–32 的 `dense_head`，共 79 个点）。单位检查：decode 全为请求数，prefill 全为 token 数。

**核对：** 对应 `vllm/config/compilation.py` - `_walk_grid`、`decode_cudagraph_capture_grid`、`prefill_cudagraph_capture_grid`、`varlen_decode_cudagraph_capture_grid`，并经由 `Platform.get_*_cudagraph_capture_grid` 与 `validate_cudagraph_capture_grid` 校验。

#### 平台默认值与配置解析

`VllmConfig._split_cudagraph_capture_sizes` 通过 `current_platform.get_cudagraph_capture_defaults(self)` 读取平台级默认对象 `CUDAGraphCaptureDefaults`（`vllm/config/compilation.py`、`vllm/platforms/interface.py`）：

- **CUDA SM100 系 GPU（Blackwell）**：`CudaPlatform.get_cudagraph_capture_defaults`（`vllm/platforms/cuda.py`）开启独立双套默认网格：`legacy_max_tokens=1024`、`max_prefill_tokens=8192`、`max_decode_requests=max_num_seqs`、`max_decode_tokens=8192`。
- **其他平台（默认）**：`Platform.get_cudagraph_capture_defaults` 返回 `legacy_max_tokens=512` 且不设独立拆分上限，因此 prefill 沿用共享列表 $\mathcal L_{\mathrm{shared}}$（默认 `[1, 2, 4] + range(8, 256, 8) + range(256, 513, 16)`，上限受 `min(max_num_seqs * decode_query_len * 2, legacy_max_tokens)` 与 `max_num_batched_tokens` 约束），decode 请求数列表则按下面公式从共享列表折算：

$$
\mathcal L_{\mathrm{dec}}=\Bigl\{\min\bigl(\lceil T_j/N_{\mathrm{uni}}\rceil,\ R_{\max}\bigr)\ :\ T_j\in\mathcal L_{\mathrm{shared}},\ N_{\mathrm{uni}}\in\mathcal Q,\ \lceil T_j/N_{\mathrm{uni}}\rceil\,N_{\mathrm{uni}}\le N_{\mathrm{shared}}\Bigr\}
$$

**白话：** 把共享 token 列表的每个数 $T_j$ 向上折算成整数个请求；折算后的 token 数若不超过共享上限，就压到 `max_num_seqs` 以内收进 decode 列表。

**其中：** $\mathcal L_{\mathrm{shared}}$ 为拆分前的共享 token 列表（元素 $T_j$），$N_{\mathrm{shared}}$ 为共享上限，$\mathcal Q$ 为 target 的 decode query 长度集合，$R_{\max}$ 为 `max_num_seqs`。

**怎么算出来：** 设 $\mathcal L_{\mathrm{shared}}=\{1,2,4,8,16,24,32\}$、$N_{\mathrm{uni}}=3$、$N_{\mathrm{shared}}=32$、$R_{\max}=256$：$T_j=1,2\to 1$（3 token），$4\to 2$（6），$8\to 3$（9），$16\to 6$（18），$24\to 8$（24），而 $32\to 11$（33 > 32，丢弃），得 $\mathcal L_{\mathrm{dec}}=\{1,2,3,6,8\}$。所有有效图的 token 数并集排序后写回 `cudagraph_capture_sizes`，最大值写回 `max_cudagraph_capture_size`（仅当 `FULL_DECODE_ONLY` 且非纯旧配置时，不把 prefill 尺寸计入写回最大值，避免虚高）。单位检查：$\lceil T_j/N_{\mathrm{uni}}\rceil$ 为请求数，乘回 $N_{\mathrm{uni}}$ 得 token 与 $N_{\mathrm{shared}}$ 比较。

用户若显式配置了新字段（`prefill_cudagraph_capture_token_sizes` / `max_prefill_cudagraph_capture_tokens` 或 `decode_cudagraph_capture_request_sizes` / `max_decode_cudagraph_capture_requests`），则 prefill 与 decode 两侧各自独立解析、互不借用；与已废弃的旧字段混用会直接报 `ValueError`。

[测试] `tests/compile/test_config.py` - `test_sm100_capture_defaults_are_cuda_only`

#### 捕获多少张 graph

在 `FULL_AND_PIECEWISE`、无 DBO 孪生且无 varlen decode 时，要捕获的 descriptor 总数是：

$$
n_{\mathrm{desc}}=n_{\mathrm{lora}}\Bigl(\sum_{N_{\mathrm{uni}}\in\mathcal Q}\lvert\mathcal E(N_{\mathrm{uni}})\rvert+\lvert\mathcal L_{\mathrm{pre}}\rvert\Bigr)
$$

**白话：** 把各 query 长度的 FULL decode 图数量与 prefill PIECEWISE 图数量相加，再乘以 LoRA 情形数；`FULL` 或 `PIECEWISE` 不含 decode 项，`FULL_DECODE_ONLY` 不含 prefill 项。

**其中：** $n_{\mathrm{lora}}=\mathrm{len}(\mathtt{lora\_capture\_cases})$（无 LoRA 时为 1），$\mathcal L_{\mathrm{pre}}$ 为 prefill token 列表。

**怎么算出来：** 设 prefill 有 4 个尺寸、decode 有 4 个请求数、$\mathcal Q=\{1,3\}$（各满 4 个）、3 种 LoRA 情形，则 $n_{\mathrm{desc}}=3\times(4+4+4)=36$（24 张 FULL + 12 张 PIECEWISE）。单位检查：无量纲个数。

**核对：** 对应 `CudaGraphManager._init_candidates` 中 `product(decode_shapes, lora_capture_cases)` 与 `product(prefill_sizes, lora_capture_cases)` 循环。

```mermaid
flowchart TD
    subgraph CFG["配置解析 (_split_cudagraph_capture_sizes + Platform defaults)"]
        P["prefill_cudagraph_capture_token_sizes\n(token 数)"]
        DQ["decode_cudagraph_capture_request_sizes\n(请求数)"]
    end
    DQ --> SH["decode_cudagraph_capture_shapes\n展开为 (请求数, query 长度)"]
    SH --> DD["FULL decode descriptor"]
    P --> PD["token 键 descriptor\n(PIECEWISE 或混合 FULL)"]
    DD --> DT["_decode_descs 表"]
    PD --> TT["_candidates 表"]
    DT --> DISP["dispatch()"]
    TT --> DISP
```

> **读图方法：** 从上到下看两套列表如何各走各路：请求数列表经 `decode_cudagraph_capture_shapes` 进入 `_decode_descs`，token 数列表经 `max_num_seqs * max_model_len` 上限过滤后进入 `_candidates`，最终在 `dispatch()` 汇合。

#### 其他平台与分支

- **CPU**：不捕获 CUDA Graph。`CpuPlatform.check_and_update_config` 将 `cudagraph_capture_sizes` 置空（`vllm/platforms/cpu.py`）；`CPUModelRunner` 继承 `GPUModelRunner`（`vllm/v1/worker/cpu/model_runner.py`），`warming_up_model` 仅做通用形状的 `profile_run`；`StandaloneCPUModelRunner` 在 DP 协调时固定传 `cudagraph_mode=0`（`vllm/v1/worker/cpu/standalone_model_runner.py`）。
- **draft 模型的 decode 图**：EAGLE、EAGLE3、单模块 MTP 和 draft model 在 `num_speculative_tokens >= 2` 时，第一步之后的 1-token draft decode 通过 `VllmConfig.get_draft_decode_cudagraph_request_sizes()` 单独使用平台 decode 网格（上限 `max_num_seqs`），并在构造 speculator 的 `CudaGraphManager` 时通过 `decode_request_sizes` 传入（`vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py`）。

## 8.15 attention backend 决定 full graph 能走多远

并非所有 attention 实现都能被整个录进 FULL CUDA Graph。这一节看 `AttentionCGSupport` 的四级能力、自动降级的顺序，以及哪些配置（包括 `STOCK_TORCH_COMPILE`）会强制把图模式降级或关闭。

### 8.15.1 四级支持能力

`AttentionCGSupport` 按支持范围从弱到强分为四级；多个 attention group/backend 共存时，Runner 取最弱一级（`min_cg_support`）作为整模型的能力上界：

| 等级 | 能力范围 |
|---|---|
| `NEVER` | 不支持 FULL CUDA Graph attention |
| `UNIFORM_SINGLE_TOKEN_DECODE` | 仅支持每请求 1 token 的均匀 decode |
| `UNIFORM_BATCH` | 支持任意固定 query length 的均匀批（含合适的投机解码） |
| `ALWAYS` | 支持混合 prefill/decode 的任意批 FULL 图 |

[源码] `vllm/v1/attention/backend.py` - `AttentionCGSupport`

### 8.15.2 自动降级的方向

`CompilationConfig.resolve_cudagraph_mode_and_sizes()` 按固定顺序检查并降级（不是命中一条就提前返回）：

- 混合批请求 `FULL`，但支持为 `NEVER`：直接抛出 `ValueError`（不会静默降级）。
- 混合批请求 `FULL`，但支持低于 `ALWAYS`：降为 `FULL_AND_PIECEWISE`（若 splitting ops 含 attention）或 `FULL_DECODE_ONLY`，再继续做后续检查。
- decode 请求 `FULL`，但支持为 `NEVER`：若 piecewise 编译可用则降为 `PIECEWISE`，否则降为 `NONE`。
- 投机解码 `uniform_decode_query_len > 1`，但支持低于 `UNIFORM_BATCH`：同样降为 `PIECEWISE` 或 `NONE`。
- 若最终模式仍需要 `PIECEWISE`，但已加载模型既无编译子模块也未开 breakable CUDA Graph：调用 `without_piecewise()` 剥离 piecewise（见 8.14.6）。

[源码] `vllm/config/compilation.py` - `CompilationConfig.resolve_cudagraph_mode_and_sizes`

```mermaid
flowchart TD
    Req["请求的 cudagraph_mode"] --> Fatal{"mixed FULL 且 NEVER?"}
    Fatal -- 是 --> Error["抛 ValueError"]
    Fatal -- 否 --> Mixed{"mixed FULL 且低于 ALWAYS?"}
    Mixed -- 是 --> Hybrid["先降为 FULL_AND_PIECEWISE / FULL_DECODE_ONLY"]
    Mixed -- 否 --> Decode["检查 decode FULL 与 spec query 支持"]
    Hybrid --> Decode
    Decode --> Resolve["保留或降为 PIECEWISE / NONE"]
    Resolve --> Provider{"存在 piecewise provider?"}
    Provider -- 否 --> Strip["without_piecewise 剥离 PIECEWISE"]
    Provider -- 是 --> Final["最终生效模式"]
    Strip --> Final
```

> **读图方法：** 从上到下顺次过关：第一关不合规直接报错，中间两关按 attention 能力降级，最后一关按模型是否真的提供 piecewise 捕获能力兜底。

### 8.15.3 其他会触发 NONE 或降级的条件

除 attention backend 外，配置和运行时还会受以下条件影响（因此实验报告必须同时记录请求配置与最终生效配置）：

- **`STOCK_TORCH_COMPILE` 强制关闭 CUDA Graph**：`GPUModelRunner` 支持 stock `torch.compile`（`compile_model_with_stock_torch`），但 `VllmConfig._disable_cudagraphs_for_stock_torch_compile()` 会把 `cudagraph_mode` 改为 `NONE`、`max_cudagraph_capture_size` 置 0 并清空 `cudagraph_capture_sizes`。
- **`enforce_eager`、平台不支持静态图、pooling 模型**：整体关闭 CUDA Graph。
- **encoder-decoder 的编码器步**：调度了 `scheduled_encoder_inputs` 时设置 `skip_compiled=True` 并强制走 eager（`GPUModelRunner.execute_model`）。
- **特定功能组合**：部分 KV connector 的逐层异步操作、DeepEP high-throughput 特定组合等。
- **模型级序列并行独立配置**：例如 MoE 的 `ParallelConfig.use_sequence_parallel_moe` 是模型内部逻辑，不依赖编译 passes 决定是否能开图。

[源码] `vllm/config/vllm.py` - `VllmConfig._disable_cudagraphs_for_stock_torch_compile`；`vllm/config/parallel.py` - `ParallelConfig.use_sequence_parallel_moe`

## 8.16 从配置到一次 replay 的完整调用链

把前面分散在各节的对象串成一条端到端视角：启动阶段怎么一路准备到 `lock_workspace()`、稳定态 `GPUModelRunner` 怎么选图并执行，以及它怎样和异步 batch queue 叠加在一起。

### 8.16.1 启动阶段

真实启动顺序由 `EngineCore._initialize_kv_caches` 编排：先加载 `@support_torch_compile` 模型并做 `determine_available_memory`（其中调用 `profile_cudagraph_memory` 估算图显存）；接着 `Worker.initialize_from_config` -> `GPUModelRunner.initialize_kv_cache` 依次完成 `init_attn_backend`、`resolve_cudagraph_mode_and_sizes`、构造 `ModelCudaGraphManager`（即执行 `CudaGraphManager._init_candidates` 建双查找表）与分配正式 KV Cache（`init_kv_cache`）；**之后**才进入 `Worker.compile_or_warm_up_model()` 完成 `compile_sizes` / `compile_ranges` 预热、`kernel_warmup` / `warmup_kernels`，最后由 `model_runner.capture_model()` 按先 `PIECEWISE` 后 `FULL` 捕获所有图并调用 `lock_workspace()` 锁住工作区：

```mermaid
flowchart TD
    A["EngineArgs / VllmConfig\n按 optimization_level 填充默认配置、splitting ops、capture sizes"] --> B["加载 @support_torch_compile 模型"]
    B --> C["determine_available_memory\n含 graph 显存评估 (profile_cudagraph_memory)"]
    C --> D["initialize_from_config / initialize_kv_cache\ninit_attn_backend -> resolve_cudagraph_mode_and_sizes\n-> CudaGraphManager._init_candidates -> init_kv_cache"]
    D --> E["compile_or_warm_up_model\n编译与 kernel 预热"]
    E --> F["capture_model\n先 PIECEWISE 后 FULL"]
    F --> G["lock_workspace() 锁定工作区"]
```

> **读图方法：** 从上向下严格对照源码执行顺序：attention backend 初始化、最终 `cudagraph_mode` 解析以及 `CudaGraphManager._init_candidates` 建表都发生在 `initialize_kv_cache` 内，**早于** `compile_or_warm_up_model` 与正式 `capture_model`；`determine_available_memory` 里的 graph profiling 则更早在正式 KV 分配之前完成（见 8.17）。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.initialize_kv_cache`、`GPUModelRunner.capture_model`；`vllm/v1/worker/gpu_worker.py` - `Worker.compile_or_warm_up_model`

### 8.16.2 稳定态执行路径

服务就绪后，每个真实 batch 在 `GPUModelRunner.execute_model()` 中的热路径非常紧凑：

```mermaid
flowchart TD
    Batch["汇总 batch 状态：num_reqs / num_tokens / N_uni / max_query_len / LoRA / ubatch"] --> Disp["dispatch_cg_and_sync_dp -> CudaGraphManager.dispatch"]
    Disp --> Desc["得到 BatchExecutionDescriptor"]
    Desc --> Prep["写入持久 InputBuffers 与 attention metadata"]
    Prep --> Branch{"FULL / PIECEWISE / NONE"}
    Branch --> Out["返回 hidden_states 或 IntermediateTensors"]
```

> **读图方法：** 重点看第三框到第四框：不论走哪条分支，输入准备都在 dispatch 确定 padded 尺寸之后执行，这样才能按目标尺寸填好持久 buffer。

### 8.16.3 与异步 batch queue 合起来看

把第 08 章的三条优化轴放进同一张时间图，就能看清 CPU 调度、Worker 准备、GPU 图重放与异步 D2H 如何错峰重叠：

```mermaid
sequenceDiagram
    participant CPU as EngineCore / AsyncScheduler
    participant WR as Worker / GPUModelRunner
    participant GPU as GPU Main & Copy streams
    CPU->>WR: 提交 batch N
    WR->>GPU: dispatch + H2D + graph replay N
    CPU->>CPU: 带 placeholder 调度 batch N+1
    CPU->>WR: 提交 batch N+1
    GPU->>GPU: sample N 与 Copy stream 异步 D2H
    WR-->>CPU: copy_event 就绪后返回 output N
    CPU->>CPU: 核销 placeholder 并推进 cache 确认边界
```

> **读图方法：** 跨列箭头代表进程/流边界。排障时必须先分清问题落在哪一列、哪条流：是调度器占位账本错了、Worker 持久缓冲写冲突了，还是 Copy stream 没等 Main stream？

## 8.17 显存预算与 graph profiling

CUDA Graph 不是免费的：每张图都要占用驱动元数据和 graph pool 显存。如果把剩余显存全部分给 KV Cache，等到最后一步 `capture_model()` 时就会直接 OOM。这一节讲 vLLM 如何在分配正式 KV 之前先测出图显存，以及图显存与 KV 容量之间的此消彼长。

### 8.17.1 graph capture 不能等 KV 分配后才发现 OOM

在正式分配 KV Cache 之前，`Worker.determine_available_memory()` 会调用 `GPUModelRunner.profile_cudagraph_memory()` 预先估算图显存（若开启了 `enable_extensible_kv_cache`，KV Cache 会在 warmup 后动态扩展，此处直接返回 0；否则全程包在 `self.eplb.suppress()` 内，避免 dummy 流量污染 EPLB（Expert Parallelism Load Balancing，专家并行负载均衡）统计）。

`_profile_cudagraph_memory()` 的执行步骤非常干净：

1. **检查是否需要测量**：仅当 `cudagraph_mode == NONE` 且 `not runner.needs_cudagraph_capture()` 时直接返回 0（因此只开了多模态 encoder graph 的配置也会参与估算）。
2. **搭建临时最小 KV Cache**：`_init_minimal_kv_cache_for_profiling()` 通过 `get_kv_cache_config_builder()` 和 `runner.get_kv_cache_layer_configs()` 构造仅够覆盖 capture 的最小块数配置（`min_blocks`）。
3. **切换到一次性 throwaway pool**：临时把平台全局图池 `_global_graph_pool` 以及所有 `CUDAGraphWrapper` / `BreakableCUDAGraphWrapper` 的 pool 指向一次性 pool，并在 `capture_outside_cumem_pool()` 内调用 `runner.capture_model(profile_only=True)`（跳过自适应验证耗时 profiling 与 `lock_workspace()`）。
4. **抽样外推 FULL、实测其余**：FULL 图绑定了 KV 指针，只捕获最大的 2 张（`_FULL_GRAPH_PROFILING_SAMPLES = 2`），用第 1 张作为 pool 基线、第 2 张（不低于 1 MiB）作为单图增量外推总成本（`_extrapolate_full_graph_memory`）；PIECEWISE、encoder 和 speculator 图则完整实测。
5. **彻底销毁并恢复**：清空所有临时图、释放最小 KV Cache、丢弃临时 speculator manager 并还原原全局图池与 wrapper 指针。绝不能复用 profiling 录下的图，否则会引用已销毁的临时显存而触发崩溃。

```mermaid
flowchart TD
    M["模型权重已加载"] --> K["构造最小 profiling KV Cache"]
    K --> T["切到 throwaway graph pool"]
    T --> C["capture_model(profile_only=True)\n抽样 FULL + 实测其余"]
    C --> E["外推估算总 graph 显存"]
    E --> Clean["彻底清理临时图与临时 KV，恢复 pool"]
    Clean --> Real["扣除预留后再分配正式 KV Cache"]
```

> **读图方法：** 从上到下看一次“演习—估算—清场—正式分配”的闭环。最关键的约束是 `Clean` 这一步必须彻底，避免任何临时图指针泄露到正式服务期。

**可选的 cuMem（CUDA 虚拟内存管理 API）graph pool 边界：** 需要 sleep mode 卸载 CUDA Graph 显存时，vLLM 允许将图分配在 cuMem pool 中，但并非默认开启——`VllmConfig.use_cumem_cudagraph_pool` 要求同时满足五项条件：`sleep_mode_offload_cudagraph` 为真、`enable_sleep_mode` 为真、`sleep_mode_backend == "cumem"`、`cudagraph_mode != NONE`，且运行在 CUDA-like 平台上；profiling 阶段则用 `capture_outside_cumem_pool()` 保持与正式 pool 隔离。

[源码] `vllm/v1/worker/gpu/cudagraph_utils.py` - `profile_cudagraph_memory`、`_extrapolate_full_graph_memory`、`_init_minimal_kv_cache_for_profiling`；`vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.profile_cudagraph_memory`；`vllm/config/vllm.py` - `VllmConfig.use_cumem_cudagraph_pool`

[测试] `tests/v1/worker/test_gpu_model_runner_v2_cudagraph_profiling.py` - `test_profile_cudagraph_memory_samples_and_extrapolates`、`test_profile_cudagraph_memory_frees_throwaway_pool`

### 8.17.2 graph memory 与 KV cache 是竞争关系

按第 07 章 7.9 节推导的自动显存预算公式 $M_{\mathrm{KV}}=M_{\mathrm{req}}-M_{\mathrm{nonKV}}-M_{\mathrm{graph}}$（其中各项定义、外部权重、`enable_extensible_kv_cache` 与显式 `kv_cache_memory_bytes` 特例均见 7.9 节；`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` 只是跳过预扣，图运行时依然占显存），CUDA Graph 估算多占 1 GiB，KV Cache 预算就实打实少 1 GiB。沿用 7.9 节的 80 GiB 教学例子（$M_{\mathrm{req}}=72\ \mathrm{GiB}$、$M_{\mathrm{nonKV}}=20\ \mathrm{GiB}$、$M_{\mathrm{tok}}=128\ \mathrm{KiB/token}$）：

| $M_{\mathrm{graph}}$ | $M_{\mathrm{KV}}$ | 可容纳 KV token 数（忽略 block 取整） |
|---:|---:|---:|
| 1.5 GiB | $72-20-1.5=50.5$ GiB | $50.5\ \mathrm{GiB}\div128\ \mathrm{KiB/token}=413696$ token |
| 3.0 GiB | $72-20-3.0=49.0$ GiB | $49.0\ \mathrm{GiB}\div128\ \mathrm{KiB/token}=401408$ token |

图显存每多 1.5 GiB，KV 容量就少约 12288 token（$1\ \mathrm{GiB}=2^{20}\ \mathrm{KiB}$）。这正是调优的核心权衡：捕获的 graph 越多，命中率越高、padding 越少，但启动变慢、graph 显存占用增加，从而压缩 KV block 总数、在高并发下更易触发抢占。

[源码] `vllm/v1/worker/gpu_worker.py` - `Worker.determine_available_memory`；`vllm/v1/worker/utils.py` - `request_memory`；`vllm/envs.py` - `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS`

## 8.18 如何阅读 profile，而不是被时间线误导

看懂性能剖析（profile）的第一原则是：**永远先问这个数字是在 CPU 上量出来的，还是在 GPU stream 上量出来的**。

### 8.18.1 CPU wall time 与 CUDA event time

异步发射让“CPU 函数返回”与“GPU 真正算完”彻底脱钩，必须分清三类计时点：

- **CPU wall time（`perf_counter` / CPU tracing）**：量的是 `schedule`、`prepare`、kernel 提交与主机等待时间；切勿把包着 `graph.replay()` 的 CPU 时间当成 GPU 算子耗时。
- **CUDA / accelerator events**：量的是单条设备流上的真实 GPU 执行区间，不自动包含调度器、RPC 或排队。
- **`synchronize()`**：把异步设备工作对齐回主机观察点；任何性能报告都应写明计时区间与同步边界。

### 8.18.2 graph hit 统计必须与 padding 一起看

`CUDAGraphStat` 同时记录未 padding token 数、padding 后 token 数、padding 行数、运行时模式，以及 `is_decode`（属性 `batch` 为 `"decode"` 或 `"prefill"`）。`CUDAGraphLogging` 按 `(runtime_mode, batch)` 汇总每个日志间隔。判断收益时必须把**graph 命中率、padding 比例、GPU kernel 时间与 CPU 提交时间**四项放在一起看：如果 FULL 命中率高达 99%，但平均 padding 比例超过 40%，实际端到端表现未必优于适度放宽或回退。

[源码] `vllm/compilation/cuda_graph.py` - `CUDAGraphStat`、`CUDAGraphLogging`

### 8.18.3 建议观察的区间

做端到端拆解时，至少对齐以下九个检查点（不要把 Python 函数入口到返回的墙钟时间直接命名为 kernel time）：`request arrival -> scheduler.schedule -> persistent state update / prepare inputs -> H2D complete -> forward start / end -> sampler start / end -> D2H copy issued / completed -> scheduler.update_from_output -> frontend emits output`。

## 8.19 常见故障与定位顺序

遇到编译变慢、图不命中、结果错乱或异步计数异常时，按下面四个排障清单逐层排除，比盲改参数快得多。

### 8.19.1 意外 recompilation

服务跑起来后如果突然卡顿并重新编译，按三条线排查：

1. **guard 失败**：检查动态维度是否正确标记、模型前向是否存在未建模的 Python 控制流、是否误用了 `STOCK_TORCH_COMPILE`。
2. **缓存未命中**：检查 `compile_factors`、`traced_files` 或编译相关环境变量是否变化。
3. **尺寸越界**：检查运行时的 token 数是否落在了预编译的 compile range 之外。

### 8.19.2 graph mode 总是 NONE

如果开启了 CUDA Graph 但运行日志里每步都是 `NONE`，按四步自顶向下排除：

```mermaid
flowchart TD
    N["运行时总是 NONE"] --> I{"图是否真的捕获完成?"}
    I -- 否 --> Init["查启动配置、enforce_eager、自动降级日志"]
    I -- 是 --> Size{"num_tokens <= 最大捕获尺寸?"}
    Size -- 否 --> Shape["查 prefill / decode 网格上限与 max_model_len 裁剪"]
    Size -- 是 --> Eager{"是否存在单步强制 eager?"}
    Eager -- 是 --> Feature["查 encoder step / profile run / DP 同步降级"]
    Eager -- 否 --> Key["查 _is_compatible：req / query / LoRA / ubatch 不匹配"]
```

> **读图方法：** 先看“有没有捕出来”，再看“批是不是太大”，再看“是不是单步被禁”，最后查六项兼容条件。

### 8.19.3 replay 后结果错误

如果开启图重放后输出乱码或与 eager 不一致，优先核对七件事：输入缓冲区地址是否稳定、新数据是否在 replay 前写入完成、padding mask / slot mapping / block table 是否同步刷新、前向过程中是否替换了 module buffer（`TorchCompileWithNoGuardsWrapper` 会在开启图模式时检查 `_buffers.update` 字节码）、workspace 是否被意外 resize、跨 stream 是否有正确的 `wait_stream` / event 同步，以及是否误复用了 profiling 阶段的临时图。

### 8.19.4 异步调度下偶发 token 重复或计数下溢

出现重复吐字或 `num_output_placeholders` 断言失败时，按四步对平异步账本：先核对 `num_in_flight_tokens` 与 `num_stale_output_tokens` 是否同步扣减，再确认抢占后旧输出确实标记为 `output_is_stale`，然后检查已清零的 placeholder（含 `num_output_placeholder_steps`）是否被旧输出重复扣减，最后确认投机拒绝回滚仅作用于非 stale 输出、每个采样位置只结算一次。

## 8.20 教学实现

随书提供了一套零外部依赖的纯 Python 教学实现与单元测试（`examples/ch08_async_compile_graph.py` 与 `tests/test_ch08_async_compile_graph.py`），可在普通 CPU 机器上直接验证本章核心契约：

```bash
python3 examples/ch08_async_compile_graph.py
python3 -m unittest tests.test_ch08_async_compile_graph -v
```

示例拆成五个彼此独立的小模型：

1. `synchronous_timeline()` / `overlapped_timeline()`：演示 8.2.4 的两级流水重叠（28 ms vs 22 ms）。
2. `AsyncRequestState`：演示乐观进度与确认边界、抢占清零以及 stale 输出不重复扣减（不模拟完整投机拒绝或 GPU 完成事件）。
3. `GraphMode` / `resolve_graph_mode()` / `GraphDispatcher`：演示配置模式拆分、backend 报错与降级、piecewise 剥离、padding 对齐与 FULL 优先逻辑。
4. `StaticBuffer` / `CapturedGraph`：演示输入内容可变但显存地址必须保持稳定的契约。
5. `compile_cache_key()`：演示配置顺序无关但源码哈希敏感的缓存失效规则。

这些代码故意不导入 vLLM、PyTorch 或 CUDA，只验证状态机和选择契约，不能代替真实 GPU 上的性能与流安全验证。

## 8.21 实验设计

完整的 GPU 实验协议记录在 `experiments/ch08-async-compile-cudagraph.md`，建议至少完成以下四组对照：

### 实验 A：分离编译与 CUDA Graph

固定同一模型与工作负载，依次运行四组配置，把编译收益与图重放收益拆开量（同时记录冷/热缓存启动、稳定态 TPOT、吞吐、CPU 提交时间、GPU 事件时间、图显存与可用 KV block 数）：

```text
A0: compile NONE,         cudagraph NONE
A1: compile VLLM_COMPILE, cudagraph NONE
A2: compile VLLM_COMPILE, cudagraph PIECEWISE
A3: compile VLLM_COMPILE, cudagraph FULL_AND_PIECEWISE
```

### 实验 B：shape 分布与 padding

固定请求内容，改变并发度和 prompt/decode 比例，收集 `CUDAGraphStat` 中 `(unpadded, padded, runtime_mode)` 频次分布；再调整 prefill/decode 捕获网格，验证增加图尺寸是否真的缩短端到端耗时，而非仅仅拉高命中率。

### 实验 C：同步与异步 scheduler（含深度对比）

使用完全相同的模型、随机种子和请求到达序列，对比 `async_scheduling=false`、`async_scheduling=true`（默认 `async_scheduling_depth=2`）以及更大深度（如 `3`）。除 TTFT（Time To First Token，首 token 时延）、TPOT 和吞吐外，重点核对逐 token 输出一致性、队列深度、抢占次数与 stale output 次数。

### 实验 D：功能组合下的 descriptor 与自动降级

在 `GPUModelRunner` 上分别叠加 DBO、LoRA、投机解码与不同 attention backend，记录日志中最终生效的 `cudagraph_mode`、每步 `CudaGraphManager.dispatch` 返回的 descriptor，以及 prepare / forward / sample / D2H 各阶段耗时。若某个组合触发了自动降级，必须在报告中明确标注最终生效模式。

## 8.22 源码追踪练习

下面四个练习帮助你把文字和真实代码真正对上号，适合在第二遍阅读时边翻源码边做。

### 练习 1：追出某个 batch 为什么走了 PIECEWISE

从 `GPUModelRunner.execute_model` 出发，挑一个真实 batch，抄下它的七项输入（`num_tokens`, `num_reqs`, `uniform_token_count`, `max_query_len`, `num_active_loras`, `num_ubatches`, `skip_compiled / is_profile`），手动走一遍 `dispatch_cg_and_sync_dp()` -> `CudaGraphManager.dispatch()` -> `_is_compatible()`，解释它为什么没有命中 FULL 也没有回退 NONE。

### 练习 2：手算异步确认边界

设一个请求 `num_computed_tokens=100`、`num_output_placeholders=4`、`num_in_flight_tokens=4`。回答：
1. 此时 prefix cache 与多模态 encoder cache 的安全释放边界分别是多少？
2. 对比两种不同调度情形下收到 2 个非 stale 输出 token 后的三个计数变化：
   - **情形 A（两个 2-token 步在途，无拒绝）**：本次返回的是一步 `num_tokens_scheduled=2`、产出 2 个非 stale token；
   - **情形 B（单个 4-token 步在途，拒绝 2 个 draft token）**：本次返回的是一步 `num_tokens_scheduled=4`，仅保留 2 个非 stale token、另 2 个被拒绝回退。
3. 若发生抢占，`Scheduler._preempt_request` 会把哪些字段清零？旧输出随后返回时为什么不能再扣 `num_output_placeholders`？

### 练习 3：验证静态地址契约

在真实 GPU trace 中打印 capture 与 replay 阶段输入缓冲区的 `data_ptr()`，区分四种情况：同一 storage 的内容刷新、新建同 shape tensor、切片/视图的基址偏移，以及 workspace resize 对已捕获图的影响。

### 练习 4：区分冷缓存与热缓存启动

分别在清空编译缓存与保留编译缓存的情况下各启动一次服务，记录 `traced_files`、最终缓存目录、编译耗时和 capture 耗时，避免把热缓存启动时间误报为通用冷启动时间。

## 8.23 常见误解

下面集中纠正初学者最容易由字面意思或片面经验产生的十三条误解：

1. **误解：`torch.compile` 就是 CUDA Graph。** 不是。前者优化和编译计算图，后者录制并重放 GPU launch 序列。
2. **误解：异步调度只是把一个函数改成 `async`。** 不是。它引入了乐观/确认双边界账本、step 占位计数与 stale output 状态机。
3. **误解：batch queue 只在开启 `async_scheduling` 时才存在。** 不是。`PP > 1` 即使关闭异步调度也会启用容量为 `pp_size` 的 batch queue。
4. **误解：配置为 `FULL_AND_PIECEWISE` 时，每步运行时模式就叫 `FULL_AND_PIECEWISE`。** 不会，运行时模式只能是 `FULL`、`PIECEWISE` 或 `NONE`。
5. **误解：开了 `FULL` 就代表每个 batch 都走 FULL 重放。** 超出最大捕获尺寸、含 prefill 或触发单步 eager 条件时都会落到 `PIECEWISE` 或 `NONE`。
6. **误解：只要新 tensor 的 shape 一样就能直接 replay。** 不够，还必须保持捕获时的显存地址以及其他 descriptor 与 stream 契约。
7. **误解：`CUDAGraphWrapper` 会自动管理静态输入缓冲区。** 不会，它把维护持久缓冲区的责任留给了外部调用者。
8. **误解：捕获的尺寸越多一定越快。** 图越多，启动 capture 越慢、显存占用越大，会压缩 KV Cache 容量并可能增加高并发抢占。
9. **误解：graph 命中率越高就一定越快。** 必须把命中率、padding 比例、GPU 计算耗时和 KV 容量放在一起看。
10. **误解：写了 `non_blocking=True` 就自动变成异步拷贝。** 还需要 pinned host memory、正确的 stream 依赖和源张量生命周期保护。
11. **误解：`STOCK_TORCH_COMPILE` 可以与 CUDA Graph 叠加。** 不能，`VllmConfig._disable_cudagraphs_for_stock_torch_compile` 会自动将 `cudagraph_mode` 改为 `NONE` 并清空捕获列表。
12. **误解：默认配置永远不变。** 实际生效值取决于 `optimization_level`、平台默认（如 `Platform.get_cudagraph_capture_defaults`）、模型架构与 `AttentionCGSupport`。
13. **误解：在 CPU 上跑完教学测试就证明 GPU 图路径已验证。** CPU 教学测试只验证状态机和选择契约，真实性能与流安全必须在目标 GPU 上实测。

## 8.24 本章小结

本章三条优化轴各有职责也各有护栏：异步调度与 D2H 靠 placeholder、`in_flight` 和 stale 围栏保正确性，`torch.compile` 靠动态区间、splitting ops 与源码感知缓存降编译和解释开销，CUDA Graph 靠 descriptor、padding 与稳定地址降发射开销。读源码或定位性能波动时，按下面八个问题逐层追问即可：

1. 调度器是否开启了异步调度，batch queue 容量（`pp_size + async_scheduling_depth - 1`）是多少？
2. CPU、GPU 主流与 Copy stream 之间，哪一段同步仍在阻塞？
3. 模型处于 eager、`STOCK_TORCH_COMPILE`、`DYNAMO_TRACE_ONCE` 还是 `VLLM_COMPILE`？
4. 计算图是在 FX 层切分、Inductor 分区，还是走了 breakable CUDA Graph？
5. 这一步经 `CudaGraphManager.dispatch` 后到底落在了 `FULL`、`PIECEWISE` 还是 `NONE`？
6. 它为什么命中了这张 descriptor（或为什么被 `_is_compatible` 拒绝）？
7. 持久输入、持久输出与锁定后的 workspace 的地址和生命周期是否全部成立？
8. 稳定态的收益是否抵得过冷启动时间、padding 浪费以及被压缩的 KV Cache 显存？

## 8.25 源码索引

下面按主题汇总本章核验过的源码与测试入口（全部对应 revision `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`）。复核时优先按“文件路径 + 符号名”定位，避免依赖易漂移的行号。

### 配置与模式

这一组入口决定异步深度、优化级别、编译模式、平台默认网格与自动降级规则：

- [源码] `vllm/config/vllm.py` - `OPTIMIZATION_LEVEL_TO_CONFIG`、`VllmConfig.max_concurrent_batches`、`VllmConfig._set_cudagraph_sizes`、`VllmConfig._split_cudagraph_capture_sizes`、`VllmConfig._disable_cudagraphs_for_stock_torch_compile`、`VllmConfig.use_cumem_cudagraph_pool`
- [源码] `vllm/config/scheduler.py` - `SchedulerConfig.async_scheduling`、`SchedulerConfig.async_scheduling_depth`、`SchedulerConfig.get_scheduler_cls`
- [源码] `vllm/config/compilation.py` - `CompilationMode`、`CUDAGraphMode`、`CUDAGraphCaptureDefaults`、`CompilationConfig`、`decode_cudagraph_capture_shapes`、`prefill_cudagraph_capture_grid`、`decode_cudagraph_capture_grid`、`resolve_cudagraph_mode_and_sizes`、`CUDAGraphMode.without_piecewise`
- [源码] `vllm/platforms/interface.py` - `Platform.get_cudagraph_capture_defaults`、`Platform.get_prefill_cudagraph_capture_grid`、`Platform.get_decode_cudagraph_capture_grid`
- [源码] `vllm/platforms/cuda.py` - `CudaPlatform.get_cudagraph_capture_defaults`
- [源码] `vllm/config/parallel.py` - `ParallelConfig.use_sequence_parallel_moe`
- [源码] `vllm/envs.py` - `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS`

### 异步调度与输出

这一组入口实现多批次队列、占位账本、过期输出结算、异步 D2H 拷贝与暂存写入：

- [源码] `vllm/v1/core/sched/async_scheduler.py` - `AsyncScheduler`、`AsyncScheduler._update_after_schedule`
- [源码] `vllm/v1/core/sched/scheduler.py` - `Scheduler._min_in_flight_output_tokens`、`Scheduler._preempt_request`、`Scheduler.update_from_output`、`Scheduler._update_request_with_output`、`Scheduler._handle_stopped_request`、`Scheduler._free_encoder_inputs`
- [源码] `vllm/v1/engine/core.py` - `EngineCore.step`、`EngineCore.step_with_batch_queue`（`batch_queue_size`、`deferred_step`）
- [源码] `vllm/v1/worker/gpu/async_utils.py` - `AsyncOutput`、`StepTimingCollector`、`async_copy_to_np`
- [源码] `vllm/v1/worker/gpu/buffer_utils.py` - `StagedWriteTensor`、`UvaBuffer`、`UvaBufferPool`、`copy_to_uva`
- [源码] `vllm/v1/worker/gpu/states.py` - `RequestState.apply_staged_writes`

### 编译

这一组入口负责装饰器注入、跳过 guard、FX 切图、分段预编译与源码感知缓存：

- [源码] `vllm/compilation/decorators.py` - `support_torch_compile`、`_support_torch_compile`
- [源码] `vllm/compilation/wrapper.py` - `TorchCompileWithNoGuardsWrapper`、`compile_model_with_stock_torch`、`remove_bytecode_hooks`
- [源码] `vllm/compilation/backends.py` - `VllmBackend`、`split_graph`、`PiecewiseCompileInterpreter`、`wrap_with_cudagraph_if_needed`
- [源码] `vllm/compilation/piecewise_backend.py` - `PiecewiseBackend`、`compile_all_ranges`、`load_all_ranges`、`_find_range_for_shape`
- [源码] `vllm/compilation/caching.py` - `aot_compile_hash_factors`

### CUDA Graph 与显存评估

这一组入口负责上下文传递、通用图包装、候选表构建、捕获重放与显存估算：

- [源码] `vllm/forward_context.py` - `BatchDescriptor`、`ForwardContext`、`set_forward_context`
- [源码] `vllm/compilation/cuda_graph.py` - `CUDAGraphStat`、`CUDAGraphLogging`、`CUDAGraphWrapper`
- [源码] `vllm/v1/attention/backend.py` - `AttentionCGSupport`
- [源码] `vllm/v1/worker/gpu/cudagraph_utils.py` - `BatchExecutionDescriptor`、`_is_compatible`、`CudaGraphManager`、`ModelCudaGraphManager`（`intermediate_tensor_rows`）、`profile_cudagraph_memory`
- [源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.initialize_kv_cache`、`GPUModelRunner.execute_model`、`GPUModelRunner.capture_model`、`GPUModelRunner.profile_cudagraph_memory`、`GPUModelRunner.gather_batch_req_state`
- [源码] `vllm/v1/worker/gpu/ubatch_utils.py` - `UBatchRunner`、`maybe_build_ubatch_runner`；`vllm/v1/worker/gpu/dp_utils.py` - `dispatch_cg_and_sync_dp`
- [源码] `vllm/v1/worker/gpu_worker.py` - `Worker.determine_available_memory`、`Worker.compile_or_warm_up_model`
- [源码] `vllm/v1/worker/utils.py` - `request_memory`、`is_uniform_query_len`、`get_uniform_decode_token_count`

### 关键测试

这些上游测试直接锁定了本章讲解的各项契约：

- [测试] `tests/test_config.py` - `test_async_scheduling_depth_sets_concurrent_batches`、`test_async_scheduling_depth_below_two_is_rejected`、`test_resolve_cudagraph_mode_uses_loaded_piecewise_provider`
- [测试] `tests/compile/test_config.py` - `test_sm100_capture_defaults_are_cuda_only`
- [测试] `tests/compile/test_decorator.py` - 编译装饰器与运行时模式测试
- [测试] `tests/v1/core/test_async_scheduler.py` - `test_no_steps_past_max_tokens_with_deep_batch_queue`、`test_kv_pressure_preemption_with_inflight_output`
- [测试] `tests/v1/core/test_scheduler.py` - `test_async_scheduling_pp_allows_rescheduling_with_output_placeholders`、`test_free_encoder_inputs_respects_unconfirmed_placeholders`
- [测试] `tests/v1/fault_tolerance/test_engine_core_sentinel.py` - `test_drain_batch_queue_clears_deferred_step`
- [测试] `tests/v1/cudagraph/test_cudagraph_dispatch.py` - `TestCUDAGraphWrapper`、`test_capture_replay_bypass_logic`
- [测试] `tests/v1/cudagraph/test_cudagraph_manager.py` - `test_decode_capture_sizes_are_request_counts`、`test_uniform_decode_pads_up_to_full_graph`、`test_cudagraph_candidates_skip_sizes_exceeding_max_model_len`
- [测试] `tests/v1/worker/test_gpu_model_runner_v2_cudagraph_profiling.py` - `test_profile_cudagraph_memory_samples_and_extrapolates`、`test_profile_cudagraph_memory_frees_throwaway_pool`

本机当前无可用 NVIDIA CUDA 运行环境，因此本章保持 `status: draft` 与 `runtime_verified: false`：源码核对、图示和纯 Python 契约测试已完成，真实 GPU capture/replay、显存与 profiler 数据仍需按实验协议在目标硬件上实测复核。

## 第一遍自检

先合上正文用自己的话回答下面三个问题，再展开参考线索；前面的源码追踪练习留给第二遍精读。

1. 关闭 `torch.compile` 是否足以证明某一步没有 CUDA Graph replay？
2. 新建一个 shape 完全相同的 tensor 后，能否直接复用之前捕获好的 CUDA Graph？
3. 看到代码里写了 `non_block=True` 和 `Future`，就能断言两步 GPU 计算已经并行了吗？

<details>
<summary>答题线索</summary>

1. 不能。`CompilationMode` 与 `CUDAGraphMode` 是两条独立配置轴（例如 FULL 图和 breakable piecewise 图都不必依赖 `torch.compile`），必须看该步最终 dispatch 出的运行时图模式。
2. 不能。CUDA Graph 绑定的是捕获时的显存地址及其他 descriptor/stream 契约；正确做法是把每轮新数据写进同一个持久输入缓冲区的前缀。
3. 不能。`Future` 可能立刻被等待，也可能因结构化输出依赖（`deferred_step`）或队列已满而阻塞；真正是否重叠要看依赖关系、stream、队列深度与实际时间线。

</details>
