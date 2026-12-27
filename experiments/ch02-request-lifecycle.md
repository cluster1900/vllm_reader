# 第 02 章请求生命周期实验记录

日期：2026-12-25

## 目标

在没有 PyTorch、CUDA 和可运行 vLLM 环境的机器上，用依赖为零的教学模拟器验证第
02 章最关键的对象边界和生命周期不变量。

本实验不验证 vLLM 性能，也不声称执行了真实 GPU 路径。

## 环境

```text
OS: Linux 6.12.120+
Architecture: x86_64
Python: 3.12.3
PyTorch: not executed
CUDA: unavailable
vLLM source commit: 0219e1a3ead00322fb63023ee511f4b0e7c22d5a
```

## 命令

```bash
python3 examples/ch02_request_lifecycle.py
python3 -m unittest tests/test_ch02_request_lifecycle.py
```

## 观察结果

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

```text
............
----------------------------------------------------------------------
Ran 12 tests in 0.003s

OK
```

## 验证的不变量

| 不变量 | 验证方式 |
|---|---|
| 离线路径循环 step 直到全部完成，且按内部提交顺序返回 | 两个不同输出长度请求均得到 final output，乱序外部 ID 仍按提交顺序交付 |
| 在线路径交付增量 token | 连续三个 tick 分别得到“它”“让”“推理” |
| Core 使用内部 ID，用户看到外部 ID | abort 使用 internal ID，输出仍为 `chatcmpl-2`，重复外部 ID 互不冲突 |
| 前端先注册本地状态 | 包装 `core.add_request`，在进入后端提交瞬间断言前端 `output_processor.states` 已包含该 internal ID |
| 窗口与输出上限按入口/执行两层边界生效 | prompt 超过或占满窗口时拒绝；留有空间时接收大 `max_tokens`，并在剩余窗口或请求上限先到达时停止 |

## 与真实源码的对应关系

| 教学模拟器 | 当前 vLLM 源码 |
|---|---|
| `Renderer.render` | `BaseRenderer.render_cmpl` / `render_chat` |
| `InputProcessor.process` | `InputProcessor.process_inputs` |
| `EngineCoreRequest` | `vllm/v1/engine/__init__.py::EngineCoreRequest` |
| `CoreRequestState` | `vllm/v1/request.py::Request` |
| `EngineCore.schedule` | `Scheduler.schedule` |
| `EngineCore.execute_model` | `Executor.execute_model` |
| `EngineCore.update_from_output` | `Scheduler.update_from_output` |
| `OutputProcessor.process` | `OutputProcessor.process_outputs` |

## 限制

- 没有真实 tokenizer、model forward、KV Cache、ZMQ 或 GPU。
- 调度器固定每请求每 step 一个 token，不模拟 token budget 和 preemption。
- abort 是确定性顺序，不模拟 GPU forward 与取消的真实竞争。
- 在线 collector 使用简化 deque，不模拟 vLLM 的 DELTA 合并实现。

真实动态验证需要 NVIDIA GPU 环境，至少覆盖 offline in-process、online
`AsyncMPClient`、单 rank `UniProcExecutor` 和多 rank `MultiprocExecutor` 四种组合。
