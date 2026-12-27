# 第 03 章实验记录：EngineCore 控制流模型

本记录仅验证不依赖 GPU 的纯 Python 教学程序与单元测试；真实 vLLM GPU / 多进程运行时路径尚未执行，因此第 03 章保持 `draft`。

- Source commit: `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`
- Date: `2026-12-25`
- Hardware: `x86_64` CPU（无可用 GPU）
- OS / driver / CUDA / Python / PyTorch: Linux 6.12.120+ / 无 GPU 驱动 / CUDA 不可用 / Python 3.12.3 / PyTorch 未执行
- vLLM install mode: 仅静态只读读取同级 `../vllm`
- Model: 纯 Python 标准库教学模型（无模型权重）
- Status: CPU 教学实验与 8 个单元测试已验证；真实 GPU 与在线多进程运行路径待验证

## 目的

在没有 CUDA、PyTorch 和真实模型权重的环境中，验证第 03 章依赖的控制流不变量：

1. client 选择由 multiprocessing 与 asyncio 两个维度共同决定；
2. 普通 `step()` 虽以 `non_block=True` 发起执行，仍在同一次调用中等待 Future；
3. batch queue 先填充、后按 FIFO 结算，使多个 batch 同时在途；
4. 模型执行期间到达的 abort 必须在 `update_from_output` 之前生效；
5. `keep` pause 冻结调度，resume 后请求继续；
6. executor failure 是进程级致命事件，零秒 shutdown 则立即 abort。

## Command

```bash
python3 examples/ch03_engine_core_loop.py
python3 -m unittest tests/test_ch03_engine_core_loop.py
```

## Expected observation

- 演示程序输出 4 个 tick：第 1 轮（`tick=0`）只提交 batch 返回 `None`；第 2、3 轮边提交新批边按 FIFO 结算旧批；第 4 轮不再提交工作，仅排空队列并产出 `finish_reason='length'`。
- `tests/test_ch03_engine_core_loop.py` 中 8 个单元测试全部通过。

## Actual observation

```text
tick=0 launched=True queue=1 outputs=None
tick=1 launched=True queue=1 outputs=(EngineCoreOutput(request_id='req-0', token_ids=(100,), finish_reason=None),)
tick=2 launched=True queue=1 outputs=(EngineCoreOutput(request_id='req-0', token_ids=(101,), finish_reason=None),)
tick=3 launched=False queue=0 outputs=(EngineCoreOutput(request_id='req-0', token_ids=(102,), finish_reason='length'),)
```

`python3 -m unittest tests/test_ch03_engine_core_loop.py`：8 个测试全部通过（`OK`）。

## 与上游源码的对应关系

| 教学模型 | 上游源码 |
|---|---|
| `select_client` | `EngineCoreClient.make_client` |
| `TeachingEngineCore.step` | `EngineCore.step` |
| `step_with_batch_queue` | `EngineCore.step_with_batch_queue` |
| `aborts_queue` | `EngineCore.aborts_queue` / `_process_aborts_queue` |
| `TeachingEngineCoreProc.run_once` | `EngineCoreProc.run_busy_loop` 的一次迭代 |
| `MessageType` | `EngineCoreRequestType` |
| `ShutdownState` | `EngineShutdownState` |

## Conclusion

上述 6 条控制流不变量均已通过纯 CPU 教学程序与单元测试复现验证。

## Limitations

- **未覆盖的机制**：教学模型未模拟真实 Scheduler 的 token budget、KV block、structured output（含 `deferred_step`）、PP 空槽准入（`_wait_for_new_request`）、推测解码、DP wave、ZMQ 序列化、CUDA stream 与 collective，只验证控制流顺序，不代表性能。
- **待执行的 GPU / 在线验证清单**：
  - 在真实 NVIDIA GPU 上采集 Future、CUDA stream 与 `batch_queue` 时间线。
  - 启动真实在线服务，验证 `SIGTERM`/`SIGINT` 退出排空、ZMQ 两跳通信、`/health_generate` 与 `EngineDeadError` 传播。
