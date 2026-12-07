# 第 08 章实验：异步执行、编译与 CUDA Graph

本实验绑定 vLLM commit `04493a58325153c58b373ef0546ddc87a6ef036a`。目标不是只找一个最快
开关，而是分别测量调度重叠、编译、CUDA Graph、padding 和显存容量的影响。下文的 CPU 契约程序与
单元测试已可在无 GPU 环境运行；GPU 实验步骤与结果模板属于待执行方案，不表示已在真实 GPU 上运行。

## A. 无 GPU 契约实验

```bash
python3 examples/ch08_async_compile_graph.py
python3 -m unittest tests.test_ch08_async_compile_graph -v
```

确认 placeholder、stale output、配置模式、runtime mode、自动降级与报错、padding、fallback、稳定地址和 cache key。

## B. 环境记录

```text
source commit:
reader commit / dirty diff:
date:
GPU / driver / CUDA / PyTorch / vLLM:
model revision / dtype / quantization:
TP / PP / DP / EP / DBO:
runner: GPUModelRunner
optimization_level:
final CompilationConfig:
attention backend and AttentionCGSupport:
enable_extensible_kv_cache:
async_scheduling / async_scheduling_depth / max_concurrent_batches:
max_num_seqs / max_num_batched_tokens:
prefill_cudagraph_capture_token_sizes / decode_cudagraph_capture_request_sizes / compile sizes / compile ranges:
```

必须记录最终解析后的配置及日志中的自动降级，不只记录命令行输入。特别要标明是否启用了
`enable_extensible_kv_cache`：启用时 `profile_cudagraph_memory()` 返回 `0`，KV 块数是在 warmup 与
graph 捕获完成后按实测显存通过 `extend_kv_cache` 最终确定的，与固定分配路径的预扣模型不同。

## C. 四组执行模式（对应正文 8.21 实验 A）

至少比较与正文 8.21 对齐的四组配置：

```text
A0: compile NONE,         cudagraph NONE
A1: compile VLLM_COMPILE, cudagraph NONE
A2: compile VLLM_COMPILE, cudagraph PIECEWISE
A3: compile VLLM_COMPILE, cudagraph FULL_AND_PIECEWISE
```

每组先冷缓存启动，再热缓存启动；完成固定 warmup 后再测稳定态。若启用了 `enable_extensible_kv_cache`，
需把 `applied estimate = 0` 与 warmup/capture 后的实测 KV block 数分开记录，避免与固定分配路径直接混比。报告：

```text
startup total / compile / capture
graph memory / KV blocks / peak memory
enable_extensible_kv_cache / VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS / applied estimate
request throughput / output token throughput
TTFT p50/p95/p99
TPOT p50/p95/p99
CPU schedule+prepare time
GPU forward and sample event time
FULL / PIECEWISE / NONE frequency
padding tokens and ratio
token/logprob correctness
```

## D. Shape 与 dispatch

构造小、中、大并发以及不同 prompt/decode 比例，收集 `CUDAGraphStat`。对每种 runtime batch 记录：

```text
actual num_tokens / num_reqs / query length
padded num_tokens / padded num_reqs
uniform decode
LoRA case / microbatch count
selected runtime mode
fallback reason
```

改变 capture sizes 后重复实验。命中率、padding、capture 时间和 graph memory 必须一起比较。

## E. Async scheduling（含深度对比）

用完全相同的请求 arrival trace 对比三组配置：`async_scheduling=false`、`async_scheduling=true` 且
`async_scheduling_depth=2`（默认），以及 `async_scheduling=true` 且 `async_scheduling_depth=3`（验证加深队列在主机往返较长或小 batch 投机解码下的收益与风险）。除吞吐和延迟外，记录：

```text
async_scheduling_depth / max_concurrent_batches
batch queue depth over time
in-flight batches and tokens
num_output_placeholders / num_output_placeholder_steps per request
preemptions with in-flight output
stale outputs
confirmed boundary
structured-output deferred samples
```

逐 token 比较输出。对于非 greedy sampling，固定 seed 并说明是否允许调度差异影响随机流。

## F. Nsight Systems / profiler 标注

时间线至少区分：

```text
EngineCore schedule
Worker request-state update
input and attention metadata preparation
H2D copy stream
model forward
sampler
D2H copy stream
copy event synchronize
scheduler update
```

检查 eager launch 序列与 graph replay、CPU 空洞、stream wait、意外 synchronize 和 graph fallback。

## G. 功能组合对照

在同一模型与同一 `GPUModelRunner` 上改变功能组合（DBO、LoRA、speculative decoding 等）时做性能对比。
记录各自 descriptor、capture 数量和最终 runtime mode。若某个组合自动降级、禁用 async 或不支持某功能，将其列为能力差异，不把结果当同条件性能对比。

## H. 结果模板

```text
experiment id:
environment:
workload and arrival trace:
requested config:
resolved config:
cold/warm cache:

startup:
steady latency/throughput:
CPU/GPU timing:
graph mode and padding distribution:
memory/KV capacity:
correctness:
fallbacks/warnings:
interpretation:
limitations:
```

本机当前无可用 vLLM NVIDIA GPU runtime，因此只完成了 CPU 契约测试和可复现实验设计；任何真实
CUDA Graph 性能数字必须在目标 GPU 环境补录。
