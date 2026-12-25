# 章节源码映射

本文件回答“十章是否与当前代码一一对应”。映射基线为
`0219e1a3ead00322fb63023ee511f4b0e7c22d5a`（vLLM `main`，2026-12-25 升级；前一基线 `04493a58`），机器可读版本见
`meta/chapter-source-map.json`。

这里的“一一对应”不是指一章只能对应一个文件，而是指：每章有清楚且互不混淆的
核心问题、主实现入口和扩展边界；相邻章节可以共享调用链，但不能重复承担同一层的
完整解释责任。

| 章 | 教学责任 | 当前源码主锚点 | 明确边界 |
|---|---|---|---|
| 01 | 建立自回归推理、prefill/decode、KV 与 sampling 基础 | `vllm/model_executor/models/llama.py`、`vllm/model_executor/layers/attention/attention.py`、`vllm/sampling_params.py`、GPU `Sampler`、`apply_top_k_top_p_triton`、`PenaltiesState` | 只建立模型计算与采样直觉，不解释服务调度 |
| 02 | 给出离线/在线请求的端到端地图 | `vllm/entrypoints/llm.py`、offline utils、`BaseRenderer`/`OnlineRenderer`、`OpenAIServingChat`、`AsyncLLM`、core client、输入/输出处理器（含 `packed_logprobs`） | ZMQ 多进程是在线主线；单 rank `UniProcExecutor` 的 Worker 位于 EngineCore 进程；Decisions / System One 作为协议面扩展入口简述，不喧宾夺主 |
| 03 | 解释 Engine 门面、client、EngineCore 生命周期和 IPC | `LLMEngine`、`EngineCoreClient`、`EngineCore`、`EngineCoreProc`、`EngineCoreActor`、`plan_kv_cache`、`_reject_add`、`ThreadedWatchDog`、`/health_generate` | 不展开 Scheduler 算法和 GPU tensor 构造；`max_concurrent_batches` 随 `PP + async_scheduling_depth - 1` 扩展 |
| 04 | 解释 token 级调度与 Continuous Batching | `Scheduler`、`AsyncScheduler`、`SchedulerOutput`、`RequestQueue`、`Request`、`PrefillHold`、`PPMicrobatchCap` | 负责“算谁、算多少”，不负责 kernel 如何计算；覆盖 `async_scheduling_depth`、`async_kv_waiting` 与缓存感知准入 |
| 05 | 解释 KV 规格、启动容量和 block 生命周期 | 两轴模型（物理布局 `KVCacheSpec`/`KVCacheLayout` + 策略 `ManagerConfig` → `KVCacheLayerConfig` → `KVCacheGroup`）、`plan_kv_cache`、`CacheConfig.DEFAULT_BLOCK_SIZE`、`ExtensibleKVCache`、`KVCacheConfigBuilder`、`Worker.determine_available_memory`、`KVCacheManager`、`BlockPool`、coordinator、single-type managers（含 HiSparse 三层与 `SparseSlidingWindowManager`） | 常规命中以完整 block 为主；混合 KV 支持条件化 partial-tail 命中、CoW 与 Mamba detached prefill checkpoint；不展开 kernel 寻址 |
| 06 | 解释 block table、slot mapping、ragged metadata 到 attention backend/kernel 的寻址与执行契约 | `Attention` 与 unified ops、backend interface/registry/selector（含 `supports_head_size_v`）、CUDA platform、`BlockTables`、`UvaBufferPool`/`StagedWriteTensor`、`FlashAttentionBackend`、ROCm `PagedAttention` helper | 历史 PagedAttention kernel 与当前实际 backend 必须分开；FlashAttention 等实现可直接消费分页 KV |
| 07 | 解释 SchedulerOutput 如何成为 GPU forward 和采样结果 | UniProc/Multiproc Executor、WorkerWrapper/GPU Worker、`PPTransport`、model registry/loader、`GPUModelRunner`、`Sampler` 与 outputs、`init_speculator` / XPress / FLy（归一化熵） | unique reply 不等于单 rank 执行；V1 Engine 与 Runner 世代是两个维度，当前 GPU 路径统一使用 `GPUModelRunner` |
| 08 | 解释异步调度、compile 和 CUDA Graph 的开销优化 | `AsyncScheduler`、EngineCore batch queue（`deferred_step`）、compile decorator/backend/ranges/cache、`CUDAGraphWrapper`、`CudaGraphManager`、`CUDAGraphCaptureDefaults` | batch queue 与 async scheduler 分开；配置模式与 runtime mode 分开；`torch.compile` 与 CUDA Graph 分层讲；平台钩子决定默认 capture grid |
| 09 | 解释 TP/PP/DP/EP/PCP/DCP 拓扑、group、ownership 和通信恢复语义 | `ParallelConfig`、`vllm/distributed/parallel_state.py`、TP linear、PP `PPTransport`/`CopyEngineTransport`/`NcclTransport`、DP client/coordinator/`PrefillHold`、`MoERunner`/`mooncake_ep`、Elastic EP、`PCPManager`、`gpu/cp_utils.py`、DCP ops、MP/Ray executors | 当前 worker `world_size=TP×PP×PCP`，DCP 按全局 rank 排序且不扩进程；EP 展平 DP×PCP×TP，`all2all_backend` 默认 `"auto"`；Ray 使用 `RayExecutorV2` |
| 10 | 建立可复现的 benchmark、metrics、profiling、归因与回归方法 | latency/throughput/serve/forward/startup benchmark、warmup `cache_salt` 隔离、datasets、sweep/Pareto、V1 metrics、`IterationTimer`、`ScheduledWorkload`/`QueuedWorkload`、`ProfilerConfig`、组件微基准 | 客户端与内部计时边界分开；性能结论必须绑定 workload、噪声、配置和正确性验证 |

## 审计修正

本轮对原始十章设想做了以下结构性修正：

1. 将单独的 Continuous Batch 章并入 Scheduler，因为当前 V1 Scheduler 以统一的
   token budget 在每个 step 同时推进 prefill/decode，请求动态进出正是调度主循环。
2. 新增 vLLM 全景章，否则不熟悉 LLM 的读者会在 Engine、Scheduler、Worker 和
   Attention 之间失去端到端位置感。
3. 将 Worker 扩展为 Executor、Worker、Model Runner 与 Sampler 的完整执行栈，匹配
   当前代码的真实分层。
4. 将 CUDA Graph 章扩展为异步调度、`torch.compile` 与 CUDA Graph，避免把三种不同
   优化机制混成一个概念。
5. 将 Multi GPU 扩展为 TP/PP/DP/EP/PCP/DCP 和 executor backend，因为当前
   `ParallelConfig` 已经不只是传统 TP。
6. 修正“prefix cache 只复用完整 block”的绝对表述：常规契约仍以完整 block 为主，
   但当前混合 KV 实现已有细粒度 partial-tail entry、命中和 copy-on-write。
7. 修正“PagedAttention 是单一当前 kernel/统一类”的表述：分页 KV 是跨 backend 的地址
   契约；当前 FlashAttention 直接接收 block table，而 `ops/paged_attn.py` helper 的当前
   Python 调用集中在 ROCm attention 路径。
8. 修正“Worker 直接等于模型执行”和“V1 Engine 必然使用 MRV1”的表述：Executor 向所有
   rank 广播执行命令但通常只读取一个 output rank 的回复；GPU Worker 在分布式初始化和显存
   快照后构造 Runner（#63373 之后只有 MRV2），model registry 与 checkpoint loader 还是两个独立选择维度。
9. 修正“异步调度、batch queue 和异步 D2H 是同一机制”的表述：PP 也会启用 batch queue；
   `AsyncScheduler` 通过 output placeholder 表示未确认进度；MRV2 `AsyncOutput` 则在独立 copy
   stream 上搬运结果，三者的状态与同步边界不同。
10. 修正“FULL_AND_PIECEWISE 是运行时 graph mode”的表述：它与 FULL_DECODE_ONLY 是复合配置；
    `ForwardContext` 中合法 runtime mode 只有 NONE、PIECEWISE 和 FULL，最终模式还会受 attention
    backend、shape、LoRA、cascade、encoder、DP/DBO 等条件影响。
11. 修正“worker world size 永远等于 TP×PP”的表述：当前 `ParallelConfig` 的实际赋值包含
    PCP，即 TP×PP×PCP；跨 DP 总 worker 数再乘 DP，DCP 则复用已有 ranks，不增加进程。
12. 修正“MoE EP 仍把单个 expert 按 TP 切分”的表述：当前 EP 模式把 DP×PCP×TP 展平为
    EP size，让每个设备拥有完整 experts；route 后通过 dispatch、local compute、combine 恢复
    token 语义。
13. 修正 expert placement 注释中的余数归属：`determine_expert_map` 的实际代码把不能整除的
    experts 分给前面的 ranks，而不是 docstring 所称的最后 ranks。
14. 明确 PCP 与 DCP 不是同一功能：PCP 增加 worker 并切 prefill chunks；DCP 复用 ranks 切
    decode context，partial attention 必须用 LSE 权重合并，不能直接平均。
15. 修正“TTFT 包含客户端并发队列”的表述：当前 `bench serve` 在获得 semaphore 后才记录
    request `start_time`，TTFT/E2EL 从请求函数内 HTTP 调用前的计时点计算，不能当作网卡实际
    发包时刻；semaphore 等待单独写入
    `client_queue_time`，但仍影响整个 benchmark duration 与完成吞吐。
16. 修正“ITL 与 TPOT 是同一指标”的表述：ITL 是流式事件间隔样本，长请求贡献更多样本；
    TPOT 是每请求的 `(E2EL-TTFT)/(output_tokens-1)`，二者权重和 backend chunk 语义不同。
17. 修正“日志 prompt throughput 等于业务输入吞吐”的表述：`LoggingStatLogger` 只统计本地
    computed prompt tokens，排除 local prefix hit 和 external KV transfer；serve benchmark 的
    input token throughput 则按成功请求的业务输入计数。
18. 补充 sweep 工具的资源计数边界：当前 Pareto GPU 推导使用 TP×PP×DP，未包含 PCP；含
    PCP 的实验应显式提供 GPU count，不能直接套用默认推导。

## 复查命令

```bash
python3 scripts/check_book.py
```

校验脚本会检查上游 HEAD、十章 frontmatter、映射文件中的源码路径和关键符号。它能
发现结构漂移，但无法证明章节中的控制流解释和性能结论正确；这些仍需测试和实验。


## 本轮复核补充

- 02：`vllm/entrypoints/common/offline.py` 的 `_add_request` 与 `_run_engine` 共同解释提交顺序。
- 03：`vllm/v1/engine/core.py` 的 `_pause_complete`、`has_work`、`_reset_caches` 解释暂停、通信和保留 KV 的不同边界。
- 07/08：`vllm/v1/worker/gpu/buffer_utils.py` 的 `UvaBuffer`、`UvaBufferPool.copy_to_uva` 与 `StagedWriteTensor` 区分映射访问和 H2D 拷贝。

- 08：将泛称 `test_profile_cudagraph_memory` 替换为实际测试 `test_profile_cudagraph_memory_samples_and_extrapolates` 与 `test_profile_cudagraph_memory_frees_throwaway_pool`，位于 `tests/v1/worker/test_gpu_model_runner_v2_cudagraph_profiling.py`。定义引用由 AST 按完整名称检查，不再仅匹配前缀。

## 2026-10-08 核对补充

- 01：`vllm/v1/kv_cache_interface.py` 的 `AttentionSpec`、`MLAAttentionSpec` 区分普通 K/V
  容量公式与 MLA 的实际缓存表示。
- 06：`vllm/v1/worker/gpu/buffer_utils.py` 的 `StagedWriteTensor.apply_write` 区分通过
  UVA 读取写入元数据与通过 H2D 搬运写入内容；多 group 时由 `FusedStagedWriter.apply`
  合并写入，入口见 `BlockTables.apply_staged_writes`。
- 07/08：`vllm/envs.py` 的 `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` 默认值为 `1`，
  与 `Worker.determine_available_memory` 中是否应用估算的分支一起阅读。
- 09：`vllm/v1/worker/gpu/model_runner.py` 的 `GPUModelRunner.sample` 包含 TP batch-sharded
  sampling；Executor 的唯一回复 rank 不等于唯一计算 rank。

这些补充不改变各章范围。完整问题、证据与验证记录见
[全项目文档复核](full-document-review-2026-10-08.md)。

## v0.31.0 升级锚点（2026-10-18）

- 01：`vllm/v1/worker/gpu/sample/logits_processor/interface.py` 的 `LogitsContext`、`LogitsProcessor`；`vllm/v1/engine/input_processor.py` 的 Runner 专属参数校验。
- 02：`vllm/v1/engine/admission_control.py` 的 `SharedAdmissionStats`；请求计数共享不等于 token 计数共享。
- 03：`vllm/v1/engine/core.py` 的 `_initialize_effective_attention_block_size`、`release_kv_cache_memory` 与 pause 失败传播。
- 04：`vllm/config/scheduler.py` 的 `max_num_active_seqs`、`long_prefill_token_threshold_adaptive`，以及 Scheduler 的单请求 cap 豁免与安全回收重试。
- 05：`vllm/v1/core/kv_cache_coordinator.py` 的 `get_replay_boundaries`、多 pool reset；`vllm/v1/core/single_type_kv_cache_manager.py` 的 `HiSparseSourceManager`。
- 06：`vllm/v1/worker/gpu/buffer_utils.py` 的 `NonUvaBuffer`、`UvaBufferPool`；DCP 属性逐 cache group 使用。

- 07：Runner 选择与 sampling/aux-output 更新；正确性测试迁移至 `tests/basic_correctness/models/test_basic_correctness.py`。
- 08：`vllm/config/compilation.py` 的 `CUDAGraphMode.without_piecewise` 与 loaded piecewise provider 测试。

- 09：`vllm/v1/worker/cp_utils.py` 的 dummy-context helpers 取代已删除的旧 shard-count 导航；`PCPManager.replicated_requests` 标出短 prefill 分支。
- 10：profiler 类和 factory 移至 `vllm/profiler/wrapper.py`；SSE Responses adapter 位于 `vllm/benchmarks/lib/endpoint_request_func.py`。

逐章影响结论、精确源码依据与未运行范围见 [升级复核](upgrade-v0.31.0-2026-10-18/README.md)。


## v0.32.0 升级锚点（2026-10-19）

- 01：`SamplingParams.prompt_logprob_token_ids` 改为逐行二维输入；Triton 与 PyTorch 的 top-k 并列边界分别解释。
- 02：OfflineInferenceMixin 移至 `vllm/entrypoints/common/offline.py`，不是删除 API；`get_max_tokens` 与 `check_stop` 分别说明入口上限和执行停止；输出多 token stop 裁剪保持字段对齐。
- 03：初始化期间 shutdown 标志、all/consensus utility、bind endpoint 与可选 tensor arena；源码默认 False 与发布摘要差异明确记录。
- 04–06：重新核对暂停 drain、KV replay、manager/kernel block 坐标，以及移除 cascade 后的兼容字段；不保留已经消失的符号锚点。
- 07–09：compile SP/AsyncTP pass 移除不等于 model-level SP 移除；MRV2 stock compile、GPU n-gram、Elastic EP 与 PCP+PP 门控重新核对。
- 10：sweep warmup 与失败结果分离；profile session 迭代边界与前端 CPU trace 分开；KV fetch stage/cache source 指标说明。

十章结论、逐文件差异和本次验证范围见[升级复核](upgrade-v0.32.0-2026-10-19/README.md)。


## 2026-11-10 补写：Elastic EP 与 Decisions / System One

- 02：增补 `vllm/entrypoints/openai/decisions/`（`OpenAIServingDecisions`、`/v1/decisions`）与 `vllm/entrypoints/generate/structured_decisions/`（`/v1/systemone`）；注册入口见 `vllm/entrypoints/launchers/api_server/routers.py`。
- 09：增补 `vllm/entrypoints/serve/elastic_ep/api_router.py`、`middleware.py`，以及 `vllm/distributed/elastic_ep/elastic_state.py`、`elastic_execute.py`（`external_elastic_ep.py` 已有）；Engine 侧 `reinitialize_distributed` / `commit_prepared_elastic_ep` 与 `AsyncLLM.scale_elastic_ep`。

这些补充不改变各章原有范围。详细依据见 [meta note](upgrade-main-05caae03-2026-11-10/b8-elastic-ep-decisions.md)。

## 2026-11-10 main `05caae03` 锚点（第 05 章）

- 05：`vllm/config/cache.py` 的 `CacheConfig.DEFAULT_BLOCK_SIZE`（配置默认 64）与 `enable_extensible_kv_cache`；`vllm/platforms/interface.py` 的 `update_block_size_for_backend`；`vllm/config/vllm.py` 的 `_resolve_extensible_kv_cache`；`vllm/v1/worker/extensible_kv_cache.py` 的 `ExtensibleKVCache` / `extend_kv_cache`；`kv_cache_planning.finalize_extensible_kv_cache`。记录见 [核对说明](upgrade-main-05caae03-2026-11-10/b7-block64-extensible-kv.md)。

## 2026-11-10 纠正：ch06 `compute_mm_prefix_ranges` 的 CPU 调用点

- 06：`vllm/v1/attention/backends/utils.py` 的 `compute_mm_prefix_ranges`；GPU 的 `vllm/v1/worker/gpu/model_states/default.py` 与 CPU 的 `vllm/v1/worker/cpu/model_states/default.py` 的 `DefaultModelState.prepare_attn` 均调用（CPU 调用在 `:135` @ `05caae03`）。

## 2026-12-07 main `04493a58` 全书升级锚点

- 01：新增 `vllm/v1/sample/ops/topk_topp_triton.py`（`apply_top_k_top_p_triton`）、`vllm/v1/worker/gpu/sample/penalties.py`（`PenaltiesState`、`apply_penalties`）与 `tests/samplers/test_non_finite_params.py`；移除已废弃的 `has_topp_only_rows` 与零调用惩罚函数。
- 02：补充 `EngineCoreOutputs.packed_logprobs`、`vllm/v1/engine/logprobs.py`（`update_from_output`）、`vllm/renderers/types.py`（`ChatTemplateConfig`）与 `message_assembly.py`；裁减过细协议节点并纠正 `BaseRenderer` 媒体参数顺序与多后端 structured output 描述。
- 03：补充 `SchedulerConfig.async_scheduling_depth`、`EngineCore._wait_for_new_request` / `check_health_generate`、`EngineHealthState`、`DPMoEEngineCoreActor`、`kv_cache_planning.resolve_mamba_block_size` / `get_pipeline_stages`、`WorkerBase.notify_kv_cache_ready`、`ThreadedWatchDog.dump_stack` 与 `/health_generate`。
- 04：补充 `PrefillHold`（`dp_prefill_hold.py`）、`PPMicrobatchCap`（`pp_utils.py`）、`WaitingPrefillEstimator`（`prefill_utils.py`）、`Scheduler.should_schedule` / `async_kv_waiting` / `_plan_encoder_inputs` / `_free_encoder_inputs` / `_reorder_waiting_by_cached_prefix`、`Request.num_output_placeholder_steps` 与 `IterationDetails`。
- 05：移除已删除的 `FullAttentionSpec`/`SlidingWindowSpec`/`KVCacheGroupSpec`/`get_mamba_prefill_checkpoint_position`/`check_enough_kv_cache_memory`，升级为两轴模型 `KVCacheSpec` + `ManagerConfig` → `KVCacheLayerConfig` → `KVCacheGroup`（含 `KVCacheLayout`、`PrefixLookupGroup`、`get_reusable_prefix_length`、`is_mamba_prefill_checkpoint_valid`、`_check_enough_kv_cache_memory`、`can_share_block_table`、`unify_kv_cache_spec_page_size` 与各 `SingleTypeKVCacheManager` 子类）。
- 06：补充 `UvaBufferPool.copy_chunks_to_uva`、`_num_write_chunks`、`_apply_write_kernel`、`AttentionBackend.supports_head_size_v` / `supports_kv_cache_update_bypass`、`make_slot_mappings`、`BlockTables.clear_input_block_tables`、`FlashAttentionBackend._get_sm90_fa4_fp8_kv_block_size` / `_forward_with_dcp` 及 `SlidingWindowManager.sliding_window_reach`。
- 07：补充 `PPTransport`/`CopyEngineTransport`/`NcclTransport`/`AsyncIntermediateTensors`、`Worker._validate_triton`、`DraftTokensHandler` 与 `Qwen3ForCausalLM`；修正 FLy 归一化熵与 `LlamaForCausalLM` 注册路径。
- 08：补充 `async_scheduling_depth`、`CUDAGraphCaptureDefaults`、`Platform.get_cudagraph_capture_defaults`、`validate_cudagraph_capture_grid`、`num_output_placeholder_steps`、`_min_in_flight_output_tokens`、`deferred_step`、`intermediate_tensor_rows`、`_warmup_for_capture` 与 `remove_bytecode_hooks`。
- 09：从 `gpu_worker.py` 移除已迁出的 `AsyncIntermediateTensors`/`irecv_tensor_dict`/`isend_tensor_dict`，改为锚定 `vllm/distributed/pp_transport/`（`PPTransport`/`NcclTransport`/`CopyEngineTransport`/`PPBroadcast`/`CopyEngineBroadcast`/`NcclBroadcast`），并新增 `vllm/v1/worker/gpu/dp_utils.py`（7×DP `dispatch_cg_and_sync_dp`/`sync_cudagraph_and_dp_padding`）、`dp_prefill_hold.py`、`mooncake_ep.py` 与对应测试。
- 10：将弃用的 `capture_torch_profiler` 替换为 `validate_profile_prefix`，补充 `iteration_timing.py`、`iteration_workload.py`、`cache_hit_source.py`、`VllmConfig.gpu_iteration_timing`、`get_worker_rank_suffix`、`StartProfileRequest`、`build_per_request_timing_metrics`、`benchmarks/forward/main.py`、`benchmarks/startup.py` 及 `serve.py` warmup `cache_salt` 隔离锚点。

## 2026-12-25 main `0219e1a3` 全书升级锚点

- 01：`apply_top_k_top_p` / `apply_top_k_top_p_triton` 改锚定 `vllm/v1/worker/gpu/sample/`，CPU 路径改锚定 `vllm/v1/worker/cpu/topk_topp_sampler.py`。
- 03：`get_kv_cache_configs` / `get_pipeline_stages` 改为 `plan_kv_cache`；`_reject_add_while_paused` 改为 `_reject_add`；测试改为 `test_pause_or_shutdown_rejects_new_requests`。
- 05：`plan_kv_cache`；`HiSparseSourceManager` 拆成 `HiSparseHostManager` / `HiSparseHotManager` / `HiSparseDeviceManager`；补充 `SparseSlidingWindowManager`。
- 06：删除 `clear_input_block_tables`，改锚定 `get_dummy_block_tables` 与 `FastPrefillHelper`。
- 07：补充 `DraftEarlyExit.clamp_num_drafted`、`restore_for_sampling`、`get_num_tokens_for_dispatch`。
- 09：删除 `vllm/v1/worker/cp_utils.py`；DCP 拆分函数改锚定 `vllm/v1/attention/ops/dcp.py`，兼容性检查锚定 `vllm/v1/worker/gpu/cp_utils.py`。
