# 第 04 章实验记录：Token 级调度与 Continuous Batching

本记录仅验证不依赖 GPU 的纯 Python 教学程序与单元测试；真实 vLLM GPU 调度与性能路径尚未执行，因此第 04 章保持 `draft`。

- Source commit: `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`
- Date: `2026-12-25`
- Hardware: `x86_64` CPU（无可用 GPU）
- OS / driver / CUDA / Python / PyTorch: Linux 6.12.120+ / 无 GPU 驱动 / CUDA 不可用 / Python 3.12.3 / PyTorch 未执行
- vLLM install mode: 仅静态只读读取同级 `../vllm`
- Model: 纯 Python 标准库教学模型（无模型权重）
- Status: CPU 教学实验与 9 个单元测试已验证；真实 GPU 与在线延迟/吞吐验证待执行

## 目的

在没有 CUDA、PyTorch 和真实模型权重的环境中，验证第 04 章依赖的控制流不变量：

1. 新请求可以在旧请求结束前加入后续 step；
2. running 请求先消耗预算，剩余预算可接纳 waiting；
3. 长 prefill 可以切片并与普通 decode 共存；
4. scheduled token、input token 和 sequence slot 分别受限；
5. 关闭 chunked prefill 后不会绕过放不下的队首长请求；
6. KV 压力会按 FCFS 或 priority 选择 victim，并在 PRIORITY 抢占先序 victim 时维护下标不跳号、自我抢占时继续扫描后续高优请求；
7. 抢占释放 KV，并把 `num_computed_tokens` 重置为 0 后重新计算。

## Command

```bash
python3 examples/ch04_continuous_batching.py
python3 -m unittest tests/test_ch04_continuous_batching.py
```

## Expected observation & Actual observation（默认演示负载）

演示负载（对应实验 A 与第 04 章 4.11）：

```text
A: arrival=0, prompt=12, max_new=3
B: arrival=1, prompt=3,  max_new=2
C: arrival=2, prompt=2,  max_new=2

max_num_scheduled_tokens=8, long_prefill_token_threshold=6, max_num_seqs=3,
kv_capacity_tokens=64, reserve_full_prompt=False
```

实际运行 `python3 examples/ch04_continuous_batching.py` 输出：

```text
step=00 work=[A:p6] preempted=[-] running=[A] waiting=[-] kv=6/64
step=01 work=[A:p6, B:p2] preempted=[-] running=[A,B] waiting=[-] kv=14/64
step=02 work=[A:d1, B:p1, C:p2] preempted=[-] running=[A,B,C] waiting=[-] kv=18/64
step=03 work=[A:d1, B:d1, C:d1] preempted=[-] running=[-] waiting=[-] kv=0/64
```

`python3 -m unittest tests/test_ch04_continuous_batching.py`：9 个单元测试全部通过（`OK`）。

## 五组对照实验（与第 04 章 4.24 一一对应）

### 实验 A：Static vs Continuous

- **配置**：沿用默认演示负载（A/B/C，预算 8、阈值 6、`max_num_seqs=3`），对比 B、C 的首次调度步与完成步。
- **实测观察**：连续批中 A、B、C 分别在 `step 0、1、2` 首次入批，并同在 `step 3` 结束；静态批则要求 B、C 等到 A 在 `step 3` 完成后才能启动，说明连续批消除了空槽等待与队首阻塞。

### 实验 B：改变 Token Budget

- **配置**：保持 A/B/C 负载不变、置 `long_prefill_token_threshold=0`，依次将 `max_num_scheduled_tokens` 设为 `4、8、16、32`，记录 `total_steps`、`A_prefill_chunks` 与各请求 `first_scheduled_step`。
- **实测观察**：

| `max_num_scheduled_tokens` | `total_steps` | A 的 prefill 切块数 | 首次调度步 `(A, B, C)` |
|---:|---:|---:|---|
| 4 | 6 | 3 | `(0, 3, 4)` |
| 8 | 4 | 2 | `(0, 1, 2)` |
| 16 | 4 | 1 | `(0, 1, 2)` |
| 32 | 4 | 1 | `(0, 1, 2)` |

- **结论**：预算从 4 增至 8 时排空轮数与短请求首入步显著改善；超过 16 后轮数不再下降，而在真实 GPU 上更大单步反而可能拉长 decode TPOT。

### 实验 C：开关 Chunked Prefill

- **配置**：设 `max_num_scheduled_tokens=1024`、`max_num_seqs=3`、`kv_capacity_tokens=4096`，排入两长一短三个请求：`first(prompt=800, max_new=1)`、`long(prompt=800, max_new=1)`、`short(prompt=10, max_new=1)`，分别测试 `enable_chunked_prefill=False` 与 `True`。
- **实测观察**：
  - `enable_chunked_prefill=False`：step 0 仅调度 `first: 800`（剩余 224 预算闲置，`long` 放不下且 `short` 不能越过它）；step 1 调度 `long: 800, short: 10`。
  - `enable_chunked_prefill=True`：step 0 调度 `first: 800, long: 224`（用满 1024 预算）；step 1 调度 `long: 576, short: 10`。
- **注意**：关闭切片时不要让单条 prompt 超过整轮预算，否则循环无法推进（生产配置也会拦截该组合）。

### 实验 D：KV 压力与抢占

- **配置**：两个请求 `low(prompt=4, max_new=3, arrival=0, priority=5)`、`high(prompt=4, max_new=3, arrival=1, priority=0)`，设 `max_num_scheduled_tokens=20`、`max_num_seqs=2`、`kv_capacity_tokens=9`、`reserve_full_prompt=False`，分别在 `FCFS` 与 `PRIORITY` 下运行。
- **实测观察**：
  - `FCFS`：step 2 扩容超限，抢占队尾 `high`（`num_preemptions=1`、重复计算 4 token），`low` 先完、`high` 随后重算并在 5 步内完成。
  - `PRIORITY`：step 2 `low` 触发自我抢占（`num_preemptions=1`、`num_computed_tokens` 与 `kv_tokens` 归零、重复计算 5 token），主循环 `continue` 使 `high` 在 step 2 当步即继续推进；待 `high` 完成后 `low` 在 step 4 重算并结束。
  - 3 请求 PRIORITY 回归测试（`kv_capacity_tokens=12` 与 `11`）额外验证了抢占早于当前下标的 victim 时不跳过后续请求、自我抢占时当步继续推进后续高优请求。

### 实验 E：FCFS vs Priority 与饥饿观察

- **配置**：对比 `SchedulingPolicy.FCFS`（按到达顺序出队，抢占 `running[-1]`）与 `SchedulingPolicy.PRIORITY`（按 `(priority, arrival_step, request_id)` 小数字优先，抢占排序键最差的 running 请求）；进一步持续注入 `priority=0` 请求，观察低优先级请求（如 `priority=5`）在无 aging 机制下的长期等待。
- **结论**：Priority 能保护紧急请求优先入场与抗抢占，但在持续高优流量下存在低优饥饿风险。

## 与上游源码的对应关系

| 教学模型 | 上游源码 |
|---|---|
| `Request.deficit` | `num_tokens_with_spec + placeholders - num_computed_tokens` |
| `_schedule_running` | `Scheduler.schedule` 的 RUNNING 循环 |
| `_schedule_waiting` | `Scheduler.schedule` 的 WAITING 循环 |
| `_waiting_order` | `FCFSRequestQueue` / `PriorityRequestQueue` |
| `_fit_running_allocation` | `KVCacheManager.allocate_slots` + preemption retry |
| `_preempt` | `Scheduler._preempt_request` |
| `schedule` 中 computed 增量 | `Scheduler._update_after_schedule` |
| `update_from_output` | 同名上游方法的最小化版本 |

## Conclusion

第 04 章 9 个教学模型单元测试与 A–E 五组对照实验均在 CPU 上复现通过，验证了 token 差额、三类预算、chunked prefill、KV 抢占与 FCFS/Priority 策略的状态机不变量。

## Limitations

- **未覆盖的机制**：教学模型用 token 数近似 KV 占用，未模拟物理 block size、prefix cache、CoW、KV/EC connector、多模态 encoder budget、speculative decoding、async placeholder、deferred block free fence、DP `PrefillHold`、PP `PPMicrobatchCap` 或真实 GPU 耗时。
- **待执行的 GPU / 在线验证清单**：
  - 在真实 NVIDIA GPU 上采集 continuous batch、KV 使用率与 preemption trace。
  - 在真实在线服务上测量不同 `max_num_batched_tokens` 与 `max_num_seqs` 对 TTFT、TPOT 与吞吐的权衡。
