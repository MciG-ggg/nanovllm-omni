# continuous batching：与 vLLM / vllm-omni 的差异

**状态：** 实施文档。Owner: serving。受众：想知道「我们的调度和执行离上游差在哪、
差的那部分代价是什么」的人。本地侧正文按 `bbdaa7c` 的代码写；**2026-12-15 更新**：
`BatchGate` 已删、控制面收敛成单一 engine loop、准入窗口下沉到 `engine/admission.py`——
§3 的准入三行、§5.7、§5.8（新）、§6「入口」已按 `2c91246` 改写。

上游断言有出处标记：**（已核）**＝对着 pin 住的源码快照逐行核过原文；
**（未定位）**＝知道方向但没找到确切赋值处，不写成结论。

## 1. pin 与取材

| 项 | 值 |
|---|---|
| 上游 pin | vLLM **v0.35.0**、vllm-omni **v0.34.0** |
| 上游快照 | `~/Documents/obsidian/00-Research/_upstream-vllm/`（本地只读，不入本仓库；文件名把路径压平了，`config_compilation.py` = `vllm/config/compilation.py`，`v1_core_sched_scheduler.py` = `vllm/v1/core/sched/scheduler.py`，以此类推） |
| 快照缺口 | `v1_worker_gpu_model_runner.py` 是 14 字节的 `404: Not Found` 占位：v0.35.0 该路径已不存在（MRv2 改到 `vllm/v1/worker/gpu/` 目录）。其余文件都取自同一 tag，没有拿别的版本顶 |
| 本地代码 | 父仓库 `2c91246`（2026-12-15；调度器/attention 的抽查行号自 `bbdaa7c` 未变）、子模块 `third_party/nano-vllm` `f1a4dba` |
| 实测记录 | [`docs/perf/cuda-mixed-batch-2026-12-12.md`](../perf/cuda-mixed-batch-2026-12-12.md) |

本文所有 `文件:行号` 都指上面这两个 commit，**不指工作区**。

## 2. 一句话结论

**调度语义已经同构；差的是执行层的图。** 我们落在上游的 `FULL_DECODE_ONLY` 档
（混合 prefill-decode 批不进图），vLLM v1 默认是 `FULL_AND_PIECEWISE`。

现存差距收敛成**两条**：**① 图模式（piecewise）**——混批步整步 eager；
**② Automatic Prefix Caching 默认关**——我们跨 session 0 命中，上游默认开。

原先的第三条「队首阻塞」（我们 `break`、上游 `continue`）**已经在 `bbdaa7c` 修掉**，
不再是现存差异；保留在 §5.2 作为历史记录。修复只覆盖 CUDA 轨的混编调度，
MLX 轨走的 legacy 两段式调度仍是 `break`（§5.2 末尾）。

## 3. 已对齐的部分

| 项 | 本地（调度行 `bbdaa7c`；准入三行 `2c91246`） | 上游 |
|---|---|---|
| 没有时间窗口，请求到就进下一步 | 单一 engine loop：`nanovllm_omni/engine/executor.py` 的 `PipelineExecutor._engine_loop()` 把 `_incoming` 一次取空后 `_admit`，再 `runner.step()`；没有按时间攒批的窗口。准入等待在调度器里（`nanovllm_omni/engine/admission.py` 的 `AdmissionScheduler`），三个 `ar_prefill_admission_*` 默认全 0 = 关（见 §5.8） | `request_batch_max_wait_ms: float = 0.0`（`omni_config.py:999`，已核） |
| 每步 running 先推进，剩余预算再 admit waiting | `scheduler.py:29 schedule()`：44–58 行推 running，62–85 行按剩余预算放 waiting | 同一形状（上游 `schedule()` 的 running→waiting 两段，行号见 Research 核验） |
| waiting 不只放队首，预算够就多放几条 | `scheduler.py:64-82`：每条 `num_scheduled_tokens = min(num_tokens, budget)` 并扣预算 | 同上 |
| 请求完成当步离场，不等整批 | `scheduler.py:143 postprocess()` 把 `FINISHED` 的序列从 `running` 摘掉 | 同上 |
| 请求的「等待上限」就是一步：先把输入队列取空再跑一步 | 同左：`_engine_loop` 每轮 `batch = list(self._incoming); self._incoming.clear()` → `_admit(batch)` → `runner.step()`，不额外等窗口 | `run_busy_loop()` 是 `_process_input_queue()` → `_maybe_publish_request_counts()` → `_process_engine_step()`；`_process_input_queue` 的 docstring 是 `Exits when an engine step needs to be performed.`（`vllm/v1/engine/core.py:1860-1871`、`:1886-1887`，已核） |
| omni 的 prefill 准入窗口默认关 | 本仓库等价物是 `PrefillAdmissionPolicy`：三个键默认 0，`min_batch <= 1` 时 `should_defer` 直接 False；`min_batch > 1` 必须同时给 `max_wait_ms > 0`，在 `PrefillAdmissionPolicy.from_extra` 与 `config/registry.py` 的 `DeployStageConfig` 双重 Fail Fast（§5.8） | `ar_prefill_admission_*` 默认 0、且 `min_batch > 1` 必须同时给 `max_wait_ms > 0`（`omni_ar_scheduler.py:470-474`，已核） |

## 4. 关键差异：图模式（全文核心）

先看上游对「为什么可以混批」给的概念层理由（`vllm/v1/core/sched/scheduler.py:737-746`，已核）：

> NOTE(woosuk) on the scheduling algorithm:
> There's no "decoding phase" nor "prefill phase" in the scheduler.
> Each request just has the num_computed_tokens and
> num_tokens_with_spec. num_tokens_with_spec =
> len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
> At each step, the scheduler tries to assign tokens to the requests
> so that each request's num_computed_tokens can catch up its
> num_tokens_with_spec. This is general enough to cover
> chunked prefills, prefix caching, speculative decoding,
> and the "jump decoding" optimization in the future.

也就是说上游**根本没有「prefill 行 / decode 行」这个二分**，只有「每个请求还差多少 token 没算」。
我们的 `Sequence.is_prefill` 标记是对「图只覆盖 decode」的补偿，上游不需要这个概念；
`prepare_step` 的三分支同理（见本节末尾的链条）。

上游的 CUDA Graph 模式是一个**五值**枚举（五个成员，其中两个是复合值），这两个复合值决定「prefill 能不能进图」
（`vllm/config/compilation.py:163-173`，已核）：

```python
class CUDAGraphMode(enum.Enum):
    """Constants for the cudagraph mode in CompilationConfig.
    Meanwhile, the subset enum `NONE`, `PIECEWISE` and `FULL` are also
    treated as concrete runtime mode for cudagraph runtime dispatching.
    """

    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = (FULL, NONE)
    FULL_AND_PIECEWISE = (FULL, PIECEWISE)
```

默认值在 `CompilationConfig.cudagraph_mode` 的 docstring 里（`compilation.py:750-781`）。
枚举清单 `:758` 直接写 `- FULL_AND_PIECEWISE. (v1 default)`。两档原文：

`compilation.py:768-772`（已核）：

```text
    FULL_DECODE_ONLY mode: Capture full cudagraph for decode batches only.
    Mixed prefill-decode batches are run without cudagraphs. Can be good for
    decode instances in a P/D setup where prefill is not as important so we
    can save some memory.
```

`compilation.py:773-775`（已核）：

```text
    FULL_AND_PIECEWISE mode: Capture full cudagraph for decode batches and
    piecewise cudagraph for prefill and mixed prefill-decode batches.
    This is the most performant mode for most models and is the default.
```

**我们落在 `FULL_DECODE_ONLY`。** 本地证据链：

1. `third_party/nano-vllm/nanovllm/engine/model_runner.py:413`——只要 `is_prefill`
   为真就整批走 eager：
   ```python
   if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
       self.graph_stats["prefill"] += 1
       return self.model.compute_logits(self.model(input_ids, positions))
   ```
2. `model_runner.py:447 _is_pure_decode()` 把「能进图」限定为「所有行都不是 prefill
   且每行正好 1 个 token」。
3. `model_runner.py:452 prepare_step()` 因此必须按批的构成路由执行路径：纯 decode →
   `prepare_decode`（图回放）；无 decode 行且前缀全空 → legacy `prepare_prefill`；
   其余（含混批、含前缀缓存）→ `prepare_mixed`（eager）。
4. `model_runner.py:536-540` 捕获桶固定 `[1, 2, 4, 8]`（上限更高才追加 16 的倍数）。

**链条**：`Sequence.is_prefill` 这个标记之所以必须存在、并在调度和 `prepare_step`
里一路传下去，根本原因是**图只覆盖 decode**。上游 piecewise 档把 prefill 与混批也
切进图，就不需要「按行判断执行路径」这层路由；我们的三分支本质是「没有 piecewise」的补偿。

**代价（有实测）**：混批步整步 eager，`join_a_inter_join` 落在 **21–26 ms**
（`docs/perf/cuda-mixed-batch-2026-12-12.md` 第 2、10 节：A′ 后 21.22 / 25.90 / 22.18）；
纯 decode 仍全程命中图（`missing=0`，同文档第 4、10 节）。

## 5. 其它差异

### 5.1 Automatic Prefix Caching：上游默认开，我们默认 0 命中

- 上游开关（已核）：`vllm/config/cache.py:271` `enable_prefix_caching: bool = True`。
- 块哈希（已核）：`vllm/v1/core/kv_cache_utils.py:747 hash_block_tokens(...)`，
  核心在 `:775-777`：
  ```python
  return BlockHash(
      hash_function((parent_block_hash, curr_block_token_ids_tuple, extra_keys))
  )
  ```
  即「父块哈希 + 本块 token ids + extra keys」链式哈希。**哈希算法本身没定位到赋值行**
  （`:54` 只有注释说默认块哈希已改为 sha256 bytes，`:672` 是 embeds 的用法），
  所以本文不写「默认 sha256」。
- 生命周期（已核）：缓存在进程内的 `BlockHashToBlockMap`（`v1/core/block_pool.py:39-42`、
  `:111-113` 的 `cached_block_hash_to_block`），**不跨引擎实例**。
- 我们：`scheduler.py:15` 每个 `Scheduler` 新建一个 `BlockManager`，而
  `nanovllm_omni/models/minimind_omni/stage_runner.py:185` 每个 session 新建 `Scheduler`
  → **跨 session 0 命中**。同 session 内部可以命中（`postprocess` 里 `hash_blocks`）。

### 5.2 队首阻塞：曾经是缺陷，`bbdaa7c` 已修复

上游默认 policy 是 `"fcfs"`（`vllm/config/scheduler.py:20`
`SchedulerPolicy = Literal["fcfs", "priority"]`、`:200` `policy: SchedulerPolicy = "fcfs"`），
但**不是严格 FCFS**（已核，`v1/core/sched/scheduler.py:911-913` 原文）：

```text
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
```

对应代码是 `:914-915` 的 `req_index += 1` + `continue`：这一条装不下就跳过去试下一条。

**修复前（`338d8ec`）**：`scheduler.py:66-69` 是

```python
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
```

**头一条装不下就整轮不再 admit**：长 prompt 卡在队首时，后面的短请求一起等，即使预算和
KV 块都还够。注意触发条件是「当前空闲块不够」（`block_manager.py:71-72`
`if len(self.free_block_ids) < num_new_blocks: return -1`），**不是「prompt 超过整个池」**——
所以这是内存压力下的日常情况，不是病态边界。

**修复后（`bbdaa7c`，子模块 `0fec320`）**：waiting 循环改成按序逐条尝试
（`scheduler.py:67-73`）：

```python
        for seq in list(self.waiting):
            if len(scheduled_seqs) >= self.max_num_seqs or budget <= 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    continue
```

停止条件保持三条：预算耗尽、`max_num_seqs` 满、队列走完（`scheduler.py:68-69`）；
装不下的跳过（`:72-73`）；块够的那条照常切块并扣预算（`:79-81`）。语义与上游 `continue` 一致。

**仍未覆盖的一处**：`_schedule_legacy()`（`scheduler.py:91`，`mixed_batch=False`，
MLX 轨用）里仍然是 `if num_cached_blocks == -1: break`（`:103-104`）。所以这次修复只到
CUDA 轨的混编调度；MLX 轨的队首阻塞还在。修它的离散收益目前**未实测**
（E1 实验进行中，且只测 CUDA 轨）。

### 5.3 捕获桶形状：老路径与 MRv2 两条不同的路径

**老路径（`max_cudagraph_capture_size` 自动生成）**（已核，`vllm/config/compilation.py:893-908`）：
不显式给 `cudagraph_capture_sizes` 时，尺寸表按下式生成——

```text
        [1, 2, 4] + list(range(8, 256, 8)) + list(
        range(256, max_cudagraph_capture_size + 1, 16))
```

docstring 原文（`:904-908`）：

> If not specified, max_cudagraph_capture_size is capped at 512 by default,
> or 1024 on data center Blackwell GPUs. This avoids OOM in tight memory
> scenarios with small max_num_seqs, and limits capture of large graphs that
> increase startup time and memory usage. Uniform decode sizes are appended
> only within this default ceiling.

同段还写明这条路**已废弃**（`:910-913` 原文）：

> Deprecated with model runner V2, which takes
> `max_prefill_cudagraph_capture_tokens` (tokens) and
> `max_decode_cudagraph_capture_requests` (requests) instead. After config
> resolution it holds the token count of the widest captured graph.

所以「老路径的 `[1,2,4]+…` 网格」与「MRv2 的 0.65·n^(2/3) 网格」是**两条不同的路径**，
不能混着引用。

**对我们的意义**：4GB 卡上讨论「桶要不要补密」时，上游给的默认上界是 **512**
（数据中心 Blackwell 才 1024），不是无限捕——这直接关系到我们 `{1,2,4,8}` 要不要补 bs=3
这个待办：补密本身有上游的默认上界做参照，不是「能捕多大就捕多大」。

⚠️ **别把 512 当 MRv2 的桶密度上界**：这个 ceiling 属于**legacy 字段**
`max_cudagraph_capture_size`——原文 `Uniform decode sizes are appended only within this
default ceiling` 说的就是它；MRv2 的网格由 `max_prefill_cudagraph_capture_tokens` 与
`max_decode_cudagraph_capture_requests` 决定（`:910-913`），**两套语义不能互相换算**。
我们要参照「桶该补多密」时，能类比的是「上游也有上界、不是无限捕」这个**原则**，
不是那个具体数字。

- 上游（已核）：`compilation.py:121-123` 原文（函数 `decode_cudagraph_capture_grid` 在 `:120`）
  > The request-count grid up to `max_requests`: every count up to 6, then a
  > step of the largest power of two not above 0.65 * n^(2/3) (2 from 8, 4 from
  > 16, 8 from 48, 16 from 128, 32 from 352): 64 sizes at 1024.
- pad 规则（已核，`compilation.py:53-59` docstring）：批会 pad 到「能装下它的最小图」，
  所以某个上限之上的第一个尺寸被按上限捕、更大的就不可达。
- 运行时挑图（已核）：`vllm/v1/worker/gpu/cudagraph_utils.py:553 dispatch()`，
  docstring `:562-568` 的大意：uniform decode 批取「覆盖 `num_tokens` 的最小 decode 图」，
  其它批取「最小兼容的 token-keyed 图」；一个都不装时返回
  `cg_mode=CUDAGraphMode.NONE` 的 eager 描述符（`:591-597`）。
- 我们（`model_runner.py:536-540`）：固定 `[1, 2, 4, 8]`，bs=3 pad 到 4；
  装不下就 `missing += 1` 走 eager（`model_runner.py:431-432`），没有 token-keyed 图。

### 5.4 投机解码与预算

- 上游（已核）：`v1/core/sched/scheduler.py:737-746` 定义
  `num_tokens_with_spec = len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids)`；
  预算按 `:845-849` 的 `num_new_tokens = num_tokens_with_spec + num_output_placeholders - num_computed_tokens` 算。
- 我们：**不存在投机解码**——全仓 grep `num_tokens_with_spec` / `speculative` /
  `spec_decode` 零命中，预算只数真实 token（`scheduler.py:75`）。

### 5.5 preempt：不是差异，两边都是重算

这条要单独写，因为**曾经是错的**（见第 9 节）。

- 上游（已核）：`PreemptionMode` 这个类在 v0.35.0 **不存在**（全仓 0 命中），`swap`
  在调度器里也 **0 命中**。只有 `_preempt_request`（`v1/core/sched/scheduler.py:1877`）：
  docstring「Preempt a request and put it back to the waiting queue.」，
  `:1899` `status = RequestStatus.PREEMPTED`、`:1900` `num_computed_tokens = 0`——即重算。
- 我们（`scheduler.py:137-142`）：`deallocate` 清块 → `is_prefill=True` → `waiting.appendleft`，
  之后整条 prompt 重算。**同一机制**。

### 5.6 chunked prefill 的专用开关

- 上游（已核）：有「按 prompt 长度决定是否切块」的开关，但**只对「有别的请求可能被饿死」的
  情况生效**——`v1/core/sched/scheduler.py:801-805`：
  ```python
  long_prefill_token_threshold = (
      self.scheduler_config.long_prefill_token_threshold
      if self.scheduler_config.enable_chunked_prefill and num_eligible_reqs > 1
      else 0
  )
  ```
  配 `:850` `if 0 < long_prefill_token_threshold < num_new_tokens:`。默认值是 0
  （`vllm/config/scheduler.py:104`，即默认关），另有 `:112` 的 adaptive 版本默认 False、
  `:231` `scheduler_reserve_full_isl: bool = True`。
- 我们：**无条件按预算切**，没有长度阈值——只要 `num_tokens > 剩余预算` 就切
  （`scheduler.py:75`）。

### 5.7 vllm-omni 的 stage 组织

- 上游（已核）：每个 stage 一个**子进程**跑 busy loop、经 ZMQ 与客户端通信
  （`vllm_omni/engine/stage_engine_core_proc.py:5-8` 原文：
  > Stage Core Process for vLLM-Omni V1 architecture.
  > StageEngineCoreProc inherits from vLLM's EngineCoreProc and runs the engine core
  > busy loop in a subprocess, communicating with StageEngineCoreClient via ZMQ.

  类与入口在 `:140`、`:143-144`。）
- 等待窗口的语义（已核，`vllm_omni/core/sched/omni_ar_scheduler.py:455-459` 原文）：
  > While at least ``ar_prefill_admission_min_running`` requests run, a new
  > request waits until ``ar_prefill_admission_min_batch`` requests wait or
  > the oldest has waited ``ar_prefill_admission_max_wait_ms``: arrivals then
  > share one prefill / mixed step instead of each turning a decode step
  > into one. Off unless ``ar_prefill_admission_min_batch`` > 1.

  默认全 0（`:470-471`），且 `min_batch > 1` 时强制 `max_wait_ms > 0`
  （`:473-474` 抛 `ValueError`）。
- 我们：**同进程 stage 轮转**，没有子进程/ZMQ 这层。控制面（谁在 step 引擎）见 5.8。

### 5.8 控制面：从「HTTP 另起 drain 线程」收敛到单一 engine loop（2026-12-15）

**上游**：vLLM v1 在进程内跑一个 busy loop，每轮 `_process_input_queue()` →
`_maybe_publish_request_counts()` → `_process_engine_step()`（`vllm/v1/engine/core.py:1860-1871`、
`:1886-1887`，已核，见 §3）；vllm-omni 的 stage 把同一个 busy loop 放进子进程
（`vllm_omni/engine/stage_engine_core_proc.py`，已核，见 5.7）。
vllm-omni 自己的 `Orchestrator` 类**不在本仓库的上游快照里**，这里不引它的行号（未核对）。

**我们（`2c91246` 起）**：`nanovllm_omni/engine/executor.py` 的 `PipelineExecutor` 有一个
后台线程跑 `_engine_loop()`，**独占** `PipelineRunner`——取空 `_incoming` → `_admit` →
`runner.step()` → `_deliver(finished)`；调用方只把 `_Submission` 放进 `_incoming`、拿
per-request `Future`。`run` / `run_many` / `submit` / `submit_many` / `stream_many` 都是这条
loop 的入口，**没有第二个线程在 step 引擎**。

**删掉的旧形态**：`nanovllm_omni/serving/batch_gate.py`（已删除）原先自己起一个 drain 线程
循环 `engine.step()`，并硬编码 stage 名单与 `waiting=0`；HTTP adapter 走 `BatchGate.submit`，
与 `Omni.generate` 是两条路。现在 HTTP adapter 直接 `engine.generate([prompt], sampling)`
（`nanovllm_omni/serving/openai_adapter.py`），与离线调用同一条 loop。

**准入窗口与时间戳**：等待发生在调度器里——`nanovllm_omni/engine/admission.py` 的
`AdmissionScheduler.schedule()` 在 `should_defer` 为真时先把 waiting 暂存、跑一次只含 running
的 `inner.schedule()`，再把 deferred 放回 waiting 队尾。`should_defer` 的三条：`min_batch <= 1`
或没有 waiting 或没有 running → 不推迟；`len(running) < min_running` 或
`len(waiting) >= min_batch` → 不推迟；否则 `now - oldest_arrival < max_wait_s` 才推迟。
`arrival_time` 由 `PipelineExecutor._submit_batch` 在**提交时**记 `time.monotonic()`（早于
进入 scheduler），经 `StageRequest` 带到 `Sequence.arrival_time`；`AdmissionScheduler.add()`
只在它为空时补一个。**这个口径是「请求到达执行器」，不是「进入 scheduler」**——上游用的是
哪个时钟源**未核对**，差一个时钟源会改变窗口语义。

**可观测性（2026-12-15 起）**：HTTP 侧每完成一个请求打一行——`request_latency_ms`、
`prompt_words`、以及每个 stage 一项 `<stage>_ms`（`serving/openai_adapter.py` 的
`serve(..., log_requests=True)`，默认开启）；调度侧 `tools/bench_http_batch.py` 挂
`AdmissionScheduler.schedule` 打 `sched batch_size=… waiting=… running=… prefill=… decode=…`，
读的是推迟等待者恢复之后的真实 `waiting`。旧的 `step_idx` / `concurrency_histogram` /
`admit_wait_ms` 已随 `BatchGate` 消失，样例见
`docs/perf/cuda-http-batching-2026-12-12.md` 的日期注。注意 `prompt_words` 是空格分词数，
不是 tokenizer 的 token 数（字段名 `8e5962d` 起从 `prompt_tokens` 改过来）。

## 6. 本地侧现状（`bbdaa7c`，逐条带行号）

**调度**

- `scheduler.py:29 schedule()` 两段式：running 每条推进 1 token 并扣 1 预算
  （44–58 行）→ 剩余预算按 `min(num_tokens, budget)` admit waiting（62–89 行）。
  waiting 段从 `bbdaa7c` 起是**按序逐条尝试**：`for seq in list(self.waiting)`（67 行），
  预算耗尽 / 满员 / 队列走完才 `break`（68–69 行），**装不下的 `continue` 跳过**（71–73 行），
  块够的那条 `num_scheduled_tokens = min(num_tokens, budget)` 并扣预算（79–81 行）。
  一条 prompt 装不下一个 chunk 时序列**留在 waiting**（82 行的条件不成立就不进 `running`）。
  与上游 `continue` 语义一致（5.2）；MLX 轨走的 `_schedule_legacy()`（91 行）仍是 `break`
  （103–104 行）。
- `scheduler.py:141 preempt()`：踢回 waiting 并清块，之后重算。
- `scheduler.py:147 postprocess()`：累加 `num_cached_tokens`；**非最后一个 chunk 的采样
  结果直接丢弃**（154–155 行），只有 `cached == num_tokens` 那一步才 `append_token`。

**执行**

- `model_runner.py:452 prepare_step()` 三分支 + `:447 _is_pure_decode()`。
- `model_runner.py:320 prepare_mixed()`：`cu_seqlens_q` 是本步宽度前缀和、
  `cu_seqlens_k` 是完整前缀长度（`cached + width`）前缀和、`slot_mapping` 覆盖本步全部
  token，attention 只从 paged cache 读 K/V。
- `model_runner.py:491 select_sample_logits()`：按每个请求**最后一个调度行**取 logits，
  把 chunked prefill 的 `sum(width)` 行压成每请求一行。

**attention**

- `third_party/nano-vllm/nanovllm/layers/attention.py:150 _sdpa_varlen_prefill()`：
  chunk 的 query 落在序列中间，**不能用 `is_causal=True`**（SDPA 那是左上对齐），
  改为按段构造显式 offset mask（`attention.py:184-186`）：
  ```python
  mask = torch.arange(seqlen_k, device=q.device) <= (
      seqlen_k - width + torch.arange(width, device=q.device)
  )[:, None]
  ```
  调用在 `attention.py:189`，`is_causal=False`。

**入口（2026-12-15，`2c91246`）**

- `nanovllm_omni/engine/executor.py` 的 `PipelineExecutor._engine_loop()`：唯一在
  `runner.step()` 的循环；`_submit_batch` 一次把整批 `_Submission` 放进 `_incoming`，
  `_deliver()` 按 `request_id` 回填 per-request `Future`（`_outstanding`）。
- `nanovllm_omni/serving/openai_adapter.py`：HTTP 直接 `engine.generate([prompt], sampling)`，
  不再经 `BatchGate`；准入参数 `--ar-prefill-admission-min-batch` / `-max-wait-ms` /
  `-min-running` 默认 `0 / 0.0 / 0`（= 关）。
- `nanovllm_omni/engine/admission.py` 的 `AdmissionScheduler.schedule()` 与
  `PrefillAdmissionPolicy.should_defer()`：准入等待的判定与 waiting 暂存/还原（5.8）。

## 7. 未验证 / 未定位

**上游**

- **官方 continuous batching 文档页在 v0.35.0 上没有定位到**：Research 试过
  `serving/optimization/continuous_batching`、`features/continuous_batching`、
  `design/continuous_batching` 三个路径与 repo 里对应的 `.md`，均 404。
  快照里两份留档可作旁证：`docs_cb.html` 的 `<h1>` 是 `404 - Not found`，
  `docs_continuous_batching.html` 是 0 字节。以后有人问「有没有官方文档」，答案是「我们找过，没有」。
- 块哈希的**默认函数是不是 sha256**：只有 `kv_cache_utils.py:54` 的注释与 `:672` 的
  embeds 用法，赋值行未定位 → 不写成结论。

**本地**

- flash 路径 `q_len < kv_len` 的因果对齐：WSL 无 `flash_attn`，实际走 SDPA，flash 分支零数据。
- piecewise graph 未实现（第 4 节）。
- 混批 / 切块的输出 token 数值 parity 未做（C 是退化重复句，未与串行逐 token 比对）。
- 多请求同时被 preempt 的组合未覆盖。
- 600-token 未切块 vs 切块的 TTFT 对照未测。
- 队首阻塞的离散收益没有实测：`bbdaa7c` 修了 `continue`，但「短请求在第几步被 admit」
  这类整数指标还没采（E1 在进行中）；上一版也没量化「长 prompt 堵住短请求」的受害面。
- 队首阻塞在 MLX 轨（`_schedule_legacy`）**仍然存在**，这次修复没覆盖（5.2）。

## 8. 差 piecewise 要付多少 / 后续可做

known（有实测）：

- 混批步整步 eager，`join_a_inter_join` 21–26 ms，A′ 之后没有改善（A′ 只覆盖「无 decode
  行」的批，见 perf 文档第 10 节）。
- 分桶捕获不是这件事的瓶颈：纯 decode 的图命中没丢（`missing=0 window=0`）。
- **chunked prefill 的代价**（2026-12-13 首次直接量到）：600 token、`budget=128` 切 5 块时
  TTFT `min` 65.198 / `median` 80.689 ms，整块不切是 12.603 / 15.077 ms，min 差 52.594 ms，
  两分布不重叠。但这是 **SDPA 回退 paged 路径的上界**（累计 gather 1880 token、无 `flash_attn`），
  见 [`docs/perf/cuda-chunked-prefill-2026-12-13.md`](../perf/cuda-chunked-prefill-2026-12-13.md)。

后续可做（都**不给收益预测**）：

1. ~~队首阻塞改 `continue`~~ **已完成**：`bbdaa7c`（子模块 `0fec320`）把 waiting 循环改成
   按序逐条尝试、装不下的跳过，与上游 `continue` 同语义；配套 9 条测试。
   还剩 MLX 轨的 `_schedule_legacy()` 没改（5.2）。
2. **APC 默认开**：需要块哈希 + 跨 session 的块池，比上面的改动大。
3. **piecewise graph**：要拿到「混批步也进图」的收益只能走这条，不是把桶补密。
4. **技术债：`tools/bench_cuda_scheduler.py` 已 38,481 B**，超过仓库 20 KB 单文件闸门
   （它在闸门之前就存在，所以历史提交没有被拦）。它应该按 bench 形状拆包
   （serial / join / concurrent / chunk），**未做**。
   **不为它豁免 `tools/`**：`tools/` 里的脚本正是以后要被 agent 反复读的东西，
   削弱闸门会伤到它自己保护的对象。为此，2026-12-13 已放弃把 `serial_ttft` 采集塞进
   这个文件的方案，改由独立探针 `tools/probe_serial_ttft.py` 承担。

## 9. 两条被推翻的旧说法（留档，避免再犯）

| 旧说法 | 原文结论 |
|---|---|
| 「上游 preempt 有 RECOMPUTE / SWAP 两种模式，我们只有重算」 | **不成立**。v0.35.0 没有 `PreemptionMode`，也没有 swap 代码；`_preempt_request` 就是清块 + `num_computed_tokens = 0` 重算（5.5），与我们相同。这是旧版本记忆。 |
| 「上游是 FCFS，我们没有 priority 所以不同」 | **不准确**。默认 policy 确实是 `fcfs`，但 `v1/core/sched/scheduler.py:911-915` 用 `continue` 跳过装不下的请求，**不严格 FCFS**。当时的真差别是：我们 `break`（队首阻塞），上游继续试。**这条已在 `bbdaa7c` 修掉**（5.2）。 |
