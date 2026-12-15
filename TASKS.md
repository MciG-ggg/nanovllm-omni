# TASKS

还没做的事。每条带证据（`file:line` 或 ADR 章节），按「影响双轨可比性 > 教学价值 > 清理」排序。

最后更新：2026-11-11（08:40）。

`[x]` 已完成，`[~]` 部分完成，`[ ]` 未做。

## 一、Continuous batching

**已完成（2026-11-11）。** 批不再是快照式：stage 自己持有请求队列与 scheduler，
每步从队列里重选批；`add_request` 可以发生在两步之间，下一轮 prefill 并加入正在
跑的批；完成的序列当步离场。设计、验证与实测都在 ADR 0026。

现状（行号对应当前代码）：

| 位置 | 现状 |
|---|---|
| `nanovllm_omni/engine/stage_engine.py:46` | `has_pending()` 含在飞工作 |
| `nanovllm_omni/engine/stage_engine.py:55` | `step()` 是增量语义，只推进一个单位 |
| `nanovllm_omni/models/minimind_omni/stage.py:323` | `ThinkerStage.step()` 每次推进一个 `schedule()` 轮次，返回本步完成的请求 |
| `nanovllm_omni/models/minimind_omni/stage_runner.py:160` | `ThinkerDecodeSession` 持有 scheduler 与每序列状态，跨 step 存活 |
| `nanovllm_omni/engine/runner.py:233` | runner 用 `has_pending()` 调度，不再需要「队列空即完成」 |

### 已完成

- [x] **CB-1 把 decode 循环提成增量式 step**
  `ThinkerDecodeSession.step()`（`stage_runner.py:255`）每步跑一个 `schedule()`
  轮次，只返回本步完成的请求；`decode_minimind` / `decode_minimind_mlx`
  （`stage_runner.py:453` / `:557`）保留为一次性 drain，供 `Omni.generate` 单请求路径用。
  证据：以上三处；`tests/test_continuous_batching.py` 的 join 用例。

- [x] **CB-2 `StageEngine.step()` 改成增量式**
  基类契约已改（`stage_engine.py:55`）。**实际只有 `ThinkerStage` 覆写**
  （`stage.py:323`）——其余 5 个子类的正确增量就是「一次一个请求」，继承基类即可，
  不需要改代码。这与原条目「基类和所有子类都要改」的措辞不同，以代码为准。
  证据：`rg -n "class .*\(StageEngine\)" nanovllm_omni/` 列 6 个子类；
  其中只有 `ThinkerStage` 覆写 `step`/`has_pending`（`stage.py:319`/`:323`），
  其余 5 个继承基类。

- [x] **CB-3 接上 `BatchKVCache.extend`**
  新请求单独 prefill，`MlxStageRunner.forward` 在 `is_prefill` 且已有 cache 时
  走 extend（`backend/mlx_runner.py`）；右对齐补齐由 MLX 的 `extend` 完成。
  调用方是 `ThinkerDecodeSession`。测试：
  `tests/test_mlx_backend.py::test_mlx_session_extends_a_running_cache_when_a_request_joins`
  （extend 后 2 行，offset `[4,2]`，left_padding `[0,2]`）。

- [x] **CB-4 完成的序列提前离场**
  session 在同一步 `postprocess` 后调 `_filter_inactive_cache_rows`
  （`stage_runner.py:350`），MLX 侧回收 cache 行；CUDA 侧 scheduler 的
  `BlockManager.deallocate` 回收块。测试：
  `test_a_finished_request_leaves_before_the_slow_one`（decode 行数 `[2,1,1,1]`）、
  `test_mlx_session_returns_a_finished_request_before_the_slow_one`。

- [x] **CB-5 修 ADR 0014 的措辞**
  `docs/adr/0014-dual-track-targets.md` 的「问题」小节现在写「真 continuous batching
  （调度器每步重选，请求可中途加入、完成即离场，ADR 0026）+ bs=1 图捕获」，
  并注明 CB 默认关闭。ADR 0025 的「还没做到」一节同步改成「已接上」，
  ADR 0012 §4 与「边界」加了更新注记。

## 二、Offload

ADR 0018 定了三步，顺序是「权重 mmap → 量化 → KV cache SSD」。**三步都还没开始。**

### 待办

- [x] **OF-1 权重 mmap + 按需分页**
  `nanovllm_omni/serving/weights.py` 用 `lazy=True` / `mx.load` 加载。
  `realize_once` 在第一次 forward 把读到的参数拷进 Metal。`engine/` 没改。
  文本步只 `realize_once(language_model)`。`realize_once` 整个 Model 会把视觉塔实现掉
  （文本 prefill 后 active 979.6 MiB，全量参数 967.9 MiB）。改完之后 active 792.0 MiB。
  整网都读的 thinker：加载后 RSS 少约一个文件，第一次 prefill 更慢，之后 RSS 与 eager 持平。
  fork 的 `load_model` 仍 `copy_`。数字：ADR 0029。

- [ ] **OF-2 量化**
  4× 权重压缩，换来「能装下更大的模型」。**必然破坏逐位 parity**，只能降到
  ADR 0011 的 Compatible 层。Mac 上 bitsandbytes 不可用，候选是 `torchao` /
  MLX 量化路径 / GGUF。**量化前后的性能结论不能混在一张表里。**
  依赖：OF-1 做完才知道内存到底差多少。
  证据：`docs/adr/0018-offload-three-steps.md`「第二步」

- [ ] **OF-3 KV cache offload 到 SSD**
  serving 场景真正值钱的那一个。每步换页是一次随机读 → 伤 TTFT 不伤吞吐。
  **上游 `vllm-metal` 也还没做完**（它的 What's next 里写着 "mature SSD-backed
  KV cache offloading"），所以要么自己写要么等上游。归属 serving 层，与 `engine/`
  的 paged KV 是两层。ADR 0018 说它不承诺进 12 月的交付范围。
  证据：`docs/adr/0018-offload-three-steps.md`「第三步」

- [ ] **OF-4 code2wav 的 MLX 版本**
  ADR 0024 决定 code2wav 保持 torch 实现、跑在 MPS 上，MLX 轨的吞吐结论里
  code2wav 单独按设备记账。**但 MLX 轨因此缺一族模型**，talker 的 MLX 版已经做完了
  （ADR 0023「talker 的 MLX 版」），code2wav 是最后一个缺口。
  依赖：OF-2（量化）。
  证据：`docs/adr/0024-code2wav-stays-on-torch.md`

## 三、更大模型的支持

现在的硬约束是「所有模型必须能在 RTX 3050 4GB 跑起来」（AGENTS.md）。ADR 0016 说
这个约束已经失效，ADR 0014 定了双轨。但代码里还有小模型假设没清。

### 待办

- [ ] **BM-1 清理写死的小模型假设**
  已知的三处：
  - `nanovllm_omni/backend/mlx_kernel/build.py:117`：`DecodeShape(num_heads=8, num_kv_heads=4, head_dim=96)`
    是 MiniMind-O 的形状
  - `deploy/minimind_omni.yaml`、`deploy/smolvlm.yaml`：所有 stage 的 `max_num_seqs: 1`
  - `nanovllm_omni/models/smolvlm/smolvlm.py:275`：SigLIP hidden (768) → SmolLM2 hidden (576) 的
    connector 是写死的
  证据：以上三处 `rg` 可复查

- [ ] **BM-2 重测四族显存，把 4GB 约束从代码里解掉**
  ADR 0006 记了四族在 3050 上的占用（minimind_omni 峰值 1086.7 MiB，smolvlm 1922.1 MiB，
  sd_turbo 3097.6 MiB，smolvla 1217.6 MiB）。`smolvla` 的 803 MiB 差异**至今未解释**。
  证据：`docs/adr/0006-four-family-vram-2026-10-30.md` 的「与旧记录的交叉验证」小节（明说「尚未解释」）

- [x] **BM-3 重新定图捕获策略**
  归因是 dynamo cache，不是共 pool 换归约顺序。`torch._dynamo` 默认 `cache_size_limit=8`
  在捕获更大桶时逐出了 bs=1 的 RMSNorm specialization。共 pool 保留。编译期临时把 cache 抬高，结束后恢复。
  cap=8 的 join B（runs=7，commit `0c3adba`）min/median/max 是 106.53 / 111.88 / 120.67 ms，
  低于「等 A 排空再跑 B」的推算。这需要 `max_num_seqs > 1`。出厂 yaml 三个 stage 都是 1，不是出厂行为。
  证据：`docs/adr/0012-batched-requests-2026-10-31.md` 的「2026-12-12 复验更正」，
  `docs/perf/cuda-multibatch-graph-2026-12-12.md`。`config.py` 的 `max_capture_bs` 默认仍是 1。

## 四、MLX 轨还没做完的

### 待办

- [ ] **MX-1 把 Metal kernel 接进 `MlxStageRunner`**
  `backend/mlx_kernel/` 有 352 行（`kernels.py` 168 + `build.py` 158），但
  **kernel 尚未接进 `MlxStageRunner`**。ADR 0023 明确记了这条「未做」。
  **ADR 0027 实测后暂缓**：paged kernel 每 head-key 比 MLX SDPA 贵 1.5–21 倍，
  16 个格子里 paged 一个都没赢。门槛：paged 成本要低于 SDPA 的一半才接。
  证据：`docs/adr/0023-mlx-track-order.md` 的「实施记录（2026-11-09）」小节与「未做」小节

- [ ] **MX-2 写 prefill 的 varlen kernel**
  ADR 0021 的自研最小集里，decode 已做、prefill 没写。ADR 0023「未做」明列。
  ADR 0027：decode 侧都没有划算的证据，prefill 侧先不做。
  证据：`docs/adr/0023-mlx-track-order.md`「未做」

- [x] **MX-3 `MlxVlmBackend` 只能单序列，要能批**
  `max_batch` 从 1 改成 `None`。prefill 用 mlx-vlm 的 `BatchKVCache`（含 bs=1）。
  这是越过 ADR 0025 「不改 `MlxVlmBackend`」的一步：单序列出不了 Mac 轨的批数字。
  `deploy` 的 `max_num_seqs` 仍是 1，`SmolVLMStage.__call__` 仍是一条请求。
  greedy argmax 与单行一致；logits 不逐位（fp16 SDPA，bs=4 prefill max\|diff\|=0.03125）。
  数字：`docs/dev/mlx-track.md`。证据：`tests/test_mlx_vlm.py`。

- [x] **MX-4 抽 `MlxRunnerBase`，消掉两个 MLX runner 的重复**
  同名方法是 10 个，不是 14。公共部分在 `backend/mlx_runner_base.py`：
  `prepare_prefill` / `prepare_decode` / `prepare_sample` / `sample` /
  `set_context` / `reset_context` / `bridge_hidden` / `model`。
  子类仍各自实现 `__init__` 与 `forward`。VLM 的 `prepare_prefill` /
  `prepare_decode` 不再加单序列检查；它的 `sample` 不持有自己的 RNG key
  （`_owns_sample_key = False`），因为 `MlxVlmSupport.seed` 种的是全局流。
  证据：`tests/test_mlx_backend.py`、`tests/test_mlx_vlm.py`

- [x] **MX-5 合并两处采样配方**
  配方在 `nanovllm_omni/engine/sampling.py` 的 `filter_logits`。torch 侧
  `stage_runner._sampler_with_rp` 与 MLX 侧 `mlx_runner._make_sampler` 都调它。
  抽签仍留在各自的 RNG（`torch.multinomial` / `mx.random.categorical`）。
  证据：`tests/test_sampling_recipe.py`

- [x] **MX-6 消掉 `if backend == "mlx"` 分支**
  实际位置是 `stage_runner.py` 的 8 处，加上 thinker / talker / smolvlm stage。
  `Backend.model_path` 选权重目录，`BackendCapabilities.dense_kv` 区分 dense
  cache 与 paged cache。MLX decode 的 cache 与采样收进 `MlxDecode`。
  还留 1 处：`ThinkerDecodeSession` 构造时 `backend == "mlx"` 决定要不要建
  `MlxDecode`。session 只拿到 runner，不拿到 `Backend`。
  证据：`rg -n 'backend == "mlx"' nanovllm_omni`

- [~] **MX-7 补 ADR 0023 里没做的测量** —— 部分完成（`0ce7896`）
  - [x] 「8 个独立池各自 rebind」的测量（ADR 0023 说这是「本轮最大的测量缺口」）
  - [ ] trace 次数没测

- [ ] **MX-8 MLX 轨缺的模型族**
  ADR 0014 边界：talker、code2wav（Mimi）、SD-Turbo（diffusers）、SmolVLA（lerobot）
  没有 MLX 等价物。talker 已补（ADR 0023），code2wav 见 OF-4。
  SD-Turbo 与 SmolVLA 还没有 MLX 方案。
  证据：`docs/adr/0014-dual-track-targets.md`「边界」

## 五、文档漂移

已经做了但文档没跟上。改代码时顺手改，别单开一轮。

- [x] **DR-1 ADR 0013 的 backend 表没提 `mlx-vlm`** —— 已修（`0ce7896`）
  补了 `mlx-vlm` backend、`make_talker_runner`、模型族与 backend 的组合边界。
  2026-11-11：`make_talker_runner` 已从 `Backend` 协议删掉，talker 臂归 MiniMind 族。

- [x] **DR-2 ADR 0013 的工作量表已过期** —— 已修（`0ce7896`）
  标了部分完成并指向 ADR 0025。

- [x] **DR-3 ADR 0012 的 bs=8 结论要在 MLX 轨重测**
  MLX thinker 参差 prompt，bs=1/2/4/8，fp16，M2 Air。行长 2/5/11/18。
  bs=8 的 decode wall 是 bs=1 的 1.78×，tok/s 从 327.88 到 1473.32。
  同一句重复的旧表留作退化批对照。这不是 CUDA 整段请求的结论。
  talker 仍是一次一条，整段未验证。表在 ADR 0012 末节。没有调 `sample()`。

- [ ] **DR-4 ADR 0006 的 `smolvla` 803 MiB 差异未解释**
  ADR 0006 自己标了「尚未解释」。
  证据：`docs/adr/0006-four-family-vram-2026-10-30.md` 的「与旧记录的交叉验证」小节

- [x] **DR-5 ADR 0022 的 P1 判据「逐位相同」与同一份 ADR 的技术结论冲突** —— 已修（`384b488`）
  原 P1 要求两臂 `audio_codes` 逐位相同，但 ADR 0022 自己的修正段承认重写版只算最后
  位置的 `lm_head`，GEMM 从 `[T,H]×[H,V]` 变成 `[1,H]×[H,V]`，cuBLAS 可能选到不同的
  kernel 导致 bit 漂移——**一个正确实现可能过不了这个 P1**。改成 ADR 0021 已定的三档
  （EXACT / TOP_K_MATCH / FAIL）：逐位相同仍是 EXACT 档，是首选结果，放宽的是通过条件
  不是期望值。测试同步，并补了纯 CPU 的合成 logits 用例验证判据本身。
  证据：`docs/adr/0022-talker-rewrite-parity-gate.md` 的「parity 门槛」小节、`docs/adr/0021-mlx-kernel-write-our-own.md` 的「决定」小节

## 六、环境阻塞（不是代码问题，但挡住了好几件事）

- [ ] **EN-1 air-1 上还没有 nanovllm-omni 项目和 minimind-3o 权重**
  air-1（A800×8）是 CUDA 验证的唯一可用机器，有 rxk env（torch 2.8.0 + flash_attn
  2.8.3 + triton 3.4.0 + vllm 0.11.0），但没有项目目录也没有权重。
  需要 rsync 项目过去 + 从 air-2 中转权重（air-1 到 HF 直连不可达）。
  **挡住了**：A800 上的窗口化对照、A800 上的 bs=8 重测、
  MLX vs CUDA 的 greedy 对比。
  证据：2026-11-09 的环境查证记录

- [x] **EN-2 WSL 上跑不了 talker parity（没有 flash_attn）** —— 过期（2026-12-12）
  attention 走 SDPA fallback，不再因为没有 flash_attn 而 import 失败。
  P1/P2 已在 mcigs-wsl 跑过：4 passed、0 failed、0 skipped，35.05s。
  证据：ADR 0022 文末的表，`tests/test_minimind_talker_parity.py`。

- [ ] **EN-3 文档里引用了 `/home/mcig/...` 这种 Linux 路径**
  `tests/test_optim_bench.py` 等测试在 Mac 上因为这个失败。全量 pytest 的失败集合里
  有这一类，是环境问题不是代码问题。
  **不会让 CI 判红**（原文这里写错了）：这 8 个失败全部是 `mark.smoke`，而 CI 跑的是
  `-m "not smoke"`，全被 deselect——CI 那 13 个 deselected 就是它们。但它们让**本地**
  全量 pytest 永远红，也逼得「失败集合逐条一致」这个基线比对每次都要额外做一遍
  worktree 对照（editable 安装是 meta-path finder，worktree 会静默 import 主目录的代码）。
  证据：`HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'`、
  `.github/workflows/ci.yml:73`

## 七、CI 与流程

CI 是唯一的跨机器闸门。之前它对 MLX 轨完全瞎着。

- [x] **CI-1 MLX 轨在 CI 里一行都跑不到** —— 已修（`6b9c3ff`，`e7c0815`）
  三个 job 全是 `ubuntu-latest`，而所有 MLX 测试都是模块级 `importorskip("mlx")` → 在 CI 上
  整个跳过。ADR 0014 要求的「两套 backend 都要过同一批测试」只靠手工成立。
  新增 `macos-15` job 跑 11 个 MLX 相关测试文件。**为什么不用全量**：这个 job 不带
  `-m "not smoke"`（ubuntu 那两个 job 都带），全量跑会撞上 8 个需要真权重 + GPU 的 smoke
  测试，它们在 Mac 上必然失败。要么给这个 job 也加 `-m "not smoke"`，要么就只跑 MLX 这批。
  实际跑 71 个测试：**41 passed / 30 skipped**（跳过的都是需要真权重的，runner 上没有
  checkpoint）。`continue-on-error` 已摘掉，现在是必过项。
  证据：`.github/workflows/ci.yml:141`、CI run 42818133982

- [x] **CI-2 Docs build smoke 从 11 月 1 日起一直红** —— 已修（`3aef1af`）
  `uv pip install mkdocs mkdocs-material` 找不到 venv → 退出码 2，错误信息自己写着
  "run `uv venv` to create an environment, or pass `--system`"。加 `--system`；后面那步
  `uv run` 改 `python`——它只要 `yaml`（mkdocs 的依赖就带上了），而 `uv run` 会去同步
  整个项目环境含 torch，没必要。
  **这条是先前就坏的，不是这个分支引入的**（main 上最后一次 run 41290574315 也是它 failure，
  其它三个 job 全绿）。修完 main 自 11 月 1 日起第一次全绿。
  证据：`.github/workflows/ci.yml:134`

- [x] **CI-3 MLX job 里 30 个测试仍然是 skip 的——runner 上没有权重**
  不把 minimind-3o 塞进公开 CI。覆盖边界写进 ADR 0021 与 ADR 0023：
  要权重的数值验证只在有权重的机器上跑。CI 绿不等于 logits 对过。

- [ ] **CI-4 runner 标签会退役，写死在 workflow 里的东西要当会腐烂的东西看**
  `macos-14` 在 2026 年已经不可用（`The configuration 'macos-14-arm64-us-default' is not
  supported`），PR 第一轮 0 秒就挂在上面。现在 arm64 只有 `macos-latest` / `macos-15` /
  `macos-26` / `xcode-27`。
  → 建议在 AGENTS.md 或 CONTRIBUTING 里加一句「runner 标签会退役，改之前查一下当前可用的
  标签」，或者用 `macos-latest` 少踩坑（代价是不 pinning）。
  证据：docs.github.com 的 GitHub-hosted runners reference 那张表

## 阶段 4 收口（2026-12-12）

三个缺口：

- P1/P2：已测。4 passed、0 skipped。见 ADR 0022。
- 窗口化 KV：logits 阈值定为 max ≤ 0.125、mean ≤ 0.01。依据是 ADR 0011 §4.2 同机 3050 fp16 teacher-forced 实测 max 0.0625 / mean 0.0047。这次 5 个 seed 的 max 都是 0.0625，mean 在 0.003344 到 0.004217，落在闸门内。
  码：5 个 seed 里 0 次拿到非空且逐位相同。seed 7 和 99 的 EXACT 是两臂都 0 帧。`audio_code_parity_verdict` 对两个空列表也返回 EXACT。seed 1 是 11 帧对 21 帧。
- talker 批化：硬冲突，不是收益取舍。CUDA fp16 等长 5 个 seed 的逐字节比较是 False、False、False、False、True，只有 seed 99 相同。原因是 fp16 归约顺序变了，ADR 0005 的闸门是逐字节。不等长被代码拒绝。架构没改。解法只有两条：把闸门放宽到 ADR 0011 的分层，或换对批不敏感的精度或 kernel。后者未验证。

未验证，不写 0：

- HTTP 层整段 tok/s 的改前改后对照。
- air-1 上的任何数字。本轮没有复核 air-1 有没有这份仓库。
- 出厂 yaml 的 `max_num_seqs` 仍是 1。yaml 没改。

技术债只登记：`tcp://localhost:2333` 在 `nanovllm_omni/engine/stage_runner.py` 与
 `third_party/nano-vllm/nanovllm/engine/model_runner.py` 两处写死。

**2026-12-15 更新**：原先登记的第二条技术债（`batch_gate` 持锁 + `engine.generate` 同步等、
HTTP 还不是 step 级 admit）**已解决**——`BatchGate` 删除，控制面收敛成单一 engine loop
（`2c91246`：`nanovllm_omni/engine/executor.py` 的 `PipelineExecutor._engine_loop` 独占
`PipelineRunner`，per-request `Future` 交付），HTTP 请求进同一个 executor 输入队列、由调度器
每步 admit；攒批等待改由 `nanovllm_omni/engine/admission.py` 的 `ar_prefill_admission_*`
三个旋钮控制（默认全 0 = 关）。对照写法见
`docs/dev/continuous-batching-vs-upstream.md` 的「控制面」小节。
