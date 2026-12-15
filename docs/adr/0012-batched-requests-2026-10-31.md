# ADR 0012: 请求生命周期与批处理（对齐 vllm-omni 的形状）（2026-10-31）

- Status: Accepted
- Date: 2026-10-31
- 关联: ADR 0005（图策略在 stage，不在 DeployConfig）、0007（minimind 吞吐基线）、
  0010（并发不是杠杆）、0011（一致性分层标准）

## 问题

`PipelineRunner.run()` 是"请求即控制流"：一个请求从头走到尾，下一个请求才开始。
于是任何 stage 都不可能同时看到两个请求，批处理无从谈起，多请求吞吐 = 1 / 单请求 wall。

参考实现 `vllm_omni` 的形状是：

- **每个 stage 自己持有请求队列**，批由那个 stage 的 scheduler 从队列里选，
  不是由上层拼一个"批对象"；
- orchestrator 只做路由（stage N 的输出 → stage N+1 的队列）和生命周期；
- **默认不设等待窗口**：批只来自"恰好同时在队列里"的请求，想攒批要显式开
  等待窗口并付首请求延迟；
- **AR stage 的 `max_num_seqs` 生产配置 ≥ 4**，codec 类 stage 常常是 1；
- **跨 batch size 不承诺逐位等价**（上游 vllm-omni 的 `docs/configuration/stage_configs.md`：
  "Floating-point decoder outputs can differ across batch sizes; this PR does
  not claim bitwise or quality equivalence"）。

## 改动

### 1. stage 自己持有队列

新增 `engine/stage_engine.py`：

- `StageRequest`：排队中的一个请求（`request_id` + payload + sampling）。
- `StageEngine`：队列 + `add_request` / `has_pending` / `step`。
  默认策略是一次服务一个请求；能批的 stage 覆写 `step`。

各 stage 类（`TalkerStage`、`MiniMindOmniCode2Wav`、`SmolVLMStage`、
`SmolVLAVlmStage`、`DiffusionRunner`）继承 `StageEngine`，`__call__` 不变。

### 2. runner 只做路由

`engine/runner.py` 的公开形状对齐 `vllm.LLMEngine`：

| 方法 | 作用 |
|---|---|
| `add_request(prompt, sampling, request_id)` | 把请求放进第一个 stage 的队列 |
| `step()` | 让一个 stage 服务它持有的请求，把完成的推到下一个 stage |
| `has_unfinished()` | 是否还有请求在飞 |
| `run(prompt, sampling)` | `add_request` + drain，单请求调用方的便捷形式 |

调度策略是**对持有请求的 stage 轮转**（`self._next_stage` 游标）。参考实现每个
轮次轮询所有 stage、服务就绪的那个；单卡单进程上轮转是它的对应物。早期版本
"最早 stage 优先"会让新到的请求插到在飞请求前面（完成顺序倒挂），轮转消掉了
**这个入口处的**倒挂——但批内部的请求仍然受队头阻塞，见“边界”。

`process_input`（stage 之间的桥）挪到"提交给下一个 stage 时"执行，即边界处。

### 3. thinker 的批解码

`models/minimind_omni/stage_runner.py::decode_minimind` 收一组请求：

- 一个 fork `Scheduler` 装 N 个 `Sequence`，批多大由 `max_num_seqs` 决定；
- **每个序列一个 `torch.Generator`**：有 seed 时按该请求的 seed 播种，没有时从
  全局 RNG 抽一个（新建的 generator 自带固定默认种子，否则所有无 seed 的请求
  会抽到同一条流）。请求抽到的随机数因此不依赖它和谁同批——这是并发下
  "同 seed 同输出"的前提；
- bridge 行按序列累加：prefill 时各序列的 token 在 buffer 里是打包的，
  按 `num_scheduled_tokens` 切段；decode 时每序列一行；
- `stop_hit` 只结束命中它的那条序列（把该序列的 `max_tokens` 收到当前
  completion count，让 fork 自己的 `postprocess` 收尾），不打断同批其他请求。

`models/minimind_omni/thinker.py` 的 bridge 写入合并成一个固定切片
（`_bridge_buffer[:seq_len]`），prefill 和 decode 共用；bs=1 时与改动前逐位等价。

### 4. 入口先入队再 drain

`PipelineExecutor.run_many` / `submit_many` 与 `Omni.generate` / `AsyncOmni.generate`
改为：先把全部请求放进队列，再 drain。**这是批能形成的唯一入口**：晚到的请求
不会和已经在跑的请求拼批（与参考实现默认 `request_batch_max_wait_ms == 0` 同义）。
`py_generator=True` 仍然逐条执行，因此不批。

> 2026-11-11 更新：这条边界已由 ADR 0026 的增量式 step 取消。请求可以在两步之间
> `add_request`，下一步就被 prefill 并加入运行中的批。默认仍 `max_num_seqs: 1`，
> 所以以上描述只在显式开批时不成立。
>
> 2026-12-15 更新：执行侧已改成**单一 engine loop**（`nanovllm_omni/engine/executor.py`
> 的 `PipelineExecutor._engine_loop` 独占 `PipelineRunner`，per-request `Future` 交付），
> `BatchGate` 已删除。攒批不再靠入口线程的窗口，而是调度器里的准入策略
> （`nanovllm_omni/engine/admission.py` 的 `ar_prefill_admission_*`，默认全 0 = 关）。
> `AsyncOmni.generate` 改走 `stream_many`，按完成顺序逐个 yield。详见
> `docs/dev/continuous-batching-vs-upstream.md` 的「控制面」小节。

### 5. 部署形状：能力就位，默认仍是每步一个

`nanovllm_omni/deploy/minimind_omni.yaml` 的 thinker 保持 `max_num_seqs: 1`。
能力已经接上（把它调高就能批），但**现在调高是净亏**，见实测。

参考实现的 AR stage 是 `max_num_seqs >= 4`（`.claude/skills/add-tts-model/SKILL.md:180`）；
我们暂不跟这一条，因为参考实现的 AR stage 和 codec stage 是**并发引擎**，
批起来能真正重叠，而单卡上 talker 必须等 thinker，批只是把同一份工作重新排队。

### 6. 图策略：只捕获 bs=1

fork 的 `capture_cudagraph` 把各 batch 尺寸的图捕获进**同一个 memory pool**，
先大后小。与更大的尺寸一起捕获的 bs=1 图会换归约顺序：最终 logits 仍一致
（token 相同），但 bridge 行（中间 hidden state）差最后几位，于是 graph 与 eager
不再产生逐字节相同的音频。
（**2026-12-12 复验：这段的归因被证伪——池不是原因，dynamo cache 是。见本节末尾的
「2026-12-12 复验更正」。**）

因此 stage 默认 `max_capture_bs = 1`：**只捕获单请求的图**，bs>1 走 eager。
这让 bs=1 路径与 ADR 0007 记录的配置逐字节一致。代价是 bs>1 没有图可用：
eager 的每步 host 派发约为 graph 的 4 倍（ADR-0007：2250 ms vs 580 ms），
所以那个配置下 thinker 批起来反而更贵（见“批处理确实摊开了”一节）。
`extra["thinker_max_capture_bs"]` 可以抬高这个上限，bench 用它对比。
**注意有效上限是 `min(max_capture_bs, max_num_seqs)`**：
`deploy/minimind_omni.yaml` 的 `max_num_seqs: 1` 会把它压回 1，只抬
`thinker_max_capture_bs` 而不动 `max_num_seqs` 不会多捕任何桶（2026-12-12 实测）。

### 2026-12-12 复验更正：池不是原因，dynamo cache 是

上面的归因被实测证伪。共用 memory pool **不**改变 bs=1 的字节。真正的原因是
`torch._dynamo` 的默认 `cache_size_limit = 8`：捕获 8/4/2/1 会为每个 bucket 编一份
新的 RMS specialization，编到更大的桶时把 bs=1 的那份逐出了；被逐出之后，bs=1 的
图回放写出另一份 bridge。把 `cache_size_limit` 抬到 64（实测值）就不再逐出。

三臂对照（同一条 prompt、seed=7、`max_tokens=16`、fp16、`max_num_seqs=8`，
每臂独立进程，两张 thinker 装不进 4 GB）：

| 臂 | 捕获的桶 | `cache_size_limit` | WAV sha256 |
|---|---|---|---|
| cap=1 | `[1]` | 8 | `085a55ed…c2d7c1` |
| cap=8 | `[1, 2, 4, 8]` | 64 | `085a55ed…c2d7c1` |
| cap=8，捕获前把 cache 压回 8 | `[1, 2, 4, 8]` | 8 | `4754ccab…a3dabd` |

后两条臂共用同一个 pool、捕获同样的四个桶，唯一变量是 dynamo cache：抬到 64 就回到
cap=1 的字节。`tests/test_minimind_graph_parity.py` 在默认 cap=1 下仍为绿。

因此原计划的「bs=1 单独一个 pool、bs≥2 另一个 pool」（选项②）**在实施前取消**：
单 pool 加把 `cache_size_limit` 抬到 ≥64 已经两全。

同轮补测（`0c3adba` 加未提交的 BM-3 改动；RTX 3050 4GB，torch 2.11.0+cu130）：

- **图命中**（同 session A/B，14 轮）：cap=1 的 decode 步 `graph_hits` 全 0、缺桶 240；
  cap=8 是 `bs2=120 bs8=120`、缺桶 0。
- **join B**（从到达算）runs=7 的 min/median/max：cap=1 `243.40 / 269.31 / 289.76` ms，cap=8 `106.53 / 111.88 / 120.67` ms。join 整段 cap=1 `262.50 / 293.51 / 307.63`，cap=8 `123.31 / 131.64 / 138.95`。join / serial B 3.490× → 1.348×，需要 `max_num_seqs > 1`。median 就是原来的 p50。分布在 perf 文档，commit 是 `0c3adba`。
- **bs=1 单请求稳态**：抬 cache 后 cap=8 不再比 cap=1 慢（中位数 311.9 对 362.9 ms，
  跨进程、区间重叠，不把差值当结论）。

`cache_size_limit = 64` 在别的模型形状上够不够、talker / code2wav 各自 stage 的多桶
行为、单桶捕获失败路径、bs=1 的图命中率，都**未验证**。talker 真权重路径的批化
parity、HTTP 层整段 tok/s 的前后对照，同样未验证。

上面的 cap=8 收益（图命中、join、吞吐）需要 `max_num_seqs > 1`。出厂
`deploy/minimind_omni.yaml` 三个 stage 的 `max_num_seqs` 都是 1，所以这些数字
不是出厂配置的行为。yaml 没有改。

## 实测

WSL2 RTX 3050 4GB，torch 2.11.0+cu130；权重 `~/models/minimind-3o`；
`HF_HUB_OFFLINE=1`。口径：`python tools/experiment.py --experiment minimind --only batch`
与 `--only batch-graphed`（`--max-tokens 120 --seed 7 --runs 5 --warmup 1`），
warmup 在计时外，wall 取 5 次 p50。

两格的区别只有 `thinker_max_capture_bs`（`batch` = 1，即默认；`batch-graphed` = 8）。

**两格都需要把 `nanovllm_omni/deploy/minimind_omni.yaml` 里 thinker 的
`max_num_seqs` 临时改成 8**，否则仓库的默认值 1 会把每个请求串行化
（`_stage_args` 让 deploy 的值优先于调用方，所以 bench 无法从命令行覆盖它）。
测完改回 1。这是下面数字的完整复现条件，少这一步就复现不了：

### 只捕获 bs=1（默认配置下批走 eager）

| batch | wall ms | 每请求 ms | req/s | 峰值显存 |
|---|---:|---:|---:|---:|
| 1 | 2810 | 2810 | 0.36 | 1090 MiB |
| 2 | 6954 | 3477 | 0.29 | 1094 MiB |
| 4 | 15019 | 3755 | 0.27 | 1136 MiB |
| 8 | 31107 | 3888 | 0.26 | 1144 MiB |

### 每个 bucket 都捕获成图

| batch | wall ms | 每请求 ms | req/s | 峰值显存 |
|---|---:|---:|---:|---:|
| 1 | 2859 | 2859 | 0.35 | 1090 MiB |
| 2 | 5656 | 2828 | 0.35 | 1094 MiB |
| 4 | 13475 | 3369 | 0.30 | 1136 MiB |
| 8 | 29696 | 3712 | 0.27 | 1144 MiB |

### 结论：今天就发是净亏

和"8 个请求各跑一次"比：`8 × 2810 = 22480 ms`。两种配置都更慢——
31107 ms（+38%）和 29696 ms（+32%）。**所以 thinker 的 `max_num_seqs`
默认留在 1**，批处理作为能力存在，等 talker 不再是瓶颈再打开。

原因是 talker：单请求 wall 2810 ms 里 talker 占 2360 ms（84%），
而 talker 一次只服务一个请求、每步重算整条音频序列。批处理只作用于 thinker，
救不了这 84%。

### 批处理确实摊开了 thinker 的派发

thinker 阶段自身的耗时（整批，`batch-graphed` 那格）：

| batch | thinker ms（整批） | 每请求 |
|---|---:|---:|
| 1 | 449 | 449 |
| 2 | 598 | 299 |
| 4 | 1170 | 292 |
| 8 | 2086 | 261 |

8 个请求一共 2086 ms，而单跑是 8 × 449 = 3592 ms。每请求 449 → 261 ms。
**这就是批处理真正的收益**，只是它被 talker 淹没了，而且在
`max_capture_bs=1` 的默认配置下 bs>1 走 eager，thinker 反而更贵（8 个请求
3737 ms）——eager 的每步 host 派发是 graph 的约 4 倍（ADR-0007：2250 vs 580 ms）。

## 一致性

按 ADR 0011 的分层：

- **P0 自洽**（同引擎、同输入、同 seed、同批组成，跑两次相同）：成立。
- **P1 行为**（thinker 的 token 序列）：批内与单跑逐个相同。这条是用
  `pipeline="minimind_o_thinker_only"` 直接比对文本测出来的，**但那个脚本没有进 git**
  （它测的是现象，不是可复现的闸门），所以它是一条本地观测，不是仓库里的闸门。
  要把它变成闸门，需要给 bench 的 `batch` 子命令加一个 thinker-only 变体，
  比对文本而不是音频。本文没有做这件事。
- **音频**：**不承诺**跨批组成逐字节相同。批处理把多个序列打包进一次 prefill，
  kernel 选择随之改变，bridge 行差最后几位；talker 对 bridge 敏感（ADR 0007 记录的
  bridge 捕获分歧），所以帧数可能不同。

bench 的 `same_audio` 列现在只能部分覆盖这件事：它拿每个请求与它自己的单跑比，
但默认只有 6 个 prompt，`batch = [prompts[i % len(prompts)]]`，所以 bs=8 里有
2 个请求是重复的 prompt。两格实测都是 `8/8`，但那是 6 个不同 prompt + 2 个重复，
不是 8 个不同 prompt —— **不要把 `8/8` 读成“8 个互不相同的请求都逐字相同”**。

结论落在 ADR 0011 已经列出的原因里（“serving 的 batch 形状会改变 GEMM 与 kernel
选择”）。bs=1 的路径仍然逐字节一致，ADR 0005 / 0007 的闸门不变
（`tests/test_minimind_graph_parity.py` 在 `max_capture_bs=1` 下为绿）。

## 边界（明确没做到的）

- **晚到的请求不拼批**：`add_request` 发生在第一个 step 之后，就只能自己跑。
  与参考实现默认不设等待窗口一致；要攒批就得引入等待窗口，代价是首请求延迟。
  （2026-11-11：已由 ADR 0026 取消，保留原文作当时的记录。）
- **HTTP 入口可以拼批，但没有时间窗口**：`serving/openai_adapter.py` 每个请求只带一个
  prompt，能否与别人同一步取决于两点——`max_num_seqs`（出厂仍是 1，所以默认实际不拼）
  与 loop 取队列之前还有没有别的请求在排队。`BatchGate` 删除后没有按时间攒批的窗口，
  只靠自然重合。（原来的写法是「服务路径永远 `bs=1`，批只出现在 `Omni.generate(list)` /
  `run_many`」，那句从 2026-12-15 起不成立。）
- **talker / code2wav 不批**：`max_num_seqs: 1`，每步一个请求。
- **默认不批**：`max_num_seqs: 1`，理由见“结论”。
- **一个 step 会跑完整批**：`decode_minimind` 循环到 `scheduler.is_finished()`，
  所以批里最先 EOS 的请求也要等到最慢的那个到达 `max_tokens`。它经历的延迟是
  `batch max`，不是它自己的。参考实现能让每个请求先跑完先出。
- **`stage_ms` 的语义变了**：每个请求记的是它经历的那个 stage 的 wall。同一个
  批里 thinker 的 N 个请求会得到**相同**的 thinker 值（整批耗时），而 talker
  因为一次一个，记的是各自的耗时。两者不能相加，也不该横向比较。
- **`AsyncOmni.generate` 按完成顺序逐个 yield**（`executor.stream_many`，2026-12-15 起）：
  同一批提交、谁先完成谁先出，不再是整批齐了才返回。这仍然不是 token 级流式。
- **`input_sources` 已被删除（2026-12-15，见「修正」）**：它从来没被读过，所有现有
  pipeline 都是线性的；留着一个永不读的字段比删掉更容易误导。改非线性拓扑时再按需求
  设计，不要复活它。

## 修正（2026-12-15）：控制面收敛与零消费者配置字段清理

阶段 3 + 阶段 4 之后，本 ADR 的两块内容过时了，按代码的实际形状改写如下。

**控制面**：执行侧不再是「调用方进 `run_many` 全程持锁 + drain」，而是
`nanovllm_omni/engine/executor.py` 的 `PipelineExecutor._engine_loop` —— 一个后台线程独占
`PipelineRunner`，调用方只投 `_Submission` 并拿 per-request `Future`；`BatchGate` 已删除，
HTTP adapter 直接走 `engine.generate()`。攒批的等待不再是入口线程的时间窗口，而是调度器内的
准入策略（`nanovllm_omni/engine/admission.py` 的 `ar_prefill_admission_min_batch` /
`max_wait_ms` / `min_running`，默认全 0 = 关）。`AsyncOmni.generate` 走 `stream_many`，
按完成顺序逐个 yield。

**配置字段清理**：删掉五个零消费者字段与两个死载荷字段——

| 位置 | 字段 | 删除理由 |
|---|---|---|
| `config/registry.py` `StageConfig` | `input_sources` | 全仓无读取者；现有 pipeline 全线性 |
| 同上 | `diffusers_class_name` | 明写 placeholder，无人设置 |
| `config/registry.py` `PipelineConfig` | `hf_config_predicate` | 全仓无设定者 |
| 同上 | `supported_pipeline_kinds` | 永远只剩 `("full",)` |
| `config/registry.py` `DeployStageConfig` | `devices`（含 `_parse_devices`） | 只抄进 `args.extra`，无消费者 |
| `models/smolvla/stage_processors.py` | `ActionInputPayload.chunk_len` / `action_dim` | `action_stage` 从不读取 |

`StageConfig.kind` **保留**，但语义收窄为「声明式拓扑元数据」：`config/registry.py` 的
`StageConfig` docstring 写明它只做校验与 pipeline 检视，**执行派发走 `stage_factory`**。
这不是半悬空——它有校验消费者（`__post_init__` 检查必须是 `StageExecutionType` 成员）。

**批处理语义不变**：出厂 `max_num_seqs` 仍是 1，本章前面关于「一个 step 跑完整批」「`stage_ms`
同批相同」的边界描述仍然有效。

## 复现

```bash
# 复现：先把 deploy 里 thinker 的 max_num_seqs 改成 8，跑完改回 1。
python tools/experiment.py --experiment minimind --only batch
python tools/experiment.py --experiment minimind --only batch-graphed
```

原始 CSV 在 `docs/perf/experiments/minimind/`（本地产物，不进 git），
里面 `same_audio` 列两格都是 `8/8`——但读法见上面“一致性”一节：
默认只有 6 个 prompt，bs=8 里有 2 个是重复的。

## MLX thinker 重测（2026-12-12）

上面「bs=8 是净亏」是 CUDA 整段请求。这里只测 MLX thinker 的 dense batch，
不代替那段结论。talker 的 `generate` 仍是一条请求，code2wav 仍是 torch，整段未验证。

MacBook Air / Apple M2 / 16 GB。mlx 0.32.4、mlx-lm 0.32.2、torch 2.11.0。
`MlxStageRunner`，`float16`，cache 是 mlx-lm `BatchKVCache`，无图。
没有调 `sample()`，所以没有 `engine/sampling.py` 的主机同步。
TTFT 是 `prepare_prefill` + `forward` + `mx.eval`。
吞吐 = `32 * bs / p50`。p50 = `sorted[n//2]`。
`deploy` 的 `max_num_seqs` 仍是 1。这张表是 runner 直接组批。

### 参差 prompt

四条文本，thinker tokenizer 的实际长度是 2 / 5 / 11 / 18：
「你好。」「介绍一下你自己。」「请用三句话说明什么是连续批处理。」
「什么是 paged attention？它解决什么问题？请简短回答。」
bs 大于 4 时按这个顺序循环。批内左补齐到最长行。
TTFT 是宽度为 bs、长度为该批 `max_len` 的一条 dense prefill，不是各行平均长度的代价。
bs=4 与 bs=8 的 `max_len` 都是 18。TTFT 仍随宽度上升。
decode 每行用自己的 argmax，再跑 32 步。warmup 2。然后 5 轮，
轮内顺序在 `1,2,4,8` 与 `8,4,2,1` 之间交替。

| bs | 行长度 | max_len | TTFT p50 | decode 32 p50 | tok/s |
|---:|---|---:|---:|---:|---:|
| 1 | 2 | 2 | 4.061 ms | 97.596 ms | 327.88 |
| 2 | 2, 5 | 5 | 4.386 ms | 141.727 ms | 451.57 |
| 4 | 2, 5, 11, 18 | 18 | 7.592 ms | 158.345 ms | 808.36 |
| 8 | 2, 5, 11, 18, 2, 5, 11, 18 | 18 | 11.171 ms | 173.757 ms | 1473.32 |

命令：`.venv/bin/python -m nanovllm_omni.bench.mlx_batch thinker --shape ragged`。

decode wall 从 97.596 ms 到 173.757 ms（1.78×），token 数是 8×。
在这个 thinker 上，bs=8 仍不是净亏。不能拿这张表去减 CUDA 的整段数字。

### 同一 prompt 重复（退化批，仅对照）

prompt「你好。」2 token，同一个 prompt 重复成批。
decode 是同一条 greedy token。每个 bs 先 warmup 一次。然后 5 轮交替。
TTFT 几乎不随 bs 变，因为每行都是 2 token。这张表不能代表长度参差的 serving。

| bs | TTFT p50 | decode 32 p50 | tok/s |
|---:|---:|---:|---:|
| 1 | 3.654 ms | 89.334 ms | 358.21 |
| 2 | 3.630 ms | 126.181 ms | 507.21 |
| 4 | 3.794 ms | 129.264 ms | 990.22 |
| 8 | 4.057 ms | 132.870 ms | 1926.70 |

命令：`.venv/bin/python -m nanovllm_omni.bench.mlx_batch thinker`。
