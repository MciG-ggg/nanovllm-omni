# ADR 0022: talker 等价重写的范围、parity 门槛与验证环境

- Status: Accepted
- Date: 2026-11-09
- 关联: ADR 0007（talker 吞吐）、0011（parity 标准）、0017（talker 重写 + 窗口化）、
  0020（重写边界）

## 决定

CUDA 轨的**这一轮**做到：talker 的模型代码自己写（ADR 0020 的边界）+ parity 绿。
不做窗口化 KV，不做批处理。

## parity 门槛

按 ADR 0011 的三层，不另造标准：

| 层 | 判定 | 这次的闸门 |
|---|---|---|
| **P0 自洽** | 同引擎、同输入、同 seed 跑两次 | `audio_codes` 逐位相同 + WAV sha256 相同 |
| **P1 行为** | 与参照实现的 token 序列是否一致 | ~~重写版 vs vendor：同 prompt 同 seed 的 `audio_codes` 序列**逐位相同**~~；由下文三档判据取代 / 放宽 |
| **P2 数值** | 固定输入下数值是否在容差内 | teacher-forced 对照：audio logits 的 max abs diff 在容差内 |

**P1 判据修订（2026-11-10；依据 ADR 0021 §「二、「输出一致」的定义」）**：原来的逐位判据保留为 `EXACT` 档，但不再是唯一通过条件。对同 prompt、同 seed 的 vendor / 重写版比较，标准如下：

- `EXACT`：两臂的 `audio_codes` 序列逐位相同。
- `TOP_K_MATCH`：在第一个分歧位置，两臂各自选出的 code 都在对方同位置、同码本的 top-k 候选集合里。
- `FAIL`：不满足 `EXACT` 或 `TOP_K_MATCH`。

`EXACT` 仍是首选结果；三档标准放宽的是通过条件，不降低期望值。这样修订是因为本 ADR 下文已说明，重写版只计算最后一个位置的 `lm_head`，使 GEMM 从 `[T, H] × [H, V]` 变成 `[1, H] × [H, V]`；cuBLAS 可能选到不同的 kernel，导致 bit 漂移。正确实现因此可能不满足原 P1 的逐位判据。三档命名与首分歧位的交叉 top-k 判据沿用 ADR 0021；本闸门的 `EXACT` 按这里定义的 `audio_codes` 全序列逐位比较。

**P2 不是 bitwise，而且这一轮明确不追求 bitwise。** 理由（ADR 0011 §2 已经写了）：
只有固定整条栈时逐 bit 才有定义。重写会改变 GEMM 的形状——最直接的是
**`lm_head` 只算最后一个位置**（ADR 0007 的分解里写的就是"全 lm_head"，
而采样只取 `logits[0, -1, :]`）。这个改动数学上等价，但 GEMM 从 `[T, H] × [H, V]`
变成 `[1, H] × [H, V]`，cuBLAS 选到不同的 kernel，**bit 就变了**。

> 修正：早前把"`lm_head` 只算最后位置"称为"逐位等价的白捡"是错的。
> 它是**数学等价**，落在 P2 层。

P2 的容差参照 ADR 0011 §4.2 实测的 talker teacher-forced 对照
（max abs diff 0.0625 / mean 0.0047 / 124 个真实采样位置），加上 margin 后写死。

**注意 ADR 0011 §4.2 的现状**：talker 目前**没有自动闸门**，那条对照是一次性 harness。
所以这一轮要顺带把它变成测试——重写版与 vendor 版的对照从此可重复执行。

## 验证环境：WSL / RTX 3050

- **parity 基线必须在同一台机器上建立。** A800（SM80）与 RTX 3050（SM86）的
  fp16 GEMM kernel 不同 → 逐位基线不能跨机器。ADR 0014 已定"不跨机相减"。
- ADR 0007 / 0012 的全部基线都在 WSL 的 3050 上 → 在这台做，parity 数字能直接接上。
- **阻塞**：`mcigs-wsl` 的 tailscale 状态是 `offline, last seen 1d ago`，
  Windows 宿主也 `offline, last seen 12h ago`。
  2026-12-12 这台机器在线，文末数字就是这台 RTX 3050 的。跨到 air-1 的对照未验证。
- air-1（A800-80GB × 8）通着，但**没有现成环境**（系统 python 无 torch、
  无 conda env、PATH 里无 nvcc），且它是 ATG 那边在用的机器。
  要在它上面做，等于另起一条基线。

## 与 ADR 0017 的关系（返工量要说清）

ADR 0017 说"重写时窗口化 KV 一步到位，不做分桶过渡"。这一轮的范围是 dense 等价重写，
两者不矛盾，但**返工量必须诚实标注**：

| 部分 | 这一轮 | 下一轮（窗口化）要改什么 |
|---|---|---|
| embed / `embed_proj` / `codec_proj` / `spk_proj` | 写完 | 不动 |
| 层结构（RMSNorm、MLP、RoPE 的施加、residual） | 写完 | 不动 |
| 采样（8 码本、top-k、repetition penalty、交错调度） | 写完 | 不动 |
| 发射门 / 早退逻辑 | 写完 | 不动 |
| **attention** | 写 dense 版（全序列、无 cache） | **改成窗口版（cache + 最后 8 列）** |
| KV cache 管理 | 不写 | 新增 |

**返工量 = 一个 attention 子层 + 一套 cache 管理**，不是整个模型。
这是"先写 dense 版再改窗口"与"一步到位"之间真实的差别，写在这里是为了
让后面的人知道返工在哪，而不是以为要重写两遍。

## 后果

- 重写后的模型仍在 `nanovllm_omni/models/minimind_omni/talker.py`（`MiniMindTalker`、`TalkerAttention`、`TalkerKVCache`、`load_talker`）。驱动在 `talker_torch.py` 的 `TorchTalkerRunner`，
  checkpoint 目录只剩权重 + vendor 参照实现（ADR 0020）。
- **vendor 代码不删**——它是 P1/P2 的参照臂。运行时不加载它。
- 这一轮的产出是"等价 + 可重复执行的闸门"，不是性能。性能是窗口化之后的事。
- 这一轮不产出任何跨机可比的性能数字（ADR 0014）。

## 边界

- 本 ADR **不**决定重写代码的具体结构（类划分、张量布局），那是实现细节，
  按 AGENTS.md 的可读性要求写。
- 本 ADR **不**承诺这一轮结束 talker 的瓶颈——它只是把 talker 变成可改的代码。

## 实施记录（2026-11-09）

> **时效**：本节记录的是 2026-11-09 时点（`ce81c72`）的实施，行号与断言按当时的代码；
> 当前实现见「契约收口（2026-12-15）」。

### 做了什么

| 文件 | 内容 |
|---|---|
| `nanovllm_omni/models/minimind_omni/talker.py` | dense 等价重写：`RMSNorm` / `TalkerAttention` / `TalkerMLP` / `TalkerBlock` / `TalkerEmbedding` / `TalkerHead` / `MiniMindTalker`；`load_talker` 从 `pytorch_model.bin` 取 `talker.*`，去前缀后 `strict=True` 加载 |
| `nanovllm_omni/models/minimind_omni/talker_stage.py` | `TalkerStage` 默认 `talker_impl="rewritten"`；`extra["talker_impl"]="vendor"` 切回参照臂。驱动循环（采样、交错调度、repetition penalty、发射门、常驻 buffer）未改 |
| `tests/test_minimind_talker_parity.py` | P0（自洽）、P1（vendor vs rewritten 的 `audio_codes`）、P2（teacher-forced logits）三层常驻闸门 |

重写逐行对照的 vendor 部件：

- `TalkerModule.__init__`：layers / norm / lm_head / embed_tokens / codec_proj /
  embed_proj / text_scale / audio_scale / spk_proj / freqs 表。
- `TalkerEmbedding.forward`：8 个码本的 `base + adapter` 取平均。
- `TalkerHead.forward`：共享 base 加 8 个 rank-256 adapter。
- `MiniMindBlock.forward`：pre-norm、attention residual、MLP residual。
- `Attention.forward`：q/k 的 head-wise RMSNorm、RoPE 广播方式、
  `repeat_kv`、`seq_len > 1` 走 SDPA causal、`seq_len == 1` 走显式 softmax。
- `RMSNorm.forward`：fp32 归一化 + 乘 weight，再转回输入 dtype。
- `precompute_freqs_cis`：非 YaRN 分支（该 checkpoint `inference_rope_scaling: false`）。
- `MiniMindOmni.forward` 的 talker 段：`embed_proj(bridge)*text_scale +
  codec_proj(embeds)*audio_scale`，以及 `spk_emb` 的 codebook-0 mask。
- `stream_generate` 只取 `al[0, -1, :]`、`/0.2`、last-3 repetition penalty、
  `topk(50)` + `multinomial`：这些留在 `talker_torch.py` 的 `generate`。dense 批路径在 `talker_stage.py` 的 `advance` 里另有一份。

有意的语义差异：

- `lm_head` 只算最后一个位置（ADR 0022 正文已把它归为 P2 层，不是 bitwise）。
- talker 的架构参数从 `config.json` 读；vendor 用 `MiniMindConfig(hidden_size=...)`
  的默认值重建。该 checkpoint 上两者相等（8 heads / 4 kv heads / head_dim 96 /
  intermediate 2432 / eps 1e-6 / rope_theta 1e6 / max_position 32768）。
- 不实现 YaRN 分支、不建 dropout 模块（`dropout: 0.0`，eval 下无作用）。
- 重写版不保留 `past_key_value` / `use_cache` / `attention_mask` 参数：驱动只用
  `use_cache=False` 且无 mask，其余分支属于假想输入。

### parity 实测

| 层 | 结果 |
|---|---|
| P0 | **MPS 通过**：同 payload + seed 42 跑两次，`audio_codes` 逐位相同，24 帧；WAV sha256 相同。**MPS 数字不是 parity 结论**（ADR 0014） |
| P1 | **2026-12-12 mcigs-wsl：整组 4 passed / 0 skipped**。其中 P1 用例 PASSED，verdict EXACT，16 帧对 16 帧。早先的 IndexError 是 spy 挂在 __call__，不是判据错 |
| P2 | **同一轮通过**。212 个位置，max 0.03125，mean 3.013e-05。闸门 max ≤ 0.125 且 mean ≤ 0.01 |

P2 容差写死为 `max abs diff <= 0.125`、`mean abs diff <= 0.01`，即 ADR 0011 §4.2
实测值（0.0625 / 0.0047）的 2 倍；该实测含 0.05% 的 bridge 输入差，本闸门两臂输入
完全相同，只剩 lm_head 的 GEMM 形状差（ADR 0022 正文）。

本机（MPS，仅冒烟、不是闸门）的旁证：

- 修正一处 `RMSNorm` 返回 dtype 的 bug 后，重建版与 vendor 在相同输入上逐层输出
  完全相等（embed / embed_proj / codec_proj / 4 层 / norm）。
- 公开 `forward` 因 lm_head 尾位置差：max 0.0156 / mean 1.9e-5（一次随机输入）。
- 用生产驱动做 teacher-forced 回放：对比 220 个真实采样位置，max 0.03125 /
  mean 1.3e-5，argmax 全部一致。

WSL 上首次运行需回填的参照栈（ADR 0011 §3）：RTX 3050 4GB Laptop /
驱动 591.86 / CUDA 13.0 / torch 2.11.0+cu130 / transformers 5.16.1 /
Python 3.12.3 / fp16 / SDPA / `jingyaogong/minimind-3o` 本地目录 /
prompt `你好，请用一句话介绍你自己。` / `max_tokens=24` / seed 42。

### 返工量复核（对照 §「与 ADR 0017 的关系」）

对照表说下一轮只改「attention 一个子层 + cache 管理」。写完后这个估计**基本准确，
但少列了三处接线**：

1. `MiniMindTalker.forward` 的 RoPE 切片要从 `[:seq_len]` 改成按绝对位置
   `[start_pos:start_pos+len]`（窗口版每步 query 只有 8 列）。
2. `TalkerStage.__call__` 现在每步传 `bridge[:, :seq_len]` / `buf[:, :, :seq_len]`；
   窗口版要改成传 cache + 最后 8 列 + 当前位置。
3. cache 的生命周期要挂在 `TalkerStage` 上（每请求一份，请求结束释放）。

不动的部分与对照表一致：embed / 两个 proj / 层内 RMSNorm、MLP、residual / 采样 /
发射门 / 早退。`lm_head` 尾位置这一轮已经做完，下一轮也不再改。所以返工量仍是
「一个 attention 子层 + 一套 cache 管理 + 三处调用点」，不是重写第二遍。

### 窗口化的实施记录（2026-11-09）

窗口化 KV 已实现并接上驱动，默认仍走 dense：

| 位置 | 做了什么 |
|---|---|
| `talker.py` | `_LayerKVCache` / `TalkerKVCache`（每请求一份）；`_append_to_cache` 并入本步 k/v 后丢掉尾部 7 列；`_window_attention_mask` 显式掩码（窗口在 cache 末尾，`is_causal=True` 会挡掉缓存列）；`MiniMindTalker.forward` 的 RoPE 按 cache 长度取绝对偏移 |
| `talker_stage.py` | `extra["talker_kv"] = dense \| windowed`，**默认 dense**；windowed 与 vendor 实现互斥；`__call__` 按 `cache.length` 切窗口 |
| `tests/test_minimind_talker_windowed.py` | 模型级闸门（CPU fp32，逐窗口比对最后一位置的 8 个头的 logits）；cache 前缀长度的性质测试 |

**实测**：fp32 CPU 上，每一步、每一层，窗口版与 dense 版在**同一个绝对列**上的
偏差 < 1e-4。

两条要记住的教训：

1. **对照必须按绝对列对齐。** dense 每步的列数（`start_pos + step`）与窗口的
   列数（8）不同，拿 `dense[:, 0]` 对 `window[:, 0]` 会把绝对列 1 和 0 比在一起——
   第一次跑就是这么得到 8.36 的假偏差。正确的对照是 `dense[:, lo:lo+n]` 对
   `window[:, :n]`，其中 `lo = cache.length`。
2. **dense 也要逐步增长前缀**，不能一次喂满整条——真实驱动每步只多一列。
   一次喂满 vs 逐步喂满不是同一件事（后者才是 stage 的形状）。

**仍未验证**：stage 级（`audio_codes` 逐位相同）在 CUDA 上验；窗口版的 P1/P2 parity；
窗口化后的吞吐数字（需要 WSL）。

### 下一轮的起点：cache 的语义已经想清楚（2026-11-09 补记）

窗口化的实现试到一半被中断（未提交，已回退）。留下的唯一有价值的东西是 cache 的
**语义**，记在这里，下一轮不用重新推：

- **窗口宽度 = 8**（= 码本数）。vendor 的发射门读的是对角线
  `audio_codes[i][step - 7 + i]`，所以只有最后 8 列还可能变，更早的列已经定型、
  可以缓存（ADR 0017）。
- **每层一份 cache**，`[B, H, T, D]` 的 keys / values。
- **每步 extend 之后要丢掉尾部 7 列**：窗口含本步新增的那一列共 8 列，
  尾部 7 列下一步会被重算，所以不进 cache。
- **cache 的长度就是下一步窗口的绝对起始位置**——RoPE 要按这个偏移取表，
  不是按 `[0:len]`（这是上面第 1 处返工点）。

为什么没有保留那半份代码：窗口版的数值正确性必须在 CUDA 上验 P1/P2
（ADR 0022 的门槛），本机验不了；留着半份实现等于留一段没人验证过的死代码。
**代码等能验的时候再写，语义先记在这里。**

### 未做 / 已知问题

- P1 / P2 的 WSL 基线见文末。复现用 `.venv/bin/python`，并设置 `MINIMIND_PARITY_MIMI_DIR=/home/mcig/mimi`。不要用 `uv run`。
- `load_talker` 只读 `pytorch_model.bin`（当前 checkpoint 的形态）；vendor 参照臂
  仍保留 safetensors 回退。若 checkpoint 改成 safetensors-only，默认路径要补。
- speaker embedding 路径保留了 vendor 语义，但它从未被赋值（ADR 0011 §5 的既有
  缺口，本轮不变）。
- P0 的 bridge 是固定合成张量：thinker 的 fork attention 需要 CUDA/triton，MPS 上
  跑不了。P0 因此只验证 talker + code2wav 的确定性，不验证端到端 thinker 输出。

## 阶段 3 实测（2026-12-12，mcigs-wsl，RTX 3050 4GB）

> **时效**：本节的数字与「技术债」记录的是 2026-12-12（`491a9cb`）时点的实现，
> 行号与断言按当时的代码；当前实现见「契约收口（2026-12-15）」。

原始日志：`/tmp/stage3-wrap/pytest-p1p2.log`、`/tmp/stage3-wrap/measure.log`、`/tmp/stage3-wrap/pytest-dense-ref.log`。数字对应 `491a9cb`。出厂 yaml 三个 stage 的 `max_num_seqs` 都是 1，有效 cap = `min(max_capture_bs, max_num_seqs)`。表里的批化不是出厂行为。

### P1 / P2

`MINIMIND_PARITY_MIMI_DIR=/home/mcig/mimi .venv/bin/python -m pytest tests/test_minimind_talker_parity.py -vv --tb=short -rA`

`4 passed, 1 warning in 35.05s`。0 failed，0 skipped。

| 用例 | 结果 |
|---|---|
| `test_audio_code_parity_verdict_uses_top_k_candidates` | passed |
| `test_talker_and_code2wav_are_deterministic` | passed |
| `test_rewritten_audio_codes_match_vendor` | passed，verdict `EXACT`，16 帧对 16 帧 |
| `test_rewritten_audio_logits_match_vendor` | passed，212 个位置，max `0.03125`，mean `3.013e-05` |

P1 是 greedy（`temperature=0`）。帧数不同一律 FAIL。`TOP_K_MATCH` 要双向互含，只看第一个分歧位，`step = frame_index + codebook_index + 1`，K=5。这些是代码实际判法。早先全量里的 P1 `IndexError` 是 spy 还挂在 `__call__`，dense 已改走 `finish`。判据没有改。

这张表不是 `tests/test_talker_batch_parity.py`。那条是合成 bridge、CPU fp16、1 passed，不是 skip。

### 窗口化 CUDA

logits 阈值定为 max ≤ 0.125 且 mean ≤ 0.01。依据是 ADR 0011 §4.2 同机 3050、fp16、teacher-forced 实测 max 0.0625 / mean 0.0047，ADR 0022 取约 2 倍。这次 5 个 seed 的 max 都是 0.0625，mean min/median/max = `0.003344 / 0.003867 / 0.004217`。logits 在闸门内。码不由这组阈值推出。

| seed | dense 帧 | windowed 帧 | 码判据 |
|---:|---:|---:|---|
| 42 | 24 | 24 | TOP_K_MATCH |
| 7 | 0 | 0 | EXACT |
| 1 | 11 | 21 | FAIL |
| 11 | 9 | 24 | TOP_K_MATCH |
| 99 | 0 | 0 | EXACT |

allocated min/median/max：dense `216.16 / 216.34 / 216.62` MiB，windowed `318.53 / 318.67 / 318.69` MiB。reserved：226 对 336 MiB。

窗口化 KV 不改行为就过不了码这一档。5 个 seed 里 0 次拿到非空且逐位相同。seed 7 和 99 的 EXACT 是两臂都 0 帧：`tests/test_minimind_talker_parity.py` 的 `audio_code_parity_verdict` 在两个序列相等时直接返回 EXACT，空列表也算。seed 1 是 11 帧对 21 帧，是窗口宽度 8 与 `can_emit_frame` 的行为分岔，阈值再宽也盖不住。logits 过闸门不等于码过闸门。

### dense advance 对参考 generate

`CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_talker_dense_vs_reference.py -vv --tb=short -rA`

`1 passed, 1 warning in 2.84s`。0 skipped。CPU fp32，一条 bridge，seed 0，12 步。dense `advance`、dense `generate`、windowed `generate` 三份 `audio_codes` 逐字节相同。这是第三档，方向是同一重写版的两条路径，不是 P1 的 vendor 对 rewritten。它盖不住上面 CUDA fp16 那张码表。

### 批化

等长 CUDA fp16、5 个 seed：serial wall min/median/max `184.2 / 354.4 / 546.6` ms，batch `103.6 / 281.1 / 338.2` ms。逐字节比较是 False、False、False、False、True，只有 seed 99 相同。这是硬冲突，不是收益取舍：fp16 归约顺序变了，ADR 0005 的闸门是逐字节，两者在 fp16 上互斥。不等长直接 `ValueError: talker batch rows have different sequence lengths: [8, 12]`，代码拒绝右补齐。架构没改。出厂 `max_num_seqs` 仍是 1。解法只有两条：把闸门放宽到 ADR 0011 的分层，或换对批不敏感的精度或 kernel。后者未验证。

### 技术债（只登记）

- `nanovllm_omni/engine/stage_runner.py:95` 与 `third_party/nano-vllm/nanovllm/engine/model_runner.py:142` 写死 `tcp://localhost:2333`，没有端口参数。测试里的端口探测是权宜。正解是 engine 接收端口。本阶段不改。（**该路径 `nanovllm_omni/engine/stage_runner.py` 在 `f8c8607` 后已不存在**，runner 现位于 `nanovllm_omni/backend/torch_runner.py`；2026-12-15 起 rendezvous URL 可经 `NANOVLLM_RENDEZVOUS_URL` 覆盖，见 `third_party/nano-vllm/nanovllm/utils/dist_env.py` 的 `rendezvous_url`。上面是当时的记录原文。）
- 入口的 8 ms 窗口是补丁——**已作废**（2026-12-15，`2c91246`）：`BatchGate` 已删除，控制面收敛成单一 engine loop（`PipelineExecutor._engine_loop` 独占 `PipelineRunner`，per-request `Future` 交付），HTTP adapter 直接走 `engine.generate()`，与离线调用同一条 loop。原句「这是下一阶段的候选，阶段 4 不做」：**其前提（让 HTTP 也按 step 收请求）已被阶段 3 满足**——请求现在进同一个 executor 输入队列，由调度器每步 admit（`engine/admission.py`）。阶段 4 不重做这件事。

## 契约收口（2026-12-15）

ADR 0017 的「重写」结论不变，但驱动的**接口形状**收了一次：`TalkerStage` 不再直接摸
runner 的私有属性。

- **`TalkerRunner` 协议补了三个公共成员**：`device`、`model_dtype`、`logits(...)`
  （`nanovllm_omni/models/minimind_omni/talker_recipe.py` 的 `TalkerRunner`）。`TalkerStage`
  改用这三个公共接口，`runner._device` / `runner._model` / `runner._logits` 的访问全部删除；
  `tests/test_minimind_talker_mlx_stage.py::test_talker_stage_uses_only_public_runner_contract`
  用一个只实现协议成员的假 runner 钉住这件事（假 runner 的 `generate()` 直接抛错，确保 dense
  路径走 `logits()`）。
- **采样数学逐字未动**：`talker_torch.py` 与 `talker_mlx_runner.py` 这一轮只加了属性与
  `logits(...)` 转发，采样、repetition penalty、发射门的代码没有改。**这是刻意保持的**——
  数值行为归本 ADR 的 parity 闸门管，不归接口重构管。
- **闸门仍全部在位**：`tests/test_talker_batch_parity.py`、
  `tests/test_talker_dense_vs_reference.py`、`tests/test_minimind_talker_mlx_stage.py`
  在 Mac 上绿；`tests/test_minimind_talker_parity.py`（本 ADR 的 CUDA 闸门）保留未被删改，
  **CUDA 真卡未验证**（WSL 不可用）。
- 同一轮里 `DiffusionOutput` 拆了 `images` / `actions`（`nanovllm_omni/diffusion/interface.py`），
  `ActionArtifact` 不再塞进 `images`；这与 talker 无关，记在这里只为说明「同一批契约收口」
  的范围。
