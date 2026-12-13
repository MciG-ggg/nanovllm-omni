# CUDA 轨 chunked prefill 的 TTFT 代价与队首阻塞修复（2026-12-13）

一句话：600 token 的 prompt，`budget=128`（切 5 块）TTFT **min 65.198 ms**，`budget=640`
（整块不切）**min 12.603 ms**，min 差 **52.594 ms**，两个分布**完全不重叠**。但这个差是
**SDPA 回退的 paged 路径**上的代价（累计 gather 1880 个 token），**不能推成「切块天生贵 5 倍」**。
同一轮还把队首阻塞修复量成了整数：短请求 `admit_step` **3 → 1**，7/7 零波动。

## 1. 环境与口径

| 项 | 值 |
|---|---|
| 机器 | WSL2，RTX 3050 4GB Laptop（机器信息见 `.bench/2026-12-12/runA.log:3`、`:7`） |
| 父仓库 | `26f4698`（探针 `chore(bench): 增加队首阻塞与切块 TTFT 只读探针`） |
| 子模块 | `0fec320` |
| 探针脚本 | `tools/probe_head_of_line.py`、`tools/probe_serial_ttft.py`（均在 `26f4698`）；扫描原型 `.bench/2026-12-13/probe_ttft_sweep.py`（未入 git） |
| 采样 | 每个预算 N=50，warmup 5，**同进程交替** |
| 上卡前 GPU 状态 | `0 MiB / 0 % / 45 °C / 1702 MHz / throttle 0x0`、`compute_apps=none`（`probe-ttft-sweep-sentinel.log:4-5`，probe 启动时记的） |
| 原始日志 | `.bench/2026-12-13/probe-serial-ttft.log` sha256 `1f9aecc4…ef6d7`、`probe-hol-prefix.log` `c8202666…1245`、`probe-hol-fix.log` `f5c81a32…9fc2`、`probe-ttft-sweep.log` `fcd5cbce…56029e`、`probe-ttft-sweep-sentinel.log`、`probe-hol-pytest-prefix.log` `30a088cc…`、`probe-hol-pytest-fix.log` `1ab9905d…`。整个 `.bench/` 已被 `.gitignore` 忽略（`2a78484`），日志只作本地可追证据 |
| 计时口径 | TTFT = `add()` → 第一次检测到 `state.generated` 非空；**检测发生在 `step()` 返回之后，含 post-step Python 开销**。`admit_step` / `finish_step` 是整数步号 |

**这个口径对两档公平，但不完全对称**：两档都被同样的 post-step 开销覆盖，只是切 5 刀那档被覆盖 5 次、
整块那档只被覆盖 1 次。所以「切 5 刀 vs 不切」的差里含一小段 Python 开销量级的成分，
绝对毫秒略高于纯 GPU 时间；结论（差 50–66 ms、两分布不重叠）不受影响，但不拿它当纯 kernel 时间。

**为什么必须同进程交替**：12-12 已经量出跨进程同 shape 的 p50 能飘 ±30%
（`docs/perf/cuda-mixed-batch-2026-12-12.md` 第 8 节），而这个实验要分辨的量级是几十毫秒、
且两档本来相差 5 倍，同进程交替是为了不让漂移替我们做结论。

## 2. E3：切块 vs 不切块的 TTFT（主结果）

600 token prompt，两个预算在同一进程内交替，各 N=50（`probe-serial-ttft.log:1`）。

| `max_num_batched_tokens` | min | p10 | median | max | chunk widths |
|---:|---:|---:|---:|---:|---|
| **128**（切 5 块） | **65.198** | **71.250** | 80.689 | 110.969 | `[128, 128, 128, 128, 88]` × 50（`:3`） |
| **640**（整块不切） | **12.603** | **13.142** | 15.077 | 24.509 | `[600]` × 50（`:5`） |

出处 `probe-serial-ttft.log:2`、`:4`，n 都是 50。

| 差值（128 − 640） | 值 | 出处 |
|---|---:|---|
| min | **52.594 ms** | `:6` |
| p10 | **58.108 ms** | 算式：71.250 − 13.142 |
| median | **65.612 ms** | `:7` |
| max | 86.460 ms | 算式：110.969 − 24.509 |

**不是噪声**：128 档的最小值 65.198 仍**高于** 640 档的最大值 24.509，两个分布完全不重叠。

**与第 5 节扫描轮的交叉核对**：那是另一进程、N=30，128 档给的是 min 63.372 / median 82.562，
与本节 N=50 的 65.198 / 80.689 相差 1.8 / 1.9 ms，方向一致、量级一致，属于跨进程漂移量级。
宽度分布（`:3`、`:5`）证明切块真的发生了，不是「设了预算但没切」。

旁证：`fallback prefill=331`（`:9`）与「每轮 5 个 prefill 块 + 1 个整块 = 6 次 × 55 轮 = 330」
同量级，差 1 未查明（和 12-12 那轮 `prefill=65` 对 64 的差同性质）。

### 机制：这 52.6 ms 是 SDPA 回退路径的上界

- `budget=128` 的 5 个 chunk **全部走 SDPA 回退的 paged 路径**：每层先
  `_gather_paged_kv_prefill`（`attention.py:112`）按 block table 把前缀 KV gather 成连续段，
  再在 `_sdpa_varlen_prefill`（`attention.py:150`）里按段构造显式 mask（`attention.py:184-189`）。
- 累计 gather 的 token 数：`128 + 256 + 384 + 512 + 600 = 1880`（算式）——第 k 块要 gather
  前 k 块的全部前缀，gather 量随块数**超线性**。
- WSL 没装 `flash_attn`（`attention.py:8/12` 的 `_HAS_FLASH_ATTN`，本机为 `False`），
  所以 **52.6 ms 是这条回退路径上的上界，不代表装了 flash-attn 的真实代价**。
- 本机这条路径上观测到的倍数是 min 5.17×（65.198 / 12.603）、median 5.35×（80.689 / 15.077）。
  **这个倍数只绑定「SDPA 回退 + 600 token + 5 块」这一组条件，不要外推。**

### 口径：640 档不是「上游的 chunked prefill」

`budget=640` 是把整个 600 token prompt **一次 forward** 的「不切块」对照基线，是我们为这个
实验构造的，**不是上游语义下的 chunked prefill 实现**。所以这两档比的是「切 5 刀 vs 不切」，
**不是两种策略的优劣**。

## 3. E1b：队首阻塞修复（整数指标）

压力池：`pool_blocks=4`、`block_size=256`（`probe-hol-fix.log:1`）。三个请求：
R 300 token（2 块）、H 600 token（3 块）、S 27 token（1 块）。R 先进来解码，H、S 依次进 waiting。

| 指标 | `338d8ec`（pre-fix，`probe-hol-prefix.log:2`） | `bbdaa7c`（post-fix，`probe-hol-fix.log:2`） |
|---|---:|---:|
| S 的 `admit_step` | **3** | **1** |
| S 的 `finish_step` | **4** | **2** |
| H 的 `admit_step` / `finish_step` | 3 / 3 | 3 / 3 |
| R 的 `admit_step` / `finish_step` | 1 / 2 | 1 / 2 |

首轮 trace 原文：

- pre-fix（`probe-hol-prefix.log:9`）：`trace_run1 step=1 r:1 | step=2 r:1 | step=3 h:600 s:27 | step=4 s:1`
- post-fix（`probe-hol-fix.log:9`）：`trace_run1 step=1 r:1 s:27 | step=2 r:1 s:1 | step=3 h:600`

**池子账（算式）**：R 占 2 块，池 4 块，空闲 2 块；H 需要 3 块 → `can_allocate` 返回 −1。
pre-fix 时 H 是队首，`break` 让整轮不再 admit，S（只要 1 块）也一起等；等 R 在第 2 步结束
释放块后，第 3 步 H（3 块）与 S（1 块）一起进，正好占满 4 块。post-fix 时第 1 步就跳过装不下
的 H、直接 admit S。

**零波动**：两个版本的 7 次运行分布都是单值——pre-fix `admit_dist_s {3: 7}`、`finish_dist_s {4: 7}`
（`probe-hol-prefix.log:11-14`）；post-fix `admit_dist_s {1: 7}`、`finish_dist_s {2: 7}`
（`probe-hol-fix.log:11-14`）。这是整数指标，不是毫秒，所以**没有测量噪声可争论**。

**图回放侧的变化**（`probe-hol-*.log:15`）：pre-fix `graph_hits bs1=21`（R 单独解码），
post-fix `bs2=7`（R 与 S 同批解码），与 trace 一致——S 提前进来后与 R 拼成 bs=2 的图。

**CPU 侧红/绿证据（E1a，有日志）**：同一条测试
`test_unallocatable_head_is_skipped_for_a_fitting_request`（`tests/test_scheduler_mixed_batch.py:231`）：

- pre-fix（`338d8ec` + fork `7444208`）：`1 failed in 0.63s`，`FAILED ...::test_unallocatable_head_is_skipped_for_a_fitting_request`，
  报错是 `assert scheduled_seqs` 上的 `AssertionError`（`probe-hol-pytest-prefix.log:75-82`；
  traceback 里的 fork 路径 `../nano-fork-cbbase3/nanovllm/engine/scheduler.py:84` 是 worktree 的路径，属正常）。
- post-fix（`bbdaa7c` + fork `0fec320`）：`1 passed in 0.63s`（`probe-hol-pytest-fix.log:1-2`）。

**两种失败表现要分清**：CPU 测试里池子是 3 块 × 4 token，队首 head 要 5 块（20 token，永远装不下），
pre-fix 直接把 `waiting` 循环 `break` 掉、整批为空，于是 `assert scheduled_seqs` 崩；
而 E1b 的 GPU 探针里批里还有 R 的 decode 行，批次非空、不崩，表现为 S **静默被饿死**两拍。
同一个缺陷的两种表象，证据互补。

## 4. 结论与判断

1. **chunked prefill 的 TTFT 代价是真实的、很大的**：600 token / 5 块，`min` 差 52.594 ms、
   `median` 差 65.612 ms，两分布不重叠。这是本项目第一次直接量到这个量（12-12 那轮因为没有
   直接采集 TTFT，`+10.5 ms` 的推算被撤回）。
2. **但它不是普适结论**：52.6 ms 绑定在「SDPA 回退的 paged 路径 + 600 token + 5 块」上，
   WSL 无 `flash_attn`。换成 flash 路径、或换更长的 prompt，代价都会变，且方向未知（未实测）。
3. **队首阻塞的修复收益是确定的**：`admit_step 3 → 1`、7/7 零波动、`graph_hits` 由 bs1 变 bs2
   与 trace 自洽。这是离散行为改进，不是性能数字。
4. **这次实测没有推翻「chunked prefill 有价值」，但给它定了一个很高的代价**：切块换来的是
   decode 不被饿死（`a_starved_chunk_steps 0`，见
   [`cuda-mixed-batch-2026-12-12.md`](cuda-mixed-batch-2026-12-12.md) 第 5 节），
   代价是这个长度的 prompt 首 token 慢 50–66 ms。**值不值取决于负载里长 prompt 与并发 decode
   的比例，本轮不做这个判断。**

## 5. 预算扫描：TTFT 随 chunk 数近似线性

同一个 600 token prompt，`budget` 取 `128 / 192 / 256 / 384 / 640`（对应 5 / 4 / 3 / 2 / 1 块），
**同一进程内交替**，每档 N=30、warmup 5（`probe-ttft-sweep.log:1`）。

| budget | chunks | min | p10 | median | max | 宽度分布 |
|---:|---:|---:|---:|---:|---:|---|
| 128 | 5 | 63.372 | 66.395 | 82.562 | 113.385 | `[128, 128, 128, 128, 88]` × 30 |
| 192 | 4 | 47.813 | 50.955 | 60.137 | 92.475 | `[192, 192, 192, 24]` × 30 |
| 256 | 3 | 34.280 | 37.849 | 45.111 | 74.647 | `[256, 256, 88]` × 30 |
| 384 | 2 | 21.116 | 23.086 | 29.010 | 46.277 | `[384, 216]` × 30 |
| 640 | 1 | 12.585 | 12.868 | 13.657 | 21.050 | `[600]` × 30 |

出处 `probe-ttft-sweep.log:2-6`，n 都是 30。宽度分布证明每档真的切成了对应的块数。

**拟合（median 对 chunk 数，最小二乘）**（`:7`）：

```text
median ≈ 16.894 × chunks − 4.585 ms
```

残差（`:8-12`）：`+2.679 / −2.852 / −0.984 / −0.192 / +1.349` ms，**全部在 ±2.9 ms 内**
（拟合值 `79.883 / 62.989 / 46.096 / 29.202 / 12.308`）。**近似线性成立。**

我在落笔前用这五个 median 独立重算过一遍（`x=[5,4,3,2,1]`）：斜率 16.8937、截距 −4.5857，
与日志的 16.894 / −4.585 一致，残差逐点一致。

**与预期对比：实测比我们猜的贵。** 提这个假设时给的预期是「每多一刀 10–14 ms、截距 12–15 ms」，
实测斜率 **16.9 ms/刀**，高于上界 14。这个对比保留，说明**每 chunk 的固定开销比我们以为的更大**。

**可操作结论（严格限定范围）**：

> 在「600 token prompt + RTX 3050 4GB + SDPA 回退 paged 路径（无 flash-attn）」这一组条件下，
> `TTFT ≈ 16.9 × chunks − 4.6 ms`。给定 TTFT 上限即可反推最大 chunk 数。

例：要求 `TTFT ≤ 40 ms` ⇒ `chunks ≤ (40 + 4.585) / 16.894 = 2.64` ⇒ 最多 **2 刀**；
600 token 下 2 刀要 `budget ≥ 300`，实测的最小 2 刀档是 `budget=384`（`[384, 216]`），
median **29.010 ms**，与式子相符。

**适用范围必须写死**：这个式子**只对上面那组条件成立**。装 flash-attn 后斜率会变，
换 prompt 长度斜率也会变（gather 量随块数增长，不是常数），**不能外推**。

**机制口径（三条照旧）**：

1. 所有 `budget < 640` 的 chunk 步都走 SDPA 回退的 paged 路径（`_gather_paged_kv_prefill`
   的逐块 gather + 每层显式 mask），5 刀累计 gather `128+256+384+512+600 = 1880` token；
   WSL `_HAS_FLASH_ATTN=False`。所以 **16.9 ms/刀 是这条回退路径的边际上界**，
   不能推成「切块天生贵」。
2. `budget=640` 是构造的「不切块」基线（600 token 一次 forward），不是上游的 chunked prefill 策略。
3. 曲线近似线性只说明「每多一个 chunk 有一次近似固定的额外开销」；**没有进一步拆成
   gather 与 mask 两项**，哪项占多少未验证。

**两条旁证**：

- `graph_hits bs1=0 bs2=0 bs4=0 bs8=0`（`:13`）——这个探针只跑 prefill 步、没有 decode 步，
  四个桶全 0 是**符合预期**的，不是图坏了。
- `fallback prefill=526`（`:14`）与「每轮 15 个 chunk 步（5+4+3+2+1）× 35 轮 = 525」同量级，
  差 1 未查明（与本文件其余两处「差 1」同性质）。

## 6. 未验证

- **flash-attn 路径的代价未测**：52.6 ms 是 SDPA 回退的上界，`_HAS_FLASH_ATTN=False`。
- **更长的 prompt 未测**：只有 600 token 一档；gather 量随块数超线性，长度变长时代价怎么变未知。
- **线性模型的适用范围**：`16.9 × chunks − 4.6` 只在「600 token + 3050 + SDPA 回退」下成立，
  换长度或换 flash 路径未测。
- **每 chunk 开销没拆项**：线性形状已知，但 gather 与显式 mask 各占多少未拆。
- **E1a 只覆盖 CPU scheduler 层**：它证明 `schedule()` 的跳过行为，不覆盖 GPU 上的其他路径。
- **`640` 不是上游语义**：它只是「不切块」对照基线。
- **CPU 侧红/绿（E1a）没有落日志**：口头记录。
- **`fallback prefill=331` 与算式 330 的差 1**：来源未查明。
- **队首阻塞修复只覆盖 CUDA 轨**：MLX 轨的 `_schedule_legacy()` 仍是 `break`
  （见 [`continuous-batching-vs-upstream.md`](../dev/continuous-batching-vs-upstream.md) §5.2）。

## 7. 证据索引

| 数字 | 出处 | 口径 |
|---|---|---|
| 128 档 65.198 / 71.250 / 80.689 / 110.969，n=50 | `probe-serial-ttft.log:2` | 实测 |
| 640 档 12.603 / 13.142 / 15.077 / 24.509，n=50 | `probe-serial-ttft.log:4` | 实测 |
| 宽度 `[128,128,128,128,88]` ×50 / `[600]` ×50 | `:3`、`:5` | 实测 |
| min 差 52.594 / median 差 65.612 | `:6`、`:7` | 实测输出 |
| p10 差 58.108 / max 差 86.460 | 71.250−13.142、110.969−24.509 | 算式 |
| 5.17× / 5.35× | 65.198/12.603、80.689/15.077 | 算式 |
| 累计 gather 1880 token | 128+256+384+512+600 | 算式 |
| `fallback prefill=331` | `probe-serial-ttft.log:9` | 实测（对 330 差 1，未查明） |
| pre-fix admit_s=3 / finish_s=4 | `probe-hol-prefix.log:2`、分布 `:11-14` | 实测（7/7 单值） |
| post-fix admit_s=1 / finish_s=2 | `probe-hol-fix.log:2`、分布 `:11-14` | 实测（7/7 单值） |
| 首轮 trace 两条 | `probe-hol-prefix.log:9`、`probe-hol-fix.log:9` | 实测输出 |
| `bs1=21` → `bs2=7` | `probe-hol-prefix.log:15`、`probe-hol-fix.log:15` | 实测 |
| 池子账 R 2 / H 3 / S 1 / pool 4 | `probe-hol-fix.log:1` + 算式 ceil(len/256) | 算式 |
| SDPA 回退路径与 mask | `attention.py:112`、`:150`、`:184-189`（子模块 `0fec320`） | 代码 |
| `_HAS_FLASH_ATTN` | `attention.py:8`、`:12` | 代码 |
| 扫描五档 min/p10/median/max、宽度 | `probe-ttft-sweep.log:2-6` | 实测（n=30） |
| 斜率 16.894 / 截距 −4.585 | `probe-ttft-sweep.log:7` | 实测输出（我另算一遍一致） |
| 残差 +2.679 / −2.852 / −0.984 / −0.192 / +1.349 | `probe-ttft-sweep.log:8-12` | 实测输出 |
| `graph_hits` 四桶全 0 / `fallback prefill=526` | `probe-ttft-sweep.log:13`、`:14` | 实测（全 0 符合预期） |
| 上卡前 GPU `0 MiB / 45 °C / 1702 MHz / 0x0`、`compute_apps=none` | `probe-ttft-sweep-sentinel.log:4-5` | 实测 |
| E1a pre-fix `1 failed in 0.63s`、`assert scheduled_seqs` AssertionError | `probe-hol-pytest-prefix.log:75-82` | 实测 |
| E1a post-fix `1 passed in 0.63s` | `probe-hol-pytest-fix.log:1-2` | 实测 |
| 40 ms ⇒ 2.64 刀 ⇒ 2 刀 | (40 + 4.585) / 16.894 | 算式 |
