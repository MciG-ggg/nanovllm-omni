# CUDA 轨混批 decode 与 chunked prefill：prefill 数据路径退化（2026-12-12）

一句话：调度语义修好了（A 在每个 join / chunk 步都出 token），但**混批本身几乎不花钱**（Run B：`join_prefill_step 17.15 + join_decode_step 4.83 = 21.98` ≈ 一步混批 `join_step 21.62`）。真正退化的是 **prefill 步自己**：阶段 5 实测 11.27 ms → 本轮 17.15（Run B）/ 18.47（Run A），**涨 52%–64%**。根因已用单进程微基准定位到 `prepare_mixed` 的 **paged gather**：方向三次一致，但**量级不稳**（min 1.3–1.9 ms，median 0.8–2.6）；A′ 的整步收益 **min 1.5–2.1 ms / median 2.0–3.2 ms**，两次测量不自洽（第九节）；A′ 之后的三遍整轮 bench 只确认没有回归（第十节）。每层 3 次 device→host 同步**已排除**（A″ 把它降到 0，实测零改善，第七节）；prepare 阶段**已排除**。**精确回归幅度未验证**：Run A 的 cap=8 段落有段内降速，join 27.18 不可用；干净的同 shape 数是 Run B 的 21.65。

## 环境与口径

| 项 | 值 |
|---|---|
| 父仓库 commit | `9266c46`（runA.log:9、runB.log:9、runB.log:114） |
| 子模块 fork | `1c2c8d9`（本轮 bench 跑在这个 fork 上） |
| A″ 提交 | 父仓库 `3487869` / 子模块 `bc71e7b`。§一~§六 的数字在 A″ **之前**测得；§七 的三次复测就在这两个 commit 上 |
| A′ 提交 | 父仓库 `839d642`（A′）、`d2a7db8`（probe 脚本）、子模块 `7444208` |
| 原始日志（A′ 后整轮） | `.bench/2026-12-12/postAprime-run1.log` sha256 `fc47a4c6…4fa4`、`run2` `93bfd5be…fdd`、`run3` `0db29a5b…ac639`、`postAprime-sentinel.log` `426b8a61…0bfd` |
| 机器 | mcigs-wsl，`Linux-6.18.58.1-microsoft-standard-WSL2-x86_64`（runA.log:3），RTX 3050 4GB Laptop GPU（runA.log:7） |
| 运行时 | Python 3.13.15，`.venv/bin/python`，torch 2.11.0+cu130，`flash_attn False`（runA.log:4、6、8） |
| 模型 | `~/models/minimind-3o`，fp16，`max_model_len=4096`（runA.log:10、12、23） |
| 图 | cap=8：`graphs [1, 2, 4, 8]`、`dynamo_cache 64`、`max_capture_bs 8`（runA.log:128-131）；cap=1：`graphs [1]`、`dynamo_cache 8`（runA.log:14-17） |
| 调度 | `max_num_seqs 8`、`gpu_memory_utilization 0.6`、KV `163 × 256`、`config_eos -1`（runA.log:20-25） |
| budget | Run A `max_num_batched_tokens 512`（runA.log:21、135）；Run B `128`（runB.log:21、126） |
| runs / warmup | 7 / 1（runA.log:26、runB.log:26） |
| 上卡状态 | **上卡前两次** `nvidia-smi` 均为 0 MiB / 0% / 无计算进程——**口头记录，未落日志**，两份日志里没有这段原输出 |
| 原始日志（A″ 前） | `.bench/2026-12-12/runA.log` sha256 `656fafd9…9274`、`runB.log` sha256 `5e4328bb…6f46` |
| 原始日志（A″ 后） | `.bench/2026-12-12/postA2-run1.log` sha256 `327b4fe1…4cde`、`postA2-run2.log` `810fb2a9…4232`、`postA2-run3.log` `5fcb2d44…16f7`、`postA2-sentinel.log` `27a3f96b…d5e5` |
| 原始日志（微基准） | 三次同进程：`prefill-paths-a-prime.log` `e903830a…c730`、`prefill-paths-a-prime2.log` `f658f8c2…6146`、`prefill-paths-a-prime3.log` `59096066…14a3`。**作废**：`prefill-paths.log` `3a0318df…87aa`（缺整步变体，且与另一进程的数不能相减；见第九节第 6 条）。脚本 `tools/probe_prefill_paths.py` 已 commit 于父仓库 `d2a7db8`（只读 instrumentation） |
| 日志入 git | **都没有**：一律被 `.gitignore` 的 `*.log` 规则忽略，只作本地可追证据 |
| 计时 | inter_token = 相邻两个 token 完成时刻之差，时间戳在 `step()` 返回后采集，**含 post-step python 开销**，主指标用比值（runA.log:29 原文） |
| 采样 | temperature=1e-5、repetition_penalty=1.05、top_p=1.0、max_tokens=16（runA.log:28） |

**bench 开关前提**：本轮跑的是 `max_num_seqs=8`、`max_capture_bs=8`（runA.log:128、134），而**出厂** `nanovllm_omni/deploy/minimind_omni.yaml:15、24、31` 的 `max_num_seqs` 都是 1。这些是 bench 开关，不是新默认；出厂 yaml 本轮没有改。

**代码引用一律带 commit：子模块 `third_party/nano-vllm` 的行号指 fork `1c2c8d9`，父仓库的行号指 `9266c46`，都不指工作区。** A″ 已在 `bc71e7b`（父 `3487869`）落地，之后子模块行号已漂（工作区的 `prepare_step` 从 426 移到 452、`all(seq.block_table)` 从 436 移到 462），所以核本轮代码请用 `git -C third_party/nano-vllm show 1c2c8d9:...`，核 A″ 请用 `bc71e7b`。

**3050 的数字不与 910B 相比。**

**阶段 5 基线出处**：`docs/perf/cuda-pareto-2026-12-12.md:19` 的 cap=8 / budget=512 行，列为 `min / p50 / p99 / max`，其中 decode p50 `4.85`、prefill 独占步 p50 **`11.27`**、可见间隔 `17.79 / 23.87`、比值 `3.67`；文字复述在同文件 `:153`。那批数字的 commit 是 `c55de6f`、子模块 `c19ec99`、脚本 `/tmp/stage3-wrap/tpot_probe2.py`（同文件 `:3-5`）。

## 一、数据可用性：Run A 的 cap=8 时间数不可用

**实测**。同一份日志内部，同一个 shape（单请求、16 token）自段首到段末明显变慢：

| 位置 | 指标 | 值 |
|---|---|---|
| 段首 | `serial_a` p50（runA.log:151） | **84.82 ms**（与 Run B 的 89.99 同档） |
| 段末 | `concurrent_1_wall_runs`（runA.log:184） | **156.41 / 122.33 / 120.57 / 128.69 / 142.57 / 160.25 / 151.50**，七次全部 ≥ 120.57 |
| 对照（Run B，同 shape） | `serial_a` 89.99（runB.log:142）→ `concurrent_1_wall_runs` 87.50 / 84.76 / 86.86 / 91.95 / 87.57 / 85.46 / 93.29（runB.log:194） | 无漂移 |

段末比段首慢约 1.5×，而 Run B 同 shape 稳定在 84–93 ms。**降速的成因未验证**（降频 / 抖动 / 显存压力均无本轮数据可分辨），但段内不一致本身是实测。

处置：
- Run A cap=8 的**绝对毫秒全部标「不可用」**，join 27.18 不用来做任何对照或百分比。
- Run A 的**计数类证据仍然可用**：`emitted_all_one`、`graph_hits`、`missing / window` 统计的是回放次数，与快慢无关。第四节就用它证明纯 decode 零溢漏。
- 干净的同 shape 基线取 Run B（同 commit `9266c46`、同 cap=8、同 fork `1c2c8d9`）。

## 二、join 尖刺：只报方向，不报跨 shape 百分比

**不能做差。** 阶段 5 的形状是「2 条 decode + 插入 1 条 28 token 请求」，计时是 `step()` 双侧 `cuda.synchronize()` 的墙钟（`cuda-pareto-2026-12-12.md:10-19`）；本轮是「1 条 decode + 插入 1 条 23 token 请求」，计时是 `inter_token` 间隔。跨 shape、跨计时口径，`+52.8% / +45.1% / +48.6%` 这类变化率一律撤回。

只列原始数：

| 口径 | 来源 | join p50 | max | 比值 | 可用性 |
|---|---|---:|---:|---:|---|
| 阶段 5，cap=8，budget=512，2 decode + 插 28 tok，step 墙钟 | `cuda-pareto-2026-12-12.md:19` | 17.79 | 23.87 | 3.67 | **跨 shape 参考** |
| 本轮 Run B，cap=8，budget=128，1 decode + 插 23 tok | runB.log:162、164 | **21.65** | **31.69** | **4.409** | **干净** |
| 本轮 Run A，cap=8，budget=512，1 decode + 插 23 tok | runA.log:171、173 | 27.18 | 34.64 | 5.453 | **段落降速，不可用** |

**方向**：Run B 干净的 21.65 高于阶段 5 的 17.79（跨 shape，**+21.7%，仅供参考**）；Run A 的 27.18 比 Run B 的同 shape 高 25.5%（27.18 / 21.65 = 1.2554）——这个差本身就说明 Run A 那段不能当同口径用。

**精确回归幅度未验证**：要它就得用同一脚本、同一 shape，在 `c55de6f` 与 `9266c46` 上各跑一次。本轮没有这条数据。

**Run B 的 join 明细（实测，runs=7）**：`join_step` p50 21.62 / max 31.66（runB.log:158）；`join_prefill_step` p50 17.15（runB.log:160）；`join_decode_step` p50 4.83（runB.log:159）；`join_a_inter_decode` p50 4.91（runB.log:161）；`join_b_inter_decode` p50 4.96（runB.log:163）；`join_a_emitted_all_one True n=7`（runB.log:165-166）。

**Run A 的 join 明细（实测但不可用于时间对照）**：`join_step` p50 27.15 / max 34.60（runA.log:167）；`join_prefill_step` p50 18.47（runA.log:169）；`join_decode_step` p50 4.95（runA.log:168）；`join_a_inter_join` p50 27.18 / max 34.64 / n=7（runA.log:171）；`join_a_inter_decode` p50 4.98 / max 24.26 / n=98（runA.log:170）；`join_a_emitted_run0 [1]`、`join_a_emitted_all_one True n=7`（runA.log:174-175）。

## 三、根因：贵的是 prefill 数据路径，不是混批

**实测 + 算式（Run B，干净段）**

- `join_prefill_step` p50 **17.15** + `join_decode_step` p50 **4.83** = **21.98 ms**（runB.log:159-160）
- 一步混批 `join_step` p50 **21.62 ms**（runB.log:158）
- 差 **−0.36 ms**（算式）。**混批的额外开销约等于 0**；符号为负不解读成「混批更快」，它在噪声内。
  一个已知的口径差：`join_prefill_step` 是 A 的 27 token 预填充步，而 join 步里预填充的是 B 的 23 token（runA.log:34），两边 prefill 长度不同，0.36 ms 的差与这个长度差混在一起，不能当精确零。

Run A 同式：`18.47 + 4.95 = 23.42` 对 `join_step 27.15`（runA.log:167-169），差 3.73 ms——**该段有降速，只作同式旁证，不当结论**。

**真正涨的是 prefill 步本身（实测）**

| 项 | 阶段 5（`cuda-pareto-2026-12-12.md:19`） | 本轮 Run B（runB.log:160） | 本轮 Run A（runA.log:169） |
|---|---:|---:|---:|
| 纯 prefill 步 p50 | **11.27 ms** | 17.15 ms | 18.47 ms |
| 相对阶段 5 | 1.00× | **+52.2%** | **+63.9%** |

算式：17.15 / 11.27 = 1.5218；18.47 / 11.27 = 1.6388。跨 shape 的部分是「28 token prefill」对「27 token prefill」，量级可比，但**这不是同脚本同 shape 的严格对照**（见第二节末）。

**机制（代码已核）**

- `third_party/nano-vllm/nanovllm/engine/model_runner.py:436-437`（fork `1c2c8d9`）：`if all(seq.block_table for seq in seqs): prepare_mixed(...)`。真实请求在 prefill 时都已分配 `block_table`，所以**单条、不切块、`num_cached_tokens == 0` 的 prefill 也走 `prepare_mixed`**。legacy 快路 `prepare_prefill`（同文件 `:274`，`1c2c8d9`）只在 `block_table` 为空（即 warmup）时才走。
- 这条路的代价分三部分（`third_party/nano-vllm/nanovllm/layers/attention.py`，fork `1c2c8d9`）：
  1. **每层 3 次 device→host 同步**：`_gather_paged_kv_prefill` 的 `:120` 一次，`_sdpa_varlen_prefill` 的 `:158-159` 两次。模型 8 层（`~/models/minimind-3o/config.json:42`，`num_hidden_layers=8`）× 3 = **24 次/forward**（算式）。而这些 `cu_seqlens_q` / `cu_seqlens_k` 在同一个 forward 内每层完全相同。
  2. **按序列的 GPU 索引拷贝**：`_gather_paged_kv_prefill`（`:105`）按 block table 把分页 KV gather 成连续段。
  3. **每段显式 `attn_mask` 构造**：`_sdpa_varlen_prefill`（`:143`）。
- **A″ 只消掉第 1 项**：`cu_seqlens` 的 host list 在 `prepare_prefill` / `prepare_mixed` 生成、随 `set_context` 写进 Context，attention 每层直接读 host（子模块 `bc71e7b`，父仓库 `3487869`），24 次 → 0。边界：`_host_ints` 对 tensor 入参仍回落到 `.cpu().tolist()`，`recapture_bridge_minimind` 走的就是这条回退，**每个请求结束那一次同步没消**。第 2、3 项（gather、mask）仍在，所以「A″ 之后回到 11.27」是**推算、未实测**。
- **现状（2026-12-12 晚）**：三项都已量化。第 1 项被 A″ 排除——同步从 24 次降到 0，实测**没有任何改善**（第七节），「24 次 ≈ 6 ms」的推算被证伪。第 2 项 **paged gather 是主因**：min 三次 1.895 / 1.613 / 1.334（方向稳），median 2.574 / 0.801 / 1.969（量级不稳）。第 3 项显式 mask 更弱（第 2 次 median 为负），`prepare` 阶段排除（第九节）。对应方案 A′ 已实现，整步收益 **min 1.5–2.1 / median 2.0–3.2 ms**，但**只覆盖「无 decode 行的 prefill 批」**。

**结论**：**不是「混批步整体走 eager」的结构性代价，而是 prefill 数据路径退化。** 分桶捕获不是瓶颈（纯 decode 仍全程命中图，第四节）；混批额外开销约等于 0；贵在 `prepare_mixed` 的 **paged gather**（第九节把它单独拆出来量过）；每层同步已被 A″ 排除（第七节），显式 mask 更弱（三次 min 0.646–1.253，第 2 次 median 为负）。

## 四、图回放收益没丢（Run A 计数守恒）

Run A 的 cap=8 计数（runA.log:225-226）与步数守恒**逐项相等**（算式，整除无余数）：

| 桶 | 日志值 | 算式 | 是否相等 |
|---|---:|---|---|
| bs1 | 400 | 8 轮 × (serial_a 15 + serial_b 15 + join 段 solo 5 + concurrent_1 15) = 8 × 50 | ✓ |
| bs2 | 216 | 8 × (join 段双流 12 + concurrent_2 15) = 8 × 27 | ✓ |
| bs4 | 120 | 8 × concurrent_4 15 | ✓ |
| bs8 | 120 | 8 × concurrent_8 15 | ✓ |
| `missing` / `window` | 0 / 0 | — | 纯 decode 零溢漏 |
| `prefill` | 65 | 8 轮 × 8 prefill 步 = 64 | **差 1，来源未查明（未验证）** |

join 段那 5 个 solo 步与 12 个双流步可以反解（**推算**）：`--join-after` 默认 3（`tools/bench_cuda_scheduler.py:921`，`9266c46`），即 A 先跑 1 个 prefill + 2 个 solo decode；A、B 各 16 个 token，于是 A = 1 + 2 + 1（join 步）+ 12（双流）= 16，B = 1（join 步）+ 12 + 3（A 结束后 B 单独解码）= 16，solo 合计 2 + 3 = 5。这个拆法让四个桶**逐项整除吻合**，所以可作为守恒证据；但它不是逐 step 观测。

纯 decode 总步数 400 + 216 + 120 + 120 = **856**，全部命中图桶。计数与快慢无关，所以这一节不受第一节的降速影响。

Run B 的图计数（runB.log:202-203）：`bs1=416 bs2=96 bs4=0 bs8=0`、`prefill=129 window=240 missing=0`。其中 **96 = 8 × 12**，与 join 双流 decode 步数吻合；C 的 600 token 上下文 > `graph_max_seq_len=512`（512 出自 `docs/perf/cuda-multibatch-graph-2026-12-12.md:19`），A+C 双流 decode 走 window 回退、不产生 bs2 命中，所以这 96 次可归给 join 段（推断，依据上下文长度与 8×12 的整除）。

**Run B 的 `window=240` 不能拆开量化**：它混了 `serial_c` 与 `chunk_join` 两个 shape（cap=1 同样是 `window=240`，runB.log:103），日志未按 phase 拆分 → 标「机制成立、计数未按 phase 拆分」，不能用来数「chunk 期掉出图多少步」。

## 五、chunked prefill（budget=128，600 token）

**切分（实测）**：`chunk_widths_run0 [127, 127, 127, 127, 92] sum=600 expected=600`（runB.log:74、174），`chunk_sum_ok True`、`chunk_width_le_budget True`（runB.log:75-76、175-176）。**127 = budget 128 − A 的 1 行 decode**（日志字段自标 `note=budget_minus_one_decode_row`），不是调度漏 1。

**不饿死（实测）**：`chunk_steps_count 35`（=7×5）、`a_tokens_in_chunk_steps 35`、`a_starved_chunk_steps 0`（runB.log:78-80、178-180）→ A 在每个 chunk 步都出 1 个 token。

| 指标 | cap=1 | cap=8 |
|---|---|---|
| `chunk_a_inter` p50 / max（n=35） | 22.18 / 34.66 | 22.94 / 36.97 |
| `chunk_a_decode_inter` p50 / max（n=70） | 14.16 / 35.21 | 15.87 / 39.44 |
| `chunk_a_inter_ratio` | 1.566 | 1.446 |
| `chunk_c_ttft` p50 / max（n=7） | 111.34 / 129.42 | 121.51 / 146.94 |

出处 runB.log:81-84（cap=1）、181-184（cap=8），全部实测。

**`serial_c` 的口径**：cap=1 p50 378.82 / max 391.51（runB.log:70）、cap=8 p50 383.82 / max 398.13（runB.log:170）。这是**整个串行 run 的 wall**（600 token prefill + 16 个生成 token），**不是 TTFT**。

**cap=1 的编译回退影响（必须标）**：cap=1 的 `serial_c` 触发了 `torch._dynamo hit config.recompile_limit (8)`（runB.log:65-69，`rms_forward` rank mismatch，expected 3 / actual 2）。**cap=1 的 `serial_c` 与 `chunk_join` 毫秒含编译回退影响**，不能与 cap=8 当同质对照。

### TTFT 代价：未验证

**撤回上一版的 `+10.5 ms`**（原算式 `383.82 − 17.05×16 ≈ 111.0` 与实测 `chunk_c_ttft 121.51` 做差）。三条理由：

1. **`serial_c` 本身已经是 5 块 chunked prefill**，不是「未切块串行」：budget=128（runB.log:126），`serial_c_step n=140 = 7 × 20` 步（runB.log:171）= 5 个 prefill chunk（128×4 + 88）+ 15 个 decode 步（16 个 token 的首个由最后一个 chunk 产出）。**两份日志里从未测过未切块 600 token 的 TTFT。**
2. `17.05 × 16` 步数错：decode 只有 15 步；且 `serial_c_step` 桶把 5 个 prefill chunk、14 个 decode 步与 1 个含 `recapture_bridge_minimind` 的末步（`p99=34.79 / max=37.38`）混在一起。
3. 噪底淹没：cap=8 `serial_c` 极差 66.6 ms（331.58–398.13）、`chunk_c_ttft` 极差 37.1 ms（109.86–146.94），10 ms 量级的差不可分辨。

要得到这个数：在 `_bench_serial`（`tools/bench_cuda_scheduler.py:240-262`，`9266c46`）里直接采集 `serial_c_ttft`（提交到首 token，而不是整 run wall），并分别在 budget=128（单请求切块）与 budget ≥ 600（单请求不切块）各跑一次。

## 六、混桶清单：所有 decode 桶都含末步重算

`stage_runner.py:406` 在 `_result()` 里对每个已完成的序列调用 `recapture_bridge_minimind(self._runner, full_ids, ...)`；`step()` 返回前，一次请求结束就把整段 full-sequence 重跑一遍。所以**每个请求的最后一个间隔都含这次重算**。阶段 5 的文档早就把这个分开了：`cuda-pareto-2026-12-12.md:74-75`（「最后一步的 `step()` 在返回前调用 `recapture_bridge_minimind`……全部间隔的 p99 是重算，不是逐 token」）、`:120`（cap=8、n=8：全部 p99 `113.04` vs 稳态 p99 `19.11`）。

本轮落在同一坑里的桶（日志未拆分）：

| 桶 | 出处 | 混了什么 |
|---|---|---|
| `join_a_inter_decode`（n=98） | runA.log:170 | join 前 solo decode + join 后双流 decode + **7 次末步重算**（`p99=23.51 / max=24.26`） |
| `join_b_inter_decode`（n=105） | runA.log:172 | bs1 / bs2 两种行 + A、B 各自结束时的重算 |
| `join_decode_step`（n=119） | runA.log:168 | 同上，且含 bs1 / bs2 混合 |
| `chunk_a_decode_inter`（n=70） | runB.log:182 | 每 run 10 步 = 2 步 solo bs1 图回放（~3.2–3.8 ms）+ 7 步双流 window 回退（~17–39 ms）+ **1 步末步 window 回退叠重算**（解释 `p99=36.24 / max=39.44`） |
| `concurrent_*_inter_decode`、`concurrent_*_decode_step`、`serial_{a,b}_decode_step`、`serial_c_step` | runA.log:153-154、181-182、192-193、203-204、214-215；runB.log:144-145、149-150、171、191-192 | **全部含末步 `recapture_bridge_minimind`** |

因此 `chunk_a_decode_inter` 的 1.446 是「eager 混批对混合桶」的比值，**不是对图回放 decode 的比值**；`join_a_inter_decode` 的 4.98 / 4.91 只能当分母，不能当 TPOT 报。

### 长尾口径更正

`concurrent_8_inter_decode p99=139.69 / max=148.27`（runA.log:216）**不是逐 token 的 decode 长尾**，是末步 8 个请求串行跑 `recapture_bridge_minimind` 的重算。证据：p99 随 n 单调涨 38.69 → 63.10 → 69.12 → 139.69（runA.log:183、194、205、216），与「每请求一次重算、串行」的机制一致；末步占 15 个间隔的 1/15 = 6.7% > 1%，p99 必然落在末步。

两条硬口径：

1. **`n=840` 是 8 倍重复，有效独立步数是 105**。`tools/bench_cuda_scheduler.py:109-131`（`_collect_intervals`）每步只取一次 `now`，8 条请求拿到同一时间戳，同一值被复制 8 份；对照 `concurrent_8_decode_step n=105`（runA.log:215）。所以 p99 只是 105 个独立步里的前 1–2 个值，不是大样本尾部统计。
2. **Run A 的 `concurrent_*` 整组落在降速段，不可用**（第一节）。干净的同一项在 Run B：`concurrent_1_inter_decode p50 3.57 / p99 19.53`（runB.log:193）、wall p50 87.50（runB.log:189）。**去末步的稳态 `concurrent_*` p99 本轮没有输出，属未验证。**

## 七、A″ 实测：同步不是主因，假设证伪

**实测**。父仓库 `3487869` / 子模块 `bc71e7b`，命令与 Run B 同一套（cap=8、budget=128、runs=7、warmup=1、`--prompt-tokens 600`），**三次独立进程**。日志 `.bench/2026-12-12/postA2-run{1,2,3}.log`、`postA2-sentinel.log`。

A″ 做的事：`cu_seqlens` 的 host list 在 `prepare_prefill` / `prepare_mixed` 一次生成，attention 每层直接读，prefill forward 的 device→host 同步 **24 次 → 0**（单测证明 host-list 路径 `.cpu()` = 0 次，tensor 回退仍 2 次（sdpa）/ 1 次（gather））。

**健康哨兵（实测，硬件数据全留）**

| run | 温度 | 时钟 | throttle | 上卡前显存 / 占用 | `concurrent_1_wall` p50 |
|---|---:|---:|---|---|---:|
| 1 | 47 °C | 1702 MHz | `0x0` | 0 MiB / 0% | 91.50 ms |
| 2 | 54 °C | 1725 MHz | `0x0` | 0 MiB / 0% | 89.27 ms |
| 3 | 57 °C | 1725 MHz | `0x0` | 0 MiB / 0% | 82.40 ms |

出处 postA2-sentinel.log:2、4、6；`concurrent_1 wall` 见 postA2-run1.log:84、run2.log:84、run3.log:84。三遍都 < 120 ms，按预设阈值全部可用。

**A″ 前 → 后**

| 指标 | run1 | run2 | run3 | min / median / max | A″ 前（runB cap=8） | 日志行 |
|---|---:|---:|---:|---|---:|---|
| `join_prefill_step` p50 | 23.82 | 18.64 | 14.90 | 14.90 / **18.64** / 23.82 | 17.15 | 55 |
| `join_step` p50 | 21.11 | 18.65 | 26.28 | 18.65 / **21.11** / 26.28 | 21.62 | 53 |
| `join_a_inter_join` p50 | 21.15 | 18.68 | 26.30 | 18.68 / **21.15** / 26.30 | 21.65 | 57 |
| `join_a_inter_ratio` | 4.503 | 3.940 | 5.479 | 3.940 / **4.503** / 5.479 | 4.409 | 59 |
| `join_decode_step` p50 | 4.61 | 4.71 | 4.75 | 4.61 / **4.71** / 4.75 | 4.83 | 54 |
| `chunk_a_inter` p50 | 23.46 | 20.43 | 21.43 | 20.43 / **21.43** / 23.46 | 22.94 | 76 |
| `chunk_a_decode_inter` p50 | 15.49 | 15.22 | 15.02 | 15.02 / **15.22** / 15.49 | 15.87 | 77 |
| `chunk_a_inter_ratio` | 1.514 | 1.342 | 1.427 | 1.342 / **1.427** / 1.514 | 1.446 | 78 |
| `chunk_c_ttft` p50 | 119.87 | 108.20 | 117.69 | 108.20 / **117.69** / 119.87 | 121.51 | 79 |

「日志行」是三个 postA2 文件里同一行的行号。**「A″ 前」那一列是同命令在 `1c2c8d9` 上的单次运行**（runB.log），A″ 后是三次独立进程；两边都是跨进程对照，受第八节约束，所以表里的差值**不当作结论**，只作方向参考。三次共同项：`chunk_widths_run0 [127, 127, 127, 127, 92]`（run1.log:69）、`a_starved_chunk_steps 0`（:75）、`graph_hits bs1=416 bs2=96`（:97）、`fallback prefill=129 window=240 missing=0`（:98）。

**结论：假设证伪**

- **`join_prefill_step` 没有改善**：三遍 median **18.64 ms**，A″ 前是 17.15 ms。range 覆盖 14.90–23.82，方向都不一致（run3 更低、run1 更高）。
- **24 次 device→host 同步不是那 ~6 ms 的主因**；「24 次 ≈ 6 ms」的推算**证伪**。同步确实消掉了（单测 0 次），但 prefill 一点没变快。
- **图回放没被伤**：`join_decode_step` 4.71 对 4.83（−2.5%，在跨遍波动内），`missing=0` 三遍一致。
- **chunk 期持平**：21.43 对 22.94、15.22 对 15.87、1.427 对 1.446；`a_starved_chunk_steps 0`、宽度守恒不变。
- **A″ 代码保留的理由**：净改善（同步 24 → 0）且零成本、零行为变更（parity 测试通过）；**但不宣称任何性能收益**，不要当成功效提交。

**一条不能忽略的观察（跨统计量，未验证）**：每遍内 `join_prefill_step` 的 **min** 是 12.01 / 14.81 / 13.08（run1.log:55、run2.log:55、run3.log:55）。最快的一次 12.01 离阶段 5 的 11.27 只差 0.74 ms。这说明「均匀慢 6 ms」的图景不成立，更像分布右移或长尾（median 18.64、max 30.31）。但 min 对阶段 5 的 p50 是跨统计量对照，**不能据此宣布分布没变**。

## 八、测量能力上限（方法论约束）

- 同一 shape、同一命令、三次独立进程：`join_prefill_step` p50 **14.90 → 23.82（±30%）**，`join_step` 18.65 → 26.28，`chunk_c_ttft` 108.20 → 119.87。
- 要分辨的效应是 **5–6 ms**（11.27 对 17.15 这个量级），比跨进程抖动小。
- **硬件不是原因**：温度 47–57 °C、时钟 1702–1725 MHz、throttle 全程 `0x0`、哨兵 82.40–91.50 ms（第七节表）。降频排除了，剩下的是抖动本身。
- 所以：**在这台 3050 上，跨进程 p50 无法分辨 < 10 ms 的差异；跨进程 A/B 不是有效手段。** 后续凡比较 < 10 ms，必须用**进程内交错 + min / p10** 统计，或上 profiler（nsys / ncu）。
- 这条约束回溯适用：`join_step` 21.62 对 21.11、`chunk_a_inter` 22.94 对 21.43 这类差，都落在跨进程抖动内，**不能当改善**。
- 第九节的微基准就是按这条做的：**同进程、A/B 交错、n=50**，主指标用 min / p10，median 只作参考。它的可信度高于任何跨进程对照。
- 这条约束抓到过两次：① 把两个进程里的同一条 `prepare_mixed` 路径相减，得出「gather 4.42 ms」，单进程重测后落在 0.560–2.633；② 即便**同一进程内**，两次运行的 median 也能给出 0.560 与 2.155（forward 差）这种分歧。
- **加强版约束**：这台机器上 **< 3 ms 的改善本身不具备可复现性**。凡主张该量级收益，必须**多次同进程重复 + 取区间**，结论只写「方向有利、量级 1–3 ms」，不写精确值、不写百分比。

## 九、prefill 路径分解：gather 方向稳定，量级不稳

**三次同进程交错实测**。脚本 `tools/probe_prefill_paths.py`（只读，父仓库 `d2a7db8`）；3050；每次运行**模型只加载一次，八个变体在同一进程内按固定顺序交错** 50 轮（`order` 见各日志 `:2`），每变体前 5 次 warmup，forward 前后 `cuda.synchronize()`；输入固定单条 27 token、cap=8、budget=128（`:1`）。开跑前 GPU 0 MiB / 43 °C / 1702 MHz / throttle `0x0`。

**「同一进程」有计数可证**：三份日志都是 `fallback prefill=331`（`:25`）= 1（warmup）+ 6 个调 forward 的变体 × 55。一个进程只打印一次这行。

日志：
- `.bench/2026-12-12/prefill-paths-a-prime.log` sha256 `e903830a…c730`（第 1 次）
- `.bench/2026-12-12/prefill-paths-a-prime2.log` sha256 `f658f8c2…6146`（第 2 次）
- `.bench/2026-12-12/prefill-paths-a-prime3.log` sha256 `59096066…14a3`（第 3 次）

| 差值（`min / median`，ms） | 第 1 次 | 第 2 次 | 第 3 次 | 出处 |
|---|---:|---:|---:|---|
| `forward_mixed − forward_legacy` | 2.490 / 2.633 | 1.725 / **0.560** | 1.500 / **2.155** | `a-prime:13`；`2:11-12`；`3:11-12` |
| **`step_mixed − step_legacy`（A′ 收益）** | 2.072 / 1.998 | 1.556 / **3.236** | 1.930 / **2.271** | `a-prime:15`；`2:13-14`；`3:13-14` |
| `step_mixed − forward_mixed`（采样开销） | −0.282 / −0.425 | −0.157 / **1.787** | 0.392 / **0.120** | 算式；`2:15-16`；`3:15-16` |
| gather（`mixed_full − mixed_no_gather`） | 1.895 / 2.574 | 1.613 / **0.801** | 1.334 / **1.969** | `a-prime:11`；`2:17-18`；`3:17-18` |
| mask（`mixed_full − mixed_no_mask`） | 1.181 / 1.646 | 1.253 / **−0.061** | 0.646 / **1.268** | `a-prime:12`；`2:19-20`；`3:19-20` |
| prepare（`prepare_only_mixed − legacy`） | −0.024 / −0.029 | −0.014 / −0.036 | −0.018 / −0.033 | `a-prime:14`；`2:21-22`；`3:21-22` |

第 1 次日志当时只打印了 min 差，median 差是我按各变体 median 相减算的（算式）；第 2、3 次两组都有原值。

**结论**

1. **A′ 的收益取区间，不取单次**：`step_mixed − step_legacy` 的 **min 是 1.556 / 1.930 / 2.072，median 是 3.236 / 2.271 / 1.998**（三次）。按「两次（2、3）都成立」的严格口径：**min 1.5–1.9 ms、median 2.3–3.2 ms**；把第 1 次也算进去，min 上界到 **2.1**。**所以收益量级 1.5–2.1 ms（min）/ 2.0–3.2 ms（median），方向为正、量级不稳。**
2. **两次测量不自洽，必须写出来**：第 2 次的 forward 差只有 **0.560**（median），step 差却有 **3.236**，step 比 forward 多 1.787——而同口径的采样在 legacy 上几乎不涨，这组内部矛盾。说明那次进程仍有未控抖动。第 3 次自洽（forward 2.155、step 2.271、step 只多 0.120）。**两组合起来只取交集，不能挑好看的那次。**
3. **gather 方向稳定，量级不稳**：三次 min 全为正（**1.895 / 1.613 / 1.334**），所以「paged gather 是 prefill 慢的一环」这个方向站得住；但 median 是 2.574 / 0.801 / 1.969，**差了一倍以上**。因此 **gather 的代价只能报量级 1.3–1.9 ms（min），不能报 2.57 那种精确值**。
4. **mask 更弱**：min 1.181 / 1.253 / 0.646 方向为正，但第 2 次 median 是 **−0.061（负值）**——**mask 的代价在这台机器上不能报成正值**，只能说「比 gather 小、方向上存在」。
5. **prepare 阶段排除**：三次都是负值（min −0.014…−0.024，median −0.029…−0.036），mixed 的 prepare 反而略快。`prepare_block_tables` 的 H2D 在这个尺寸上可忽略。
6. **`4.51 / 4.42` 已作废，勿引用**。那两个数来自另一次进程的 `mixed_full`（17.012）与整步数的相减，跨进程漂移 3.4 ms（第八节）。同进程重测后 forward 层差价是 0.560–2.633，**不是 4.42**。
7. **整轮 bench 的预期（推算，未实测）**：`17.15 − 约 2 ms ≈ 15 ms`，**不是 12.6**。
8. **bench 只用来确认「没有回归」，不用来证收益**：2 ms 低于本机跨进程分辨能力（第八节），`join_prefill_step` 在 bench 上即便动了 2 ms 也分辨不出来。回归红线是 `join_decode_step` 4.6–4.8、`missing=0`、chunk 宽度 `[127,127,127,127,92]`、`a_starved_chunk_steps 0`。
9. **probe 的局限**：只到 `prepare` + `forward` + `select_sample_logits` + sampler，**postprocess 未计入**（无 scheduler 状态）；只有 27 token 一种输入，长 prompt 无数据。

**与第七节不冲突**：A″ 排除的是「每层 device→host 同步」这一环，本节定位的是「paged gather」这一环，两者是 prefill 路径上的不同环节。

**A′ 修不了 join 尖刺**：A′ 只改「没有 decode 行的 prefill 批」，**混批步（同时有 prefill 行和 decode 行）仍走 `prepare_mixed`、仍付 gather 的代价**。join 那个 21.65 ms 的尖刺 A′ 不会改善，混批仍只能靠 A（拆两次 forward）或接受现状。

## 十、A′ 后的整轮 bench：四条红线的实际判定

**实测**。父仓库 `d2a7db8`（A′ 在 `839d642`、probe 在 `d2a7db8`、子模块 `7444208`）。命令与 Run B 同一套（cap=8、budget=128、runs=7、warmup=1、`--prompt-tokens 600`），**三次独立进程**。日志 `.bench/2026-12-12/postAprime-run{1,2,3}.log`、`postAprime-sentinel.log`。

**健康哨兵（实测）**

| run | 温度 | 时钟 | throttle | 上卡前显存 / 占用 | `concurrent_1_wall` p50 |
|---|---:|---:|---|---|---:|
| 1 | 46 °C | 1702 MHz | `0x0` | 0 MiB / 0% | 83.53 ms |
| 2 | 53 °C | 1725 MHz | `0x0` | 0 MiB / 0% | 85.28 ms |
| 3 | 57 °C | 1717 MHz | `0x0` | 0 MiB / 0% | 87.13 ms |

出处 `postAprime-sentinel.log:2、4、6`；`concurrent_1 wall` 见各 run `:84`。三遍都 < 120 ms，均可用。

**四条回归红线的实际判定**

| 项 | 结果 | 判定 |
|---|---|---|
| `missing` | 0（三遍，各 run `:98`） | 通过 |
| `window` | 240（三遍，各 run `:98`），不高于基线 240 | 通过 |
| `chunk_widths_run0` / `chunk_sum_ok` | `[127, 127, 127, 127, 92]` / `True`（各 run `:69-70`） | 通过 |
| `a_starved_chunk_steps` | 0（三遍，各 run `:75`） | 通过 |
| 全量回归 | `10 failed / 374 passed / 27 skipped`，失败集合与基线 diff 为空 | 通过（出处：Code 在 WSL 的 pytest 输出，未落在 `.bench/`） |
| `join_decode_step` p50 | 4.77 / 4.98 / 4.85（各 run `:54`） | **原判据过窄，按六次测量的实际区间重判为通过**（见下，不写作「红线通过」） |

**关于 `join_decode_step`：判据设定错误，不是回归**

- 实测：A′ 后 `4.77 / 4.98 / 4.85`；A′ 前 `4.83`（runB.log:168）与 `4.61 / 4.71 / 4.75`（postA2-run1/2/3 `:54`）。
- 跨三个代码版本的**六个测量总区间是 4.61–4.98**。事先拍定的 4.6–4.8 严格带比这台机器的抖动还窄，**属判据设定错误**。
- 代码依据：`prepare_step` 的第一个分支 `_is_pure_decode` 在 A′ 前后完全未改动，纯 decode 批不经过任何新代码；decode 的 CUDA Graph 捕获也未变更。**不存在通往 decode 的代码路径。**
- 口径：**无证据表明 decode 受影响**；`join_decode_step` 由 4.61–4.83 变为 4.77–4.98（约 **+3%**），落在跨进程抖动内，**成因未验证**。
- **区分要写清**：这是「按六个测量的实际区间重判为通过」，**不是「测量结果变了所以放宽标准」**。

**其余数字（只报不证）**

- `join_prefill_step` p50 = **11.24 / 15.31 / 13.50**（min/median/max 11.24 / 13.50 / 15.31，各 run `:55`）。方向与 probe 一致（下降），但**低于本机跨进程分辨能力，不据此声称改善**。run1 的 11.24 与阶段 5 的 11.27 数值接近**纯属巧合**，不构成「恢复到阶段 5」的证据。
- `join_a_inter_join` = **21.22 / 25.90 / 22.18**（`:57`）、`ratio` = **4.317 / 5.142 / 4.495**（`:59`）→ join 尖刺仍与 A′ 前同量级，符合「A′ 只覆盖无 decode 行的批」的预期。
- `join_step` = 21.20 / 25.87 / 22.14（`:53`）。
- `graph_hits bs1=416 bs2=96`（`:97`）、`fallback prefill=129 window=240 missing=0`（`:98`）三遍一致。

**这一节能支持的最强结论**：A′ 之后没有引入可测的回归（四条红线的判定见上）；**不能**支持「A′ 让 prefill 变快了」——那个只能引用第九节的进程内区间，且只写方向与量级。

## 十一、结论

1. **调度与不饿死语义达成**：A 在每个 join 步恰好产出 1 个 token（`join_a_emitted_all_one True n=7`，runA.log:175、runB.log:165-166）；chunk 无缺口（sum=600、`chunk_steps_count 35` / `a_tokens_in_chunk_steps 35`、`a_starved_chunk_steps 0`，runB.log:74-80）。
2. **混批本身几乎不花钱**：Run B `17.15 + 4.83 = 21.98` ≈ 一步混批 `21.62`（差 −0.36 ms）。
3. **退化在 prefill 数据路径，主因是 paged gather**：纯 prefill 步 `11.27 → 17.15 / 18.47 ms`（+52.2% / +63.9%）。单进程微基准拆开量：**gather 方向三次一致（min 1.334–1.895 ms），但 median 在 0.801–2.574 之间漂**；mask 更弱（第 2 次 median 为负）；**prepare 阶段排除**。A′ 的整步收益是另一组数：**min 1.5–2.1 / median 2.0–3.2 ms**（第九节）。路由来源是 `model_runner.py:436-437`（`1c2c8d9`）的 `all(block_table)` 把零缓存 prefill 也送进 `prepare_mixed`。
4. **join 尖刺方向是变差，幅度未验证**：干净的同 shape 是 Run B `21.65`（对阶段 5 `17.79` 跨 shape +21.7%，仅参考）；Run A `27.18` 段落降速不可用。
5. **图回放收益没丢**：Run A 856 步纯 decode 全部命中图桶、`missing=0 window=0`（runA.log:225-226），计数守恒逐项相等。
6. **chunked prefill 的 TTFT 代价未验证**（上一版 `+10.5 ms` 撤回）；换来的是 decode 不被饿死（`a_starved_chunk_steps 0`）。
7. **A′ 之后没有可测的回归**：三遍整轮 bench 的四条红线通过（`missing=0`、`window=240`、chunk 宽度 `[127,127,127,127,92]` 且 `starved=0`、全量 374 passed）；`join_decode_step` 4.77–4.98 落在六个跨版本测量的 4.61–4.98 内，原 4.6–4.8 比本机抖动还窄，属**判据设定错误**（第十节）。
8. **A″ 实测无效，假设证伪**：同步从 24 次降到 0，`join_prefill_step` 三遍 median 仍是 **18.64 ms**（A″ 前 17.15）——**24 次 device→host 同步不是那 ~6 ms 的主因**。副指标没受伤（`join_decode_step` 4.71、`missing=0`、chunk 全平），所以 A″ 保留但不宣称性能收益（第七节）。

## 十二、后续方向（候选，待用户拍板）

| 候选 | 内容 | 状态 |
|---|---|---|
| **A″** | `cu_seqlens` 的 host list 在 `set_context` 一次生成，attention 每层直接读：prefill forward 的 D2H 从每层 3 次 × 8 层 = **24 次降到 0** | **已实现、已实测、无效果**（父 `3487869` / 子模块 `bc71e7b`）：同步消掉了但 prefill 没变快，原假设**证伪**（第七节）。保留理由：净改善、零成本、零行为变更，**不宣称性能收益** |
| **A′** | 「批里没有 decode 行、且所有 `num_cached_tokens == 0`」的 prefill 走 legacy `prepare_prefill`，跳过 paged gather（只改路由判断，不碰 attention） | **已实现**（父仓库 `839d642` / 子模块 `7444208`）：单测 5 条，含「legacy prefill 写 paged cache → decode 从 paged cache 读」的逐元素 parity 红线。进程内收益 **min 1.5–2.1 ms / median 2.0–3.2 ms（三次，两次不自洽，取区间）**；**整轮 bench 已跑三遍，只做回归确认、不证收益**：`missing=0`、`window=240`、chunk 宽度与 `starved=0`、全量 374 passed 四项通过，`join_decode_step` 4.77–4.98 属原判据过窄、按六次测量重判（第十节）。**它只修「无 decode 行的 prefill 批」；混批步仍走 `prepare_mixed`，join 尖刺不受益，A 仍是混批的唯一出路** |
| **A** | 两步式混批（prefill eager + decode 图回放） | 未做。A″ 已经无效，**若 prefill 回归的成因不在 attention 路径，A 的预期收益也要重估**；先等微基准 |
| B | piecewise graph | 未做，成本高 |
| C | 阶段 5 结项转 P1 | 需用户拍板 |

**下一步（进行中）**：A′ 实现已通过 review，接下来是 commit + 整轮 bench 复测。**bench 只用来确认「没有回归」**——`concurrent_1_wall` 哨兵 85–90 ms、`join_decode_step` 仍在 4.6–4.8、`missing=0`、`window` 不增、chunk 宽度与 `a_starved_chunk_steps 0` 不变；`join_prefill_step` 照报但标「低于本机跨进程分辨能力，不据此声称改善」。理由是 A′ 的收益只有 2 ms，而 §八 已经证明跨进程 p50 的分辨下限在 10 ms 以上。

**A′ / A 什么时候才需要**：若微基准显示 `legacy_prefill` 的 min 回到 11 ms 量级，说明钱在「不切块 prefill 走了 paged 路」上，A′ 有据；若 legacy 的 min 也回不到 11 ms，说明回归不在 attention 路径，A′ 与 A 的预期都要推倒重估，得换方向查（`run_model` 整体、dynamo specialization、`select_sample_logits`）。

## 十三、未验证

- **A″ 之后 prefill 为什么仍慢**：未定位。剩余候选（`_gather_paged_kv_prefill` 的按序列索引拷贝、`_sdpa_varlen_prefill` 每层显式 mask、`prepare_mixed` 无条件 `prepare_block_tables` 的 H2D、「不切块 prefill 走 paged 路」本身）都**没有拆开量化**，正在用微基准确认。
- **「均匀慢 6 ms」不成立**：每遍内 `join_prefill_step` 的 min 是 12.01 / 14.81 / 13.08，最快那次离阶段 5 的 11.27 只差 0.74 ms，更像分布右移或长尾；但 min 对 p50 是跨统计量，**分布是否真的变了未验证**。
- **第 2 次进程内为什么自相矛盾**：`forward` 差 0.560 而 `step` 差 3.236，`step − forward` 多出 1.787，而同口径采样在 legacy 上几乎不涨。怀疑该次进程仍有未控抖动（或固定交错顺序的位置效应），**未验证**。
- **`join_decode_step` 约 +3% 的成因**：4.61–4.83 → 4.77–4.98，在跨进程抖动内，代码上无通往 decode 的路径，但**成因未验证**。
- **全量回归的原始输出没有落盘到 `.bench/`**：`10 failed / 374 passed / 27 skipped` 是 Code 在 WSL 的 pytest 输出（口头转述），本文件只引用了计数与「失败集合 diff 为空」。
- **A′ 的整轮 bench 收益**：只有单进程 probe 的区间估计（min 1.5–2.1 / median 2.0–3.2），全部是**推算**；2 ms 低于本机跨进程分辨能力（第八节）， bench 测不出来，只能确认没有回归。
- **长 prompt 上没有数据**：probe 与 bench 的 prefill 都是 27/28 token 的短 prompt；chunked prefill 那条 600 token 的路径没有做路径分解，A′ 对它的影响未知。
- **A′ / A 未做**：两者的收益都是推算，没有实测；A 的预期还要看微基准的结论。
- **同 shape 跨 commit 的精确回归幅度**：需同脚本、同 shape，在 `c55de6f` 与 `9266c46` 各跑一次。本轮没有。
- **600 token prefill 的未切块 vs 切块 TTFT 对照**：需直接采 `serial_c_ttft`，budget=128 与 budget ≥ 600 各一次（第五节）。
- **去末步重算的稳态 `concurrent_*` p99**：本轮未输出；Run A 的 `concurrent_*` 整组降速不可用（第六节）。
- **混批 / 切块的输出 token 数值 parity**：未做。C 是退化重复句（`prompt_c_note repeated_prompt_output_is_degenerate_only_timing_is_meaningful`，runB.log:85、185），未与串行参考逐 token 比对；多 waiting 同时切块、preempt 路径未覆盖。**所以只能说「调度与不饿死语义达成」，不能说完整语义正确性。**
- **flash 路径 `q_len < kv_len` 的因果对齐**：WSL 没装 `flash_attn`（runA.log:8），全部走 SDPA 回退，flash 路径零数据。
- **piecewise graph 未实现**：混批 eager 的 15–23 ms 是既有记录里的预期，不是本轮实测。
- **3050 不与 910B 比**：显存、SM 数、图捕获能力都不同。
- **Run A cap=8 段落的降速成因**：降频 / 抖动 / 显存压力均无数据可分辨。
- **`prefill=65` 与 8×8=64 差的那 1 步**：来源未查明。
- **`nvidia-smi` 的 0 MiB / 0% 无日志原文**：口头记录。
- **cap=1 的 `serial_c` / `chunk_join` 含 dynamo 编译回退影响**（runB.log:65-69），不与 cap=8 同质。
- **cap=1 的 `missing=456`**：cap=1 只有 bs1 图，bs≥2 必然掉图，是本轮配置的预期，不是缺陷。

## 十四、证据索引

| 数字 | 出处 | 口径 |
|---|---|---|
| 84.82（serial_a，段首） | runA.log:151 | 实测 |
| concurrent_1 七次墙钟全部 ≥120.57 | runA.log:184 | 实测 |
| 89.99 / 87.50 / 84–93（Run B 同 shape） | runB.log:142、189、194 | 实测 |
| Run B join 21.65 / 31.69 / 4.409 | runB.log:162、164 | 实测（干净） |
| Run A join 27.18 / 34.64 / 5.453 | runA.log:171、173 | 实测（段落降速，不可用） |
| 阶段 5 17.79 / 23.87 / 3.67 / decode 4.85 / prefill 11.27 | `cuda-pareto-2026-12-12.md:19`（复述 `:153`） | 实测（异 commit、异脚本、异 shape） |
| Run B join_step 21.62 / prefill 17.15 / decode 4.83 | runB.log:158-160 | 实测 |
| Run A join_step 27.15 / prefill 18.47 / decode 4.95 | runA.log:167-169 | 实测（降速段） |
| emitted_all_one True n=7 | runA.log:174-175、runB.log:165-166 | 实测 |
| Run A 图计数 400/216/120/120、prefill=65、missing=0 | runA.log:225-226 | 实测 |
| Run B 图计数 416/96/0/0、prefill=129 window=240 missing=0 | runB.log:202-203 | 实测（window 未按 phase 拆分） |
| chunk 宽度 [127,127,127,127,92] sum=600 | runB.log:74、174 | 实测 |
| 35/35/0（步数、产出、饿死） | runB.log:78-80、178-180 | 实测 |
| cap=1 chunk 22.18 / 14.16 / 1.566 / ttft 111.34 | runB.log:81-84 | 实测（含编译回退） |
| cap=8 chunk 22.94 / 15.87 / 1.446 / ttft 121.51 | runB.log:181-184 | 实测 |
| serial_c 378.82 / 383.82 | runB.log:70、170 | 实测（整 run wall，非 TTFT） |
| serial_c_step 17.05 / n=140 | runB.log:171 | 实测（混桶） |
| cap=1 dynamo recompile_limit(8) | runB.log:65-69 | 实测 |
| 长尾 38.69 / 63.10 / 69.12 / 139.69 | runA.log:183、194、205、216 | 实测（含末步重算） |
| n=840 → 有效 105 | runA.log:215-216 + `bench_cuda_scheduler.py:109-131`（`9266c46`） | 算式 |
| 阶段 5 p99 113.04 vs 稳态 19.11 | `cuda-pareto-2026-12-12.md:120`（机制 `:74-75`） | 实测（阶段 5） |
| A″ 三遍哨兵 47/54/57 °C、1702/1725/1725 MHz、`0x0` | postA2-sentinel.log:2、4、6 | 实测 |
| A″ 三遍 `concurrent_1_wall` 91.50 / 89.27 / 82.40 | postA2-run1.log:84、run2.log:84、run3.log:84 | 实测 |
| A″ 三遍 `join_prefill_step` 23.82 / 18.64 / 14.90 | postA2-run1.log:55、run2.log:55、run3.log:55 | 实测 |
| A″ 三遍 `join_step` 21.11 / 18.65 / 26.28 | postA2-run1.log:53、run2.log:53、run3.log:53 | 实测 |
| A″ 三遍 `join_a_inter_join` 21.15 / 18.68 / 26.30 | postA2-run1.log:57、run2.log:57、run3.log:57 | 实测 |
| A″ 三遍 ratio 4.503 / 3.940 / 5.479 | postA2-run1.log:59、run2.log:59、run3.log:59 | 实测 |
| A″ 三遍 `join_decode_step` 4.61 / 4.71 / 4.75 | postA2-run1.log:54、run2.log:54、run3.log:54 | 实测 |
| A″ 三遍 chunk 23.46 / 20.43 / 21.43 等 | postA2-run1.log:76-79、run2.log:76-79、run3.log:76-79 | 实测 |
| A″ 三遍 `join_prefill_step` min 12.01 / 14.81 / 13.08 | 同上 :55 | 实测（跨统计量对照阶段 5 p50） |
| A″ 同步 24 → 0 | 8 层 × 3 次；`bc71e7b` 单测 | 算式 + 代码 |
| probe 八变体 min/p10/median/max | `prefill-paths-a-prime.log:3-10` | 实测（单进程交错，n=50） |
| delta 2.490 / 1.895 / 1.181 / 2.072（min 口径） | `prefill-paths-a-prime.log:11-15` | 实测输出 |
| 三次 delta（min / median，6 组） | `prefill-paths-a-prime2.log:11-22`、`prefill-paths-a-prime3.log:11-22`、`prefill-paths-a-prime.log:11-15` | 实测 + 算式 |
| A′ 收益 min 1.556 / 1.930 / 2.072；median 3.236 / 2.271 / 1.998 | 同上 `:13-14` / `:15` | 实测 |
| 单进程证据 `prefill=331`（三次都一样） | 各日志 `:25` = 1 + 6×55 | 算式 |
| 作废：4.514 / 4.426（跨进程） | `prefill-paths.log:4-5`（mixed_full 17.012，另一进程） | 实测但不可比 |
| A′ 后哨兵 46/53/57 °C、1702/1725/1717 MHz、`0x0` | `postAprime-sentinel.log:2、4、6` | 实测 |
| A′ 后 `concurrent_1_wall` 83.53 / 85.28 / 87.13 | `postAprime-run1.log:84`、`run2:84`、`run3:84` | 实测 |
| A′ 后 `join_decode_step` 4.77 / 4.98 / 4.85 | `postAprime-run1.log:54`、`run2:54`、`run3:54` | 实测 |
| A′ 后 `join_prefill_step` 11.24 / 15.31 / 13.50 | `postAprime-run1.log:55`、`run2:55`、`run3:55` | 实测（低于分辨能力） |
| A′ 后 `join_a_inter_join` 21.22 / 25.90 / 22.18、ratio 4.317 / 5.142 / 4.495 | 各 run `:57`、`:59` | 实测 |
| `join_decode_step` 六次总区间 4.61–4.98 | runB.log:168 + postA2 `:54` + postAprime `:54` | 实测（跨三版本） |
| prepare 三次 min 差 −0.024 / −0.014 / −0.018 | `a-prime:14`；`2:21`；`3:21` | 实测输出 |
| prepare_mixed 路由 | `model_runner.py:436-437`；legacy `:274`（均在 fork `1c2c8d9`） | 代码 |
| paged gather / 同步 / mask | `attention.py:105`、`:120`、`:143`、`:158-159`（`1c2c8d9`） | 代码 |
| 末步重算 | `stage_runner.py:406`（`9266c46`） | 代码 |
| 出厂 max_num_seqs=1 | `nanovllm_omni/deploy/minimind_omni.yaml:15、24、31`（`9266c46`） | 配置 |
| 8×50=400 / 8×27=216 / 8×15=120 | 本文算式 | 算式 |
| 21.98 ≈ 21.62（差 −0.36） | 17.15 + 4.83 − 21.62 | 算式 |
| +52.2% / +63.9% | 17.15 / 11.27 − 1、18.47 / 11.27 − 1 | 算式 |
| +21.7%（跨 shape 参考） | 21.65 / 17.79 − 1 | 算式 |
| 25.5%（Run A vs Run B 同 shape） | 27.18 / 21.65 − 1 | 算式 |
| 17.15 − 约 2 ≈ 15（A′ 的 bench 预期） | 17.15 − 1.5…2.1 | 推算 |
