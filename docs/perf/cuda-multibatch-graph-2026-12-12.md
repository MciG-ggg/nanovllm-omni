# CUDA 轨多 batch CUDA Graph：cap=1 vs cap=8（2026-12-12）

同一进程里先后测 `max_capture_bs=1` 和 `max_capture_bs=8`。cap=8 捕获 1、2、4、8 四张图，共用一个 graph pool。

结论：bs=1 的每步没有变快。bs=2/4/8 的 decode 步从 eager 的 16–23 ms 降到图回放的 5–12 ms。join B（runs=7，median 即测量条件里的 p50）cap=1 是 243.40 / 269.31 / 289.76 ms，cap=8 是 106.53 / 111.88 / 120.67 ms。cap=8 的 median 低于「等 A 排空再跑 B」的推算 139.80–149.94 ms。这列需要 `max_num_seqs > 1`。cap=8 的稳态显存比 cap=1 多 124.5 MiB allocated、510 MiB reserved。

默认 `thinker_max_capture_bs` 仍是 1。deploy 的 `max_num_seqs` 是 1，fork 会把捕获上限和它对齐，所以默认改成 8 也只捕获 bs=1。抬高上限是 bench 开关，不是新的默认。

上面的 join / tok/s 收益需要 `max_num_seqs > 1`，出厂 yaml 是 1。bench 运行时把 thinker 的 `max_num_seqs` 顶到 8，不是出厂配置。yaml 没有改。talker 真权重路径的批化 parity 见文末，5 次里 4 次不是逐字节。HTTP 层整段 tok/s 的前后对照，未验证。

## 测量条件

| 项 | 值 |
|---|---|
| 机器 | WSL2，Linux 6.18.58.1-microsoft-standard-WSL2，NVIDIA GeForce RTX 3050 4GB Laptop GPU |
| 代码 | join 表 commit `0c3adba`，runs=7。`52d2728` 没有重测 join。文末 Talker 节是 `491a9cb`。历史备注：工作区另有未提交改动：`stage.py` 注释、`tools/bench_cuda_scheduler.py` 的 dynamo cache、`third_party/nano-vllm` 里 `ModelRunner` 的 dynamo cache。子模块在这个 checkout 没有 `.git`，fork 改动不进父仓库 status |
| 脚本 | `tools/bench_cuda_scheduler.py` sha256 `8bdcd0283e8038b8d5c10a4123ab6f88bd5d6796cfb7a8465946a41e17d35523`。这是补回建模型前 dynamo cache 之后的脚本，不是 `83031be42ddc0281430bdd6232c765d9b40e0e97132c1d1fcae0bdba90a7e7b3` |
| 运行时 | Python 3.13.15，`.venv/bin/python`，torch 2.11.0+cu130，`flash_attn` 未装（SDPA fallback） |
| 模型 | `~/models/minimind-3o`，fp16，`max_model_len=4096`，`graph_max_seq_len=512` |
| 图 | cap=1 只捕获 bs=1，`dynamo cache_size_limit=8`。cap=8 捕获 1/2/4/8，limit=64，四张图一个 pool |
| 调度 | `max_num_seqs=8`，`max_num_batched_tokens=512`，`gpu_memory_utilization=0.6`，KV 163 × 256 |
| 入口 | `ThinkerDecodeSession(runner, backend="torch")`。`config.eos=-1`，每条跑满 `max_tokens=16` |
| 输入 | chat template。A = 「你好，请用一句话介绍你自己。」27 token；B = 「用一句话介绍北京。」23 token |
| 采样 | temperature=1e-5，repetition_penalty=1.05，top_p=1.0，max_tokens=16 |
| runs / warmup | 7 / 1 |
| 计时 | `time.perf_counter()`。`step()` 返回前已经 `torch.cuda.synchronize()`。wall 含 bridge recapture。每步是单次 `step()` 的间隔；decode 步去掉每次运行的第一步 |
| tok/s | 生成 token 数 / wall 秒 |
| TTFT | 从 `add()` 之前到第一个生成 token 在 `step()` 返回后可见。p50 是 `statistics.median`。p99 是 `(n-1)*0.99` 线性插值 |

命令：

```bash
cd ~/Projects/nanovllm-omni
HF_HUB_OFFLINE=1 .venv/bin/python -u tools/bench_cuda_scheduler.py --caps 1,8
```

stdout 在 `docs/perf/cuda-multibatch-graph-2026-12-12.txt`。两个 cap 是同一个进程、先后加载。cap=8 的加载是 0.6 s，权重还在分配器里，不和 cap=1 的 4.2 s 比。

## 显存

单独进程、模型加 KV 之后再捕获。`graph_max_seq_len=512`，`max_model_len=4096`，fp16，8 层，hidden 768，8 个 query head，4 个 KV head，head dim 96。

| 捕获 | allocated 增量 (MiB) | reserved 增量 (MiB) | 捕获中 peak allocated 增量 (MiB) | graph pool 段 |
|---|---:|---:|---:|---|
| 只有 bs=1 | 8.14 | 26 | 10.03 | 1 个，24 MiB |
| 只有 bs=2 | 8.14 | 26 | 11.91 | 1 个，24 MiB |
| 只有 bs=4 | 8.14 | 24 | 15.69 | 1 个，22 MiB |
| 只有 bs=8 | 8.14 | 44 | 23.24 | 1 个，42 MiB |
| 1/2/4/8 共用一个 pool | 8.14 | 46 | 23.24 | 1 个，44 MiB |
| bs=1 一个 pool，2/4/8 另一个 pool | 8.14 | 50 | 24.05 | 2 个，各 24 MiB |

`memory_allocated` 的增量在六格里都是 8.14 MiB。差在 reserved 和 pool 段。共用一个 pool 比只捕获 bs=1 多 20 MiB reserved。拆成两个 pool 再多 4 MiB reserved，不解决字节问题，所以不用。

加载后的稳态，来自同一进程的 A/B：

| cap | allocated (MiB) | reserved (MiB) | 跑完 n=8 的 peak allocated / reserved |
|---|---:|---:|---|
| 1 | 713.5 | 744.0 | 718.5 / 748.0 |
| 8 | 838.0 | 1254.0 | 853.1 / 1258.0 |

cap=8 的 838.0 不是「模型加四张图」。单独捕获时四张图的 reserved 增量是 46 MiB。838.0 出现在同一进程先跑完 cap=1、`destroy_process_group` 之后再加载 cap=8。单独加载 cap=8 测到的是 713.55 allocated、764 reserved。这两次加载的差没有拆开，不把 124.5 MiB 写成四张图的代价。

4GB 卡放得下。cap=8 跑 n=8 时 peak reserved 1258 MiB。

## 为什么共用一个 pool

ADR 0012 把 bs=1 bridge 末位变化记成「和更大的图共用 pool，归约顺序变了」。这次的对照不是那样。

`RMSNorm` 的 `rms_forward` 和 `add_rms_forward` 带 `@torch.compile`。捕获 8、4、2、1 会为每个 bucket 编一份新的 RMS specialization。默认 `cache_size_limit=8` 在编完前就把 bs=1 的那份逐出。被逐出之后，bs=1 的图回放写出另一份 bridge。token 也变：cap=1 的末三位是 345、644、4297；cache 被挤掉的 cap=8 末三位是 334、6392、302。

`cache_size_limit=64` 在建模型之前设上，cap=8 的 bs=1 逐字节回到 cap=1：

- 累积 bridge：`f4baeb98f753f899db1462a70fa26aa02f4fc4b6ec6fbba084595746bc4aa402`，形状 `(42, 768)` fp16
- 全序列 recapture：`8a30645b4f008b22cb6db315fba3d49f3505473f458815852258468000c7dd72`，形状 `(43, 768)` fp16
- 16 个 token：`1968 1364 463 1203 1977 5225 1282 1135 294 410 3854 2237 746 345 644 4297`

这是一条 prompt、`max_tokens=16`、temperature=1e-5 的对照，不是 `tests/test_minimind_graph_parity.py`。那个测试跑的是三阶段音频，本轮没有跑。

`ModelRunner` 在有效捕获上限大于 1 时把 cache 提到至少 64。上限是 1 时不改，默认路径仍是 8。bench 在建模型之前再设一次，因为第一次 RMS compile 发生在 `ModelRunner` 读到这个值之前。

## 每步 A/B

每步是 `step()` 的间隔。n=1 的第一步是 27 token 的 prefill，不进 decode 列。n=2/4/8 的第一步是整批 prefill。decode 列是去掉第一步之后的 p50。tok/s 是 n × 16 / wall p50。

| bs | cap=1 decode p50 (ms) | cap=8 decode p50 (ms) | cap=1 wall p50 (ms) | cap=8 wall p50 (ms) | cap=1 tok/s | cap=8 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 3.62 | 3.94 | 76.04 | 85.16 | 210.40 | 187.88 |
| 2 | 16.54 | 4.97 | 298.94 | 126.30 | 107.05 | 253.37 |
| 4 | 16.91 | 7.47 | 317.24 | 177.28 | 201.74 | 361.01 |
| 8 | 22.86 | 12.47 | 471.06 | 317.07 | 271.73 | 403.70 |

bs=1 两边都有图。cap=8 的 decode p50 比 cap=1 高 0.32 ms，wall 高 9.12 ms。不是加速。

bs=2 的 decode 步 16.54 → 4.97 ms。wall 298.94 → 126.30 ms。tok/s 107.05 → 253.37。

bs=4 的 decode 步 16.91 → 7.47 ms。wall 317.24 → 177.28 ms。tok/s 201.74 → 361.01。

bs=8 的 decode 步 22.86 → 12.47 ms。wall 471.06 → 317.07 ms。tok/s 271.73 → 403.70。

stage 1 的 cap=1 并发 wall p50 是 n=1 90.07、n=2 271.11、n=4 319.90、n=8 429.99 ms。这次 cap=1 是 76.04、298.94、317.24、471.06。n=1 低 14 ms，n=8 高 41 ms。同一次运行里 serial A 的 p50 是 77.10，stage 1 是 84.33，两边的 min/max 重叠。不把 14 ms 和 41 ms 收成一个系数。

## join

A 先跑 3 步，再 `add()` B。join B 从 B 到达算到 B 完成。

| 指标 | cap=1 median (ms), runs=7 | cap=1 min / max | cap=8 median (ms), runs=7 | cap=8 min / max |
|---|---:|---|---:|---|
| serial A | 77.10 | 71.31 / 81.95 | 82.35 | 77.05 / 90.85 |
| serial B | 77.16 | 72.12 / 85.61 | 83.03 | 73.05 / 93.87 |
| join B（从到达算） | 269.31 | 243.40 / 289.76 | 111.88 | 106.53 / 120.67 |
| join 整段 wall | 293.51 | 262.50 / 307.63 | 131.64 | 123.31 / 138.95 |
| join B / serial B（需要 max_num_seqs > 1） | 3.490 |  | 1.348 |  |

stage 1 的 join B p50 是 258.16（233.17 / 299.16），join wall 是 274.94。这次 cap=1 的 269.31 和 293.51 落在那次的 min/max 里。serial B 的 77.16 比 stage 1 的 74.91 高 2.25 ms。

「等 A 排空再跑 B」按 ADR 0026 的算法：`(16-3)/16 × serial A p50 + serial B p50`。cap=1 是 139.80 ms，cap=8 是 149.94 ms。这是算式，不是另一次测量。

cap=1 的 join B p50 269.31 高于推算 139.80。cap=8 的 111.88 低于推算 149.94，也低于 cap=8 自己的 serial B 83.03 加 A 剩余推算。join wall 131.64 低于 serial A 加 serial B 的 165.38。

## 并发

| n | cap | wall p50 (ms) | wall min / max | tok/s p50 | tok/s min / max | TTFT p50 | TTFT p99 | TTFT min / max | TTFT 样本 |
|---|---|---:|---|---:|---|---:|---:|---|---:|
| 1 | 1 | 76.04 | 69.39 / 90.05 | 210.40 | 177.67 / 230.58 | 13.16 | 16.64 | 9.71 / 16.68 | 7 |
| 1 | 8 | 85.16 | 82.42 / 89.10 | 187.88 | 179.58 / 194.13 | 14.39 | 18.61 | 10.56 / 18.86 | 7 |
| 2 | 1 | 298.94 | 262.28 / 327.51 | 107.05 | 97.71 / 122.01 | 12.95 | 19.08 | 10.73 / 19.08 | 14 |
| 2 | 8 | 126.30 | 112.90 / 141.00 | 253.37 | 226.95 / 283.44 | 16.65 | 26.40 | 11.46 / 26.40 | 14 |
| 4 | 1 | 317.24 | 310.28 / 352.25 | 201.74 | 181.69 / 206.27 | 14.76 | 20.51 | 13.33 / 20.51 | 28 |
| 4 | 8 | 177.28 | 166.66 / 179.80 | 361.01 | 355.96 / 384.01 | 15.42 | 18.21 | 14.71 / 18.21 | 28 |
| 8 | 1 | 471.06 | 403.73 / 507.94 | 271.73 | 252.00 / 317.04 | 23.23 | 33.90 | 18.82 / 33.90 | 56 |
| 8 | 8 | 317.07 | 295.43 / 333.35 | 403.70 | 383.98 / 433.27 | 20.64 | 39.12 | 19.89 / 39.12 | 56 |

stage 1 的 cap=1 表：n=1 tok/s 177.65、TTFT p50 12.76；n=2 tok/s 118.03、TTFT 13.18；n=4 tok/s 200.06、TTFT 14.24；n=8 tok/s 297.68、TTFT 24.95。这次 cap=1 的 n=4、n=8 tok/s 和 TTFT 落在同一档。n=1 的 tok/s p50 210.40 高于 stage 1 的 177.65，因为 wall p50 是 76.04 而不是 90.07；两次的 wall 区间重叠（69.39–90.05 对 76.38–97.84）。

同一轮里 n 个请求的 TTFT 相同。8 × 27 = 216，小于 `max_num_batched_tokens=512`，一次 prefill 同时交出第一个 token。p99 因此接近最慢的一轮。

## 测到了什么，没测到什么

测到了：thinker 单 stage、这两条 prompt、greedy、同一进程里 cap=1 和 cap=8 的 serial、join、n=1/2/4/8。bs=1 的累积 bridge 和全序列 recapture 在 `cache_size_limit=64` 下与 cap=1 逐字节相同。

未验证：

- `tests/test_minimind_graph_parity.py` 的三阶段 WAV 字节。本轮没跑
- talker / code2wav
- 随机采样逐 token
- bridge recapture 单独占 wall 的比例
- 同一进程里 cap=8 稳态 838.0 MiB 里，有多少是前一次 cap=1 留下的分配器保留
- `cache_size_limit=64` 在别的模型形状上够不够

这些不写 0。

## 原始输出

- 脚本：`tools/bench_cuda_scheduler.py`
- 本文：`docs/perf/cuda-multibatch-graph-2026-12-12.md`
- stdout：`docs/perf/cuda-multibatch-graph-2026-12-12.txt`

## 复跑

脚本从 `0c3adba` 的 `83031be42ddc0281430bdd6232c765d9b40e0e97132c1d1fcae0bdba90a7e7b3` 补回建模型前的 dynamo cache 之后，sha256 是 `8bdcd0283e8038b8d5c10a4123ab6f88bd5d6796cfb7a8465946a41e17d35523`。用这份脚本把 `--caps 1,8` 又跑了一次。上面的表不改。这一节只核对 bs=2 decode、join B、n=2 tok/s。

命令与上面相同。stdout 在 `docs/perf/cuda-multibatch-graph-2026-12-12-rerun.txt`。commit 仍是 `0c3adba`。cap=1 的 `dynamo_cache` 是 8，图是 `[1]`。cap=8 的 `dynamo_cache` 是 64，图是 `[1, 2, 4, 8]`。稳态显存与上表相同：cap=1 是 713.5 / 744.0 MiB，cap=8 是 838.0 / 1254.0 MiB。

| 指标 | 上表 cap=1 | 复跑 cap=1 | 上表 cap=8 | 复跑 cap=8 |
|---|---:|---:|---:|---:|
| bs=2 decode p50 (ms) | 16.54 | 15.51 | 4.97 | 5.13 |
| join B p50 (ms) | 269.31 | 326.11 | 111.88 | 116.94 |
| n=2 tok/s | 107.05 | 113.90 | 253.37 | 267.18 |

三格都还在同一量级，方向不变。bs=2 的 decode 仍是 cap=1 约 16 ms、cap=8 约 5 ms。n=2 的 tok/s 仍是 cap=8 高于 cap=1（267.18 对 113.90，上表是 253.37 对 107.05）。

这次复跑是 n=1，不并进上面 runs=7 的 min/median/max。3.490 和 3.739 都需要 max_num_seqs > 1。join B 的 cap=8 是 116.94，上表是 111.88。cap=1 是 326.11，上表是 269.31，高出 21%，也高出上表那次的 max 289.76。复跑的 join B / serial B 是 3.739，上表是 3.490。serial B 这次 p50 是 87.23（80.36 / 100.34），上表是 77.16。等 A 排空的推算这次是 cap=1 161.35 ms、cap=8 154.12 ms，仍是算式，不是另一次测量。cap=8 的 join B 仍低于这个推算。

## Talker CUDA 轨（2026-12-12，HEAD 工作树，commit `86a5c31` 加未提交改动）

机器：WSL2，RTX 3050 4GB Laptop GPU，torch 2.11.0+cu130，无 flash_attn。
权重 `~/models/minimind-3o`，Mimi `/home/mcig/mimi`。`HF_HUB_OFFLINE=1`。
解释器 `.venv/bin/python`。脚本不进仓库：`/tmp/stage3-wrap/measure_t8_t9.py`，
日志 `/tmp/stage3-wrap/measure.log`。pytest 日志 `/tmp/stage3-wrap/pytest-p1p2.log`。

出厂 `deploy/minimind_omni.yaml` 三个 stage 的 `max_num_seqs` 都是 1。
有效 cap = `min(max_capture_bs, max_num_seqs)`。上面 thinker 的 cap=8 收益
（图命中、join、吞吐）需要 `max_num_seqs > 1`，是 bench 开关，不是出厂行为。
yaml 没有改。

### ADR 0022 P1 / P2

命令：`MINIMIND_PARITY_MIMI_DIR=/home/mcig/mimi .venv/bin/python -m pytest tests/test_minimind_talker_parity.py -vv --tb=short -rA`。
结果：**4 passed，0 failed，0 skipped，35.05s**。

| 用例 | 结果 | 判据出处 |
|---|---|---|
| `test_audio_code_parity_verdict_uses_top_k_candidates` | passed | 代码实际：合成 logits，EXACT / TOP_K_MATCH / FAIL |
| `test_talker_and_code2wav_are_deterministic` | passed | 代码实际：同 seed 两遍 `torch.equal`，WAV sha256 相同 |
| `test_rewritten_audio_codes_match_vendor` | passed | ADR 0022 三档；代码实际另加：帧数对不齐直接 FAIL，只看第一个分歧位，`step = frame_index + codebook_index + 1`，K=5，双向互含 |
| `test_rewritten_audio_logits_match_vendor` | passed | ADR 0022：max ≤ 0.125 且 mean ≤ 0.01，比较位置数 > 0 |

P1 是 greedy（`temperature=0`）。同一次脚本另打印：vendor 16 帧、rewritten 16 帧、verdict=`EXACT`。
P2 同一次打印：比较位置 212，max abs diff `0.03125`，mean abs diff `3.013e-05`。

这套 gate 和重构回归闸门不是同一件事。回归闸门是 `tests/test_talker_batch_parity.py`：
合成 bridge、CPU fp16、dense KV，bs=2 并发对两条顺序跑逐字节相同。
Chief 已跑过：**1 passed，不是 skip**。

### 窗口化 KV，CUDA fp16

teacher-forced，dense 对 windowed，5 个 seed（42、7、1、11、99），每 seed 16 步。
logits max abs diff 五次都是 `0.0625`。mean abs diff min / median / max =
`0.003344 / 0.003867 / 0.004217`。

阈值**未定**。P2 的 0.125 / 0.01 是给 lm_head 形状差校准的，直接套到 attention 窗口
上等于放宽了不相关的量；ADR 0011 §4.2 的 0.0625 / 0.0047 是 talker vendor-vs-rewritten
的 teacher-forced 对照，也不是窗口口径。要给窗口定阈值，得先按窗口自己的口径跑一次
dense-vs-windowed 的偏差分布再定 —— 上面的 5 次分布只是观测，不是闸门。
下面码的一致性是另一张表，且它没过。

生成路径，同 5 个 seed，`num_steps=32`，temperature 0.2，repetition penalty 1.05。
码用 ADR 0022 三档（代码实际的帧数规则同样适用）：

| seed | 帧数 dense / windowed | 判据 |
|---:|---|---|
| 42 | 24 / 24 | TOP_K_MATCH |
| 7 | 0 / 0 | EXACT |
| 1 | 11 / 21 | FAIL |
| 11 | 9 / 24 | TOP_K_MATCH |
| 99 | 0 / 0 | EXACT |

5 个里 1 个 FAIL，2 个是空输出的 EXACT。窗口化 KV 在 CUDA fp16 上没有过码的一致性。

显存是 `max_memory_allocated` / `max_memory_reserved`，含权重：

| 臂 | allocated min / median / max | reserved |
|---|---|---|
| dense | 216.16 / 216.34 / 216.62 MiB | 226 MiB |
| windowed | 318.53 / 318.67 / 318.69 MiB | 336 MiB |

windowed 比 dense 多约 102 MiB allocated、110 MiB reserved。
wall 和 steps/s 被提前停止的 0 帧样本拉开，不拿来比吞吐。
只看两边都发出帧的 seed 42：dense 425.6 ms（75.19 steps/s），windowed 521.5 ms（61.36 steps/s）。
这一格 windowed 更慢，n=1，不能当曲线。

### talker 批化，只给建议，没改架构

CUDA fp16，dense，`max_num_seqs=8`（bench 开关，不是出厂 yaml）。
两条等长请求，5 个 seed。serial 是两次单跑 wall 相加，batch 是一次入队两条。

| seed | serial ms | batch ms | 逐字节相同 |
|---:|---:|---:|---|
| 42 | 546.6 | 310.6 | 否 |
| 7 | 354.4 | 281.1 | 否 |
| 1 | 353.0 | 272.4 | 否 |
| 11 | 468.0 | 338.2 | 否 |
| 99 | 184.2 | 103.6 | 是 |

serial min / median / max = 184.2 / 354.4 / 546.6 ms。
batch min / median / max = 103.6 / 281.1 / 338.2 ms。
5 次里 4 次字节不同。`batch_size_histogram` 出现过 2，说明两条进了同一步。
不等长直接 `ValueError: talker batch rows have different sequence lengths: [8, 12]`，
代码拒绝右补齐，因为 RoPE 和 mask 会跟着动。

建议：现在不批化。出厂 `max_num_seqs=1` 本来也不生效；等长才进同一 batch；
真权重路径的字节 parity 这 5 次里 4 次不成立。窗口化 KV 同样先别开：
CUDA fp16 上多约 102 MiB。logits 落在 0.125 / 0.01 里，但 seed 1 的帧数是 11 对 21，按帧数不同判 FAIL。
