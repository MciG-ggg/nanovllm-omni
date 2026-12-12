# CUDA 轨 TPOT 尖刺、前缀缓存与 Pareto（2026-12-12）

机器：WSL2，RTX 3050 4GB Laptop GPU，torch 2.11.0+cu130，无 flash_attn。权重 `~/models/minimind-3o`，fp16。
commit `c55de6f`，子模块 `c19ec99`。解释器 `.venv/bin/python`。`max_num_seqs=8`。seed 7。temperature 1e-5。
runs=7，warmup=1。脚本不进仓库：`/tmp/stage3-wrap/tpot_probe2.py`。
cap=8 的尖刺在 `tpot2.log`。cap=1 的尖刺和前缀缓存在 `tpot3.log`（`PROBE_ONLY=cap1`，新进程）。
`tpot2.log` 的 `== prefix` 段是 `AssertionError`，那一组数字不用。
出厂 yaml 三个 stage 的 `max_num_seqs` 都是 1。这里的 cap 和 batch 都是 bench 开关，不是出厂行为。

测量方法：两条 decode 先跑到各自完成 6 个 decode token。再插入一条 28 token 的新请求。
decode 步是插入之前、两条都在同一步、且 `is_prefill=False` 的 `step()` 墙钟。
可见间隔是插入请求的 prefill 步之和，加上它之后的第一个 decode 步。
`step()` 前后都 `torch.cuda.synchronize()`。

## TPOT 尖刺

| cap | budget | decode 步 min/p50/p99/max (ms) | prefill 步数 | prefill 步 max min/p50/max (ms) | 可见间隔 min/p50/p99/max (ms) | 间隔 p50 / decode p50 |
|---:|---:|---|---:|---|---|---:|
| 8 | 512 | 4.38 / 4.85 / 7.10 / 7.10 | 1 | 9.40 / 11.27 / 16.72 | 15.71 / 17.79 / 23.78 / 23.87 | 3.67 |
| 8 | 8 | 4.30 / 4.66 / 6.74 / 6.74 | 4 | 11.69 / 17.22 / 20.17 | 50.87 / 63.45 / 73.74 / 73.96 | 13.62 |
| 1 | 512 | 12.10 / 15.67 / 29.77 / 29.77 | 1 | 9.07 / 10.84 / 11.27 | 21.06 / 25.11 / 31.12 / 31.25 | 1.60 |

cap=8、budget=512 的可见间隔 p99 是 23.78 ms，对 decode p99 7.10 ms 是 3.35 倍。这超过 2 倍。
但绝对值只是 23.87 ms。这个负载的 prompt 是 28 token，prefill 只占一步。

budget=8 把同一条 28 token prefill 切成 4 步：`num_scheduled_tokens` 是 8、8、8、4，`num_cached_tokens` 是 0、8、16、24。
这是路线甲的现有机制。单步最大 p50 从 11.27 ms 变成 17.22 ms，可见间隔 p50 从 17.79 ms 变成 63.45 ms。
切块没有降低这个负载的尖刺，而是把一次尖刺变成四次。

cap=1 的 decode 步 p50 是 15.67 ms，可见间隔 p50 是 25.11 ms，比值 1.60。没有超过 2 倍。这一行来自 `tpot3.log`。上面两行 cap=8 来自 `tpot2.log`，那份日志的前缀段后来崩了，尖刺段是在崩溃之前打印的。

## 前缀缓存

数据只来自 `tpot3.log` 的 `== prefix`。cap=1，budget=1024，runs=7，warmup=1。
同一份日志里，尖刺用的那个 runner 打印了 `blocks 163`。前缀这段只打印了 `runner_budget 1024`，块数没打印，未验证。

探针里 `cold` 是 `_one()` 的第一次请求，`warm` 是第二次。两次各建一个 `ThinkerDecodeSession`，也就是各有一个新的 `Scheduler` 和 `BlockManager`。
`can` 不是第二次请求跑起来时的返回值。它是第一次请求结束后，拿**那一个** `block_manager` 再调 `can_allocate`。第二次请求看不到这张 hash 表。

| prompt | token | 块数 | 第一次结束后的 hash map | 同一张表上的 can_allocate | 第一次 prefill p50 (ms) | 第二次 prefill p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 短 | 27 | 1 | 0 | 0 | 10.69 | 13.45 |
| 长 | 768 | 3 | 3 | 2 | 16.70 | 16.34 |

27 token 不满 256，没有满块。第一次结束后 map 是 0，`can_allocate` 返回 0，七次都是 0。
768 token 有 3 块，扫描停在 `num_blocks - 1`。第一次结束后 map 是 3，同一张表上 `can_allocate` 返回 2，walk 命中 block 0 和 1，七次都是 2。
这只说明账本在**同一个** `BlockManager` 里能命中。计时的第二次请求是另一张空表，不能写成命中臂。

两次 prefill 都是 n=7。短 prompt 第二次 p50 比第一次高 2.76 ms，但两次 `can` 都是 0，这个差不是缓存。
长 prompt 第二次 p50 低 0.36 ms。第一次 min/p99 是 14.52 / 19.74 ms，第二次是 14.57 / 20.64 ms，第二次的 p99 更高。差在 run-to-run 里面，不写成「命中后快了 0.36 ms」。

这段计时还叠了 dynamo 警告，见下面一节。命中数是调度账本，警告不影响 `can` 是 0 还是 2。毫秒数不能当成干净的 prefill。

`recapture_bridge_minimind` 的壁钟，去掉第一次 452.81 ms 的冷启动：

| 序列长度 | n | min / p50 / p99 / max (ms) |
|---:|---:|---|
| 29 | 15 | 10.57 / 12.75 / 22.07 / 22.86 |
| 770 | 16 | 16.80 / 18.34 / 25.35 / 25.75 |

短 prompt 的两次 prefill p50 是 10.69 和 13.45 ms，bridge 重算 p50 是 12.75 ms。长 prompt 的两次 prefill p50 是 16.70 和 16.34 ms，重算 p50 是 18.34 ms。
重算和 prefill 同量级。这组第二次请求并没有复用那张表。同一张表上的实测在后面的结论里。

`tpot2.log` 的 `== prefix` 在第一次 `_one()` 里崩了：`scheduler.py:71` 的 `assert scheduled_seqs`。那是同一个进程里已经建过三个 runner 之后，新建的 cap=1、budget=1024 runner。traceback 没有打印这个 runner 的 `num_kvcache_blocks`，所以是 `can_allocate` 返回 -1，还是最后一条 running 在 `can_append` 失败后把自己 preempt 掉，未验证。`tpot3.log` 是新进程，没有撞上。空调度直接断言，而不是回到 prefill，这是技术债，本轮不改子模块。

## Pareto

横轴是并发 n。纵轴是 aggregate tok/s、TTFT、TPOT。
cap=1 和 cap=8 都是 bench 开关，需要 `max_num_seqs > 1`。出厂 yaml 三个 stage 的 `max_num_seqs` 都是 1，这里没改 yaml。
TTFT 和 TPOT 只描述这一次负载，不往别的 prompt 长度外推。

TPOT 是同一请求上相邻两个生成 token 的完成时刻之差，不是 `step()` 的墙钟。
完成时刻取 `step()` 返回之后。这次负载里请求一起提交、每步各出一个 token，所以「全部间隔」的 p50 和 decode 步 p50 差不超过 0.02 ms。口径不同，数字重合。稳态去掉了最后一个间隔，中位数会再偏一点。
最后一步的 `step()` 在返回前调用 `recapture_bridge_minimind`。每个请求的最后一个间隔包含这次整段重算。
表里同时给全部间隔，和去掉最后一个间隔的稳态。图用稳态，因为全部间隔的 p99 是重算，不是逐 token。

### 历史基线，commit `0c3adba`

下表从 `docs/perf/cuda-multibatch-graph-2026-12-12.md` 的并发表和每步表抄来。runs=7，`max_num_seqs=8`。
那一轮没有单独的 TPOT 列。decode p50 是去掉第一步之后的 `step()` 间隔。

| n | cap=1 tok/s | cap=8 tok/s | cap=1 TTFT p50 (ms) | cap=8 TTFT p50 (ms) | cap=1 decode p50 (ms) | cap=8 decode p50 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 210.40 | 187.88 | 13.16 | 14.39 | 3.62 | 3.94 |
| 2 | 107.05 | 253.37 | 12.95 | 16.65 | 16.54 | 4.97 |
| 4 | 201.74 | 361.01 | 14.76 | 15.42 | 16.91 | 7.47 |
| 8 | 271.73 | 403.70 | 23.23 | 20.64 | 22.86 | 12.47 |

### 本次复测，commit `c55de6f`，子模块 `c19ec99`

机器：WSL2，RTX 3050 4GB，torch 2.11.0+cu130，无 flash_attn。
prompt 是「你好，请用一句话介绍你自己。」，chat template 之后 27 token。`max_tokens=16`，temperature 1e-5，repetition_penalty 1.05。
runs=7，warmup=1。`max_num_seqs=8`，`max_num_batched_tokens=512`，`gpu_memory_utilization=0.6`。
同一进程先 cap=1 再 cap=8。cap=1 只有 bs=1 的图，`dynamo_cache=8`，稳态 713.5 / 744.0 MiB。
cap=8 图是 `[1, 2, 4, 8]`，`dynamo_cache=64`，稳态 837.4 / 1448.0 MiB。加载时间 cap=1 是 5.2 s，cap=8 是 0.6 s，权重还在分配器里，不和 cap=1 比加载。
日志：`/tmp/stage3-wrap/pareto-c55de6f.log`，不进仓库。脚本：`tools/bench_cuda_pareto.py`。

| n | cap | tok/s p50 | tok/s min / max | TTFT p50 | TTFT p99 | decode p50 | peak allocated / reserved (MiB) |
|---:|---:|---:|---|---:|---:|---:|---|
| 1 | 1 | 202.80 | 179.79 / 229.41 | 10.50 | 14.79 | 3.60 | 714.5 / 744.0 |
| 1 | 8 | 205.29 | 181.93 / 220.24 | 11.41 | 13.83 | 3.73 | 838.4 / 1448.0 |
| 2 | 1 | 120.42 | 108.28 / 125.19 | 13.65 | 22.10 | 14.77 | 714.8 / 744.0 |
| 2 | 8 | 270.93 | 244.42 / 285.24 | 11.99 | 23.64 | 5.25 | 838.6 / 1448.0 |
| 4 | 1 | 203.72 | 169.40 / 215.91 | 15.68 | 21.73 | 16.43 | 716.0 / 746.0 |
| 4 | 8 | 335.53 | 322.08 / 363.96 | 16.21 | 28.65 | 8.19 | 839.9 / 1450.0 |
| 8 | 1 | 321.52 | 299.52 / 342.69 | 20.29 | 22.75 | 18.41 | 718.5 / 748.0 |
| 8 | 8 | 378.57 | 349.75 / 404.24 | 32.81 | 36.10 | 13.85 | 842.4 / 1452.0 |

TPOT，单位 ms。「全部」含最后一个间隔。「稳态」去掉它。「末间隔」是这一个间隔自己的 p50。

| n | cap | 全部 p50 / p99 | 稳态 p50 / p99 | 末间隔 p50 |
|---:|---:|---|---|---:|
| 1 | 1 | 3.60 / 17.38 | 3.54 / 4.74 | 14.76 |
| 1 | 8 | 3.74 / 15.70 | 3.66 / 5.41 | 13.66 |
| 2 | 1 | 14.78 / 36.56 | 14.50 / 24.06 | 35.23 |
| 2 | 8 | 5.26 / 32.12 | 5.19 / 7.86 | 27.24 |
| 4 | 1 | 16.44 / 56.98 | 16.05 / 32.49 | 54.29 |
| 4 | 8 | 8.20 / 57.19 | 8.00 / 11.51 | 49.69 |
| 8 | 1 | 18.42 / 108.09 | 18.20 / 38.11 | 99.43 |
| 8 | 8 | 13.87 / 113.04 | 13.38 / 19.11 | 107.93 |

cap=8 的末间隔 p50 随 n 是 13.66、27.24、49.69、107.93 ms。n=1 的 13.66 ms 和上文 29 token 重算 p50 12.75 ms 同一量级。
本轮没有把重算从 `step()` 里面单独拆出来再计一次。

和 `0c3adba` 那张表比，只看新 p50 是不是落在旧的 min/max 里面，不把差值说成趋势。
旧表的 tok/s min/max 和 wall 的 min/max 在并发文档里。TTFT 的 p50 八格都落在旧的 min/max 里。
tok/s 的 p50 落在旧 min/max 里面的是 n=1 cap=1、n=2 两个 cap、n=4 cap=1。
落在外面的是：n=1 cap=8 的 205.29（旧 max 194.13），n=4 cap=8 的 335.53（旧 min 355.96），n=8 cap=1 的 321.52（旧 max 317.04），n=8 cap=8 的 378.57（旧 min 383.98）。
旧的 decode 列只有 p50，没有 min/max，不判断区间。n=1 仍然是 cap=8 没有更快（3.60 对 3.73 ms）。n=2/4/8 仍然是 cap=8 的 decode p50 更低。
cap=8 的 allocated 稳态 837.4 MiB，旧表是 838.0。reserved 稳态 1448 MiB，旧表是 1254，不在同一档。不解释成图变大。

![Pareto](cuda-pareto-2026-12-12.svg)

图内文字是英文。这台 WSL 的 matplotlib 默认字体没有中文。
图上的 TPOT 是稳态 p50 和 p99。图注写明 cap 是 bench 开关，以及 TTFT、TPOT 不外推。

复现，在仓库根目录：

```
HF_HUB_OFFLINE=1 .venv/bin/python -u tools/bench_cuda_pareto.py
.venv/bin/python tools/plot_pareto.py
```

绘图脚本不读日志，数字写在 `tools/plot_pareto.py` 里。重跑 bench 不会自动改图。
matplotlib 不是包依赖。这台 `.venv` 原来没有 pip，先 `.venv/bin/python -m ensurepip`，再 `.venv/bin/python -m pip install matplotlib`。
装上的是 matplotlib 3.11.2，cp313 的 wheel。不要用系统 pip 的 cp312 wheel。

## 路线甲：不采用

实测。机器同上，commit `c55de6f`，子模块 `c19ec99`，runs=7，warmup=1，cap=8，seed 7。
日志 `/tmp/stage3-wrap/tpot2.log`。机制已经在 `scheduler.py:42-49`，只允许队列第一条切块。kernel 仍是 prefill 路径，decode 序列不在同一次 forward 里。

budget=512 把 28 token 的 prefill 放在一步。可见间隔 p50 是 17.79 ms，对 decode 步 p50 4.85 ms 是 3.67 倍。prefill 步 p50 是 11.27 ms。
budget=8 把同一条切成 4 步，`num_scheduled_tokens` 是 8、8、8、4。可见间隔 p50 是 63.45 ms，比值 13.62。单步 prefill 的 p50 从 11.27 ms 涨到 17.22 ms。
尖刺变大，不是变小。这一轮不采用切块来降这个负载的尖刺。

## 路线乙：本轮不做

不是已完成。统一的 varlen 混批会让混批那一步走 eager。CUDA Graph 只捕获 decode 的固定形状，而这一轮的收益全部来自图回放。
还要改这几处：`llm_engine.py:50-53` 的 `is_prefill` 是整批一个布尔；`model_runner.py:258` 的 `prepare_prefill` 和 `:301` 的 `prepare_decode` 是两条路径；`attention.py:200` 按这个布尔选 K/V；`embed_head.py:58` 用 `cu_seqlens_q[1:]-1` 取每序列最后位置。
工作量是天级到周级。本轮没改这些文件。

以后要做的前置：先有一套能同时接受 prefill token 和 decode 的 1 token 的 paged attention，并且说清混批那一步不走现在这些 decode 图。在那之前不要把这条写成已经反转了曲线。

## 前缀缓存的结论

两句，不要合成「前缀缓存没收益」。

(a) 跨 session 命中不了，这是结构，不是这次没跑到。`Scheduler.__init__` 每次新建一张空的 `BlockManager`（`scheduler.py:15`）。
旧探针的第二次 `_one()` 就是新 session，所以 warm/cold 两臂都不是命中臂。27 token 七次 `can` 都是 0。768 token 那次 `can: 2` 是打在第一次请求自己的表上。那组毫秒数不能用来判断前缀缓存。
`stage.py:350` 在没有活动请求时把 session 置空，`:357` 在有请求时复用，`:418` 在 drop 时置空。`stage_runner.py:409` 的 one-shot 每批新建一个 session。
同一批、同一个 session 里的请求才共享一张表。

(b) 同一 session 里测过。脚本不进仓库：`/tmp/stage3-wrap/same_session_prefix.py`。
commit `c55de6f`，子模块 `c19ec99`。768 token，`max_tokens=2`，所以 prefill 那一步不包含收尾的重算。runs=7，warmup=1。
命中臂是先跑完一条，再在同一个 session 里提交前缀相同的第二条。未命中臂是第二条的前缀整段错开。
探针把 dynamo `cache_size_limit` 抬到 64，日志里 `recompile_limit` 是 0 次。仓库里的块大小没改，进程结束时 `Sequence.block_size` 回到 256。

块 256，`enforce_eager=False`，`num_kvcache_blocks=163`。日志 `same-session-prefix.log`。

| 臂 | can | 第二次 prefill 的 cached / scheduled | prefill min / p50 / p99 / max (ms) | 结束步 p50 (ms) |
|---|---:|---|---|---:|
| 前缀相同 | 2 | 512 / 256 | 11.45 / 12.68 / 21.19 / 21.35 | 27.85 |
| 前缀不同 | 0 | 0 / 768 | 14.59 / 16.73 / 19.73 / 19.85 | 29.83 |

七次 can 分别是全 2 和全 0。这一轮 prefill p50 低 4.05 ms，区间重叠，命中臂的 p99 更高。
同一次运行里 prefill 加结束步，中位数 40.04 对 45.75 ms，区间 38.01–49.57 对 40.33–59.28，重叠。
结束步当时没有拆开，所以「大约 28 ms 里有重算」是推断，不是单独计时。

拆开的那一轮在 `e76e923` 上跑，代码和 `c55de6f` 相同，只多了文档。日志 `same-session-split.log`。`max_tokens=2`，第二次请求的结束步里 `recapture_bridge_minimind` 调用一次，序列长度 770。

| 臂 | prefill min / p50 / max | 重算 min / p50 / max | 结束步去掉重算 min / p50 / max | 端到端 min / p50 / max |
|---|---|---|---|---|
| 前缀相同 | 12.48 / 16.15 / 19.39 | 14.72 / 15.46 / 16.79 | 10.73 / 12.70 / 17.37 | 38.04 / 45.84 / 49.59 |
| 前缀不同 | 14.48 / 15.02 / 18.55 | 14.48 / 14.80 / 16.30 | 10.40 / 11.22 / 16.55 | 40.69 / 42.06 / 50.88 |

重算 p50 是 15.46 对 14.80 ms，和之前 770 token 的 18.34 ms 同一量级。去掉重算之后，结束步剩下的 decode 是 12.70 对 11.22 ms。
纯 prefill 的 p50 这次是命中臂高 1.13 ms，上一轮是低 4.05 ms。两轮区间都重叠，符号相反。
含重算的端到端 p50 这次是 45.84 对 42.06 ms，命中臂高 3.78 ms，区间 38.04–49.59 对 40.69–50.88，重叠。
档是：命中了，端到端快慢没有分开。不写成更快，也不写成更慢。

块 64 和 32 是进程内把 `Sequence.block_size` 和 `kvcache_block_size` 一起改的，`enforce_eager=True`，跑完就还原。
`Config.__post_init__` 的 `% 256` 断言只在探针进程里绕开。
块 256 那次是 `enforce_eager=False`。三组的绝对毫秒不能横着比，eager 和图回放不是同一条路，块大小也不同。每组只看自己的命中臂和未命中臂，区间有没有分开。

块 64 先在块 256 那个进程里试过，只分配到 5 块，768 token 需要 12 块，`AssertionError`。那次作废。
新进程重跑：655 块，can 七次都是 11，cached / scheduled 是 704 / 64。prefill p50 14.10（11.95 / 19.50）对 16.38（14.36 / 18.74）。区间重叠。日志 `same-session-prefix-b64.log`。

块 32：278 块，can 七次都是 23，cached / scheduled 是 736 / 32。prefill p50 12.34（11.81 / 21.42）对 15.27（14.56 / 15.68）。区间重叠。
`can_allocate` 不扫最后一块。所以命中的 token 是 512、704、736，剩下的 256、64、32 仍要 prefill。块越小，命中块数从 2 到 11 到 23，但每组的 prefill 区间都没有分开。

## dynamo cache 抬升，本轮不改

`tpot3.log` 的 `== prefix` 有 `torch._dynamo hit config.recompile_limit (8)`，函数是 `rms_forward`（`layernorm.py:16`），原因是 `tensor 'x' rank mismatch. expected 2, actual 3`。
这组 cold/warm 毫秒数是在缓存打满、`rms_forward` 走 fallback 时测的。`can` 是 hash 表，和编译状态无关。
并发复测的 `/tmp/stage3-wrap/pareto-c55de6f.log` 里 `recompile_limit` 出现 0 次。那次 cap=8 在建模型前把 limit 抬到 64。

本机没装 `vllm` 包，`wrapper.py:47-65` 这轮没有重新打开。下面上游的 2048 / 8192 按给到的行号引用，不是本机复读。
本机 torch 2.11.0+cu130 的默认值量过：`cache_size_limit` 是 8，`accumulated_cache_size_limit` 是 256。

子模块 `model_runner.py:129-131` 在 `effective_capture_bs > 1` 且不是 eager 时，把 `cache_size_limit` 设成 `max(limit, 64)`，之后不恢复。捕获注释写的是：四个 bucket 各编一份 RMS，默认 8 会把 bs=1 挤掉，64 是当时测到能保住 bs=1 字节的大小。cap=1 不进这个分支。

永久抬到 64 和编译期临时抬的差别：图回放用的是捕获当时冻进图里的那份 specialization，捕获成功之后把 limit 改回去，不会改已经捕获的图。临时抬必须盖住 `warmup_model()` 和 `capture_cudagraph()`，不能只包住那两行赋值。恢复成 8 之后，eager 的 prefill 还会再编 `rms_forward`。前缀这段就是 cap=1、limit 停在 8 时撞上 rank 2 对 rank 3。所以恢复成 8 会把这种 fallback 带回来。这不是「永久抬没有实际差别」。

上游用 2048 / 8192，是因为一次编译要盖很多 shape。这里只为 1/2/4/8 四个 bucket 保住 bs=1 的字节，64 是测过的下限。没有测过 2048，不把上游的数抄成我们的需要。

建议，未改：在 `model_runner.py` 的 `__init__` 里，于第 129 行之前记下 `cache_size_limit`，在 `capture_cudagraph()` 返回之后写回去。不要在捕获前就写回去。恢复值不要直接用 8，除非重新量过 eager prefill 不再打出这条 rank mismatch。本轮不动 `third_party/nano-vllm`。

## 全量回归

2026-12-12，WSL，当前 HEAD `c55de6f`，子模块 `c19ec99`。`.venv/bin/python -m pytest -q --tb=line`。日志 `/tmp/stage3-wrap/pytest-c55de6f.log`，不进仓库。进度条是 336 passed / 10 failed / 20 skipped。pytest 没有再打一行总数，退出码没单独记。

10 个 FAILED：

- `tests/test_optim_bench.py` 的 `test_seed_determinism`、`test_prompts_complete`、`test_timer_envelope`
- `tests/test_parity_minimind.py::test_minimind_matches_vendor`
- `tests/test_smoke_gpu_e2e.py` 的 `test_sdturbo_pipeline_real_weights`、`test_sdturbo_pipeline_matches_legacy`、`test_smolvla_two_stage_e2e`
- `tests/test_smolvla_compile_parity.py::test_compiled_flow_step_drifts_within_recorded_bound`
- `tests/test_talker_backend_parity.py::test_runner_reproduces_the_pre_backend_frames` 的 `dense_seed42_steps12` 和 `dense_seed7_steps20`

更早一次全量，ThinkerStage 改前和改后，进度条都是 333 passed / 11 failed / 19 skipped，11 个名字逐条相同。这次少了 `tests/test_minimind_talker_parity.py::test_rewritten_audio_codes_match_vendor`。passed 和 skipped 也不是 333 / 19。不把这两次说成同一组。
Mac 上 `/Users/mcig/models/pytest-baseline.log` 是 8 个 FAILED，里面有 `test_thinker_graph_matches_eager`，这次的 10 个里没有它。不是同一组。本轮没有在 Mac 上重跑全量。

## 混批执行（2026-12-12，2b）

调度与执行已统一到一条 paged-varlen 路径：`schedule()` 的同一批可含 prefill chunk 与 decode，`ModelRunner.prepare_mixed` 先把本步所有 token 写入 paged KV（`slot_mapping`），attention 只用 `cu_seqlens_q/k` 分段计算，不再有 `prepare_prefill` / `prepare_decode` 二选一。

- **混批步走 eager**：现有 full CUDA Graph 只服务「纯 decode 且命中捕获桶」。纯 decode 仍走 `prepare_decode` + 图回放；只要批里有一个 prefill 行，整步走 eager。既有记录：图回放 decode 5–12 ms，eager 15–23 ms。本轮没有复测这两个数，也没有做 benchmark；混批步的 decode 会落回 eager 区间。piecewise graph（`FULL_AND_PIECEWISE`）是后续步骤，本轮不做。
- **flash 路径未验证**：`flash_attn_varlen_func` + `block_table` + `causal=True` 在 `q_len < kv_len` 时的因果对齐取决于 flash-attn 实现。WSL 未安装 flash_attn，实际跑的是 SDPA 回退；该回退的 offset mask 已在 CPU fp32 与「整条前缀因果后取行」对齐。真卡上必须补一条混批 vs 逐条参考的验证，列入真卡必验清单。
- SDPA 回退的 mask 按段构造：`arange(kv_len) <= (kv_len - q_len + arange(q_len))[:, None]`。torch 2.11 的 `is_causal=True` 是左上对齐，chunk 位于前缀中间时会丢掉已缓存前缀，不能用。
