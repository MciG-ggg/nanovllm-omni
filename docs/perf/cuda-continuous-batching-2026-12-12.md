# CUDA 轨 Continuous Batching：ADR 0026 实测二复现与并发曲线（2026-12-12）

回答两件事：ADR 0026「实测二」的四个数在当前 `feat/cuda-track` 上还在不在同一量级；thinker 单 stage 的吞吐和 TTFT 怎么随并发变化。

结论：join 仍然比单跑 B 慢。这次 join B / serial B 的 p50 比是 **3.45**（ADR 点估计 249.94 / 76.79 = 3.25，文中记约 3.3×）。四个绝对值都不等于 ADR 的点估计；除 serial B 外，p50 落在 ADR 自己写的多轮区间里。serial B 的 p50 比 ADR 记录的最低 p50 低 1.9 ms。

并发不是单调加速。n=2 的 aggregate tok/s 低于 n=1；n=4、n=8 再升上来。这和 `max_capture_bs=1` 下 bs≥2 走 eager 的既有结论一致，但本文没有再用 profiler 把每一步标成 eager。

ADR 原文没有改。

## 测量条件

| 项 | 值 |
|---|---|
| 机器 | WSL2，Linux 6.18.58.1-microsoft-standard-WSL2，NVIDIA GeForce RTX 3050 4GB Laptop GPU |
| 机器时钟 | 2026-12-11 18:39 PST（Asia/Shanghai 2026-12-12 10:39） |
| 代码 | `53bc30b`（`feat/cuda-track`）。ADR 记的是 `c444d06`。本分支比 brief 里的 `2e40ec0` 多两笔 sampling 提交：`a02e4fc`、`53bc30b` |
| 运行时 | Python 3.13.15，`.venv/bin/python`，torch 2.11.0+cu130，`flash_attn` 未装（`nanovllm.layers.attention._HAS_FLASH_ATTN=False`，走 SDPA fallback） |
| 模型 | `~/models/minimind-3o`，thinker 权重目录 `/tmp/minimind-thinker-only-e26726785ed1`，fp16（`torch.float16`） |
| 图捕获 | `max_capture_bs=1`，`enforce_eager=False`。bs=1 有 CUDA Graph，bs≥2 没有图 |
| 调度 | `max_num_seqs=8`，`max_num_batched_tokens=512`，`gpu_memory_utilization=0.6`。加载后 `max_model_len=4096`，KV 是 163 × 256 |
| 入口 | `ThinkerDecodeSession(runner, backend="torch")`。没有传 tokenizer eos；`config.eos=-1`，每条都跑满 `max_tokens=16` |
| 输入 | 走 thinker 生产路径的 chat template（`_format_prompt`，`open_thinking=False`）。A = 「你好，请用一句话介绍你自己。」27 token；B = 「用一句话介绍北京。」23 token |
| 采样 | temperature=1e-5，repetition_penalty=1.05，top_p=1.0，max_tokens=16 |
| runs / warmup | 7 / 1。每个 shape（含每个并发档）先丢 1 次 |
| 计时 | `time.perf_counter()`。每次开表前 `torch.cuda.synchronize()`。serial / join 的钟包住 session 构造。并发的钟从 `add()` 之前开始，session 已经构造好 |
| tok/s | 本次生成 token 数 / wall 秒。wall 包括 `step()` 返回前的 bridge recapture，没有单独扣掉 |
| TTFT | 从提交（`add()` 之前）到该请求第一个生成 token 已经在 `step()` 返回后可见。p50 是 `statistics.median`。p99 是排序后按 `(n-1)*0.99` 线性插值 |
| 显存 | 进程结束时 `max_memory_allocated` 717.9 MiB，`max_memory_reserved` 746.0 MiB，当时仍 allocated 713.5 MiB。ADR 写的 peak 是 715.4 MiB，口径未说明，这里不把两个数当成同一个量 |

命令（脚本默认值就是上表，没有额外改配置）：

```bash
cd ~/Projects/nanovllm-omni
HF_HUB_OFFLINE=1 .venv/bin/python -u tools/bench_cuda_scheduler.py
```

本次 stdout/stderr 写入 `docs/perf/cuda-continuous-batching-2026-12-12.txt`。进程退出前打完数字；退出时 PyTorch 打了一行 `destroy_process_group() was not called`，不计入上面的数。

## ADR 0026 实测二

场景不变：A 先跑 3 步，再 `add()` B。join B 从 B 到达算到 B 完成。serial 是 A、B 各自单独跑完。

| 指标 | 本次 p50 (ms) | 本次 min / max | ADR p50 | ADR min / max | ADR 多轮 p50 区间 |
|---|---:|---|---:|---|---|
| serial A | 84.33 | 69.47 / 98.75 | 77.14 | 74.83 / 81.16 | 77.14–86.35 |
| serial B | 74.91 | 71.68 / 82.40 | 76.79 | 69.39 / 79.24 | 76.79–93.06 |
| join B（从到达算） | 258.16 | 233.17 / 299.16 | 249.94 | 226.25 / 261.34 | 249.94–325.81 |
| join 整段 wall | 274.94 | 251.08 / 315.90 | 266.92 | 246.11 / 285.05 | 266.92–350.92 |

七次计时（ms，含被丢掉的 warmup 之后）：

- serial A：91.65 85.69 81.79 84.33 98.75 79.38 69.47
- serial B：74.55 71.68 82.40 73.14 76.12 77.46 74.91
- join B：299.16 233.48 258.16 258.74 233.17 234.37 280.95
- join wall：315.90 251.25 274.94 277.46 251.08 253.75 304.59

相对 ADR 点估计：serial A +9.3%，serial B −2.4%，join B +3.3%，join wall +3.0%。serial A / join B / join wall 的 p50 在 ADR 多轮区间内。serial B 的 p50 74.91 低于 ADR 多轮下沿 76.79，仍落在 ADR 首轮单次 min/max（69.39 / 79.24）里面。生成长度两边都是 16。

不把这次的差归因到那两笔 sampling 提交。没有在 `c444d06` 上重跑，所以这一句是未验证。

## 并发曲线

n 份同一条 prompt A，同时 `add()`，再一次排空。aggregate tok/s 是 n × 16 / wall。「每请求 tok/s」是 aggregate p50 / n，是算式，不是第二次测量。

| n | wall p50 (ms) | wall min / max | tok/s p50 | tok/s min / max | 派生每请求 tok/s | TTFT p50 | TTFT p99 | TTFT min / max | TTFT 样本 |
|---|---:|---|---:|---|---:|---:|---:|---|---:|
| 1 | 90.07 | 76.38 / 97.84 | 177.65 | 163.54 / 209.48 | 177.65 | 12.76 | 22.51 | 11.05 / 22.83 | 7 |
| 2 | 271.11 | 254.13 / 306.00 | 118.03 | 104.57 / 125.92 | 59.02 | 13.18 | 25.73 | 11.91 / 25.73 | 14 |
| 4 | 319.90 | 306.07 / 359.20 | 200.06 | 178.17 / 209.10 | 50.02 | 14.24 | 16.05 | 12.91 / 16.05 | 28 |
| 8 | 429.99 | 399.60 / 465.97 | 297.68 | 274.69 / 320.32 | 37.21 | 24.95 | 37.69 | 17.89 / 37.69 | 56 |

读法：

- n=1 的 wall p50 90.07 ms，serial A 是 84.33 ms。同一个形状的两段计时，区间重叠（serial A 69.47–98.75，n=1 76.38–97.84）。
- n=2 的 wall 271 ms，高于按 n=1 p50 推的两次串行 180.1 ms。aggregate tok/s 从 177.65 掉到 118.03。四个档里只有 n=2 的 aggregate tok/s 低于 n=1。
- n=8 的 wall 430 ms，低于按 n=1 p50 推的八次串行 720.6 ms。aggregate tok/s 297.68，高于 n=1 的 177.65。串行对照是算式，没有另跑一条八请求串行。
- 同一轮里 n 个请求的 TTFT 相同。A 是 27 token，8 × 27 = 216，小于 `max_num_batched_tokens=512`，一次 prefill 同时交出第一个 token。原始输出里同一个 TTFT 重复了 n 次。
- p99 因此接近最慢的那一轮，不是大样本尾部。n=1 只有 7 个不同的 TTFT。

## 测到了什么，没测到什么

测到了：thinker 单 stage、这两条 chat prompt、greedy、`max_capture_bs=1` 下的 serial / join，以及 n=1、2、4、8 同时提交的 wall、aggregate tok/s、TTFT。

未验证：

- talker / code2wav 的批
- `thinker_max_capture_bs>1` 时的 join
- 随机采样的逐 token 一致
- bridge recapture 单独占 wall 的比例
- 八条请求真正串行跑完的 wall
- 这次差值有多少来自 `53bc30b` 相对 `c444d06` 的代码差

这些不写 0。

## 原始输出

- 脚本：`tools/bench_cuda_scheduler.py`
- 本文：`docs/perf/cuda-continuous-batching-2026-12-12.md`
- 原始 stdout：`docs/perf/cuda-continuous-batching-2026-12-12.txt`（`.gitignore` 的 `docs/perf/**` 忽略 txt，md 仍被 `!docs/perf/**/*.md` 收回来）
