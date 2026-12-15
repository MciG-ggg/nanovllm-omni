# CUDA 轨 HTTP 攒批（2026-12-12）

> **2026-12-15 注**：这份记录测的窗口与 drain 线程由已删除的 `BatchGate` 实现。`2c91246` 起
> 控制面是单一 engine loop（`engine/executor.py` 的 `PipelineExecutor._engine_loop`），
> 准入窗口下沉到 `engine/admission.py` 的 `ar_prefill_admission_*`；日志里的 `step_idx` /
> `batch_size` / `concurrency_histogram` / `admit_wait_ms` 字段随 `BatchGate` 一起消失。
> 本节数字与结论是**当时（`16ea291`）的实测**，复现要 checkout 那个 commit；不要拿它描述现在。
>
> **现行可观测格式（2026-12-15，`f77456b`）**——上面那些样例不能再当现在的日志格式去解析。
> 现在的 HTTP 侧是**每完成一个请求打一行**
> （`nanovllm_omni/serving/openai_adapter.py` 的 `serve(..., log_requests=True)`；该参数默认
> 开启，`openai_adapter.main` 与 `tools/bench_http_batch.py` 两个调用点都用默认值，
> 目前没有关掉它的 CLI 开关）：
>
> - `request_latency_ms=<ms>`：该请求 `engine.generate` 的真实耗时；
> - `prompt_words=<n>`：**注意这是 `len(text.split())` 的空格分词数，不是 tokenizer 的
>   token 数**，别拿它算 tok/s（`8e5962d` 起字段名从 `prompt_tokens` 改成 `prompt_words`）；
> - `<stage>_ms=<ms>`：`custom_output["stage_ms"]` 里每个 stage 一项，名字动态（如 `thinker_ms`
>   / `talker_ms` / `code2wav_ms`），是各 stage 的真实耗时。
>
> 调度侧：`tools/bench_http_batch.py` 把观测点挂在 `AdmissionScheduler.schedule` 上——推迟准入
> 的等待者在 `finally` 里恢复之后才读 `len(inner.waiting)`，所以不会再把推迟步误报成
> `waiting=0`；输出行是 `sched batch_size=… waiting=… running=… prefill=… decode=…
> scheduled_tokens=…`。**不再有**假的 `waiting=0`，**不再有**把总耗时冒充 `ttft_ms` 的字段。
> bench 的 JSON 里「每 wave 的 token 数」是 `sched` 行的 `scheduled_tokens` 求和（`8e5962d`
> 修正；此前错用 `sum(batch_size)`，那其实是「序列×步」，不是 token）。旧数字是 `16ea291`
> 时旧口径的实测，不能与新口径直接比。

HTTP 线程不再调用 engine。请求进队列，一个 drain 线程在窗口内把它们收成一批，调一次 `engine.generate`。

默认窗口 8 ms，一批最多 8 条。8 ms 大约是一个 thinker decode 步的量级，已经在 socket 上的第二条请求能进同一批；空闲时一条请求最多多等 8 ms。8 也是 CUDA graph 的 bucket。满 8 条不等窗口结束。

这次测的是整条音频 pipeline，不是 thinker 单 stage。thinker 确实按 n 攒成一批。端到端吞吐没有随 n 上升：talker 仍是 `max_num_seqs=1`，四条请求的 talker 时间大约是一条的三倍。

## 测量条件

| 项 | 值 |
|---|---|
| 机器 | WSL2，Linux 6.18.58.1-microsoft-standard-WSL2，NVIDIA GeForce RTX 3050 4GB Laptop GPU。时钟 Fri Dec 11 19:56:47 PST 2026 |
| 代码 | `16ea291`（`feat/cuda-track`）。相对 `0c3adba` 只多一笔子模块指针 `third_party/nano-vllm` → `07e0816`，是 A 留下的。工作区另有 A 未提交的 `stage.py` 注释和 `tools/bench_cuda_scheduler.py`。本次 HTTP 改动也未提交 |
| 运行时 | Python 3.13.15，`.venv/bin/python`，torch 2.11.0+cu130，`flash_attn=False`（SDPA fallback） |
| 模型 | `~/models/minimind-3o`，mimi `kyutai/mimi`（本地缓存），fp16 |
| 图 | bench 传 `extra["thinker_max_capture_bs"]=8`，建模型前把 dynamo cache 提到至少 64。捕获哪些 bucket 没有在这次日志里单独打印 |
| 调度 | bench 写一份临时 yaml 到 `/tmp/minimind-omni-http-bench.yaml`。thinker `max_num_seqs=8`、`max_num_batched_tokens=512`、`gpu_memory_utilization=0.6`。talker `max_num_seqs=1`。code2wav `max_num_seqs=1`。仓库里的 `deploy/minimind_omni.yaml` 没有改，仍是 thinker `max_num_seqs=1` |
| 采样 | thinker temperature=1e-5，top_p=1.0，repetition_penalty=1.05，max_tokens=16。talker 用 yaml 里的 temperature=0.2、watchdog_limit=192 |
| 输入 | 一条 prompt，「你好，请用一句话介绍你自己。」prefill 是 27 token。n 份同时 POST |
| 攒批 | `batch_window_ms=8`，`max_batch=8` |
| runs / warmup | 7 / 1。每个 n 先丢 1 次。四个 n 在同一个进程里按 1、2、4、8 的顺序跑 |
| 端到端 | 客户端从发请求到收到完整 JSON。p50 是 `statistics.median`，p99 是 `(n-1)*0.99` 线性插值。wall 是这一波从第一条线程起跑到最后一条返回 |
| tok/s | n × 16 / wall p50 秒。16 是 thinker 的 `max_tokens`。talker 的 code 数没有计 |
| 日志里的 ttft_ms | `generate` 整段耗时。这个 server 不流式，第一字节就是完整响应。它不是 thinker 第一个 token 的时间 |
| admit_wait_ms | 第一条请求入队到 `generate` 开始 |
| stage_ms | `custom_output["stage_ms"]` 的批内平均。一个 stage 的 residency 是从它接到请求到它交出去，不是单次 forward |
| running | 这次 `generate` 的条数。`generate` 返回前读不到 scheduler 的 running 队列。scheduler 自己的 waiting / running 在 `sched` 行 |

**2026-12-12 2e 之后的口径变化**：HTTP 日志改成每完成请求一行。`batch_size` 是这一 step **完成**的请求数，不再是该步的批大小；批组成看 `sched` 行。`running` 是该请求完成后仍在飞的数量。收尾行从 `batch_size_histogram` 改为 `concurrency_histogram`，统计的是完成时的并发度。上面这张表和下面的阶段 5 数字都是旧口径（`batch_size` = 一次 `generate` 的条数），不能和新日志直接对比。

命令：

```bash
cd ~/Projects/nanovllm-omni
HF_HUB_OFFLINE=1 .venv/bin/python -u tools/bench_http_batch.py \
  --levels 1,2,4,8 --runs 7 --warmup 1 \
  --log docs/perf/cuda-http-batching-2026-12-12.txt
```

客户端 stdout 在 `/tmp/http-batch-client.txt`。服务端 stdout 在 `docs/perf/cuda-http-batching-2026-12-12.txt`。txt 被 `docs/perf/**` 的 gitignore 忽略。

## batch_size

计分的 7 次加上每个 n 丢掉的 1 次 warmup，一共 32 次 `generate`：

| batch_size | 次数 |
|---|---:|
| 1 | 8 |
| 2 | 8 |
| 4 | 8 |
| 8 | 8 |

收尾行：`batch_size_histogram {"1": 8, "2": 8, "4": 8, "8": 8}`。

一行日志：

```text
step_idx=2 batch_size=1 waiting=0 running=1 ttft_ms=293.262 admit_wait_ms=8.084 thinker_ms=80.288 talker_ms=198.111 code2wav_ms=14.472
```

thinker 的 scheduler 行和 HTTP 批一致。n=8 的 prefill 一次带走 8 条、216 token，随后 15 个 decode 步每步仍是 8 条：

```text
sched batch_size=8 waiting=0 running=8 prefill=1 scheduled_tokens=216
sched batch_size=8 waiting=0 running=8 prefill=0 scheduled_tokens=8
```

## 端到端

| n | wall p50 (ms) | wall min / max | 端到端 p50 (ms) | 端到端 p99 | 端到端 min / max | tok/s | 失败 |
|---|---:|---|---:|---:|---|---:|---:|
| 1 | 315.91 | 299.03 / 373.23 | 315.22 | 372.66 | 298.59 / 372.79 | 50.65 | 0 |
| 2 | 636.66 | 580.14 / 736.39 | 635.22 | 735.37 | 579.19 / 735.47 | 50.26 | 0 |
| 4 | 1148.95 | 1085.55 / 1197.48 | 1145.12 | 1196.22 | 1083.28 / 1196.34 | 55.70 | 0 |
| 8 | 2391.69 | 2257.89 / 2527.05 | 2386.03 | 2523.88 | 2252.60 / 2524.16 | 53.52 | 0 |

端到端 p99 的样本是 7、14、28、56。同一波里 n 个请求几乎同时返回，所以 p99 接近最慢的那一波，不是大样本尾部。

## 时间拆开

计分的 7 次，批内平均后再取 median。

| n | admit p50 (ms) | thinker p50 (ms) | talker p50 (ms) | code2wav p50 (ms) | generate p50 (ms) |
|---|---:|---:|---:|---:|---:|
| 1 | 8.18 | 80.97 | 203.87 | 16.54 | 303.29 |
| 2 | 8.18 | 112.51 | 355.89 | 20.17 | 623.13 |
| 4 | 8.17 | 172.85 | 571.16 | 16.99 | 1131.45 |
| 8 | 1.61 | 329.21 | 1139.52 | 17.98 | 2376.91 |

n=1 的三个 stage 加起来是 301.38 ms，generate 是 303.29 ms。差 1.91 ms。

n=1/2/4 的 admit 是 8.1–8.3 ms，就是 8 ms 窗口。n=8 的 admit 是 1.61 ms，因为第 8 条到达时 `max_batch` 已满，不等窗口。

talker p50 从 n=1 的 203.87 ms 到 n=8 的 1139.52 ms，是 5.59 倍，不是 8 倍。code2wav 停在 16–20 ms。thinker 从 80.97 ms 到 329.21 ms，是 4.07 倍。

## 对照 scheduler 层

A 的数字在 `docs/perf/cuda-multibatch-graph-2026-12-12.md`。那次是 thinker 单 stage、`ThinkerDecodeSession`、cap=8、同样的 prompt 和 `max_tokens=16`。

| n | A thinker tok/s | A thinker wall p50 (ms) | 本次 thinker p50 (ms) | 本次整段 tok/s |
|---|---:|---:|---:|---:|
| 1 | 187.88 | 85.16 | 80.97 | 50.65 |
| 2 | 253.37 | 126.30 | 112.51 | 50.26 |
| 4 | 361.01 | 177.28 | 172.85 | 55.70 |
| 8 | 403.70 | 317.07 | 329.21 | 53.52 |

n=1 的 thinker 比 A 低 4.19 ms，n=8 高 12.14 ms。两次不是同一个进程，不把这个差收成一个系数。

整段 tok/s 是 A 的 27%、20%、15%、13%（n=1 到 n=8）。n=1 的 generate 303.29 ms 里，thinker 占 80.97 ms，talker 占 203.87 ms，code2wav 占 16.54 ms，admit 占 8.18 ms。差不在 HTTP 解析，在 talker 不攒批。

## 测到了什么，没测到什么

测到了：这条 prompt、这套采样、n=1/2/4/8 同时 POST、窗口 8 ms 时，HTTP 批和 thinker scheduler 批都是 n。整段 wall、端到端、stage residency、admit 都有 7 次。

未验证：

- 间隔到达只跑了一次（15 ms × 4），没有 7 次重复
- talker 或 code2wav 的 `max_num_seqs` 大于 1
- 流式响应下的首 token 时间
- 默认 deploy（thinker `max_num_seqs=1`）上的 HTTP 行为
- 这次 cap=8 的图有没有真的捕获 2/4/8。日志没有打印捕获列表
- 显存。这次没有记 `max_memory_allocated`

这些不写 0。

## 间隔到达

主表是同时 POST。另一次在同一个进程里，先跑完一条 warmup，再隔 15 ms 发 4 条。窗口是 8 ms。

| step | batch_size | admit_wait_ms | generate ttft_ms | thinker_ms | talker_ms | code2wav_ms |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 8.297 | 346.295 | 90.105 | 232.411 | 23.005 |
| 3 | 3 | 349.282 | 1030.900 | 175.138 | 547.787 | 23.802 |

thinker scheduler 对 step 3 的 prefill 是 `batch_size=3 scheduled_tokens=81`，后面 15 个 decode 步都是 3。四条里的后三条进了同一批。

第一条自己成批。它入队时队列里还没有第二条，窗口 8 ms 后就开跑了。后三条是在它的 `generate` 还没返回时到的。drain 空闲后把这三条收成一批，不等下一次窗口把它们拆开。`admit_wait_ms=349.282` 是这三条里最早那条的等待，含它在前一批里排队的时间，不是窗口本身。

这是一次，不是 7 次。原始行在 `/tmp/http-stagger-server.txt`。
