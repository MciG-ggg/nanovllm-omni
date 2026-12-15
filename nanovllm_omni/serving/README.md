# Serving

HTTP 层只有一件事：`openai_adapter.py` 把 `POST /v1/chat/completions` 转成
`Omni.generate([prompt], sampling)`，执行由 `nanovllm_omni/engine/executor.py` 的
`PipelineExecutor` 单一 engine loop 承担。**`BatchGate` 已删除**（2026-12-15，`2c91246`）：
它原本自己的 drain 线程、硬编码 stage 名单与 `waiting=0` 都不在了，按旧名字找会一无所获。

## Gotchas

- **一条 loop，所有请求走同一个输入队列。** `PipelineExecutor._engine_loop()` 的后台线程
  独占 `PipelineRunner`：把 `_incoming` 一次取空 → `_admit` → `runner.step()` →
  `_deliver(finished)`。在线请求由调用方持有的 per-request `Future` 接收结果；
  HTTP adapter 与离线 `Omni.generate` / `AsyncOmni.generate` 走的是同一条 loop，
  没有第二个线程在 step 引擎。
- **HTTP 不做按时间攒批。** 请求到了就排在 `_incoming` 里，下一轮 loop 取走；要攒批靠
  调度器的准入等待，三个旋钮（`nanovllm_omni/engine/admission.py` 的
  `PrefillAdmissionPolicy`）：
  - `--ar-prefill-admission-min-batch`（默认 `0`）
  - `--ar-prefill-admission-max-wait-ms`（默认 `0.0`）
  - `--ar-prefill-admission-min-running`（默认 `0`）

  三个默认全 0 时准入等待**关闭**（`min_batch <= 1` 直接不推迟），低 QPS 下单请求不会被
  窗口拖慢。`min_batch > 1` 必须同时给 `max_wait_ms > 0`，否则在参数边界抛 `ValueError`
  （`config/registry.py` 的 `DeployStageConfig` 与 `PrefillAdmissionPolicy.from_extra`
  双查）。
- **`arrival_time` 取的是提交时刻，不是进调度器的时刻。** `_submit_batch` 在入队时记一次
  `time.monotonic()`，经 `StageRequest` 带到 `Sequence.arrival_time`；准入窗口按这个时间戳
  算「最老的等了多久」。
- **启动横幅会打 `engine_loop=single`**；看到它就说明没有第三方 drain 线程在跑。
- **Gradio 多标签页各自建引擎**（`app.py`）：4 GB 卡上一次只加载一个 tab 的模型，
  它们不共享 `PipelineExecutor`。
