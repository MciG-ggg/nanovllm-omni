# ADR 0029: 权重先留在 safetensors 映射里，第一次 forward 再进 Metal

- Status: Accepted
- Date: 2026-12-12
- 关联: ADR 0018（offload 第一步）

## 问题

ADR 0018 的第一步是别把整个权重复制进 RAM。`mlx_lm` / `mlx-vlm` 的
`load(..., lazy=False)` 会 `mx.eval(parameters)`，MLX 的 allocator 立刻拿住整份文件。
本仓库的 runner 还会再 eval 一次。

## 决定

加载放在 `nanovllm_omni/serving/weights.py`。`load_mlx_lm` / `load_mlx_vlm` 传
`lazy=True`，`load_mapped_weights` 只做 `mx.load`。`realize_once` 在第一次
`forward` 里把**传给它的那个模块**的参数拷进 Metal。VLM 文本步传
`language_model`，不传整个 `Model`（`Model.parameters()` 含视觉塔）。
标记写在模块的 `_params_realized` 上，不用 `id`。`engine/` 不动。fork 的 `load_model` 仍是
`param.data.copy_`，那条路径从 `engine/` 的 `ModelRunner` 进来，这次不改。

## 实测（2026-12-12）

MacBook Air / Apple M2 / 16 GB。mlx 0.32.4、mlx-lm 0.32.2、mlx-vlm 0.7.12、torch 2.11.0。
每个模式一个新进程。RSS 是 `ps -o rss= -p <pid>`。没有调 `sample()`，
所以数字里没有 `engine/sampling.py` 的 numpy 中转。

### thinker，`~/models/minimind-3o/mlx-thinker`，文件 121.91 MiB

eager 是 `mlx_lm.utils.load(lazy=False)` 再 `mx.eval`。lazy 是 `MlxStageRunner`。
输入 4 个 token。warmup 2，runs 5，decode 32 步。

| | 加载后 RSS | 加载后 active | 第一次 prefill | 第一次之后 RSS | decode tok/s |
|---|---:|---:|---:|---:|---:|
| eager | 573936 KiB | 127824392 | 17.1 ms | 578048 KiB | 319.54 |
| lazy runner | 447584 KiB | 8 | 35.2 ms | 579616 KiB | 355.51 |

加载后 RSS 少 123.4 MiB，约等于文件。第一次 prefill 把参数实现掉，之后 RSS 与
peak（133868220）和 eager 持平。这次 prefill 更慢，因为拷贝算进了第一次 forward。
decode 的 320 与 356 不分开归因：runner 多一个 bridge wrapper，5 次样本也不够把
热降频分开。不把这个差叫做优化。

逐位：`tests/test_weight_mmap.py` 里同一条 4 token prefill，lazy runner 与 eager
模型的 logits `max|diff| = 0`。

### SmolVLM，`~/models/smolvlm-500m-instruct`，文件 968.0 MiB

下面这张表是 `mlx_vlm.utils.load`，直接调 `language_model`，**不经过 runner**。
文本 4 token，不跑视觉塔。

| | 加载后 RSS | 加载后 active | 第一次 prefill | 第二次 prefill | 文本 prefill 后 RSS | 文本 prefill 后 active |
|---|---:|---:|---:|---:|---:|---:|
| eager | 1531696 KiB | 1016014216 | 139.5 ms | 21.7 ms | 1539232 KiB | 1016014232 |
| lazy | 538384 KiB | 1032 | 75.0 ms | 21.7 ms | 1349744 KiB | 819571864 |

加载后 RSS 少 969.6 MiB。这条路径的文本 forward 不读视觉塔，active 少约 187 MiB。
第二次 prefill 两边都是 21.7 ms。
32 步 decode 的 tok/s 不能用：eager 77.69，紧接着 lazy 70.93，再单独复跑 eager 掉到 59.91。
M2 Air 没有风扇，这是热降频，不是这次改动的吞吐差。
同一条文本 prefill 的 argmax 都是 49189，`logit[0] = -8.6875`。

`MlxVlmStageRunner.forward` 曾经 `realize_once(self._model)`。文本 4 token prefill 之后
`mx.get_active_memory()` 是 979.6 MiB，全量参数是 967.9 MiB。视觉塔被一起实现了。
那 187 MiB 不能当成 serving 路径的结论。

文本步改为 `realize_once(self._model.language_model)` 之后，同一条入口：

```bash
.venv/bin/python -m nanovllm_omni.bench.mlx_batch vlm-mem
```

`after_forward_active_mib 792.0`，`param_mib 967.9`。差 175.9 MiB，视觉塔留在映射里。
logits 与 `lazy=False` 再 `set_dtype(float16)` 的 `language_model` 逐位相同
（`tests/test_weight_mmap.py`）。

## 后果

- 没被 forward 读到的参数留在文件映射里。读到的参数在第一次 forward 拷进 Metal，之后常驻。
- 整网都会读到的模型，TTFT 变差，稳态 RSS 不降。VLM 文本步只读 `language_model`，视觉塔不占 allocator。
- torch / fork 那条 `copy_` 还在。这条的 RSS 未测。

## 边界

- 不做量化，不做 KV SSD。
- 不改 `engine/`。
