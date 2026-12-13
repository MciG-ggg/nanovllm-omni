# ADR 0028: 第三轨——昇腾 NPU

- Status: Accepted
- Date: 2026-11-11
- 关联: ADR 0013（backend 接缝）、0014（双轨目标）、0015（MLX 要 varlen）、
  0023（MLX 轨顺序）、0026（增量 step）、0027（MLX attention 三臂实测）

## 问题

ADR 0014 把轨道数定在两条：3050（CUDA）与 Mac（MLX）。两条都不覆盖昇腾 NPU。
现在要在租用的 910B 上再跑一条轨。教学点不是「又支持一个后端」，而是
**backend 接缝在 torch 方言内的第三个使用者**：调度层框架无关，模型执行层
每换一个加速器都要重换一部分。

要回答三个问题：

1. NPU 轨是第三条长期轨，还是接缝的一次性验证？——决定范围与文档承诺。
2. `torch_npu` 是 torch 的设备扩展，fork 的 CUDA 假设有多深？
3. 没有真卡时，代码与结论的边界在哪？

## 关键事实

| 事实 | 证据 |
|---|---|
| backend 接缝已在，画在「一步执行」 | ADR 0013；`nanovllm_omni/backend/base.py:56-193` |
| NPU 属于 torch 方言，不是另一套框架 | `torch_npu` 在 `torch` 上提供 `torch.npu` 设备；与 MLX 的处境不同 |
| fork 的 device 硬编码只有三处 | `third_party/nano-vllm/nanovllm/engine/model_runner.py:109-113`（`nccl`、`torch.cuda.set_device`、`set_default_device("cuda")`） |
| attention 模块顶层 `import triton`，KV 写入无回退 | `third_party/nano-vllm/nanovllm/layers/attention.py:3-4, 196-198`；SDPA 只回退了计算 |
| 构造后遍历模块并改写属性是 fork 既有做法 | `third_party/nano-vllm/nanovllm/engine/model_runner.py:86-90` |
| 上游 vllm-omni 用 platform 层按硬件选择类 | `vllm_omni/platforms/__init__.py:65-78, 132-168`；`vllm_omni/engine/stage_init_utils.py:371-389` |
| 上游 NPU 复用厂商栈，只换 worker / model runner | `vllm_omni/platforms/npu/worker/npu_ar_worker.py:16-25` |
| 上游 NPU 用 unpadded / contiguous KV | `vllm_omni/platforms/npu/platform.py:49-58`；`tests/platforms/npu/test_contiguous_kv_cache.py:86-89` |
| bench 的设备信息只有 CUDA 分支 | `nanovllm_omni/bench/env.py:28-50`；`nanovllm_omni/bench/runner.py:97-137` |
| 现有测试用 mock 锁注册表与懒加载 | `tests/test_backend_wiring.py:51-86` |

## 决定

第三轨**是长期轨**，但只承诺 MiniMind thinker 一个族。其余三族是第三方库
（`transformers` / `diffusers` / `lerobot`）的路径，移植不归本项目。

1. **基线硬件**：910B。910C 只记录「顺带能跑」，不进基线。CANN 与 `torch_npu`
   版本在 runbook 里钉死，首次实验后回填。
2. **backend 命名与选择**：`ascend`。`torch.npu.is_available()` 为真时自动选它；
   其他环境默认仍是 `torch`，3050 / Mac 的行为不变。
3. **代码归属**：fork 的 `ModelRunner` 做最小 device 参数化（`nccl`→`hccl`、
   device 跟随、显式 `num_blocks`）；attention 通过 `model_class` 注入
   `attention_cls`，新类放 `nanovllm_omni/backend/ascend_attention.py`。
   不做构造后替换，不在 fork 里写 `if is_npu`。
4. **KV 布局**：NPU 用连续 KV，kernel 不读 block table；调度器的 block manager
   照常跑（教学骨架不变）。先例是上游的 `apply_contiguous_kv_patch`。
5. **计算算子**：`torch_npu.npu_fusion_attention` 默认，varlen 用
   `actual_seq_lengths`；SDPA 作回退。精度 bf16。不做显存自动估算：
   `num_blocks` 由 backend 按 `max_model_len × max_num_seqs` 推导。
   **2026-12-13 现状**：已落地——`nanovllm_omni/backend/torch_backend.py:62-63` 仅在
   `device == "npu"` 时写入 `config.num_blocks`，CUDA 仍走 fork 的自动 sizing（有测试钉住
   `num_blocks is None`）。仍不做显存自动估算。
6. **里程碑**：(1) bs=1 prefill+decode 跑通，出 TTFT / 吞吐 / 显存；
   (2) varlen + continuous batching。graph **当期**不进计划——但见「真卡进展（2026-12-13）」：
   平台**有** ACL Graph API 且可行性已验证，未接入是我们没做，不是平台限制。
7. **测试**：`pytest.importorskip` 守门 + 注册表 / 懒加载锁；不写假
   `torch_npu` stub——假契约比不测更糟。
8. **profiling**：按 ADR 0001 加 NPU 变体（`torch.npu.Event` /
   `synchronize` / `max_memory_allocated`、`npu-smi info`）。该变体已写入
   ADR 0001。
9. **结果文档**：`docs/perf/minimind-thinker-ascend-<date>.md`；原始 CSV 与
   trace 按 ADR 0001 的口径留在本地。

## 后果

- 三条轨共享同一份调度器与 paged KV 教学骨架；NPU 的差异被压到 backend 与
  attention 两层。这正是 ADR 0013 接缝的第三个真实使用者。
- fork 需要一次 device 参数化，3050 基线必须复测逐位不变（WSL）。
- `bench/env.py` 目前把非 CUDA 主机判成 `"cpu"`；`bench_minimind.py` 见到
  `"cpu"` 会短路写零行（`nanovllm_omni/bench/bench_minimind.py:144-152`）。
  第三轨出数前必须补 NPU 的设备信息 / 计时 / 显存三条路径；在此之前
  用 `python -m nanovllm_omni.bench time` 的 thinker 路径，不要走
  `bench_minimind` 入口。
- `pyproject.toml` 现有 `cuda` / `mlx` 两个 extra，没有 `npu`。首次实验按
  runbook 手动安装 `torch_npu`；是否新增 `npu` extra 等首次实验后再定。
- 文档承诺多一条轨；没有真卡时不得写任何性能数字。

## 边界

- **不做 CUDA parity**：跨厂商浮点归约顺序不同；MLX 轨已把判据从逐位改成
  token 级三档（ADR 0021 / 0027），NPU 轨连 token 级一致都不承诺。
- **没有真卡不出数字**：代码可以先写、本地测试可以绿，但 TTFT / 吞吐 / 显存
  必须来自 910B 实测。
- **只承诺 MiniMind thinker**；talker、code2wav、SmolVLM、SD-Turbo、SmolVLA
  不在范围。
- **graph 当期不做，但不是平台限制**：NPU 侧有 ACL Graph（`torch.npu.graph` / `NPUGraph` /
  `make_graphed_callables` / `graph_pool_handle`，API 与 CUDA 对应物一致，另有
  `graph_task_update_*`）。`capabilities.graph` 仍是 `False` 是因为**我们没实现**，
  不能写成「CUDA Graph 是 CUDA 专有」。可行性与未验证项见
  [`docs/perf/ascend-smolvlm-2026-12-13.md`](../perf/ascend-smolvlm-2026-12-13.md) 第 4 节。
- **不跨机相减**（ADR 0014）：3050 与 910B 的数字只并列；精度也不同
  （fp16 vs bf16），结果文档要写明。

## 实现差距（2026-12-12 复核）

ADR 0028 的两段式里程碑，代码只落了第一段（bs=1）。

- **`capabilities.varlen` 原先声明 `True` 是假契约**：旧实现的多序列 prefill/decode 都直接 `NotImplementedError`。2026-12-12 先改成 `varlen=False`；同日里程碑 2 代码落地（多序列 prefill/decode、预分配 per-sequence cache、CPU SDPA 对照测试 `tests/test_ascend_multiseq.py` 8 passed），但真卡未验证，`varlen` 仍保持 `False`。
- **前缀缓存不支持，CUDA 轨支持，能力不对等**：`ascend_attention.py:41-43` 对 `block_tables` 直接 `NotImplementedError("prefix cache / chunked prefill is not wired on Ascend yet")`。CUDA 轨 2026-12-12 实测同 session 内 `can_allocate=2`、cached 512/768 token（`docs/perf/cuda-pareto-2026-12-12.md`）。Ascend 这条路上这条能力是 0，不能把 CUDA 的前缀缓存结论搬过来。
- **paged KV 双份显存**：`model_runner.py:234-244` 仍按 `num_blocks` 分配 paged KV，`AscendAttention:36` 完全不用，自己维护连续缓存。ADR 原文已列为「未验证」；上卡确认可接受或改为跳过。
- **`import triton` 不是当前 Ascend 路径的硬阻塞**：2026-12-12 在 Mac 上用 `sys.modules['triton']=None` 模拟缺失，`nanovllm_omni.backend`、`engine.stage_runner`、`models.minimind_omni.stage`、`backend.ascend_attention`、`bench.env` 全部 import 成功；断点只在 `nanovllm.layers.attention` 和 `nanovllm.models.qwen3`。当前 Ascend 注入 `attention_cls=AscendAttention`，不走 fork attention，也不 import qwen3。风险是条件性的：将来若有代码 import qwen3 或退回 fork Attention，才会炸。
- **里程碑 2 已落地（CPU 验证）**：`ascend_attention.py` 的多序列 prefill 按 `cu_seqlens_q/k` 差分填 `actual_seq_qlen/kvlen`；多序列 decode 按 `context_lens` 分段，连续 KV 改为预分配 per-sequence cache（LRU，上限 `max_num_seqs`）；packed K/V 复用一个预分配 buffer；单序列/多序列、因果性、buffer 复用、`block_size in (1, 4)` 的 keying 一致性、单序列回归都在 `tests/test_ascend_multiseq.py` 用 SDPA 对照通过。真卡行为（`npu_fusion_attention` 的 varlen/GQA/sparse_mode）仍未验证；prefix cache 仍不支持；paged KV 双份显存仍待处理；stage 层多序列打通未在真机跑过。
- **里程碑 2 已知性能阻塞（真机实验前必须修）**：`_decode` 里 `key = int(block_tables[row, 0].item())` 是每个 decode 步、每层、每行一次 device→host 同步。默认 8 层 × 8 序列 = 每步 64 次同步，在 NPU 上会把 TPOT 打穿。正确性不受影响。修法：在 `prepare_decode` 时由 host 侧算出 slot key，通过 `Context` 传入 attention，不再读设备张量。
- **`configure()` 是进程级全局**：所有 Ascend attention 层共享一份 `(max_num_seqs, max_model_len, block_size)`。同一进程第二次用不同值调 `configure()` 会抛 `RuntimeError`，测试须先 `reset_configuration()`。当前只有一个 thinker；阶段 3 之后若 talker 也走 Ascend，需要按 runner 或按 stage 隔离，不能再共用全局。
- **`sparse_mode=3` 的前置条件**：TND fused attention 用 `sparse_mode=3` 只在每段 `q_len == kv_len`（完整 prefill）时成立。里程碑 3 若接 chunked prefill（`q_len != kv_len`），这条不再正确，必须换 mask/参数并重新验证。

## 真卡进展（2026-12-13）

第一次在 910B2 上跑通一个完整模型族，并把上一节的多条「未验证」变成结论。

- **SmolVLM 在昇腾上跑通，且数值 parity 通过**：P2 fp32/fp32、P2 bf16/bf16、P1 greedy
  （stage bf16 vs 参考 **fp32**，含图 case）各 1 passed；`tests/test_layernorm_inplace.py`
  12 passed。判据口径：参考精度必须高于被测，stage=bf16/ref=bf16 失败是参考不足，不是实现问题。
- **挖出三个真 bug**（详见 perf 文档第 5 节）：GQA 没扩头、SmolVLM 首层残差走成 `norm(2x)`、
  fork `RMSNorm` 在 fp32 下就地毁输入。修复后 CUDA fp16 P2 4.079834 → 0.027022、
  fp32 0.000015，逐字节图闸门仍绿。
- **ACL Graph 可行性已验证、未实施**：API 齐全、IFA v2 的 decode 可用且原生支持 GQA、
  v2 prefill 不可用（走 v1/eager）、`NPUGraph.update` 可连用 32 次、tensor `index_copy_` 是
  graph-safe 的（host `copy_` 会被烘死）。工作量按 2.5–4.5 人日**推算**，收益**未实测**。
- **范围声明不变**：本节「边界」里那条「只承诺 MiniMind thinker」（「边界」小节）**仍然有效**。
  今天做到的是 **SmolVLM 跑通 + parity**；**talker / code2wav / smolvla / sd_turbo 仍未跑通**。
  ADR 0006 的 smolvla 数字不需要因本次修复重测——smolvla 不走 fork 的 `RMSNorm`。
- `capabilities.varlen` 仍为 `False`：多序列 parity 在真卡上仍未验（只验了单序列）。

## 未验证

每条前面标类别：已部分落地 / 已确认未修 / 已确认（非阻塞当前路径）/ 未验证。

- **已落地（CPU 验证）**：`npu_fusion_attention` 的 varlen 参数已按 `cu_seqlens_q/k` 差分填，多序列 prefill/decode 的 SDPA 对照见 `tests/test_ascend_multiseq.py`（8 passed）。
  **2026-12-13 真卡更新**：上面三个「未验证」现在有答案了，而且两条是错的——
  ① `sparse_mode` **不能**表达 causal（0–4 五档输出全等于全注意力），必须传显式下三角
  `atten_mask` + `sparse_mode=0`；② GQA **不能**靠算子自己扩头，v1 只吃 query head 数，
  必须显式 `_repeat_kv`；③ decode 单 query 与 TND prefill 的数值已在 SmolVLM 上对齐
  （P2 fp32/bf16、P1 greedy 各 1 passed）。详见
  [`docs/perf/ascend-smolvlm-2026-12-13.md`](../perf/ascend-smolvlm-2026-12-13.md)。
- **已确认未修**：fork 的 `allocate_paged_kv_cache` 仍会给 `AscendAttention` 赋 paged 张量；本类忽略并自建连续缓存，但显存被占了一份，上卡确认可接受或改为跳过。
- **未验证**：CANN / `torch_npu` 的具体可用版本与镜像。
- **未验证**：`torch.npu.Event` / `synchronize` / `max_memory_allocated` 是否与 CUDA API 一一对应。
- **未验证**：连续 KV 相对 paged 在 NPU 上的实测差异：上游只给了「padded page 回退」的方向，没有我们的尺寸。
- **已确认（非阻塞当前路径）**：`import triton` 不是当前 Ascend 路径的阻塞。2026-12-12 在 Mac 上用 `sys.modules['triton']=None` 模拟缺失实测，`nanovllm_omni.backend` / `engine.stage_runner` / `models.minimind_omni.stage` / `backend.ascend_attention` / `bench.env` 全部 import 成功；断点只在 `nanovllm.layers.attention` 与 `nanovllm.models.qwen3`，当前接线两条都不走。
- **已确认（2026-12-13）**：triton-ascend **当前没有可用搭配**——PyPI 只到 3.2.0 且无 cp312；
  华为镜像的 cp312 `3.6.0(.post2)` 缺 `triton_key`，而 `torch_npu` 的 inductor 硬 import 它。
  所以 NPU 默认禁 dynamo 是唯一可跑路径，不是权宜之计。
- **未验证**：NPU 轨是否需要 token 级判据；MLX 的三档判据是否适用。

## 回归记录口径

写进文档的全量回归数字必须带环境说明，否则不同环境的 skip 数会被误读成回归。

- **离线与否会改 skip 数**：`tests/test_generate_signature.py` 的 `Omni("minimind_o")` 会走
  `transformers.from_pretrained` 联网拉 config。联网可用时该用例如常执行，skip 为 20；
  加 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 后它变成 skip，skip 为 27。
- **2026-12-12 里程碑 2 的基线对比（均在离线环境）**：`897ba3d` 为
  `10 failed, 336 passed, 27 skipped`；改动后为 `10 failed, 344 passed, 27 skipped`，
  失败集合逐条相同，+8 全部来自新测试。
- 报告格式统一写 `passed / failed / skipped`，并注明是否离线、是否 `--tb=no`。
