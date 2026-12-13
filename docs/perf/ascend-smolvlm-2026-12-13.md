# 昇腾 910B 上跑通 SmolVLM：环境、profiling 对照与三个真 bug（2026-12-13）

一句话：SmolVLM 在 910B2 上**跑通且数值 parity 通过**（P2 fp32/fp32、P2 bf16/bf16、
P1 greedy 含图 case 各 1 passed），过程中挖出**三个真 bug**——GQA 没扩头、SmolVLM 首层残差
走错分支、fork `RMSNorm` 在 fp32 下就地毁输入。性能上昇腾 decode 比 3050 慢 **4.24×**，
其中约 2.15× 来自「3050 有 CUDA Graph、昇腾没接 ACL Graph」，1.97× 来自实现/硬件。

代码：父仓库 `c372420`、子模块 `4c6e354`。环境：910B2 / CANN 9.3.0 / torch 2.11.0+cpu /
torch_npu 2.11.0.post3 / transformers 5.15.0 / bf16。

## 1. 环境与坑（每条：怎么发现的 → 正确做法）

机器：1 × **910B2**（65536 MB HBM，`npu-smi` 25.2.1）、Ubuntu 22.04.5 / aarch64 / 21 核 / 2 TB 内存。

按撞到的顺序排。**第一条（transformers 版本）是「真卡跑不起来」的第一道门**——
它不是精度问题，是直接 import 阶段就报错。

| 坑 | 症状 | 正确做法 |
|---|---|---|
| **transformers 版本** | pip 默认装成 5.27.1，报 `Idefics3VisionConfig has no attribute vision_use_head` | 钉 **5.15.0**（与 WSL 一致） |
| **torchvision 轮子** | PyPI 的 CUDA 版在 NPU 上报 `operator torchvision::nms does not exist` | 用 `download.pytorch.org/whl/cpu` 的 **`+cpu`** 轮子（0.26.0） |
| **torch 轮子** | PyPI 的 aarch64 torch 是带 CUDA 的构建，拉约 2 GB `nvidia-*` 且缺 `libcudart.so.13` | 同样用 **`+cpu`** 轮子 |
| **CANN 环境变量** | `import torch` 报 `Failed to load the backend extension: torch_npu` | 先 `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |
| **HuggingFace 出口** | 直连 `huggingface.co:443` 超时 | `export HF_ENDPOINT=https://hf-mirror.com`（该机的本地服务，200） |
| **conda 源** | 官方源要求接受 Anaconda 商业 ToS | `conda create --override-channels -c conda-forge` |
| **triton-ascend** | 见下 | 无可用搭配 → **NPU 默认禁 dynamo 是唯一可跑路径** |
| **fork 顶层 `import triton`** | `third_party/nano-vllm/nanovllm/layers/attention.py:3` 顶层就 `import triton` | **SmolVLM 在 NPU 上只能走 `AscendAttention`**，没有 SDPA 回退路 |

**triton-ascend 的具体情况**：PyPI 只到 3.2.0 且**无 cp312**；华为镜像的 `3.6.0.post2` 缺
`triton_key`（它只在 `triton/runtime/cache.py`），而 `torch_npu/_inductor/codegen/common.py:22`
硬 import 它 → `ImportError`。所以不是权宜。以后要开 inductor，先跑：

```bash
python -c "from triton.compiler.compiler import triton_key; print(triton_key())"
```

## 2. profiling 对照（同一工具、同一 commit、同负载）

负载：SmolVLM-500M、单图、32 token、runs=5。

| 指标 | 昇腾 910B2（bf16） | WSL RTX 3050（fp16） | 比值（昇腾 / 3050） |
|---|---:|---:|---:|
| TTFT | 647.2 ms | 817.6 ms | 0.79× |
| total | 3517.3 ms | 1494.0 ms | 2.35× |
| tok/s | 9.10 | 21.42 | — |
| decode tok/s | 10.80 | 45.76 | — |
| peak alloc / reserved | 3781.8 / 4798.0 MiB | 1921.6 / 2090.0 MiB | 1.97× |
| encode（SigLIP vision tower） | 465.9 ms | 274.1 ms | 1.70× |
| vision_connector | 85.1 ms | 425.8 ms | 0.20× |
| prefill | 95.9 ms | 116.9 ms | 0.82× |
| decode | 2870.0 ms | 677.5 ms | **4.24×** |

注：这是**单次 profiling 对照**，不是重复测量的分布；两卡的精度也不同（bf16 vs fp16），
按 ADR 0028 的约定只并列、不互相换算。

## 3. 差距分解：4.24× 里有多少是「图」

同负载在 3050 上再跑一档**关 CUDA Graph**（`--eager`）：decode **1457.3 ms**、decode tok/s
**21.27**、total **2289.2 ms**。

- 3050 自己：`1457.3 / 677.5 = 2.15×`（有图 vs 无图）
- 昇腾 decode 对 3050 eager：`2870.0 / 1457.3 = 1.97×`
- 合起来：`2.15 × 1.97 = 4.24` ✓

**限定必须写死**：这个 2.15× 是 **3050 自己的 graph/eager 差**，**不是「昇腾加图后能拿回 2.15×」**。
昇腾 ACL Graph 的 launch 开销、算子覆盖度都和 CUDA 不同，收益必须实测（见第 4 节的可行性，
但收益**未测**）。

## 4. 昇腾图捕获：可行性已验，收益未测，未实施

1. **API 都在，签名与 CUDA 对应物一致**：`torch.npu.graph` / `NPUGraph` /
   `make_graphed_callables(callables, sample_args, num_warmup_iters=3, allow_unused_input=False, pool=None)` /
   `graph_pool_handle()` 全部存在；另有 CUDA 没有的 `graph_task_group_begin/end`、
   `graph_task_update_begin/end`。
2. **IFA v2（`npu_fused_infer_attention_score_v2`）decode 可用**：L=1/100/256 的 maxdiff 分别
   `0.000000 / 0.000134 / 0.000132`；**原生支持 GQA**（显式传 `num_key_value_heads`）。
3. **IFA v2 prefill 不可用**：v2 + 显式 mask 报 `aclnnFusedInferAttentionScoreV4 error 561103`
   → **prefill 保持 v1 / eager**。
4. **`NPUGraph.update` 可连续用 32 次**，每步改 `actual_seq_kvlen` 的 maxdiff 恒为 `0.000000`。
5. **KV 写入的两种写法差别很大**：host int 下标 `copy_` **被烘死**（`pos101_written=False`）；
   **tensor `index_copy_` 是 graph-safe 的**（`pos101_written=True`，与 eager 精确 `0.000000`）
   → **paged + slot_mapping 的重写不需要做**，用 tensor 下标即可。

**结论**：可行性已验证，工作量 **2.5–4.5 人日（推算）**，**状态：未实施**。

## 5. 三个真 bug（症状 → 根因 → 修法 → commit → 证据）

### 5.1 GQA 没扩头（`_repeat_kv` 缺失）

- **症状**：SmolVLM 在 NPU 上数值对不上。
- **根因**：`_npu_fusion_attention`（NPU 路径）**没调 `_repeat_kv`**，而 SDPA 路径有。
  v1 算子只接受 query head 数、无法表达 15q / 5kv 的 GQA。**minimind 是 MHA 所以从未暴露，
  SmolVLM 是第一个 GQA 模型。**
- **修法**：在 `nanovllm_omni/backend/ascend_attention.py:182` 前扩头（与 SDPA 同一 helper、
  同一 kv-major 顺序，q head i → kv head i // repeat）。
- **证据**：fp32、参考 SDPA——不 repeat `maxdiff = 4.96248`，repeat 后 **`0.00000`**。

### 5.2 SmolVLM 第一层残差走错分支

- **症状**：CUDA fp16 P2 `maxdiff 4.079834` FAIL。
- **根因**：`SmolLM2DecoderLayer.forward` 里 `if residual is None: residual = hidden_states`
  之后调用 `input_layernorm(x, residual)`，于是走 fork 的 `add_rms_forward(x, x)` =
  **`norm(2x)`**，residual 变成 `2x`。SmolVLM 的文本 backbone 是 **`llama`**
  （`text_config.model_type`），HF Llama 是显式 post-norm。
- **修法**：第一层走**纯 norm 分支**（`dec4903`）。
- **证据**：修后 CUDA fp16 P2 `4.079834 → 0.027022` PASS。

### 5.3 fork `RMSNorm` 在 fp32 下就地毁掉输入

- **症状**：「fp32 比 bf16 更差」的反常现象。
- **根因**：fork 的 `RMSNorm` 里 `x = x.float()` 在输入**已经是 fp32** 时**返回自身**，随后
  `x.mul_()` 改写调用者的张量；`add_rms_forward` 里 `residual = x.to(orig_dtype)` 又让
  residual 与输出**共用内存**。
- **修法**：`to(torch.float32, copy=True)` + `to(orig_dtype, copy=True)`（子模块 `4c6e354`）。
- **证据**：`float32 input_mutated=True maxdiff=0.80569`；bf16 / fp16 正常（`.float()` 本来会拷贝）。

**两个修复的贡献必须分开读**：

| 组合 | fp16 | fp32 |
|---|---|---|
| 修复前 | 4.079834 FAIL | （NPU 上 argmax mismatch） |
| 只 `dec4903` | 0.027022 **PASS** | 仍 argmax mismatch |
| 只 `4c6e354` | 不变 | 仍 argmax mismatch |
| 两个都在 | 0.027022 PASS | **0.000015 PASS** |

即：**`dec4903` 只救 fp16/bf16，`4c6e354` 只救 fp32，两个叠加才全绿**。对 fp16/bf16，
`4c6e354` 是**逐位 no-op**（`.float()` 本就分配新 fp32 张量）。

**CUDA 逐字节闸门仍绿**：`tests/test_minimind_graph_parity.py::test_thinker_graph_matches_eager`
PASS（graph 与 eager 的 WAV SHA256 相同）。

### 5.4 一条被推翻的推论（留档）

我曾推论「CUDA 上的 smolvla 数值一直是错的」。**该推论不成立**：smolvla 走 lerobot 的
`policy.model.vlm_with_expert.forward`，**不经过 fork 的 `RMSNorm`**，从未触碰这段有 bug 的
代码。ADR 0006 的数字**不因本修复需要重测**。（ADR 0006 里那句 dtype 表述另见该 ADR 的更正。）

## 6. 验收与判据

| 项 | 结果 |
|---|---|
| P2 fp32 / fp32 | 1 passed |
| P2 bf16 / bf16 | 1 passed |
| P1 greedy（stage bf16 vs 参考 **fp32**，含图 case） | 1 passed（71.7 s） |
| `tests/test_layernorm_inplace.py` | 12 passed |
| CUDA P2 fp16 stage vs fp32 参考 | maxdiff **0.027022** PASS（修复前 4.079834 FAIL） |
| CUDA P2 fp32 stage | maxdiff **0.000015** PASS |

**判据口径必须写死**：参考的精度**必须高于**被测精度。stage=bf16 配 ref=bf16 时 P1 会失败——
那是**参考本身精度不足**，不是实现问题。本文所有 parity 都是「stage 低精度 vs 参考 fp32」。

## 7. 未验证 / 待办

- **昇腾 decode 图捕获：未实施**（工作量 2.5–4.5 人日，推算）。
- **昇腾图的收益：未实测**。第 3 节的 2.15× 是 3050 的数字，**不能当昇腾的预期收益**。
- **parity 覆盖面窄**：只覆盖 **text-only prefill（P2）** 与 **2 个 case 的 greedy 文本（P1）**；
  **多图 / 长序列 / chunked prefill 下的 parity 未验证**。
- **`npu_fusion_attention`（v1）能否进 ACL Graph 未验证**：v1 报
  `AclmdlRICaptureEnd error 107025`（流未 join origin stream）；**只有 IFA v2 被验证过**。
- **flash 路径 `q_len < kv_len` 因果对齐仍未验证**（WSL / NPU 均无 flash_attn）。
- **多序列在 `AscendAttention` 上的 parity 未验证**（只验了单序列）。
- **本文所有真卡数字都没有落成 `.bench/` 日志**：都来自卡上手工跑与团队记录。

## 8. 证据索引

| 事实 | 来源 | 口径 |
|---|---|---|
| 910B2 / CANN 9.3.0 / torch 2.11.0+cpu / post3 / transformers 5.15.0 | 卡上实测 | 实测（无落盘日志） |
| 环境七条坑的症状与修法 | 卡上实测 | 实测 |
| profiling 两卡对照（第 2 节） | 两卡各跑一次同负载 | 实测（单次，非分布） |
| 3050 `--eager` decode 1457.3 ms | 3050 实测 | 实测 |
| 4.24 = 2.15 × 1.97 | 2870.0/677.5 与 1457.3/677.5 | 算式 |
| ACL Graph API 存在、签名一致 | 卡上实测 | 实测 |
| IFA v2 decode maxdiff 0.000000 / 0.000134 / 0.000132 | 卡上实测 | 实测 |
| IFA v2 prefill 报 561103 | 卡上实测 | 实测 |
| `NPUGraph.update` 32 次 maxdiff 0.000000 | 卡上实测 | 实测 |
| host `copy_` 被烘死 / tensor `index_copy_` graph-safe | 卡上实测 | 实测 |
| GQA 不 repeat 4.96248 → repeat 0.00000 | fp32、参考 SDPA | 实测 |
| fp16 P2 4.079834 → 0.027022 | CUDA 3050 | 实测 |
| fp32 P2 0.000015 | CUDA 3050 | 实测 |
| `float32 input_mutated=True maxdiff=0.80569` | CPU/fp32 单测 | 实测 |
| `_repeat_kv` 注入位置 | `nanovllm_omni/backend/ascend_attention.py:182` | 代码 |
| fork 顶层 `import triton` | `third_party/nano-vllm/nanovllm/layers/attention.py:3` | 代码 |
| 工作量 2.5–4.5 人日 | 按第 4 节五条实测推 | **推算** |
