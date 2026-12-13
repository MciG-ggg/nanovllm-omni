# 昇腾 910B 上跑通 SmolVLM：环境、profiling 对照与五个真 bug（2026-12-13）

一句话：SmolVLM 在 910B2 上**跑通**；数值 parity 在修掉**两个真 bug** 后达成
（`fp32/fp32` 与 `bf16/fp32` 各 2 passed，第 6 节）。一共挖出**五个真 bug**——GQA 没扩头、
SmolVLM 首层残差走错分支、fork `RMSNorm` 在 fp32 下就地毁输入（第 5 节），
以及 **greedy 采样不确定**（第 6 节）、**`actual_seq_*` 语义写错**（第 7 节）。
性能上昇腾 decode 比 3050 慢 **4.25×**，其中约 **2.22×** 来自「3050 有 CUDA Graph、昇腾没接
ACL Graph」，**1.92×** 来自实现/硬件（这一拆分是 B0 之前的 v1 基线）；B0 之后（v2+B0
2784.041 ms）同一个实现/硬件项降到 **1.84×**、总比值降到 **4.09×**（第 3、8、9 节）。
原因是两边卡在不同处境：3050 开图后 **99.98% 的时间在算**（device-bound），昇腾 **94% 在等 CPU**
派发（第 9、10 节）。

代码：父仓库 `0e0c97f`、子模块 `4c6e354`。环境：910B2 / CANN 9.3.0 / torch 2.11.0+cpu /
torch_npu 2.11.0.post3 / transformers 5.15.0 / bf16。

## 1. 环境与坑（每条：怎么发现的 → 正确做法）

机器：1 × **910B2**（标称 64 GB；日志里 `hbm total=62420 MiB free=62013 MiB`，`ascend-smolvlm-profile.log:15`）、Ubuntu 22.04.5 / aarch64 / 21 核 / 2 TB 内存。
本轮所有昇腾日志头部五行为：`commit 0e0c97f` / `submodule 4c6e354` / `machine 910B2 / CANN 9.3.0 / torch 2.11.0+cpu / torch_npu 2.11.0.post3 / transformers 5.15.0` / `host 9dc20894648d` / `date 2026-12-13`（`ascend-smolvlm-profile.log:1-5`，其余日志同）。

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

## 2. profiling 对照（同一工具、同一 commit、同负载，runs=5）

负载：SmolVLM-500M、单图、32 token、`--ignore-eos --profile`、runs=5、warmup 1。
昇腾 `0e0c97f` / 子模块 `4c6e354`，3050 同 commit。

| 指标（median） | 昇腾 910B2（bf16） | WSL 3050（fp16） | 比值（昇腾 / 3050） | 昇腾出处 | 3050 出处 |
|---|---:|---:|---:|---|---|
| TTFT | **650.082** ms | **801.746** ms | 0.81×（**昇腾快 1.23×**） | `:31` | `wsl-…:27` |
| total | **3545.503** ms | **1481.360** ms | **2.39×** | `:32` | `wsl-…:28` |
| tok/s | 9.03 | 21.60 | — | `:33` | `wsl-…:29` |
| decode tok/s | 10.71 | 45.54 | — | `:34` | `wsl-…:30` |
| peak alloc / reserved | 3781.5 / 4798.0 MiB | 1921.6 / 2090.0 MiB | 1.97× | `:35` | `wsl-…:31` |
| encode（SigLIP vision tower） | 468.183 ms | 255.484 ms | 1.83× | `:36` | `wsl-…:32` |
| vision_connector | 85.142 ms | 425.265 ms | 0.20× | `:37` | `wsl-…:33` |
| prefill | 96.663 ms | 117.562 ms | 0.82× | `:38` | `wsl-…:34` |
| decode | **2895.324** ms | **680.783** ms | **4.25×** | `:39` | `wsl-…:35` |

`wsl-…` = `.bench/2026-12-13/wsl-smolvlm-profile.log`；`:N` 是该文件行号，昇腾列同理指
`.bench/2026-12-13/ascend-smolvlm-profile.log`。

**分布不是单点**：昇腾 TTFT `min 648.800 / median 650.082 / max 659.414`（`:31`），total
`3511.056 / 3545.503 / 3626.391`（`:32`）；3050 TTFT `785.140 / 801.746 / 814.814`
（`wsl-…:27`），total `1466.073 / 1481.360 / 1501.646`（`wsl-…:28`）。两卡精度不同
（bf16 vs fp16），按 ADR 0028「边界」小节的约定只并列、不互相换算。

## 3. 差距分解：4.25× 里有多少是「图」

同负载在 3050 上再跑一档**关 CUDA Graph**（`--eager`）：decode median **1511.427 ms**
（`wsl-smolvlm-profile-eager.log:35`）、decode tok/s **20.51**（`:30`）、total **2328.451 ms**（`:28`）。

- 3050 自己：`1511.427 / 680.783 = 2.22×`（有图 vs 无图）
- 昇腾 decode 对 3050 eager：`2895.324 / 1511.427 = 1.92×`（**B0 之前的 v1 基线**）
- 合起来：`2.22 × 1.92 = 4.25` ✓
- **B0 之后重算**（v2+B0 decode 2784.041 ms，第 8 节）：`2784.041 / 1511.427 = 1.84×`，
  乘积 `2.22 × 1.84 = 4.09×`，图那一项占比更大。
- **同 commit 复测**（第 10.1 节，`fa3c94d`/`d3af617`）：3050 graph/eager 是
  `1507.553 / 681.051 = 2.213×`，与上面的 2.22× 差 0.3%。本节的 4.25× / 4.09× 链条**仍用上面
  这批数**（§2 的 3050 全表同源），两批不混算。

**限定必须写死**：这个 **2.22×** 是 **3050 自己的 graph/eager 差**，**不是「昇腾加图后能拿回
2.22×」**。昇腾 ACL Graph 的 launch 开销、算子覆盖度都和 CUDA 不同，收益必须实测
（见第 4 节的可行性，但收益**未测**）。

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

## 5. 模型侧三个真 bug（症状 → 根因 → 修法 → commit → 证据）

另有两处修复不在这三个里：**greedy 采样不确定**见第 6 节，**`actual_seq_*` 语义**见第 7 节。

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

**修复前（`0e0c97f`）**

| 项 | 结果 | 出处 |
|---|---|---|
| P2 文本 prefill logits + P1 greedy，stage **fp32** / ref fp32 | **2 passed** | `ascend-smolvlm-parity-fp32.log:16` |
| 同上，stage **bf16** / ref fp32 | **1 failed, 1 passed**，P1 greedy FAIL | `ascend-smolvlm-parity.log:53` |

**修复后（代码已落库：`f59eed1` 修 `actual_seq_*`、`159b5cf` 修 greedy；数据来自卡上打同一份 patch）**

| 项 | 结果 | 出处 |
|---|---|---|
| P2 + P1，stage **fp32** / ref fp32 | **2 passed**（77.61 s） | `ascend-smolvlm-parity-fp32-patched.log:15` |
| P2 + P1，stage **bf16** / ref fp32 | **2 passed**（77.10 s） | `ascend-smolvlm-parity-bf16-patched.log:15` |
| `tests/test_smolvlm_greedy_sampling.py` | 3 passed, 1 skipped（skip = 卡上没装 `mlx`） | `ascend-greedy-sampling.log:17` |
| `tests/test_ascend_npu_numerics.py` 整组 | **11 passed** | `ascend-npu-numerics-full-patched.log:15` |
| `tests/test_layernorm_inplace.py` | 12 passed | `ascend-layernorm-inplace-patched.log:15` |
| 环境自检 | `VERDICT: GO` | `ascend-env.log:38` |

### bf16 那条失败的因果链（已钉死，**不是** bf16 量化边界）

1. 分叉在第 10 步：ours bf16 top-2 `[3401, 3265]`，两个 logit **都是 `20.125`，margin 严格 0**；
   HF 同位置 `[3265, 3401]`，margin `0.008747`（`ascend-diag-bf16-greedy.log:165-166`）。
2. **argmax 三方一致**：bf16 = fp32 = HF = `3265`（`:186`）→ NPU 数值链没问题。
3. `sampled_not_argmax_steps = [10]`（`:163`）：实际采到的 `3401` 不是 argmax。
4. **同一份 logits 重复 5 次**，第 10 步得到 `[3401, 3265, 3265, 3265, 3265]`（`:168`）→ **采样非确定性**。
5. 根因：`temperature=0` 被映射成 `1e-5`，走的是 `probs / U` 的 categorical 采样，在 tie 上随机翻。
6. 修法：`temperature <= 1e-10` 直接走确定性 `argmax`，**不碰 RNG**；新单测覆盖「两个 logit
   严格相等 + `temperature=0`，连跑 50 次输出恒定」，并保留「正温度仍随机」的对照。

**影响面（重要）**：这个 bug **不是昇腾独有**——`SmolVLMStage.__call__` 四个设备
（CUDA / Ascend / CPU / MLX）共用同一条路径，**CUDA 轨同样存在**，只是 fp16/fp32 下没出现严格
tie。所以 WSL 侧的 parity 也受这次修复影响、需要重测——**这一步已经补上**：WSL 恢复后在
`fa3c94d` / `d3af617` 上单跑 `tests/test_parity_smolvlm.py`（`SMOLVLM_DEVICE=cuda
SMOLVLM_STAGE_DTYPE=float16 SMOLVLM_REF_DTYPE=float32`）是 **2 passed**（`wsl-cuda-parity.log:23`），
greedy 单测 **3 passed, 1 skipped**（`wsl-cuda-greedy-sampling.log:24`，skip 是没装 `mlx`，`:23`）。
但「fp16 下为什么没出现 tie」**仍未解释**——重跑只说明没翻，没有直接观测 tie，所以不写成
「fp16 没有 tie」。

**结论口径**：`fp32/fp32` 与 `bf16/fp32` 的 parity 在修复后**达成**（卡上实测）。greedy 修复的
代码提交是 `159b5cf`；本文「修复后」的数据来自卡上打同一份 patch 的运行，与已落库代码一致。

## 7. 多序列 parity：修复前已知失败 → 根因是 `actual_seq_*` 语义 → 已修复并实测

**修复前（`0e0c97f`，整组不带 `-k`）**：`3 failed / 8 passed`（`ascend-npu-numerics-full.log:88`），
三条失败与 maxdiff：

| 测试 | maxdiff | 出处 |
|---|---:|---|
| `test_multi_sequence_causal_matches_sdpa` | 2.3675310611724854 | `:32`、`:85` |
| `test_multi_sequence_causal_with_a_cached_prefix_matches_sdpa` | 2.2647480964660645 | `:55`、`:86` |
| `test_decode_matches_sdpa` | 1.037968397140503 | `:80`、`:87` |

**根因**：CANN TND varlen 的 `actual_seq_qlen` / `actual_seq_kvlen` 要的是**累积前缀和**，
我们传的是「每段长度 + 尾零」。`[27, 23]` 的正确值是 `[27, 50]`，我们传的是 `[27, 23, 0]`
→ 第二段被解释成长度 0，整段输出为 0。尾零在 CANN 里表示「未使用的 batch 槽」，**不是 EOD 标记**。

**证据（`ascend-diag-multiseq.log`）**：

- `current`（每段长度 + 尾零）：三条都是大 maxdiff，且 `zero_rows` 分别 **92 / 20 / 4**
  （`:12`、`:20`、`:28`）——正好是被置零的那一段的行数；
- `per_seq`（直接把分段长度传进去）：算子**自己报错**拒绝——
  `Invalid_Argument(EZ0027) ... values 23, 23. Reason: should be 0 in EOD scenario`（`:14`），
  这条错误信息同时否定了「尾零是 EOD」的读法；
- `cumulative`（前缀和）：maxdiff 降到 **4.77e-7 / 3.58e-7 / 1.79e-7**，`zero_rows = 0`
  （`:16`、`:24`、`:32`），**判据 1e-5 不用动**；
- **`repeat=True` 与 `repeat=False` 逐位相同**（`:12` 对 `:13`、`:16` 对 `:17` 等）
  → 扩头（GQA 的 `_repeat_kv`）对结果零影响；这也解释了为什么 GQA 修复前后那条 decode 的
  maxdiff 逐位一致（`1.037968397140503`，旧日志 `ascend-numerics.log:24` 与本次 `:80` 相同）。

**修复后**：整组 **11 passed**（`ascend-npu-numerics-full-patched.log:15`），代码提交 `f59eed1`。

**边界必须写清**：以上是**单测层面的多序列 parity**。`AscendAttention` 的**端到端多序列 /
连续批处理仍未端到端验证**（这是由单测通过推出的能力，不是端到端实测）。本文的 profiling 与
parity 全部是 **batch=1 单序列**，所以那些数字不受这条边界影响。

## 8. Step A 实测：v2 本身没赚，B0 之后反超基线

代码 `3e3a405 perf(ascend): decode 走 IFA v2（bf16/fp16），fp32 回落 v1`。
同一台卡、同一条 profiling 命令、runs=5，OSL=32。

| 指标（OSL=32，runs=5） | v1 | v2（无 B0） | **v2 + B0** |
|---|---:|---:|---:|
| decode median | 2895.324 ms | 3006.307 ms | **2784.041 ms** |
| decode tok/s | 10.71 | 10.31 | **11.13** |
| total median | 3545.503 ms | 3637.386 ms | **3413.351 ms** |
| ttft median | 650.082 ms | 637.587 ms | **631.089 ms** |
| peak alloc | 3781.5 MiB | 3621.4 MiB | 3621.4 MiB |

出处：v1 `ascend-smolvlm-profile.log:31-39`；v2 `ascend-smolvlm-profile-stepa.log:30-38`；
v2+B0 `ascend-b0-profile-osl32.log:29-37`（decode 在 `:37`）。

**三档连起来**：v1 `2895.324` → v2 `3006.307`（**+3.83%**，因为 v2 本身慢）→ v2+B0
`2784.041`（**比 v1 快 3.84%**，`111.283 / 2895.324`）。B0 拿回 `3006.307 − 2784.041 =
222.266 ms`，**把 v2 的回撤全补回来还多赚 3.84%**。B0 的代码已落地：fork `d3af617`
（`perf(context): 把 host 侧 context_lens / block_tables 放进 Context`）、父仓库 `fa3c94d`
（`perf(ascend): decode 不再每层做 device→host 同步`）。

**v2 在 fp32 上算子直接不支持**：`ascend-stepa-numerics.log:171` 是 `2 failed, 10 passed`，
两条失败都死在 `aclnnFusedInferAttentionScoreV4 failed, error code is 561103`（`:159`）；
而 bf16/fp32 的 parity 仍是 **2 passed**（`ascend-stepa-parity-bf16.log:15`）。
所以按 dtype 分流：**fp32 → v1，bf16/fp16 → v2**。

**定位**：v2 的价值**不是省拷贝、也不是收益**，而是**图捕获的前置条件**（v1 的
`npu_fusion_attention` 进图报 `AclmdlRICaptureEnd error 107025`）。当前负载下它比 v1 略慢；
v2 的实际价值要等图捕获落地才知道，**收益未实测**。

**OSL=256 的对照（同一份代码，两档 OSL）**

| 指标 | v1 | v2 | 出处 |
|---|---:|---:|---|
| OSL=256 decode tok/s（median） | **10.48** | 10.42 | v1 `ascend-a2-osl256-v1.log:33`；v2 `ascend-a2-osl256-v2.log:33` |
| OSL=256 total（median） | 25010.405 ms | 25112.488 ms | `:31` / `:31` |
| OSL=256 每 token（算式） | 95.43 ms | 95.98 ms | `24335.328/255`（`:38`）/ `24474.596/255`（`:38`） |
| OSL=32 每 token（算式） | **93.40 ms** | 96.98 ms | `2895.324/31`（`ascend-smolvlm-profile.log:39`）/ `3006.307/31`（`ascend-smolvlm-profile-stepa.log:38`） |

「每 token」的分母是 **decode 步数**：OSL=32 时 32 个 token 里第 1 个由 prefill 产出，decode 是
**31** 步（÷32 会得到 90.48，那是把 prefill 也算进 decode 了）；OSL=256 同理是 **255** 步。

### 「decode 慢是因为每步重拷 KV 前缀」被否证

- **实测**：v1 自己从 OSL=32 到 256（长度 **×8**），每 token 只从 **93.40** 涨到 **95.43**（**+2.2%**）。
  如果前缀拷贝是瓶颈，这一项应随长度近似线性增长（≈×8），实际只涨了 2.2%。
- **推算**（不是实测）：len=256 时每层每步拷贝 `256 × 5 × 64 × 2 B × 2(K,V) = 327,680 B`
  ≈ **0.33 MB**，32 层约 **10.5 MB/step**；按 95 ms/step 折算约 **110 MB/s**（按 1 MB = 10⁶ B 计；
  换 MiB 是 0.31 MiB / 10.0 MiB / 105 MB/s，结论不变），对 HBM 带宽可忽略。
- 所以 v2「直连 cache、删掉拷贝」在当前负载下**没有可省的收益**：OSL=32 上 v2 慢 3.83%、
  OSL=256 上 v2 仍略慢（95.98 对 95.43 ms/token，**实测**）。v2 存在的理由只剩「图捕获的前置条件」。

## 9. decode 时间去向：CPU 派发受限，1848 个 launch/step

日志 `ascend-diag-cpu-vs-device.log`（commit `3e3a405`）。这一节是本轮最重要的数据。

**A/B 计时**（`steps 32 warmup 4`，`:13`）：

- mode B（每步 sync）：`step_ms min=95.467 median=99.406 max=107.160`（`:16`）
- mode A（只 enqueue、循环结束才 sync）：`run1 enqueue_ms_per_step=94.595`、`run2=96.300`（`:20`、`:21`）
- `A_enqueue / B_median = 0.952`（`:24`），日志自带判读 `A ~ B  -> CPU dispatch bound`（`:25`）

**profiler**：`totals: cpu=0.000 ms device=44.683 ms`（`:34`）——注意 **CPU 总量这一项是 0**，
是 profiler 没采到，不是 CPU 不花时间；device 44.683 ms 分摊到 8 个 decode step（由
`MatMulV2` 1032 次 ÷ per_step 129 反推）即 **5.59 ms/step**；device 事件 `14784` 次 / 8 =
**1848 个/step**（`:38`）。

**结论（实测）**：wall 约 95–99 ms/step，device 只占 **5.59 ms（约 6%）**，其余约 **94% 是
CPU 派发**。折算（**算式**）：`94.595 ms / 1848 ≈ 51.2 µs` CPU、`5.585 ms / 1848 ≈ 3.02 µs`
device，比例约 17:1。

**算子分布**（`:40-59`，8 步累计；`:62` 起给 per_step）：

| 算子 | 次数/步 | device/步 |
|---|---:|---:|
| `MatMulV2` | 129 | 1.309 ms |
| `FusedInferAttentionScore` | 32 | 0.995 ms |
| `Mul` | 419 | 0.763 ms |
| `Slice` | 256 | 0.513 ms |
| `Cast` | 388 | 0.499 ms |
| `Index` | 32 | 0.274 ms |
| `Add` | 194 | 0.269 ms |
| `ReduceMean` | 65 | 0.264 ms |
| `ConcatD` | 64 | 0.180 ms |
| `Pows` | 65 | 0.133 ms |
| `Rsqrt` | 65 | 0.133 ms |
| `IndexCheck` | 32 | 0.064 ms |

绝大多数是 3 µs 量级的碎算子——**在为 launch 付钱，不是在算**。

**由此得到两条**：

1. **图捕获的天花板很高**：1848 次 launch 压成 1 次 replay。但这是**依据**，不是收益——
   收益**仍未实测**。
2. **有一个前置阻塞必须先修**：`nanovllm_omni/backend/ascend_attention.py`（`3e3a405`）
   的 `:370` `key = int(block_tables[row, 0].item())` 是**每层一次 device→host 同步**
   （SmolVLM 32 层 × 1 行 = 每步 32 次），`:360` 的 `context_lens.tolist()` 与 `:332` 的
   `slots[offset].item()` 同样会同步。`.item()` 会强制同步、把 capture 打断，所以它是图捕获的
   前置条件。B0（改成 host 侧算好的 slot id / tensor 下标）已完成，见下一小节。

### B0 之后：同步的计费方式被证实

B0 把 `_decode` 里的 `.item()` / `.tolist()` 换成 Context 里的 host 字段（fork `d3af617` /
父仓库 `fa3c94d`）。
同一份 A/B 脚本复测（`ascend-diag-cpu-vs-device-b0.log`）：

下表 A 列 = `ascend-diag-cpu-vs-device.log`，B 列 = `ascend-diag-cpu-vs-device-b0.log`；
单元格里的行号分别指这两份文件。

| 指标 | B0 前（A） | B0 后（B） | 行号（A → B） |
|---|---:|---:|---|
| mode B 每步 median | 99.406 ms | **93.126 ms（−6.28 ms，−6.3%）** | `:16` → `:15` |
| mode B min | 95.467 | 92.387 | 同上 |
| mode A run1 | 94.595 | 94.455 | `:20` → `:19` |
| mode A run2 | 96.300 | 94.468 | `:21` → `:20` |
| `A_enqueue / B_median` | 0.952 | 1.014 | `:24` → `:23` |

**必须写清的口径**：`A_enqueue` **基本没变**（94.595→94.455、96.300→94.468），降的是
**mode B 的 6.3%**。所以不能说「消除了派发开销」——那 32 次 `.item()` 主要是以**同步等待**
计费，不是以「多花 CPU 指令」计费；A/B 比值从 0.952 到 1.014 也在噪声量级。

**结论**：B0 让 **mode B 每步快 6.3%**（99.406→93.126 ms），并让 **v2+B0 比 v1 基线快
3.84%**（decode 2895.324→2784.041 ms）。**图捕获的收益仍未实测**——B0 只是清掉了前置阻塞。

**测试（B0 后，卡上）**：`tests/test_ascend_npu_numerics.py` **12 passed**
（`ascend-b0-numerics.log:14`）；parity bf16/fp32 **2 passed**（`ascend-b0-parity-bf16.log:14`）、
fp32/fp32 **2 passed**（`ascend-b0-parity-fp32.log:14`）；layernorm + multiseq **20 passed**
（`ascend-b0-layernorm.log:15`）。

## 10. CUDA 侧对照：开图之后是 device-bound，昇腾是 dispatch-bound

同一把尺子量两条轨：SmolVLM、batch=1、`--max-new-tokens 32 --ignore-eos`，比 decode 的
**每步 wall** 与 **每步 device 时间**。

### 10.1 CUDA 两档 profiling（runs=5，同 commit）

三份日志头部 `:1` 都是 **父 `fa3c94d` / 子模块 `d3af617`**、WSL2 / RTX 3050 4GB /
torch 2.11.0+cu130——profiling 与诊断**同源**。

| 指标（median，runs=5） | CUDA Graph | `--eager` | 行号（graph / eager） |
|---|---:|---:|---|
| ttft | 803.294 ms | 818.019 ms | `:26` / `:26` |
| total | 1484.714 ms | 2316.724 ms | `:27` / `:27` |
| tok/s | 21.55 | 13.81 | `:28` / `:28` |
| **decode tok/s** | **45.52** | **20.56** | `:29` / `:29` |
| encode | 248.930 ms | 272.524 ms | `:31` / `:31` |
| vision_connector | 426.197 ms | 426.315 ms | `:32` / `:32` |
| prefill | 117.026 ms | 117.766 ms | `:33` / `:33` |
| **decode phase** | **681.051 ms** | **1507.553 ms** | `:34` / `:34` |
| peak alloc / reserved | 1921.6 / 2090.0 MiB | 1913.5 / 2068.0 MiB | `:30` / `:30` |

文件：`wsl-cuda-profile-graph.log`、`wsl-cuda-profile-eager.log`（summary 块都在 `:25-35`）。

**3050 自己的 graph/eager 收益**：`1507.553 / 681.051 = 2.213×`（decode phase，**算式**）；
tok/s 侧 `45.52 / 20.56 = 2.214×`（**算式**），两条路给出同一个数。

**§2/§3 用的是另一批 3050 数据，先说清关系**：§2 的 3050 全表出自 `wsl-smolvlm-profile.log` /
`wsl-smolvlm-profile-eager.log`，那批的头部是 `c372420` / 子模块 `4c6e354`，decode phase
**680.783 / 45.54**（`:35`、`:30`）与 **1511.427 / 20.51**（`:35`、`:30`）。两批的差距：
graph 档 `680.783 → 681.051`（+0.04%）、eager 档 `1511.427 → 1507.553`（−0.26%）——**两批可比，
只是 commit 不同**。因此 3050 的 graph/eager 有两个带出处的值：**2.22×**（早前批，§3 的链条用这个）
与 **2.213×**（同 commit 批，本节用这个）。**不混算**：§3 的 `4.25 = 2.22 × 1.92` 保持原样，
本节所有比值只用本表这批数。

**一次作废的运行留档**：中间还有一次跑在 `c372420` + 子模块 `d3af617`（父子不匹配，原因是 WSL 上
一个残留的 `tests/conftest.py` 挡住 `git checkout --`），那次的 eager decode phase 是 **1575.288 ms**。
它**不在本文任何比值里**，只作为「父/子不匹配时数字会漂 4%」的记录。

### 10.2 CUDA decode 诊断（`wsl-cuda-diag-cpu-vs-device.log`）

- mode B 每步 sync：min 21.563 / **median 21.968** / max 23.040 ms（`:16`）
- mode A 只 enqueue：`21.852` / `21.926` ms per step（`:24`、`:25`）
- verdict：`B_median=21.968 ms  A_enqueue=21.852 ms`、**`A_enqueue / B_median = 0.995`**（`:55`、`:56`）
- device：`device_time_total_ms=175.714`（`:31`）、**`device_time_per_step_ms=21.964`**（`:32`）
- 事件：`device_events 8144`、`device_events_per_step 1018.0`（`:33`、`:34`）
- launch：`cudaLaunchKernel count=48 cpu_ms=0.818`（`:35`）、**`cudaGraphLaunch count=8 cpu_ms=6.744`**（`:36`）、
  `cuLaunchKernel count=40 cpu_ms=0.393`（`:37`）

**判读**：

- `21.968`（wall）≈ `21.964`（device per step），差 0.02% → **图已经把派发完全消掉，墙钟就是设备时间**。
- `A/B = 0.995`：只 enqueue 反而快 0.5%，**在噪声量级内**——没有可再省的派发，这是同一件事的第二种证法
  （对照昇腾 B0 前是 0.952、B0 后 1.014，那边 A 与 B 都在 93–94 ms，说明省不掉）。
- 8 步里只有 **8 次** `cudaGraphLaunch`（`6.744 / 8 = 0.843 ms/step` CPU，**算式**），
  图外核只剩每步 6 次 `cudaLaunchKernel` + 5 次 `cuLaunchKernel`（`48/8`、`40/8`，**算式**）。
- 交叉验算：10.1 的 decode phase `681.051 ÷ 31 = 21.970 ms/step`，与诊断的 `21.968` 对得上（差 0.01%；
  除 31 而不是 32：首 token 由 prefill 产出，见 §8 的分母说明）。

### 10.3 核心对照：一条轨在算，一条轨在等 CPU

| | 每步 wall | 每步 device | device 占比 | device 事件/步 | 每事件 device 时间 |
|---|---:|---:|---:|---:|---:|
| **CUDA + CUDA Graph**（3050，fp16，`fa3c94d`） | **21.968 ms** | **21.964 ms** | **约 100%** | **1018** | 21.58 µs |
| **昇腾 910B2**（eager，B0 之后，bf16） | **93.126 ms** | **5.561 ms** | **约 6%** | **1848** | 3.01 µs |

出处：CUDA 行全部来自 `wsl-cuda-diag-cpu-vs-device.log`（wall `:16`、device `:32`、事件 `:33-34`）；
昇腾 wall `ascend-diag-cpu-vs-device-b0.log:15`、device 总量 `44.490 ms`（同文件 `:33`）、
`device event count: 14784`（同文件 `:37`）。

- **占比**：`21.964 / 21.968 = 99.98%`、`5.561 / 93.126 = 6.0%`（**算式**）。
- **分母 8 步的来路**：ops 段只覆盖 8 步。B0 前那份 `ascend-diag-cpu-vs-device.log` 可反推
  （`10.473 ms` 总量在 `:40`、`per_step=1.309 ms` 在 `:62`，`10.473 / 1.309 = 8`）；B0 那份没打印
  `per_step` 列，但有同一个 `14784` 事件数和几乎相同的 device 总量（`44.490` vs `44.683`，−0.4%），
  按同一窗口折算。CUDA 侧不需要反推，`device_events_per_step` 是脚本直接打印的（`:34`）。
- **device 时间比**：`21.964 / 5.561 = 3.95×`（**算式**）——同样的 decode 步，910B2 真正在算的时间
  只有 3050 的 1/3.95。换成 B0 之前的 `44.683 / 8 = 5.59` 则是 `3.93×`（device 时间 B0 前后基本没变）。
- **每事件 device 时间**：`21.964 / 1018 = 21.58 µs`、`5.561 / 1848 = 3.01 µs`（**算式**）。
- **事件数比**：`1848 / 1018 = 1.82×`（**算式**）——昇腾每个 decode 步要多下发 1.82 倍的核。

**结论分三级，不许混**：

1. **实测**：CUDA 开图后 `A/B = 0.995`、墙钟 ≈ device 时间，**纯 device-bound**；昇腾 device 只占
   6%、**94% 在等 CPU**（§9）。
2. **算式**：昇腾 device 时间比 CUDA 少 **3.95×**，事件数却多 **1.82×**。
3. **推算（未验证）**：若派发被彻底消掉，昇腾 decode 的**理论下界约 5.56 ms/步**。这**不是预测**——
   它假定 `update` 的 CPU 成本可忽略、且 1848 个算子能全部进图，两个前提都还没测（§11）。
   所以**不能写成「昇腾加图能到 ~6 ms/步」**。

**跨卡比值互相印证**：诊断给 `93.126 / 21.968 = 4.24×`（**算式**）；同 commit 的 profiling 给
`2895.324 / 681.051 = 4.25×`，与 §3 用早前批算出的 `2895.324 / 680.783 = 4.25×` 一致
（两批 3050 数字只差 0.04–0.26%，所以 §3 的 4.25× / 4.09× 拆分**不改**）。三类独立路径都落在
4.24–4.25，说明这几次运行可比。**2.22×（与本节 2.213×）都是 3050 自己的 graph/eager 差**，
不是昇腾加图能拿回的收益。

### 10.4 WSL 全量回归：16 条失败的性质（截至 `fa3c94d`）

WSL `sync-cuda` 分支、父 `fa3c94d` / 子 `d3af617`、`.venv` 是 py3.13 + torch 2.11.0+cu130，
**没装** `mlx` / `diffusers` / `lerobot`。

汇总行 `16 failed, 432 passed, 37 skipped`（`wsl-cuda-full.log:761`），FAILED 清单在 `:745-760`。

**先给结论**：这 16 条**不能读成 16 处实现缺陷**。其中 **6 条是测试基建**（3 类问题，正在修）、
**8 条是环境缺依赖或版本不匹配**、**2 条是 talker 帧值不一致（性质未定）**。
CUDA 的数值证据**不来自全量**，而来自单独跑的 parity：**2 passed**（`wsl-cuda-parity.log:23`）与
**3 passed, 1 skipped**（`wsl-cuda-greedy-sampling.log:24`；skip 是 `could not import 'mlx.core'`，`:23`）。

**A 类：测试基建（6 条）**

| 行 | 测试 | 症状与定位 | 单独跑 |
|---|---|---|---|
| `:752`、`:753` | `test_parity_smolvlm.py` 两条 | `assert scheduled_seqs`（`:350`、`:446`）→ `stage.py:362` 调 `scheduler.schedule()`，`third_party/nano-vllm/nanovllm/engine/scheduler.py:88`。**全量跑才挂、单跑就过** → fork 的 engine/stage 在同一进程里只能建一次，前序测试污染了全局状态 | **2 passed**（`wsl-cuda-parity.log:23`） |
| `:758` | `test_smolvlm_residual.py::test_first_layer_matches_post_norm_reference` | `assert torch.allclose(out + residual, ref, atol=1e-6)` 失败（`:632`），`out` 与 `ref` 的前 4 行都是 `nan`、最后一行正常（`:634`）；测试里 `hidden = torch.randn(...)` 没设 seed | Mac 上过 → **flaky** |
| `:745`、`:746`、`:747` | `test_npu_device_and_dist.py` 三条 | `monkeypatch.setattr(torch._dynamo.config, "disable", False)` → `AttributeError: ... has no attribute 'disable'`（`:21`、`:32`、`:45`）：torch 2.11 已经没有这个属性 | 测试写法过期 |

A 类的共同性质：**都不是数值路径的问题**。A-1 是一条**真实限制**（同一进程只能建一个 stage），
A-2 是**未初始化/未设种子的 flaky**，A-3 是**测试用的 API 名在 torch 2.11 上消失**——
其中 A-3 还牵出一个待查项：**生产代码里禁用 dynamo 的那行是否也已静默失效**，见 §11。

**B 类：环境缺依赖 / 版本不匹配，加 2 条性质未定的 talker 帧值（10 条）**

| 行 | 测试 | 症状 |
|---|---|---|
| `:748`、`:749`、`:750` | `test_optim_bench.py` ×3 | `load_minimind_omni_bundle(...)`（`:56`）→ `ValueError: The model class you are passing has a config_class attribute that is not consistent ...`（`:92`、`:139`、`:186`） |
| `:751` | `test_parity_minimind.py` | 子进程 `OSError: Error no file named model.safetensors, or pytorch_model.bin, found in directory /home/mcig/minimind-3o.`（`:251`）→ 权重不在 |
| `:754`、`:755` | `test_smoke_gpu_e2e.py`（sd-turbo） | `ModuleNotFoundError: No module named 'diffusers'`（`:459`、`:477`） |
| `:756` | `test_smoke_gpu_e2e.py`（smolvla） | `ModuleNotFoundError: No module named 'lerobot'`（`:574`，`smolvla/vlm_stage.py:51`） |
| `:757` | `test_smolvla_compile_parity.py` | 子进程同样死在 `lerobot`（`:606`） |
| `:759`、`:760` | `test_talker_backend_parity.py` ×2 | **帧值不一致**：`At index 3 diff: [... 1013, 872] != [... 558, 872]`（`:668`）；另一条 `At index 0 diff: [... 1106, ...] != [... 1013, ...]`（`:702`） |

**两处归类我按日志改了**（原判断与日志不符）：

1. `test_optim_bench` ×3 **不是 `huggingface_hub`**，是 `transformers` 与本地 `MiniMindOConfig` 的
   `config_class` 不一致（`:92`）。
2. `test_talker_backend_parity` ×2 **不是 `config_class`，也不是环境缺依赖**——是 talker 轨的
   **帧值真的差了一个 token**（`:668`、`:702`）。它属 miniMind talker 轨、**不影响 SmolVLM 的 CUDA
   数值结论**，但**不应算作「环境缺失」**；是否为既有问题**未验证**（没有早先的基线日志可比）。

**一句话口径**：**全量失败数 16 不代表 16 处实现缺陷；其中 6 条是测试基建（3 类，在修）、8 条是
环境缺依赖或版本不匹配、2 条是 talker 帧值不一致且性质未定，SmolVLM 的 CUDA 数值路径未发现回归。** 三条测试基建问题修完后这个数会变，
下一笔按修复后的实测更新。

## 11. 未验证 / 待办

- **昇腾实例已由用户关闭**（2026-12-13，不是故障）：C1 修复版的验证**暂停，恢复开机后继续**；
  这与「C1 没跑通」「`update` 成本没测」「图收益没测」三件事的结论无关，只是排期。
- **昇腾 decode 图捕获：未实施，且单层 C1 还没跑通**（工作量 2.5–4.5 人日，**推算**）。
  C1 首次上卡（`ascend-c1-single-layer.log`，**日志仍在卡上、没取回 Mac，本文未核对原始行号**）：
  ① 捕获用 `[L0]=256` 定 workspace，应改成 `[S_MAX]=2048`；
  ② `graph.update()` 报 `The current graph configuration does not support update, Try to capture
  by setting auto_dispatch_capture=True during capture`；
  ③ 只 `replay()` 不 `update()` 会挂死——组内定位是 `auto_dispatch_capture=True` 捕获时图里会插一个
  `ExternalEvent`，它的 `record` 只发生在 `graph.update()` 里，捕获后直接 replay 则该 event 永不 signal，
  NPU 流永久卡住（**按 API 行为推的定位，修复版未跑，未验证**）。修复版至今未上卡。
- **`update` 的每步 CPU 成本未测**：C2 每步要给 32 层各下发一次 task update，若 `update` 本身就
  几十毫秒，图就白做了。这是 C2 的准入闸门，**至今没有实测**。
- **「每步改 device tensor 再 replay」这条路不成立**：`actual_seq_qlen` / `actual_seq_kvlen` 的
  schema 是 `SymInt[]?`（host 侧整型数组），吃不了 device tensor，所以 `update` 绕不开。
  **这是按 API schema 判的，未在本仓日志里复现**。
- **B0 已完成并实测**（第 9 节），但它只清掉图捕获的前置阻塞，**图捕获本身的收益仍未实测**。
- **v2 没有 fp32 精度证据**：算子直接报 `561103`（第 8 节），所以 v2 的数值证据只有 bf16/fp16。
- **B0 的代码已提交**（fork `d3af617` / 父仓库 `fa3c94d`），但本文的 v2+B0 数据来自卡上
  `3e3a405` + 两个 patch 的运行，**没有在提交后的这两个 commit 上重跑 profiling**（未验证）。
- **昇腾图的收益：未实测**。第 3 节的 **2.22×** 是 3050 自己的 graph/eager 差，
  **不能当昇腾加图的预期收益**。
- **多序列只到单测层面**：`AscendAttention` 的端到端多序列 / 连续批处理**没有端到端实测**。
- **`npu_fusion_attention`（v1）能否进 ACL Graph 未验证**：v1 报
  `AclmdlRICaptureEnd error 107025`（流未 join origin stream）；**只有 IFA v2 被验证过**。
- **flash 路径 `q_len < kv_len` 因果对齐未验证**（WSL / NPU 均无 flash_attn）。
- **WSL（fp16）为什么没踩到 greedy tie：未知**。重跑 parity 是 **2 passed**
  （`wsl-cuda-parity.log:23`），但这只说明没翻，**没有直接观测 tie**，不能写成「fp16 没有 tie」。
- **全量里那 2 条 talker 帧值不一致的情况未定**（`wsl-cuda-full.log:668`、`:702`）：属 miniMind
  talker 轨、不影响 SmolVLM 的 CUDA 结论，但是否为既有问题**没有基线日志可比**（未验证）。
- **torch 2.11 上「禁用 dynamo」是否仍生效：未验证**。测试挂在
  `torch._dynamo.config.disable` 已不存在（`wsl-cuda-full.log:21`）；若生产代码也用这个属性，
  那 NPU/CUDA 侧的禁 dynamo **可能已经静默失效**——这条由 Code 在查，本文不做推断。
- **parity 覆盖面窄**：只覆盖 text-only prefill（P2）与图像 case 的 greedy（P1）；
  **多图 / 长序列 / chunked prefill 未验证**。
- **本文没有覆盖的**：ACL Graph 的捕获、`update` 成本与图收益（C1/C2，见上）；
  本文所有 profiling、parity 与诊断全部是 batch=1 单序列。
- **`ascend-numerics.log` 无头部、commit 未标注**：这份 03:00 的旧日志只能证明
  「decode 的 maxdiff 与本次逐位相同」，不能当成某个 commit 的可复现记录。

## 12. 证据索引

**日志清单**（都在 `.bench/2026-12-13/`；`.bench/` 已被 `.gitignore:120` 忽略，本地可回查）

| 文件 | 内容 | 关键行 |
|---|---|---|
| `ascend-smolvlm-profile.log` | runs=5、32 token、`--ignore-eos --profile` | `:1-5` 头部；`:25-29` 每次 run；`:31-39` summary |
| `ascend-smolvlm-parity.log` | stage bf16 / ref fp32 | `:41` 分叉 token；`:53` `1 failed, 1 passed` |
| `ascend-smolvlm-parity-fp32.log` | stage fp32 / ref fp32 | `:16` `2 passed` |
| `ascend-npu-numerics.log` | `-k gqa` | `:16` `3 passed, 8 deselected` |
| `ascend-numerics.log` | 整组 numerics（**无头部、commit 未标注**） | `:22-25` `3 failed, 6 passed` |
| `ascend-layernorm-inplace.log` | 全量 | `:16` `12 passed` |
| `ascend-env.log` | 环境自检 | `:28` `device_count=1`；`:38` `VERDICT: GO` |
| `wsl-smolvlm-profile.log` | 3050 + CUDA Graph | `:27-35` summary |
| `wsl-smolvlm-profile-eager.log` | 3050 `--eager` | `:27-35` summary |
| `wsl-smolvlm-parity.log` | 3050 parity | `:25` `2 passed` |
| `ascend-npu-numerics-full.log` | 修复前整组 numerics（`0e0c97f`） | `:88` `3 failed, 8 passed`；maxdiff `:32`、`:55`、`:80` |
| `ascend-diag-bf16-greedy.log` | bf16 greedy 采样诊断 | `:161`、`:163`、`:165-168`、`:173-176`、`:185-186` |
| `ascend-diag-multiseq.log` | `current` vs `per_seq` vs `cumulative` 对照 | `:12-17`、`:20-25`、`:28-33` |
| `ascend-greedy-sampling.log` | 新单测（tie 50 次恒定等） | `:17` `3 passed, 1 skipped` |
| `ascend-npu-numerics-full-patched.log` | 修复后整组 numerics | `:15` `11 passed` |
| `ascend-smolvlm-parity-bf16-patched.log` | 修复后 bf16/fp32 | `:15` `2 passed` |
| `ascend-smolvlm-parity-fp32-patched.log` | 修复后 fp32/fp32 | `:15` `2 passed` |
| `ascend-layernorm-inplace-patched.log` | 修复后 layernorm | `:15` `12 passed` |
| `ascend-smolvlm-profile-stepa.log` | Step A（v2）OSL=32 profiling | `:30-38` summary |
| `ascend-diag-cpu-vs-device.log` | CPU vs device A/B + op_statistic | `:16`、`:20-25`、`:34`、`:38`、`:40-59` |
| `ascend-stepa-numerics.log` | Step A numerics（2 failed / 10 passed） | `:159` 561103；`:171` 汇总 |
| `ascend-stepa-parity-bf16.log` | Step A bf16/fp32 parity | `:15` `2 passed` |
| `ascend-a2-osl256-v1.log` | OSL=256，v1 | `:29-38` summary；`:33` decode tok/s；`:38` phase decode |
| `ascend-a2-osl256-v2.log` | OSL=256，v2 | `:29-38` summary；`:33` decode tok/s；`:38` phase decode |
| `ascend-diag-cpu-vs-device-b0.log` | B0 后的 A/B 复测 | `:15` mode B；`:19-20` mode A；`:23` 比值 |
| `ascend-b0-profile-osl32.log` | v2+B0 的 OSL=32 profiling | `:29-33` summary；`:37` phase decode |
| `ascend-b0-numerics.log` | B0 后 numerics | `:14` `12 passed` |
| `ascend-b0-parity-bf16.log` | B0 后 bf16 parity | `:14` `2 passed` |
| `ascend-b0-parity-fp32.log` | B0 后 fp32 parity | `:14` `2 passed` |
| `ascend-b0-layernorm.log` | B0 后 layernorm + multiseq | `:15` `20 passed` |
| `wsl-cuda-profile-graph.log` | 3050 + CUDA Graph profiling（父 `fa3c94d` / 子 `d3af617`） | `:1` 头部；`:25-35` summary |
| `wsl-cuda-profile-eager.log` | 3050 `--eager` profiling（同 commit） | `:1` 头部；`:25-35` summary |
| `wsl-cuda-diag-cpu-vs-device.log` | 3050 decode 诊断（同 commit） | `:1` 头部；`:16` mode B；`:24-25` mode A；`:31-37` device/launch；`:55-56` verdict |
| `wsl-cuda-parity.log` | 3050 SmolVLM parity 单跑（`fa3c94d` / `d3af617`） | `:1` 头部；`:23` `2 passed` |
| `wsl-cuda-greedy-sampling.log` | 3050 greedy 采样单测 | `:23` skip（无 mlx）；`:24` `3 passed, 1 skipped` |
| `wsl-cuda-full.log` | 3050 全量回归 | `:745-760` FAILED 清单；`:761` `16 failed / 432 passed / 37 skipped` |
| `ascend-c1-single-layer.log` | C1 单层图捕获（**仍在卡上、未取回 Mac**） | 未核对 |

**逐个数字 → 出处**

| 事实 | 来源 | 口径 |
|---|---|---|
| 环境（910B2 / CANN 9.3.0 / torch 2.11.0+cpu / post3 / transformers 5.15.0 / host 9dc20894648d） | `ascend-smolvlm-profile.log:1-5` | 实测 |
| `hbm total=62420 MiB`、`device_count 1` | `ascend-smolvlm-profile.log:15`、`:16` | 实测 |
| 环境自检 `VERDICT: GO` | `ascend-env.log:38` | 实测 |
| 昇腾 TTFT / total / tok/s / decode tok/s | `ascend-smolvlm-profile.log:31-34` | 实测（runs=5） |
| 昇腾 peak alloc / reserved | 同上 `:35` | 实测 |
| 昇腾 encode / connector / prefill / decode | 同上 `:36-39` | 实测 |
| 3050 同组数字 | `wsl-smolvlm-profile.log:27-35` | 实测（runs=5） |
| 3050 `--eager` decode 1511.427 / tok/s 20.51 / total 2328.451 | `wsl-smolvlm-profile-eager.log:35`、`:30`、`:28` | 实测 |
| 4.25 = 2.22 × 1.92（B0 前）/ 4.09 = 2.22 × 1.84（B0 后） | 1511.427/680.783、2895.324/1511.427、2784.041/1511.427 | 算式 |
| total 2.39× / TTFT 昇腾快 1.23× | 3545.503/1481.360、801.746/650.082 | 算式 |
| fp32/fp32 parity `2 passed` | `ascend-smolvlm-parity-fp32.log:16` | 实测 |
| bf16 P1 FAIL（index 1 分叉） | `ascend-smolvlm-parity.log:53`、`:41` | 实测 |
| GQA 3 passed（8 deselected） / layernorm 12 passed | `ascend-npu-numerics.log:16`、`ascend-layernorm-inplace.log:16` | 实测 |
| 修复前整组 numerics `3 failed / 8 passed`，maxdiff 2.3675310611724854 / 2.2647480964660645 / 1.037968397140503 | `ascend-npu-numerics-full.log:88`、`:32`、`:55`、`:80` | 实测（`0e0c97f`） |
| `current` 的 `zero_rows=92/20/4`、`cumulative` 的 maxdiff 4.77e-7/3.58e-7/1.79e-7 | `ascend-diag-multiseq.log:12`、`:20`、`:28`、`:16`、`:24`、`:32` | 实测 |
| 算子报错 `should be 0 in EOD scenario` | `ascend-diag-multiseq.log:14` | 实测输出 |
| `repeat=True/False` 逐位相同 | `ascend-diag-multiseq.log:12` 对 `:13`、`:16` 对 `:17` | 实测 |
| bf16 分叉步 top-2 两个 logit 都是 20.125（margin 0） | `ascend-diag-bf16-greedy.log:165` | 实测 |
| `sampled_not_argmax_steps=[10]`、5 次重复 `[3401,3265,3265,3265,3265]` | `ascend-diag-bf16-greedy.log:163`、`:168` | 实测 |
| argmax 三方一致（3265） | `ascend-diag-bf16-greedy.log:186` | 实测 |
| 修复后 numerics 11 passed / bf16 parity 2 passed / fp32 parity 2 passed / layernorm 12 passed / greedy 单测 3 passed+1 skipped | 见日志清单对应文件 `:15` / `:17` | 实测（卡上 apply patch） |
| Step A v2：decode 3006.307 ms、10.31 tok/s、peak 3621.4 MiB | `ascend-smolvlm-profile-stepa.log:33`、`:34`、`:38` | 实测（runs=5） |
| v2 fp32 不支持（561103，2 failed/10 passed） | `ascend-stepa-numerics.log:159`、`:171` | 实测 |
| 1848 device 事件/step、device 5.59 ms/step、A/B = 0.952 | `ascend-diag-cpu-vs-device.log:38`、`:34`、`:24` | 实测（8 步折算） |
| 51.2 µs CPU / 3.02 µs device per op | 94.595/1848、5.585/1848 | 算式 |
| OSL=256 每 token 95.43（v1）/ 95.98（v2） | 24335.328/255、24474.596/255 | 算式 |
| OSL=32 每 token 93.40（v1）/ 96.98（v2） | 2895.324/31、3006.307/31 | 算式 |
| 长度 ×8 每 token 只涨 2.2% | 95.43/93.40 − 1 | 算式 |
| 每层每步拷贝 ≈ 0.33 MB、32 层 ≈ 10.5 MB、≈110 MB/s | 256×5×64×2×2 B；×32；÷0.095 s | **推算** |
| B0 后 mode B median 93.126 ms（B0 前 99.406） | `ascend-diag-cpu-vs-device-b0.log:15`；`ascend-diag-cpu-vs-device.log:16` | 实测 |
| B0 后 A_enqueue 94.455 / 94.468、比值 1.014 | `ascend-diag-cpu-vs-device-b0.log:19`、`:20`、`:23` | 实测 |
| v2+B0 decode 2784.041 ms / 11.13 tok/s / total 3413.351 | `ascend-b0-profile-osl32.log:37`、`:32`、`:30` | 实测（runs=5） |
| 3050 graph：decode phase 681.051 / tok/s 45.52 / total 1484.714 / ttft 803.294 | `wsl-cuda-profile-graph.log:34`、`:29`、`:27`、`:26` | 实测（runs=5，`fa3c94d`） |
| 3050 `--eager`：decode phase 1507.553 / tok/s 20.56 / total 2316.724 | `wsl-cuda-profile-eager.log:34`、`:29`、`:27` | 实测（runs=5，`fa3c94d`） |
| 3050 每步 wall 21.968、device 21.964、占比 99.98%、事件 1018/步 | `wsl-cuda-diag-cpu-vs-device.log:16`、`:32`、`:34` | 实测 |
| 3050 `A_enqueue / B_median = 0.995`、`cudaGraphLaunch` 8 次 / 6.744 ms | 同上 `:56`、`:36` | 实测 |
| 昇腾 每步 device 5.561（`44.490/8`）、事件 1848/步、占比 6.0% | `ascend-diag-cpu-vs-device-b0.log:33`、`:37`、`:15` | 实测（分母见 §10.3 注） |
| 3.95× = 21.964/5.561；1.82× = 1848/1018；21.58 µs = 21.964/1018；3.01 µs = 5.561/1848 | 上述各行 | **算式** |
| 2.213× = 1507.553/681.051（同 commit）；4.24× = 93.126/21.968（诊断跨卡） | 上表两行；§3 的 2.22× 属早前批，不混算 | **算式** |
| 昇腾理论下界 5.56 ms/步 | 由 5.561 推 | **推算（未验证）** |
| WSL CUDA parity `2 passed` | `wsl-cuda-parity.log:23` | 实测（`fa3c94d`） |
| WSL greedy 单测 `3 passed, 1 skipped`（skip 无 mlx） | `wsl-cuda-greedy-sampling.log:24`、`:23` | 实测 |
| WSL 全量 `16 failed / 432 passed / 37 skipped` | `wsl-cuda-full.log:761`；清单 `:745-760` | 实测（`fa3c94d`） |
| A 类 6 条：`assert scheduled_seqs` ×2、residual NaN ×1、dynamo `disable` 属性 ×3 | `:350`、`:446`、`:632`、`:21`/`:32`/`:45` | 实测（测试基建） |
| B 类 10 条：config_class ×3、缺权重 ×1、缺 diffusers/lerobot ×4、talker 帧值 ×2 | `:92`、`:251`、`:459`/`:574`/`:606`、`:668`/`:702` | 实测（环境或既有问题） |
| −6.3%（99.406→93.126）、−3.84%（2895.324→2784.041）、B0 拿回 222.266 ms | 各自相减 | 算式 |
| 多序列 + decode 三条失败（commit 未标注） | `ascend-numerics.log:22-25` | 实测（无头部，commit 未知） |
| 3050 parity `2 passed` | `wsl-smolvlm-parity.log:25` | 实测 |
| ACL Graph API 存在、签名一致 | 第 4 节；卡上实测 | 实测（手工，未落日志） |
| IFA v2 decode maxdiff 0.000000 / 0.000134 / 0.000132 | 第 4 节；卡上实测 | 实测（手工，未落日志） |
| IFA v2 prefill 报 561103 | 第 4 节；卡上实测 | 实测（手工，未落日志） |
| `NPUGraph.update` 32 次 maxdiff 0.000000 | 第 4 节；卡上实测 | 实测（手工，未落日志） |
| host `copy_` 被烘死 / tensor `index_copy_` graph-safe | 第 4 节；卡上实测 | 实测（手工，未落日志） |
| GQA 不 repeat 4.96248 → repeat 0.00000 | 第 5.1 节；fp32、参考 SDPA | 实测（手工，未落日志） |
| fp16 P2 4.079834 → 0.027022；fp32 0.000015 | 第 5 节；3050 | 实测（手工，未落日志） |
| `float32 input_mutated=True maxdiff=0.80569` | 第 5.3 节；CPU/fp32 单测 | 实测（手工，未落日志） |
| `_repeat_kv` 注入位置 | `nanovllm_omni/backend/ascend_attention.py:182` | 代码 |
| fork 顶层 `import triton` | `third_party/nano-vllm/nanovllm/layers/attention.py:3` | 代码 |
| 工作量 2.5–4.5 人日 | 按第 4 节五条实测推 | **推算** |
