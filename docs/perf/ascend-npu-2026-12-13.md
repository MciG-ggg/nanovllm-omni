# 昇腾 910B 真卡实测：环境、npu_fusion_attention 语义与四个模型族状态（2026-12-13）

一句话：真卡上测出两件事——**① `npu_fusion_attention` 在 TND 布局下 `sparse_mode` 不能表达
causal**，当前 Ascend 轨的 prefill 因此算的是**非因果注意力**（输出错误）；**② 多序列时
`actual_seq_qlen`/`actual_seq_kvlen` 末尾必须补 0（EOD 标记）**，否则算子直接报错。这两条是
「代码能跑通」和「数值正确」之间的分界。

## 1. 环境（实测）

| 项 | 值 |
|---|---|
| 主机 | `root@223.92.35.253:40004`（远程容器） |
| 系统 | Ubuntu 22.04.5，aarch64，21 核，2 TB 内存 |
| 卡 | 1 × **910B2**，65536 MB HBM，`npu-smi` 25.2.1，健康，42 °C |
| CANN | **9.3.0** |
| Python | **3.12.16**（conda-forge，env 名 `nv`） |
| torch | **2.11.0+cpu** |
| torch_npu | **2.11.0.post3** |
| 可用性 | `npu_available=True`，已在卡上跑通 matmul |

**出处**：Chief 在 910B 容器上的实测（命令与输出见群记录）。**本轮没有把这些命令落成
`.bench/` 日志**，所以本文的「实测」都以「卡上跑过、输出在群记录」为准；本节之后凡是标
「实测」的条目同此。

## 2. 装环境的三个坑（实测，别人复现一定会撞）

1. **conda 官方源要接受 Anaconda 商业 ToS** → 改用
   `conda create --override-channels -c conda-forge`。
2. **PyPI 的 aarch64 torch 是带 CUDA 的构建**：会拉约 2 GB `nvidia-*` 依赖，而且缺
   `libcudart.so.13` 直接 import 失败。Ascend 上必须用
   `https://download.pytorch.org/whl/cpu` 的 **`+cpu` 轮子**。
3. **`npu-smi` 要先 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`**，否则命令不在 PATH。

## 3. HuggingFace 走镜像（实测）

这台机器（国内出口）**直连 `huggingface.co:443` 超时**；`hf-mirror.com` 是本地服务
（`url_effective` 仍停在 `hf-mirror.com`，HTTP 200）。所以在昇腾机上必须：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 4. `npu_fusion_attention` 的正确用法（本轮最重要）

### 4.1 `sparse_mode` 在 TND 布局下不能表达 causal（实测）

`sparse_mode` 取 `0 / 1 / 2 / 3 / 4` 五档，**输出完全相同**，而且都**精确等于 SDPA 的
全注意力（非因果）**：

- 对 SDPA 全注意力：`diff_full = 0.00000`
- 对 SDPA 因果：`diff_causal = 3.1448`（fp32）

也就是说 `sparse_mode=3`（我们代码里以为的 causal）**根本没生效**。`gen_mask_parallel=False`
也一样，仍是全注意力。

### 4.2 唯一正确的方式：显式下三角 `atten_mask` + `sparse_mode=0`（实测）

```python
L = q.shape[0]                     # 单序列
mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=q.device), diagonal=1)  # True = 遮蔽
out = torch_npu.npu_fusion_attention(
    q, k, v, H, "TND",
    scale=D ** -0.5, keep_prob=1.0,
    actual_seq_qlen=[L], actual_seq_kvlen=[L],
    sparse_mode=0, atten_mask=mask, gen_mask_parallel=False,
)[0]
```

对 SDPA 因果：**`diff_causal = 0.00000`（精确相等）**。

**注意**：`sparse_mode=2` 或 `3` 再配显式 mask 会**直接 FAIL**
（`FlashAttentionKernelNpuOpApi` 报错）。所以只能用 `sparse_mode=0`。

### 4.3 多序列：`actual_seq_qlen` 末尾必须补 0（EOD，实测）

| 传入 | 结果 |
|---|---|
| `[27, 23]` | **FAIL**（EOD 报错） |
| `[27, 23, 0]` | OK |
| `[0, 27, 50]` | OK |
| `[27, 50]`（累积形式） | OK |
| `[27]`（单序列） | OK |

### 4.4 参数类型（实测）

`actual_seq_qlen` / `actual_seq_kvlen` 的签名类型是 **`int[]?`**，必须传 **python list**；
传 tensor 会 cast error。我们现在的代码传 list，是对的，**不要改成 tensor**。

## 5. 由此看出的两个真缺陷（代码行号）

**缺陷 1：prefill 算的是非因果注意力。**

`nanovllm_omni/backend/ascend_attention.py:152-164` 的调用是：

```python
output = torch_npu.npu_fusion_attention(
    q, k, v, num_heads, "TND",
    scale=scale, keep_prob=1.0,
    actual_seq_qlen=q_lens, actual_seq_kvlen=kv_lens,
    sparse_mode=3 if causal else 0,
)
```

**没有 `atten_mask`**。按第 4.1 节的实测，这在 CANN 9.3 的 TND 路径下等于全注意力——
**prefill 的输出是错误的**，不是精度问题。

**缺陷 2：多序列没补 EOD 尾 0。**

`:230-231` 用 `_diffs(cu_q)` / `_diffs(cu_k)` 得到每条序列长度：

```python
q_lens = _diffs(cu_q)
kv_lens = _diffs(cu_k)
```

按 4.3 节，多序列必须补一个尾 0，否则算子直接报错。

**另外两处相关现状**：

- `:233-234` 对 `q_lens != kv_lens` 直接 `NotImplementedError("chunked prefill is not wired on Ascend")`
  ——chunked prefill 在 Ascend 轨还没接线。
- decode 路径 `:308-316` 用 `causal=False`（即 `sparse_mode=0`）。decode 是 `q_len=1`
  看全前缀，**是否该传 `[1, kv_len]` 的全 False mask 还没验**。
- `capabilities.varlen` **仍是 `False`**（`nanovllm_omni/backend/ascend_backend.py:41`），
  在真卡数值对齐真的通过之前**不翻**。

## 6. 判据的边界：`diff=0.00000` 不等于「数值已对齐」

`diff_causal = 0.00000` 只证明**单序列 + fp32 + 整段 prefill** 这一种组合。
以下三项都**没有验**：

- bf16（我们跑模型用的是 bf16，判据要换成相对误差）
- 多序列（尤其 `q_len != kv_len`）
- decode（`q_len=1`）

所以本文只能说「单序列 fp32 下与 SDPA 因果精确相等」，**不能说这条轨的数值已经对齐**。
跨厂商也不做逐位 parity——ADR 0028:80 已定。

## 7. `triton-ascend`：当前没有可验证的搭配（Code 核实）

（本节提到的 `triton/…`、`torch_npu/…` 路径都是**安装包内部路径**，不是本仓库文件；本节内容由 Code 在包内查证，本文未在真卡上复现。）

- PyPI `triton-ascend` 最新 3.2.0 **只有 cp39/310/311 wheel，没有 cp312**（py3.12 上装不上）。
- 华为镜像有 cp312 + aarch64 的 `3.6.0` / `3.6.0.post2`，但两者的
  `triton/compiler/compiler.py` **都没有 `triton_key`**（只在 `triton/runtime/cache.py:272`）。
- 而 `torch_npu 2.11.0.post3` 的 `torch_npu/_inductor/codegen/common.py:22` 与 `triton.py:503`
  **硬 import** `triton.compiler.compiler.triton_key` → 这是 `ImportError`，不在
  `except ModuleNotFoundError` 的兜底范围内。
- 该 wheel 的 METADATA 还声明 `Requires-Dist: triton==3.6.0`，直接装会和 stock triton
  抢同一个 `triton/` 命名空间。

**结论**：当前没有可验证的搭配，**NPU 默认禁 dynamo 不是权宜，而是唯一可跑路径**
（实现见 `nanovllm_omni/backend/device.py:28` 的 `disable_dynamo_for_device()`，在
`TorchBackend.make_stage_runner` 与 `AscendBackend.make_stage_runner` 里、fork import 之前调用）。

以后要开 inductor，先跑这条自检，成功再谈：

```bash
python -c "from triton.compiler.compiler import triton_key; print(triton_key())"
```

不要装 PyPI 的 3.2.0（CANN 8.5 / torch 2.6 线，且无 cp312）。

## 8. 四个模型族的状态

| 模型 | 入口 | 当前卡在哪 | 预估工作量（**推算**） |
|---|---|---|---|
| **minimind_omni** | thinker-only 可行 | 端到端跑不通：`nanovllm_omni/models/minimind_omni/talker_stage.py:116` 对 `backend="ascend"` 直接 `ValueError: no MiniMind talker runner`。thinker 侧 `stage_runner.py:164` 只允许 `torch/mlx`，要加 `ascend`（逻辑本来就是 `backend != "mlx"` 走混批，和 torch 同路） | thinker 探针 **0.5 天**；talker 是新 runner + attention/KV，**另算 2–3 天** |
| **smolvlm** | 文本 decoder | `nanovllm_omni/models/smolvlm/smolvlm.py:51/90` 硬用 fork 的 `Attention`，没有 `attention_cls` 接缝 → NPU 上必然撞 triton。需要把这个接缝从 `SmolVLMForConditionalGeneration` 一路传到 `SmolLM2Attention`，再用 `AscendBackend` 绑 `AscendAttention` | **0.5–1 天** + 真卡数值对齐 |
| **smolvla** | lerobot `vlm_with_expert` | **不用 fork attention**，主要工作是 `device="npu"` 贯通、确认 lerobot 选的是 SDPA/eager 而不是 flash-attn；`compile_flow` 默认 `False`（`action_stage.py:38`），不编译就绕开 triton（`:174` 有 `compile_flow=bool(extra.get(...))`） | **0.5–1 天** 验证，风险在 lerobot 内部算子覆盖 |
| **sd_turbo** | 纯 diffusers/torch | `stage.py:223` `target_device = device or "cuda"`，传 `--device npu` 即可；前提是 fp16 UNet/VAE 算子在 NPU 上可用 | **0.5 天** 验证，风险是 fp16 op 覆盖与 `torch.randn(device="npu")` |

**共同前置**：`nanovllm_omni/config/params.py:6-18` 的 `_default_device()` 只认 `cuda` / `cpu`，
所以上面三条非 `AscendBackend` 的路径目前都必须显式 `--device npu`。

## 9. 已经实测到哪一步

minimind-3o 在 NPU 上**能加载、能完成 dist、能分配 KV、能进到 attention kernel**，
然后停在上面第 5 节的算子调用上。也就是说**加载 / dist / KV 分配 / 进入 attention 这条路已经通了**，
剩下的错是算子语义，不是环境。

## 10. 范围：ADR 的承诺 vs 用户的新要求

| 来源 | 承诺范围 |
|---|---|
| ADR 0028 边界（`docs/adr/0028-ascend-third-track.md:84-85`） | **只承诺 MiniMind thinker**；talker、code2wav、SmolVLM、SD-Turbo、SmolVLA **不在范围** |
| 用户 2026-12-13 的要求 | 四个族（minimind_omni / smolvlm / smolvla / sd_turbo）**全跑通** |

这是**范围扩张**：上表第 8 节四行里，**没有一行是已完成**，全部处于「可行路径已定、工作未做」。
ADR 0028 的边界文字在四族跑通之前仍然准确，改 ADR 要等真做完（另开一笔）。

## 11. 未验证

- **bf16 数值**：`diff=0.00000` 是 fp32 单序列的结果，bf16 判据要重定。
- **多序列因果**：`q_lens ≠ kv_lens` 时的**显式 mask 怎么表达**还没解——docstring 说 varlen
  只支持 SS 格式（`maxSq` × `maxSkv`），多条不等长序列如何用一个 mask 表达没验。
  如果无法表达，就得改用逐序列调用或退回 SDPA，不能硬凑。
- **decode（q_len=1）**：`sparse_mode=0` + `causal=False` 是否等价于「看全前缀」还没验。
- **整段 prefill 的 bf16 与多序列组合**：没测。
- **本文没有 `.bench/` 日志**：所有实测都在远程容器上手工跑，输出只留在群记录里。
- **全量回归数字**（父 `297a305` / 子模块 `6766984`）来自 Code 的报告，本文未复核。

## 12. 证据索引

| 事实 | 来源 | 口径 |
|---|---|---|
| 1×910B2 / 65536 MB HBM / CANN 9.3.0 / py3.12.16 / torch 2.11.0+cpu / torch_npu post3 | Chief 在容器上的实测 | 实测（无落盘日志） |
| conda ToS / aarch64 torch 带 CUDA / `set_env.sh` 三个坑 | 同上 | 实测 |
| `huggingface.co` 超时、`hf-mirror.com` 200 | 同上 | 实测 |
| `sparse_mode` 0–4 输出全同、`diff_full=0.00000` / `diff_causal=3.1448` | 同上（fp32） | 实测 |
| 显式下三角 mask + `sparse_mode=0` → `diff_causal=0.00000` | 同上（fp32） | 实测 |
| `sparse_mode=2/3` + mask → FAIL | 同上 | 实测 |
| EOD：`[27,23]` FAIL、`[27,23,0]` OK、`[0,27,50]` OK、`[27,50]` OK、`[27]` OK | 同上 | 实测 |
| `actual_seq_qlen` 必须是 python list | 同上（签名 `int[]?`） | 实测 |
| 当前调用无 `atten_mask`、`sparse_mode=3 if causal else 0` | `nanovllm_omni/backend/ascend_attention.py:152-164` | 代码 |
| 多序列用 `_diffs` 未补尾 0 | `ascend_attention.py:230-231` | 代码 |
| chunked prefill 未接线（`q_lens != kv_lens` 抛错） | `ascend_attention.py:233-234` | 代码 |
| decode 走 `causal=False` | `ascend_attention.py:308-316` | 代码 |
| `capabilities.varlen = False` | `nanovllm_omni/backend/ascend_backend.py:41` | 代码 |
| `triton-ascend` 无 cp312 / 缺 `triton_key` / 硬 import | Code 核实（PyPI + 华为镜像 + torch_npu 源码） | 实测（包内检查） |
| 禁 dynamo 的实现位置 | `nanovllm_omni/backend/device.py:28` | 代码 |
| 四族卡点与工作量 | 代码位置见第 8 节；工作量是推算 | 代码 + **推算** |
| ADR 承诺范围 | `docs/adr/0028-ascend-third-track.md:84-85` | 文档 |
