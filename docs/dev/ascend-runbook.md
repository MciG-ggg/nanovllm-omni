# 昇腾 910B 第三轨 runbook

本文件是 ADR 0028 的操作步骤。设计理由见 ADR 0013（backend 接缝）、
ADR 0014（双轨目标）与 ADR 0028（第三轨）。

## 1. 租机

- 单卡 910B（32 GB 或 64 GB），按小时计费。
- 镜像：CANN + PyTorch + `torch_npu` 已装好。**已实测组合见 §1.1，配套表目标值与镜像 tag 见 §2**（原先写的「版本 TBD」已被这两节取代）。
- 开工前先记录，结尾原样写进结果文档：

```bash
npu-smi info
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.version.cuda)"
python -c "import torch; print(torch.npu.is_available(), torch.npu.device_count())"
```

最后一行必须是 `True 1`。不是就停，先修环境。

### 1.1 昇腾 910B 环境要求与坑（2026-12-13 实测）

实测机器：1 × 910B2（65536 MB HBM，`npu-smi` 25.2.1）、Ubuntu 22.04.5 /
aarch64 / 21 核 / 2 TB 内存。

**已验证组合**：Python **3.12.16**（conda-forge）、torch **2.11.0+cpu**、
torch_npu **2.11.0.post3**、CANN **9.3.0**、transformers **5.15.0**。
§2 表里的 CANN 9.2.0 是配套表目标值；本机实际验证的是 9.3.0。

- **transformers 必须 5.15.0**（与 WSL 一致）。pip 默认装成 5.27.1 会报
  `Idefics3VisionConfig has no attribute vision_use_head`。
- **torch 必须用 `+cpu` 轮子**（`https://download.pytorch.org/whl/cpu` 的
  2.11.0）。PyPI 的 aarch64 torch 是带 CUDA 的构建，会拉 2 GB `nvidia-*`
  且缺 `libcudart.so.13`。
- **torchvision 必须用 `+cpu` 轮子**（同源的 0.26.0）。PyPI 的 CUDA 版在 NPU
  上报 `operator torchvision::nms does not exist`。
- **必须先 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`**，否则
  `import torch` 报 `Failed to load the backend extension: torch_npu`。
- **必须 `export HF_ENDPOINT=https://hf-mirror.com`**：该机直连
  huggingface.co:443 超时，hf-mirror 是本地服务。
- conda 官方源要接受 Anaconda 商业 ToS → 用
  `conda create -n nv python=3.12 --override-channels -c conda-forge`。
- **`triton-ascend` 当前无可用搭配**：PyPI 只到 3.2.0 且无 cp312；华为镜像的
  3.6.0.post2 缺 `triton_key`，而 `torch_npu/_inductor/codegen/common.py:22`
  硬 import 它。**NPU 默认禁 dynamo 是唯一可跑路径**，不是权宜。
  自检：`python -c "from triton.compiler.compiler import triton_key; print(triton_key())"`。
- **Python 只能 3.12**：父仓库 `pyproject.toml:13` 要求 `>=3.12`，子模块
  `third_party/nano-vllm/pyproject.toml:13` 要求 `>=3.10,<3.13`，交集只有 3.12。
  py3.13 装不上 fork；**不要为用 3.13 去放宽元数据**（需先在真机验证）。
- **`tools/` 下的脚本必须显式设置路径**：
  `export PYTHONPATH=$PWD:$PWD/third_party/nano-vllm`（例如
  `tools/bench_smolvlm_profile.py`）。
- fork 的 `attention.py:3` 顶层 `import triton` → **SmolVLM 在 NPU 上只能走
  `AscendAttention`**，没有 SDPA 回退路。

## 2. 开卡第一步：环境自检

实例起来后**先不装任何东西**，在仓库根目录跑：

```bash
python tools/probe_ascend_env.py
```

每行是 `[PASS]/[FAIL]/[WARN]/[UNKNOWN] 项目 actual=... expected=...`，末尾给
`VERDICT:` 和 `NEXT:`（下一条该执行的命令）。脚本**只诊断**：不 `pip install`、不改环境变量、
缺命令只降级不崩。退出码：`GO=0`、`GO-WITH-FALLBACK=2`、`NO-GO=1`。

### 目标版本组合

| 组件 | 目标 | 备选 |
|---|---|---|
| torch | `2.11.0` | — |
| torch_npu | `2.11.0.post3` | `2.11.0.post2` |
| CANN | `9.2.0` | `9.1.X` |
| Python | **`3.12`（本仓库唯一可用）** | — |

`torch 2.11.0 + torch_npu 2.11.0.post3 + CANN 9.2.0`（TorchNPU 产品版本 26.2.0）与
`torch_npu 2.11.0.post2 + CANN 9.1.X`（26.1.1）都是 `Ascend/pytorch` 版本配套表里的行
（Research 核验的快照：`compat.md:32`、`:37`）。

**torch 与 torch_npu 必须一起换**：2.11 的 `torch_npu` 要求 torch 2.11.0，把它装到
torch 2.10 的镜像上会版本不匹配。要换就两个一起换。

**Python 为什么只能是 3.12**——注意这**不是上游的限制**：

- 上游配套表支持的 Python 是 `3.10 / 3.11 / 3.12 / 3.13 / 3.14`（`compat.md:12`）。
- 但**本仓库**的父包要求 `requires-python = ">=3.12"`（`pyproject.toml:13`），
  子模块 fork 要求 `>=3.10,<3.13`（`third_party/nano-vllm/pyproject.toml:13`），
  **两者交集只有 3.12**：py3.13 装不上 fork，py3.11 装不上父包。
- 所以昇腾镜像必须选 **py3.12**，例如官方
  `ascendai/torch-npu:2.11.0.post3-cann9.2.0-910b-ubuntu22.04-py3.12`。
- fork 的 `<3.13` 上限**没有在 3.13 上验证过**。不要为了用 3.13 去放宽这个元数据——
  那等于把未验证的组合写成「声称支持」。真要上 3.13，先单独验、再单独改。

### `VERDICT` 三档的含义

- **`GO`**（退出码 0）：Python 3.12 + torch 2.11.0 + torch_npu 2.11.0.post3 + CANN 9.2.0
  就绪，且 NPU 上 `add` / `matmul` 真实通过。下一步跑 `tests/test_ascend_multiseq.py`。
- **`GO-WITH-FALLBACK`**（退出码 2）：能开工，但要先执行 `NEXT:` 那条命令。常见两种：
  CANN 9.2.0 但 torch 版本不对 → `pip install torch==2.11.0 torch_npu==2.11.0.post3`
  （两个一起换）；CANN 9.1.X → `torch_npu==2.11.0.post2`。
- **`NO-GO`**（退出码 1）：关键项失败，看 `NEXT:`。Python 不是 3.12 → 换解释器或走独立
  子集；`npu-smi` / 真实算子失败 → 先修驱动/固件；CANN 不是 9.x → 换镜像。

**`UNKNOWN` 不等于通过**：缺 `npu-smi`、读不到 `version.cfg`、pip 不通（离线环境）都会记
`UNKNOWN` 而不是 `PASS`。

### 不要直接 `uv sync`

`third_party/nano-vllm` 把 `torch>=2.4` 声明成硬依赖，直接 `uv sync` 会让 uv 从 PyPI 装
一个通用 torch 轮子，**覆盖镜像里配好的 NPU torch**，结果就是自检从 `GO` 变 `NO-GO`。

用其中一种：

```bash
uv sync --no-install-package torch      # 保留镜像里的 torch/torch_npu
# 或
pip install -e . --no-deps
```

然后**按自检结果**决定是否装 `torch` / `torch_npu`（见上面「目标版本组合」）。

### 真卡上实测过的算子语义（先读这篇）

开卡前先看 [`docs/perf/ascend-npu-2026-12-13.md`](../perf/ascend-npu-2026-12-13.md)，里面是 910B2 上的实测结论，至少包括：

- `npu_fusion_attention` 的 `sparse_mode` **不能**表达 causal（0–4 五档输出全等于全注意力）；
  必须显式传下三角 `atten_mask` + `sparse_mode=0`，且 `sparse_mode=2/3` 配 mask 会直接失败。
- 多序列 `actual_seq_qlen` / `actual_seq_kvlen` 末尾必须补 0（EOD）。
- 装环境的三个坑（conda ToS、aarch64 torch 带 CUDA、`set_env.sh`）与 HF 镜像。

### 交叉引用：chunked prefill 的数不能套到昇腾上

`docs/perf/cuda-chunked-prefill-2026-12-13.md` 里的 `TTFT ≈ 16.9 × chunks − 4.6 ms`
**只在「600 token + RTX 3050 + SDPA 回退（无 flash-attn）」下成立**。昇腾上要重新量：
换了硬件、换了 attention 路径，斜率和截距都会变，不能引用 3050 的数。

## 3. 环境

```bash
git clone <repo> nanovllm-omni && cd nanovllm-omni
git submodule update --init --recursive
uv sync --no-install-package torch    # 见 §2：直接 uv sync 会覆盖镜像里的 NPU torch
```

- **不要装 `.[cuda]`**：它拉的是 triton / flash-attn 的 CUDA 轮子。
- `torch_npu` 按镜像已有版本手动安装，不要用 pip 覆盖镜像里的 torch（为什么、以及正确命令见 §2）。
- 仓库目前没有 `npu` extra；是否新增等首次实验后再定（ADR 0028）。

## 4. 权重

```bash
hf download jingyaogong/minimind-3o --local-dir "$HOME/minimind-3o"
```

- 第三轨只跑 thinker，不需要 Mimi / code2wav 权重。
- 记录权重路径与 `du -sh`，结果文档要写。

## 5. 跑 bench

里程碑 (1) 用 thinker bundle 路径（默认 `--pipeline thinker`）：

```bash
python -m nanovllm_omni.bench time \
  --pipeline thinker \
  --model "$HOME/minimind-3o" \
  --device npu \
  --prompts short_01,medium_01,system_01 \
  --max-tokens 16 \
  --runs 20 --warmup 3 \
  --out docs/perf/minimind-thinker-ascend-$(date +%F).csv
```

- `--device npu` 要求 `torch.npu` 可用；`load_minimind_omni_bundle` 会把它透传。
- **不要用 `bench_minimind` 入口**：它把非 CUDA 主机判成 `"cpu"` 并短路写零行
  （`nanovllm_omni/bench/bench_minimind.py:144-152`）。
- **不要用 `--pipeline full`**：它按 `device.startswith("cuda")` 选 dtype，
  `npu` 会落到 `float32`（`nanovllm_omni/bench/__main__.py:102, 201-207`）。
  里程碑 (1) 只测 thinker；full 路径的 dtype 与 talker 支持另算。
- 采样配置固定 `temperature=0.7`、`top_p=0.9`、`seed=42`；改了就写进结果文档。

## 6. 产物回收

每次实验必须留下：

- 结果文档 `docs/perf/minimind-thinker-ascend-<date>.md`，写清：硬件、驱动 /
  CANN / torch / torch_npu 版本、代码 commit、输入、采样配置、runs、warmup、
  wall、显存、阶段分解、限制。
- 原始 CSV、stdout 日志、`npu-smi info` 输出（本地产物，不进版本控制）。
- 若接了 profiler：trace 文件路径与体积。
- 与 3050 的数字只并列，不做跨机相减（ADR 0014）；精度不同也要写明。

## 7. 常见故障

环境安装类故障（conda ToS、torch/torchvision 轮子、`set_env.sh`、
HF 镜像、`triton-ascend`）见 §1.1。以下是首次实验后仍需回填的运行时故障：

- `torch.npu.is_available()` 为 False（驱动 / CANN 版本不匹配）。
- `hccl` 初始化失败。
- 显存不足（`num_blocks` 显式值调小）。
- `import triton` 失败或 triton-ascend 与 fork kernel 不兼容。
