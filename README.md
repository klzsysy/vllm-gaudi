# vllm-gaudi（Intel® Gaudi® 2 维护与优化分支）

基于上游 [vllm-project/vllm-gaudi](https://github.com/vllm-project/vllm-gaudi)（`v0.33.0.dev0`，基线 `90f4499`）维护的 **vLLM Hardware Plugin**。

> 上游 `vllm-gaudi` 自 `v0.33.0` 起仅官方支持 Gaudi 3（要求 Habana `1.24.3` + PyTorch `2.14.1`）。本分支面向 **Intel Gaudi 2（Habana `1.24.2` + PyTorch `2.13.0`）** 持续维护，并在**无需 fork 上游 `vllm`** 的前提下，完整实现了 **`Qwen/Qwen4-35B-A3B`** 原生 HPU 适配、**20 枚 Gaudi 2 TPC-C 定制算子**、安全 FP8 离线量化与单卡原生 **1M 上下文**推理优化。

- **预构建 Docker 镜像**：`docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2`（同步打标 `:latest`）
- **许可证**：Apache-2.0（与上游 `vllm-gaudi` 一致）

---

## 目录

1. [兼容矩阵](#1-兼容矩阵)
2. [主要改动（相对上游 `vllm-gaudi`）](#2-主要改动相对上游-vllm-gaudi)
3. [BF16 → Gaudi 2 Safe FP8 模型转换](#3-bf16--gaudi-2-safe-fp8-模型转换)
4. [运行方式一：源码运行模式（及与 `vllm` 配合机制）](#4-运行方式一源码运行模式及与-vllm-配合机制)
5. [运行方式二：Docker Compose 快速启动](#5-运行方式二docker-compose-快速启动)
6. [接口验证与常用环境变量](#6-接口验证与常用环境变量)
7. [同步上游 `vllm` 与单元测试](#7-同步上游-vllm-与单元测试)

---

## 1. 兼容矩阵

| 组件 | 推荐 / 已验证版本 | 说明 |
|---|---|---|
| **硬件加速器** | Intel® Gaudi® 2（**HL-225 96 GiB HBM2E** 实机全量验证） | TPC-C 算子以 `-march=gaudi2` 编译；设置 `VLLM_QWEN4_DISABLE_TPC=1` 可平滑回退至编译态 PyTorch |
| **Habana 软件栈** | **`1.24.2-481`** | 宿主机驱动 / `habanalabs-*` / `habana-torch-plugin` 需匹配 `1.24.2` |
| **PyTorch** | **`2.13.0`**（Habana `ptfork`，`2.13.0a0+git2469d18`） | 不可被 `pip` 覆盖为 CUDA / 社区 CPU 版 PyTorch |
| **上游 `vLLM`** | `vllm-project/vllm` **`937ab3837e9b19af5e79681c800e3c2edd3920e5`**（`0.33.0.dev0+empty`） | **无需 fork**，以 `VLLM_TARGET_DEVICE=empty` 安装；包含 Qwen4 MoE（`#71659`）与原生 `qwen4` tool/reasoning parser |
| **Python** | Docker（Ubuntu 24.04）：**3.12**（原生支持）<br>裸机（Ubuntu 22.04）：**3.10**（需安装内置兼容垫片） | Python 3.10 运行一次 `python tools/install_py310_compat.py` 即可补齐 `typing.Self` / `enum.StrEnum` / `datetime.UTC` / `tomllib` / `asyncio.timeout` |
| **关键 Python 依赖** | `transformers<5.21`（实测 `5.20.2`）、`fastapi<0.163`（实测 `0.136.3`）、`torchaudio==2.11.0`（CPU wheel，`--no-deps`） | 由 `requirements.txt` 约束；`torchaudio` 无 2.11 之后版本 |
| **已验证模型能力** | `Qwen/Qwen4-35B-A3B`（BF16 & Safe FP8） | 多模态视觉（VLM）、纯文本（`--language-model-only`）、Tool Calling（`qwen4`）、Reasoning（`qwen4`）、1-layer MTP 投机解码（`K=0/1/2`）、`/v1/chat/completions` & `/v1/responses`、原生 **1M（1,048,576）** 上下文 |
| **其他模型** | 沿用上游 `vllm-gaudi` 全部 HPU 模型注册与算子 | 可直接 `vllm serve <model>` 启动 |

### 已知限制与默认行为
- **Prefix Caching 默认策略**：`examples/serve_qwen4_35b_a3b_gaudi2.sh` 在 `MAX_MODEL_LEN > 262144` 时默认关闭 `--enable-prefix-caching`（使用紧凑 GDN 状态以满足单卡 1M HBM 容量）；`<= 262144` 时默认开启。可通过 `ENABLE_PREFIX_CACHING=0|1` 显式覆盖。
- **FP8 QSA Prefill 上限**：瞬态 FP8 `FusedSDPA` 默认启用至 `6144` 个 KV 块（`768K` tokens，由 `VLLM_QWEN4_PREFILL_FP8_QSA_MAX_BLOCKS` 控制），超过 `768K` 自动平滑回退至 BF16（已验证 `802,816` tokens 零 OOM）；持久化 KV Cache 始终为无损 BF16。
- **高并发超长上下文混跑**：并发 `>= 64K` Prefill 与活跃 Decode 混跑时，当前调度会先执行完整 `8192`-token prefill chunk 再执行 decode step，可能拉高并发 decode 单步延迟；对延迟敏感场景可适当调低 `MAX_NUM_BATCHED_TOKENS`（如 `4096`）。

---

## 2. 主要改动（相对上游 `vllm-gaudi`）

相对上游基线 `90f4499`，本分支（已合并 `feat/gaudi2-qwen4-35b-a3b`）包含以下核心增强：

### 2.1 原生 HPU `Qwen4-35B-A3B` 模型与 MTP 投机解码
- 在 `vllm_gaudi/models/qwen4_moe.py` 实现自包含 HPU 版本，覆写注册 `Qwen4MoeForConditionalGeneration`、`Qwen4ExpForConditionalGeneration`、`Qwen4ExpForCausalLM`、`Qwen4MoeMTP`、`Qwen4ExpMTP`，完全绕开上游依赖 CUDA Triton / CuTe-DSL / FlashInfer / ROCm 的路径。
- 完整支持 4-stream **HyperConnections**（`GatedResidual`）、Layer 1 **PLE / Engram** N-gram 查表（`VLLM_QWEN4_PLE_MODE=auto|hbm|cpu|disk`）、30 层 **GDN** 线性注意力、10 层 **QSA** Top-512 稀疏注意力（含紧凑分页压缩 Key 缓存）、**256-Expert MoE**、Vision Encoder 与 **1-layer MTP** 投机解码（精确按 token 回滚 GDN / PLE / QSA 状态）。

### 2.2 Gaudi 2 Safe Per-Channel FP8 与端上 HBM PLE
- 针对 Gaudi 2 E4M3 硬件上限 `240.0`（`0x78..0x7F` 与 `0xF8..0xFF` 为 NaN 编码），统一采用 **`FP8_MAX = 224.0`（幅值字节 `<= 0x76`）** 逐通道量化，并在转换与校验阶段逐字节检查零 NaN。
- 默认 `moe_lmhead` 方案量化 256E MoE 与 `lm_head`，保持小投影层 BF16 以规避动态量化开销；开启 `--quantize-ple` 后将 128 个 PLE 分片由 `38.15 GiB` 压缩至 `19.07 GiB` 驻留 HBM，**单卡 Host RAM 占用降至 `~7.4 GiB`**。

### 2.3 20 枚 Gaudi 2 TPC-C 定制内核（单文件代理库）
- 源码位于 `vllm_gaudi/ops/hpu_qwen4_tpc/`，由 `tools/build_qwen4_tpc.py` 自动编译并生成单文件代理库 `build/hpu/libvllm_qwen4_tpc_bundle.so`（保持 `GC_KERNEL_PATH` 为单个常规文件，完整兼容 `PT_HPU_RECIPE_CACHE_CONFIG` 磁盘持久化 Recipe 缓存）。
- 所有 `VLM > 16 KiB` 内核严格采用 **0-LUT** 设计，规避 Gaudi 2 Synapse DFA `synStatus 31`：
  - **MoE（6 枚）**：`vllm_moe_fp8_w13_silu`、`vllm_moe_fp8_w2_reduce`（`T<=128` 零拷贝流式 FP8）、`vllm_moe_router_topk8`、`vllm_moe_silu_mul_quant`、`vllm_moe_bin_pack`、`vllm_moe_unpermute_reduce`
  - **QSA（5 枚）**：`vllm_qsa_compress`（Layout-B 压缩）、`vllm_qsa_idx_s1/s2`（Decode 2 阶段精确 Top-512）、`vllm_qsa_prefill_score_topk`、**`vllm_qsa_prefill_topk_summed`（Kernel #20，4× 更小求和打分 + 位掩码/边界剪枝）**
  - **GDN（3 枚）**：`vllm_gdn_conv_silu`、`vllm_gdn_rec_norm`（FP32）、`vllm_gdn_rec_norm_bf16`
  - **HyperConnection（2 枚）**：`vllm_hc_combine_rmsnorm`、`vllm_hc_gate_mix`
  - **PLE（2 枚）**：`vllm_ple_lookup_fp8`、`vllm_ple_dilated_conv_silu`
  - **通用（2 枚）**：`vllm_qk_norm_rope`、`vllm_quant_fp8`

### 2.4 Prefill、Decode 与并发全栈优化
- **Prefill**：
  - 零同步排序鸽巢 3D FP8 MoE（`VLLM_QWEN4_MOE_SORT_PIGEONHOLE=1`，覆盖 `T <= 16384`，`chunk_tiles=768`，保留无损 per-channel `scale_inv`，并消除旧版 `moe_bin_pack` 行边界问题）。
  - QSA Prefill 瞬态原生 FP8 `FusedSDPA` + 单张量 K/V 顺序静态编译 KV 桶量化（`<= 768K`；持久化 KV 保持 BF16）+ 双层自适应 `t_q=32/16` Tile-Union 稀疏 GQA（覆盖至 1M）。
  - `GDN in_proj_qkvz` 与 `QSA qkv_proj` 双精度标量 FP8 预填充（`T >= 1024`，Decode 保持 BF16）。
  - 16H 去重 + 外提 `exp`/输出的 `tc=128` Rec2×2 FP32-state GDN Prefill、原生 `rms_norm_fast` GDN Norm（`rows >= 4096`）、行主序零转置 `causal_conv1d + SiLU`、纯 PyTorch SRAM 融合 HyperConnection（`T > 256`）、单调等价 `topk → softmax` MoE 路由。
- **Decode 与调度**：
  - 零拷贝 TPC-C FP8 MoE 上限提升至 `T = 128`，消除高并发 Decode 带宽悬崖。
  - 启用 `async_scheduling` + `async_spec_decode`（`K=2`）、单图融合 MTP 草案器、融合贪心 / 非贪心 Top-K/Top-P 拒绝采样、全上下文共享单张固定宽度 Decode QSA 图。
  - `VLLM_HPU_MIN_PREFILL_CHUNK=2048` 防止并发碎块 prefill；`VLLM_HPU_DROP_WEIGHT_PAGE_CACHE=1` 主动 `posix_fadvise(DONTNEED)` 释放权重页缓存，防止磁盘 Recipe 缓存被驱逐。

### 2.5 配套运维与打包工具
- `examples/convert_qwen4_gaudi2_fp8.py`：离线 BF16 → Gaudi 2 Safe FP8 转换与校验脚本（支持分片 / 单文件、原子落盘、`--verify` / `--verify-only`）。
- `examples/serve_qwen4_35b_a3b_gaudi2.sh`：单卡 Gaudi 2 可移植启动脚本。
- `examples/qwen4_service.sh`：后台服务控制器（`start / stop / restart / status / logs / warmup`，支持 `.qwen4.env`）。
- `examples/warmup_qwen4_server.py`：面向持久化 Recipe 缓存的轻量预热脚本（prompt 桶、贪心/非贪心并发 Decode、交错 Prefill、Vision）。
- `tools/install_py310_compat.py`：Python 3.10 裸机环境兼容垫片安装器。
- `Dockerfile.gaudi2` / `docker-compose.yml`：开箱即用的容器构建与部署编排（预编译全部 20 枚 TPC-C 内核，默认 `/dev/accel` 直通，免装 `habana-container-runtime`）。

### 2.6 单卡 HL-225 参考表现（`Qwen4-35B-A3B-Gaudi2-FP8`，MTP `K=2`，1M 上下文）
- **显存 / 内存**：HBM 权重 `56.16 GiB`（含 `19.07 GiB` FP8 PLE + `0.85 GiB` MTP），KV 缓存容量 `1,364,288 tokens`（`1.30× @ 1M`），Host RAM `~7.4–7.6 GiB`。
- **预热 Prefill（`C=1`，HTTP SSE）**：`4K: 13,477` | `8K: 14,657` | `16K: 13,699` | `32K: 12,034` | `64K: 10,862` | `128K: 10,046` | `256K: 9,177` | `512K: 8,172 tok/s`（135K / 534K NIAH 100% 召回）。
- **BS=1 Decode（HTTP SSE）**：Code 贪心 `182.2 tok/s` | Prose 贪心 `151.5 tok/s` | Prose 非贪心（`temp=1.0, top_k=20, top_p=0.95`）`134.4 tok/s`。
- **离线纯 Decode**：`BS=1: 185.8 tok/s` | `BS=8: 507.0 tok/s`（贪心）。

---

## 3. BF16 → Gaudi 2 Safe FP8 模型转换

原版无损 BF16 `Qwen/Qwen4-35B-A3B` 约 `105.84 GiB`（33 分片）。使用 [`examples/convert_qwen4_gaudi2_fp8.py`](examples/convert_qwen4_gaudi2_fp8.py) 离线转换为 **Gaudi 2 Safe FP8**（约 `55.7 GiB`）后，即可在单卡 96 GiB 上启用 HBM PLE + MTP `K=2` + 原生 1M 上下文。

**转换过程纯 CPU 多线程执行，不需要 HPU 设备**（仅需 `torch` 与 `safetensors`）。

### 推荐转换命令（单卡 1M 上下文）

`--input-dir` 与 `--output-dir` **均可省略**：
- `--input-dir` 为空时，自动在 `$HF_HOME`（默认 `~/.cache/huggingface/`）中查找 `Qwen/Qwen4-35B-A3B`（兼容标准 Hub 缓存 `hub/models--Qwen--Qwen4-35B-A3B/snapshots/<rev>` 的符号链接与 `hfd.sh --local-dir` 直接下载目录）；找不到时会报错并提示使用 `hfd.sh` 下载。
- `--output-dir` 为空时，默认输出到 `~/.cache/huggingface/Qwen4-35B-A3B-Gaudi2-FP8`。

```bash
# 方式 1：省略路径，自动从 ~/.cache/huggingface/ 查找并输出到 ~/.cache/huggingface/Qwen4-35B-A3B-Gaudi2-FP8
python3 examples/convert_qwen4_gaudi2_fp8.py \
  --quantize-ple \
  --verify

# 方式 2：显式指定输入与输出目录
python3 examples/convert_qwen4_gaudi2_fp8.py \
  --input-dir /path/to/Qwen4-35B-A3B \
  --output-dir /path/to/Qwen4-35B-A3B-Gaudi2-FP8 \
  --scheme moe_lmhead \
  --quantize-ple \
  --workers 8 \
  --verify
```

如果本地尚未下载 BF16 权重，可使用 `hfd.sh` 下载到默认缓存目录：

```bash
wget https://hf-mirror.com/hfd/hfd.sh && chmod +x hfd.sh
./hfd.sh Qwen/Qwen4-35B-A3B --local-dir ~/.cache/huggingface/Qwen4-35B-A3B
```

### 仅校验已转换的模型权重

```bash
python3 examples/convert_qwen4_gaudi2_fp8.py \
  --output-dir /path/to/Qwen4-35B-A3B-Gaudi2-FP8 \
  --verify-only
```

### 使用 Docker 一键转换（宿主机无需配 Python 环境）

`MODEL_ROOT` 与 `OUTPUT_DIR` **均可留空**：留空时自动从 `~/.cache/huggingface/` 查找 BF16 权重（找不到报错并提示 `hfd.sh` 下载命令），输出到 `~/.cache/huggingface/Qwen4-35B-A3B-Gaudi2-FP8`。

```bash
# 留空自动使用 ~/.cache/huggingface/
docker compose --profile convert run --rm convert

# 或显式指定 BF16 输入目录与 FP8 输出目录
MODEL_ROOT=/path/to/Qwen4-35B-A3B \
OUTPUT_DIR=/path/to/Qwen4-35B-A3B-Gaudi2-FP8 \
  docker compose --profile convert run --rm convert
```

### 关键参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--input-dir` | 空（自动检索 `~/.cache/huggingface/`） | 源 BF16 模型目录（支持分片 `model.safetensors.index.json`、单文件 `model.safetensors` 与 HF Hub 符号链接快照）；找不到时提示 `hfd.sh` 下载 |
| `--output-dir` | `~/.cache/huggingface/Qwen4-35B-A3B-Gaudi2-FP8` | 输出 FP8 模型目录（不能与 `--input-dir` 相同） |
| `--scheme` | `moe_lmhead` | `moe_lmhead`（推荐，最快）：量化 256E MoE + `lm_head`，保留小投影层 BF16；`moe_attn_lmhead`：额外量化 GDN/QSA 投影；`all_main`：额外量化 HC 与 shared expert |
| `--quantize-ple` | 关闭 | 量化 128 个 PLE N-gram 分片（`38.15 → 19.07 GiB`）以便驻留 HBM；**单卡 1M 强烈建议开启** |
| `--fp8-max` | `224.0` | FP8 裁剪上限，必须 `<= 224.0`（保证字节幅值 `<= 0x76` 零 NaN） |
| `--no-quantize-lm-head` | 关闭 | 保持 `lm_head.weight` 为 BF16 |
| `--copy-untouched` | 关闭 | 复制而非硬链接未修改的分片（跨文件系统会自动回退复制） |
| `--source-repo` / `--source-revision` | 空 | 可选，记录源 HF 仓库名与 commit SHA 至 `config.json` |
| `--verify` / `--verify-only` | 关闭 | 校验全部 FP8 张量幅值 `<= 0x76`、scale 有限值、分片索引完整及 `gaudi2_fp8_config` 合法性 |

> 转换脚本会将量化标记写入 `config.json` 的 `gaudi2_fp8_config`（不设置 `quantization_config`，避免触发上游 `Fp8Config`）；`embed_tokens`、`visual.*`、所有 Norm / Conv1d / Router / Indexer / `A_log` / `dt_bias` / `mtp.fc_*` 均保持无损 BF16/FP32。

---

## 4. 运行方式一：源码运行模式（及与 `vllm` 配合机制）

### 4.1 `vllm` 与 `vllm-gaudi` 如何配合

`vllm-gaudi` **不是独立引擎**，而是通过 Python 标准 `importlib.metadata.entry_points` 自动注入到上游 `vllm` 的插件包——**无需修改或 fork 上游 `vllm` 源码，也没有额外的关联配置文件**：

- **`vllm`（宿主框架）**：提供 `vllm serve` CLI、OpenAI API Server、Tokenizer 与多模态预处理、`qwen4` tool/reasoning parser、V1 `EngineCore` / Scheduler / KV `BlockPool`。
- **`vllm-gaudi`（HPU 插件）**：安装时在 `site-packages/vllm_gaudi-*.dist-info/entry_points.txt` 注册 5 个挂载点（声明于 [`setup.py`](setup.py)）：
  - `vllm.platform_plugins` → `hpu = vllm_gaudi:register`（切换 `HpuPlatform`、`HPUWorker`、`HPUAttentionBackendV1`，并应用 [`vllm_gaudi/patches.py`](vllm_gaudi/patches.py) 运行时补丁）
  - `vllm.general_plugins` → `01.hpu_custom_utils`、`02.hpu_custom_ops`、`03.hpu_custom_models`（覆写 `ModelRegistry` 指向 `qwen4_moe.py`）、`04.hpu_tool_parsers`
- 启动 `vllm serve` 时自动加载全部已发现插件；如需手动控制白名单或禁用，可设置环境变量 `VLLM_PLUGINS`（例如 `VLLM_PLUGINS=""`）。

### 4.2 创建 `.venv` 与源码安装步骤

假设宿主机已安装 **Intel Gaudi Software `1.24.2-481`**（含 `tpc-clang`、`habanalabs-graph`）。先创建独立的 `~/vllm-hpu/.venv`（避免污染系统自带的 Habana 基础环境），下面二选一：

```bash
mkdir -p ~/vllm-hpu && cd ~/vllm-hpu

# 方式 A：从已有 Habana venv（/opt/gaudi-install/venv-1.24.2-481-ubuntu2204 或 ~/habanalabs-venv）
#        新建 .venv 并复制 site-packages（彻底隔离，pip 不会误删/改动原目录，且无 shebang 失效问题）
BASE_VENV=/opt/gaudi-install/venv-1.24.2-481-ubuntu2204   # 若为自建目录可改为 ~/habanalabs-venv
"${BASE_VENV}/bin/python" -m venv .venv
PY_VER="$("${BASE_VENV}/bin/python" -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')"
cp -a "${BASE_VENV}/lib/${PY_VER}/site-packages/." ".venv/lib/${PY_VER}/site-packages/"

# 方式 B：如果宿主机保留了 /opt/gaudi-install/pt-1.24.2-481-ubuntu2204/*.whl，也可完全独立安装
# python3 -m venv .venv
# .venv/bin/pip install --upgrade pip
# .venv/bin/pip install \
#   /opt/gaudi-install/pt-1.24.2-481-ubuntu2204/torch-*.whl \
#   /opt/gaudi-install/pt-1.24.2-481-ubuntu2204/habana_torch_plugin-*.whl \
#   /opt/gaudi-install/pt-1.24.2-481-ubuntu2204/habana_torch_dataloader-*.whl \
#   /opt/gaudi-install/pt-1.24.2-481-ubuntu2204/habana_gpu_migration-*.whl

source .venv/bin/activate
python -c "import torch, habana_frameworks.torch; print(torch.__version__)"
```

随后安装 `vllm` 与 `vllm-gaudi` 并编译 TPC-C 算子：

```bash
cd ~/vllm-hpu
source .venv/bin/activate

# 1. 拉取本仓库（vllm-gaudi）
git clone https://github.com/klzsysy/vllm-gaudi.git

# 2. 拉取纯净上游 vLLM 并锁定到已验证 commit（无需 fork）
export VLLM_COMMIT=937ab3837e9b19af5e79681c800e3c2edd3920e5
mkdir -p vllm && cd vllm
git init
git remote add origin https://github.com/vllm-project/vllm.git
git fetch --depth 1 origin "${VLLM_COMMIT}"
git checkout --detach FETCH_HEAD

# 3. 安装 Python 3.10 兼容垫片并生成不覆盖 Habana PyTorch 的依赖清单
#    - Python >= 3.11：垫片自动跳过，仅剔除 torch* 并约束 transformers<5.21
#    - Python 3.10：同时将 5 个仅支持 Py3.11+ 的上游依赖自动回退至 Py3.10 最高可用版本
#      (huggingface_hub<2, pillow<13, filelock<4.2, mistral_common<1.13, compressed-tensors<0.20)
pip install typing-extensions tomli async-timeout
python ../vllm-gaudi/tools/install_py310_compat.py
python ../vllm-gaudi/tools/install_py310_compat.py \
  --rewrite-vllm-reqs requirements/common.txt \
  -o /tmp/vllm-common-compat.txt

# 4. 安装构建与运行依赖，并以 +empty（纯 Python，不编 CUDA 扩展）editable 安装上游 vLLM
pip install -r <(sed '/^torch/d' requirements/build/cuda.txt)
pip install -r /tmp/vllm-common-compat.txt
rm -f /tmp/vllm-common-compat.txt
SETUPTOOLS_SCM_PRETEND_VERSION=0.33.0.dev0 \
  VLLM_TARGET_DEVICE=empty \
  pip install --no-build-isolation --no-deps --ignore-requires-python -e .

# 5. editable 安装 vllm-gaudi 插件（若运行音频模型可额外装 CPU 版 torchaudio==2.11.0）
cd ../vllm-gaudi
pip install -r requirements.txt
SETUPTOOLS_SCM_PRETEND_VERSION=0.33.0.dev0 \
  SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_GAUDI=0.33.0.dev0 \
  VLLM_TARGET_DEVICE=hpu \
  pip install --no-build-isolation --no-deps -e .
# 可选（Qwen4-35B-A3B 无需）：
# pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cpu torchaudio==2.11.0

# 6. 编译 20 枚 Gaudi 2 Qwen4 TPC-C 算子及单文件代理库
python tools/build_qwen4_tpc.py --ensure
python tools/build_qwen4_tpc.py --check
```

> **提示**：两个仓库采用 editable（`-e`）安装后，**请勿直接删除 `~/vllm-hpu/vllm` 目录**；日常修改 `vllm-gaudi` 的 `.py` 文件只需重启服务即生效，若改动 `setup.py` 的 `entry_points` 则需重新执行 `pip install --no-build-isolation --no-deps -e .`。

### 4.3 启动与管理服务

**前台直接启动**（[`examples/serve_qwen4_35b_a3b_gaudi2.sh`](examples/serve_qwen4_35b_a3b_gaudi2.sh)）：

```bash
MODEL_PATH=/path/to/Qwen4-35B-A3B-Gaudi2-FP8 \
PORT=8000 \
MAX_MODEL_LEN=1048576 \
MAX_NUM_SEQS=12 \
MTP_TOKENS=2 \
  ./examples/serve_qwen4_35b_a3b_gaudi2.sh
```

**后台守护管理**（[`examples/qwen4_service.sh`](examples/qwen4_service.sh)）：

```bash
# 可选：在 ~/vllm-hpu 下建软链与持久化配置 ~/vllm-hpu/.qwen4.env
ln -sf vllm-gaudi/examples/qwen4_service.sh ~/vllm-hpu/qwen4.sh

cat > ~/vllm-hpu/.qwen4.env <<'EOF'
MODEL_PATH="${MODEL_PATH:-/path/to/Qwen4-35B-A3B-Gaudi2-FP8}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-12}"
MTP_TOKENS="${MTP_TOKENS:-2}"
# 多卡机器可按 hl-smi 的 module_id 绑定单卡（如 6 或 7）
# HABANA_VISIBLE_MODULES="${HABANA_VISIBLE_MODULES:-6}"
EOF

~/vllm-hpu/qwen4.sh start --warmup   # 启动并预热 Recipe 缓存
~/vllm-hpu/qwen4.sh status           # 查看进程、端口与已加载模型
~/vllm-hpu/qwen4.sh logs -f          # 实时查看日志
~/vllm-hpu/qwen4.sh restart --warmup # 重启
~/vllm-hpu/qwen4.sh stop             # 优雅停止
```

**手动执行预热**（将常用图编译持久化到 `PT_HPU_RECIPE_CACHE_CONFIG`，后续重启秒级复用）：

```bash
python examples/warmup_qwen4_server.py --base-url http://127.0.0.1:8000
```

---

## 5. 运行方式二：Docker Compose 快速启动

镜像基于 `intel/gaudi-pytorch-installer:1.24.2-481-ptfork-2.13.0-ubuntu24.04`（Python 3.12，原生支持 `vLLM 0.33.0`），已内置上游 `vllm@937ab3837e`、`vllm-gaudi` 插件以及**预编译完成的 20 枚 Gaudi 2 TPC-C 内核**。

[`docker-compose.yml`](docker-compose.yml) 默认直接透传 `/dev/accel` 与 `/dev/infiniband`（Habana `1.24.2` 单卡初始化亦需 `ibv`，**无需安装 `habana-container-runtime`**），并自动挂载：
- `~/.cache/huggingface` → `/root/.cache/huggingface`（HuggingFace 模型与缓存，可通过 `HF_CACHE_DIR` 覆盖）
- `~/.cache/vllm-gaudi-qwen4` → `/cache/vllm-gaudi-qwen4`（Synapse 持久化 Recipe 缓存，可通过 `CACHE_DIR` 覆盖）

### 5.1 启动服务

**使用已转换的本地 FP8 模型（推荐，单卡支持原生 1M 上下文）**：`MODEL_ROOT` 直接指向模型目录本身：

```bash
MODEL_ROOT=/path/to/Qwen4-35B-A3B-Gaudi2-FP8 docker compose up -d
```

> 若使用第 3 节默认路径转换，直接传入 `MODEL_ROOT=~/.cache/huggingface/Qwen4-35B-A3B-Gaudi2-FP8` 即可。多卡宿主机如需绑定单卡，追加 `HABANA_VISIBLE_MODULES=<module_id>`（由 `hl-smi` 查看）。

**未指定 `MODEL_ROOT`（自动从 HuggingFace 下载原版 16-bit BF16 模型到 `~/.cache/huggingface/`）**：

```bash
# 注：原版 Qwen/Qwen4-35B-A3B 为 BF16（权重 ~66.6 GiB HBM + 38.15 GiB CPU PLE），
# 单卡 96 GiB 直跑 BF16 建议限制 MAX_MODEL_LEN=65536、MTP_TOKENS=0；1M 上下文请先转 FP8。
MAX_MODEL_LEN=65536 MTP_TOKENS=0 docker compose up -d
```

**使用 `.env` 保存常用配置**：Docker Compose v2 会**自动读取**与 `docker-compose.yml` 同目录的 `.env` 文件（已被 `.gitignore` 忽略；也可通过 `docker compose --env-file <file>` 指定），优先级为 **Shell 环境变量 > `.env` > `docker-compose.yml` 默认值**：

```dotenv
VLLM_GAUDI_IMAGE=docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2
MODEL_ROOT=/path/to/Qwen4-35B-A3B-Gaudi2-FP8
# HF_CACHE_DIR=~/.cache/huggingface
# CACHE_DIR=~/.cache/vllm-gaudi-qwen4
SERVED_MODEL_NAME=Qwen4-35B-A3B
PORT=8000
MAX_MODEL_LEN=1048576
MAX_NUM_SEQS=12
MTP_TOKENS=2
# HABANA_VISIBLE_MODULES=6
# HF_ENDPOINT=https://hf-mirror.com
# HF_TOKEN=hf_xxx
```

> **说明**：`.env` 仅用于替换 `docker-compose.yml` 中声明的 `${VAR}` 与 `environment:` 列表项（上面示例中的变量均已声明，可直接生效）；若需向容器追加未在 `docker-compose.yml` 中列出的自定义变量，请同时加到 `environment:` 下。此外 `~` 仅在 `volumes` 路径（如 `MODEL_ROOT`、`HF_CACHE_DIR`、`CACHE_DIR`）中会自动展开。

### 5.2 容器内预热与查看状态

```bash
docker compose ps
docker compose logs -f vllm-gaudi

# 等待 healthcheck 变为 healthy 后执行一次预热（Recipe 缓存写入 ~/.cache/vllm-gaudi-qwen4）
docker compose --profile warmup run --rm warmup
```

### 5.3 使用同一镜像运行其他模型

```bash
docker run --rm -it \
  --device=/dev/accel:/dev/accel \
  --device=/dev/infiniband:/dev/infiniband \
  --ipc=host --cap-add=SYS_NICE --ulimit memlock=-1:-1 \
  -p 8000:8000 \
  -v /path/to/Your-Other-Model:/models/local:ro \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v ~/.cache/vllm-gaudi-qwen4:/cache/vllm-gaudi-qwen4 \
  docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2 \
  vllm serve /models/local --host 0.0.0.0 --port 8000
```

### 5.4 从源码自行构建镜像

```bash
docker build -f Dockerfile.gaudi2 \
  -t docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2 \
  .

# 如需测试更新的上游 vLLM commit：
docker build -f Dockerfile.gaudi2 \
  --build-arg VLLM_COMMIT=<new-commit-sha> \
  -t docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2 \
  .
```

---

## 6. 接口验证与常用环境变量

### 快速冒烟测试

```bash
# 健康检查与模型列表
curl --noproxy '*' -fsS http://127.0.0.1:8000/health && echo " OK"
curl --noproxy '*' -fsS http://127.0.0.1:8000/v1/models

# Chat Completions
curl --noproxy '*' -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "17 * 23 + 19 等于多少？"}],
    "max_tokens": 256,
    "temperature": 0.0
  }'

# OpenAI Responses API
curl --noproxy '*' -fsS http://127.0.0.1:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "input": "用一句话介绍 Intel Gaudi 2。",
    "max_output_tokens": 128
  }'
```

### 核心环境变量速查

| 变量 | 默认值 | 说明 |
|---|---|---|
| `PT_HPU_LAZY_MODE` | `0` | 启用 Eager + `torch.compile(backend="hpu_backend")` |
| `PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE` | `0` | 避免 Gaudi 2 静态编译原地缓存复用冲突 |
| `GC_KERNEL_PATH` | `build/hpu/libvllm_qwen4_tpc_bundle.so` | 单文件代理 TPC-C 算子库路径 |
| `VLLM_QWEN4_DISABLE_TPC` | `0` | 设为 `1` 关闭自定义 TPC-C 内核，回退至纯 PyTorch |
| `VLLM_QWEN4_PLE_MODE` | `auto` | PLE 表位置：`auto`（FP8 权重自动驻留 HBM）/ `hbm` / `cpu` / `disk` |
| `MTP_TOKENS` | `2` | 投机解码步数：`0`（关闭，最大 KV 容量）/ `1` / `2`（推荐） |
| `VLLM_HPU_MIN_PREFILL_CHUNK` | `2048` | 抑制高并发下的极小碎块 prefill pass |
| `VLLM_HPU_DROP_WEIGHT_PAGE_CACHE` | `1` | 加载权重后释放 Linux 页缓存，避免驱逐 Recipe 缓存 |
| `VLLM_QWEN4_MOE_SORT_PIGEONHOLE` | `1` | Prefill 零同步排序鸽巢 3D FP8 MoE（`T <= 16384`，`VLLM_QWEN4_MOE_TILE_CHUNK=768`） |
| `VLLM_QWEN4_QSA_SUMMED_TOPK` | `1` | 启用 Kernel #20 求和 QSA Prefill Top-512 索引器 |
| `VLLM_QWEN4_PREFILL_FP8_QSA` | `1` | QSA Prefill 瞬态原生 FP8 `FusedSDPA`（`VLLM_QWEN4_PREFILL_FP8_QSA_MAX_BLOCKS=6144`） |
| `VLLM_QWEN4_HC_TPC_MAX_TOKENS` | `256` | `T <= 256` 走 TPC-C HyperConnection，`T > 256` 走 SRAM 融合 PyTorch |
| `VLLM_QWEN4_FAST_GDN_NORM` | `1` | GDN Prefill（`rows >= 4096`）启用原生 `rms_norm_fast` |

---

## 7. 同步上游 `vllm` 与单元测试

### 同步上游 `vllm` bugfix
- **常规成对升级（推荐）**：将本仓库同步至上游 `vllm-project/vllm-gaudi` 新提交，并将 `vllm` 切到上游 CI 对应的 `VLLM_STABLE_COMMIT`（`origin/vllm/last-good-commit-for-vllm-gaudi:VLLM_STABLE_COMMIT`）。
- **小步 bugfix 升级**：在空闲卡上将 `vllm` checkout 到更新的同代 commit（或构建镜像时覆盖 `--build-arg VLLM_COMMIT=<sha>`），回归验证通过后更新锁定值。
- **单个紧急热修**：优先在 [`vllm_gaudi/patches.py`](vllm_gaudi/patches.py) 中做轻量运行时补丁，无需维护 `vllm` fork。

### 运行核心单元测试（需 Gaudi 2 环境）

```bash
PT_HPU_LAZY_MODE=0 \
GC_KERNEL_PATH="$(pwd)/build/hpu/libvllm_qwen4_tpc_bundle.so" \
pytest -q \
  tests/unit_tests/test_hpu_qwen4_tpc.py \
  tests/unit_tests/test_hpu_qwen4_moe.py \
  tests/unit_tests/test_hpu_gdn_decode_count.py \
  tests/unit_tests/test_linear_apply_flattened_patch.py
```

---

## 上游参考

- [vllm-project/vllm](https://github.com/vllm-project/vllm)
- [vllm-project/vllm-gaudi](https://github.com/vllm-project/vllm-gaudi) · [Documentation](https://vllm-gaudi.readthedocs.io/en/latest/index.html)
- [Intel® Gaudi® Documentation](https://docs.habana.ai/en/latest/index.html)
