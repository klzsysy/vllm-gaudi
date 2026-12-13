# vllm-gaudi（Intel® Gaudi® 2 维护与优化分支）

基于上游 [vllm-project/vllm-gaudi](https://github.com/vllm-project/vllm-gaudi)（`v0.33.0.dev0`，基线 `90f4499`）维护的 **vLLM Hardware Plugin**。

> 上游 `vllm-gaudi` 自 `v0.33.0` 起仅官方支持 Gaudi 3（要求 Habana `1.24.3` + PyTorch `2.14.1`）。本分支面向 **Intel Gaudi 2（Habana `1.24.2` + PyTorch `2.13.0`）** 持续维护，并在**无需 fork 上游 `vllm`** 的前提下，完整实现了 **`Qwen/Qwen4-35B-A3B`** 原生 HPU 适配、**23 枚 Gaudi 2 TPC-C 定制算子**、安全 FP8 离线量化与单卡原生 **1M 上下文**高性能推理。

- **预构建 Docker 镜像**：`docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2`（同步打标 `:latest`）
- **许可证**：Apache-2.0（与上游 `vllm-gaudi` 一致）

---

## 目录

1. [兼容矩阵](#1-兼容矩阵)
2. [主要改动（相对上游 `vllm-gaudi`）](#2-主要改动相对上游-vllm-gaudi)
3. [单卡 Intel Gaudi 2（HL-225）实测性能](#3-单卡-intel-gaudi-2hl-225实测性能)
4. [BF16 → Gaudi 2 Safe FP8 模型转换](#4-bf16--gaudi-2-safe-fp8-模型转换)
5. [运行方式一：源码运行模式（及与 `vllm` 配合机制）](#5-运行方式一源码运行模式及与-vllm-配合机制)
6. [运行方式二：Docker Compose 快速启动](#6-运行方式二docker-compose-快速启动)
7. [接口验证与常用环境变量](#7-接口验证与常用环境变量)
8. [同步上游 `vllm` 与单元测试](#8-同步上游-vllm-与单元测试)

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
- **FP8 QSA Prefill 与持久化 KV**：持久化主 KV Cache 始终为 **100% 无损 BF16**（单卡容量 `1,058,833 tokens`，`1.01× @ 1M`）。Prefill 阶段默认启用 `5.0 GiB` 虚拟映射增量分页 FP8 KV 影子缓存（覆盖 `<= 512K` 活跃工作集），超出后自动平滑回退按桶 FP8 量化（`<= 768K`）或无损 BF16（`> 768K`），零 OOM 且 Decode 路径零额外开销。
- **高并发长上下文混跑调度**：默认启用单步单 Prefill（`VLLM_HPU_MAX_PREFILLS_PER_STEP=1`）、独立 Prefill 块上限（`MAX_NUM_BATCHED_TOKENS=8320` + `VLLM_HPU_PREFILL_CHUNK_CAP=8192`）与按剩余 token 比例缩放的 Decode 优先交错（`VLLM_HPU_PREFILL_SCHEDULE_INTERVAL=48`）。若高并发（`C >= 4`）下更看重极致 Decode 延迟，可将其调高至 `64`。

---

## 2. 主要改动（相对上游 `vllm-gaudi`）

相对上游基线 `90f4499`，本分支面向 Intel Gaudi 2（`1.24.2` / PyTorch `2.13`）主要做了以下增强：

- **原生 HPU `Qwen4-35B-A3B` 模型与 MTP 投机解码**：以插件方式注册完整自包含 HPU 实现（无需 fork 上游 `vllm`），支持多模态 VLM / 纯文本、Tool Calling、Reasoning、GDN + QSA 混合注意力、256E MoE、HyperConnections、PLE 与 1-layer MTP（`K=0/1/2`）及原生 **1M** 上下文。
- **Gaudi 2 Safe FP8 与端上 HBM PLE**：提供离线 BF16 → Safe FP8（`FP8_MAX=224.0` 零 NaN）转换与校验工具；量化 256E MoE、`lm_head` 及 20.5B PLE 表驻留 HBM，将单卡 Host RAM 占用降至 **`~7 GiB`**。
- **23 枚 Gaudi 2 TPC-C 定制算子库**：覆盖 MoE、QSA 索引与稀疏去重/掩码展开、GDN、HyperConnection、PLE 与词表 Top-K 采样，打包为单文件代理库 `libvllm_qwen4_tpc_bundle.so`，完整兼容磁盘持久化 Recipe 缓存并支持 `VLLM_QWEN4_DISABLE_TPC=1` 一键回退。
- **Prefill / Decode / 并发全栈优化**：涵盖全异步投机解码与融合非贪心采样、多段自适应 FP8 MoE、GDN 混合块求逆、QSA 逆序索引与虚拟映射增量 FP8 KV 影子缓存、Decode 优先分块调度，以及分桶防冷编译与权重页缓存主动回收。
- **开箱即用部署工具链**：内置模型转换脚本、单卡启动与后台守护脚本、Recipe 预热脚本、Python 3.10 兼容垫片，以及预编译全部 23 枚 TPC-C 内核的 `Dockerfile.gaudi2` / `docker-compose.yml`。

---

## 3. 单卡 Intel Gaudi 2（HL-225）实测性能

测试环境：单卡 Intel Gaudi 2 HL-225（`96 GiB` HBM2E）、Habana `1.24.2`、`Qwen4-35B-A3B-Gaudi2-FP8`、`MTP K=2`、`max_model_len=1,048,576`、`max_num_seqs=12`、`VLLM_HPU_PREFILL_SCHEDULE_INTERVAL=48`，线上 HTTP SSE（`:8000` 预热暖态）。

### 3.1 资源占用与容量

| HBM 模型权重（含 PLE + MTP） | 持久化无损 BF16 KV 容量 | FP8 KV 影子缓存 | 压测后峰值 HBM | Host RAM 占用 |
|---:|---:|---:|---:|---:|
| `56.16 GiB` | **`1,058,833 tokens`**（`1.01× @ 1M`） | `5.0 GiB`（`512K` 活跃块） | `94.0 / 96.0 GiB`（零泄漏） | **`6.9 / 94 GiB`** |

### 3.2 纯 Decode 吞吐与延迟（HTTP SSE，`142 in / 256 out`）

| 并发 `BS` | 模式 | 聚合吞吐 | TPOT | `maxStall` |
|---:|---|---:|---:|---:|
| `1` | Greedy (`temp=0.0`) | **`211.8 tok/s`** | `4.72 ms` | `11.4 ms` |
| `1` | Non-Greedy (`temp=1.0, top_k=20, top_p=0.95`) | **`188.1 tok/s`** | `5.31 ms` | `11.8 ms` |
| `12` | Greedy (`temp=0.0`) | **`593.3 tok/s`** | `19.59 ms` | `127.1 ms` |
| `12` | Non-Greedy (`temp=1.0, top_k=20, top_p=0.95`) | **`562.8 tok/s`** | `21.30 ms` | `128.9 ms` |

### 3.3 长上下文 Prefill 与并发混跑性能（`4K–512K`，`out=2048`，HTTP SSE）

| 上下文档位 | `C=1` Prefill | `C=1` TTFT | `C=1` Decode / TPOT | `C=2` 聚合 Prefill | `C=2` TTFT (`r1 / r2`) | `C=2` 聚合 Decode / TPOT |
|---|---:|---:|---|---:|---|---|
| **4K** (`~4.1K`) | **`13,104 tok/s`** | `0.31 s` | `223.1 tok/s` / `4.48 ms` | **`7,962 tok/s`** | `0.39 / 1.04 s` | `290.7 tok/s` / `6.89 ms` |
| **8K** (`8K+5..9`) | **`12,015 tok/s`** | `0.68 s` | `203.5 tok/s` / `4.91 ms` | **`8,605 tok/s`** | `0.69 / 1.91 s` | `317.1 tok/s` / `6.38 ms` |
| **16K** (`~16.4K`) | **`13,914 tok/s`** | `1.18 s` | `197.2 tok/s` / `5.07 ms` | **`9,494 tok/s`** | `1.18 / 3.45 s` | `300.1 tok/s` / `6.66 ms` |
| **32K** (`~32.8K`) | **`11,780 tok/s`** | `2.78 s` | `207.1 tok/s` / `4.83 ms` | **`8,562 tok/s`** | `2.72 / 7.67 s` | `281.8 tok/s` / `7.21 ms` |
| **64K** (`~65.5K`) | **`11,354 tok/s`** | `5.77 s` | `199.6 tok/s` / `5.01 ms` | **`8,214 tok/s`** | `5.76 / 15.95 s` | `275.5 tok/s` / `7.53 ms` |
| **128K** (`~131K`) | **`10,487 tok/s`** | `12.51 s` | `198.1 tok/s` / `5.05 ms` | **`7,790 tok/s`** | `12.26 / 33.64 s` | `274.7 tok/s` / `8.28 ms` |
| **256K** (`~262K`) | **`9,893 tok/s`** | `26.49 s` | `179.3 tok/s` / `5.58 ms` | **`8,894 tok/s`** | `26.50 / 58.92 s` | `264.7 tok/s` / `8.56 ms` |
| **512K** (`~524K`) | **`8,988 tok/s`** | `58.30 s` | `185.6 tok/s` / `5.39 ms` | **`8,295 tok/s`** | `58.42 / 126.37 s` | `392.8 tok/s` / `5.11 ms` |

- **高并发 `C=4 × 64K`**（`out=512, temp=1.0, top_k=20, top_p=0.95`）：聚合 Prefill **`8,107 tok/s`**、聚合 Decode **`390.0 tok/s`**、中位 TPOT `12.48 ms`、总墙钟 **`35.53 s`**。
- **功能与长上下文精度**：Greedy 确定性、SSE 流式、Reasoning（`qwen4`）、Tool Calling（`qwen4`，`0.25 s`）、多模态 Vision（`320×224` PNG，**`0.22 s`**）、SIGPIPE 断连恢复，以及在线 **`64K`（`9,522 tok/s`）/ `135K`（`9,102 tok/s`）/ `535K`（`8,766 tok/s`）NIAH** 全部 **`100% PASS`**；HPU+CPU 单元测试 **`221/221 PASS`**（`DISABLE_TPC=1` **`82/82 PASS`**）。

---

## 4. BF16 → Gaudi 2 Safe FP8 模型转换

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

## 5. 运行方式一：源码运行模式（及与 `vllm` 配合机制）

### 5.1 `vllm` 与 `vllm-gaudi` 如何配合

`vllm-gaudi` **不是独立引擎**，而是通过 Python 标准 `importlib.metadata.entry_points` 自动注入到上游 `vllm` 的插件包——**无需修改或 fork 上游 `vllm` 源码，也没有额外的关联配置文件**：

- **`vllm`（宿主框架）**：提供 `vllm serve` CLI、OpenAI API Server、Tokenizer 与多模态预处理、`qwen4` tool/reasoning parser、V1 `EngineCore` / Scheduler / KV `BlockPool`。
- **`vllm-gaudi`（HPU 插件）**：安装时在 `site-packages/vllm_gaudi-*.dist-info/entry_points.txt` 注册 5 个挂载点（声明于 [`setup.py`](setup.py)）：
  - `vllm.platform_plugins` → `hpu = vllm_gaudi:register`（切换 `HpuPlatform`、`HPUWorker`、`HPUAttentionBackendV1`，并应用 [`vllm_gaudi/patches.py`](vllm_gaudi/patches.py) 运行时补丁）
  - `vllm.general_plugins` → `01.hpu_custom_utils`、`02.hpu_custom_ops`、`03.hpu_custom_models`（覆写 `ModelRegistry` 指向 `qwen4_moe.py`）、`04.hpu_tool_parsers`
- 启动 `vllm serve` 时自动加载全部已发现插件；如需手动控制白名单或禁用，可设置环境变量 `VLLM_PLUGINS`（例如 `VLLM_PLUGINS=""`）。

### 5.2 创建 `.venv` 与源码安装步骤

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

# 6. 编译 23 枚 Gaudi 2 Qwen4 TPC-C 算子及单文件代理库
python tools/build_qwen4_tpc.py --ensure
python tools/build_qwen4_tpc.py --check
```

> **提示**：两个仓库采用 editable（`-e`）安装后，**请勿直接删除 `~/vllm-hpu/vllm` 目录**；日常修改 `vllm-gaudi` 的 `.py` 文件只需重启服务即生效，若改动 `setup.py` 的 `entry_points` 则需重新执行 `pip install --no-build-isolation --no-deps -e .`。

### 5.3 启动与管理服务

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

## 6. 运行方式二：Docker Compose 快速启动

镜像基于 `intel/gaudi-pytorch-installer:1.24.2-481-ptfork-2.13.0-ubuntu24.04`（Python 3.12，原生支持 `vLLM 0.33.0`），已内置上游 `vllm@937ab3837e`、`vllm-gaudi` 插件以及**预编译完成的 23 枚 Gaudi 2 TPC-C 内核**。

[`docker-compose.yml`](docker-compose.yml) 默认直接透传 `/dev/accel` 与 `/dev/infiniband`（Habana `1.24.2` 单卡初始化亦需 `ibv`，**无需安装 `habana-container-runtime`**），并自动挂载：
- `~/.cache/huggingface` → `/root/.cache/huggingface`（HuggingFace 模型与缓存，可通过 `HF_CACHE_DIR` 覆盖）
- `~/.cache/vllm-gaudi-qwen4` → `/cache/vllm-gaudi-qwen4`（Synapse 持久化 Recipe 缓存，可通过 `CACHE_DIR` 覆盖）

### 6.1 启动服务

**使用已转换的本地 FP8 模型（推荐，单卡支持原生 1M 上下文）**：`MODEL_ROOT` 直接指向模型目录本身：

```bash
MODEL_ROOT=/path/to/Qwen4-35B-A3B-Gaudi2-FP8 docker compose up -d
```

> 若使用第 4 节默认路径转换，直接传入 `MODEL_ROOT=~/.cache/huggingface/Qwen4-35B-A3B-Gaudi2-FP8` 即可。多卡宿主机如需绑定单卡，追加 `HABANA_VISIBLE_MODULES=<module_id>`（由 `hl-smi` 查看）。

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

### 6.2 容器内预热与查看状态

```bash
docker compose ps
docker compose logs -f vllm-gaudi

# 等待 healthcheck 变为 healthy 后执行一次预热（Recipe 缓存写入 ~/.cache/vllm-gaudi-qwen4）
docker compose --profile warmup run --rm warmup
```

### 6.3 使用同一镜像运行其他模型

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

### 6.4 从源码自行构建镜像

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

## 7. 接口验证与常用环境变量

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
| `GC_KERNEL_PATH` | `build/hpu/libvllm_qwen4_tpc_bundle.so` | 单文件代理 23 核 TPC-C 算子库路径 |
| `VLLM_QWEN4_DISABLE_TPC` | `0` | 设为 `1` 关闭自定义 TPC-C 内核，回退至纯 PyTorch |
| `VLLM_QWEN4_PLE_MODE` | `auto` | PLE 表位置：`auto`（FP8 权重自动驻留 HBM）/ `hbm` / `cpu` / `disk` |
| `MTP_TOKENS` | `2` | 投机解码步数：`0`（关闭，最大 KV 容量）/ `1` / `2`（推荐） |
| `MAX_NUM_BATCHED_TOKENS` / `VLLM_HPU_PREFILL_CHUNK_CAP` | `8320` / `8192` | 混合步为 Decode 预留 `+128` 裕量，保证完整 8K Prefill 块不被截断 |
| `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL` | `48` | 有活跃 Decode 时按剩余 token 比例缩放的 Decode 优先交错周期（高并发更重延迟可设为 `64`） |
| `VLLM_HPU_MAX_PREFILLS_PER_STEP` / `VLLM_HPU_MIN_PREFILL_CHUNK` | `1` / `2048` | 单步最多 1 条 Prefill 并抑制高并发极小碎块 |
| `VLLM_HPU_DROP_WEIGHT_PAGE_CACHE` | `1` | 加载权重后释放 Linux 页缓存，避免驱逐 Recipe 缓存 |
| `VLLM_QWEN4_FP8_KV_SHADOW` / `_BLOCKS` | `1` / `4096` | 10L 虚拟映射增量分页 FP8 KV 影子缓存（`5 GiB` = 512K 活跃块，主 KV 保持无损 BF16） |
| `VLLM_QWEN4_TPC_TILE_UNION_PACK` | `1` | 启用 2 阶段 0-LUT SIMD Kernel #22+#23 去重与位平面展开 |
| `VLLM_QWEN4_QSA_SUMMED_TOPK` | `1` | 启用 Kernel #20 v2 SWAR 求和 QSA Prefill Top-512 索引器 |
| `VLLM_QWEN4_MOE_SORT_PIGEONHOLE` | `1` | Prefill 零同步排序鸽巢 3D FP8 MoE（`T <= 16384`） |
| `VLLM_GDN_FAST_INV` / `VLLM_QWEN4_FAST_GDN_NORM` | `1` / `1` | GDN `blk=64` 混合块求逆与原生 `rms_norm_fast` 预填充加速 |

---

## 8. 同步上游 `vllm` 与单元测试

### 同步上游 `vllm` bugfix
- **常规成对升级（推荐）**：将本仓库同步至上游 `vllm-project/vllm-gaudi` 新提交，并将 `vllm` 切到上游 CI 对应的 `VLLM_STABLE_COMMIT`（`origin/vllm/last-good-commit-for-vllm-gaudi:VLLM_STABLE_COMMIT`）。
- **小步 bugfix 升级**：在空闲卡上将 `vllm` checkout 到更新的同代 commit（或构建镜像时覆盖 `--build-arg VLLM_COMMIT=<sha>`），回归验证通过后更新锁定值。
- **单个紧急热修**：优先在 [`vllm_gaudi/patches.py`](vllm_gaudi/patches.py) 中做轻量运行时补丁，无需维护 `vllm` fork。

### 运行核心单元测试（需 Gaudi 2 环境）

```bash
PT_HPU_LAZY_MODE=0 \
GC_KERNEL_PATH="$(pwd)/build/hpu/libvllm_qwen4_tpc_bundle.so" \
pytest -q \
  tests/unit_tests/test_hpu_qwen4*.py \
  tests/unit_tests/test_hpu_concurrent_scheduler.py \
  tests/unit_tests/test_hpu_gdn*.py \
  tests/unit_tests/test_linear_apply_flattened_patch.py
```

---

## 上游参考

- [vllm-project/vllm](https://github.com/vllm-project/vllm)
- [vllm-project/vllm-gaudi](https://github.com/vllm-project/vllm-gaudi) · [Documentation](https://vllm-gaudi.readthedocs.io/en/latest/index.html)
- [Intel® Gaudi® Documentation](https://docs.habana.ai/en/latest/index.html)
