# vllm-gaudi（Intel® Gaudi® 2 维护与优化分支）

基于上游 [vllm-project/vllm-gaudi](https://github.com/vllm-project/vllm-gaudi)（`v0.33.0.dev0`，基线 `90f4499`）维护的 **vLLM Hardware Plugin**。

> 上游 `vllm-gaudi` 自 `v0.33.0` 起仅官方支持 Gaudi 3（要求 Habana `1.24.3` + PyTorch `2.14.1`）。本分支面向 **Intel Gaudi 2（Habana `1.24.2` + PyTorch `2.13.0`）** 持续维护，**无需 fork 上游 `vllm`**，重点面向 **`Qwen/Qwen4-35B-A3B`** 完成了 **Phase 13 P0–P4'** 全栈推理优化：实现单卡 **1M 上下文**、**4 × 512K 并发全驻留**、**`> 64K` 两级 `sub2_mean` 分层 QSA + P4'-B1 Request-Shared Top-512 & `Nk=2048` 单 Tile MME SDPA**、**P4'-A 逐比特一致融合 FP8 MoE `w13+w2`（`cnt<=3` LPT）**、**P4'-C1 MTP `fc` 重叠 + 融合 `lm_head` epilogue-argmax**、**P2 动态空闲 `16K / 4-Prefill` Lockstep 合批 + `DirectChainSink` 跨层硬件链式零排空** 与 **P1 HBM + 内存两级前缀缓存（`MADV_NOHUGEPAGE` 防紧缩 + 非阻塞异步保存背压保护）**。

- **预构建 Docker 镜像**：`docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2`（同步打标 `:gaudi2-1.24.2-qwen4`、`:latest`；已包含完整通过验证的 **Phase 13 P0–P4'** 发布版本，镜像 `361033c1242e`、`6.78 GB`，已通过纯净临时目录源码模式 `10/10` 与 Docker Compose `10/10` 双模验收）
- **许可证**：Apache-2.0

---

## 目录

1. [兼容矩阵与默认行为](#1-兼容矩阵与默认行为)
2. [主要改动（相对上游 `vllm-gaudi`）](#2-主要改动相对上游-vllm-gaudi)
3. [单卡 Intel Gaudi 2（HL-225）实测性能](#3-单卡-intel-gaudi-2hl-225实测性能)
4. [BF16 → Gaudi 2 Safe FP8 模型转换](#4-bf16--gaudi-2-safe-fp8-模型转换)
5. [运行方式一：源码运行模式（及与 `vllm` 配合机制）](#5-运行方式一源码运行模式及与-vllm-配合机制)
6. [运行方式二：Docker Compose 快速启动](#6-运行方式二docker-compose-快速启动)
7. [接口验证与常用环境变量](#7-接口验证与常用环境变量)
8. [同步上游 `vllm` 与单元测试](#8-同步上游-vllm-与单元测试)

---

## 1. 兼容矩阵与默认行为

| 组件 | 推荐 / 已验证版本 | 说明 |
|---|---|---|
| **硬件加速器** | Intel® Gaudi® 2（HL-225 96 GiB HBM2E） | 支持通过环境变量分层一键回退 |
| **Habana 软件栈** | **`1.24.2-481`** | 宿主机驱动与 `habana-torch-plugin` 需匹配 `1.24.2` |
| **PyTorch** | **`2.13.0`**（Habana `ptfork`） | 不可被 `pip` 覆盖为 CUDA / 社区 CPU 版 |
| **上游 `vLLM`** | `vllm-project/vllm` `937ab3837e`（`0.33.0.dev0+empty`） | 无需 fork，纯 Python 安装 |
| **Python** | Docker（Ubuntu 24.04）：**3.12**<br>裸机（Ubuntu 22.04）：**3.10** | 裸机运行一次 `tools/install_py310_compat.py` 即可兼容 |
| **关键依赖** | `transformers<5.21`、`fastapi<0.163`、`torchaudio==2.11.0` | 由 `requirements.txt` 约束 |
| **已验证模型** | `Qwen/Qwen4-35B-A3B`（BF16 & Safe FP8） | VLM 多模态、Tool Calling、Reasoning、内置 MTP、1M 上下文；其他模型沿用上游支持 |

### 默认行为

以下为 [`examples/serve_qwen4_35b_a3b_gaudi2.sh`](examples/serve_qwen4_35b_a3b_gaudi2.sh) 与 [`docker-compose.yml`](docker-compose.yml) 的默认策略：

| 默认设置 | 带来的收益 |
|---|---|
| **HBM + 内存两级前缀缓存默认开启**（`VLLM_QWEN4_PREFIX_CACHE=1`，L2 默认占用 `50%` 可用内存并自动保留 `2 GiB` 余量；**`VLLM_QWEN4_PREFIX_L2_THP=0` 默认 `MADV_NOHUGEPAGE`** 防止宿主机 `THP defrag=[madvise]` 同步内存紧缩，并内置非阻塞异步保存背压保护；P3-A Option B 协同保持 `0` 额外 L2 内存与 PDMA 传输；关闭上游 APC `ENABLE_PREFIX_CACHING=0`） | 多轮长对话、Agent 与共享文档 RAG 的首字延迟最高提速 **60×+**（`512K` 多轮 `C=1` `0.337 s / 63.7×`，`500K` L1 命中 `0.948 s / 24.3×`，强制 L2 `1.358 s` 逐比特一致），L1/L2 恢复后 HPU 单 CCB 原地重建摘要且与 L1 `100%` 逐比特一致；不侵占单卡 KV 容量、无后台保存卡顿；L3 NVMe 缓存预留为 TODO（默认关闭） |
| **统一 FP8 主 KV + 权重去重默认开启**（`VLLM_QWEN4_UNIFIED_FP8_KV=1`、`VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS=1`，显存利用率自动取 `0.94`，回退模式取 `0.88`） | 保留完整多模态视觉能力的前提下，11 层 `_comp_summary_cache` 仅增 **`+175 MiB`**，单卡 KV 容量保持 **`4,142,438 tokens`（`3.95× 1M` / `7.90× 512K`）**（关分层索引 `4.165M`，`8K` 回退 `4.26M`），满载稳态 HBM **`93,416 / 98,304 MiB`**（`+0 MiB` 漂移），支持 **4 × 512K 并发全驻留、零抢占** |
| **`> 64K` 两级 `sub2_mean` 分层 QSA + P4'-B1 Request-Shared Top-512 & `Nk=2048` 单 Tile MME SDPA 默认开启**（`VLLM_QWEN4_QSA_HIER_INDEX=1`、`VLLM_QWEN4_QSA_HIER_MODE=sub2_mean`、`VLLM_QWEN4_QSA_HIER_CAND_BLKS=256`、`VLLM_QWEN4_QSA_HIER_MIN_BLKS=1024`、`VLLM_QWEN4_QSA_SHARED_V_TOPK=1`） | `<= 64K` 100% 逐比特走 1-Level，`_compressed_key_cache` 保持 BF16 Layout-B 不变；`> 64K` 在既有 24 MiB SRAM 内复用 Request-Shared Top-512 与 `Nk=2048` 单 Tile 5-Stage MME SDPA，并无损消除 `hier_s1` SLM 溢出，端到端 `C=4 522K` `DEC_C` 达 **`548.6 tok/s`**（相对 P3-A `+12.7%`、相对 P2 **`+35.8%`**），保持 `C=4 4K`（`560.5 tok/s`）的 **`97.9%`** |
| **P4'-A 融合 FP8 MoE `w13+w2`（`cnt<=3` LPT）与 P4'-C1 MTP `fc` 重叠 + 融合 `lm_head` epilogue-argmax 默认开启**（`VLLM_QWEN4_FUSED_MOE_W13_W2=1`、`VLLM_QWEN4_FUSED_MOE_MAX_CNT=3`、`VLLM_QWEN4_FUSED_LM_ARGMAX=1`） | 100% 逐比特一致的单 24-TPC 融合 FP8 MoE `w13+w2` + `cnt<=3` 热专家去重 + 负载均衡 LPT 调度（40 层减少 **`960`** 个硬件 Monitor）；叠加 MTP `fc_emb`/`fc_hid` 重叠与 0-LUT 融合 `lm_head` epilogue-argmax 消除 HBM logits 往返写回，全面拉升全长度档位（`4K–522K`）Decode 吞吐与 40L 实机单步耗时 |
| **高性能 Direct 引擎 + 跨层链式零排空 + 大页内存 PLE 默认开启**（`VLLM_QWEN4_DIRECT_ENGINE=1`、`VLLM_QWEN4_PREFILL_CHAIN=1`、`VLLM_QWEN4_MULTI_PREFILL=1`、`VLLM_QWEN4_PLE_MODE=auto`） | `DirectChainSink` 跨层硬件链式提交 + HC `T_slot=720`（24 核对齐）大幅压低长文 Prefill 延迟，并将 ~19 GiB PLE 权重放至宿主机内存以释放 HBM |
| **Decode 感知动态空闲 `16K / 4-Prefill` Lockstep 合批默认开启**（`VLLM_HPU_IDLE_PREFILL_BATCHING=1`、`VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET=16384`、`VLLM_HPU_IDLE_MAX_PREFILLS_PER_STEP=4`、`VLLM_HPU_IDLE_SINGLE_PREFILL_CHUNK_CAP=16384`、`MAX_NUM_BATCHED_TOKENS=16384`） | 无活跃 Decode 时按最小已计算量 Lockstep 合批推进（`1×16K` / `2×8K` / `4×4K`），长文并发冷启动 Prefill 提速 **`+4.2% ~ +27.5%`**（`C=4 522K` **`23,944–24,507 tok/s`**）；一旦存在活跃 Decode **即时回落 `8K / 1-Prefill / INTERVAL=4`**（混合态 `p95 = 357.0 ms`，`maxGap = 409.9 ms`），兼顾吞吐与低抖动 |
| **内置 1L MTP 投机解码与启动轻预热默认开启**（`MTP_TOKENS=2`、`VLLM_QWEN4_LIGHT_WARMUP=1`） | 无需额外草稿模型即可显著提升单路与并发解码速度；服务冷启后首条前缀命中请求即可达到 **`~0.11–0.12 s`** 响应 |

---

## 2. 主要改动（相对上游 `vllm-gaudi`）

- **延续 Gaudi 2 支持且零 `vllm` fork**：完整适配 Habana `1.24.2` + PyTorch `2.13.0`，以标准插件形式接入纯净上游 `vllm`，便于跟随上游升级。
- **开箱即用的 `Qwen4-35B-A3B` 全能力支持**：原生支持多模态视觉（VLM）、纯文本、Tool Calling、Reasoning、内置 MTP 投机解码、`/v1/chat/completions` & `/v1/responses` 及单卡 **1M 上下文**。
- **显著领先的单卡推理性能（Phase 13 P0–P4' 全栈 SOTA）**：提供面向 Gaudi 2 深度优化的 Direct 三引擎与 **`83/83` 枚 Direct 0-LUT 内核 + `27` 枚 Stage 0 TPC-C 0-LUT 内核**（全量单元测试 **`357/357 PASS`**）：
  - **P4'-A 融合 FP8 MoE `w13+w2`（`VLLM_QWEN4_FUSED_MOE_W13_W2=1`、`VLLM_QWEN4_FUSED_MOE_MAX_CNT=3`）**：100% 逐比特一致的单 24-TPC 融合 FP8 MoE `w13+w2` 内核，集成 `cnt<=3` 热专家去重与负载均衡 LPT 调度，40 层减少 **`960`** 个硬件 Monitor；
  - **P4'-B1 & P3-A 分层 QSA 与 Request-Shared Top-512 SDPA（`VLLM_QWEN4_QSA_HIER_INDEX=1`、`VLLM_QWEN4_QSA_SHARED_V_TOPK=1`）**：`<= 64K` 保持 100% 逐比特 1-Level，`_compressed_key_cache` 维持 BF16 Layout-B 不变；`> 64K` 启用两级 `sub2_mean` 分层索引，无损消除 `hier_s1` SLM 溢出，并在既有 24 MiB SRAM 内启用 Request-Shared Top-512 与 `Nk=2048` 单 Tile 5-Stage MME SDPA；
  - **P4'-C1 MTP `fc` 重叠与融合 `lm_head` epilogue-argmax（`VLLM_QWEN4_FUSED_LM_ARGMAX=1`）**：重叠 MTP `fc_emb` / `fc_hid` 计算并通过 0-LUT 融合 `lm_head` epilogue-argmax 消除 HBM logits 往返写回；
  - **端到端与 40L 实机收益**：40L 实机 Decode 单步耗时降至 `B=4 V=3 @ 512K / 1M` **`15.74 ms`（`+11.9%` vs P3-A）** / **`16.58 ms`（`+14.7%` vs P3-A）**、`B=4 V=4 @ 512K` **`18.17 ms`（`+18.3%`）**、`B=8 V=3 @ 512K` **`23.53 ms`（`+14.6%`）**；端到端 `C=4 522K` `DEC_C` 达 **`548.6 tok/s`**（相对 P3-A `+12.7%`、相对 P2 **`+35.8%`**；warm 复测 `534.7 tok/s`），保持 `C=4 4K`（`560.5 tok/s`）的 **`97.9%`**，`DEC_agg` 达 **`536.0 tok/s`**（`+12.3%` vs P3-A / `+35.4%` vs P2）；结合 P2 的 `DirectChainSink` 跨层硬件链式零排空、HC `T_slot=720` 与 **Decode 感知动态空闲 `16K / 4-Prefill` Lockstep 合批**，长文冷启动 Prefill 达 **22.5K–25.4K tok/s**（`C=4 522K` `PF = 23,944 tok/s`），混合态有活跃 Decode 时即时回落 `8K / 1-Prefill / INTERVAL=4`（`p95 = 357.0 ms`，`maxGap = 409.9 ms`）。
- **3×+ 显存容量释放与真 `4 × 512K` 并发**：结合安全 FP8 量化、权重去重与统一 FP8 KV 管理，11 层 `_comp_summary_cache`（`sub2_mean` BF16）仅占 **`+175 MiB`**，单卡 96 GiB 默认配置下提供 **`4,142,438 tokens`（`3.95× 1M` / `7.90× 512K`）** KV 容量（关分层索引 `4.165M`，`8K` 回退 `4.26M`），满载稳态 **`93,416 / 98,304 MiB`**（22 点矩阵 `+0 MiB` 漂移），彻底消除高并发超长上下文排队与抢占。
- **面向多轮与 RAG 的两级前缀缓存、Option B 零额外传输与宿主机紧缩防护**：自动利用 HBM 空闲空间与可配置宿主机内存缓存长前缀，`512K` 多轮共享前缀 `C=1` TTFT 降至 **`0.337 s`（`63.7×`）**；Option B 集成维持 **`44`** 组 `kv_descs`、**`0` 额外 L2 内存与 PDMA 传输字节**，在 L1/L2 恢复（及 MTP L40 Prefill）后通过单 CCB 24-TPC `build_comp_summary_blocks` 原地重建 11 层 `_comp_summary_cache`（实测 `500K` L1 命中 **`0.948 s / 24.3×`**、强制 L2 **`1.358 s`** 且与 L1 **`100%` 逐比特一致**）；默认 **`VLLM_QWEN4_PREFIX_L2_THP=0`**（`MADV_NOHUGEPAGE`）防止宿主机 `THP defrag=[madvise]` 同步内存紧缩，并配合非阻塞 L2 异步保存背压保护，高并发冷填充零卡顿。
- **完整部署工具链、双模验证与平滑回退**：内置离线 FP8 转换脚本、守护管理脚本、预编译 Docker 镜像（`361033c1242e`，`6.78 GB`，纯净临时目录源码模式 `10/10` + Docker Compose `10/10` 双模验收通过）与 `docker-compose.yml`；启动脚本自动将单卡数字 `HABANA_VISIBLE_MODULES` 同步至 `HLS_MODULE_ID`；同时兼容 Ubuntu 24.04 容器（Python 3.12）与 Ubuntu 22.04 裸机（Python 3.10），全部核心优化均支持通过环境变量一键回退。

---

## 3. 单卡 Intel Gaudi 2（HL-225）实测性能

测试配置：单卡 HL-225（96 GiB HBM2E）、Habana `1.24.2`、`Qwen4-35B-A3B-Gaudi2-FP8`、内置 MTP `K=2`、保留多模态、`max_model_len=1,048,576`、`max_num_seqs=12`，默认生产参数（Phase 13 P0–P4'）。

### 3.1 资源占用与容量

| HBM 模型权重（含 MTP 与多模态） | 单卡主 KV 容量 | 前缀缓存配置 | 宿主机大页 PLE & 满载 HBM 稳态 |
|---:|---:|---|---|
| **`~35.5 GiB`** | **`4,142,438 tokens`**（`3.95× 1M` / **`7.90× 512K`**；11 层 `_comp_summary_cache` 仅 **`+175 MiB`**；关分层索引 `4.165M`，`8K` 回退 `4.26M`，关前缀池 `4.34M–4.57M`） | L1 HBM 状态池 `1.02 GiB`（KV 复用空闲池）+ L2 默认 `50%` 可用内存（Option B `0` 额外 L2/PDMA 字节、维持 `44` `kv_descs`，恢复后单 CCB 24-TPC 原地重建摘要；`VLLM_QWEN4_PREFIX_L2_THP=0` 防 THP 紧缩 + 非阻塞异步背压保护） | PLE `19.07 GiB`（0 HBM）；满载 HBM **`93,416 / 98,304 MiB`**（22 点矩阵全流程 **`+0 MiB`** 漂移） |

### 3.2 纯 Decode 吞吐（512 output tokens）

| 并发 `BS` | 稳态 Greedy | 多样 Prompt Greedy | 多样 Prompt Non-Greedy (`t=0.7, k=20, p=0.95`) |
|---:|---:|---:|---:|
| **`1`** | **`260.4 tok/s`** | `216.6–242.1 tok/s` | `211.6–240.6 tok/s` |
| **`2`** | — | `384.8 tok/s` | `370.8 tok/s` |
| **`4`** | **`556.0 tok/s`** | `523.2–569.6 tok/s` | `486.9–512.1 tok/s` |
| **`8`** | **`719.8 tok/s`** | `731.0 tok/s` | `675.1 tok/s` |
| **`12`** | **`787.8 tok/s`** *(纯 Decode `838`)* | `756.8–818.3 tok/s` | `699.1–757.8 tok/s` |

### 3.3 全栈 Decode 加速与 40L 实机表现（Phase 13 P4' SOTA vs P3-A & P2）

Phase 13 P4' 在 P3-A（`> 64K` 两级 `sub2_mean` 分层 QSA、`<= 64K` 100% 逐比特 1-Level）之上，完整落地了 **P4'-A**（逐比特一致单 24-TPC 融合 FP8 MoE `w13+w2` + `cnt<=3` LPT，`-960` Monitors/40L）、**P4'-B1**（`> 64K` 既有 24 MiB SRAM 内 Request-Shared Top-512 & `Nk=2048` 单 Tile 5-Stage MME SDPA + 无损消除 `hier_s1` SLM 溢出）与 **P4'-C1**（MTP `fc_emb`/`fc_hid` 重叠 + 0-LUT 融合 `lm_head` epilogue-argmax 消除 HBM logits 往返写回）。

**40L 实机 Decode 单步耗时（P4' SOTA vs P3-A，附 P2 1-Level 参考）**：

| 实机配置（`> 64K`） | P2 1-Level 参考 | P3-A 参考 | **P4' SOTA 40L 耗时** | **P4' 相对 P3-A 提速** |
|---|---:|---:|---:|---:|
| **`B=4, V=3 @ 512K`** | `20.18 ms` | `17.19 ms` | **`15.74 ms`** | **`+11.9%`** |
| **`B=4, V=3 @ 1M`** | `27.83 ms` | `18.33 ms` | **`16.58 ms`** | **`+14.7%`** |
| **`B=4, V=4 @ 512K`** | — | — | **`18.17 ms`** | **`+18.3%`** |
| **`B=8, V=3 @ 512K`** | `35.00 ms` | `25.77 ms` | **`23.53 ms`** | **`+14.6%`** |

**端到端 `:8000` 超长上下文与多轮 Decode 对比（P2 → P3-A → P4' SOTA，单卡独占）**：

| 场景 | P2 `DEC_C` | P3-A `DEC_C` | **P4' SOTA `DEC_C`（对比）** | 补充实测指标 |
|---|---:|---:|---|---|
| **`C=4 522K`**（`4/4 [2093K]`） | `404.1 tok/s` | `486.6 tok/s` | **`548.6 tok/s`**（`+12.7%` vs P3-A / **`+35.8%` vs P2**） | warm 复测 `534.7 tok/s`；保持 `C=4 4K`（`560.5`）的 **`97.9%`**；`DEC_agg`: **`536.0 tok/s`**（`+12.3%` vs P3-A / **`+35.4%` vs P2**）；`PF = 23,944 tok/s` |
| **`C=3 522K`** | `340.7 tok/s` | `387.0 tok/s` | **`441.6 tok/s`**（`+14.1%` vs P3-A） | `DEC_agg`: **`428.7 tok/s`**（`+15.8%` vs P3-A） |
| **`C=2 522K`** | `280.6 tok/s` | `319.2 tok/s` | **`348.0 tok/s`**（`+9.0%` vs P3-A） | — |
| **`C=1 522K`** | `199.3 tok/s` | `215.0 tok/s` *(warm)* | **`230.2 tok/s`**（`+17.9%` vs P3-A） | warm 复测 **`224.9 tok/s`**（`+4.6%` vs P3-A） |
| **多轮共享前缀 · `64K C=4`** | — | — | **`557.8 tok/s`**（`+12.6%` vs P3-A） | — |
| **多轮共享前缀 · `256K C=4`** | `424.2 tok/s` | `482.5 tok/s` | **`527.2 tok/s`**（`+9.3%` vs P3-A） | — |
| **多轮共享前缀 · `512K C=4`** | `383.7 tok/s` | `460.5 tok/s` | **`526.2 tok/s`**（`+14.3%` vs P3-A） | `512K C=1` TTFT **`0.337 s`（`63.7×`）** |

### 3.4 长上下文独立冷启动并发（Phase 13 P4' SOTA 22 点矩阵：`4K–522K × C=1..4`）

| 长度档位 | `C=1` `DEC_C` | `C=2` `DEC_C` | `C=3` `DEC_C` | `C=4` `DEC_C`（及 `522K` 聚合/驻留） |
|---|---|---|---|---|
| **4K** | **`222.7`** | — | **`460.7`**（`+9.9%`） | **`560.5`**（`+6.0%`） |
| **32K** | — | **`368.5`** | — | — |
| **64K** | **`230.2`** | — | **`460.3`**（`+12.8%`） | **`531.3`**（`+7.6%`） |
| **128K** | **`224.2`**（`+6.0%`） | **`357.1`**（`+9.1%`） | **`456.0`**（`+13.4%`） | **`538.9`**（`+9.2%`） |
| **256K** | **`222.1`**（`+6.2%`） | **`350.1`**（`+10.1%`） | **`456.7`**（`+17.8%`） | **`535.0`**（`+14.7%`） |
| **522K** | **`230.2`**（`+17.9%`，warm **`224.9`** `+4.6%`） | **`348.0`**（`+9.0%`） | **`441.6`**（`+14.1%`，`DEC_agg 428.7` `+15.8%`） | **`548.6`**（`+12.7%` vs P3-A / **`+35.8%` vs P2**，warm `534.7`） / **`DEC_agg 536.0`**（`+12.3%` vs P3-A / `+35.4%` vs P2） / **`PF 23,944`**（**`4/4 [2093K]` 零抢占**，保持 `4K` 速度的 **`97.9%`**） |

> 单位：`DEC_C` 为真 `C` 路并发稳态 Decode 吞吐（`tok/s`），`DEC_agg` 为全请求聚合 Decode 吞吐（`tok/s`），`PF` 为聚合 Prefill 吞吐（`tok/s`）；括号内未标基线者均为 **P4' 相对 P3-A** 提升。冷启 Prefill 继承 P2 动态空闲 `16K / 4-Prefill` Lockstep 合批与 `DirectChainSink`（`C=1..4 × 64K..522K` 达 `22.5K–25.4K tok/s`，相对 P1 提速 `+4.2% ~ +27.5%`，`C=4 522K` 实测 `PF = 23,944 tok/s`）。

### 3.5 两级前缀缓存加速（多轮长对话、非对齐 RAG 与混合态保护）

| 场景 | 冷启动 TTFT | 命中后 `C=1` TTFT（加速比） | `C=4` 并发命中 / 混合态实测（Phase 13 P4'） |
|---|---:|---|---|
| **多轮共享前缀 · 4K**（L1 HBM） | `0.21 s` | `0.18 s`（`1.2×`） / `DEC_C 243.9` | `0.18..0.63 s` / **`534.0`** / `2.58 s` *(P2 基线)* |
| **多轮共享前缀 · 64K**（L1 HBM） | `2.67 s` | **`0.17 s`（`15.8×`）** | `DEC_C`: **`557.8 tok/s`（`+12.6%` vs P3-A）** |
| **多轮共享前缀 · 256K**（L1 HBM） | `10.31 s` | **`0.26 s`（`39.7×`）** | `DEC_C`: **`527.2 tok/s`（`+9.3%` vs P3-A）** |
| **多轮共享前缀 · 512K**（L1 HBM） | `22.60 s` | **`0.337 s`（`63.7×`）** | `DEC_C`: **`526.2 tok/s`（`+14.3%` vs P3-A）** |
| **L1/L2 前缀恢复与 Option B（`500K`）** | `23.92 s` *(E2E)* | `500K` L1 **`0.948 s`（`24.3×`）**；强制 L2 **`1.358 s`**（逐比特一致） | L2 恢复后单 CCB 24-TPC 原地重建摘要，与 L1 **`100%` 逐比特一致**，`0` 额外 L2/PDMA 字节 |
| **非对齐 RAG（零拆分，`32K 污染 last_128` / `128K System+长Q`）** | `1.43 s` / `5.26 s` | Warm1 `3.5×–21.8×` · **Warm2 `10.3×–24.2×`** *(P1 8 场景 `8.8×–66.5×`)* | `0.16..0.56 s` (`0.83 s`) / `0.25..0.71 s` (`1.64 s`) |
| **混合态活跃 Decode 保护（`C=2 4K` 生成中注入 `2×128K` 冷 Prefill）** | `6.51 s` / `13.06 s` | 即时回落 `8K / 1-Prefill / INTERVAL=4` | P4' 两条 Decode 流全程 **`p95 = 357.0 ms`**（`maxGap = 409.9 ms`，零 `16K` 毛刺） |

- **质量与双模回归验证（Phase 13 P4'）**：22 点长文矩阵冷启埋针 **`162/162（100%）`**、`max_rep = 0.000`；10 轮超长对话 `S1-128K + S2-512K` 命中 **`61/61（100%）`**；`500K` L1 **`0.948 s（24.3×）`** / L2 **`1.358 s`** 逐比特一致；全程 `ERROR=0 / Preemption=0 / FusedGreedy miss=0 / not warmed-up=0 / fallback=0`，Thinking ON/OFF、Tool Calling、多模态 Vision、`/v1/responses`、RAG 与混合态全部通过；全量单元测试 **`357/357 PASS`**，自定义算子 **`83/83` Direct + `27` Stage 0** 全部经反汇编核验 **`0-LUT`**；**双模发版验收通过**：纯净临时目录源码模式 **`10/10 PASS`** + Docker Compose 镜像（`361033c1242e`，`6.78 GB`）**`10/10 PASS`**。

---

## 4. BF16 → Gaudi 2 Safe FP8 模型转换

原版无损 BF16 `Qwen/Qwen4-35B-A3B` 约 `105.84 GiB`（33 分片）。使用 [`examples/convert_qwen4_gaudi2_fp8.py`](examples/convert_qwen4_gaudi2_fp8.py) 离线转换为 **Gaudi 2 Safe FP8**（约 `55.7 GiB`）后，即可在单卡 96 GiB 上启用 Direct 引擎、大页内存 PLE、统一 FP8 KV、MTP `K=2`、两级前缀缓存与原生 **1M 上下文**。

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
| `--quantize-ple` | 关闭 | 量化 128 个 PLE N-gram 分片（`38.15 → 19.07 GiB`），供 2 MiB THP Host PMMU（0 HBM）或 HBM 端上直查；**单卡 1M 强烈建议开启** |
| `--fp8-max` | `224.0` | FP8 裁剪上限，必须 `<= 224.0`（保证字节幅值 `<= 0x76` 零 NaN） |
| `--workers` | `8` | 并行转换的 CPU 工作线程数 |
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

随后安装 `vllm` 与 `vllm-gaudi` 并编译 Gaudi 2 算子与 Direct 运行时：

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

# 6. 编译 Qwen4 TPC-C 算子库与 Direct 3-Engine 运行时
python tools/build_qwen4_tpc.py --ensure
python tools/build_qwen4_tpc.py --check
python tools/build_qwen4_direct.py
# 或直接执行：make kernels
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
# 按需覆盖前缀缓存或绑定单卡（module_id 由 hl-smi 查看）
# VLLM_QWEN4_PREFIX_RAM_LIMIT="${VLLM_QWEN4_PREFIX_RAM_LIMIT:-50%}"
# HABANA_VISIBLE_MODULES="${HABANA_VISIBLE_MODULES:-6}"
EOF

~/vllm-hpu/qwen4.sh start --warmup   # 启动并预热 Recipe 缓存
~/vllm-hpu/qwen4.sh status           # 查看进程、端口与已加载模型
~/vllm-hpu/qwen4.sh logs -f          # 实时查看日志
~/vllm-hpu/qwen4.sh restart --warmup # 重启
~/vllm-hpu/qwen4.sh stop             # 优雅停止
```

**可选全桶预热**（服务启动默认开启轻预热 `VLLM_QWEN4_LIGHT_WARMUP=1`，冷启首单前缀命中即达 `~0.12 s`；如需将全部交互/长文/多模态图编译持久化到 `PT_HPU_RECIPE_CACHE_CONFIG`，可手动运行一次）：

```bash
python examples/warmup_qwen4_server.py --base-url http://127.0.0.1:8000
```

---

## 6. 运行方式二：Docker Compose 快速启动

镜像基于 `intel/gaudi-pytorch-installer:1.24.2-481-ptfork-2.13.0-ubuntu24.04`（Python 3.12，原生支持 `vLLM 0.33.0` 并内置 Habana Python 3.12 兼容防护），已内置上游 `vllm@937ab3837e`、`vllm-gaudi` 插件以及**全部预编译完成的 Phase 13 P0–P4' Direct 运行时与 `83` 枚 Direct + `27` 枚 Stage 0 0-LUT TPC-C 算子**（已发布镜像 `docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2` / `:gaudi2-1.24.2-qwen4` / `:latest`，ID `361033c1242e`、`6.78 GB`，已通过 Docker Compose `10/10` 实机验收）。

[`docker-compose.yml`](docker-compose.yml) 默认直接透传 `/dev/accel` 与 `/dev/infiniband`（Habana `1.24.2` 单卡初始化亦需 `ibv`，**无需安装 `habana-container-runtime`**），使用独立容器共享内存 `shm_size: 16gb`（可通过 `SHM_SIZE` 覆盖；避免 `--ipc=host` 将容器内 `root` 属主的 `/dev/shm/mem_usage_accel*` 泄漏到宿主机 `/dev/shm`，导致非 root 宿主机 HPU 服务在 `fs.protected_regular>=1` 下无法向 `hl-smi` 上报真实显存），并自动挂载：
- `~/.cache/huggingface` → `/root/.cache/huggingface`（HuggingFace 模型与缓存，可通过 `HF_CACHE_DIR` 覆盖）
- `~/.cache/vllm-gaudi-qwen4` → `/cache/vllm-gaudi-qwen4`（Synapse Recipe 与 MME 描述符持久化缓存，可通过 `CACHE_DIR` 覆盖）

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
# 前缀缓存与显存按需覆盖（docker-compose.yml 已标明全部默认值）
# VLLM_QWEN4_PREFIX_CACHE=1
# VLLM_QWEN4_PREFIX_RAM_LIMIT=50%   # 支持比例（50% / 0.5）、绝对容量（48G / 32768M / 48）或 0 关闭 L2
# GPU_MEMORY_UTILIZATION=0.94       # 留空自动适配（默认模式 0.94，回退模式 0.88）
# HABANA_VISIBLE_MODULES=6
# SHM_SIZE=16gb
# HF_ENDPOINT=https://hf-mirror.com
# HF_TOKEN=hf_xxx
```

> **说明**：`.env` 仅用于替换 `docker-compose.yml` 中声明的 `${VAR}` 与 `environment:` 列表项（上面示例及全部 Qwen4 开关均已声明且带默认值，可直接生效）；若需向容器追加未在 `docker-compose.yml` 中列出的自定义变量，请同时加到 `environment:` 下。此外 `~` 仅在 `volumes` 路径（如 `MODEL_ROOT`、`HF_CACHE_DIR`、`CACHE_DIR`）中会自动展开。

### 6.2 容器内预热与查看状态

```bash
docker compose ps
docker compose logs -f vllm-gaudi

# 可选：等待 healthcheck 变为 healthy 后执行一次全量预热（Recipe 缓存写入 ~/.cache/vllm-gaudi-qwen4）
docker compose --profile warmup run --rm warmup
```

### 6.3 使用同一镜像运行其他模型

```bash
docker run --rm -it \
  --device=/dev/accel:/dev/accel \
  --device=/dev/infiniband:/dev/infiniband \
  --shm-size=16g --cap-add=SYS_NICE --ulimit memlock=-1:-1 \
  -p 8000:8000 \
  -v /path/to/Your-Other-Model:/models/local:ro \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v ~/.cache/vllm-gaudi-qwen4:/cache/vllm-gaudi-qwen4 \
  docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2 \
  vllm serve /models/local --host 0.0.0.0 --port 8000
```

### 6.4 从源码自行构建镜像（支持 `Makefile` 一键打包）

```bash
# 一键构建（默认同时打标 :gaudi2-1.24.2、:gaudi2-1.24.2-qwen4 与 :latest）
make build

# 容器内离线自检（验证插件挂载点、Direct 运行时与 TPC-C 算子产物）
make verify

# 分阶段推送：先推内部暂存仓验证，通过后再推 Docker Hub（可在被忽略的 .make.env 中配置 STAGING_IMAGE）
make build verify STAGING_IMAGE=my.registry.example/gaudi/vllm-gaudi
make push-staging STAGING_IMAGE=my.registry.example/gaudi/vllm-gaudi
# 服务器拉取容器运行验证通过后：
make push-public

# 或一键构建 + 自检 + 全量推送：
make release

# 如需测试更新的上游 vLLM commit 或覆盖模型后缀：
make build VLLM_COMMIT=<new-commit-sha> MODEL_SUFFIX=qwen4
```

> 也可直接使用原生 `docker build -f Dockerfile.gaudi2 -t docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2 .`。

---

## 7. 接口验证与常用环境变量

### 快速冒烟测试

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/health && echo " OK"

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

### 常用环境变量

完整默认项见 [`docker-compose.yml`](docker-compose.yml) 与 [`examples/serve_qwen4_35b_a3b_gaudi2.sh`](examples/serve_qwen4_35b_a3b_gaudi2.sh)，以下为日常最常用的调优与回退开关：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `MAX_MODEL_LEN` / `MAX_NUM_SEQS` | `1048576` / `12` | 最大上下文长度与最大并发序列数 |
| `MAX_NUM_BATCHED_TOKENS` | 自动（`16384` / `8320`） | 开启空闲 Prefill 合批时默认跟随 `VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET`（`16384`）；关闭时回退 `8320` |
| `MTP_TOKENS` | `2` | 内置投机解码步数：`0`（关闭）/ `1` / `2`（推荐） |
| `LANGUAGE_MODEL_ONLY` | `0` | 设为 `1` 关闭多模态视觉分支（纯文本模式） |
| `HABANA_VISIBLE_MODULES` | 未设置 | 多卡宿主机按 `hl-smi` 的 `module_id` 绑定单卡（裸机单卡数字 ID 会自动同步至 `HLS_MODULE_ID`） |
| `GPU_MEMORY_UTILIZATION` | 自动（`0.94` / `0.88`） | 默认模式下自动取 `0.94`，任一回退模式自动降为 `0.88` |
| `VLLM_HPU_IDLE_PREFILL_BATCHING` | `1` | **Phase 13 P2**：Decode 感知动态空闲 Prefill 合批总开关；设为 `0` 一键回退纯 P1（`8320 / 1-Prefill / 8192`） |
| `VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET` | `16384` | 空闲态（无活跃 Decode）单步 Prefill token 预算；有活跃 Decode 时自动回落 `8320` |
| `VLLM_HPU_IDLE_MAX_PREFILLS_PER_STEP` | `4` | 空闲态单步最多合批 Prefill 请求数（Lockstep 轮转推进）；活跃 Decode 时自动回落 `1` |
| `VLLM_HPU_IDLE_SINGLE_PREFILL_CHUNK_CAP` | `16384` | 空闲态仅 1 条待 Prefill 时的单请求分块上限（`1×16K`）；多条并发时保持 `8192`（`2×8K` / `4×4K`） |
| `VLLM_QWEN4_MULTI_PREFILL` | `1` | 启用 Direct 多序列 1D 紧致合批 Prefill；设为 `0` 回退单序列执行 |
| `VLLM_QWEN4_PREFILL_CHAIN` | `1` | 启用跨层 `DirectChainSink` 硬件链式零排空提交；设为 `0` 回退逐子模块同步执行 |
| `VLLM_QWEN4_MOE_SINGLE_STAGE` | `0` | 可选单阶段 48 MiB SRAM 融合 MoE（`32K` 可省 `1.16 GiB` HBM scratch，略慢 `~8.7 ms/40L`；默认 `0` 用更快的 2-Stage Rolling-SRAM） |
| `VLLM_QWEN4_GDN_SRAM4` | `0` | 可选 GDN `nw=4` SRAM 驻留（单长序列 `1×16K/32K` 略快；默认 `0` 兼顾 `8K` 与多序列合批） |
| `VLLM_QWEN4_GDN_SCAN4` | `0` | 可选 0-LUT GDN 4-chunk 结合律并行前缀扫描（硅上与 `v10` 三槽流水持平，默认 `0` 保留开关） |
| `VLLM_QWEN4_QSA_HIER_INDEX` | 脚本 `1`（`envs.py` 默认 `0`） | **Phase 13 P3-A**：启用 `> 64K` 两级子块均值分层 QSA Decode 索引器；设为 `0` 一键 100% 回退 1-Level（`<= 64K` 始终逐比特一致） |
| `VLLM_QWEN4_QSA_HIER_MODE` | `sub2_mean` | 分层摘要粒度：`sub2_mean`（默认，每块 2×16 压缩组，11 层 `+175 MiB`）；可选 `sub4_mean`（4×8） |
| `VLLM_QWEN4_QSA_HIER_CAND_BLKS` | `256` | Stage 1 粗筛保留进入 Stage 2 精排的候选块数（`[64, 512]` 内 64 对齐；默认 `256`，可选 `384`） |
| `VLLM_QWEN4_QSA_HIER_MIN_BLKS` | `1024` | 触发两级分层索引的最小 KV 块数阈值（默认 `1024`，即 `> 64K` 激活） |
| `VLLM_QWEN4_QSA_SHARED_V_TOPK` | 脚本 `1`（`envs.py` 默认 `0`） | **Phase 13 P4'-B1**：在 `> 64K` 分层 QSA + 统一 FP8 KV + 投机解码（`V>1`）下启用 Request-Shared Top-512 与 `Nk=2048` 单 Tile 5-Stage MME SDPA（复用既有 24 MiB SRAM，`<= 64K` 保持 100% 逐比特 1-Level）；设为 `0` 一键回退逐 token Top-512 / SDPA（P3-A 行为） |
| `VLLM_QWEN4_FUSED_MOE_W13_W2` | `1` | **Phase 13 P4'-A**：启用 100% 逐比特一致的单 24-TPC 融合 FP8 MoE `w13+w2` 内核（40 层减少 `960` 个 Monitor）；设为 `0` 一键回退分离的 `w13` + `w2` 路径 |
| `VLLM_QWEN4_FUSED_MOE_MAX_CNT` | `3` | **Phase 13 P4'-A**：融合 FP8 MoE `w13+w2` 热专家去重与负载均衡 LPT 调度的单组最大 token 计数上限（可选 `2` 或 `3`，默认 `3`） |
| `VLLM_QWEN4_FUSED_LM_ARGMAX` | `1` | **Phase 13 P4'-C1**：启用 MTP `fc_emb`/`fc_hid` 重叠与 0-LUT 融合 `lm_head` epilogue-argmax（消除 HBM logits 往返写回）；设为 `0` 一键回退分离的 `lm_head` + `argmax` 路径 |
| `VLLM_QWEN4_PREFIX_CACHE` | `1` | 启用 HBM + 内存两级前缀缓存；设为 `0` 关闭 |
| `VLLM_QWEN4_PREFIX_RAM_LIMIT` | `50%` | L2 内存前缀缓存上限：支持比例（`50%` / `0.5`）、绝对值（`48G` / `32768M`）或 `0` 关闭 L2 |
| `VLLM_QWEN4_PREFIX_CKPT_STRIDE` / `_L1_CKPTS` | `32768` / `16` | 前缀状态检查点步长与 HBM 保留槽位数 |
| `VLLM_QWEN4_PREFIX_L2_PMMU` | `1` | 启用 L2 零拷贝内存传输；设为 `0` 回退兼容拷贝 |
| `VLLM_QWEN4_PREFIX_L2_THP` | `0` | L2 Slab 默认使用 `MADV_NOHUGEPAGE`（`0`）防止宿主机 `THP defrag=[madvise]` 同步内存紧缩；设为 `1` 切回旧版 2 MiB THP |
| `ENABLE_PREFIX_CACHING` | `0` | 默认关闭上游 APC；设为 `1` 可强制切回上游原生前缀缓存 |
| `VLLM_QWEN4_PLE_MODE` | `auto` | PLE 存放位置：`auto`（优先大页内存释放 HBM）/ `thp` / `hbm` / `cpu` / `disk` |
| `VLLM_QWEN4_LIGHT_WARMUP` | `1` | 启动时自动轻预热，消除冷启首单延迟毛刺 |
| `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL` | `4` | 活跃 Decode 存在时，长文 Prefill 与并发 Decode 交错周期（更重单流平滑度可调高至 `8–16`） |
| `VLLM_QWEN4_UNIFIED_FP8_KV` / `_DIRECT_NATIVE_WEIGHTS` | `1` / `1` | 统一 FP8 主 KV 与权重去重；设为 `0` 可一键回退旧版 BF16 主 KV |
| `VLLM_QWEN4_DIRECT_ENGINE` / `_PREFILL` | `1` / `1` | 高性能 Direct 引擎开关；设为 `0` 一键回退 Stage 0 |
| `VLLM_QWEN4_DISABLE_TPC` | `0` | 设为 `1` 关闭全部自定义 TPC-C 算子，回退纯 PyTorch |

---

## 8. 同步上游 `vllm` 与单元测试

- **同步上游 `vllm`**：常规升级同步上游 `vllm-project/vllm-gaudi` 及其对应的 `VLLM_STABLE_COMMIT`；小步 bugfix 可直接更新 `VLLM_COMMIT` 回归验证；紧急热修优先写在 [`vllm_gaudi/patches.py`](vllm_gaudi/patches.py)，不维护 `vllm` fork。
- **运行单元测试**（需 Gaudi 2 环境，现行 **`357/357 PASS`**，全部 **`83/83` Direct + `27` Stage 0** 枚自定义 TPC-C `.o` 内核经反汇编核验 `0-LUT`；若使用第 5.2 节新建的纯净 `.venv`，请先执行 `pip install pytest` 安装测试框架）：

```bash
# 纯净 .venv 首次运行单元测试前：
# pip install pytest
make test
```

---

## 上游参考

- [vllm-project/vllm](https://github.com/vllm-project/vllm)
- [vllm-project/vllm-gaudi](https://github.com/vllm-project/vllm-gaudi) · [Documentation](https://vllm-gaudi.readthedocs.io/en/latest/index.html)
- [Intel® Gaudi® Documentation](https://docs.habana.ai/en/latest/index.html)
