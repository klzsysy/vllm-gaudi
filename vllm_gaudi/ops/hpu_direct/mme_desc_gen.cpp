// SPDX-License-Identifier: Apache-2.0
// Standalone pure-CPU Gaudi2 MME descriptor generator using libSynapse.so.
// Compiles a single 1-node GEMM graph with SRAM slicing disabled, parses every
// activation and both MME engines from Synapse's exact per-activation
// `mme_debug/act_{a}_mme_descriptor_dump_{e}.txt` (immune to recipe blob
// deduplication), and cross-verifies act_0 bit-for-bit against the serialized
// recipe binary!

#include "mme_desc_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "/usr/include/habanalabs/synapse_api.h"

namespace {

using namespace vllm_direct;

synDataType to_syn_dtype(MmeDtype dt) {
  switch (dt) {
    case MmeDtype::FP8_E4M3:
      return syn_type_fp8_143;
    case MmeDtype::BF16:
      return syn_type_bf16;
    case MmeDtype::FP32:
      return syn_type_float;
  }
  return syn_type_bf16;
}

std::vector<uint32_t> extract_all_hex(const std::string& line) {
  std::vector<uint32_t> out;
  const char* p = line.c_str();
  while ((p = std::strstr(p, "0x")) != nullptr) {
    char* endp = nullptr;
    unsigned long long v = std::strtoull(p, &endp, 16);
    out.push_back(static_cast<uint32_t>(v));
    p = endp;
  }
  return out;
}

std::vector<uint64_t> extract_all_hex64(const std::string& line) {
  std::vector<uint64_t> out;
  const char* p = line.c_str();
  while ((p = std::strstr(p, "0x")) != nullptr) {
    char* endp = nullptr;
    unsigned long long v = std::strtoull(p, &endp, 16);
    out.push_back(static_cast<uint64_t>(v));
    p = endp;
  }
  return out;
}

bool parse_dump_file(const std::string& path,
                     const std::array<uint32_t, kMmeRegWords>& tail_defaults,
                     MmeActivationDesc& act) {
  std::ifstream ifs(path);
  if (!ifs) return false;

  act = MmeActivationDesc{};
  act.commit_reg = 0x3ffu;
  // Seed trailing hardware defaults (rateLimiter [165], PCU [167..168], etc.)
  for (size_t i = 165; i < kMmeRegWords; ++i) {
    act.regs[i] = tail_defaults[i];
  }

  std::string line;
  std::string section;
  uint32_t conv_w[5] = {0, 0, 0, 0, 0};

  while (std::getline(ifs, line)) {
    if (line.find("BaseAddrCout1:") != std::string::npos) {
      auto hs = extract_all_hex64(line);
      if (hs.size() >= 4) {
        act.c1_offset = hs[0];
        act.c0_offset = hs[1];
        act.a_offset = hs[2];
        act.b_offset = hs[3];
      }
      continue;
    }
    if (line.find("Brains:") != std::string::npos) {
      section = "Brains";
      continue;
    }
    if (line.find("Header:") != std::string::npos) {
      section = "Header";
      continue;
    }
    if (line.find("Ctrl:") != std::string::npos) {
      section = "Ctrl";
      continue;
    }
    if (line.find("Tensor: tensorA") != std::string::npos) {
      section = "TensorA";
      continue;
    }
    if (line.find("Tensor: tensorB") != std::string::npos) {
      section = "TensorB";
      continue;
    }
    if (line.find("Tensor: tensorCout") != std::string::npos) {
      section = "TensorCout";
      continue;
    }
    if (line.find("SyncObject:") != std::string::npos) {
      section = "SyncObject";
      continue;
    }
    if (line.find("AguIn:") != std::string::npos) {
      section = "AguIn";
      continue;
    }
    if (line.find("AguOut:") != std::string::npos) {
      section = "AguOut";
      continue;
    }
    if (line.find("Conv:") != std::string::npos) {
      section = "Conv";
      continue;
    }
    if (line.find("OuterLoop:") != std::string::npos) {
      section = "OuterLoop";
      continue;
    }
    if (line.find("SBRepeat:") != std::string::npos) {
      section = "SBRepeat";
      continue;
    }
    if (line.find("Fp8Bias:") != std::string::npos) {
      section = "Fp8Bias";
      continue;
    }
    if (line.find("AxiUserData:") != std::string::npos) {
      section = "AxiUserData";
      continue;
    }
    if (line.find("PerfEvent:") != std::string::npos) {
      section = "PerfEvent";
      continue;
    }

    if (line.find("spatialSizeMinus1A") != std::string::npos) {
      auto hs = extract_all_hex(line);
      if (hs.size() >= 3) {
        act.regs[135] = hs[0];
        act.regs[136] = hs[1];
        act.regs[157] = hs[2];
      }
      continue;
    }
    if (line.find("numIterationsMinus1") != std::string::npos) {
      auto hs = extract_all_hex(line);
      if (!hs.empty()) act.regs[162] = hs[0];
      continue;
    }

    // Parse section-specific dw[] / roiBaseOffset / Fp8Bias lines.
    auto parse_indexed_dw = [&](size_t base_word) {
      const char* p = line.c_str();
      while ((p = std::strstr(p, "dw[")) != nullptr) {
        char* end1 = nullptr;
        unsigned long idx = std::strtoul(p + 3, &end1, 10);
        const char* hx = std::strstr(end1, "0x");
        if (!hx) break;
        char* end2 = nullptr;
        unsigned long long v = std::strtoull(hx, &end2, 16);
        if (base_word + idx < kMmeRegWords) {
          act.regs[base_word + idx] = static_cast<uint32_t>(v);
        }
        p = end2;
      }
    };

    if (section == "Brains") {
      parse_indexed_dw(8);
    } else if (section == "Header") {
      parse_indexed_dw(10);
    } else if (section == "Ctrl") {
      parse_indexed_dw(12);
    } else if (section == "TensorA") {
      parse_indexed_dw(14);
    } else if (section == "TensorB") {
      parse_indexed_dw(36);
    } else if (section == "TensorCout") {
      parse_indexed_dw(58);
    } else if (section == "SyncObject") {
      parse_indexed_dw(80);
    } else if (section == "AguIn" && line.find("aguIn[") != std::string::npos) {
      const char* p = std::strstr(line.c_str(), "aguIn[");
      int idx = std::atoi(p + 6);
      int ms = (line.find("[SLAVE]") != std::string::npos) ? 1 : 0;
      const char* lb = std::strstr(p, ": [");
      if (lb) {
        int vals[5] = {0, 0, 0, 0, 0};
        if (std::sscanf(lb + 2, "[%d, %d, %d, %d, %d]", &vals[0], &vals[1],
                        &vals[2], &vals[3], &vals[4]) == 5) {
          size_t base = 85u + size_t(idx * 2 + ms) * 5u;
          for (int k = 0; k < 5; ++k) {
            act.regs[base + k] = static_cast<uint32_t>(vals[k]);
          }
        }
      }
    } else if (section == "AguOut" && line.find("aguOut[") != std::string::npos) {
      const char* p = std::strstr(line.c_str(), "aguOut[");
      int idx = std::atoi(p + 7);
      int ms = (line.find("[SLAVE]") != std::string::npos) ? 1 : 0;
      const char* lb = std::strstr(p, ": [");
      if (lb) {
        int vals[5] = {0, 0, 0, 0, 0};
        if (std::sscanf(lb + 2, "[%d, %d, %d, %d, %d]", &vals[0], &vals[1],
                        &vals[2], &vals[3], &vals[4]) == 5) {
          size_t base = 137u + size_t(idx * 2 + ms) * 5u;
          for (int k = 0; k < 5; ++k) {
            act.regs[base + k] = static_cast<uint32_t>(vals[k]);
          }
        }
      }
    } else if (section == "Conv") {
      if (line.find("dw[0]:") != std::string::npos) {
        auto hs = extract_all_hex(line);
        if (!hs.empty()) act.regs[158] = hs[0];
      } else if (line.find("w[1]:") != std::string::npos) {
        auto hs = extract_all_hex(line);
        if (hs.size() >= 4) {
          conv_w[1] = hs[0];
          conv_w[2] = hs[1];
          conv_w[3] = hs[2];
          conv_w[4] = hs[3];
          act.regs[159] = (conv_w[1] & 0xFFFFu) | ((conv_w[2] & 0xFFFFu) << 16);
          act.regs[160] = (conv_w[3] & 0xFFFFu) | ((conv_w[4] & 0xFFFFu) << 16);
        }
      }
    } else if (section == "OuterLoop" && line.find("dw:") != std::string::npos) {
      auto hs = extract_all_hex(line);
      if (!hs.empty()) act.regs[161] = hs[0];
    } else if (section == "SBRepeat" && line.find("dw:") != std::string::npos) {
      auto hs = extract_all_hex(line);
      if (!hs.empty()) act.regs[163] = hs[0];
    } else if (section == "Fp8Bias" && line.find("a:") != std::string::npos) {
      auto hs = extract_all_hex(line);
      if (hs.size() >= 3) {
        act.regs[164] =
            (hs[0] & 0xFu) | ((hs[1] & 0xFu) << 4) | ((hs[2] & 0xFu) << 8);
      }
    } else if (section == "AxiUserData" && line.find("dw:") != std::string::npos) {
      auto hs = extract_all_hex(line);
      if (!hs.empty()) act.regs[166] = hs[0];
    }
  }
  return true;
}

// Read the exact 174-word act_0 body from test.recipe to extract rate_limiter
// (regs[165]) and cross-verify our dump parser bit-for-bit!
bool read_act0_from_recipe(const std::string& rec_path,
                           std::array<uint32_t, kMmeRegWords>& out_e0) {
  std::ifstream ifs(rec_path, std::ios::binary | std::ios::ate);
  if (!ifs) return false;
  size_t sz = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0);
  std::vector<uint8_t> rec(sz);
  ifs.read(reinterpret_cast<char*>(rec.data()), sz);
  auto rd32 = [&](size_t off) -> uint32_t {
    uint32_t v = 0;
    std::memcpy(&v, rec.data() + off, 4);
    return v;
  };
  for (size_t off = 0; off + 8 + kMmeBodyWords * 4 <= rec.size(); off += 4) {
    uint32_t w0 = rd32(off);
    uint32_t w1 = rd32(off + 4);
    if (((w1 >> 24) & 0x1Fu) == 2u && ((w1 >> 8) & 0xFFFFu) == kMmeBodyRegOffset &&
        w0 == (kMmeBodyWords / 2u)) {
      out_e0.fill(0);
      for (size_t i = 0; i < kMmeBodyWords; ++i) {
        out_e0[8 + i] = rd32(off + 8 + i * 4);
      }
      return true;
    }
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 11) {
    std::fprintf(
        stderr,
        "Usage: %s <M> <K> <N> <in_dt:0=fp8,1=bf16,2=fp32> <out_dt> "
        "<transA:0|1> <transB:0|1> <biasA> <biasB> <out_path>\n",
        argv[0]);
    return 1;
  }
  MmeShapeKey key;
  key.M = static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 10));
  key.K = static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10));
  key.N = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10));
  key.in_dtype = static_cast<MmeDtype>(std::atoi(argv[4]));
  key.out_dtype = static_cast<MmeDtype>(std::atoi(argv[5]));
  key.trans_a = std::atoi(argv[6]) != 0;
  key.trans_b = std::atoi(argv[7]) != 0;
  key.fp8_bias_a = static_cast<uint8_t>(std::atoi(argv[8]));
  key.fp8_bias_b = static_cast<uint8_t>(std::atoi(argv[9]));
  std::string out_path = argv[10];

  // Use caller-provided isolated temp dir (so HABANA_LOGS/LOG_LEVEL_ALL were set
  // BEFORE libSynapse.so static constructors ran!), or fallback to cwd.
  std::string tmp_dir = (argc >= 12) ? std::string(argv[11])
                                     : std::filesystem::current_path().string();
  key.batch = (argc >= 13)
                  ? std::max<uint32_t>(1u, static_cast<uint32_t>(std::strtoul(argv[12], nullptr, 10)))
                  : 1u;
  if (chdir(tmp_dir.c_str()) != 0) return 10;

  synStatus st = synInitialize();
  if (st != synSuccess) {
    std::fprintf(stderr, "[vllm_mme_desc_gen] synInitialize failed: %d\n", (int)st);
    return 2;
  }
  synConfigurationSet("ENABLE_EXPERIMENTAL_FLAGS", "true");
  synConfigurationSet("SRAM_SLICER_MAX_CAPACITY_BYTES", "0");
  synConfigurationSet("PRINT_MME_DESCRIPTORS", "true");

  synGraphHandle g = nullptr;
  st = synGraphCreate(&g, synDeviceGaudi2);
  if (st != synSuccess) {
    synDestroy();
    return 3;
  }

  auto make_tensor = [&](const char* name, uint32_t fast_dim, uint32_t slow_dim,
                         synDataType dt, bool is_fp8, uint8_t bias) -> synTensor {
    synSectionHandle sec = nullptr;
    synSectionCreate(&sec, 0, g);
    synSectionSetPersistent(sec, true);
    synTensorDescriptor desc{};
    desc.m_dataType = dt;
    if (key.batch > 1) {
      desc.m_dims = 3;
      desc.m_sizes[0] = fast_dim;
      desc.m_sizes[1] = slow_dim;
      desc.m_sizes[2] = key.batch;
    } else {
      desc.m_dims = 2;
      desc.m_sizes[0] = fast_dim;
      desc.m_sizes[1] = slow_dim;
    }
    desc.m_name = name;
    synTensor t = nullptr;
    synTensorCreate(&t, &desc, sec, 0);
    if (is_fp8) {
      synFpQuantParam qp{1.0f, bias};
      synFpQuantMetadata qm{syn_type_fp8_143, &qp, 1};
      synTensorSetQuantizationData(t, SYN_FP_QUANT_METADATA, &qm, sizeof(qm));
    }
    return t;
  };

  synDataType in_dt = to_syn_dtype(key.in_dtype);
  synDataType out_dt = to_syn_dtype(key.out_dtype);
  bool in_fp8 = (key.in_dtype == MmeDtype::FP8_E4M3);
  bool out_fp8 = (key.out_dtype == MmeDtype::FP8_E4M3);

  synTensor A = make_tensor("A", key.trans_a ? key.M : key.K,
                            key.trans_a ? key.K : key.M, in_dt, in_fp8,
                            key.fp8_bias_a);
  synTensor B = make_tensor("B", key.trans_b ? key.K : key.N,
                            key.trans_b ? key.N : key.K, in_dt, in_fp8,
                            key.fp8_bias_b);
  synTensor C = make_tensor("C", key.N, key.M, out_dt, out_fp8, 7);

  synGEMMParams params{key.trans_a, key.trans_b};
  synTensor ins[2] = {A, B};
  synTensor outs[1] = {C};
  const char* guid = (key.batch > 1) ? "batch_gemm" : "gemm";
  st = synNodeCreate(g, ins, outs, 2, 1, &params, sizeof(params), guid,
                     "gemm0", nullptr, nullptr);
  if (st != synSuccess) {
    synDestroy();
    return 4;
  }

  synRecipeHandle rec = nullptr;
  st = synGraphCompile(&rec, g, "vllm_mme_desc", nullptr);
  if (st != synSuccess) {
    std::fprintf(stderr, "[vllm_mme_desc_gen] synGraphCompile failed: %d\n", (int)st);
    synDestroy();
    return 5;
  }
  std::string rec_path = tmp_dir + "/t.recipe";
  synRecipeSerialize(rec, rec_path.c_str());
  synRecipeDestroy(rec);
  synGraphDestroy(g);
  synDestroy();

  std::array<uint32_t, kMmeRegWords> ref_e0{};
  ref_e0[165] = 0x00040404u;
  bool has_ref = read_act0_from_recipe(rec_path, ref_e0);

  MmeGemmProgram prog;
  prog.key = key;
  for (int act_idx = 0; ; ++act_idx) {
    std::string f0 = tmp_dir + "/mme_debug/act_" + std::to_string(act_idx) +
                     "_mme_descriptor_dump_0.txt";
    std::string f1 = tmp_dir + "/mme_debug/act_" + std::to_string(act_idx) +
                     "_mme_descriptor_dump_1.txt";
    if (!std::filesystem::exists(f0) && !std::filesystem::exists(f1)) break;
    if (std::filesystem::exists(f0)) {
      MmeActivationDesc d0;
      if (!parse_dump_file(f0, ref_e0, d0)) return 8;
      prog.eng_acts[0].push_back(d0);
    }
    if (std::filesystem::exists(f1)) {
      MmeActivationDesc d1;
      if (!parse_dump_file(f1, ref_e0, d1)) return 8;
      prog.eng_acts[1].push_back(d1);
    }
  }

  if (prog.eng_acts[0].empty() || prog.eng_acts[1].empty()) {
    std::fprintf(stderr, "[vllm_mme_desc_gen] No dumped descriptors in %s/mme_debug\n",
                 tmp_dir.c_str());
    return 9;
  }

  // Self-verify parsed act_0 e0 against binary recipe (all 174 body words!).
  if (has_ref) {
    for (size_t i = 8; i < kMmeRegWords; ++i) {
      if (prog.eng_acts[0][0].regs[i] != ref_e0[i]) {
        std::fprintf(
            stderr,
            "[vllm_mme_desc_gen] WARNING word[%zu] (0x%04zx): parsed=0x%08x recipe=0x%08x\n",
            i, size_t(kMmeDescBaseRegOffset + i * 4),
            prog.eng_acts[0][0].regs[i], ref_e0[i]);
      }
    }
  }

  std::string tmp_out = out_path + ".tmp";
  if (!MmeDescCache::save_file(tmp_out, prog)) {
    return 11;
  }
  std::rename(tmp_out.c_str(), out_path.c_str());
  return 0;
}
