// SPDX-License-Identifier: Apache-2.0
// On-demand offline CPU MME descriptor cache for Gaudi2 Direct 3-Engine runtime.
#pragma once

#include <array>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace vllm_direct {

// Gaudi2 MME register file window written via QMAN WREG_BULK/WREG_32:
//   0xb004 : MME_CTRL_LO_CMD (kick register, written after descriptor setup)
//   0xb008 .. 0xb2dc : 182 uint32_t registers:
//     [0..1]   (0xb008) BaseAddrCout1 (lo, hi)
//     [2..3]   (0xb010) BaseAddrCout0 (lo, hi)
//     [4..5]   (0xb018) BaseAddrA     (lo, hi)
//     [6..7]   (0xb020) BaseAddrB     (lo, hi)
//     [8..181] (0xb028..0xb2dc) Brains, Header, Ctrl, TensorA/B/Cout,
//                               SyncObject ([80..84] = 0xb148..0xb158),
//                               AguIn, AguOut, Conv, OuterLoop, etc.
constexpr uint32_t kMmeCmdRegOffset = 0xb004;
constexpr uint32_t kMmeDescBaseRegOffset = 0xb008;
constexpr uint32_t kMmeBodyRegOffset = 0xb028;
constexpr size_t kMmeRegWords = 182;  // 0xb008..0xb2dc inclusive
constexpr size_t kMmeBodyWords = 174; // 0xb028..0xb2dc inclusive (87 qwords)

// Word indices inside regs[0..181] (relative to 0xb008):
constexpr size_t kMmeWordBaseCout1Lo = 0;
constexpr size_t kMmeWordBaseCout1Hi = 1;
constexpr size_t kMmeWordBaseCout0Lo = 2;
constexpr size_t kMmeWordBaseCout0Hi = 3;
constexpr size_t kMmeWordBaseALo = 4;
constexpr size_t kMmeWordBaseAHi = 5;
constexpr size_t kMmeWordBaseBLo = 6;
constexpr size_t kMmeWordBaseBHi = 7;
constexpr size_t kMmeWordSyncObjCfg = 80;    // 0xb148
constexpr size_t kMmeWordSyncObj0Addr = 81;  // 0xb14c
constexpr size_t kMmeWordSyncObj0Val = 82;   // 0xb150
constexpr size_t kMmeWordSyncObj1Addr = 83;  // 0xb154
constexpr size_t kMmeWordSyncObj1Val = 84;   // 0xb158

enum class MmeDtype : uint8_t {
  FP8_E4M3 = 0,  // syn_type_fp8_143 (expBias=7)
  BF16 = 1,      // syn_type_bf16
  FP32 = 2,      // syn_type_float
};

struct MmeShapeKey {
  uint32_t M = 0;
  uint32_t K = 0;
  uint32_t N = 0;
  MmeDtype in_dtype = MmeDtype::FP8_E4M3;
  MmeDtype out_dtype = MmeDtype::BF16;
  bool trans_a = false;
  bool trans_b = false;
  uint8_t fp8_bias_a = 7;
  uint8_t fp8_bias_b = 7;
  uint32_t batch = 1;  // >1 uses Gaudi2 hardware 3D batch_gemm!

  bool operator==(const MmeShapeKey& o) const {
    return M == o.M && K == o.K && N == o.N && in_dtype == o.in_dtype &&
           out_dtype == o.out_dtype && trans_a == o.trans_a &&
           trans_b == o.trans_b && fp8_bias_a == o.fp8_bias_a &&
           fp8_bias_b == o.fp8_bias_b && batch == o.batch;
  }

  std::string cache_name() const;
};

struct MmeShapeKeyHash {
  size_t operator()(const MmeShapeKey& k) const {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) {
      h ^= v;
      h *= 1099511628211ull;
    };
    mix(k.M);
    mix(k.K);
    mix(k.N);
    mix(k.batch);
    mix((uint64_t(k.in_dtype) << 8) | uint64_t(k.out_dtype));
    mix((uint64_t(k.trans_a) << 1) | uint64_t(k.trans_b));
    mix((uint64_t(k.fp8_bias_a) << 8) | uint64_t(k.fp8_bias_b));
    return static_cast<size_t>(h);
  }
};

// One MME engine's complete register image for a single activation.
struct MmeActivationDesc {
  std::array<uint32_t, kMmeRegWords> regs{};
  // Relative byte offsets added to runtime base addresses A, B, C0, C1
  // (non-zero when Synapse shifts base pointers across activations).
  uint64_t a_offset = 0;
  uint64_t b_offset = 0;
  uint64_t c0_offset = 0;
  uint64_t c1_offset = 0;
  uint32_t commit_reg = 0x3ffu;
};

// Complete 2-engine MME program for one GEMM shape (may have >= 1 activations per engine).
struct MmeGemmProgram {
  MmeShapeKey key;
  // eng_acts[0] = DCORE0_MME_0 activations, eng_acts[1] = DCORE2_MME_0 activations.
  std::array<std::vector<MmeActivationDesc>, 2> eng_acts;

  uint32_t total_signals() const {
    return static_cast<uint32_t>(eng_acts[0].size() + eng_acts[1].size());
  }
};

class MmeDescCache {
 public:
  explicit MmeDescCache(std::string cache_dir = "", std::string helper_bin = "");

  void set_cache_dir(std::string dir) { cache_dir_ = std::move(dir); }
  void set_helper_bin(std::string bin) { helper_bin_ = std::move(bin); }

  // Returns cached or freshly compiled (CPU-only subprocess) MME descriptor program.
  const MmeGemmProgram& get(const MmeShapeKey& key);

  // Save/load single binary .mmedesc file.
  static bool save_file(const std::string& path, const MmeGemmProgram& prog);
  static bool load_file(const std::string& path, MmeGemmProgram& out);

 private:
  std::string resolve_cache_dir() const;
  std::string resolve_helper_bin() const;
  MmeGemmProgram compile_via_helper(const MmeShapeKey& key,
                                    const std::string& out_path) const;

  std::string cache_dir_;
  std::string helper_bin_;
  mutable std::mutex mu_;
  std::unordered_map<MmeShapeKey, MmeGemmProgram, MmeShapeKeyHash> mem_;
};

}  // namespace vllm_direct
