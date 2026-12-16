// SPDX-License-Identifier: Apache-2.0
#include "mme_desc_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

namespace vllm_direct {

namespace {
constexpr uint32_t kMmeDescMagic = 0x4D4D4532u;  // "MME2"
constexpr uint32_t kMmeDescVersion = 2u;

struct FileHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t M, K, N;
  uint8_t in_dtype, out_dtype, trans_a, trans_b;
  uint8_t fp8_bias_a, fp8_bias_b, pad0, pad1;
  uint32_t num_acts_e0;
  uint32_t num_acts_e1;
};

struct ActDisk {
  uint32_t regs[kMmeRegWords];
  uint64_t a_offset;
  uint64_t b_offset;
  uint64_t c0_offset;
  uint64_t c1_offset;
  uint32_t commit_reg;
  uint32_t reserved;
};
}  // namespace

std::string MmeShapeKey::cache_name() const {
  auto dt_str = [](MmeDtype d) -> const char* {
    switch (d) {
      case MmeDtype::FP8_E4M3:
        return "fp8";
      case MmeDtype::BF16:
        return "bf16";
      case MmeDtype::FP32:
        return "fp32";
    }
    return "unk";
  };
  char buf[192];
  if (batch > 1) {
    std::snprintf(buf, sizeof(buf),
                  "mme_B%u_M%u_K%u_N%u_%s_%s_ta%d_tb%d_ba%u_bb%u.mmedesc",
                  batch, M, K, N, dt_str(in_dtype), dt_str(out_dtype),
                  trans_a ? 1 : 0, trans_b ? 1 : 0, fp8_bias_a, fp8_bias_b);
  } else {
    std::snprintf(buf, sizeof(buf),
                  "mme_M%u_K%u_N%u_%s_%s_ta%d_tb%d_ba%u_bb%u.mmedesc",
                  M, K, N, dt_str(in_dtype), dt_str(out_dtype),
                  trans_a ? 1 : 0, trans_b ? 1 : 0, fp8_bias_a, fp8_bias_b);
  }
  return std::string(buf);
}

MmeDescCache::MmeDescCache(std::string cache_dir, std::string helper_bin)
    : cache_dir_(std::move(cache_dir)), helper_bin_(std::move(helper_bin)) {}

std::string MmeDescCache::resolve_cache_dir() const {
  if (!cache_dir_.empty()) return cache_dir_;
  if (const char* env = std::getenv("VLLM_QWEN4_MME_DESC_CACHE")) {
    if (env[0]) return std::string(env);
  }
  const char* home = std::getenv("HOME");
  if (home && home[0]) {
    return std::string(home) + "/.cache/vllm-gaudi-qwen4/mme_descs";
  }
  return "/tmp/vllm-gaudi-mme-descs";
}

std::string MmeDescCache::resolve_helper_bin() const {
  if (!helper_bin_.empty()) return helper_bin_;
  if (const char* env = std::getenv("VLLM_QWEN4_MME_DESC_GEN")) {
    if (env[0]) return std::string(env);
  }
  // Look next to our own shared library!
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&MmeDescCache::save_file), &info) &&
      info.dli_fname) {
    std::filesystem::path p(info.dli_fname);
    auto cand = p.parent_path() / "vllm_mme_desc_gen";
    if (std::filesystem::exists(cand)) return cand.string();
  }
  return "vllm_mme_desc_gen";
}

bool MmeDescCache::save_file(const std::string& path,
                             const MmeGemmProgram& prog) {
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) return false;
  FileHeader hdr{};
  hdr.magic = kMmeDescMagic;
  hdr.version = kMmeDescVersion;
  hdr.M = prog.key.M;
  hdr.K = prog.key.K;
  hdr.N = prog.key.N;
  hdr.in_dtype = static_cast<uint8_t>(prog.key.in_dtype);
  hdr.out_dtype = static_cast<uint8_t>(prog.key.out_dtype);
  hdr.trans_a = prog.key.trans_a ? 1 : 0;
  hdr.trans_b = prog.key.trans_b ? 1 : 0;
  hdr.fp8_bias_a = prog.key.fp8_bias_a;
  hdr.fp8_bias_b = prog.key.fp8_bias_b;
  hdr.pad0 = static_cast<uint8_t>(prog.key.batch & 0xFFu);
  hdr.pad1 = static_cast<uint8_t>((prog.key.batch >> 8) & 0xFFu);
  hdr.num_acts_e0 = static_cast<uint32_t>(prog.eng_acts[0].size());
  hdr.num_acts_e1 = static_cast<uint32_t>(prog.eng_acts[1].size());
  ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  for (int e = 0; e < 2; ++e) {
    for (const auto& a : prog.eng_acts[e]) {
      ActDisk d{};
      std::memcpy(d.regs, a.regs.data(), sizeof(d.regs));
      d.a_offset = a.a_offset;
      d.b_offset = a.b_offset;
      d.c0_offset = a.c0_offset;
      d.c1_offset = a.c1_offset;
      d.commit_reg = a.commit_reg;
      ofs.write(reinterpret_cast<const char*>(&d), sizeof(d));
    }
  }
  return ofs.good();
}

bool MmeDescCache::load_file(const std::string& path, MmeGemmProgram& out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  FileHeader hdr{};
  ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (!ifs || hdr.magic != kMmeDescMagic ||
      (hdr.version != 1u && hdr.version != kMmeDescVersion)) {
    return false;
  }
  out.key.M = hdr.M;
  out.key.K = hdr.K;
  out.key.N = hdr.N;
  out.key.in_dtype = static_cast<MmeDtype>(hdr.in_dtype);
  out.key.out_dtype = static_cast<MmeDtype>(hdr.out_dtype);
  out.key.trans_a = hdr.trans_a != 0;
  out.key.trans_b = hdr.trans_b != 0;
  out.key.fp8_bias_a = hdr.fp8_bias_a;
  out.key.fp8_bias_b = hdr.fp8_bias_b;
  uint32_t b_val = (hdr.version >= 2u)
                       ? (uint32_t(hdr.pad0) | (uint32_t(hdr.pad1) << 8))
                       : 1u;
  out.key.batch = (b_val == 0u) ? 1u : b_val;
  uint32_t counts[2] = {hdr.num_acts_e0, hdr.num_acts_e1};
  for (int e = 0; e < 2; ++e) {
    out.eng_acts[e].resize(counts[e]);
    for (uint32_t i = 0; i < counts[e]; ++i) {
      ActDisk d{};
      ifs.read(reinterpret_cast<char*>(&d), sizeof(d));
      if (!ifs) return false;
      std::memcpy(out.eng_acts[e][i].regs.data(), d.regs, sizeof(d.regs));
      out.eng_acts[e][i].a_offset = d.a_offset;
      out.eng_acts[e][i].b_offset = d.b_offset;
      out.eng_acts[e][i].c0_offset = d.c0_offset;
      out.eng_acts[e][i].c1_offset = d.c1_offset;
      out.eng_acts[e][i].commit_reg = d.commit_reg;
    }
  }
  return true;
}

MmeGemmProgram MmeDescCache::compile_via_helper(
    const MmeShapeKey& key, const std::string& out_path) const {
  std::string helper = resolve_helper_bin();
  std::string m_s = std::to_string(key.M);
  std::string k_s = std::to_string(key.K);
  std::string n_s = std::to_string(key.N);
  std::string idt_s = std::to_string(static_cast<int>(key.in_dtype));
  std::string odt_s = std::to_string(static_cast<int>(key.out_dtype));
  std::string ta_s = key.trans_a ? "1" : "0";
  std::string tb_s = key.trans_b ? "1" : "0";
  std::string ba_s = std::to_string(key.fp8_bias_a);
  std::string bb_s = std::to_string(key.fp8_bias_b);
  std::string batch_s = std::to_string(key.batch ? key.batch : 1u);

  // Create isolated temp dir BEFORE fork/exec so libSynapse's static logger
  // constructors see LOG_LEVEL_ALL=0 and HABANA_LOGS at dynamic-load time!
  std::string tmp_dir =
      "/tmp/vllm_mme_gen_" + std::to_string(getpid()) + "_" + key.cache_name();
  std::filesystem::create_directories(tmp_dir);
  struct TmpCleanup {
    std::string d;
    ~TmpCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(d, ec);
    }
  } tmp_cleanup{tmp_dir};

  pid_t pid = fork();
  if (pid == 0) {
    // Child runs pure CPU libSynapse.so without touching parent's HPU fd.
    unsetenv("SCAL_CFG_FILE_PATH");
    unsetenv("SCAL_CONFIG_FILE_PATH");
    setenv("LOG_LEVEL_ALL", "0", 1);
    setenv("HABANA_LOGS", tmp_dir.c_str(), 1);
    if (!std::getenv("GC_KERNEL_PATH") || !std::getenv("GC_KERNEL_PATH")[0]) {
      setenv("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so", 1);
    }
    if (chdir(tmp_dir.c_str()) != 0) _exit(126);
    execl(helper.c_str(), helper.c_str(), m_s.c_str(), k_s.c_str(), n_s.c_str(),
          idt_s.c_str(), odt_s.c_str(), ta_s.c_str(), tb_s.c_str(),
          ba_s.c_str(), bb_s.c_str(), out_path.c_str(), tmp_dir.c_str(),
          batch_s.c_str(), nullptr);
    _exit(127);
  }
  if (pid < 0) {
    throw std::runtime_error("MmeDescCache: fork() failed");
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) ||
      WEXITSTATUS(status) != 0) {
    std::ostringstream oss;
    oss << "MmeDescCache: helper '" << helper << "' failed for "
        << key.cache_name() << " (status=" << status << ")";
    throw std::runtime_error(oss.str());
  }

  MmeGemmProgram prog;
  if (!load_file(out_path, prog)) {
    throw std::runtime_error("MmeDescCache: failed to load generated " +
                             out_path);
  }
  return prog;
}

const MmeGemmProgram& MmeDescCache::get(const MmeShapeKey& key) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = mem_.find(key);
  if (it != mem_.end()) return it->second;

  std::string dir = resolve_cache_dir();
  std::filesystem::create_directories(dir);
  std::string path = dir + "/" + key.cache_name();

  MmeGemmProgram prog;
  if (!load_file(path, prog)) {
    prog = compile_via_helper(key, path);
  }
  auto [ins_it, _] = mem_.emplace(key, std::move(prog));
  return ins_it->second;
}

}  // namespace vllm_direct
