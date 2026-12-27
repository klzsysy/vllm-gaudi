// SPDX-License-Identifier: Apache-2.0
// Embedded Gaudi2 Direct 3-Engine (5xEDMA || 2xMME || 24xTPC) + 48 MiB SRAM
// runtime implementation with zero-copy PyTorch HPU coexistence.

#include "direct_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <elf.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

#include "/usr/include/habanalabs/synapse_api.h"

namespace vllm_direct {

namespace {

inline uint64_t align_up(uint64_t v, uint64_t a) {
  return (v + a - 1u) & ~(a - 1u);
}

inline uint32_t lo32(uint64_t v) { return static_cast<uint32_t>(v & 0xFFFFFFFFull); }
inline uint32_t hi32(uint64_t v) { return static_cast<uint32_t>(v >> 32); }

// Parse .text (or specific symbol) bytes out of a 32-bit or 64-bit little-endian ELF (.o or .so).
// Note: Gaudi2 tpc-clang produces ELFCLASS32 relocatable objects!
template <typename Ehdr, typename Shdr, typename Sym>
std::vector<uint8_t> extract_tpc_elf_typed(const std::vector<uint8_t>& data,
                                           const std::string& path,
                                           const std::string& symbol) {
  const size_t fsz = data.size();
  if (fsz < sizeof(Ehdr)) {
    throw std::runtime_error("Truncated ELF: " + path);
  }
  const auto* eh = reinterpret_cast<const Ehdr*>(data.data());
  if (eh->e_shoff == 0 || eh->e_shnum == 0 ||
      size_t(eh->e_shoff) + size_t(eh->e_shnum) * size_t(eh->e_shentsize) > fsz) {
    throw std::runtime_error("Invalid section headers in ELF: " + path);
  }
  const auto* shdrs =
      reinterpret_cast<const Shdr*>(data.data() + eh->e_shoff);
  const auto& shstr = shdrs[eh->e_shstrndx];
  const char* shstrtab =
      reinterpret_cast<const char*>(data.data() + shstr.sh_offset);

  const Shdr* text_sh = nullptr;
  for (uint16_t i = 0; i < eh->e_shnum; ++i) {
    const char* name = shstrtab + shdrs[i].sh_name;
    if (std::strcmp(name, ".text") == 0) {
      text_sh = &shdrs[i];
      break;
    }
  }
  if (!text_sh) {
    throw std::runtime_error("No .text section in ELF: " + path);
  }
  if (symbol.empty()) {
    std::vector<uint8_t> code(text_sh->sh_size);
    std::memcpy(code.data(), data.data() + text_sh->sh_offset, text_sh->sh_size);
    return code;
  }

  for (uint16_t i = 0; i < eh->e_shnum; ++i) {
    if (shdrs[i].sh_type != SHT_SYMTAB && shdrs[i].sh_type != SHT_DYNSYM) {
      continue;
    }
    const auto& str_sh = shdrs[shdrs[i].sh_link];
    const char* strtab =
        reinterpret_cast<const char*>(data.data() + str_sh.sh_offset);
    size_t nsyms = shdrs[i].sh_size / sizeof(Sym);
    const auto* syms =
        reinterpret_cast<const Sym*>(data.data() + shdrs[i].sh_offset);
    for (size_t s = 0; s < nsyms; ++s) {
      const char* sname = strtab + syms[s].st_name;
      if (symbol == sname && syms[s].st_shndx != SHN_UNDEF &&
          syms[s].st_shndx < eh->e_shnum) {
        const auto& sec = shdrs[syms[s].st_shndx];
        uint64_t off_in_sec =
            (eh->e_type == ET_REL) ? uint64_t(syms[s].st_value)
                                   : uint64_t(syms[s].st_value - sec.sh_addr);
        // Note: in tpc-clang .o files, st_size may be 0 or cover the whole .text;
        // always load from off_in_sec to end of .text if symbol == "main" and st_size==0.
        uint64_t code_sz = syms[s].st_size
                               ? uint64_t(syms[s].st_size)
                               : (uint64_t(sec.sh_size) - off_in_sec);
        if (uint64_t(sec.sh_offset) + off_in_sec + code_sz > fsz) {
          throw std::runtime_error("Symbol out of bounds in ELF: " + symbol);
        }
        std::vector<uint8_t> code(code_sz);
        std::memcpy(code.data(), data.data() + sec.sh_offset + off_in_sec,
                    code_sz);
        return code;
      }
    }
  }
  throw std::runtime_error("Symbol '" + symbol + "' not found in ELF: " + path);
}

std::vector<uint8_t> extract_tpc_elf_code(const std::string& path,
                                          const std::string& symbol) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Cannot open TPC ELF: " + path);
  }
  size_t fsz = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0);
  std::vector<uint8_t> data(fsz);
  ifs.read(reinterpret_cast<char*>(data.data()), fsz);
  if (fsz < EI_NIDENT || std::memcmp(data.data(), ELFMAG, SELFMAG) != 0) {
    throw std::runtime_error("Invalid ELF magic: " + path);
  }
  if (data[EI_CLASS] == ELFCLASS32) {
    return extract_tpc_elf_typed<Elf32_Ehdr, Elf32_Shdr, Elf32_Sym>(data, path,
                                                                    symbol);
  }
  if (data[EI_CLASS] == ELFCLASS64) {
    return extract_tpc_elf_typed<Elf64_Ehdr, Elf64_Shdr, Elf64_Sym>(data, path,
                                                                    symbol);
  }
  throw std::runtime_error("Unsupported ELF class in: " + path);
}

}  // namespace

// ============================= SramArena =============================

uint64_t SramArena::alloc(uint64_t bytes, uint64_t align) {
  uint64_t aligned = align_up(cur_, align);
  uint64_t end = aligned + bytes;
  if (end > pinned_top_) {
    std::ostringstream oss;
    oss << "SramArena OOM: requested " << bytes << " B (aligned " << align
        << "), cur=" << cur_ << ", pinned_top=" << pinned_top_;
    throw std::runtime_error(oss.str());
  }
  cur_ = end;
  return base_ + aligned;
}

uint64_t SramArena::alloc_pinned(uint64_t bytes, uint64_t align) {
  if (bytes > pinned_top_) {
    throw std::runtime_error("SramArena pinned OOM");
  }
  uint64_t start = (pinned_top_ - bytes) & ~(align - 1u);
  if (start < cur_) {
    throw std::runtime_error("SramArena pinned region collides with scratch");
  }
  pinned_top_ = start;
  return base_ + start;
}

// ============================= DirectRuntime =============================

std::shared_ptr<DirectRuntime> DirectRuntime::instance() {
  static std::mutex g_mu;
  // Heap-allocated singleton shared_ptr: stays alive across multiple Python object
  // / test lifetimes in the same process (reusing SCAL hbm_shared/host_shared/CCB
  // pools without re-allocating) and avoids C++ static-dtor ordering races with
  // PyTorch HPU's atexit synDestroy().
  static std::shared_ptr<DirectRuntime>* g_inst = new std::shared_ptr<DirectRuntime>();
  std::lock_guard<std::mutex> lk(g_mu);
  if (!*g_inst) {
    *g_inst = std::make_shared<DirectRuntime>();
  }
  return *g_inst;
}

DirectRuntime::DirectRuntime() { init(); }

DirectRuntime::~DirectRuntime() {
  if (!initialized_) return;
  if (!thp_mappings_.empty()) {
    using UnmapFn = int (*)(int, uint64_t);
    auto unmap_fn = reinterpret_cast<UnmapFn>(dlsym(RTLD_DEFAULT, "hlthunk_memory_unmap"));
    for (const auto& m : thp_mappings_) {
      if (unmap_fn && fd_ >= 0 && m.dev_addr) unmap_fn(fd_, m.dev_addr);
      if (m.mmap_raw && m.mmap_len) munmap(m.mmap_raw, m.mmap_len);
    }
    thp_mappings_.clear();
  }
  // Only free SCAL buffers when we own Synapse initialization. When attached to
  // PyTorch HPU's Synapse context, PyTorch's atexit may tear down Synapse/SCAL
  // before pybind module destructors run (and synDestroy frees all buffers).
  if (owns_syn_init_) {
    if (data_scratch_owned_ && data_scratch_hbm_addr_) {
      synDeviceFree(0, data_scratch_hbm_addr_, 0);
    }
    for (auto b : extra_host_bufs_) {
      if (b) scal_free_buffer(b);
    }
    if (hbm_arena_buf_) scal_free_buffer(hbm_arena_buf_);
    if (stage_buf_) scal_free_buffer(stage_buf_);
    if (bg_ccb_buf_) scal_free_buffer(bg_ccb_buf_);
    if (ccb_buf_) scal_free_buffer(ccb_buf_);
    synDeviceRelease(0);
    synDestroy();
  }
}

void DirectRuntime::init() {
  synDeviceInfoV2 dinfo{};
  synStatus st = synDeviceGetInfoV2(0, &dinfo);
  if (st != synSuccess) {
    // Standalone initialization (no PyTorch HPU initialized yet).
    st = synInitialize();
    if (st != synSuccess) {
      throw std::runtime_error("DirectRuntime: synInitialize failed: " +
                               std::to_string(st));
    }
    synDeviceId dev_id = 0;
    st = synDeviceAcquireByDeviceType(&dev_id, synDeviceGaudi2);
    if (st != synSuccess) {
      synDestroy();
      throw std::runtime_error(
          "DirectRuntime: synDeviceAcquireByDeviceType failed: " +
          std::to_string(st));
    }
    owns_syn_init_ = true;
    st = synDeviceGetInfoV2(dev_id, &dinfo);
    if (st != synSuccess) {
      throw std::runtime_error("DirectRuntime: synDeviceGetInfoV2 failed: " +
                               std::to_string(st));
    }
  }
  fd_ = dinfo.fd;

  int rc = scal_get_handle_from_fd(fd_, &scal_);
  if (rc != SCAL_SUCCESS || !scal_) {
    throw std::runtime_error(
        "DirectRuntime: scal_get_handle_from_fd failed (" + std::to_string(rc) +
        "). Ensure SCAL_CFG_FILE_PATH points to scal_vllm_direct.json BEFORE "
        "importing habana_frameworks.torch.");
  }

  auto chk = [](int r, const char* what) {
    if (r != SCAL_SUCCESS) {
      throw std::runtime_error(std::string("DirectRuntime: ") + what +
                               " failed (rc=" + std::to_string(r) + ")");
    }
  };

  chk(scal_get_stream_handle_by_name(scal_, "vllm_direct0", &stream_),
      "get stream vllm_direct0 (check SCAL_CFG_FILE_PATH)");
  chk(scal_get_host_fence_counter_handle_by_name(scal_, "vllm_direct_fence0",
                                                 &hfc_),
      "get host fence vllm_direct_fence0");
  chk(scal_host_fence_counter_get_info(hfc_, &hfc_info_),
      "get host fence info");
  chk(scal_get_so_pool_handle_by_name(scal_, "vllm_direct_sos", &so_pool_),
      "get so pool vllm_direct_sos");
  chk(scal_so_pool_get_info(so_pool_, &so_info_), "get so pool info");
  chk(scal_get_so_monitor_handle_by_name(scal_, "vllm_direct_monitors",
                                         &mon_pool_),
      "get monitor pool vllm_direct_monitors");
  chk(scal_monitor_pool_get_info(mon_pool_, &mon_info_),
      "get monitor pool info");
  chk(scal_get_core_handle_by_name(scal_, "compute_media_scheduler",
                                   &sched_core_),
      "get compute_media_scheduler");
  chk(scal_control_core_get_info(sched_core_, &sched_info_),
      "get scheduler core info");

  chk(scal_get_pool_handle_by_name(scal_, "host_shared", &host_pool_),
      "get host_shared pool");
  chk(scal_get_pool_handle_by_name(scal_, "hbm_shared", &hbm_pool_),
      "get hbm_shared pool");

  // Allocate CCB buffer for vllm_direct0.
  unsigned ccb_align = 256;
  chk(scal_stream_get_commands_buffer_alignment(stream_, &ccb_align),
      "get ccb alignment");
  if (ccb_align < 256) ccb_align = 256;
  chk(scal_allocate_aligned_buffer(host_pool_, ccb_size_, ccb_align, &ccb_buf_),
      "alloc CCB buffer");
  chk(scal_buffer_get_info(ccb_buf_, &ccb_info_), "get CCB buffer info");
  std::memset(ccb_info_.host_address, 0, ccb_size_);
  chk(scal_stream_set_commands_buffer(stream_, ccb_buf_),
      "bind CCB to vllm_direct0");
  chk(scal_stream_get_info(stream_, &stream_info_), "get vllm_direct0 info");
  ccb_pi_bytes_ = stream_info_.current_pi;

  // Optional independent background PDMA D2H stream (vllm_direct1 + vllm_direct_fence1)
  // so async L2 prefix saves run concurrently on PDMA_RX without touching mu_ or vllm_direct0.
  if (scal_get_stream_handle_by_name(scal_, "vllm_direct1", &bg_stream_) == SCAL_SUCCESS &&
      bg_stream_ != nullptr &&
      scal_get_host_fence_counter_handle_by_name(scal_, "vllm_direct_fence1", &bg_hfc_) == SCAL_SUCCESS &&
      bg_hfc_ != nullptr) {
    bg_ccb_size_ = 256u * 1024u;
    unsigned bg_align = ccb_align;
    if (scal_stream_get_commands_buffer_alignment(bg_stream_, &bg_align) == SCAL_SUCCESS) {
      if (bg_align < 256) bg_align = 256;
    }
    if (scal_host_fence_counter_get_info(bg_hfc_, &bg_hfc_info_) == SCAL_SUCCESS &&
        scal_allocate_aligned_buffer(host_pool_, bg_ccb_size_, bg_align, &bg_ccb_buf_) == SCAL_SUCCESS) {
      scal_buffer_get_info(bg_ccb_buf_, &bg_ccb_info_);
      std::memset(bg_ccb_info_.host_address, 0, bg_ccb_size_);
      if (scal_stream_set_commands_buffer(bg_stream_, bg_ccb_buf_) == SCAL_SUCCESS &&
          scal_stream_get_info(bg_stream_, &bg_stream_info_) == SCAL_SUCCESS) {
        bg_ccb_pi_bytes_ = bg_stream_info_.current_pi;
        bg_hfc_expected_ = bg_hfc_info_.ctr ? *bg_hfc_info_.ctr : 0;
        bg_hfc_submitted_ = bg_hfc_expected_;
        has_bg_pdma_stream_ = true;
      }
    }
  }

  // Allocate 16 MiB host staging buffer for PDMA.
  chk(scal_allocate_aligned_buffer(host_pool_, stage_size_, 4096, &stage_buf_),
      "alloc host staging buffer");
  chk(scal_buffer_get_info(stage_buf_, &stage_info_), "get staging info");

  // Allocate hbm_shared arena (try 192 -> 160 -> 128 -> 96 MiB) for ECBs, QMAN descriptors, plan cache, and TPC ELFs.
  int arena_rc = -1;
  for (uint64_t cand_mb : {192ull, 160ull, 128ull, 96ull}) {
    uint64_t cand = cand_mb * 1024ull * 1024ull;
    arena_rc = scal_allocate_aligned_buffer(hbm_pool_, cand, 4096, &hbm_arena_buf_);
    if (arena_rc == SCAL_SUCCESS) {
      hbm_arena_size_ = cand;
      break;
    }
  }
  chk(arena_rc, "alloc hbm_shared arena");
  chk(scal_buffer_get_info(hbm_arena_buf_, &hbm_arena_info_),
      "get hbm_shared arena info");
  // Gaudi2 ARC dynamic_ecb_list_addr_256 / region_base=5 addresses must stay strictly inside
  // the single 256 MiB ARC region containing hbm_arena_info_.core_address (never cross 0x60000000!).
  {
    const uint64_t core_base = hbm_arena_info_.core_address;
    const uint64_t next_region = (core_base & ~0x0FFFFFFFull) + 0x10000000ull;
    if (next_region > core_base && hbm_arena_size_ > (next_region - core_base)) {
      hbm_arena_size_ = (next_region - core_base) & ~4095ull;
    }
  }
  constexpr uint64_t kMiB = 1024ull * 1024ull;
  const uint64_t pers_sz = std::min<uint64_t>(24ull * kMiB, (hbm_arena_size_ / 4ull) & ~4095ull);
  const uint64_t scratch_sz = std::min<uint64_t>(12ull * kMiB, (hbm_arena_size_ / 6ull) & ~4095ull);
  hbm_persistent_limit_ = pers_sz;
  hbm_cache_base_off_   = hbm_persistent_limit_;
  hbm_cache_limit_      = hbm_arena_size_ - scratch_sz;
  hbm_cache_cur_        = hbm_cache_base_off_;
  hbm_scratch_base_off_ = hbm_cache_limit_;
  hbm_scratch_cur_      = hbm_scratch_base_off_;

  hfc_expected_ = hfc_info_.ctr ? *hfc_info_.ctr : 0;

  // One-time init of our private vllm_direct_monitors pool: set PAY_ADDRH = hi32(kGaudi2CfgBase),
  // PAY_DATA = 1u, and MON_CONFIG = 0 for ALL monitors so every internal FENCE2/FENCE3 monitor arm
  // skips PAY_ADDRH/PAY_DATA and starts from clean hardware state!
  {
    std::vector<LbwWrite> init_w;
    init_w.reserve(mon_info_.size * 3u + 1u);
    for (uint32_t i = 0; i < mon_info_.size; ++i) {
      uint32_t m = mon_info_.baseIdx + i;
      init_w.push_back(
          {gaudi2_to_lbu(kGaudi2Sm2Base + 0xA000ull + m * 4ull), hi32(kGaudi2CfgBase)});
      init_w.push_back(
          {gaudi2_to_lbu(kGaudi2Sm2Base + 0xC000ull + m * 4ull), 1u});
      init_w.push_back(
          {gaudi2_to_lbu(kGaudi2Sm2Base + 0x10000ull + m * 4ull), 0u});
    }
    init_w.push_back(
        {gaudi2_to_lbu(kGaudi2Sm2Base + uint64_t(hfc_info_.so_index) * 4ull), 0x80000001u});
    emit_lbw_writes(init_w);
    submit_ccb();
    wait_fence(1, 5000000ull);
  }
  initialized_ = true;
}

DirectHbmBlock DirectRuntime::alloc_hbm_unlocked(uint8_t alloc_mode,
                                                 uint64_t size,
                                                 uint64_t align) {
  uint64_t* cur_p = &hbm_arena_cur_;
  uint64_t limit = hbm_persistent_limit_;
  const char* arena_name = "persistent";
  if (alloc_mode == static_cast<uint8_t>(DirectPlan::AllocMode::TRANSIENT)) {
    cur_p = &hbm_scratch_cur_;
    limit = hbm_arena_size_;
    arena_name = "transient scratch";
  } else if (alloc_mode == static_cast<uint8_t>(DirectPlan::AllocMode::CACHE)) {
    cur_p = &hbm_cache_cur_;
    limit = hbm_cache_limit_;
    arena_name = "plan-cache";
  }
  uint64_t off = align_up(*cur_p, align);
  if (off + size > limit) {
    throw std::runtime_error(std::string("DirectRuntime: ") + arena_name +
                             " hbm_shared arena OOM");
  }
  *cur_p = off + size;
  DirectHbmBlock blk;
  blk.dev_addr = hbm_arena_info_.device_address + off;
  blk.core_addr = hbm_arena_info_.core_address + static_cast<uint32_t>(off);
  blk.offset_from_base = off;
  blk.size = size;
  return blk;
}

DirectHbmBlock DirectRuntime::alloc_hbm(uint64_t size, uint64_t align) {
  std::lock_guard<std::mutex> lk(mu_);
  return alloc_hbm_unlocked(static_cast<uint8_t>(DirectPlan::AllocMode::PERSISTENT), size, align);
}

DirectHbmBlock DirectRuntime::alloc_hbm_cache(uint64_t size, uint64_t align) {
  std::lock_guard<std::mutex> lk(mu_);
  return alloc_hbm_unlocked(static_cast<uint8_t>(DirectPlan::AllocMode::CACHE), size, align);
}

bool DirectRuntime::ensure_hbm_cache_headroom(uint64_t min_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  if (hbm_cache_limit_ - hbm_cache_cur_ >= min_bytes) {
    return false;
  }
  wait_all_async_unlocked();
  hbm_cache_cur_ = hbm_cache_base_off_;
  ++hbm_cache_gen_;
  return true;
}

DirectHbmBlock DirectRuntime::alloc_hbm_scratch(uint64_t size, uint64_t align) {
  std::lock_guard<std::mutex> lk(mu_);
  return alloc_hbm_unlocked(static_cast<uint8_t>(DirectPlan::AllocMode::TRANSIENT), size, align);
}

const std::vector<uint8_t>& DirectRuntime::get_mme_diff_qman(
    const MmeActivationDesc* prev, const MmeActivationDesc* cur) {
  MmeDiffKey key{prev, cur};
  std::lock_guard<std::mutex> lk(mme_diff_mu_);
  auto it = mme_diff_cache_.find(key);
  if (it != mme_diff_cache_.end()) return it->second;

  std::vector<uint8_t> q;
  q.reserve(128);
  const uint32_t* pr = prev->regs.data();
  const uint32_t* ar = cur->regs.data();
  auto emit_range = [&](size_t beg, size_t end_w) {
    size_t i = beg;
    while (i < end_w) {
      if (ar[i] == pr[i]) {
        ++i;
        continue;
      }
      size_t start = i;
      ++i;
      while (i < end_w) {
        if (ar[i] != pr[i]) {
          ++i;
        } else if (i + 1 < end_w && ar[i + 1] != pr[i + 1]) {
          ++i;
        } else {
          break;
        }
      }
      size_t run = i - start;
      if (run >= 4u) {
        DirectPlan::emit_wreg_bulk(
            q, static_cast<uint16_t>(kMmeDescBaseRegOffset + start * 4u),
            ar + start, run);
      } else {
        for (size_t k = start; k < i; ++k) {
          DirectPlan::emit_wreg32(
              q, static_cast<uint16_t>(kMmeDescBaseRegOffset + k * 4u), ar[k]);
        }
      }
    }
  };
  static_assert(kMmeWordSyncObjCfg == 80 && kMmeWordSyncObj0Addr == 81 &&
                    kMmeWordSyncObj0Val == 82,
                "Expected contiguous MME sync words [80..82]");
  emit_range(8, 80);
  emit_range(83, kMmeRegWords);
  auto [ins, _] = mme_diff_cache_.emplace(key, std::move(q));
  return ins->second;
}

void DirectRuntime::set_data_scratch_hbm(uint64_t addr, uint64_t bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  if (data_scratch_owned_ && data_scratch_hbm_addr_) {
    synDeviceFree(0, data_scratch_hbm_addr_, 0);
  }
  data_scratch_hbm_addr_ = addr;
  data_scratch_hbm_size_ = bytes;
  data_scratch_owned_ = false;
}

uint64_t DirectRuntime::ensure_data_scratch_hbm(uint64_t min_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  uint64_t want = align_up(min_bytes, 4096u);
  if (data_scratch_hbm_addr_ && data_scratch_hbm_size_ >= want) {
    return data_scratch_hbm_addr_;
  }
  if (data_scratch_owned_ && data_scratch_hbm_addr_) {
    synDeviceFree(0, data_scratch_hbm_addr_, 0);
    data_scratch_hbm_addr_ = 0;
    data_scratch_hbm_size_ = 0;
    data_scratch_owned_ = false;
  }
  uint64_t addr = 0;
  synStatus st = synDeviceMalloc(0, want, 0, 0, &addr);
  if (st != synSuccess || addr == 0) {
    throw std::runtime_error(
        "DirectRuntime::ensure_data_scratch_hbm: synDeviceMalloc(" +
        std::to_string(want) + ") failed (rc=" + std::to_string(int(st)) +
        "); register PyTorch HPU scratch via set_data_scratch_hbm()");
  }
  data_scratch_hbm_addr_ = addr;
  data_scratch_hbm_size_ = want;
  data_scratch_owned_ = true;
  return data_scratch_hbm_addr_;
}

DirectHostBlock DirectRuntime::alloc_host(uint64_t size, uint64_t align) {
  std::lock_guard<std::mutex> lk(mu_);
  scal_buffer_handle_t buf = nullptr;
  int rc = scal_allocate_aligned_buffer(host_pool_, size, align, &buf);
  if (rc != SCAL_SUCCESS) {
    throw std::runtime_error("DirectRuntime: host_shared alloc failed: " +
                             std::to_string(rc));
  }
  scal_buffer_info_t bi{};
  scal_buffer_get_info(buf, &bi);
  extra_host_bufs_.push_back(buf);
  return {bi.host_address, bi.device_address, size};
}

DirectHostBlock DirectRuntime::acquire_prefix_host_stage(uint64_t target_bytes,
                                                         uint64_t min_bytes,
                                                         uint64_t align) {
  std::lock_guard<std::mutex> lk(mu_);
  if (align < 256ull) align = 256ull;
  min_bytes = align_up(min_bytes, align);
  target_bytes = std::max(min_bytes, align_up(target_bytes, align));

  if (prefix_host_stage_.host_ptr != nullptr && prefix_host_stage_.size >= min_bytes) {
    if (prefix_host_stage_.size >= target_bytes || prefix_host_stage_maxed_) {
      return prefix_host_stage_;
    }
  }

  // Allocate up to max(target_bytes, 32.25 MiB) ONCE as a single atomic contiguous buffer
  // so failed large attempts allocate 0 bytes and repeated DirectPrefixTransfer constructions
  // reuse the cached block with 0 B host_shared growth.
  const uint64_t default_cap = 32ull * 1024ull * 1024ull + 256ull * 1024ull;
  uint64_t cand = (prefix_host_stage_.host_ptr == nullptr)
                      ? std::max(target_bytes, align_up(default_cap, align))
                      : target_bytes;
  while (cand >= min_bytes) {
    scal_buffer_handle_t buf = nullptr;
    int rc = scal_allocate_aligned_buffer(host_pool_, cand, static_cast<unsigned>(align), &buf);
    if (rc == SCAL_SUCCESS && buf != nullptr) {
      scal_buffer_info_t bi{};
      scal_buffer_get_info(buf, &bi);
      extra_host_bufs_.push_back(buf);
      prefix_host_stage_ = {bi.host_address, bi.device_address, cand};
      if (cand < target_bytes) {
        prefix_host_stage_maxed_ = true;
      }
      return prefix_host_stage_;
    }
    prefix_host_stage_maxed_ = true;
    if (cand <= min_bytes) break;
    uint64_t half = align_up(cand / 2ull, align);
    cand = (half < cand) ? std::max(min_bytes, half) : min_bytes;
  }
  if (prefix_host_stage_.host_ptr != nullptr && prefix_host_stage_.size >= min_bytes) {
    return prefix_host_stage_;
  }
  throw std::runtime_error(
      "DirectRuntime::acquire_prefix_host_stage: insufficient SCAL host_shared memory (need >= " +
      std::to_string(min_bytes) + " B)");
}

std::pair<DirectHbmBlock, DirectHbmBlock> DirectRuntime::acquire_prefix_plan_slots(
    uint64_t slot_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  slot_bytes = align_up(std::max<uint64_t>(slot_bytes, 4096ull), 256ull);
  if (prefix_plan_slots_[0].dev_addr != 0 && prefix_plan_slots_[0].size >= slot_bytes &&
      prefix_plan_slots_[1].dev_addr != 0 && prefix_plan_slots_[1].size >= slot_bytes) {
    return {prefix_plan_slots_[0], prefix_plan_slots_[1]};
  }
  prefix_plan_slots_[0] = alloc_hbm_unlocked(
      static_cast<uint8_t>(DirectPlan::AllocMode::PERSISTENT), slot_bytes, 256ull);
  prefix_plan_slots_[1] = alloc_hbm_unlocked(
      static_cast<uint8_t>(DirectPlan::AllocMode::PERSISTENT), slot_bytes, 256ull);
  return {prefix_plan_slots_[0], prefix_plan_slots_[1]};
}

std::pair<DirectHostBlock, DirectHostBlock> DirectRuntime::acquire_prefix_plan_host_slots(
    uint64_t per_slot_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  per_slot_bytes = align_up(std::max<uint64_t>(per_slot_bytes, 4096ull), 4096ull);
  if (prefix_plan_host_slots_[0].host_ptr != nullptr &&
      prefix_plan_host_slots_[0].size >= per_slot_bytes &&
      prefix_plan_host_slots_[1].host_ptr != nullptr &&
      prefix_plan_host_slots_[1].size >= per_slot_bytes) {
    return {prefix_plan_host_slots_[0], prefix_plan_host_slots_[1]};
  }
  const uint64_t total_bytes = 2ull * per_slot_bytes;
  scal_buffer_handle_t buf = nullptr;
  int rc = scal_allocate_aligned_buffer(host_pool_, total_bytes, 4096u, &buf);
  if (rc != SCAL_SUCCESS || buf == nullptr) {
    throw std::runtime_error(
        "DirectRuntime::acquire_prefix_plan_host_slots: host_shared alloc failed (" +
        std::to_string(total_bytes) + " B, rc=" + std::to_string(rc) + ")");
  }
  scal_buffer_info_t bi{};
  scal_buffer_get_info(buf, &bi);
  extra_host_bufs_.push_back(buf);
  auto* base_host = static_cast<uint8_t*>(bi.host_address);
  prefix_plan_host_slots_[0] = {base_host, bi.device_address, per_slot_bytes};
  prefix_plan_host_slots_[1] = {base_host + per_slot_bytes,
                                bi.device_address + per_slot_bytes,
                                per_slot_bytes};
  return {prefix_plan_host_slots_[0], prefix_plan_host_slots_[1]};
}

DirectHbmBlock DirectRuntime::acquire_decode_io_block(uint64_t bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  bytes = align_up(std::max<uint64_t>(bytes, 4096ull), 256ull);
  if (decode_io_block_.dev_addr != 0 && decode_io_block_.size >= bytes) {
    return decode_io_block_;
  }
  decode_io_block_ = alloc_hbm_unlocked(
      static_cast<uint8_t>(DirectPlan::AllocMode::PERSISTENT), bytes, 256ull);
  return decode_io_block_;
}

std::pair<DirectHbmBlock, DirectHbmBlock> DirectRuntime::acquire_decode_async_slots(
    uint64_t slot_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  slot_bytes = align_up(std::max<uint64_t>(slot_bytes, 4096ull), 256ull);
  if (decode_async_slots_[0].dev_addr != 0 && decode_async_slots_[0].size >= slot_bytes &&
      decode_async_slots_[1].dev_addr != 0 && decode_async_slots_[1].size >= slot_bytes) {
    return {decode_async_slots_[0], decode_async_slots_[1]};
  }
  decode_async_slots_[0] = alloc_hbm_unlocked(
      static_cast<uint8_t>(DirectPlan::AllocMode::PERSISTENT), slot_bytes, 256ull);
  decode_async_slots_[1] = alloc_hbm_unlocked(
      static_cast<uint8_t>(DirectPlan::AllocMode::PERSISTENT), slot_bytes, 256ull);
  return {decode_async_slots_[0], decode_async_slots_[1]};
}

DirectHostBlock DirectRuntime::acquire_decode_async_host_ring(uint64_t total_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  total_bytes = align_up(std::max<uint64_t>(total_bytes, 4096ull), 4096ull);
  if (decode_async_host_ring_.host_ptr != nullptr &&
      decode_async_host_ring_.size >= total_bytes) {
    return decode_async_host_ring_;
  }
  scal_buffer_handle_t buf = nullptr;
  int rc = scal_allocate_aligned_buffer(host_pool_, total_bytes, 4096u, &buf);
  if (rc != SCAL_SUCCESS || buf == nullptr) {
    throw std::runtime_error(
        "DirectRuntime::acquire_decode_async_host_ring: host_shared alloc failed: " +
        std::to_string(rc));
  }
  scal_buffer_info_t bi{};
  scal_buffer_get_info(buf, &bi);
  extra_host_bufs_.push_back(buf);
  decode_async_host_ring_ = {bi.host_address, bi.device_address, total_bytes};
  return decode_async_host_ring_;
}

DirectHostBlock DirectRuntime::acquire_moe_host_stage(uint64_t min_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  min_bytes = align_up(std::max<uint64_t>(min_bytes, 65536ull), 4096ull);
  if (moe_host_stage_.host_ptr != nullptr && moe_host_stage_.size >= min_bytes) {
    return moe_host_stage_;
  }
  scal_buffer_handle_t buf = nullptr;
  int rc = scal_allocate_aligned_buffer(host_pool_, min_bytes, 4096u, &buf);
  if (rc != SCAL_SUCCESS || buf == nullptr) {
    throw std::runtime_error(
        "DirectRuntime::acquire_moe_host_stage: host_shared alloc failed (" +
        std::to_string(min_bytes) + " B, rc=" + std::to_string(rc) + ")");
  }
  scal_buffer_info_t bi{};
  scal_buffer_get_info(buf, &bi);
  extra_host_bufs_.push_back(buf);
  moe_host_stage_ = {bi.host_address, bi.device_address, min_bytes};
  return moe_host_stage_;
}

DirectHostBlock DirectRuntime::alloc_host_thp(uint64_t size) {
  std::lock_guard<std::mutex> lk(mu_);
  constexpr uint64_t k2MiB = 2ull * 1024ull * 1024ull;
  uint64_t mapped_bytes = align_up(std::max<uint64_t>(size, k2MiB), k2MiB);
  uint64_t mmap_len = mapped_bytes + k2MiB;
  void* raw = mmap(nullptr, mmap_len, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) {
    throw std::runtime_error("DirectRuntime::alloc_host_thp: mmap(" +
                             std::to_string(mmap_len) + ") failed");
  }
  uintptr_t raw_u = reinterpret_cast<uintptr_t>(raw);
  uintptr_t aligned_u = (raw_u + (k2MiB - 1u)) & ~(k2MiB - 1u);
  void* aligned_ptr = reinterpret_cast<void*>(aligned_u);

  (void)madvise(aligned_ptr, mapped_bytes, MADV_HUGEPAGE);
  // Touch 2 MiB pages in parallel across up to 16 CPU threads to avoid single-thread compaction stall.
  const uint64_t n_pages = mapped_bytes / k2MiB;
  const unsigned n_thr = std::min<unsigned>(
      16u, std::max<unsigned>(1u, std::min<uint64_t>(n_pages, std::thread::hardware_concurrency())));
  if (n_thr <= 1u) {
    volatile uint8_t* p = static_cast<volatile uint8_t*>(aligned_ptr);
    for (uint64_t i = 0; i < n_pages; ++i) p[i * k2MiB] = 0;
  } else {
    std::vector<std::thread> workers;
    workers.reserve(n_thr);
    for (unsigned t = 0; t < n_thr; ++t) {
      const uint64_t p0 = (n_pages * t) / n_thr;
      const uint64_t p1 = (n_pages * (t + 1u)) / n_thr;
      workers.emplace_back([aligned_ptr, p0, p1]() {
        volatile uint8_t* p = static_cast<volatile uint8_t*>(aligned_ptr);
        for (uint64_t i = p0; i < p1; ++i) p[i * k2MiB] = 0;
      });
    }
    for (auto& w : workers) w.join();
  }

  using MapFn = uint64_t (*)(int, void*, uint64_t, uint64_t);
  static void* hlthunk_lib = dlopen("libhlthunk.so", RTLD_LAZY | RTLD_LOCAL);
  auto map_fn = reinterpret_cast<MapFn>(dlsym(RTLD_DEFAULT, "hlthunk_host_memory_map"));
  if (!map_fn && hlthunk_lib) {
    map_fn = reinterpret_cast<MapFn>(dlsym(hlthunk_lib, "hlthunk_host_memory_map"));
  }
  if (!map_fn) {
    munmap(raw, mmap_len);
    throw std::runtime_error("DirectRuntime::alloc_host_thp: hlthunk_host_memory_map not found");
  }
  uint64_t dev_va = map_fn(fd_, aligned_ptr, 0ull, mapped_bytes);
  if (dev_va == 0ull) {
    munmap(raw, mmap_len);
    throw std::runtime_error("DirectRuntime::alloc_host_thp: hlthunk_host_memory_map(" +
                             std::to_string(mapped_bytes) + ") returned 0");
  }
  thp_mappings_.push_back({raw, mmap_len, aligned_ptr, dev_va, mapped_bytes});
  return {aligned_ptr, dev_va, mapped_bytes};
}

void DirectRuntime::free_host_thp(uint64_t dev_addr) {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto it = thp_mappings_.begin(); it != thp_mappings_.end(); ++it) {
    if (it->dev_addr == dev_addr) {
      using UnmapFn = int (*)(int, uint64_t);
      static void* hlthunk_lib = dlopen("libhlthunk.so", RTLD_LAZY | RTLD_LOCAL);
      auto unmap_fn = reinterpret_cast<UnmapFn>(dlsym(RTLD_DEFAULT, "hlthunk_memory_unmap"));
      if (!unmap_fn && hlthunk_lib) {
        unmap_fn = reinterpret_cast<UnmapFn>(dlsym(hlthunk_lib, "hlthunk_memory_unmap"));
      }
      if (unmap_fn && fd_ >= 0) unmap_fn(fd_, it->dev_addr);
      if (it->mmap_raw && it->mmap_len) munmap(it->mmap_raw, it->mmap_len);
      thp_mappings_.erase(it);
      return;
    }
  }
}

uint64_t DirectRuntime::load_tpc_elf(const std::string& elf_path,
                                     const std::string& symbol) {
  std::string key = elf_path + "#" + symbol;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = loaded_kernels_.find(key);
    if (it != loaded_kernels_.end()) return it->second;
  }
  auto code = extract_tpc_elf_code(elf_path, symbol);
  // Pad to 256B alignment (Gaudi2 TPC icache line alignment).
  uint64_t padded = align_up(code.size(), 256);
  code.resize(padded, 0);
  auto blk = alloc_hbm(padded, 256);
  h2d_sync(blk.dev_addr, code.data(), padded);
  {
    std::lock_guard<std::mutex> lk(mu_);
    loaded_kernels_[key] = blk.dev_addr;
  }
  return blk.dev_addr;
}

void DirectRuntime::emit_ccb_align(size_t cmd_bytes) {
  const uint32_t chunk = stream_info_.command_alignment
                             ? stream_info_.command_alignment
                             : SCHED_ARC_CCB_STREAM_BUFF_SIZE;
  uint32_t rem = chunk - (ccb_pi_bytes_ % chunk);
  if (cmd_bytes > rem) {
    uint32_t pad[64] = {};
    sched_arc_cmd_nop_t nop{};
    nop.opcode = SCHED_COMPUTE_ARC_CMD_NOP;
    nop.padding_count = (rem / 4u) - 1u;
    std::memcpy(pad, &nop, sizeof(nop));
    emit_ccb_raw(pad, rem);
  }
}

void DirectRuntime::emit_ccb_raw(const void* data, size_t bytes) {
  auto* base = static_cast<uint8_t*>(ccb_info_.host_address);
  uint32_t off = ccb_pi_bytes_ % ccb_size_;
  if (off + bytes <= ccb_size_) {
    std::memcpy(base + off, data, bytes);
  } else {
    size_t first = ccb_size_ - off;
    std::memcpy(base + off, data, first);
    std::memcpy(base, static_cast<const uint8_t*>(data) + first, bytes - first);
  }
  ccb_pi_bytes_ += static_cast<uint32_t>(bytes);
}

void DirectRuntime::append_monitor_cached(
    std::vector<LbwWrite>& out, uint16_t mon_id, uint16_t sob_id,
    uint16_t target_val,
    const std::pair<uint64_t, uint32_t>* writes, size_t n_writes) {
  if (n_writes == 0 || n_writes > 4) {
    throw std::runtime_error("SM2 monitor must have 1..4 target writes");
  }
  const uint32_t sid_group = sob_id / 8u;
  const uint32_t msb_sid = (sid_group >> 8) & 0xFu;
  const uint32_t wr_num = static_cast<uint32_t>(n_writes - 1u);
  const uint32_t mon_cfg = (msb_sid << 16) | ((wr_num & 3u) << 5);
  const uint32_t mask = (~(1u << (sob_id & 7u))) & 0xFFu;
  const uint32_t mon_arm = (sid_group & 0xFFu) | (mask << 8) | (0u << 16) |
                           ((uint32_t(target_val) & 0x7FFFu) << 17);

  for (size_t i = 0; i < n_writes; ++i) {
    const uint32_t m = mon_id + static_cast<uint32_t>(i);
    const uint64_t dst = writes[i].first;
    const uint32_t val = writes[i].second;
    const uint32_t slot_cfg = (i == 0) ? mon_cfg : (msb_sid << 16);
    auto& st = mon_cache_[m & 2047u];
    if (!st.valid || st.addr != dst || st.data != val || st.cfg != slot_cfg) {
      if (!st.valid || lo32(st.addr) != lo32(dst)) {
        out.push_back({gaudi2_to_lbu(kGaudi2Sm2Base + 0x8000ull + m * 4ull), lo32(dst)});
      }
      if (!st.valid || hi32(st.addr) != hi32(dst)) {
        out.push_back({gaudi2_to_lbu(kGaudi2Sm2Base + 0xA000ull + m * 4ull), hi32(dst)});
      }
      if (!st.valid || st.data != val) {
        out.push_back({gaudi2_to_lbu(kGaudi2Sm2Base + 0xC000ull + m * 4ull), val});
      }
      if (!st.valid || st.cfg != slot_cfg) {
        out.push_back({gaudi2_to_lbu(kGaudi2Sm2Base + 0x10000ull + m * 4ull), slot_cfg});
      }
      st.addr = dst;
      st.data = val;
      st.cfg = slot_cfg;
      st.valid = true;
    }
  }
  out.push_back({gaudi2_to_lbu(kGaudi2Sm2Base + 0xE000ull + mon_id * 4ull), mon_arm});
}

void DirectRuntime::emit_lbw_writes(const std::vector<LbwWrite>& writes) {
  // Respect SCAL stream command_alignment so LBW_BURST_WRITE never crosses chunk boundaries.
  const uint32_t chunk = stream_info_.command_alignment
                             ? stream_info_.command_alignment
                             : SCHED_ARC_CCB_STREAM_BUFF_SIZE;
  const size_t max_batch = std::max<size_t>(1u, std::min<size_t>(31u, (chunk - 4u) / 8u));
  uint8_t buf[256];
  size_t i = 0;
  while (i < writes.size()) {
    size_t batch = std::min<size_t>(max_batch, writes.size() - i);
    size_t cmd_bytes = 4u + batch * 8u;
    emit_ccb_align(cmd_bytes);
    sched_arc_cmd_lbw_burst_write_t hdr{};
    hdr.opcode = SCHED_COMPUTE_ARC_CMD_LBW_BURST_WRITE;
    hdr.num_lbw_write = static_cast<uint32_t>(batch);
    hdr.block_next = 0;
    hdr.wait_for_completion = (i + batch == writes.size()) ? 1u : 0u;
    std::memcpy(buf, &hdr, 4);
    for (size_t k = 0; k < batch; ++k) {
      std::memcpy(buf + 4 + k * 8, &writes[i + k].lbu_addr, 4);
      std::memcpy(buf + 4 + k * 8 + 4, &writes[i + k].data, 4);
    }
    emit_ccb_raw(buf, cmd_bytes);
    i += batch;
  }
}

void DirectRuntime::emit_update_recipe_base(uint64_t base0, uint8_t eng_mask) {
  uint8_t groups[4];
  size_t n_groups = 0;
  if (eng_mask & 1u) groups[n_groups++] = SCAL_MME_COMPUTE_GROUP;
  if (eng_mask & 2u) groups[n_groups++] = SCAL_TPC_COMPUTE_GROUP;
  if (eng_mask & 4u) groups[n_groups++] = SCAL_EDMA_COMPUTE_GROUP;
  if (n_groups == 0) return;

  constexpr size_t cmd_bytes = sizeof(sched_arc_cmd_update_recipe_base_v2_t) + sizeof(uint64_t);
  emit_ccb_align(cmd_bytes);
  uint8_t buf[cmd_bytes] = {};
  sched_arc_cmd_update_recipe_base_v2_t hdr{};
  hdr.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
  hdr.num_recipe_addrs = 1;
  hdr.num_engine_group_type = static_cast<uint32_t>(n_groups);
  hdr.recipe_base_index0 = 0;
  for (size_t i = 0; i < n_groups; ++i) hdr.engine_group_type[i] = groups[i];
  std::memcpy(buf, &hdr, sizeof(hdr));
  std::memcpy(buf + sizeof(hdr), &base0, sizeof(base0));
  emit_ccb_raw(buf, cmd_bytes);
}

void DirectRuntime::emit_dispatch_ecb(uint8_t engine_group,
                                      uint32_t dyn_core_addr,
                                      uint32_t static_off_chunks,
                                      uint32_t static_eng_stride_chunks,
                                      bool single_static_chunk) {
  sched_arc_cmd_dispatch_compute_ecb_list_t cmd{};
  cmd.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
  cmd.cmpt_stream_index = 0;
  cmd.use_gc_nop = 0;
  cmd.engine_group_type = engine_group;
  cmd.single_static_chunk = single_static_chunk ? 1u : 0u;
  cmd.single_dynamic_chunk = 1u;
  cmd.static_ecb_list_offset = static_off_chunks;
  cmd.static_ecb_list_eng_offset = static_eng_stride_chunks;
  cmd.dynamic_ecb_list_addr_256 = (dyn_core_addr >> 8) & 0xFFFFFFu;
  emit_ccb_align(sizeof(cmd));
  emit_ccb_raw(&cmd, sizeof(cmd));
}

void DirectRuntime::emit_sched_fence_wait(uint8_t fence_id, uint8_t target) {
  sched_arc_cmd_fence_wait_t cmd{};
  cmd.opcode = SCHED_COMPUTE_ARC_CMD_FENCE_WAIT;
  cmd.fence_id = fence_id;
  cmd.target = target;
  emit_ccb_align(sizeof(cmd));
  emit_ccb_raw(&cmd, sizeof(cmd));
}

void DirectRuntime::submit_ccb() {
  // Align ccb_pi_bytes_ up to submission_alignment using NOPs that never cross 256B chunks.
  const uint32_t chunk = stream_info_.command_alignment
                             ? stream_info_.command_alignment
                             : SCHED_ARC_CCB_STREAM_BUFF_SIZE;
  const uint32_t align = stream_info_.submission_alignment
                             ? stream_info_.submission_alignment
                             : 64u;
  while ((ccb_pi_bytes_ % align) != 0) {
    uint32_t to_align = align - (ccb_pi_bytes_ % align);
    uint32_t to_chunk = chunk - (ccb_pi_bytes_ % chunk);
    uint32_t rem = std::min(to_align, to_chunk);
    uint32_t pad[64] = {};
    sched_arc_cmd_nop_t nop{};
    nop.opcode = SCHED_COMPUTE_ARC_CMD_NOP;
    nop.padding_count = (rem / 4u) - 1u;
    std::memcpy(pad, &nop, sizeof(nop));
    emit_ccb_raw(pad, rem);
  }
  __sync_synchronize();
  int rc = scal_stream_submit(stream_, ccb_pi_bytes_ % ccb_size_, align);
  if (rc != SCAL_SUCCESS) {
    throw std::runtime_error("DirectRuntime: scal_stream_submit failed: " +
                             std::to_string(rc));
  }
}

void DirectRuntime::wait_fence(uint64_t credits, uint64_t timeout_us) {
  if (credits == 0) return;
  hfc_expected_ += credits;
  if (hfc_submitted_ < hfc_expected_) hfc_submitted_ = hfc_expected_;
  if (hfc_info_.ctr) {
    // Fast spin-wait for the first 15 ms (sub-microsecond wakeup latency on 1-15 ms plans!).
    auto t0 = std::chrono::steady_clock::now();
    while (*hfc_info_.ctr < hfc_expected_) {
      auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count();
      if (dt > 15000) break;
      __builtin_ia32_pause();
    }
    if (*hfc_info_.ctr >= hfc_expected_) {
      // Advance SCAL's internal request_counter cleanly without sleeping.
      scal_host_fence_counter_wait(hfc_, credits, timeout_us);
      return;
    }
  }
  int rc = scal_host_fence_counter_wait(hfc_, credits, timeout_us);
  if (rc != SCAL_SUCCESS) {
    std::ostringstream oss;
    oss << "DirectRuntime: host_fence_counter_wait failed (rc=" << rc
        << ", expected=" << hfc_expected_
        << ", ctr=" << (hfc_info_.ctr ? *hfc_info_.ctr : 0) << ")";
    throw std::runtime_error(oss.str());
  }
}

void DirectRuntime::wait_all_async_unlocked(uint64_t timeout_us) {
  if (hfc_submitted_ > hfc_expected_) {
    wait_fence(hfc_submitted_ - hfc_expected_, timeout_us);
  }
}

void DirectRuntime::wait_fence_target(uint64_t target, uint64_t timeout_us) {
  std::lock_guard<std::mutex> lk(mu_);
  if (target > hfc_expected_) {
    wait_fence(target - hfc_expected_, timeout_us);
  }
}

void DirectRuntime::wait_all_async(uint64_t timeout_us) {
  std::lock_guard<std::mutex> lk(mu_);
  wait_all_async_unlocked(timeout_us);
}

void DirectRuntime::emit_pdma_batch_to_sob(const std::vector<PdmaAsyncCopy>& items,
                                           bool is_d2h, uint16_t sob_id,
                                           bool signal_each_batch) {
  if (items.empty()) return;
  __sync_synchronize();
  constexpr size_t kMaxBatch = SCHED_PDMA_MAX_BATCH_TRANSFER_COUNT;  // 4 on Gaudi2 ARC FW
  uint8_t buf[sizeof(sched_arc_cmd_pdma_batch_transfer_t) +
              kMaxBatch * sizeof(sched_arc_pdma_commands_params_t)];
  for (size_t off = 0; off < items.size(); off += kMaxBatch) {
    const size_t cnt = std::min(kMaxBatch, items.size() - off);
    const bool is_last = (off + cnt == items.size());
    const bool sig = signal_each_batch || is_last;
    const size_t cmd_bytes = sizeof(sched_arc_cmd_pdma_batch_transfer_t) +
                             cnt * sizeof(sched_arc_pdma_commands_params_t);
    emit_ccb_align(cmd_bytes);
    std::memset(buf, 0, cmd_bytes);
    sched_arc_cmd_pdma_batch_transfer_t hdr{};
    hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
    hdr.engine_group_type = is_d2h ? SCAL_PDMA_RX_GROUP : SCAL_PDMA_TX_DATA_GROUP;
    hdr.watch_dog_sig_value = 0;
    hdr.signal_to_cg = 0;
    hdr.workload_type = ENG_PDMA_ARC_CMD_BATCH_NO_FRAGMENTATION;
    hdr.stream_ctxt_id = is_d2h ? PDMA_DIR_DEV2HOST : PDMA_DIR_HOST2DEV;
    hdr.has_payload = sig ? 1u : 0u;
    hdr.batch_count = static_cast<uint32_t>(cnt);
    hdr.pay_data = sig ? 0x80000001u : 0u;
    hdr.pay_addr = sig
                       ? static_cast<uint32_t>(kGaudi2Sm2Base + uint64_t(sob_id) * 4ull)
                       : 0u;
    std::memcpy(buf, &hdr, sizeof(hdr));
    for (size_t i = 0; i < cnt; ++i) {
      sched_arc_pdma_commands_params_t p{};
      p.transfer_size = items[off + i].bytes;
      p.src_addr = items[off + i].src_dev;
      p.dst_addr = items[off + i].dst_dev;
      std::memcpy(buf + sizeof(hdr) + i * sizeof(p), &p, sizeof(p));
    }
    emit_ccb_raw(buf, cmd_bytes);
  }
}

uint64_t DirectRuntime::submit_bg_pdma_d2h(const std::vector<PdmaAsyncCopy>& items) {
  if (items.empty()) {
    std::lock_guard<std::mutex> lk(bg_mu_);
    return bg_hfc_submitted_;
  }
  if (!has_bg_pdma_stream_) {
    // Fallback if running with a 1-stream custom SCAL config: serialize cleanly under mu_,
    // chunking to <= 256 items per CCB submit so large D2H batches never exceed the 64 KiB CCB window.
    constexpr size_t kMaxItemsPerSubmit = 256;
    std::lock_guard<std::mutex> lk(mu_);
    wait_all_async_unlocked();
    for (size_t s_off = 0; s_off < items.size(); s_off += kMaxItemsPerSubmit) {
      const size_t s_end = std::min(items.size(), s_off + kMaxItemsPerSubmit);
      std::vector<PdmaAsyncCopy> chunk(items.begin() + s_off, items.begin() + s_end);
      emit_pdma_batch_to_sob(chunk, /*is_d2h=*/true, static_cast<uint16_t>(hfc_info_.so_index));
      submit_ccb();
      wait_fence(1, 10000000ull);
    }
    std::lock_guard<std::mutex> blk(bg_mu_);
    ++bg_hfc_submitted_;
    bg_hfc_expected_ = bg_hfc_submitted_;
    return bg_hfc_submitted_;
  }

  std::lock_guard<std::mutex> lk(bg_mu_);
  const uint32_t chunk = bg_stream_info_.command_alignment
                             ? bg_stream_info_.command_alignment
                             : SCHED_ARC_CCB_STREAM_BUFF_SIZE;
  const uint32_t sub_align = bg_stream_info_.submission_alignment
                                 ? bg_stream_info_.submission_alignment
                                 : 64u;
  auto emit_bg_raw = [&](const void* data, size_t bytes) {
    auto* base = static_cast<uint8_t*>(bg_ccb_info_.host_address);
    uint32_t off = bg_ccb_pi_bytes_ % bg_ccb_size_;
    if (off + bytes <= bg_ccb_size_) {
      std::memcpy(base + off, data, bytes);
    } else {
      size_t first = bg_ccb_size_ - off;
      std::memcpy(base + off, data, first);
      std::memcpy(base, static_cast<const uint8_t*>(data) + first, bytes - first);
    }
    bg_ccb_pi_bytes_ += static_cast<uint32_t>(bytes);
  };
  auto emit_bg_align = [&](size_t cmd_bytes) {
    uint32_t rem = chunk - (bg_ccb_pi_bytes_ % chunk);
    if (cmd_bytes > rem) {
      uint32_t pad[64] = {};
      sched_arc_cmd_nop_t nop{};
      nop.opcode = SCHED_COMPUTE_ARC_CMD_NOP;
      nop.padding_count = (rem / 4u) - 1u;
      std::memcpy(pad, &nop, sizeof(nop));
      emit_bg_raw(pad, rem);
    }
  };
  auto wait_bg_credits = [&](uint64_t credits, uint64_t timeout_us) {
    if (credits == 0) return;
    bg_hfc_expected_ += credits;
    if (bg_hfc_info_.ctr) {
      auto t0 = std::chrono::steady_clock::now();
      while (*bg_hfc_info_.ctr < bg_hfc_expected_) {
        auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
        if (dt > 50) break;  // Brief 50 us poll, then yield to SCAL wait without burning CPU
        __builtin_ia32_pause();
      }
    }
    int rc = scal_host_fence_counter_wait(bg_hfc_, credits, timeout_us);
    if (rc != SCAL_SUCCESS) {
      throw std::runtime_error("DirectRuntime: bg host_fence_counter_wait failed: " +
                               std::to_string(rc));
    }
  };

  // Cap each CCB submission to <= 256 items (64 PDMA_BATCH_TRANSFER commands <= 16 KiB << 64 KiB).
  constexpr size_t kMaxItemsPerSubmit = 256;
  constexpr size_t kMaxBatch = SCHED_PDMA_MAX_BATCH_TRANSFER_COUNT;
  uint8_t buf[sizeof(sched_arc_cmd_pdma_batch_transfer_t) +
              kMaxBatch * sizeof(sched_arc_pdma_commands_params_t)];

  for (size_t s_off = 0; s_off < items.size(); s_off += kMaxItemsPerSubmit) {
    // Keep at most 2 submissions in flight so the 256 KiB bg_ccb ring never wraps over live cmds.
    if (bg_hfc_submitted_ - bg_hfc_expected_ >= 2ull) {
      wait_bg_credits((bg_hfc_submitted_ - bg_hfc_expected_) - 1ull, 10000000ull);
    }
    const size_t s_end = std::min(items.size(), s_off + kMaxItemsPerSubmit);
    for (size_t off = s_off; off < s_end; off += kMaxBatch) {
      const size_t cnt = std::min(kMaxBatch, s_end - off);
      const bool is_last = (off + cnt == s_end);
      const size_t cmd_bytes = sizeof(sched_arc_cmd_pdma_batch_transfer_t) +
                               cnt * sizeof(sched_arc_pdma_commands_params_t);
      emit_bg_align(cmd_bytes);
      std::memset(buf, 0, cmd_bytes);
      sched_arc_cmd_pdma_batch_transfer_t hdr{};
      hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
      hdr.engine_group_type = SCAL_PDMA_RX_GROUP;
      hdr.watch_dog_sig_value = 0;
      hdr.signal_to_cg = 0;
      hdr.workload_type = ENG_PDMA_ARC_CMD_BATCH_NO_FRAGMENTATION;
      hdr.stream_ctxt_id = PDMA_DIR_DEV2HOST;
      hdr.has_payload = is_last ? 1u : 0u;
      hdr.batch_count = static_cast<uint32_t>(cnt);
      hdr.pay_data = is_last ? 0x80000001u : 0u;
      hdr.pay_addr =
          is_last
              ? static_cast<uint32_t>(kGaudi2Sm2Base + uint64_t(bg_hfc_info_.so_index) * 4ull)
              : 0u;
      std::memcpy(buf, &hdr, sizeof(hdr));
      for (size_t i = 0; i < cnt; ++i) {
        sched_arc_pdma_commands_params_t p{};
        p.transfer_size = items[off + i].bytes;
        p.src_addr = items[off + i].src_dev;
        p.dst_addr = items[off + i].dst_dev;
        std::memcpy(buf + sizeof(hdr) + i * sizeof(p), &p, sizeof(p));
      }
      emit_bg_raw(buf, cmd_bytes);
    }

    while ((bg_ccb_pi_bytes_ % sub_align) != 0) {
      uint32_t to_align = sub_align - (bg_ccb_pi_bytes_ % sub_align);
      uint32_t to_chunk = chunk - (bg_ccb_pi_bytes_ % chunk);
      uint32_t rem = std::min(to_align, to_chunk);
      uint32_t pad[64] = {};
      sched_arc_cmd_nop_t nop{};
      nop.opcode = SCHED_COMPUTE_ARC_CMD_NOP;
      nop.padding_count = (rem / 4u) - 1u;
      std::memcpy(pad, &nop, sizeof(nop));
      emit_bg_raw(pad, rem);
    }
    __sync_synchronize();
    int rc = scal_stream_submit(bg_stream_, bg_ccb_pi_bytes_ % bg_ccb_size_, sub_align);
    if (rc != SCAL_SUCCESS) {
      throw std::runtime_error("DirectRuntime: bg scal_stream_submit failed: " +
                               std::to_string(rc));
    }
    ++bg_hfc_submitted_;
  }
  return bg_hfc_submitted_;
}

void DirectRuntime::wait_bg_pdma_target(uint64_t target, uint64_t timeout_us) {
  std::lock_guard<std::mutex> lk(bg_mu_);
  if (!has_bg_pdma_stream_ || target <= bg_hfc_expected_) return;
  const uint64_t credits = target - bg_hfc_expected_;
  bg_hfc_expected_ = target;
  if (bg_hfc_info_.ctr) {
    auto t0 = std::chrono::steady_clock::now();
    while (*bg_hfc_info_.ctr < bg_hfc_expected_) {
      auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count();
      if (dt > 50) break;
      __builtin_ia32_pause();
    }
  }
  int rc = scal_host_fence_counter_wait(bg_hfc_, credits, timeout_us);
  if (rc != SCAL_SUCCESS) {
    throw std::runtime_error("DirectRuntime: bg host_fence_counter_wait failed: " +
                             std::to_string(rc));
  }
}

void DirectRuntime::wait_all_bg_pdma(uint64_t timeout_us) {
  uint64_t target = 0;
  {
    std::lock_guard<std::mutex> lk(bg_mu_);
    target = bg_hfc_submitted_;
  }
  wait_bg_pdma_target(target, timeout_us);
}

void DirectRuntime::pdma_h2d_from_stage_unlocked(uint64_t dst_dev, uint64_t bytes) {
  wait_all_async_unlocked();
  __sync_synchronize();
  constexpr size_t cmd_bytes = sizeof(sched_arc_cmd_pdma_batch_transfer_t) +
                               sizeof(sched_arc_pdma_commands_params_t);
  emit_ccb_align(cmd_bytes);
  uint8_t buf[cmd_bytes] = {};
  sched_arc_cmd_pdma_batch_transfer_t hdr{};
  hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
  hdr.engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
  hdr.watch_dog_sig_value = 0;
  hdr.signal_to_cg = 0;
  hdr.workload_type = ENG_PDMA_ARC_CMD_BATCH_NO_FRAGMENTATION;
  hdr.stream_ctxt_id = PDMA_DIR_HOST2DEV;
  hdr.has_payload = 1;
  hdr.batch_count = 1;
  hdr.pay_data = 0x80000001u;
  hdr.pay_addr = static_cast<uint32_t>(kGaudi2Sm2Base + hfc_info_.so_index * 4ull);

  sched_arc_pdma_commands_params_t p{};
  p.transfer_size = static_cast<uint32_t>(bytes);
  p.src_addr = stage_info_.device_address;
  p.dst_addr = dst_dev;

  std::memcpy(buf, &hdr, sizeof(hdr));
  std::memcpy(buf + sizeof(hdr), &p, sizeof(p));
  emit_ccb_raw(buf, cmd_bytes);
  submit_ccb();
  wait_fence(1, 10000000ull);
}

void DirectRuntime::h2d_sync(uint64_t dst_dev, const void* src_host,
                             uint64_t bytes) {
  if (bytes == 0) return;
  std::lock_guard<std::mutex> lk(mu_);
  wait_all_async_unlocked();
  const auto* src_p = static_cast<const uint8_t*>(src_host);
  uint64_t done = 0;
  while (done < bytes) {
    uint64_t chunk = std::min(bytes - done, stage_size_);
    std::memcpy(stage_info_.host_address, src_p + done, chunk);
    pdma_h2d_from_stage_unlocked(dst_dev + done, chunk);
    done += chunk;
  }
}

void DirectRuntime::d2h_sync(void* dst_host, uint64_t src_dev, uint64_t bytes) {
  if (bytes == 0) return;
  std::lock_guard<std::mutex> lk(mu_);
  wait_all_async_unlocked();
  auto* dst_p = static_cast<uint8_t*>(dst_host);
  uint64_t done = 0;
  while (done < bytes) {
    uint64_t chunk = std::min(bytes - done, stage_size_);

    constexpr size_t cmd_bytes = sizeof(sched_arc_cmd_pdma_batch_transfer_t) +
                                 sizeof(sched_arc_pdma_commands_params_t);
    emit_ccb_align(cmd_bytes);
    uint8_t buf[cmd_bytes] = {};
    sched_arc_cmd_pdma_batch_transfer_t hdr{};
    hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
    hdr.engine_group_type = SCAL_PDMA_RX_GROUP;
    hdr.watch_dog_sig_value = 0;
    hdr.signal_to_cg = 0;
    hdr.workload_type = ENG_PDMA_ARC_CMD_BATCH_NO_FRAGMENTATION;
    hdr.stream_ctxt_id = PDMA_DIR_DEV2HOST;
    hdr.has_payload = 1;
    hdr.batch_count = 1;
    hdr.pay_data = 0x80000001u;
    hdr.pay_addr = static_cast<uint32_t>(kGaudi2Sm2Base + hfc_info_.so_index * 4ull);

    sched_arc_pdma_commands_params_t p{};
    p.transfer_size = static_cast<uint32_t>(chunk);
    p.src_addr = src_dev + done;
    p.dst_addr = stage_info_.device_address;

    std::memcpy(buf, &hdr, sizeof(hdr));
    std::memcpy(buf + sizeof(hdr), &p, sizeof(p));
    emit_ccb_raw(buf, cmd_bytes);
    submit_ccb();
    wait_fence(1, 10000000ull);
    __sync_synchronize();
    std::memcpy(dst_p + done, stage_info_.host_address, chunk);
    done += chunk;
  }
}

void DirectRuntime::d2d_sync(uint64_t dst_dev, uint64_t src_dev,
                             uint64_t bytes) {
  if (bytes == 0) return;
  std::lock_guard<std::mutex> lk(mu_);
  wait_all_async_unlocked();
  constexpr size_t cmd_bytes = sizeof(sched_arc_cmd_pdma_batch_transfer_t) +
                               sizeof(sched_arc_pdma_commands_params_t);
  emit_ccb_align(cmd_bytes);
  uint8_t buf[cmd_bytes] = {};
  sched_arc_cmd_pdma_batch_transfer_t hdr{};
  hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
  hdr.engine_group_type = SCAL_PDMA_RX_GROUP;
  hdr.signal_to_cg = 0;
  hdr.workload_type = ENG_PDMA_ARC_CMD_BATCH_NO_FRAGMENTATION;
  hdr.stream_ctxt_id = PDMA_DIR_DEV2DEV;
  hdr.has_payload = 1;
  hdr.batch_count = 1;
  hdr.pay_data = 0x80000001u;
  hdr.pay_addr = static_cast<uint32_t>(kGaudi2Sm2Base + hfc_info_.so_index * 4ull);

  sched_arc_pdma_commands_params_t p{};
  p.transfer_size = static_cast<uint32_t>(bytes);
  p.src_addr = src_dev;
  p.dst_addr = dst_dev;

  std::memcpy(buf, &hdr, sizeof(hdr));
  std::memcpy(buf + sizeof(hdr), &p, sizeof(p));
  emit_ccb_raw(buf, cmd_bytes);
  submit_ccb();
  wait_fence(1, 10000000ull);
}

void DirectRuntime::patch_u64(uint64_t dst_dev, uint64_t val) {
  h2d_sync(dst_dev, &val, sizeof(val));
}

void DirectRuntime::patch_u32(uint64_t dst_dev, uint32_t val) {
  h2d_sync(dst_dev, &val, sizeof(val));
}

void DirectRuntime::run_plan(const DirectPlan& plan, uint64_t timeout_us) {
  run_chain({&plan}, timeout_us);
}

void DirectRuntime::submit_plan_async(const DirectPlan& p) {
  if (!p.is_finalized()) {
    throw std::runtime_error("DirectRuntime::submit_plan_async: plan not finalized");
  }
  std::lock_guard<std::mutex> lk(mu_);
  wait_all_async_unlocked();
  emit_update_recipe_base(hbm_arena_info_.device_address, p.active_eng_mask_);

  lbw_scratch_.clear();
  for (uint16_t sob : p.used_sobs_) {
    lbw_scratch_.push_back(
        {gaudi2_to_lbu(kGaudi2Sm2Base + uint64_t(sob) * 4ull), 0u});
  }
  for (const auto& ms : p.monitors_) {
    append_monitor_cached(lbw_scratch_, ms.mon_id, ms.sob_id, ms.target_val,
                          ms.writes.data(), ms.num_writes);
  }
  for (const auto& ms : p.special_monitors_) {
    append_monitor_cached(lbw_scratch_, ms.mon_id, ms.sob_id, ms.target_val,
                          ms.writes.data(), ms.num_writes);
  }
  uint16_t term_mon = static_cast<uint16_t>(mon_info_.baseIdx + mon_info_.size - 1u);
  std::pair<uint64_t, uint32_t> tw{kGaudi2Sm2Base + uint64_t(hfc_info_.so_index) * 4ull,
                                   0x80000001u};
  append_monitor_cached(lbw_scratch_, term_mon, p.done_sob_, p.done_count_, &tw, 1);
  emit_lbw_writes(lbw_scratch_);

  for (int g = 0; g < 3; ++g) {
    if (p.groups_[g].active) {
      emit_dispatch_ecb(p.groups_[g].engine_group, p.groups_[g].dyn_core_addr,
                        p.groups_[g].static_off_chunks,
                        p.groups_[g].static_eng_stride_chunks,
                        p.groups_[g].single_static_chunk);
    }
  }
  submit_ccb();
}

void DirectRuntime::wait_async(uint64_t timeout_us) {
  std::lock_guard<std::mutex> lk(mu_);
  wait_fence(1, timeout_us);
}

void DirectRuntime::run_chain(const std::vector<const DirectPlan*>& plans,
                              uint64_t timeout_us) {
  if (plans.empty()) return;
  std::lock_guard<std::mutex> lk(mu_);
  wait_all_async_unlocked(timeout_us);

  // Validate all plans and compute combined active engine mask upfront.
  uint8_t all_mask = 0;
  for (const auto* p : plans) {
    if (!p || !p->is_finalized()) {
      throw std::runtime_error("DirectRuntime::run_chain: plan not finalized");
    }
    all_mask |= p->active_eng_mask_;
  }

  // Gaudi2 SCAL ARCFARM_0 stream has a 64 KiB per-submit CCB window limit.
  // Partition long plan chains (e.g. 40L Decode or 128K-512K QSA TileMax Indexer)
  // into sub-chains whose emitted CCB bytes stay strictly <= 52 KiB (< 64 KiB).
  // Account for mon_cache_ hits accurately (while conservatively marking any monitor
  // reused within the same sub-chain as uncached) so 40L Decode packs into ~2 sub-chains
  // instead of 8!
  const uint32_t max_sub_ccb =
      std::min<uint32_t>(52u * 1024u, (ccb_size_ > 8192u) ? (ccb_size_ - 8192u) : ccb_size_);
  std::array<MonSlotState, 2048> sim_cache = mon_cache_;
  auto est_plan_ccb_live = [&](const DirectPlan& p, bool commit) -> uint32_t {
    uint32_t w = static_cast<uint32_t>(p.used_sobs_.size()) + 5u;  // SOB zeros + term_mon
    auto count_mon = [&](const DirectPlan::MonitorSetup& ms) {
      const uint32_t sid_group = ms.sob_id / 8u;
      const uint32_t msb_sid = (sid_group >> 8) & 0xFu;
      const uint32_t wr_num = static_cast<uint32_t>(ms.num_writes - 1u);
      const uint32_t mon_cfg = (msb_sid << 16) | ((wr_num & 3u) << 5);
      for (uint8_t i = 0; i < ms.num_writes; ++i) {
        const uint32_t m = (ms.mon_id + uint32_t(i)) & 2047u;
        const uint64_t dst = ms.writes[i].first;
        const uint32_t val = ms.writes[i].second;
        const uint32_t slot_cfg = (i == 0u) ? mon_cfg : (msb_sid << 16);
        auto& st = sim_cache[m];
        if (!st.valid || st.addr != dst || st.data != val || st.cfg != slot_cfg) {
          if (!st.valid || lo32(st.addr) != lo32(dst)) w += 1u;
          if (!st.valid || hi32(st.addr) != hi32(dst)) w += 1u;
          if (!st.valid || st.data != val) w += 1u;
          if (!st.valid || st.cfg != slot_cfg) w += 1u;
          if (commit) {
            st.addr = dst;
            st.data = val;
            st.cfg = slot_cfg;
            st.valid = true;
          }
        }
      }
      w += 1u;  // MON_ARM
    };
    for (const auto& ms : p.monitors_) count_mon(ms);
    for (const auto& ms : p.special_monitors_) count_mon(ms);
    // emit_lbw_writes packs up to 31 writes into a 256B aligned chunk (+1 chunk alignment slack + dispatch/fence).
    return (((w + 30u) / 31u) + 1u) * 256u + 384u;
  };

  // Always refresh recipe base 0 -> hbm_arena_info_.device_address for active groups
  // (Synapse/PyTorch ops between Direct calls may have overwritten recipe base 0!).
  constexpr uint8_t kChainFenceId = 63;

  static const bool dbg_chain = (std::getenv("VLLM_DIRECT_DEBUG_CHAIN") != nullptr);
  size_t sub_start = 0;
  while (sub_start < plans.size()) {
    uint32_t sub_est = 512u;
    size_t sub_end = sub_start;
    while (sub_end < plans.size()) {
      uint32_t pb = est_plan_ccb_live(*plans[sub_end], /*commit=*/false);
      if (sub_end > sub_start && sub_est + pb > max_sub_ccb) break;
      (void)est_plan_ccb_live(*plans[sub_end], /*commit=*/true);
      sub_est += pb;
      ++sub_end;
    }

    const uint32_t pi_start = ccb_pi_bytes_;
    emit_update_recipe_base(hbm_arena_info_.device_address, all_mask);

    for (size_t idx = sub_start; idx < sub_end; ++idx) {
      const DirectPlan& p = *plans[idx];
      const bool is_sub_last = (idx + 1 == sub_end);

      // 1. Zero all SOBs and arm all internal SM2 monitors (with host-side mon_rearm_only config cache!),
      //    plus arm the final completion monitor using the dedicated last reserved special monitor slot!
      lbw_scratch_.clear();
      for (uint16_t sob : p.used_sobs_) {
        lbw_scratch_.push_back(
            {gaudi2_to_lbu(kGaudi2Sm2Base + uint64_t(sob) * 4ull), 0u});
      }
      for (const auto& ms : p.monitors_) {
        append_monitor_cached(lbw_scratch_, ms.mon_id, ms.sob_id, ms.target_val,
                              ms.writes.data(), ms.num_writes);
      }
      for (const auto& ms : p.special_monitors_) {
        append_monitor_cached(lbw_scratch_, ms.mon_id, ms.sob_id, ms.target_val,
                              ms.writes.data(), ms.num_writes);
      }

      uint16_t term_mon = static_cast<uint16_t>(mon_info_.baseIdx + mon_info_.size - 1u);
      if (is_sub_last) {
        std::pair<uint64_t, uint32_t> tw{kGaudi2Sm2Base + uint64_t(hfc_info_.so_index) * 4ull,
                                         0x80000001u};
        append_monitor_cached(lbw_scratch_, term_mon, p.done_sob_, p.done_count_, &tw, 1);
      } else {
        sched_mon_exp_fence_t msg{};
        msg.opcode = MON_EXP_FENCE_UPDATE;
        msg.fence_id = kChainFenceId;
        uint32_t msg_raw = msg.raw;
        std::pair<uint64_t, uint32_t> tw{sched_info_.dccm_message_queue_address, msg_raw};
        append_monitor_cached(lbw_scratch_, term_mon, p.done_sob_, p.done_count_, &tw, 1);
      }
      emit_lbw_writes(lbw_scratch_);

      // 3. Dispatch all active engine groups in parallel!
      for (int g = 0; g < 3; ++g) {
        if (p.groups_[g].active) {
          emit_dispatch_ecb(p.groups_[g].engine_group, p.groups_[g].dyn_core_addr,
                            p.groups_[g].static_off_chunks,
                            p.groups_[g].static_eng_stride_chunks,
                            p.groups_[g].single_static_chunk);
        }
      }

      // 4. If another plan follows in this sub-chain, park ARCFARM_0 stream on kChainFenceId!
      if (!is_sub_last) {
        emit_sched_fence_wait(kChainFenceId, 1);
      }
    }

    if (dbg_chain) {
      std::fprintf(stderr,
                   "[run_chain] sub=[%zu..%zu)/%zu pi=%u..%u (%u B) est=%u mask=0x%x arena=0x%llx "
                   "last_plan='%s' hbm_off=%llu core=0x%x dyn=[0x%x,0x%x,0x%x] sobs=%zu mons=%zu\n",
                   sub_start, sub_end, plans.size(), pi_start, ccb_pi_bytes_,
                   ccb_pi_bytes_ - pi_start, sub_est, unsigned(all_mask),
                   (unsigned long long)hbm_arena_info_.device_address,
                   plans[sub_end - 1]->name().c_str(),
                   (unsigned long long)plans[sub_end - 1]->hbm_block_.offset_from_base,
                   plans[sub_end - 1]->hbm_block_.core_addr,
                   plans[sub_end - 1]->groups_[0].dyn_core_addr,
                   plans[sub_end - 1]->groups_[1].dyn_core_addr,
                   plans[sub_end - 1]->groups_[2].dyn_core_addr,
                   plans[sub_end - 1]->used_sobs_.size(),
                   plans[sub_end - 1]->monitors_.size());
      std::fflush(stderr);
    }
    if (ccb_pi_bytes_ - pi_start >= ccb_size_ - 4096u) {
      throw std::runtime_error("DirectRuntime::run_chain: CCB ring overflow (" +
                               std::to_string(ccb_pi_bytes_ - pi_start) + " B)");
    }
    submit_ccb();
    wait_fence(1, timeout_us);
    sub_start = sub_end;
  }
}

uint64_t DirectRuntime::submit_chain_async(
    const std::vector<PdmaAsyncCopy>& pre_h2d,
    const std::vector<const DirectPlan*>& plans,
    const std::vector<PdmaAsyncCopy>& post_d2h) {
  if (plans.empty()) {
    throw std::runtime_error("DirectRuntime::submit_chain_async: empty plans");
  }
  std::lock_guard<std::mutex> lk(mu_);

  uint8_t all_mask = 0;
  for (const auto* p : plans) {
    if (!p || !p->is_finalized()) {
      throw std::runtime_error("DirectRuntime::submit_chain_async: plan not finalized");
    }
    all_mask |= p->active_eng_mask_;
  }
  if (const char* dbg = std::getenv("VLLM_DIRECT_DEBUG_CHAIN"); dbg && dbg[0] == '2') {
    std::fprintf(stderr,
                 "[submit_chain_async hfc=%llu] arena=0x%llx pre=%zu plans=%zu post=%zu\n",
                 (unsigned long long)(hfc_submitted_ + 1ull),
                 (unsigned long long)hbm_arena_info_.device_address,
                 pre_h2d.size(), plans.size(), post_d2h.size());
    for (size_t i = 0; i < pre_h2d.size(); ++i) {
      std::fprintf(stderr, "  pre[%zu]: 0x%llx -> 0x%llx (%u B)\n",
                   i, (unsigned long long)pre_h2d[i].src_dev,
                   (unsigned long long)pre_h2d[i].dst_dev, pre_h2d[i].bytes);
    }
    for (size_t i = 0; i < plans.size(); ++i) {
      const auto* p = plans[i];
      std::fprintf(stderr, "  plan[%zu] '%s': dev=0x%llx..0x%llx (off=0x%llx sz=%llu)\n",
                   i, p->name().c_str(),
                   (unsigned long long)p->hbm_block_.dev_addr,
                   (unsigned long long)(p->hbm_block_.dev_addr + p->hbm_block_.size),
                   (unsigned long long)p->hbm_block_.offset_from_base,
                   (unsigned long long)p->hbm_block_.size);
    }
    std::fflush(stderr);
  }

  constexpr uint8_t kChainFenceId = 63;
  // Reserve 4-aligned 2-write monitor + dedicated 1-write monitor in top 8 slots of mon_pool_
  // so neither ever collides with DirectPlan special monitors or thrashes mon_cache_!
  const uint16_t term_mon_2w =
      static_cast<uint16_t>((mon_info_.baseIdx + mon_info_.size - 4u) & ~3u);
  const uint16_t term_mon_1w = static_cast<uint16_t>(term_mon_2w + 2u);
  const uint16_t pdma_sob =
      static_cast<uint16_t>(so_info_.baseIdx + so_info_.size - 1u);

  sched_mon_exp_fence_t fmsg{};
  fmsg.opcode = MON_EXP_FENCE_UPDATE;
  fmsg.fence_id = kChainFenceId;
  const uint32_t fmsg_raw = fmsg.raw;
  const std::pair<uint64_t, uint32_t> tw_fence{sched_info_.dccm_message_queue_address, fmsg_raw};
  const std::pair<uint64_t, uint32_t> tw_both[2] = {
      {kGaudi2Sm2Base + uint64_t(hfc_info_.so_index) * 4ull, 0x80000001u},
      {sched_info_.dccm_message_queue_address, fmsg_raw},
  };

  const uint32_t max_sub_ccb =
      std::min<uint32_t>(52u * 1024u,
                         (ccb_size_ > 8192u) ? (ccb_size_ - 8192u) : ccb_size_);
  static const bool nowait_slice = []() {
    const char* e = std::getenv("VLLM_QWEN4_DIRECT_ASYNC_NOWAIT_SLICE");
    return !e || (e[0] != '0');
  }();

  std::array<MonSlotState, 2048> sim_cache = mon_cache_;
  auto est_plan_ccb_live = [&](const DirectPlan& p, bool commit) -> uint32_t {
    uint32_t w = static_cast<uint32_t>(p.used_sobs_.size()) + 10u;
    auto count_mon = [&](const DirectPlan::MonitorSetup& ms) {
      const uint32_t sid_group = ms.sob_id / 8u;
      const uint32_t msb_sid = (sid_group >> 8) & 0xFu;
      const uint32_t wr_num = static_cast<uint32_t>(ms.num_writes - 1u);
      const uint32_t mon_cfg = (msb_sid << 16) | ((wr_num & 3u) << 5);
      for (uint8_t i = 0; i < ms.num_writes; ++i) {
        const uint32_t m = (ms.mon_id + uint32_t(i)) & 2047u;
        const uint64_t dst = ms.writes[i].first;
        const uint32_t val = ms.writes[i].second;
        const uint32_t slot_cfg = (i == 0u) ? mon_cfg : (msb_sid << 16);
        auto& st = sim_cache[m];
        if (!st.valid || st.addr != dst || st.data != val || st.cfg != slot_cfg) {
          if (!st.valid || lo32(st.addr) != lo32(dst)) w += 1u;
          if (!st.valid || hi32(st.addr) != hi32(dst)) w += 1u;
          if (!st.valid || st.data != val) w += 1u;
          if (!st.valid || st.cfg != slot_cfg) w += 1u;
          if (commit) {
            st.addr = dst;
            st.data = val;
            st.cfg = slot_cfg;
            st.valid = true;
          }
        }
      }
      w += 1u;
    };
    for (const auto& ms : p.monitors_) count_mon(ms);
    for (const auto& ms : p.special_monitors_) count_mon(ms);
    return (((w + 30u) / 31u) + 1u) * 256u + 384u;
  };

  size_t sub_start = 0;
  bool emitted_pre = false;
  while (sub_start < plans.size()) {
    uint32_t sub_est =
        emitted_pre
            ? 512u
            : (2048u + static_cast<uint32_t>(pre_h2d.size()) * 64u);
    size_t sub_end = sub_start;
    while (sub_end < plans.size()) {
      uint32_t pb = est_plan_ccb_live(*plans[sub_end], /*commit=*/false);
      if (sub_end > sub_start && sub_est + pb > max_sub_ccb) break;
      (void)est_plan_ccb_live(*plans[sub_end], /*commit=*/true);
      sub_est += pb;
      ++sub_end;
    }
    const bool is_final_slice = (sub_end == plans.size());
    const uint32_t pi_start = ccb_pi_bytes_;

    if (!emitted_pre) {
      if (!pre_h2d.empty()) {
        constexpr size_t kMaxBatch = SCHED_PDMA_MAX_BATCH_TRANSFER_COUNT;
        const uint16_t n_pre_batches =
            static_cast<uint16_t>((pre_h2d.size() + kMaxBatch - 1u) / kMaxBatch);
        lbw_scratch_.clear();
        lbw_scratch_.push_back({gaudi2_to_lbu(kGaudi2Sm2Base + uint64_t(pdma_sob) * 4ull), 0u});
        append_monitor_cached(lbw_scratch_, term_mon_1w, pdma_sob, n_pre_batches, &tw_fence, 1);
        emit_lbw_writes(lbw_scratch_);
        emit_pdma_batch_to_sob(pre_h2d, /*is_d2h=*/false, pdma_sob,
                               /*signal_each_batch=*/true);
        emit_sched_fence_wait(kChainFenceId, 1);
      }
      emit_update_recipe_base(hbm_arena_info_.device_address, all_mask);
      emitted_pre = true;
    } else if (!nowait_slice) {
      emit_update_recipe_base(hbm_arena_info_.device_address, all_mask);
    }

    for (size_t idx = sub_start; idx < sub_end; ++idx) {
      const DirectPlan& p = *plans[idx];
      const bool is_very_last_plan = (idx + 1u == plans.size());
      const bool plan_signals_hfc = (is_very_last_plan && post_d2h.empty());
      const bool slice_needs_wait = (!is_final_slice && !nowait_slice && (idx + 1u == sub_end));

      lbw_scratch_.clear();
      for (uint16_t sob : p.used_sobs_) {
        lbw_scratch_.push_back(
            {gaudi2_to_lbu(kGaudi2Sm2Base + uint64_t(sob) * 4ull), 0u});
      }
      for (const auto& ms : p.monitors_) {
        append_monitor_cached(lbw_scratch_, ms.mon_id, ms.sob_id, ms.target_val,
                              ms.writes.data(), ms.num_writes);
      }
      for (const auto& ms : p.special_monitors_) {
        append_monitor_cached(lbw_scratch_, ms.mon_id, ms.sob_id, ms.target_val,
                              ms.writes.data(), ms.num_writes);
      }

      if (plan_signals_hfc || slice_needs_wait) {
        append_monitor_cached(lbw_scratch_, term_mon_2w, p.done_sob_, p.done_count_, tw_both, 2);
      } else {
        append_monitor_cached(lbw_scratch_, term_mon_1w, p.done_sob_, p.done_count_, &tw_fence, 1);
      }
      emit_lbw_writes(lbw_scratch_);

      for (int g = 0; g < 3; ++g) {
        if (p.groups_[g].active) {
          emit_dispatch_ecb(p.groups_[g].engine_group, p.groups_[g].dyn_core_addr,
                            p.groups_[g].static_off_chunks,
                            p.groups_[g].static_eng_stride_chunks,
                            p.groups_[g].single_static_chunk);
        }
      }
      emit_sched_fence_wait(kChainFenceId, 1);
    }

    if (is_final_slice && !post_d2h.empty()) {
      constexpr size_t kMaxBatch = SCHED_PDMA_MAX_BATCH_TRANSFER_COUNT;
      const uint16_t n_post_batches =
          static_cast<uint16_t>((post_d2h.size() + kMaxBatch - 1u) / kMaxBatch);
      lbw_scratch_.clear();
      lbw_scratch_.push_back({gaudi2_to_lbu(kGaudi2Sm2Base + uint64_t(pdma_sob) * 4ull), 0u});
      append_monitor_cached(lbw_scratch_, term_mon_2w, pdma_sob, n_post_batches, tw_both, 2);
      emit_lbw_writes(lbw_scratch_);
      emit_pdma_batch_to_sob(post_d2h, /*is_d2h=*/true, pdma_sob,
                             /*signal_each_batch=*/true);
      emit_sched_fence_wait(kChainFenceId, 1);
    }

    if (ccb_pi_bytes_ - pi_start >= ccb_size_ - 4096u) {
      throw std::runtime_error("DirectRuntime::submit_chain_async: CCB slice overflow (" +
                               std::to_string(ccb_pi_bytes_ - pi_start) + " B)");
    }
    submit_ccb();
    if (!is_final_slice && !nowait_slice) {
      ++hfc_submitted_;
      wait_all_async_unlocked();
    }
    sub_start = sub_end;
  }

  ++hfc_submitted_;
  return hfc_submitted_;
}

// ============================= DirectPlan =============================

DirectPlan::DirectPlan(DirectRuntime& rt, std::string name)
    : rt_(rt),
      name_(std::move(name)),
      mme_qman_(kNumMmeEngines),
      edma_qman_(kNumEdmaEngines) {
  mme_qman_[0].reserve(65536);
  mme_qman_[1].reserve(65536);
  tpc_qman_blob_.reserve(16384);
  tpc_cmd_refs_.reserve(256);
  for (auto& q : edma_qman_) q.reserve(4096);
  used_sobs_.reserve(64);
  monitors_.reserve(64);
  all_tokens_.reserve(64);
}

void DirectPlan::reset(const char* new_name) {
  if (new_name) name_.assign(new_name);
  finalized_ = false;
  for (auto& q : mme_qman_) q.clear();
  tpc_qman_blob_.clear();
  tpc_cmd_refs_.clear();
  for (auto& q : edma_qman_) q.clear();
  mme_has_prev_ = {false, false};
  mme_prev_act_ = {nullptr, nullptr};
  mme_prev_so_ = {};
  next_sob_off_ = 0;
  next_mon_off_ = 0;
  next_special_mon_off_ = 0;
  used_sobs_.clear();
  all_tokens_.clear();
  terminals_.clear();
  monitors_.clear();
  special_monitors_.clear();
  hbm_block_ = {};
  staged_bytes_ = 0;
  groups_ = {};
  active_eng_mask_ = 0;
  done_sob_ = 0;
  done_count_ = 0;
}

void DirectPlan::reserve_hint(size_t mme_bytes_per_eng, size_t tpc_blob_bytes,
                              size_t edma_bytes_per_eng, size_t num_monitors) {
  for (auto& q : mme_qman_) {
    if (q.capacity() < mme_bytes_per_eng) q.reserve(mme_bytes_per_eng);
  }
  if (tpc_qman_blob_.capacity() < tpc_blob_bytes) tpc_qman_blob_.reserve(tpc_blob_bytes);
  for (auto& q : edma_qman_) {
    if (q.capacity() < edma_bytes_per_eng) q.reserve(edma_bytes_per_eng);
  }
  if (monitors_.capacity() < num_monitors) monitors_.reserve(num_monitors);
}

uint16_t DirectPlan::alloc_sob() {
  if (next_sob_off_ >= rt_.sob_pool_size()) {
    throw std::runtime_error("DirectPlan '" + name_ + "': SOB pool exhausted (" +
                             std::to_string(rt_.sob_pool_size()) + ")");
  }
  uint16_t sob = static_cast<uint16_t>(rt_.sob_pool_base() + next_sob_off_++);
  used_sobs_.push_back(sob);
  return sob;
}

uint16_t DirectPlan::alloc_monitors(uint16_t count) {
  // Reserve top 32 monitors for special non-1 payloads (fan-in + completion).
  constexpr uint16_t kSpecialReserve = 32;
  uint16_t fence_cap = (rt_.mon_pool_size() > kSpecialReserve)
                           ? static_cast<uint16_t>(rt_.mon_pool_size() - kSpecialReserve)
                           : 0;
  // Align multi-write monitors (wr_num > 0) to 4-slot boundaries on Gaudi2 SM2.
  uint16_t off = next_mon_off_;
  if (count > 1u) {
    off = static_cast<uint16_t>((off + 3u) & ~3u);
  }
  if (off + count > fence_cap) {
    throw std::runtime_error("DirectPlan '" + name_ +
                             "': SM2 fence monitor pool exhausted");
  }
  uint16_t mon = static_cast<uint16_t>(rt_.mon_pool_base() + off);
  next_mon_off_ = static_cast<uint16_t>(off + count);
  return mon;
}

uint16_t DirectPlan::alloc_special_monitor() {
  // Top 24 slots [size-32 .. size-9] (top 8 slots reserved for DirectRuntime completion monitors).
  constexpr uint16_t kSpecialReserve = 32;
  if (next_special_mon_off_ + 8u > kSpecialReserve) {
    throw std::runtime_error("DirectPlan '" + name_ +
                             "': SM2 special monitor pool exhausted");
  }
  uint16_t base = static_cast<uint16_t>(rt_.mon_pool_base() +
                                        rt_.mon_pool_size() - kSpecialReserve);
  return static_cast<uint16_t>(base + next_special_mon_off_++);
}

void DirectPlan::append_u32(std::vector<uint8_t>& buf, uint32_t v) {
  size_t pos = buf.size();
  buf.resize(pos + 4);
  std::memcpy(buf.data() + pos, &v, 4);
}

void DirectPlan::append_u64(std::vector<uint8_t>& buf, uint64_t v) {
  size_t pos = buf.size();
  buf.resize(pos + 8);
  std::memcpy(buf.data() + pos, &v, 8);
}

void DirectPlan::emit_fence(std::vector<uint8_t>& buf, uint8_t fence_id,
                            uint8_t count) {
  // PACKET_FENCE (op=0x8), id=fence_id (2 or 3), target_val=count, dec_val=count, msg_barrier=1.
  // Chunk if count > 15 since dec_val is 4 bits.
  uint8_t rem = count;
  while (rem > 0) {
    uint8_t c = std::min<uint8_t>(rem, 15u);
    uint32_t pkt[2] = {
        uint32_t(c) | (uint32_t(c) << 16) | (uint32_t(fence_id & 3u) << 30),
        (0x8u << 24) | (1u << 31),  // msg_barrier = 1!
    };
    size_t pos = buf.size();
    buf.resize(pos + 8u);
    std::memcpy(buf.data() + pos, pkt, 8u);
    rem -= c;
  }
}

void DirectPlan::emit_wreg32(std::vector<uint8_t>& buf, uint16_t reg,
                             uint32_t val, bool eb, bool swtc, bool mb) {
  uint32_t pkt[2] = {
      val,
      (uint32_t(reg) << 8) | (0x1u << 24) |
          (eb ? (1u << 29) : 0u) | (swtc ? (1u << 30) : 0u) |
          (mb ? (1u << 31) : 0u),
  };
  size_t pos = buf.size();
  buf.resize(pos + 8u);
  std::memcpy(buf.data() + pos, pkt, 8u);
}

void DirectPlan::emit_wreg_bulk(std::vector<uint8_t>& buf, uint16_t reg,
                                const uint32_t* words, size_t n_words,
                                bool eb, bool swtc, bool mb) {
  if (n_words == 0) return;
  size_t i = 0;
  // Gaudi2 PACKET_WREG_BULK requires 8-byte aligned reg_offset ((reg & 7) == 0).
  if ((reg & 7u) == 4u && n_words >= 3u) {
    emit_wreg32(buf, reg, words[0], eb, /*swtc=*/false, mb);
    i = 1;
    eb = false;
  }
  if (((reg + i * 4u) & 7u) == 0u && n_words - i >= 2u) {
    size_t pairs = (n_words - i) / 2u;
    bool tail = ((n_words - i) & 1u) != 0u;
    uint32_t hdr[2] = {
        static_cast<uint32_t>(pairs),
        (uint32_t(reg + i * 4u) << 8) | (0x2u << 24) |
            (eb ? (1u << 29) : 0u) |
            ((!tail && swtc) ? (1u << 30) : 0u) |
            (mb ? (1u << 31) : 0u),
    };
    size_t pay_bytes = pairs * 8u;
    size_t pos = buf.size();
    buf.resize(pos + 8u + pay_bytes);
    std::memcpy(buf.data() + pos, hdr, 8u);
    std::memcpy(buf.data() + pos + 8u, words + i, pay_bytes);
    i += pairs * 2u;
    eb = false;
  }
  for (; i < n_words; ++i) {
    bool last = (i + 1u == n_words);
    emit_wreg32(buf, static_cast<uint16_t>(reg + i * 4u), words[i],
                eb, last && swtc, mb);
    eb = false;
  }
}

void DirectPlan::emit_msg_long(std::vector<uint8_t>& buf, uint64_t addr,
                               uint32_t val, bool eb, bool swtc, bool mb) {
  uint32_t pkt[4] = {
      val,
      (0x3u << 24) | (eb ? (1u << 29) : 0u) |
          (swtc ? (1u << 30) : 0u) | (mb ? (1u << 31) : 0u),
      lo32(addr),
      hi32(addr),
  };
  size_t pos = buf.size();
  buf.resize(pos + 16u);
  std::memcpy(buf.data() + pos, pkt, 16u);
}

void DirectPlan::emit_lin_dma(std::vector<uint8_t>& buf, uint64_t src,
                              uint64_t dst, uint32_t bytes, bool is_memset,
                              bool wrcomp, bool eb, bool swtc, bool mb) {
  uint32_t pkt[6] = {
      bytes,
      (wrcomp ? 1u : 0u) | (is_memset ? (1u << 4) : 0u) |
          (0x9u << 24) | (eb ? (1u << 29) : 0u) |
          (swtc ? (1u << 30) : 0u) | (mb ? (1u << 31) : 0u),
      lo32(src),
      hi32(src),
      lo32(dst),
      hi32(dst),
  };
  size_t pos = buf.size();
  buf.resize(pos + 24u);
  std::memcpy(buf.data() + pos, pkt, 24u);
}

void DirectPlan::emit_nop(std::vector<uint8_t>& buf, bool eb, bool swtc,
                          bool mb) {
  uint32_t pkt[2] = {
      0u,
      (0xAu << 24) | (eb ? (1u << 29) : 0u) |
          (swtc ? (1u << 30) : 0u) | (mb ? (1u << 31) : 0u),
  };
  size_t pos = buf.size();
  buf.resize(pos + 8u);
  std::memcpy(buf.data() + pos, pkt, 8u);
}

std::pair<uint8_t, uint8_t> DirectPlan::arm_wait_monitors(
    const std::vector<SyncToken>& waits, ProducerGroup consumer_group,
    const uint64_t* fence2_addrs,
    const uint64_t* fence3_addrs,
    const uint32_t* active_engs, size_t n_active) {
  // Route waits to producer-dedicated hardware fences (FENCE2 vs FENCE3) so two
  // independent producer engine queues can NEVER alias each other's fence tokens!
  //   MME  consumer: EDMA/MME -> FENCE2, TPC -> FENCE3
  //   TPC  consumer: EDMA/TPC -> FENCE2, MME -> FENCE3
  //   EDMA consumer: MME      -> FENCE2, TPC/EDMA -> FENCE3
  auto pick_fence = [&](ProducerGroup prod) -> uint8_t {
    if (consumer_group == ProducerGroup::EDMA) {
      return (prod == ProducerGroup::MME) ? 2u : 3u;
    }
    if (consumer_group == ProducerGroup::MME) {
      return (prod == ProducerGroup::TPC) ? 3u : 2u;
    }
    return (prod == ProducerGroup::MME) ? 3u : 2u;
  };

  uint8_t n_f2 = 0;
  uint8_t n_f3 = 0;
  for (const auto& w : waits) {
    if (!w.valid()) continue;
    uint8_t fid = pick_fence(w.producer);
    const uint64_t* target_addrs = (fid == 2u) ? fence2_addrs : fence3_addrs;
    if (fid == 2u) {
      ++n_f2;
    } else {
      ++n_f3;
    }
    // Group active engines into chunks of up to 4 per SM2 monitor!
    for (size_t i = 0; i < n_active; i += 4u) {
      size_t n = std::min<size_t>(4u, n_active - i);
      uint16_t mon_id = alloc_monitors(static_cast<uint16_t>(n));
      MonitorSetup ms{};
      ms.mon_id = mon_id;
      ms.sob_id = w.sob_id;
      ms.target_val = w.count;
      ms.num_writes = static_cast<uint8_t>(n);
      for (size_t k = 0; k < n; ++k) {
        ms.writes[k] = {target_addrs[active_engs[i + k]], 1u};
      }
      monitors_.push_back(ms);
    }
  }
  return {n_f2, n_f3};
}

void DirectPlan::wire_waits_to_engines(
    const std::vector<SyncToken>& waits, ProducerGroup consumer_group,
    const uint64_t* fence2_addrs,
    const uint64_t* fence3_addrs,
    std::vector<std::vector<uint8_t>>& eng_qman,
    const uint32_t* active_engs, size_t n_active) {
  auto [n_f2, n_f3] = arm_wait_monitors(waits, consumer_group, fence2_addrs,
                                        fence3_addrs, active_engs, n_active);
  if (n_f2 > 0) {
    for (size_t i = 0; i < n_active; ++i) {
      emit_fence(eng_qman[active_engs[i]], 2u, n_f2);
    }
  }
  if (n_f3 > 0) {
    for (size_t i = 0; i < n_active; ++i) {
      emit_fence(eng_qman[active_engs[i]], 3u, n_f3);
    }
  }
}

// --- 5xEDMA ---

SyncToken DirectPlan::add_edma_uniform(uint64_t src_or_pat, uint64_t dst_addr,
                                       uint64_t bytes, bool is_memset,
                                       const std::vector<SyncToken>& waits,
                                       uint32_t num_engines) {
  if (finalized_) throw std::runtime_error("DirectPlan already finalized");
  if (bytes == 0) return {};
  num_engines = std::clamp(num_engines, 1u, kNumEdmaEngines);

  EdmaCopyItem items[kNumEdmaEngines];
  uint32_t active_engs[kNumEdmaEngines];
  size_t n_active = 0;
  if (bytes < 512u || num_engines == 1u) {
    items[0] = {src_or_pat, dst_addr, static_cast<uint32_t>(bytes), is_memset};
    active_engs[0] = 0u;
    n_active = 1u;
  } else {
    uint64_t chunk = align_up((bytes + num_engines - 1u) / num_engines, 128u);
    uint64_t off = 0;
    while (off < bytes && n_active < kNumEdmaEngines) {
      uint64_t sz = std::min(chunk, bytes - off);
      items[n_active] = {is_memset ? src_or_pat : (src_or_pat + off),
                         dst_addr + off, static_cast<uint32_t>(sz), is_memset};
      active_engs[n_active] = static_cast<uint32_t>(n_active);
      ++n_active;
      off += sz;
    }
  }

  static const uint64_t kEdmaF2[kNumEdmaEngines] = {
      gaudi2_edma_fence2_addr(0), gaudi2_edma_fence2_addr(1),
      gaudi2_edma_fence2_addr(2), gaudi2_edma_fence2_addr(3),
      gaudi2_edma_fence2_addr(4)};
  static const uint64_t kEdmaF3[kNumEdmaEngines] = {
      gaudi2_edma_fence3_addr(0), gaudi2_edma_fence3_addr(1),
      gaudi2_edma_fence3_addr(2), gaudi2_edma_fence3_addr(3),
      gaudi2_edma_fence3_addr(4)};

  if (!waits.empty()) {
    wire_waits_to_engines(waits, ProducerGroup::EDMA, kEdmaF2, kEdmaF3,
                          edma_qman_, active_engs, n_active);
  }

  uint16_t sob = alloc_sob();
  uint64_t sob_addr = kGaudi2Sm2Base + uint64_t(sob) * 4ull;
  for (size_t i = 0; i < n_active; ++i) {
    auto& q = edma_qman_[active_engs[i]];
    const auto& it = items[i];
    emit_lin_dma(q, it.src_addr, it.dst_addr, it.bytes, it.is_memset,
                 /*wrcomp=*/false, /*eb=*/false, /*swtc=*/false, /*mb=*/false);
    emit_msg_long(q, sob_addr, 0x80000001u, /*eb=*/true, /*swtc=*/false,
                  /*mb=*/true);
  }

  SyncToken tok{sob, static_cast<uint16_t>(n_active), ProducerGroup::EDMA};
  all_tokens_.push_back(tok);
  return tok;
}

SyncToken DirectPlan::add_edma_copy(uint64_t src_addr, uint64_t dst_addr,
                                    uint64_t bytes,
                                    const std::vector<SyncToken>& waits,
                                    uint32_t num_engines) {
  return add_edma_uniform(src_addr, dst_addr, bytes, /*is_memset=*/false, waits,
                          num_engines);
}

SyncToken DirectPlan::add_edma_memset(uint64_t dst_addr,
                                      uint64_t fill_pattern64, uint64_t bytes,
                                      const std::vector<SyncToken>& waits,
                                      uint32_t num_engines) {
  return add_edma_uniform(fill_pattern64, dst_addr, bytes, /*is_memset=*/true,
                          waits, num_engines);
}

SyncToken DirectPlan::add_edma_batch(const std::vector<EdmaCopyItem>& items,
                                     const std::vector<SyncToken>& waits) {
  if (finalized_) throw std::runtime_error("DirectPlan already finalized");
  if (items.empty()) return {};

  // Greedy largest-first byte-balanced assignment across all 5 EDMA engines (~895 GB/s!).
  std::vector<size_t> order;
  order.reserve(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    if (items[i].bytes > 0) order.push_back(i);
  }
  if (order.empty()) return {};
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return items[a].bytes > items[b].bytes; });

  std::array<std::vector<const EdmaCopyItem*>, kNumEdmaEngines> per_eng;
  std::array<uint64_t, kNumEdmaEngines> eng_bytes{0, 0, 0, 0, 0};
  for (size_t idx : order) {
    uint32_t best_e = 0;
    for (uint32_t e = 1; e < kNumEdmaEngines; ++e) {
      if (eng_bytes[e] < eng_bytes[best_e]) best_e = e;
    }
    per_eng[best_e].push_back(&items[idx]);
    eng_bytes[best_e] += items[idx].bytes;
  }
  uint32_t active_engs[kNumEdmaEngines];
  size_t n_active = 0;
  for (uint32_t e = 0; e < kNumEdmaEngines; ++e) {
    if (!per_eng[e].empty()) active_engs[n_active++] = e;
  }
  if (n_active == 0) return {};

  static const uint64_t kEdmaF2[kNumEdmaEngines] = {
      gaudi2_edma_fence2_addr(0), gaudi2_edma_fence2_addr(1),
      gaudi2_edma_fence2_addr(2), gaudi2_edma_fence2_addr(3),
      gaudi2_edma_fence2_addr(4)};
  static const uint64_t kEdmaF3[kNumEdmaEngines] = {
      gaudi2_edma_fence3_addr(0), gaudi2_edma_fence3_addr(1),
      gaudi2_edma_fence3_addr(2), gaudi2_edma_fence3_addr(3),
      gaudi2_edma_fence3_addr(4)};
  if (!waits.empty()) {
    wire_waits_to_engines(waits, ProducerGroup::EDMA, kEdmaF2, kEdmaF3,
                          edma_qman_, active_engs, n_active);
  }

  uint16_t sob = alloc_sob();
  uint64_t sob_addr = kGaudi2Sm2Base + uint64_t(sob) * 4ull;

  for (size_t i = 0; i < n_active; ++i) {
    uint32_t e = active_engs[i];
    auto& q = edma_qman_[e];
    for (const auto* it : per_eng[e]) {
      emit_lin_dma(q, it->src_addr, it->dst_addr, it->bytes, it->is_memset,
                   /*wrcomp=*/false, /*eb=*/false, /*swtc=*/false, /*mb=*/false);
    }
  //Engine barrier + message barrier ensures all LIN_DMA writes have landed
    // in SRAM/HBM before signaling SM2 SOB!
    emit_msg_long(q, sob_addr, 0x80000001u, /*eb=*/true, /*swtc=*/false,
                  /*mb=*/true);
  }

  SyncToken tok{sob, static_cast<uint16_t>(n_active), ProducerGroup::EDMA};
  all_tokens_.push_back(tok);
  return tok;
}

SyncToken DirectPlan::add_edma_per_engine(
    const std::array<std::vector<EdmaCopyItem>, kNumEdmaEngines>& per_eng,
    const std::vector<SyncToken>& waits) {
  if (finalized_) throw std::runtime_error("DirectPlan already finalized");

  uint32_t active_engs[kNumEdmaEngines];
  size_t n_active = 0;
  for (uint32_t e = 0; e < kNumEdmaEngines; ++e) {
    bool has_bytes = false;
    for (const auto& it : per_eng[e]) {
      if (it.bytes > 0) {
        has_bytes = true;
        break;
      }
    }
    if (has_bytes) active_engs[n_active++] = e;
  }
  if (n_active == 0) return {};

  static const uint64_t kEdmaF2[kNumEdmaEngines] = {
      gaudi2_edma_fence2_addr(0), gaudi2_edma_fence2_addr(1),
      gaudi2_edma_fence2_addr(2), gaudi2_edma_fence2_addr(3),
      gaudi2_edma_fence2_addr(4)};
  static const uint64_t kEdmaF3[kNumEdmaEngines] = {
      gaudi2_edma_fence3_addr(0), gaudi2_edma_fence3_addr(1),
      gaudi2_edma_fence3_addr(2), gaudi2_edma_fence3_addr(3),
      gaudi2_edma_fence3_addr(4)};
  if (!waits.empty()) {
    wire_waits_to_engines(waits, ProducerGroup::EDMA, kEdmaF2, kEdmaF3,
                          edma_qman_, active_engs, n_active);
  }

  uint16_t sob = alloc_sob();
  uint64_t sob_addr = kGaudi2Sm2Base + uint64_t(sob) * 4ull;
  for (size_t i = 0; i < n_active; ++i) {
    uint32_t e = active_engs[i];
    auto& q = edma_qman_[e];
    for (const auto& it : per_eng[e]) {
      if (it.bytes == 0) continue;
      emit_lin_dma(q, it.src_addr, it.dst_addr, it.bytes, it.is_memset,
                   /*wrcomp=*/false, /*eb=*/false, /*swtc=*/false, /*mb=*/false);
    }
    emit_msg_long(q, sob_addr, 0x80000001u, /*eb=*/true, /*swtc=*/false,
                  /*mb=*/true);
  }

  SyncToken tok{sob, static_cast<uint16_t>(n_active), ProducerGroup::EDMA};
  all_tokens_.push_back(tok);
  return tok;
}

// --- 2xMME ---

SyncToken DirectPlan::add_mme_gemm(const MmeShapeKey& shape, uint64_t a_addr,
                                   uint64_t b_addr, uint64_t c0_addr,
                                   uint64_t c1_addr,
                                   const std::vector<SyncToken>& waits) {
  return add_mme_gemm_batch({{shape, a_addr, b_addr, c0_addr, c1_addr}}, waits);
}

SyncToken DirectPlan::add_mme_gemm_batch(const std::vector<MmeGemmItem>& items,
                                         const std::vector<SyncToken>& waits) {
  if (items.empty()) return {};
  std::vector<MmeGemmProgItem> pitems;
  pitems.reserve(items.size());
  for (const auto& it : items) {
    const MmeGemmProgram& prog = rt_.mme_cache().get(it.shape);
    pitems.push_back({&prog, it.a_addr, it.b_addr, it.c0_addr, it.c1_addr});
  }
  return add_mme_gemm_batch_progs(pitems, waits);
}

SyncToken DirectPlan::add_mme_gemm_batch_progs(
    const std::vector<MmeGemmProgItem>& items,
    const std::vector<SyncToken>& waits) {
  if (finalized_) throw std::runtime_error("DirectPlan already finalized");
  if (items.empty()) return {};

  bool eng_used[2] = {false, false};
  for (const auto& it : items) {
    if (!it.prog) throw std::runtime_error("DirectPlan: null MmeGemmProgram");
    if (!it.prog->eng_acts[0].empty()) eng_used[0] = true;
    if (!it.prog->eng_acts[1].empty()) eng_used[1] = true;
  }
  static const uint64_t kMmeF2[2] = {gaudi2_mme_fence2_addr(0),
                                     gaudi2_mme_fence2_addr(1)};
  static const uint64_t kMmeF3[2] = {gaudi2_mme_fence3_addr(0),
                                     gaudi2_mme_fence3_addr(1)};
  static const uint32_t kMmeBoth[2] = {0u, 1u};
  static const uint32_t kMmeE0[1] = {0u};
  static const uint32_t kMmeE1[1] = {1u};
  const uint32_t* active_engs =
      (eng_used[0] && eng_used[1]) ? kMmeBoth : (eng_used[0] ? kMmeE0 : kMmeE1);
  const size_t n_active = (eng_used[0] && eng_used[1]) ? 2u : 1u;

  if (!waits.empty()) {
    wire_waits_to_engines(waits, ProducerGroup::MME, kMmeF2, kMmeF3, mme_qman_,
                          active_engs, n_active);
  }

  uint16_t sob = alloc_sob();
  uint32_t sob_lo32 = static_cast<uint32_t>(kGaudi2Sm2Base + uint64_t(sob) * 4ull);
  uint16_t total_sigs = 0;

  for (size_t idx = 0; idx < items.size(); ++idx) {
    const auto& it = items[idx];
    const auto& prog = *it.prog;
    for (size_t ei = 0; ei < n_active; ++ei) {
      const uint32_t e = active_engs[ei];
      auto& q = mme_qman_[e];
      for (const auto& act : prog.eng_acts[e]) {
        uint64_t a_ptr = it.a_addr + act.a_offset;
        uint64_t b_ptr = it.b_addr + act.b_offset;
        uint64_t c0_ptr = it.c0_addr + act.c0_offset;
        uint64_t c1_ptr = it.c1_addr ? (it.c1_addr + act.c1_offset) : 0ull;

        uint32_t base_words[8] = {
            lo32(c1_ptr), hi32(c1_ptr), lo32(c0_ptr), hi32(c0_ptr),
            lo32(a_ptr),  hi32(a_ptr),  lo32(b_ptr),  hi32(b_ptr),
        };
        constexpr uint32_t kMmeHeader0StoreEn0Bit = (1u << 22);
        const bool has_store0 = (act.regs[10] & kMmeHeader0StoreEn0Bit) != 0u;
        const uint32_t so_cfg =
            has_store0 ? (((act.regs[kMmeWordSyncObjCfg] & 0x40u) == 0)
                              ? 0x1bf7fu
                              : act.regs[kMmeWordSyncObjCfg])
                       : (act.regs[kMmeWordSyncObjCfg] & ~0x40u);
        const uint32_t sw1 = has_store0 ? sob_lo32 : act.regs[kMmeWordSyncObj0Addr];
        const uint32_t sw2 = has_store0 ? 0x80000001u : act.regs[kMmeWordSyncObj0Val];

        if (!mme_has_prev_[e]) {
          std::array<uint32_t, kMmeRegWords> full = act.regs;
          std::memcpy(full.data(), base_words, sizeof(base_words));
          full[kMmeWordSyncObjCfg] = so_cfg;
          full[kMmeWordSyncObj0Addr] = sw1;
          full[kMmeWordSyncObj0Val] = sw2;
          emit_wreg_bulk(q, kMmeDescBaseRegOffset, full.data(), kMmeRegWords);
          mme_has_prev_[e] = true;
          mme_prev_act_[e] = &act;
          mme_prev_so_[e] = {so_cfg, sw1, sw2};
          emit_wreg32(q, kMmeCmdRegOffset, act.commit_reg);
          if (has_store0) ++total_sigs;
          continue;
        }

        // O(1) pre-baked QMAN diff blob between (prev_act, cur_act) + 3-word sync check!
        emit_wreg_bulk(q, kMmeDescBaseRegOffset, base_words, 8u);
        if (mme_prev_act_[e] != &act) {
          const auto& diff = rt_.get_mme_diff_qman(mme_prev_act_[e], &act);
          if (!diff.empty()) {
            size_t pos = q.size();
            q.resize(pos + diff.size());
            std::memcpy(q.data() + pos, diff.data(), diff.size());
          }
          mme_prev_act_[e] = &act;
        }
        auto& pso = mme_prev_so_[e];
        if (so_cfg != pso[0]) {
          emit_wreg32(q, static_cast<uint16_t>(kMmeDescBaseRegOffset + kMmeWordSyncObjCfg * 4u),
                      so_cfg);
          pso[0] = so_cfg;
        }
        if (sw1 != pso[1]) {
          emit_wreg32(q, static_cast<uint16_t>(kMmeDescBaseRegOffset + kMmeWordSyncObj0Addr * 4u),
                      sw1);
          pso[1] = sw1;
        }
        if (sw2 != pso[2]) {
          emit_wreg32(q, static_cast<uint16_t>(kMmeDescBaseRegOffset + kMmeWordSyncObj0Val * 4u),
                      sw2);
          pso[2] = sw2;
        }
        emit_wreg32(q, kMmeCmdRegOffset, act.commit_reg);
        if (has_store0) ++total_sigs;
      }
    }
  }

  SyncToken tok{sob, total_sigs, ProducerGroup::MME};
  all_tokens_.push_back(tok);
  return tok;
}

// --- 24xTPC ---

SyncToken DirectPlan::add_tpc_grid(const TpcKernelLaunch& launch,
                                   const std::vector<SyncToken>& waits) {
  if (finalized_) throw std::runtime_error("DirectPlan already finalized");
  if (launch.kernel_addr == 0) {
    throw std::runtime_error("DirectPlan::add_tpc_grid: kernel_addr == 0");
  }
  if (launch.tensors.size() > gaudi2::Gaudi2TpcDesc::c_max_tensors_nr) {
    throw std::runtime_error("DirectPlan::add_tpc_grid: >16 tensors");
  }
  if (launch.srfs.size() > 32) {
    throw std::runtime_error("DirectPlan::add_tpc_grid: >32 SRFs");
  }

  uint32_t req_cores = std::clamp(launch.num_cores, 1u, kNumTpcEngines);
  std::array<std::array<uint32_t, 5>, kNumTpcEngines> bases{};
  std::array<std::array<uint32_t, 5>, kNumTpcEngines> sizes{};
  uint32_t n_active = 0;

  if (!launch.core_tid_base.empty()) {
    req_cores = std::min<uint32_t>(
        kNumTpcEngines, static_cast<uint32_t>(launch.core_tid_base.size()));
    n_active = req_cores;
    for (uint32_t c = 0; c < req_cores; ++c) {
      bases[c] = launch.core_tid_base[c];
      sizes[c] = launch.core_tid_size[c];
    }
  } else {
    uint8_t sd = std::min<uint8_t>(launch.split_dim, 4u);
    uint32_t total = std::max(1u, launch.grid_size[sd]);
    uint32_t used = std::min(req_cores, total);
    uint32_t base_chunk = total / used;
    uint32_t rem = total % used;
    uint32_t cur = 0;
    for (uint32_t c = 0; c < used; ++c) {
      uint32_t sz = base_chunk + (c < rem ? 1u : 0u);
      if (sz == 0) continue;
      bases[n_active] = {0, 0, 0, 0, 0};
      sizes[n_active] = launch.grid_size;
      bases[n_active][sd] = cur;
      sizes[n_active][sd] = sz;
      cur += sz;
      ++n_active;
    }
  }
  if (n_active == 0) return {};

  static const std::array<uint64_t, kNumTpcEngines> kTpcF2 = []() {
    std::array<uint64_t, kNumTpcEngines> v{};
    for (uint32_t c = 0; c < kNumTpcEngines; ++c) v[c] = gaudi2_tpc_fence2_addr(c);
    return v;
  }();
  static const std::array<uint64_t, kNumTpcEngines> kTpcF3 = []() {
    std::array<uint64_t, kNumTpcEngines> v{};
    for (uint32_t c = 0; c < kNumTpcEngines; ++c) v[c] = gaudi2_tpc_fence3_addr(c);
    return v;
  }();
  static const std::array<uint32_t, kNumTpcEngines> kTpcAll24 = []() {
    std::array<uint32_t, kNumTpcEngines> v{};
    for (uint32_t c = 0; c < kNumTpcEngines; ++c) v[c] = c;
    return v;
  }();

  uint32_t n_f2 = 0, n_f3 = 0;
  if (!waits.empty()) {
    auto [f2c, f3c] = arm_wait_monitors(waits, ProducerGroup::TPC, kTpcF2.data(),
                                        kTpcF3.data(), kTpcAll24.data(), n_active);
    n_f2 = f2c;
    n_f3 = f3c;
  }

  uint16_t sob = alloc_sob();
  uint32_t sob_lo32 = static_cast<uint32_t>(kGaudi2Sm2Base + uint64_t(sob) * 4ull);

  // Build common Gaudi2TpcDesc template (zero ONLY used tensor slots + so + non-tensor desc!).
  gaudi2::Gaudi2TpcDesc tmpl;
  if (!launch.tensors.empty()) {
    std::memset(tmpl.m_tensors, 0, launch.tensors.size() * sizeof(gaudi2::block_tpc_tensor));
  }
  std::memset(&tmpl.m_so, 0, sizeof(tmpl.m_so) + sizeof(tmpl.m_desc));

  for (size_t ti = 0; ti < launch.tensors.size(); ++ti) {
    const auto& ts = launch.tensors[ti];
    auto& bt = tmpl.m_tensors[ti];
    bt.base_addr_low.v = lo32(ts.addr);
    bt.base_addr_high.v = hi32(ts.addr);
    bt.padding_value.v = ts.padding_value;
    uint8_t nd = std::clamp<uint8_t>(ts.ndims, 1, 5);
    bt.tensor_config.data_type = static_cast<uint32_t>(ts.dtype);
    bt.tensor_config.valid_dim_mask = 0x1Fu;
    bt.tensor_config.last_dim = nd - 1u;
    bt.tensor_config.l0cd = ts.l0cd ? 1u : 0u;

    uint32_t auto_stride = 1;
    uint32_t sz[5], st[5];
    for (int d = 0; d < 5; ++d) {
      sz[d] = (d < nd) ? std::max(1u, ts.sizes[d]) : 1u;
      if (d == 0) {
        st[d] = 1u;
      } else if (ts.strides[d] != 0) {
        st[d] = ts.strides[d];
      } else {
        st[d] = auto_stride;
      }
      auto_stride *= sz[d];
    }
    bt.dim_0_size.v = sz[0];
    bt.dim_0_stride.v = st[0];
    bt.dim_1_size.v = sz[1];
    bt.dim_1_stride.v = st[1];
    bt.dim_2_size.v = sz[2];
    bt.dim_2_stride.v = st[2];
    bt.dim_3_size.v = sz[3];
    bt.dim_3_stride.v = st[3];
    bt.dim_4_size.v = sz[4];
    bt.dim_4_stride.v = st[4];
  }

  tmpl.m_so.message._raw = 0x80000001u;  // INC +1
  tmpl.m_so.addr._raw = sob_lo32;

  tmpl.m_desc.kernel_base_address_low.v = lo32(launch.kernel_addr);
  tmpl.m_desc.kernel_base_address_high.v = hi32(launch.kernel_addr);
  // Default Gaudi2 kernel_config = 0x01040482 (80 KiB VLM, 32 SRFs, aso_evict_l0=1, irf32=1).
  tmpl.m_desc.kernel_config._raw = launch.small_vlm ? 0x01040483u : 0x01040482u;
  for (size_t s = 0; s < launch.srfs.size(); ++s) {
    tmpl.m_desc.srf[s].v = launch.srfs[s];
  }

  // Exact register offsets in TPC QM space (verified against Gaudi2TpcDesc layout):
  constexpr uint16_t kTpcQmTensor0Off = 0xb5dcu;
  constexpr uint16_t kTpcQmSyncObjOff =
      kTpcQmTensor0Off + static_cast<uint16_t>(offsetof(gaudi2::Gaudi2TpcDesc, m_so));
  constexpr uint16_t kTpcQmDescOff =
      kTpcQmTensor0Off + static_cast<uint16_t>(offsetof(gaudi2::Gaudi2TpcDesc, m_desc));
  constexpr uint16_t kTpcQmTidOff =
      kTpcQmDescOff + static_cast<uint16_t>(offsetof(gaudi2::block_tpc_non_tensor_descriptor, tid_base_dim_0));
  constexpr uint16_t kTpcQmCfgOff =
      kTpcQmDescOff + static_cast<uint16_t>(offsetof(gaudi2::block_tpc_non_tensor_descriptor, kernel_config));
  constexpr uint16_t kTpcCmdOff = 0xbd94u;
  constexpr uint16_t kTpcExecOff = 0xbd98u;
  const size_t n_tensor_words = launch.tensors.size() * (sizeof(gaudi2::block_tpc_tensor) / 4u);

  if (n_active == kNumTpcEngines) {
    // FAST PATH: Append directly into flat tpc_qman_blob_ (ZERO heap allocs per launch!).
    // Broadcast shared fence + tensors + so + kernel_addr + config + SRFs via CPU_INDEX_ALL (0xFE),
    // then emit tiny 64-byte per-core (tid + cmd + exec)!
    uint32_t b_off = static_cast<uint32_t>(tpc_qman_blob_.size());
    if (n_f2 > 0) emit_fence(tpc_qman_blob_, 2u, n_f2);
    if (n_f3 > 0) emit_fence(tpc_qman_blob_, 3u, n_f3);
    if (n_tensor_words > 0) {
      emit_wreg_bulk(tpc_qman_blob_, kTpcQmTensor0Off,
                     reinterpret_cast<const uint32_t*>(tmpl.m_tensors),
                     n_tensor_words, /*eb=*/true, /*swtc=*/false, /*mb=*/true);
    }
    emit_wreg_bulk(tpc_qman_blob_, kTpcQmSyncObjOff,
                   reinterpret_cast<const uint32_t*>(&tmpl.m_so), 4u,
                   /*eb=*/(n_tensor_words == 0), /*swtc=*/false, /*mb=*/true);
    const size_t cfg_tail_words =
        (sizeof(gaudi2::block_tpc_non_tensor_descriptor) -
         offsetof(gaudi2::block_tpc_non_tensor_descriptor, kernel_config)) /
        4u;
    emit_wreg_bulk(tpc_qman_blob_, kTpcQmCfgOff,
                   reinterpret_cast<const uint32_t*>(&tmpl.m_desc.kernel_config),
                   cfg_tail_words, /*eb=*/false, /*swtc=*/false, /*mb=*/true);
    tpc_cmd_refs_.push_back({static_cast<uint8_t>(CPU_INDEX_ALL), b_off,
                             static_cast<uint32_t>(tpc_qman_blob_.size()) - b_off});

    for (uint32_t c = 0; c < kNumTpcEngines; ++c) {
      uint32_t tids[10] = {
          bases[c][0], sizes[c][0],
          bases[c][1], sizes[c][1],
          bases[c][2], sizes[c][2],
          bases[c][3], sizes[c][3],
          bases[c][4], sizes[c][4],
      };
      uint32_t c_off = static_cast<uint32_t>(tpc_qman_blob_.size());
      emit_wreg_bulk(tpc_qman_blob_, kTpcQmTidOff, tids, 10u,
                     /*eb=*/false, /*swtc=*/false, /*mb=*/true);
      emit_wreg32(tpc_qman_blob_, kTpcCmdOff, launch.tpc_cmd_flags,
                  /*eb=*/true, /*swtc=*/false, /*mb=*/true);
      emit_wreg32(tpc_qman_blob_, kTpcExecOff, 1u,
                  /*eb=*/false, /*swtc=*/false, /*mb=*/true);
      tpc_cmd_refs_.push_back({static_cast<uint8_t>(c), c_off,
                               static_cast<uint32_t>(tpc_qman_blob_.size()) - c_off});
    }
  } else {
    // Partial-core launch (e.g. 1-core prefix_plan): emit only for active cores.
    const size_t tail_words =
        (sizeof(gaudi2::block_sync_object) + sizeof(gaudi2::block_tpc_non_tensor_descriptor)) / 4u;
    for (uint32_t c = 0; c < n_active; ++c) {
      gaudi2::Gaudi2TpcDesc d = tmpl;
      d.m_desc.tid_base_dim_0.v = bases[c][0];
      d.m_desc.tid_size_dim_0.v = sizes[c][0];
      d.m_desc.tid_base_dim_1.v = bases[c][1];
      d.m_desc.tid_size_dim_1.v = sizes[c][1];
      d.m_desc.tid_base_dim_2.v = bases[c][2];
      d.m_desc.tid_size_dim_2.v = sizes[c][2];
      d.m_desc.tid_base_dim_3.v = bases[c][3];
      d.m_desc.tid_size_dim_3.v = sizes[c][3];
      d.m_desc.tid_base_dim_4.v = bases[c][4];
      d.m_desc.tid_size_dim_4.v = sizes[c][4];

      uint32_t c_off = static_cast<uint32_t>(tpc_qman_blob_.size());
      if (n_f2 > 0) emit_fence(tpc_qman_blob_, 2u, n_f2);
      if (n_f3 > 0) emit_fence(tpc_qman_blob_, 3u, n_f3);
      if (n_tensor_words > 0) {
        emit_wreg_bulk(tpc_qman_blob_, kTpcQmTensor0Off,
                       reinterpret_cast<const uint32_t*>(d.m_tensors),
                       n_tensor_words, /*eb=*/true, /*swtc=*/false, /*mb=*/true);
      }
      emit_wreg_bulk(tpc_qman_blob_, kTpcQmSyncObjOff,
                     reinterpret_cast<const uint32_t*>(&d.m_so), tail_words,
                     /*eb=*/(n_tensor_words == 0), /*swtc=*/false, /*mb=*/true);
      emit_wreg32(tpc_qman_blob_, kTpcCmdOff, launch.tpc_cmd_flags,
                  /*eb=*/true, /*swtc=*/false, /*mb=*/true);
      emit_wreg32(tpc_qman_blob_, kTpcExecOff, 1u,
                  /*eb=*/false, /*swtc=*/false, /*mb=*/true);
      tpc_cmd_refs_.push_back({static_cast<uint8_t>(c), c_off,
                               static_cast<uint32_t>(tpc_qman_blob_.size()) - c_off});
    }
  }

  SyncToken tok{sob, static_cast<uint16_t>(n_active),
                ProducerGroup::TPC};
  all_tokens_.push_back(tok);
  return tok;
}

// --- Finalize: pack Dynamic/Static ECBs + QMAN streams into HBM ---

DirectPlan::BuiltPlanImage DirectPlan::build_image_locked() {
  BuiltPlanImage out{};

  // Determine terminal tokens (default: all emitted tokens).
  std::vector<SyncToken> terms = terminals_.empty() ? all_tokens_ : terminals_;
  if (terms.empty()) {
    throw std::runtime_error("DirectPlan '" + name_ + "': empty plan");
  }

  // If 1 terminal token, use it directly as done_sob_; if multiple, fan them
  // into one aggregated done_sob_ via monitors!
  if (terms.size() == 1) {
    done_sob_ = terms[0].sob_id;
    done_count_ = terms[0].count;
  } else {
    done_sob_ = alloc_sob();
    done_count_ = static_cast<uint16_t>(terms.size());
    uint64_t done_addr = kGaudi2Sm2Base + uint64_t(done_sob_) * 4ull;
    for (const auto& t : terms) {
      uint16_t mon_id = alloc_special_monitor();
      MonitorSetup ms{};
      ms.mon_id = mon_id;
      ms.sob_id = t.sob_id;
      ms.target_val = t.count;
      ms.num_writes = 1;
      ms.writes[0] = {done_addr, 0x80000001u};
      special_monitors_.push_back(ms);
    }
  }

  auto group_non_empty = [](const std::vector<std::vector<uint8_t>>& v) {
    for (const auto& b : v) {
      if (!b.empty()) return true;
    }
    return false;
  };

  const bool mme_act = group_non_empty(mme_qman_);
  const bool tpc_act = !tpc_cmd_refs_.empty();
  const bool edma_act = group_non_empty(edma_qman_);
  active_eng_mask_ = (mme_act ? 1u : 0u) | (tpc_act ? 2u : 0u) | (edma_act ? 4u : 0u);

  auto& hbm_img = out.hbm_img;
  hbm_img.reserve(mme_qman_[0].size() + mme_qman_[1].size() +
                  tpc_qman_blob_.size() + 32768u);
  auto pad_img = [&](size_t align) {
    size_t sz = align_up(hbm_img.size(), align);
    hbm_img.resize(sz, 0);
  };

  // Reserve shared 8-byte PACKET_NOP(eb=1, swtc=1, mb=1) at offset 0 of the plan's HBM blob.
  const size_t shared_nop_rel_off = 0;
  emit_nop(hbm_img, /*eb=*/true, /*swtc=*/true, /*mb=*/true);
  pad_img(256);

  // Split a QMAN static buffer strictly on complete packet boundaries (each chunk <= 8000 B).
  auto qman_pkt_size = [](const uint8_t* p, size_t rem) -> size_t {
    if (rem < 8u) return rem;
    uint32_t w0 = 0, w1 = 0;
    std::memcpy(&w0, p, 4);
    std::memcpy(&w1, p + 4, 4);
    uint32_t op = (w1 >> 24) & 0x1Fu;
    switch (op) {
      case 0x1u: return 8u;                                 // PACKET_WREG_32
      case 0x2u: return 8u + size_t(w0 & 0xFFFFu) * 8u;     // PACKET_WREG_BULK
      case 0x3u: return 16u;                                // PACKET_MSG_LONG
      case 0x8u: return 8u;                                 // PACKET_FENCE
      case 0x9u: return 24u;                                // PACKET_LIN_DMA
      case 0xAu: return 8u;                                 // PACKET_NOP
      default:   return 8u;
    }
  };

  struct StaticChunkEntry {
    uint8_t cpu_index;
    size_t rel_off;
    size_t chunk_bytes;
  };
  std::array<std::vector<StaticChunkEntry>, 3> group_chunks;

  auto place_buffer = [&](uint8_t cpu_idx, const std::vector<uint8_t>& buf,
                          std::vector<StaticChunkEntry>& dst_entries) {
    pad_img(8);
    size_t base_off = hbm_img.size();
    hbm_img.insert(hbm_img.end(), buf.begin(), buf.end());
    if (buf.size() <= 8000u) {
      dst_entries.push_back({cpu_idx, base_off, buf.size()});
      return;
    }
    size_t pos = 0;
    while (pos < buf.size()) {
      size_t chunk_start = pos;
      size_t chunk_len = 0;
      while (pos < buf.size()) {
        size_t psz = qman_pkt_size(buf.data() + pos, buf.size() - pos);
        if (psz == 0 || pos + psz > buf.size()) {
          throw std::runtime_error("DirectPlan: corrupt QMAN packet stream");
        }
        if (chunk_len > 0 && chunk_len + psz > 8000u) break;
        chunk_len += psz;
        pos += psz;
      }
      dst_entries.push_back({cpu_idx, base_off + chunk_start, chunk_len});
    }
  };

  // Slot 0 (MME) & Slot 2 (EDMA): per-engine streams + terminal PACKET_NOP(swtc=1).
  auto place_per_eng = [&](int slot, std::vector<std::vector<uint8_t>>& qv) {
    for (size_t e = 0; e < qv.size(); ++e) {
      if (qv[e].empty()) {
        group_chunks[slot].push_back(
            {static_cast<uint8_t>(e), shared_nop_rel_off, 8u});
      } else {
        emit_nop(qv[e], /*eb=*/true, /*swtc=*/true, /*mb=*/true);
        place_buffer(static_cast<uint8_t>(e), qv[e], group_chunks[slot]);
      }
    }
  };
  if (mme_act) place_per_eng(0, mme_qman_);
  if (edma_act) place_per_eng(2, edma_qman_);

  // Slot 1 (TPC): single bulk copy of flat tpc_qman_blob_ + ordered broadcast/per-core slices + 1 shared terminal NOP!
  if (tpc_act) {
    pad_img(8);
    size_t blob_base = hbm_img.size();
    hbm_img.insert(hbm_img.end(), tpc_qman_blob_.begin(), tpc_qman_blob_.end());
    group_chunks[1].reserve(tpc_cmd_refs_.size() + 1u);
    for (const auto& ref : tpc_cmd_refs_) {
      if (ref.len == 0) continue;
      if (ref.len <= 8000u) {
        group_chunks[1].push_back({ref.cpu_index, blob_base + ref.off, ref.len});
      } else {
        const uint8_t* ptr = tpc_qman_blob_.data() + ref.off;
        size_t pos = 0;
        while (pos < ref.len) {
          size_t chunk_start = pos;
          size_t chunk_len = 0;
          while (pos < ref.len) {
            size_t psz = qman_pkt_size(ptr + pos, ref.len - pos);
            if (psz == 0 || pos + psz > ref.len) {
              throw std::runtime_error("DirectPlan: corrupt TPC QMAN packet");
            }
            if (chunk_len > 0 && chunk_len + psz > 8000u) break;
            chunk_len += psz;
            pos += psz;
          }
          group_chunks[1].push_back(
              {ref.cpu_index, blob_base + ref.off + chunk_start, chunk_len});
        }
      }
    }
    group_chunks[1].push_back(
        {static_cast<uint8_t>(CPU_INDEX_ALL), shared_nop_rel_off, 8u});
  }
  pad_img(256);

  const uint8_t eng_groups[3] = {
      SCAL_MME_COMPUTE_GROUP, SCAL_TPC_COMPUTE_GROUP, SCAL_EDMA_COMPUTE_GROUP};
  const bool eng_active[3] = {mme_act, tpc_act, edma_act};

  for (int slot = 0; slot < 3; ++slot) {
    out.rel_ecbs[slot].active = eng_active[slot];
    out.rel_ecbs[slot].engine_group = eng_groups[slot];
    if (!eng_active[slot]) continue;

    pad_img(256);
    out.rel_ecbs[slot].dyn_rel_off = hbm_img.size();

    std::vector<uint8_t> dyn_ecb(256, 0);
    eng_arc_cmd_list_size_t d_ls{};
    d_ls.cmd_type = ECB_CMD_LIST_SIZE;
    d_ls.yield = 0;
    d_ls.topology_start = 1;
    d_ls.list_size = 256;
    std::memcpy(dyn_ecb.data(), &d_ls, 4);

    eng_arc_cmd_nop_t d_nop{};
    d_nop.cmd_type = ECB_CMD_NOP;
    d_nop.yield = 1;
    d_nop.switch_cq = 1;
    d_nop.padding = 62;
    std::memcpy(dyn_ecb.data() + 4, &d_nop, 4);
    hbm_img.insert(hbm_img.end(), dyn_ecb.begin(), dyn_ecb.end());

    out.rel_ecbs[slot].static_rel_off = hbm_img.size();
    std::vector<uint8_t> st_ecb;
    st_ecb.resize(4, 0);

    auto pad_st_chunk = [&](size_t need_bytes) {
      size_t rem = 256u - (st_ecb.size() % 256u);
      if (need_bytes > rem) {
        eng_arc_cmd_nop_t nop{};
        nop.cmd_type = ECB_CMD_NOP;
        nop.yield = 0;
        nop.switch_cq = 0;
        nop.padding = static_cast<uint32_t>((rem / 4u) - 1u);
        size_t pos = st_ecb.size();
        st_ecb.resize(pos + rem, 0);
        std::memcpy(st_ecb.data() + pos, &nop, 4);
      }
    };

    for (const auto& entry : group_chunks[slot]) {
      pad_st_chunk(sizeof(eng_arc_cmd_static_desc_v2_t));
      eng_arc_cmd_static_desc_v2_t cmd{};
      cmd.cmd_type = ECB_CMD_STATIC_DESC_V2;
      cmd.yield = 0;
      cmd.cpu_index = entry.cpu_index;
      cmd.size = static_cast<uint32_t>(entry.chunk_bytes);
      cmd.addr_index = 0;
      cmd.addr_offset = 0;
      size_t pos = st_ecb.size();
      st_ecb.resize(pos + sizeof(cmd), 0);
      std::memcpy(st_ecb.data() + pos, &cmd, sizeof(cmd));
      out.fixups.emplace_back(out.rel_ecbs[slot].static_rel_off + pos + 4u,
                              entry.rel_off);
    }

    pad_st_chunk(4);
    size_t rem_end = 256u - (st_ecb.size() % 256u);
    eng_arc_cmd_nop_t end_nop{};
    end_nop.cmd_type = ECB_CMD_NOP;
    end_nop.yield = 1;
    end_nop.switch_cq = 0;
    end_nop.padding = static_cast<uint32_t>((rem_end / 4u) - 1u);
    size_t pos = st_ecb.size();
    st_ecb.resize(pos + rem_end, 0);
    std::memcpy(st_ecb.data() + pos, &end_nop, 4);

    eng_arc_cmd_list_size_t s_ls{};
    s_ls.cmd_type = ECB_CMD_LIST_SIZE;
    s_ls.yield = 0;
    s_ls.topology_start = 1;
    s_ls.list_size = static_cast<uint32_t>(st_ecb.size());
    std::memcpy(st_ecb.data(), &s_ls, 4);

    out.rel_ecbs[slot].static_size = st_ecb.size();
    hbm_img.insert(hbm_img.end(), st_ecb.begin(), st_ecb.end());
  }

  pad_img(256);
  return out;
}

void DirectPlan::commit_image_locked(const BuiltPlanImage& built,
                                     const DirectHbmBlock& blk,
                                     std::vector<uint8_t>& img_mut) {
  hbm_block_ = blk;
  for (const auto& [img_off, rel_qman_off] : built.fixups) {
    uint32_t abs_off =
        static_cast<uint32_t>(hbm_block_.offset_from_base + rel_qman_off);
    std::memcpy(img_mut.data() + img_off, &abs_off, 4);
  }
  for (int slot = 0; slot < 3; ++slot) {
    const auto& r = built.rel_ecbs[slot];
    auto& gl = groups_[slot];
    gl.active = r.active;
    gl.engine_group = r.engine_group;
    if (!r.active) continue;
    gl.dyn_core_addr =
        hbm_block_.core_addr + static_cast<uint32_t>(r.dyn_rel_off);
    gl.static_off_chunks =
        static_cast<uint32_t>((r.static_rel_off - r.dyn_rel_off) / 256u);
    gl.static_eng_stride_chunks = 0;
    gl.single_static_chunk = (r.static_size == 256u);
  }
  finalized_ = true;
}

void DirectPlan::finalize(bool transient) {
  finalize_mode(transient ? AllocMode::TRANSIENT : AllocMode::PERSISTENT);
}

void DirectPlan::finalize_mode(AllocMode mode) {
  if (finalized_) return;

  // Estimate worst-case image size; if <= stage_size_ (16 MiB), build DIRECTLY into
  // rt_.stage_info_.host_address with ZERO hbm_img/ECB heap allocations and ZERO double memcpy!
  size_t raw_qman = 256u + mme_qman_[0].size() + mme_qman_[1].size() + tpc_qman_blob_.size();
  for (const auto& q : edma_qman_) raw_qman += q.size();
  size_t est_bytes = raw_qman + tpc_cmd_refs_.size() * 24u + (raw_qman / 2000u) * 24u + 16384u;

  if (est_bytes <= rt_.stage_size_) {
    std::lock_guard<std::mutex> lk(rt_.mu_);

    const auto& terms = terminals_.empty() ? all_tokens_ : terminals_;
    if (terms.empty()) {
      throw std::runtime_error("DirectPlan '" + name_ + "': empty plan");
    }
    if (terms.size() == 1) {
      done_sob_ = terms[0].sob_id;
      done_count_ = terms[0].count;
    } else {
      done_sob_ = alloc_sob();
      done_count_ = static_cast<uint16_t>(terms.size());
      uint64_t done_addr = kGaudi2Sm2Base + uint64_t(done_sob_) * 4ull;
      for (const auto& t : terms) {
        uint16_t mon_id = alloc_special_monitor();
        MonitorSetup ms{};
        ms.mon_id = mon_id;
        ms.sob_id = t.sob_id;
        ms.target_val = t.count;
        ms.num_writes = 1;
        ms.writes[0] = {done_addr, 0x80000001u};
        special_monitors_.push_back(ms);
      }
    }

    auto group_non_empty = [](const std::vector<std::vector<uint8_t>>& v) {
      for (const auto& b : v) {
        if (!b.empty()) return true;
      }
      return false;
    };
    const bool mme_act = group_non_empty(mme_qman_);
    const bool tpc_act = !tpc_cmd_refs_.empty();
    const bool edma_act = group_non_empty(edma_qman_);
    active_eng_mask_ = (mme_act ? 1u : 0u) | (tpc_act ? 2u : 0u) | (edma_act ? 4u : 0u);

    auto* stage = static_cast<uint8_t*>(rt_.stage_info_.host_address);
    size_t img_sz = 0;
    auto pad_stage = [&](size_t align) {
      size_t nxt = align_up(img_sz, align);
      if (nxt > img_sz) {
        std::memset(stage + img_sz, 0, nxt - img_sz);
        img_sz = nxt;
      }
    };
    auto append_stage = [&](const void* src, size_t n) {
      std::memcpy(stage + img_sz, src, n);
      img_sz += n;
    };

    const size_t shared_nop_rel_off = 0;
    {
      uint32_t nop_pkt[2] = {0u, (0xAu << 24) | (1u << 29) | (1u << 30) | (1u << 31)};
      append_stage(nop_pkt, 8u);
      pad_stage(256u);
    }

    auto qman_pkt_size = [](const uint8_t* p, size_t rem) -> size_t {
      if (rem < 8u) return rem;
      uint32_t w0 = 0, w1 = 0;
      std::memcpy(&w0, p, 4);
      std::memcpy(&w1, p + 4, 4);
      uint32_t op = (w1 >> 24) & 0x1Fu;
      switch (op) {
        case 0x1u: return 8u;
        case 0x2u: return 8u + size_t(w0 & 0xFFFFu) * 8u;
        case 0x3u: return 16u;
        case 0x8u: return 8u;
        case 0x9u: return 24u;
        case 0xAu: return 8u;
        default:   return 8u;
      }
    };

    for (int s = 0; s < 3; ++s) fin_chunks_[s].clear();
    fin_fixups_.clear();

    auto place_buf = [&](uint8_t cpu_idx, const std::vector<uint8_t>& buf,
                         std::vector<StaticChunkEntry>& dst) {
      pad_stage(8u);
      size_t base_off = img_sz;
      append_stage(buf.data(), buf.size());
      if (buf.size() <= 8000u) {
        dst.push_back({cpu_idx, base_off, buf.size()});
        return;
      }
      const uint8_t* bp = buf.data();
      const size_t bsz = buf.size();
      size_t pos = 0;
      while (pos < bsz) {
        size_t chunk_start = pos;
        size_t chunk_len = 0;
        while (pos < bsz) {
          size_t psz = qman_pkt_size(bp + pos, bsz - pos);
          if (psz == 0 || pos + psz > bsz) {
            throw std::runtime_error("DirectPlan: corrupt QMAN packet stream");
          }
          if (chunk_len > 0 && chunk_len + psz > 8000u) break;
          chunk_len += psz;
          pos += psz;
        }
        dst.push_back({cpu_idx, base_off + chunk_start, chunk_len});
      }
    };

    auto place_per_eng = [&](int slot, std::vector<std::vector<uint8_t>>& qv) {
      for (size_t e = 0; e < qv.size(); ++e) {
        if (qv[e].empty()) {
          fin_chunks_[slot].push_back({static_cast<uint8_t>(e), shared_nop_rel_off, 8u});
        } else {
          emit_nop(qv[e], /*eb=*/true, /*swtc=*/true, /*mb=*/true);
          place_buf(static_cast<uint8_t>(e), qv[e], fin_chunks_[slot]);
        }
      }
    };
    if (mme_act) place_per_eng(0, mme_qman_);
    if (edma_act) place_per_eng(2, edma_qman_);

    if (tpc_act) {
      pad_stage(8u);
      size_t blob_base = img_sz;
      append_stage(tpc_qman_blob_.data(), tpc_qman_blob_.size());
      for (const auto& ref : tpc_cmd_refs_) {
        if (ref.len == 0) continue;
        if (ref.len <= 8000u) {
          fin_chunks_[1].push_back({ref.cpu_index, blob_base + ref.off, ref.len});
        } else {
          const uint8_t* ptr = tpc_qman_blob_.data() + ref.off;
          size_t pos = 0;
          while (pos < ref.len) {
            size_t chunk_start = pos;
            size_t chunk_len = 0;
            while (pos < ref.len) {
              size_t psz = qman_pkt_size(ptr + pos, ref.len - pos);
              if (psz == 0 || pos + psz > ref.len) {
                throw std::runtime_error("DirectPlan: corrupt TPC QMAN packet");
              }
              if (chunk_len > 0 && chunk_len + psz > 8000u) break;
              chunk_len += psz;
              pos += psz;
            }
            fin_chunks_[1].push_back(
                {ref.cpu_index, blob_base + ref.off + chunk_start, chunk_len});
          }
        }
      }
      fin_chunks_[1].push_back({static_cast<uint8_t>(CPU_INDEX_ALL), shared_nop_rel_off, 8u});
    }
    pad_stage(256u);

    const uint8_t eng_groups[3] = {
        SCAL_MME_COMPUTE_GROUP, SCAL_TPC_COMPUTE_GROUP, SCAL_EDMA_COMPUTE_GROUP};
    const bool eng_active[3] = {mme_act, tpc_act, edma_act};
    std::array<BuiltPlanImage::GroupRel, 3> rel_ecbs{};

    for (int slot = 0; slot < 3; ++slot) {
      rel_ecbs[slot].active = eng_active[slot];
      rel_ecbs[slot].engine_group = eng_groups[slot];
      if (!eng_active[slot]) continue;

      pad_stage(256u);
      rel_ecbs[slot].dyn_rel_off = img_sz;
      std::memset(stage + img_sz, 0, 256u);
      eng_arc_cmd_list_size_t d_ls{};
      d_ls.cmd_type = ECB_CMD_LIST_SIZE;
      d_ls.yield = 0;
      d_ls.topology_start = 1;
      d_ls.list_size = 256;
      std::memcpy(stage + img_sz, &d_ls, 4);
      eng_arc_cmd_nop_t d_nop{};
      d_nop.cmd_type = ECB_CMD_NOP;
      d_nop.yield = 1;
      d_nop.switch_cq = 1;
      d_nop.padding = 62;
      std::memcpy(stage + img_sz + 4, &d_nop, 4);
      img_sz += 256u;

      rel_ecbs[slot].static_rel_off = img_sz;
      fin_st_ecb_.clear();
      fin_st_ecb_.resize(4, 0);

      auto pad_st_chunk = [&](size_t need_bytes) {
        size_t rem = 256u - (fin_st_ecb_.size() % 256u);
        if (need_bytes > rem) {
          eng_arc_cmd_nop_t nop{};
          nop.cmd_type = ECB_CMD_NOP;
          nop.yield = 0;
          nop.switch_cq = 0;
          nop.padding = static_cast<uint32_t>((rem / 4u) - 1u);
          size_t pos = fin_st_ecb_.size();
          fin_st_ecb_.resize(pos + rem, 0);
          std::memcpy(fin_st_ecb_.data() + pos, &nop, 4);
        }
      };

      for (const auto& entry : fin_chunks_[slot]) {
        pad_st_chunk(sizeof(eng_arc_cmd_static_desc_v2_t));
        eng_arc_cmd_static_desc_v2_t cmd{};
        cmd.cmd_type = ECB_CMD_STATIC_DESC_V2;
        cmd.yield = 0;
        cmd.cpu_index = entry.cpu_index;
        cmd.size = static_cast<uint32_t>(entry.chunk_bytes);
        cmd.addr_index = 0;
        cmd.addr_offset = 0;
        size_t pos = fin_st_ecb_.size();
        fin_st_ecb_.resize(pos + sizeof(cmd), 0);
        std::memcpy(fin_st_ecb_.data() + pos, &cmd, sizeof(cmd));
        fin_fixups_.emplace_back(rel_ecbs[slot].static_rel_off + pos + 4u, entry.rel_off);
      }

      pad_st_chunk(4);
      size_t rem_end = 256u - (fin_st_ecb_.size() % 256u);
      eng_arc_cmd_nop_t end_nop{};
      end_nop.cmd_type = ECB_CMD_NOP;
      end_nop.yield = 1;
      end_nop.switch_cq = 0;
      end_nop.padding = static_cast<uint32_t>((rem_end / 4u) - 1u);
      size_t pos = fin_st_ecb_.size();
      fin_st_ecb_.resize(pos + rem_end, 0);
      std::memcpy(fin_st_ecb_.data() + pos, &end_nop, 4);

      eng_arc_cmd_list_size_t s_ls{};
      s_ls.cmd_type = ECB_CMD_LIST_SIZE;
      s_ls.yield = 0;
      s_ls.topology_start = 1;
      s_ls.list_size = static_cast<uint32_t>(fin_st_ecb_.size());
      std::memcpy(fin_st_ecb_.data(), &s_ls, 4);

      rel_ecbs[slot].static_size = fin_st_ecb_.size();
      append_stage(fin_st_ecb_.data(), fin_st_ecb_.size());
    }
    pad_stage(256u);

    hbm_block_ = rt_.alloc_hbm_unlocked(static_cast<uint8_t>(mode), img_sz, 256u);
    for (const auto& [img_off, rel_qman_off] : fin_fixups_) {
      uint32_t abs_off = static_cast<uint32_t>(hbm_block_.offset_from_base + rel_qman_off);
      std::memcpy(stage + img_off, &abs_off, 4);
    }
    for (int slot = 0; slot < 3; ++slot) {
      const auto& r = rel_ecbs[slot];
      auto& gl = groups_[slot];
      gl.active = r.active;
      gl.engine_group = r.engine_group;
      if (!r.active) continue;
      gl.dyn_core_addr = hbm_block_.core_addr + static_cast<uint32_t>(r.dyn_rel_off);
      gl.static_off_chunks = static_cast<uint32_t>((r.static_rel_off - r.dyn_rel_off) / 256u);
      gl.static_eng_stride_chunks = 0;
      gl.single_static_chunk = (r.static_size == 256u);
    }
    finalized_ = true;
    staged_bytes_ = img_sz;
    rt_.pdma_h2d_from_stage_unlocked(hbm_block_.dev_addr, img_sz);
    return;
  }

  BuiltPlanImage built = build_image_locked();
  DirectHbmBlock blk =
      (mode == AllocMode::TRANSIENT)
          ? rt_.alloc_hbm_scratch(built.hbm_img.size(), 256)
          : (mode == AllocMode::CACHE)
                ? rt_.alloc_hbm_cache(built.hbm_img.size(), 256)
                : rt_.alloc_hbm(built.hbm_img.size(), 256);
  commit_image_locked(built, blk, built.hbm_img);
  rt_.h2d_sync(hbm_block_.dev_addr, built.hbm_img.data(), built.hbm_img.size());
}

void DirectPlan::finalize_to_stage(AllocMode mode) {
  if (finalized_) return;
  size_t est_bytes = 256u + tpc_qman_blob_.size() + 32768u;
  for (const auto& q : mme_qman_) est_bytes += q.size() + 64u;
  for (const auto& q : edma_qman_) est_bytes += q.size() + 64u;
  if (est_bytes > rt_.stage_size_) {
    finalize_mode(mode);
    staged_bytes_ = 0;
    return;
  }
  std::lock_guard<std::mutex> lk(rt_.mu_);

  const auto& terms = terminals_.empty() ? all_tokens_ : terminals_;
  if (terms.empty()) {
    throw std::runtime_error("DirectPlan '" + name_ + "': empty plan");
  }
  if (terms.size() == 1) {
    done_sob_ = terms[0].sob_id;
    done_count_ = terms[0].count;
  } else {
    done_sob_ = alloc_sob();
    done_count_ = static_cast<uint16_t>(terms.size());
    uint64_t done_addr = kGaudi2Sm2Base + uint64_t(done_sob_) * 4ull;
    for (const auto& t : terms) {
      uint16_t mon_id = alloc_special_monitor();
      MonitorSetup ms{};
      ms.mon_id = mon_id;
      ms.sob_id = t.sob_id;
      ms.target_val = t.count;
      ms.num_writes = 1;
      ms.writes[0] = {done_addr, 0x80000001u};
      special_monitors_.push_back(ms);
    }
  }

  auto group_non_empty = [](const std::vector<std::vector<uint8_t>>& v) {
    for (const auto& b : v) {
      if (!b.empty()) return true;
    }
    return false;
  };
  const bool mme_act = group_non_empty(mme_qman_);
  const bool tpc_act = !tpc_cmd_refs_.empty();
  const bool edma_act = group_non_empty(edma_qman_);
  active_eng_mask_ = (mme_act ? 1u : 0u) | (tpc_act ? 2u : 0u) | (edma_act ? 4u : 0u);

  auto* stage = static_cast<uint8_t*>(rt_.stage_info_.host_address);
  size_t img_sz = 0;
  auto pad_stage = [&](size_t align) {
    size_t nxt = align_up(img_sz, align);
    if (nxt > img_sz) {
      std::memset(stage + img_sz, 0, nxt - img_sz);
      img_sz = nxt;
    }
  };
  auto append_stage = [&](const void* src, size_t n) {
    std::memcpy(stage + img_sz, src, n);
    img_sz += n;
  };

  const size_t shared_nop_rel_off = 0;
  {
    uint32_t nop_pkt[2] = {0u, (0xAu << 24) | (1u << 29) | (1u << 30) | (1u << 31)};
    append_stage(nop_pkt, 8u);
    pad_stage(256u);
  }

  auto qman_pkt_size = [](const uint8_t* p, size_t rem) -> size_t {
    if (rem < 8u) return rem;
    uint32_t w0 = 0, w1 = 0;
    std::memcpy(&w0, p, 4);
    std::memcpy(&w1, p + 4, 4);
    uint32_t op = (w1 >> 24) & 0x1Fu;
    switch (op) {
      case 0x1u: return 8u;
      case 0x2u: return 8u + size_t(w0 & 0xFFFFu) * 8u;
      case 0x3u: return 16u;
      case 0x8u: return 8u;
      case 0x9u: return 24u;
      case 0xAu: return 8u;
      default:   return 8u;
    }
  };

  for (int s = 0; s < 3; ++s) fin_chunks_[s].clear();
  fin_fixups_.clear();

  auto place_buf = [&](uint8_t cpu_idx, const std::vector<uint8_t>& buf,
                       std::vector<StaticChunkEntry>& dst) {
    pad_stage(8u);
    size_t base_off = img_sz;
    append_stage(buf.data(), buf.size());
    if (buf.size() <= 8000u) {
      dst.push_back({cpu_idx, base_off, buf.size()});
      return;
    }
    const uint8_t* bp = buf.data();
    const size_t bsz = buf.size();
    size_t pos = 0;
    while (pos < bsz) {
      size_t chunk_start = pos;
      size_t chunk_len = 0;
      while (pos < bsz) {
        size_t psz = qman_pkt_size(bp + pos, bsz - pos);
        if (psz == 0 || pos + psz > bsz) {
          throw std::runtime_error("DirectPlan: corrupt QMAN packet stream");
        }
        if (chunk_len > 0 && chunk_len + psz > 8000u) break;
        chunk_len += psz;
        pos += psz;
      }
      dst.push_back({cpu_idx, base_off + chunk_start, chunk_len});
    }
  };

  auto place_per_eng = [&](int slot, std::vector<std::vector<uint8_t>>& qv) {
    for (size_t e = 0; e < qv.size(); ++e) {
      if (qv[e].empty()) {
        fin_chunks_[slot].push_back({static_cast<uint8_t>(e), shared_nop_rel_off, 8u});
      } else {
        emit_nop(qv[e], /*eb=*/true, /*swtc=*/true, /*mb=*/true);
        place_buf(static_cast<uint8_t>(e), qv[e], fin_chunks_[slot]);
      }
    }
  };
  if (mme_act) place_per_eng(0, mme_qman_);
  if (edma_act) place_per_eng(2, edma_qman_);

  if (tpc_act) {
    pad_stage(8u);
    size_t blob_base = img_sz;
    append_stage(tpc_qman_blob_.data(), tpc_qman_blob_.size());
    for (const auto& ref : tpc_cmd_refs_) {
      if (ref.len == 0) continue;
      if (ref.len <= 8000u) {
        fin_chunks_[1].push_back({ref.cpu_index, blob_base + ref.off, ref.len});
      } else {
        const uint8_t* ptr = tpc_qman_blob_.data() + ref.off;
        size_t pos = 0;
        while (pos < ref.len) {
          size_t chunk_start = pos;
          size_t chunk_len = 0;
          while (pos < ref.len) {
            size_t psz = qman_pkt_size(ptr + pos, ref.len - pos);
            if (psz == 0 || pos + psz > ref.len) {
              throw std::runtime_error("DirectPlan: corrupt TPC QMAN packet");
            }
            if (chunk_len > 0 && chunk_len + psz > 8000u) break;
            chunk_len += psz;
            pos += psz;
          }
          fin_chunks_[1].push_back(
              {ref.cpu_index, blob_base + ref.off + chunk_start, chunk_len});
        }
      }
    }
    fin_chunks_[1].push_back({static_cast<uint8_t>(CPU_INDEX_ALL), shared_nop_rel_off, 8u});
  }
  pad_stage(256u);

  const uint8_t eng_groups[3] = {
      SCAL_MME_COMPUTE_GROUP, SCAL_TPC_COMPUTE_GROUP, SCAL_EDMA_COMPUTE_GROUP};
  const bool eng_active[3] = {mme_act, tpc_act, edma_act};
  std::array<BuiltPlanImage::GroupRel, 3> rel_ecbs{};

  for (int slot = 0; slot < 3; ++slot) {
    rel_ecbs[slot].active = eng_active[slot];
    rel_ecbs[slot].engine_group = eng_groups[slot];
    if (!eng_active[slot]) continue;

    pad_stage(256u);
    rel_ecbs[slot].dyn_rel_off = img_sz;
    std::memset(stage + img_sz, 0, 256u);
    eng_arc_cmd_list_size_t d_ls{};
    d_ls.cmd_type = ECB_CMD_LIST_SIZE;
    d_ls.yield = 0;
    d_ls.topology_start = 1;
    d_ls.list_size = 256;
    std::memcpy(stage + img_sz, &d_ls, 4);
    eng_arc_cmd_nop_t d_nop{};
    d_nop.cmd_type = ECB_CMD_NOP;
    d_nop.yield = 1;
    d_nop.switch_cq = 1;
    d_nop.padding = 62;
    std::memcpy(stage + img_sz + 4, &d_nop, 4);
    img_sz += 256u;

    rel_ecbs[slot].static_rel_off = img_sz;
    fin_st_ecb_.clear();
    fin_st_ecb_.resize(4, 0);

    auto pad_st_chunk = [&](size_t need_bytes) {
      size_t rem = 256u - (fin_st_ecb_.size() % 256u);
      if (need_bytes > rem) {
        eng_arc_cmd_nop_t nop{};
        nop.cmd_type = ECB_CMD_NOP;
        nop.yield = 0;
        nop.switch_cq = 0;
        nop.padding = static_cast<uint32_t>((rem / 4u) - 1u);
        size_t pos = fin_st_ecb_.size();
        fin_st_ecb_.resize(pos + rem, 0);
        std::memcpy(fin_st_ecb_.data() + pos, &nop, 4);
      }
    };

    for (const auto& entry : fin_chunks_[slot]) {
      pad_st_chunk(sizeof(eng_arc_cmd_static_desc_v2_t));
      eng_arc_cmd_static_desc_v2_t cmd{};
      cmd.cmd_type = ECB_CMD_STATIC_DESC_V2;
      cmd.yield = 0;
      cmd.cpu_index = entry.cpu_index;
      cmd.size = static_cast<uint32_t>(entry.chunk_bytes);
      cmd.addr_index = 0;
      cmd.addr_offset = 0;
      size_t pos = fin_st_ecb_.size();
      fin_st_ecb_.resize(pos + sizeof(cmd), 0);
      std::memcpy(fin_st_ecb_.data() + pos, &cmd, sizeof(cmd));
      fin_fixups_.emplace_back(rel_ecbs[slot].static_rel_off + pos + 4u, entry.rel_off);
    }

    pad_st_chunk(4);
    size_t rem_end = 256u - (fin_st_ecb_.size() % 256u);
    eng_arc_cmd_nop_t end_nop{};
    end_nop.cmd_type = ECB_CMD_NOP;
    end_nop.yield = 1;
    end_nop.switch_cq = 0;
    end_nop.padding = static_cast<uint32_t>((rem_end / 4u) - 1u);
    size_t pos = fin_st_ecb_.size();
    fin_st_ecb_.resize(pos + rem_end, 0);
    std::memcpy(fin_st_ecb_.data() + pos, &end_nop, 4);

    eng_arc_cmd_list_size_t s_ls{};
    s_ls.cmd_type = ECB_CMD_LIST_SIZE;
    s_ls.yield = 0;
    s_ls.topology_start = 1;
    s_ls.list_size = static_cast<uint32_t>(fin_st_ecb_.size());
    std::memcpy(fin_st_ecb_.data(), &s_ls, 4);

    rel_ecbs[slot].static_size = fin_st_ecb_.size();
    append_stage(fin_st_ecb_.data(), fin_st_ecb_.size());
  }
  pad_stage(256u);

  hbm_block_ = rt_.alloc_hbm_unlocked(static_cast<uint8_t>(mode), img_sz, 256u);
  for (const auto& [img_off, rel_qman_off] : fin_fixups_) {
    uint32_t abs_off = static_cast<uint32_t>(hbm_block_.offset_from_base + rel_qman_off);
    std::memcpy(stage + img_off, &abs_off, 4);
  }
  for (int slot = 0; slot < 3; ++slot) {
    const auto& r = rel_ecbs[slot];
    auto& gl = groups_[slot];
    gl.active = r.active;
    gl.engine_group = r.engine_group;
    if (!r.active) continue;
    gl.dyn_core_addr = hbm_block_.core_addr + static_cast<uint32_t>(r.dyn_rel_off);
    gl.static_off_chunks = static_cast<uint32_t>((r.static_rel_off - r.dyn_rel_off) / 256u);
    gl.static_eng_stride_chunks = 0;
    gl.single_static_chunk = (r.static_size == 256u);
  }
  staged_bytes_ = img_sz;
  finalized_ = true;
}

void DirectPlan::upload_staged() {
  if (staged_bytes_ == 0) return;
  std::lock_guard<std::mutex> lk(rt_.mu_);
  rt_.pdma_h2d_from_stage_unlocked(hbm_block_.dev_addr, staged_bytes_);
  staged_bytes_ = 0;
}

void DirectPlan::finalize_batch(DirectRuntime& rt,
                                const std::vector<DirectPlan*>& plans,
                                bool transient) {
  finalize_batch_mode(rt, plans, transient ? AllocMode::TRANSIENT : AllocMode::PERSISTENT);
}

void DirectPlan::finalize_batch_mode(DirectRuntime& rt,
                                     const std::vector<DirectPlan*>& plans,
                                     AllocMode mode) {
  std::vector<DirectPlan*> pending;
  pending.reserve(plans.size());
  for (auto* p : plans) {
    if (p && !p->finalized_) pending.push_back(p);
  }
  if (pending.empty()) return;

  std::vector<BuiltPlanImage> imgs;
  imgs.reserve(pending.size());
  size_t total_bytes = 0;
  for (auto* p : pending) {
    imgs.push_back(p->build_image_locked());
    total_bytes += imgs.back().hbm_img.size();  // Each already 256B aligned!
  }

  DirectHbmBlock big_blk =
      (mode == AllocMode::TRANSIENT)
          ? rt.alloc_hbm_scratch(total_bytes, 256)
          : (mode == AllocMode::CACHE)
                ? rt.alloc_hbm_cache(total_bytes, 256)
                : rt.alloc_hbm(total_bytes, 256);
  std::vector<uint8_t> combined;
  combined.reserve(total_bytes);
  size_t cur = 0;
  for (size_t i = 0; i < pending.size(); ++i) {
    size_t sz = imgs[i].hbm_img.size();
    DirectHbmBlock sub{};
    sub.dev_addr = big_blk.dev_addr + cur;
    sub.core_addr = big_blk.core_addr + static_cast<uint32_t>(cur);
    sub.offset_from_base = big_blk.offset_from_base + cur;
    sub.size = sz;
    pending[i]->commit_image_locked(imgs[i], sub, imgs[i].hbm_img);
    combined.insert(combined.end(), imgs[i].hbm_img.begin(),
                    imgs[i].hbm_img.end());
    cur += sz;
  }
  if (const char* dbg = std::getenv("VLLM_DIRECT_DEBUG_CHAIN"); dbg && dbg[0] == '2') {
    std::fprintf(stderr,
                 "[finalize_batch] n=%zu total_bytes=%zu big_off=%llu big_core=0x%x arena_size=%llu arena_core=0x%x\n",
                 pending.size(), total_bytes, (unsigned long long)big_blk.offset_from_base,
                 big_blk.core_addr, (unsigned long long)rt.hbm_arena_size_,
                 rt.hbm_arena_info_.core_address);
    std::fflush(stderr);
  }
  // ONE single PDMA H2D transfer for ALL waves combined!
  rt.h2d_sync(big_blk.dev_addr, combined.data(), combined.size());
}

DirectRuntime::PdmaAsyncCopy DirectPlan::finalize_batch_to_slot(
    const std::vector<DirectPlan*>& plans,
    const DirectHbmBlock& dst_hbm,
    void* host_stage, uint64_t host_stage_dev, size_t max_bytes) {
  std::vector<DirectPlan*> pending;
  pending.reserve(plans.size());
  size_t est_total = 0;
  for (auto* p : plans) {
    if (p && !p->finalized_) {
      pending.push_back(p);
      size_t raw_q = 512u + p->tpc_qman_blob_.size();
      for (const auto& q : p->mme_qman_) raw_q += q.size() + 16u;
      for (const auto& q : p->edma_qman_) raw_q += q.size() + 16u;
      est_total += raw_q + p->tpc_cmd_refs_.size() * 16u + (raw_q / 2000u) * 16u + 8192u;
    }
  }
  if (pending.empty()) return {0ull, 0ull, 0u};

  const size_t cap = std::min<size_t>(static_cast<size_t>(dst_hbm.size), max_bytes);
  if (est_total > cap) {
    throw std::runtime_error("DirectPlan::finalize_batch_to_slot: QMAN blob est overflow (" +
                             std::to_string(est_total) + " B > " + std::to_string(cap) + " B)");
  }

  auto qman_pkt_size = [](const uint8_t* ptr, size_t rem) -> size_t {
    if (rem < 8u) return rem;
    uint32_t w0 = 0, w1 = 0;
    std::memcpy(&w0, ptr, 4);
    std::memcpy(&w1, ptr + 4, 4);
    uint32_t op = (w1 >> 24) & 0x1Fu;
    switch (op) {
      case 0x1u: return 8u;
      case 0x2u: return 8u + size_t(w0 & 0xFFFFu) * 8u;
      case 0x3u: return 16u;
      case 0x8u: return 8u;
      case 0x9u: return 24u;
      case 0xAu: return 8u;
      default:   return 8u;
    }
  };
  auto group_non_empty = [](const std::vector<std::vector<uint8_t>>& v) {
    for (const auto& b : v) {
      if (!b.empty()) return true;
    }
    return false;
  };

  auto* dst_base = static_cast<uint8_t*>(host_stage);
  size_t total_cur = 0;

  for (DirectPlan* p : pending) {
    const auto& terms = p->terminals_.empty() ? p->all_tokens_ : p->terminals_;
    if (terms.empty()) {
      throw std::runtime_error("DirectPlan '" + p->name_ + "': empty plan");
    }
    if (terms.size() == 1) {
      p->done_sob_ = terms[0].sob_id;
      p->done_count_ = terms[0].count;
    } else {
      p->done_sob_ = p->alloc_sob();
      p->done_count_ = static_cast<uint16_t>(terms.size());
      uint64_t done_addr = kGaudi2Sm2Base + uint64_t(p->done_sob_) * 4ull;
      for (const auto& t : terms) {
        uint16_t mon_id = p->alloc_special_monitor();
        MonitorSetup ms{};
        ms.mon_id = mon_id;
        ms.sob_id = t.sob_id;
        ms.target_val = t.count;
        ms.num_writes = 1;
        ms.writes[0] = {done_addr, 0x80000001u};
        p->special_monitors_.push_back(ms);
      }
    }

    const bool mme_act = group_non_empty(p->mme_qman_);
    const bool tpc_act = !p->tpc_cmd_refs_.empty();
    const bool edma_act = group_non_empty(p->edma_qman_);
    p->active_eng_mask_ = (mme_act ? 1u : 0u) | (tpc_act ? 2u : 0u) | (edma_act ? 4u : 0u);

    uint8_t* stage = dst_base + total_cur;
    const size_t plan_cap = cap - total_cur;
    size_t img_sz = 0;
    auto pad_stage = [&](size_t align) {
      size_t nxt = align_up(img_sz, align);
      if (nxt > plan_cap) {
        throw std::runtime_error("DirectPlan::finalize_batch_to_slot: QMAN blob overflow");
      }
      if (nxt > img_sz) {
        std::memset(stage + img_sz, 0, nxt - img_sz);
        img_sz = nxt;
      }
    };
    auto append_stage = [&](const void* src, size_t n) {
      if (img_sz + n > plan_cap) {
        throw std::runtime_error("DirectPlan::finalize_batch_to_slot: QMAN blob overflow");
      }
      std::memcpy(stage + img_sz, src, n);
      img_sz += n;
    };

    const size_t shared_nop_rel_off = 0;
    {
      uint32_t nop_pkt[2] = {0u, (0xAu << 24) | (1u << 29) | (1u << 30) | (1u << 31)};
      append_stage(nop_pkt, 8u);
      pad_stage(256u);
    }

    for (int s = 0; s < 3; ++s) p->fin_chunks_[s].clear();
    const uint64_t plan_base_off = dst_hbm.offset_from_base + total_cur;

    auto place_buf = [&](uint8_t cpu_idx, const std::vector<uint8_t>& buf,
                         std::vector<StaticChunkEntry>& dst) {
      pad_stage(8u);
      size_t base_off = img_sz;
      append_stage(buf.data(), buf.size());
      if (buf.size() <= 8000u) {
        dst.push_back({cpu_idx, base_off, buf.size()});
        return;
      }
      const uint8_t* bp = buf.data();
      const size_t bsz = buf.size();
      size_t pos = 0;
      while (pos < bsz) {
        size_t chunk_start = pos;
        size_t chunk_len = 0;
        while (pos < bsz) {
          size_t psz = qman_pkt_size(bp + pos, bsz - pos);
          if (psz == 0 || pos + psz > bsz) {
            throw std::runtime_error("DirectPlan: corrupt QMAN packet stream");
          }
          if (chunk_len > 0 && chunk_len + psz > 8000u) break;
          chunk_len += psz;
          pos += psz;
        }
        dst.push_back({cpu_idx, base_off + chunk_start, chunk_len});
      }
    };

    auto place_per_eng = [&](int slot, std::vector<std::vector<uint8_t>>& qv) {
      for (size_t e = 0; e < qv.size(); ++e) {
        if (qv[e].empty()) {
          p->fin_chunks_[slot].push_back({static_cast<uint8_t>(e), shared_nop_rel_off, 8u});
        } else {
          emit_nop(qv[e], /*eb=*/true, /*swtc=*/true, /*mb=*/true);
          place_buf(static_cast<uint8_t>(e), qv[e], p->fin_chunks_[slot]);
        }
      }
    };
    if (mme_act) place_per_eng(0, p->mme_qman_);
    if (edma_act) place_per_eng(2, p->edma_qman_);

    if (tpc_act) {
      pad_stage(8u);
      size_t blob_base = img_sz;
      append_stage(p->tpc_qman_blob_.data(), p->tpc_qman_blob_.size());
      for (const auto& ref : p->tpc_cmd_refs_) {
        if (ref.len == 0) continue;
        if (ref.len <= 8000u) {
          p->fin_chunks_[1].push_back({ref.cpu_index, blob_base + ref.off, ref.len});
        } else {
          const uint8_t* ptr = p->tpc_qman_blob_.data() + ref.off;
          size_t pos = 0;
          while (pos < ref.len) {
            size_t chunk_start = pos;
            size_t chunk_len = 0;
            while (pos < ref.len) {
              size_t psz = qman_pkt_size(ptr + pos, ref.len - pos);
              if (psz == 0 || pos + psz > ref.len) {
                throw std::runtime_error("DirectPlan: corrupt TPC QMAN packet");
              }
              if (chunk_len > 0 && chunk_len + psz > 8000u) break;
              chunk_len += psz;
              pos += psz;
            }
            p->fin_chunks_[1].push_back(
                {ref.cpu_index, blob_base + ref.off + chunk_start, chunk_len});
          }
        }
      }
      p->fin_chunks_[1].push_back({static_cast<uint8_t>(CPU_INDEX_ALL), shared_nop_rel_off, 8u});
    }
    pad_stage(256u);

    const uint8_t eng_groups[3] = {
        SCAL_MME_COMPUTE_GROUP, SCAL_TPC_COMPUTE_GROUP, SCAL_EDMA_COMPUTE_GROUP};
    const bool eng_active[3] = {mme_act, tpc_act, edma_act};
    std::array<BuiltPlanImage::GroupRel, 3> rel_ecbs{};

    for (int slot = 0; slot < 3; ++slot) {
      rel_ecbs[slot].active = eng_active[slot];
      rel_ecbs[slot].engine_group = eng_groups[slot];
      if (!eng_active[slot]) continue;

      pad_stage(256u);
      if (img_sz + 256u > plan_cap) {
        throw std::runtime_error("DirectPlan::finalize_batch_to_slot: ECB overflow");
      }
      rel_ecbs[slot].dyn_rel_off = img_sz;
      std::memset(stage + img_sz, 0, 256u);
      eng_arc_cmd_list_size_t d_ls{};
      d_ls.cmd_type = ECB_CMD_LIST_SIZE;
      d_ls.yield = 0;
      d_ls.topology_start = 1;
      d_ls.list_size = 256;
      std::memcpy(stage + img_sz, &d_ls, 4);
      eng_arc_cmd_nop_t d_nop{};
      d_nop.cmd_type = ECB_CMD_NOP;
      d_nop.yield = 1;
      d_nop.switch_cq = 1;
      d_nop.padding = 62;
      std::memcpy(stage + img_sz + 4, &d_nop, 4);
      img_sz += 256u;

      rel_ecbs[slot].static_rel_off = img_sz;
      p->fin_st_ecb_.clear();
      p->fin_st_ecb_.resize(4, 0);

      auto pad_st_chunk = [&](size_t need_bytes) {
        size_t rem = 256u - (p->fin_st_ecb_.size() % 256u);
        if (need_bytes > rem) {
          eng_arc_cmd_nop_t nop{};
          nop.cmd_type = ECB_CMD_NOP;
          nop.yield = 0;
          nop.switch_cq = 0;
          nop.padding = static_cast<uint32_t>((rem / 4u) - 1u);
          size_t pos = p->fin_st_ecb_.size();
          p->fin_st_ecb_.resize(pos + rem, 0);
          std::memcpy(p->fin_st_ecb_.data() + pos, &nop, 4);
        }
      };

      for (const auto& entry : p->fin_chunks_[slot]) {
        pad_st_chunk(sizeof(eng_arc_cmd_static_desc_v2_t));
        eng_arc_cmd_static_desc_v2_t cmd{};
        cmd.cmd_type = ECB_CMD_STATIC_DESC_V2;
        cmd.yield = 0;
        cmd.cpu_index = entry.cpu_index;
        cmd.size = static_cast<uint32_t>(entry.chunk_bytes);
        cmd.addr_index = 0;
        cmd.addr_offset = static_cast<uint32_t>(plan_base_off + entry.rel_off);
        size_t pos = p->fin_st_ecb_.size();
        p->fin_st_ecb_.resize(pos + sizeof(cmd), 0);
        std::memcpy(p->fin_st_ecb_.data() + pos, &cmd, sizeof(cmd));
      }

      pad_st_chunk(4);
      size_t rem_end = 256u - (p->fin_st_ecb_.size() % 256u);
      eng_arc_cmd_nop_t end_nop{};
      end_nop.cmd_type = ECB_CMD_NOP;
      end_nop.yield = 1;
      end_nop.switch_cq = 0;
      end_nop.padding = static_cast<uint32_t>((rem_end / 4u) - 1u);
      size_t pos = p->fin_st_ecb_.size();
      p->fin_st_ecb_.resize(pos + rem_end, 0);
      std::memcpy(p->fin_st_ecb_.data() + pos, &end_nop, 4);

      eng_arc_cmd_list_size_t s_ls{};
      s_ls.cmd_type = ECB_CMD_LIST_SIZE;
      s_ls.yield = 0;
      s_ls.topology_start = 1;
      s_ls.list_size = static_cast<uint32_t>(p->fin_st_ecb_.size());
      std::memcpy(p->fin_st_ecb_.data(), &s_ls, 4);

      rel_ecbs[slot].static_size = p->fin_st_ecb_.size();
      append_stage(p->fin_st_ecb_.data(), p->fin_st_ecb_.size());
    }
    pad_stage(256u);

    DirectHbmBlock sub{};
    sub.dev_addr = dst_hbm.dev_addr + total_cur;
    sub.core_addr = dst_hbm.core_addr + static_cast<uint32_t>(total_cur);
    sub.offset_from_base = plan_base_off;
    sub.size = img_sz;
    p->hbm_block_ = sub;

    for (int slot = 0; slot < 3; ++slot) {
      const auto& r = rel_ecbs[slot];
      auto& gl = p->groups_[slot];
      gl.active = r.active;
      gl.engine_group = r.engine_group;
      if (!r.active) continue;
      gl.dyn_core_addr = sub.core_addr + static_cast<uint32_t>(r.dyn_rel_off);
      gl.static_off_chunks = static_cast<uint32_t>((r.static_rel_off - r.dyn_rel_off) / 256u);
      gl.static_eng_stride_chunks = 0;
      gl.single_static_chunk = (r.static_size == 256u);
    }
    p->staged_bytes_ = 0;
    p->finalized_ = true;
    total_cur += img_sz;
  }
  return {host_stage_dev, dst_hbm.dev_addr, static_cast<uint32_t>(total_cur)};
}

void DirectChainSink::finalize_and_push_transient_batch(
    std::vector<std::unique_ptr<DirectPlan>>& batch) {
  if (!rt || batch.empty()) return;
  std::vector<DirectPlan*> mut_ptrs;
  mut_ptrs.reserve(batch.size());
  size_t est_total = 0;
  for (auto& up : batch) {
    if (!up) continue;
    mut_ptrs.push_back(up.get());
    size_t raw_q = 512u + up->tpc_qman_blob_.size();
    for (const auto& q : up->mme_qman_) raw_q += q.size() + 16u;
    for (const auto& q : up->edma_qman_) raw_q += q.size() + 16u;
    est_total += raw_q + up->tpc_cmd_refs_.size() * 16u + (raw_q / 2000u) * 16u + 8192u;
  }
  if (mut_ptrs.empty()) return;
  const size_t need_aligned = (est_total + 255u) & ~size_t(255u);

  constexpr size_t kChainStageBaseOff = 4096u + 262144u + 4ull * 1024ull * 1024ull;
  DirectHostBlock host_blk = rt->acquire_moe_host_stage();
  const size_t stage_total_cap =
      (host_blk.size > kChainStageBaseOff)
          ? static_cast<size_t>(host_blk.size - kChainStageBaseOff)
          : 0u;

  if (need_aligned <= stage_total_cap) {
    if (host_stage_cur + need_aligned > stage_total_cap ||
        rt->hbm_scratch_free() < need_aligned + 65536ull) {
      flush_and_wait();
    }
    if (host_stage_cur + need_aligned <= stage_total_cap &&
        rt->hbm_scratch_free() >= need_aligned) {
      const uint64_t mark = rt->save_hbm_scratch();
      DirectHbmBlock dst_hbm = rt->alloc_hbm_scratch(need_aligned, 256);
      try {
        auto h2d = DirectPlan::finalize_batch_to_slot(
            mut_ptrs, dst_hbm,
            static_cast<uint8_t*>(host_blk.host_ptr) + kChainStageBaseOff + host_stage_cur,
            host_blk.dev_addr + kChainStageBaseOff + host_stage_cur,
            stage_total_cap - host_stage_cur);
        const size_t act_aligned = (size_t(h2d.bytes) + 255u) & ~size_t(255u);
        rt->restore_hbm_scratch(mark + act_aligned);
        host_stage_cur += act_aligned;
        if (h2d.bytes > 0) pre_h2d.push_back(h2d);
        for (auto& up : batch) {
          if (up) push_transient(std::move(up));
        }
        return;
      } catch (const std::runtime_error&) {
        rt->restore_hbm_scratch(mark);
      }
    }
  }

  ensure_transient_headroom(need_aligned + 65536ull);
  DirectPlan::finalize_batch(*rt, mut_ptrs, /*transient=*/true);
  for (auto& up : batch) {
    if (up) push_transient(std::move(up));
  }
}

}  // namespace vllm_direct
