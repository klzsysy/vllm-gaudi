// SPDX-License-Identifier: Apache-2.0
// Gaudi2 Direct 5xEDMA + 3-Stage Pipelined SCAL PDMA + Async Background D2H Prefix Transfer Engine.

#include "direct_prefix_xfer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/mman.h>

namespace vllm_direct {

namespace {

constexpr uint64_t k4KiB = 4ull * 1024ull;
constexpr uint64_t k2MiB = 2ull * 1024ull * 1024ull;

inline uint64_t align_up_64(uint64_t x, uint64_t a) {
  return (x + a - 1ull) & ~(a - 1ull);
}

inline uint64_t align_down_64(uint64_t x, uint64_t a) {
  return x & ~(a - 1ull);
}

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

using HlthunkHostMemoryMapFn = uint64_t (*)(int, void*, uint64_t, uint64_t);
using HlthunkMemoryUnmapFn = int (*)(int, uint64_t);

void* get_hlthunk_handle() {
  static void* handle = dlopen("libhlthunk.so", RTLD_LAZY | RTLD_LOCAL);
  return handle;
}

HlthunkHostMemoryMapFn resolve_hlthunk_map_fn() {
  static HlthunkHostMemoryMapFn fn = []() -> HlthunkHostMemoryMapFn {
    auto p = reinterpret_cast<HlthunkHostMemoryMapFn>(
        dlsym(RTLD_DEFAULT, "hlthunk_host_memory_map"));
    if (!p) {
      if (void* h = get_hlthunk_handle()) {
        p = reinterpret_cast<HlthunkHostMemoryMapFn>(
            dlsym(h, "hlthunk_host_memory_map"));
      }
    }
    return p;
  }();
  return fn;
}

HlthunkMemoryUnmapFn resolve_hlthunk_unmap_fn() {
  static HlthunkMemoryUnmapFn fn = []() -> HlthunkMemoryUnmapFn {
    auto p = reinterpret_cast<HlthunkMemoryUnmapFn>(
        dlsym(RTLD_DEFAULT, "hlthunk_memory_unmap"));
    if (!p) {
      if (void* h = get_hlthunk_handle()) {
        p = reinterpret_cast<HlthunkMemoryUnmapFn>(
            dlsym(h, "hlthunk_memory_unmap"));
      }
    }
    return p;
  }();
  return fn;
}

bool parse_pmmu_env() {
  const char* env = std::getenv("VLLM_QWEN4_PREFIX_L2_PMMU");
  if (!env || env[0] == '\0') return true;
  if ((env[0] == '0' && env[1] == '\0') ||
      std::strcmp(env, "false") == 0 || std::strcmp(env, "FALSE") == 0 ||
      std::strcmp(env, "False") == 0 || std::strcmp(env, "off") == 0 ||
      std::strcmp(env, "OFF") == 0 || std::strcmp(env, "no") == 0 ||
      std::strcmp(env, "NO") == 0) {
    return false;
  }
  return true;
}

bool parse_l2_thp_env() {
  const char* env = std::getenv("VLLM_QWEN4_PREFIX_L2_THP");
  if (!env || env[0] == '\0') return false;
  if ((env[0] == '1' && env[1] == '\0') ||
      std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0 ||
      std::strcmp(env, "True") == 0 || std::strcmp(env, "on") == 0 ||
      std::strcmp(env, "ON") == 0 || std::strcmp(env, "yes") == 0 ||
      std::strcmp(env, "YES") == 0) {
    return true;
  }
  return false;
}

void push_pdma_coalesced(std::vector<DirectRuntime::PdmaAsyncCopy>& vec,
                         uint64_t& last_mapping_id,
                         uint64_t mapping_id,
                         uint64_t src,
                         uint64_t dst,
                         uint32_t bytes) {
  if (bytes == 0) return;
  if (!vec.empty() && mapping_id == last_mapping_id) {
    auto& prev = vec.back();
    const uint64_t combined = uint64_t(prev.bytes) + uint64_t(bytes);
    if (src == prev.src_dev + prev.bytes &&
        dst == prev.dst_dev + prev.bytes &&
        combined <= 0x7FFFFFFFull) {
      prev.bytes = static_cast<uint32_t>(combined);
      return;
    }
  }
  vec.push_back({src, dst, bytes});
  last_mapping_id = mapping_id;
}

DirectHostBlock slice_host_block(const DirectHostBlock& base,
                                 uint64_t offset,
                                 uint64_t size) {
  return {static_cast<uint8_t*>(base.host_ptr) + offset,
          base.dev_addr + offset,
          size};
}

}  // namespace

DirectPrefixTransfer::DirectPrefixTransfer(
    DirectRuntime& rt,
    uint64_t hbm_stage_addr,
    uint64_t hbm_stage_bytes,
    std::vector<PrefixTensorDesc> kv_tensors,
    uint32_t l2_max_kv_slots,
    uint32_t l2_max_ckpt_slots,
    uint64_t ckpt_total_bytes)
    : rt_(rt),
      hbm_stage_addr_(hbm_stage_addr),
      hbm_stage_bytes_(hbm_stage_bytes),
      kv_tensors_(std::move(kv_tensors)),
      ckpt_total_bytes_(align_up_64(ckpt_total_bytes, 64ull)),
      l2_max_kv_slots_(l2_max_kv_slots),
      l2_max_ckpt_slots_(l2_max_ckpt_slots),
      pmmu_enabled_(parse_pmmu_env()),
      wave_plan_{DirectPlan(rt, "prefix_wave_b0"), DirectPlan(rt, "prefix_wave_b1")},
      edma_plan_(rt, "prefix_edma") {
  kv_tensor_offsets_.reserve(kv_tensors_.size());
  uint64_t off = 0;
  uint32_t min_rows = std::numeric_limits<uint32_t>::max();
  for (const auto& td : kv_tensors_) {
    if (td.base_addr == 0 || td.row_bytes == 0 || td.row_stride_bytes < td.row_bytes) {
      throw std::invalid_argument("DirectPrefixTransfer: invalid PrefixTensorDesc");
    }
    if (td.num_rows > 0) {
      min_rows = std::min(min_rows, td.num_rows);
    }
    kv_tensor_offsets_.push_back(off);
    off += align_up_64(td.row_bytes, 32ull);
  }
  if (min_rows != std::numeric_limits<uint32_t>::max()) {
    max_kblks_ = min_rows;
  }
  packed_kv_block_bytes_ = align_up_64(off, 64ull);

  if (l2_max_kv_slots_ > 0 || l2_max_ckpt_slots_ > 0) {
    const uint64_t min_unit = std::max<uint64_t>(packed_kv_block_bytes_, 64ull * 1024ull);
    if (hbm_stage_addr_ == 0 || hbm_stage_bytes_ < min_unit) {
      throw std::invalid_argument(
          "DirectPrefixTransfer: hbm_stage_bytes must cover at least 1 packed KV block");
    }

    // Partition HBM stage into 2 ping-pong banks (e.g. 16 MiB -> 2 x 8 MiB) whenever >= 2 blocks fit,
    // enabling true 3-stage PDMA || 5xEDMA overlap without single-stage stalls.
    const uint64_t half_hbm = align_down_64(hbm_stage_bytes_ / 2ull, 256ull);
    if (half_hbm >= min_unit) {
      num_fg_banks_ = 2;
      hbm_bank_bytes_ = half_hbm;
      hbm_bank_addr_[0] = hbm_stage_addr_;
      hbm_bank_addr_[1] = hbm_stage_addr_ + half_hbm;
    } else {
      num_fg_banks_ = 1;
      hbm_bank_bytes_ = align_down_64(hbm_stage_bytes_, 64ull);
      hbm_bank_addr_[0] = hbm_stage_addr_;
      hbm_bank_addr_[1] = hbm_stage_addr_;
    }

    // Acquire reusable persistent HBM plan slots (2 x 64 KiB) and tiny pinned host plan slots
    // (2 x 64 KiB = 128 KiB), saving 32 MiB of SCAL host_shared when PMMU zero-copy is active.
    auto [ps0, ps1] = rt_.acquire_prefix_plan_slots(kPlanStageBytes);
    wave_plan_hbm_[0] = ps0;
    wave_plan_hbm_[1] = ps1;

    auto [hp0, hp1] = rt_.acquire_prefix_plan_host_slots(kPlanStageBytes);
    fg_host_plan_[0] = hp0;
    fg_host_plan_[1] = hp1;

    l2_enabled_ = true;

    if (packed_kv_block_bytes_ > 0) {
      const uint64_t eff_fg = hbm_bank_bytes_;
      const uint64_t cap_by_tensors =
          std::max<uint64_t>(1ull, 1024ull / std::max<size_t>(1u, kv_tensors_.size()));
      const uint64_t capped =
          std::min<uint64_t>({eff_fg / packed_kv_block_bytes_, 128ull, cap_by_tensors});
      blocks_per_wave_ = static_cast<uint32_t>(std::max<uint64_t>(1ull, capped));
    }
  }

  if (l2_max_kv_slots_ > 0) {
    uint32_t num_slabs = (l2_max_kv_slots_ + kKvSlabSlots - 1u) / kKvSlabSlots;
    l2_kv_slabs_.resize(num_slabs);
  }
  if (l2_max_ckpt_slots_ > 0) {
    uint32_t num_slabs = (l2_max_ckpt_slots_ + kCkptSlabSlots - 1u) / kCkptSlabSlots;
    l2_ckpt_slabs_.resize(num_slabs);
  }
}

DirectPrefixTransfer::~DirectPrefixTransfer() {
  {
    std::lock_guard<std::mutex> lk(bg_q_mu_);
    bg_stop_ = true;
  }
  bg_cv_.notify_all();
  if (bg_thread_.joinable()) {
    bg_thread_.join();
  }

  bool any_pmmu = false;
  for (const auto& s : l2_kv_slabs_) {
    if (s.dev_addr != 0ull) {
      any_pmmu = true;
      break;
    }
  }
  if (!any_pmmu) {
    for (const auto& s : l2_ckpt_slabs_) {
      if (s.dev_addr != 0ull) {
        any_pmmu = true;
        break;
      }
    }
  }
  if (any_pmmu && rt_.is_initialized()) {
    try {
      rt_.wait_all_async();
    } catch (...) {
    }
    try {
      rt_.wait_all_bg_pdma();
    } catch (...) {
    }
  }
  for (auto& s : l2_kv_slabs_) {
    free_l2_slab_unlocked(s);
  }
  for (auto& s : l2_ckpt_slabs_) {
    free_l2_slab_unlocked(s);
  }
}

void DirectPrefixTransfer::validate_kblk(int32_t kblk, const char* caller) const {
  if (kblk < 0) {
    throw std::invalid_argument(std::string(caller) + ": negative kernel block id " +
                                std::to_string(kblk));
  }
  if (max_kblks_ > 0 && static_cast<uint32_t>(kblk) >= max_kblks_) {
    throw std::out_of_range(std::string(caller) + ": kernel block id " + std::to_string(kblk) +
                            " out of range [0, " + std::to_string(max_kblks_) + ")");
  }
}

void DirectPrefixTransfer::validate_l2_kv_slot(int32_t slot, const char* caller) const {
  if (slot < 0 || static_cast<uint32_t>(slot) >= l2_max_kv_slots_) {
    throw std::out_of_range(std::string(caller) + ": L2 KV slot " + std::to_string(slot) +
                            " out of range [0, " + std::to_string(l2_max_kv_slots_) + ")");
  }
}

void DirectPrefixTransfer::validate_l2_ckpt_slot(int32_t slot, const char* caller) const {
  if (slot < 0 || static_cast<uint32_t>(slot) >= l2_max_ckpt_slots_) {
    throw std::out_of_range(std::string(caller) + ": L2 ckpt slot " + std::to_string(slot) +
                            " out of range [0, " + std::to_string(l2_max_ckpt_slots_) + ")");
  }
}

DirectPrefixTransfer::L2HostSlab DirectPrefixTransfer::alloc_l2_slab(size_t raw_bytes) {
  if (raw_bytes == 0) return {};
  const uint64_t mapped_bytes = align_up_64(std::max<uint64_t>(raw_bytes, k2MiB), k2MiB);
  const size_t mmap_len = static_cast<size_t>(mapped_bytes + k2MiB);
  void* raw = mmap(nullptr, mmap_len, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) {
    throw std::bad_alloc();
  }
  const uintptr_t raw_u = reinterpret_cast<uintptr_t>(raw);
  const uintptr_t aligned_u = (raw_u + (k2MiB - 1u)) & ~uintptr_t(k2MiB - 1u);
  auto* aligned_ptr = reinterpret_cast<uint8_t*>(aligned_u);

  const bool use_thp = parse_l2_thp_env();
  if (use_thp) {
#ifdef MADV_HUGEPAGE
    (void)madvise(aligned_ptr, static_cast<size_t>(mapped_bytes), MADV_HUGEPAGE);
#endif
    // Opt-in legacy THP path: touch 1 byte per 2 MiB page.
    volatile uint8_t* vp = aligned_ptr;
    for (uint64_t off = 0; off < mapped_bytes; off += k2MiB) {
      vp[off] = 0;
    }
  } else {
#ifdef MADV_NOHUGEPAGE
    // Prevent synchronous kernel THP compaction stalls (compact_stall) under
    // fragmented page cache even when host transparent_hugepage/enabled=always.
    (void)madvise(aligned_ptr, static_cast<size_t>(mapped_bytes), MADV_NOHUGEPAGE);
#endif
    // Populate 4 KiB page tables prior to hlthunk_host_memory_map() pinning.
    volatile uint8_t* vp = aligned_ptr;
    for (uint64_t off = 0; off < mapped_bytes; off += k4KiB) {
      vp[off] = 0;
    }
  }

  uint64_t dev_va = 0ull;
  if (pmmu_enabled_) {
    auto map_fn = resolve_hlthunk_map_fn();
    const int fd = rt_.device_fd();
    if (map_fn != nullptr && fd >= 0) {
      dev_va = map_fn(fd, aligned_ptr, 0ull, mapped_bytes);
    }
    if (dev_va == 0ull) {
      bool expected = false;
      if (pmmu_fallback_logged_.compare_exchange_strong(expected, true)) {
        std::fprintf(
            stderr,
            "[DirectPrefixTransfer] INFO: hlthunk_host_memory_map unavailable/returned 0 "
            "(size=%llu B); falling back to host_shared PDMA staging for unmapped slabs.\n",
            (unsigned long long)mapped_bytes);
      }
    }
  }
  return {raw, mmap_len, aligned_ptr, dev_va, mapped_bytes};
}

void DirectPrefixTransfer::free_l2_slab_unlocked(L2HostSlab& slab) const {
  if (slab.dev_addr != 0ull && rt_.is_initialized()) {
    const int fd = rt_.device_fd();
    if (fd >= 0) {
      if (auto unmap_fn = resolve_hlthunk_unmap_fn()) {
        (void)unmap_fn(fd, slab.dev_addr);
      }
    }
  }
  if (slab.mmap_raw != nullptr && slab.mmap_len > 0) {
    (void)munmap(slab.mmap_raw, slab.mmap_len);
  }
  slab = {};
}

void DirectPrefixTransfer::ensure_fallback_host_stage() {
  if (fallback_stage_ready_.load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> lk(fallback_stage_mu_);
  if (fallback_stage_ready_.load(std::memory_order_relaxed)) return;

  const uint64_t min_unit = std::max<uint64_t>(packed_kv_block_bytes_, 64ull * 1024ull);
  const uint64_t target_fg_bank =
      std::min<uint64_t>(hbm_bank_bytes_, 8ull * 1024ull * 1024ull);
  const uint64_t min_bank =
      align_up_64(std::max<uint64_t>(min_unit, 2ull * 1024ull * 1024ull), 4096ull);
  const uint64_t target_total = align_up_64(4ull * std::max(min_bank, target_fg_bank), 4096ull);
  const uint64_t min_total = align_up_64(2ull * align_up_64(min_unit, 4096ull), 4096ull);

  DirectHostBlock pool = rt_.acquire_prefix_host_stage(target_total, min_total, 4096ull);
  const uint64_t quarter = align_down_64(pool.size / 4ull, 4096ull);
  if (quarter >= min_unit) {
    host_bank_bytes_ = quarter;
    bg_bank_bytes_ = quarter;
    fg_host_data_[0] = slice_host_block(pool, 0ull * quarter, quarter);
    fg_host_data_[1] = slice_host_block(pool, 1ull * quarter, quarter);
    bg_host_data_[0] = slice_host_block(pool, 2ull * quarter, quarter);
    bg_host_data_[1] = slice_host_block(pool, 3ull * quarter, quarter);
    fallback_banks_shared_ = false;
  } else {
    const uint64_t half = align_down_64(pool.size / 2ull, 4096ull);
    host_bank_bytes_ = half;
    bg_bank_bytes_ = half;
    fg_host_data_[0] = slice_host_block(pool, 0ull, half);
    fg_host_data_[1] = slice_host_block(pool, half, half);
    bg_host_data_[0] = fg_host_data_[0];
    bg_host_data_[1] = fg_host_data_[1];
    fallback_banks_shared_ = true;
  }
  if (packed_kv_block_bytes_ > 0) {
    bg_blocks_per_wave_ =
        static_cast<uint32_t>(std::max<uint64_t>(1ull, bg_bank_bytes_ / packed_kv_block_bytes_));
  }
  fallback_stage_ready_.store(true, std::memory_order_release);
}

DirectPrefixTransfer::L2SlotRef DirectPrefixTransfer::ensure_l2_kv_slot(uint32_t slot) {
  if (slot >= l2_max_kv_slots_) {
    throw std::out_of_range("DirectPrefixTransfer: L2 KV slot out of range: " +
                            std::to_string(slot));
  }
  if (packed_kv_block_bytes_ == 0) {
    throw std::runtime_error("DirectPrefixTransfer: packed_kv_block_bytes is 0");
  }
  const uint32_t slab_idx = slot / kKvSlabSlots;
  const uint32_t in_slab = slot % kKvSlabSlots;
  const uint64_t slot_off = uint64_t(in_slab) * packed_kv_block_bytes_;
  {
    std::lock_guard<std::mutex> lk(slab_mu_);
    const auto& s = l2_kv_slabs_[slab_idx];
    if (s.host_ptr != nullptr) {
      return {s.host_ptr + slot_off, s.dev_addr ? (s.dev_addr + slot_off) : 0ull, s.dev_addr};
    }
  }
  const uint32_t slab_slots =
      std::min<uint32_t>(kKvSlabSlots, l2_max_kv_slots_ - slab_idx * kKvSlabSlots);
  L2HostSlab fresh = alloc_l2_slab(size_t(slab_slots) * size_t(packed_kv_block_bytes_));
  L2HostSlab winner{};
  bool discard_fresh = false;
  {
    std::lock_guard<std::mutex> lk(slab_mu_);
    if (l2_kv_slabs_[slab_idx].host_ptr == nullptr) {
      l2_kv_slabs_[slab_idx] = fresh;
      ++kv_slabs_alloc_;
      if (fresh.dev_addr != 0ull) ++pmmu_mapped_slabs_;
      winner = fresh;
    } else {
      winner = l2_kv_slabs_[slab_idx];
      discard_fresh = true;
    }
  }
  if (discard_fresh) {
    free_l2_slab_unlocked(fresh);
  }
  return {winner.host_ptr + slot_off,
          winner.dev_addr ? (winner.dev_addr + slot_off) : 0ull,
          winner.dev_addr};
}

DirectPrefixTransfer::L2SlotRef DirectPrefixTransfer::get_l2_kv_slot_const(uint32_t slot) const {
  if (slot >= l2_max_kv_slots_) {
    throw std::out_of_range("DirectPrefixTransfer: L2 KV slot out of range: " +
                            std::to_string(slot));
  }
  if (packed_kv_block_bytes_ == 0) {
    throw std::runtime_error("DirectPrefixTransfer: packed_kv_block_bytes is 0");
  }
  const uint32_t slab_idx = slot / kKvSlabSlots;
  const uint32_t in_slab = slot % kKvSlabSlots;
  const uint64_t slot_off = uint64_t(in_slab) * packed_kv_block_bytes_;
  std::lock_guard<std::mutex> lk(slab_mu_);
  const auto& s = l2_kv_slabs_[slab_idx];
  if (s.host_ptr == nullptr) {
    throw std::runtime_error("DirectPrefixTransfer: reading uninitialized L2 KV slot " +
                             std::to_string(slot));
  }
  return {s.host_ptr + slot_off, s.dev_addr ? (s.dev_addr + slot_off) : 0ull, s.dev_addr};
}

DirectPrefixTransfer::L2SlotRef DirectPrefixTransfer::ensure_l2_ckpt_slot(uint32_t slot) {
  if (slot >= l2_max_ckpt_slots_) {
    throw std::out_of_range("DirectPrefixTransfer: L2 ckpt slot out of range: " +
                            std::to_string(slot));
  }
  if (ckpt_total_bytes_ == 0) {
    throw std::runtime_error("DirectPrefixTransfer: ckpt_total_bytes is 0");
  }
  const uint32_t slab_idx = slot / kCkptSlabSlots;
  const uint32_t in_slab = slot % kCkptSlabSlots;
  const uint64_t slot_off = uint64_t(in_slab) * ckpt_total_bytes_;
  {
    std::lock_guard<std::mutex> lk(slab_mu_);
    const auto& s = l2_ckpt_slabs_[slab_idx];
    if (s.host_ptr != nullptr) {
      return {s.host_ptr + slot_off, s.dev_addr ? (s.dev_addr + slot_off) : 0ull, s.dev_addr};
    }
  }
  const uint32_t slab_slots =
      std::min<uint32_t>(kCkptSlabSlots, l2_max_ckpt_slots_ - slab_idx * kCkptSlabSlots);
  L2HostSlab fresh = alloc_l2_slab(size_t(slab_slots) * size_t(ckpt_total_bytes_));
  L2HostSlab winner{};
  bool discard_fresh = false;
  {
    std::lock_guard<std::mutex> lk(slab_mu_);
    if (l2_ckpt_slabs_[slab_idx].host_ptr == nullptr) {
      l2_ckpt_slabs_[slab_idx] = fresh;
      ++ckpt_slabs_alloc_;
      if (fresh.dev_addr != 0ull) ++pmmu_mapped_slabs_;
      winner = fresh;
    } else {
      winner = l2_ckpt_slabs_[slab_idx];
      discard_fresh = true;
    }
  }
  if (discard_fresh) {
    free_l2_slab_unlocked(fresh);
  }
  return {winner.host_ptr + slot_off,
          winner.dev_addr ? (winner.dev_addr + slot_off) : 0ull,
          winner.dev_addr};
}

DirectPrefixTransfer::L2SlotRef DirectPrefixTransfer::get_l2_ckpt_slot_const(uint32_t slot) const {
  if (slot >= l2_max_ckpt_slots_) {
    throw std::out_of_range("DirectPrefixTransfer: L2 ckpt slot out of range: " +
                            std::to_string(slot));
  }
  if (ckpt_total_bytes_ == 0) {
    throw std::runtime_error("DirectPrefixTransfer: ckpt_total_bytes is 0");
  }
  const uint32_t slab_idx = slot / kCkptSlabSlots;
  const uint32_t in_slab = slot % kCkptSlabSlots;
  const uint64_t slot_off = uint64_t(in_slab) * ckpt_total_bytes_;
  std::lock_guard<std::mutex> lk(slab_mu_);
  const auto& s = l2_ckpt_slabs_[slab_idx];
  if (s.host_ptr == nullptr) {
    throw std::runtime_error("DirectPrefixTransfer: reading uninitialized L2 ckpt slot " +
                             std::to_string(slot));
  }
  return {s.host_ptr + slot_off, s.dev_addr ? (s.dev_addr + slot_off) : 0ull, s.dev_addr};
}

void DirectPrefixTransfer::build_and_run_edma_wave(const std::vector<EdmaCopyItem>& items) {
  if (items.empty()) return;
  rt_.wait_all_async();
  uint64_t mark = rt_.save_hbm_scratch();
  edma_plan_.reset("prefix_edma");
  SyncToken tk = edma_plan_.add_edma_batch(items);
  if (tk.valid()) {
    edma_plan_.set_terminals({tk});
    edma_plan_.finalize_mode(DirectPlan::AllocMode::TRANSIENT);
    rt_.run_plan(edma_plan_);
  }
  rt_.restore_hbm_scratch(mark);
}

double DirectPrefixTransfer::edma_copy_kv_blocks(
    const std::vector<int32_t>& src_kblks,
    const std::vector<int32_t>& dst_kblks) {
  if (src_kblks.size() != dst_kblks.size()) {
    throw std::invalid_argument("edma_copy_kv_blocks: src/dst length mismatch");
  }
  for (size_t i = 0; i < src_kblks.size(); ++i) {
    validate_kblk(src_kblks[i], "edma_copy_kv_blocks(src)");
    validate_kblk(dst_kblks[i], "edma_copy_kv_blocks(dst)");
  }
  if (src_kblks.empty() || kv_tensors_.empty()) return 0.0;
  auto t0 = std::chrono::steady_clock::now();

  struct Run {
    uint64_t src;
    uint64_t dst;
    uint64_t count;
  };
  std::vector<Run> runs;
  runs.reserve(src_kblks.size());
  for (size_t i = 0; i < src_kblks.size(); ++i) {
    int32_t s = src_kblks[i];
    int32_t d = dst_kblks[i];
    if (s == d) continue;
    if (!runs.empty() && runs.back().src + runs.back().count == uint64_t(s) &&
        runs.back().dst + runs.back().count == uint64_t(d)) {
      runs.back().count += 1ull;
    } else {
      runs.push_back({uint64_t(s), uint64_t(d), 1ull});
    }
  }
  if (runs.empty()) return 0.0;

  std::vector<EdmaCopyItem> wave;
  wave.reserve(kMaxEdmaItemsPerWave);
  uint64_t copied_bytes = 0;

  auto flush = [&]() {
    if (!wave.empty()) {
      build_and_run_edma_wave(wave);
      wave.clear();
    }
  };

  for (const auto& td : kv_tensors_) {
    const bool packed_stride = (td.row_stride_bytes == uint64_t(td.row_bytes));
    for (const auto& r : runs) {
      if (packed_stride) {
        uint64_t rem = r.count * uint64_t(td.row_bytes);
        uint64_t s_addr = td.base_addr + r.src * td.row_stride_bytes;
        uint64_t d_addr = td.base_addr + r.dst * td.row_stride_bytes;
        constexpr uint64_t kEdmaStripeBytes = 4ull * 1024ull * 1024ull;
        while (rem > 0) {
          uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(rem, kEdmaStripeBytes));
          wave.push_back({s_addr, d_addr, chunk, false});
          copied_bytes += chunk;
          s_addr += chunk;
          d_addr += chunk;
          rem -= chunk;
          if (wave.size() >= kMaxEdmaItemsPerWave) flush();
        }
      } else {
        for (uint64_t j = 0; j < r.count; ++j) {
          wave.push_back({td.base_addr + (r.src + j) * td.row_stride_bytes,
                          td.base_addr + (r.dst + j) * td.row_stride_bytes,
                          td.row_bytes, false});
          copied_bytes += td.row_bytes;
          if (wave.size() >= kMaxEdmaItemsPerWave) flush();
        }
      }
    }
  }
  flush();

  double ms = elapsed_ms(t0);
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    total_edma_bytes_ += copied_bytes;
    total_load_ms_ += ms;
  }
  return ms;
}

double DirectPrefixTransfer::edma_copy_slices(
    const std::vector<uint64_t>& src_addrs,
    const std::vector<uint64_t>& dst_addrs,
    const std::vector<uint32_t>& byte_sizes) {
  if (src_addrs.size() != dst_addrs.size() || src_addrs.size() != byte_sizes.size()) {
    throw std::invalid_argument("edma_copy_slices: length mismatch");
  }
  if (src_addrs.empty()) return 0.0;
  auto t0 = std::chrono::steady_clock::now();

  std::vector<EdmaCopyItem> wave;
  wave.reserve(std::min(src_addrs.size() * 2, kMaxEdmaItemsPerWave));
  uint64_t copied_bytes = 0;

  auto flush = [&]() {
    if (!wave.empty()) {
      build_and_run_edma_wave(wave);
      wave.clear();
    }
  };

  constexpr uint32_t kStripe = 2u * 1024u * 1024u;
  for (size_t i = 0; i < src_addrs.size(); ++i) {
    uint64_t s = src_addrs[i];
    uint64_t d = dst_addrs[i];
    uint32_t rem = byte_sizes[i];
    if (rem == 0 || s == d) continue;
    while (rem > 0) {
      uint32_t c = std::min(rem, kStripe);
      wave.push_back({s, d, c, false});
      copied_bytes += c;
      s += c;
      d += c;
      rem -= c;
      if (wave.size() >= kMaxEdmaItemsPerWave) flush();
    }
  }
  flush();

  double ms = elapsed_ms(t0);
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    total_edma_bytes_ += copied_bytes;
  }
  return ms;
}

double DirectPrefixTransfer::l2_save_kv_blocks(
    const std::vector<int32_t>& src_kblks,
    const std::vector<int32_t>& dst_l2_slots) {
  if (src_kblks.size() != dst_l2_slots.size()) {
    throw std::invalid_argument("l2_save_kv_blocks: src/dst length mismatch");
  }
  for (size_t i = 0; i < src_kblks.size(); ++i) {
    validate_kblk(src_kblks[i], "l2_save_kv_blocks");
    validate_l2_kv_slot(dst_l2_slots[i], "l2_save_kv_blocks");
  }
  if (src_kblks.empty()) return 0.0;
  if (!l2_enabled_ || blocks_per_wave_ == 0) {
    throw std::runtime_error("l2_save_kv_blocks: L2 Host RAM cache is disabled");
  }
  auto t0 = std::chrono::steady_clock::now();
  rt_.wait_all_async();

  const size_t n_total = src_kblks.size();
  const size_t bpw = blocks_per_wave_;
  std::vector<EdmaCopyItem> items;
  items.reserve(bpw * kv_tensors_.size());
  std::vector<L2SlotRef> wave_refs;
  wave_refs.reserve(bpw);
  std::vector<DirectRuntime::PdmaAsyncCopy> post_d2h;
  post_d2h.reserve(bpw);

  struct FallbackCopy {
    uint8_t* dst_host;
    size_t stage_off;
  };
  std::vector<FallbackCopy> bank_fb[2];
  uint64_t bank_ticket[2]{0, 0};
  uint64_t d2h_bytes = 0;
  bool drained_bg_for_shared = false;

  auto drain_bank = [&](int b) {
    if (bank_ticket[b] == 0) return;
    rt_.wait_fence_target(bank_ticket[b]);
    __sync_synchronize();
    if (!bank_fb[b].empty()) {
      const auto* stage_p = static_cast<const uint8_t*>(fg_host_data_[b].host_ptr);
      for (const auto& fc : bank_fb[b]) {
        std::memcpy(fc.dst_host, stage_p + fc.stage_off, size_t(packed_kv_block_bytes_));
      }
      bank_fb[b].clear();
    }
    bank_ticket[b] = 0;
  };

  for (size_t start = 0, w = 0; start < n_total; ++w) {
    const int b = (num_fg_banks_ == 2) ? static_cast<int>(w & 1u) : 0;
    const uint64_t hbm_base = hbm_bank_addr_[b];

    // Pre-allocate destination L2 slabs for current wave (lock-free 2 MiB THP + PMMU map).
    wave_refs.clear();
    size_t fb_cnt = 0;
    size_t max_fb_slots = bpw;
    const size_t max_cnt = std::min(bpw, n_total - start);
    for (size_t i = 0; i < max_cnt; ++i) {
      L2SlotRef dr = ensure_l2_kv_slot(static_cast<uint32_t>(dst_l2_slots[start + i]));
      if (dr.dev_addr == 0ull) {
        if (fb_cnt == 0) {
          ensure_fallback_host_stage();
          if (fallback_banks_shared_ && !drained_bg_for_shared) {
            wait_all_async_saves();
            drained_bg_for_shared = true;
          }
          max_fb_slots = static_cast<size_t>(
              std::max<uint64_t>(1ull, host_bank_bytes_ / packed_kv_block_bytes_));
        }
        if (fb_cnt >= max_fb_slots && !wave_refs.empty()) {
          break;
        }
        ++fb_cnt;
      }
      wave_refs.push_back(dr);
    }
    const size_t cnt = wave_refs.size();
    const uint64_t wave_bytes = uint64_t(cnt) * packed_kv_block_bytes_;

    // True 2-bank HBM ping-pong overlap: only wait on wave (w - 2) that last used bank `b`
    // while wave (w - 1) on bank `b ^ 1` continues running 5xEDMA + PDMA D2H on Gaudi2!
    drain_bank(b);

    items.clear();
    for (size_t i = 0; i < cnt; ++i) {
      const uint64_t kblk = static_cast<uint64_t>(src_kblks[start + i]);
      const uint64_t blk_stage_base = hbm_base + uint64_t(i) * packed_kv_block_bytes_;
      for (size_t t = 0; t < kv_tensors_.size(); ++t) {
        const auto& td = kv_tensors_[t];
        items.push_back({td.base_addr + kblk * td.row_stride_bytes,
                         blk_stage_base + kv_tensor_offsets_[t],
                         td.row_bytes, false});
      }
    }

    DirectPlan& wp = wave_plan_[b];
    wp.reset(b == 0 ? "prefix_l2_save_b0" : "prefix_l2_save_b1");
    wp.set_sob_base_offset(static_cast<uint16_t>(b * 16));
    wp.set_monitor_base_offset(static_cast<uint16_t>(b * 64));
    SyncToken tk = wp.add_edma_batch(items);
    wp.set_terminals({tk});
    DirectRuntime::PdmaAsyncCopy plan_h2d = DirectPlan::finalize_batch_to_slot(
        {&wp}, wave_plan_hbm_[b], fg_host_plan_[b].host_ptr,
        fg_host_plan_[b].dev_addr, kPlanStageBytes);
    __sync_synchronize();

    post_d2h.clear();
    bank_fb[b].clear();
    const uint64_t stage_dev = (fb_cnt > 0) ? fg_host_data_[b].dev_addr : 0ull;
    uint64_t last_map_id = 0ull;
    size_t fb_idx = 0;
    for (size_t i = 0; i < cnt; ++i) {
      const uint64_t src_hbm = hbm_base + uint64_t(i) * packed_kv_block_bytes_;
      if (wave_refs[i].dev_addr != 0ull) {
        push_pdma_coalesced(post_d2h, last_map_id, wave_refs[i].mapping_id,
                            src_hbm, wave_refs[i].dev_addr,
                            static_cast<uint32_t>(packed_kv_block_bytes_));
      } else {
        const size_t off = fb_idx * size_t(packed_kv_block_bytes_);
        push_pdma_coalesced(post_d2h, last_map_id, stage_dev,
                            src_hbm, stage_dev + uint64_t(off),
                            static_cast<uint32_t>(packed_kv_block_bytes_));
        bank_fb[b].push_back({wave_refs[i].host_ptr, off});
        ++fb_idx;
      }
    }

    std::vector<DirectRuntime::PdmaAsyncCopy> pre_h2d{plan_h2d};
    bank_ticket[b] = rt_.submit_chain_async(pre_h2d, {&wp}, post_d2h);
    d2h_bytes += wave_bytes;
    start += cnt;
  }

  // Drain remaining in-flight banks in submission order.
  if (num_fg_banks_ == 2) {
    const int first_rem = (bank_ticket[0] != 0 &&
                           (bank_ticket[1] == 0 || bank_ticket[0] < bank_ticket[1]))
                              ? 0
                              : 1;
    drain_bank(first_rem);
    drain_bank(first_rem ^ 1);
  } else {
    drain_bank(0);
  }

  double ms = elapsed_ms(t0);
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    total_d2h_bytes_ += d2h_bytes;
    total_save_ms_ += ms;
  }
  return ms;
}

double DirectPrefixTransfer::l2_load_kv_blocks(
    const std::vector<int32_t>& src_l2_slots,
    const std::vector<int32_t>& dst_kblks) {
  if (src_l2_slots.size() != dst_kblks.size()) {
    throw std::invalid_argument("l2_load_kv_blocks: src/dst length mismatch");
  }
  for (size_t i = 0; i < src_l2_slots.size(); ++i) {
    validate_l2_kv_slot(src_l2_slots[i], "l2_load_kv_blocks");
    validate_kblk(dst_kblks[i], "l2_load_kv_blocks");
  }
  if (src_l2_slots.empty()) return 0.0;
  if (!l2_enabled_ || blocks_per_wave_ == 0) {
    throw std::runtime_error("l2_load_kv_blocks: L2 Host RAM cache is disabled");
  }
  // Ensure any queued background L2 saves have finished writing slabs before reading.
  wait_all_async_saves();
  auto t0 = std::chrono::steady_clock::now();

  const size_t n_total = src_l2_slots.size();
  // Resolve & validate all source slot references upfront so uninitialized reads throw cleanly
  // before touching hardware streams.
  std::vector<L2SlotRef> all_refs;
  all_refs.reserve(n_total);
  for (size_t i = 0; i < n_total; ++i) {
    all_refs.push_back(get_l2_kv_slot_const(static_cast<uint32_t>(src_l2_slots[i])));
  }

  rt_.wait_all_async();

  const size_t bpw = blocks_per_wave_;
  std::vector<EdmaCopyItem> items;
  items.reserve(bpw * kv_tensors_.size());
  std::vector<DirectRuntime::PdmaAsyncCopy> pre_h2d;
  pre_h2d.reserve(bpw + 1u);

  uint64_t bank_ticket[2]{0, 0};
  uint64_t h2d_bytes = 0;

  for (size_t start = 0, w = 0; start < n_total; ++w) {
    const int b = (num_fg_banks_ == 2) ? static_cast<int>(w & 1u) : 0;
    const uint64_t hbm_base = hbm_bank_addr_[b];

    const size_t max_cnt = std::min(bpw, n_total - start);
    size_t cnt = 0;
    size_t fb_cnt = 0;
    size_t max_fb_slots = bpw;
    for (size_t i = 0; i < max_cnt; ++i) {
      if (all_refs[start + i].dev_addr == 0ull) {
        if (fb_cnt == 0) {
          ensure_fallback_host_stage();
          max_fb_slots = static_cast<size_t>(
              std::max<uint64_t>(1ull, host_bank_bytes_ / packed_kv_block_bytes_));
        }
        if (fb_cnt >= max_fb_slots && cnt > 0) {
          break;
        }
        ++fb_cnt;
      }
      ++cnt;
    }
    const uint64_t wave_bytes = uint64_t(cnt) * packed_kv_block_bytes_;

    // Wait only on wave (w - 2) that last used bank `b` before reusing hbm_bank_addr_[b],
    // fg_host_plan_[b], wave_plan_hbm_[b], and (if fallback) fg_host_data_[b]!
    if (bank_ticket[b] != 0) {
      rt_.wait_fence_target(bank_ticket[b]);
      bank_ticket[b] = 0;
    }

    pre_h2d.clear();
    uint8_t* stage_p = (fb_cnt > 0) ? static_cast<uint8_t*>(fg_host_data_[b].host_ptr) : nullptr;
    const uint64_t stage_dev = (fb_cnt > 0) ? fg_host_data_[b].dev_addr : 0ull;
    uint64_t last_map_id = 0ull;
    size_t fb_idx = 0;
    for (size_t i = 0; i < cnt; ++i) {
      const L2SlotRef& sr = all_refs[start + i];
      const uint64_t dst_hbm = hbm_base + uint64_t(i) * packed_kv_block_bytes_;
      if (sr.dev_addr != 0ull) {
        push_pdma_coalesced(pre_h2d, last_map_id, sr.mapping_id,
                            sr.dev_addr, dst_hbm,
                            static_cast<uint32_t>(packed_kv_block_bytes_));
      } else {
        const size_t off = fb_idx * size_t(packed_kv_block_bytes_);
        std::memcpy(stage_p + off, sr.host_ptr, size_t(packed_kv_block_bytes_));
        push_pdma_coalesced(pre_h2d, last_map_id, stage_dev,
                            stage_dev + uint64_t(off), dst_hbm,
                            static_cast<uint32_t>(packed_kv_block_bytes_));
        ++fb_idx;
      }
    }

    items.clear();
    for (size_t i = 0; i < cnt; ++i) {
      const uint64_t kblk = static_cast<uint64_t>(dst_kblks[start + i]);
      const uint64_t blk_stage_base = hbm_base + uint64_t(i) * packed_kv_block_bytes_;
      for (size_t t = 0; t < kv_tensors_.size(); ++t) {
        const auto& td = kv_tensors_[t];
        items.push_back({blk_stage_base + kv_tensor_offsets_[t],
                         td.base_addr + kblk * td.row_stride_bytes,
                         td.row_bytes, false});
      }
    }

    DirectPlan& wp = wave_plan_[b];
    wp.reset(b == 0 ? "prefix_l2_load_b0" : "prefix_l2_load_b1");
    wp.set_sob_base_offset(static_cast<uint16_t>(b * 16));
    wp.set_monitor_base_offset(static_cast<uint16_t>(b * 64));
    SyncToken tk = wp.add_edma_batch(items);
    wp.set_terminals({tk});
    DirectRuntime::PdmaAsyncCopy plan_h2d = DirectPlan::finalize_batch_to_slot(
        {&wp}, wave_plan_hbm_[b], fg_host_plan_[b].host_ptr,
        fg_host_plan_[b].dev_addr, kPlanStageBytes);
    __sync_synchronize();

    // Data H2D (zero-copy PMMU or fallback) + QMAN Plan H2D travel in ONE batched PDMA submit!
    pre_h2d.push_back(plan_h2d);
    bank_ticket[b] = rt_.submit_chain_async(pre_h2d, {&wp}, {});
    h2d_bytes += wave_bytes;
    start += cnt;
  }

  const uint64_t max_ticket = std::max(bank_ticket[0], bank_ticket[1]);
  if (max_ticket != 0) {
    rt_.wait_fence_target(max_ticket);
  }

  double ms = elapsed_ms(t0);
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    total_h2d_bytes_ += h2d_bytes;
    total_load_ms_ += ms;
  }
  return ms;
}

double DirectPrefixTransfer::l2_save_recurrent(
    const std::vector<uint64_t>& src_addrs,
    const std::vector<uint32_t>& byte_sizes,
    int32_t dst_l2_ckpt_slot) {
  if (src_addrs.size() != byte_sizes.size()) {
    throw std::invalid_argument("l2_save_recurrent: length mismatch");
  }
  validate_l2_ckpt_slot(dst_l2_ckpt_slot, "l2_save_recurrent");
  if (src_addrs.empty()) return 0.0;
  if (!l2_enabled_) {
    throw std::runtime_error("l2_save_recurrent: L2 Host RAM cache is disabled");
  }
  uint64_t total_payload = 0;
  for (uint32_t sz : byte_sizes) total_payload += sz;
  if (total_payload > ckpt_total_bytes_) {
    throw std::runtime_error("l2_save_recurrent: payload exceeds ckpt_total_bytes");
  }
  if (total_payload == 0) return 0.0;

  auto t0 = std::chrono::steady_clock::now();
  L2SlotRef ckpt_ref = ensure_l2_ckpt_slot(static_cast<uint32_t>(dst_l2_ckpt_slot));
  const bool use_pmmu = (ckpt_ref.dev_addr != 0ull);
  if (!use_pmmu) {
    ensure_fallback_host_stage();
    if (fallback_banks_shared_) {
      wait_all_async_saves();
    }
  }
  rt_.wait_all_async();

  const uint64_t max_wave =
      use_pmmu ? hbm_bank_bytes_ : std::min(hbm_bank_bytes_, host_bank_bytes_);

  std::vector<EdmaCopyItem> items;
  uint64_t total_off = 0;
  size_t idx = 0;
  uint64_t slice_pos = 0;

  uint64_t bank_ticket[2]{0, 0};
  uint64_t bank_dst_off[2]{0, 0};
  uint64_t bank_bytes[2]{0, 0};
  int w = 0;

  auto drain_bank = [&](int b) {
    if (bank_ticket[b] == 0) return;
    rt_.wait_fence_target(bank_ticket[b]);
    __sync_synchronize();
    if (!use_pmmu) {
      std::memcpy(ckpt_ref.host_ptr + bank_dst_off[b], fg_host_data_[b].host_ptr,
                  size_t(bank_bytes[b]));
    }
    bank_ticket[b] = 0;
  };

  while (idx < src_addrs.size()) {
    const int b = (num_fg_banks_ == 2) ? (w & 1) : 0;
    const uint64_t hbm_base = hbm_bank_addr_[b];
    items.clear();
    uint64_t wave_off = 0;
    const uint64_t wave_dst_start = total_off;
    while (idx < src_addrs.size() && wave_off < max_wave && items.size() < 1024u) {
      uint64_t s_rem = uint64_t(byte_sizes[idx]) - slice_pos;
      if (s_rem == 0) {
        ++idx;
        slice_pos = 0;
        continue;
      }
      uint64_t space = max_wave - wave_off;
      uint32_t take = static_cast<uint32_t>(std::min(s_rem, space));
      items.push_back({src_addrs[idx] + slice_pos, hbm_base + wave_off, take, false});
      wave_off += take;
      slice_pos += take;
      if (slice_pos == byte_sizes[idx]) {
        ++idx;
        slice_pos = 0;
      }
    }
    if (wave_off == 0) break;

    drain_bank(b);

    DirectPlan& wp = wave_plan_[b];
    wp.reset(b == 0 ? "prefix_l2_rec_save_b0" : "prefix_l2_rec_save_b1");
    wp.set_sob_base_offset(static_cast<uint16_t>(b * 16));
    wp.set_monitor_base_offset(static_cast<uint16_t>(b * 64));
    SyncToken tk = wp.add_edma_batch(items);
    wp.set_terminals({tk});
    DirectRuntime::PdmaAsyncCopy plan_h2d = DirectPlan::finalize_batch_to_slot(
        {&wp}, wave_plan_hbm_[b], fg_host_plan_[b].host_ptr,
        fg_host_plan_[b].dev_addr, kPlanStageBytes);
    __sync_synchronize();
    const uint64_t d2h_dst =
        use_pmmu ? (ckpt_ref.dev_addr + wave_dst_start) : fg_host_data_[b].dev_addr;
    std::vector<DirectRuntime::PdmaAsyncCopy> pre_h2d{plan_h2d};
    std::vector<DirectRuntime::PdmaAsyncCopy> post_d2h{
        {hbm_base, d2h_dst, static_cast<uint32_t>(wave_off)}};
    bank_ticket[b] = rt_.submit_chain_async(pre_h2d, {&wp}, post_d2h);
    bank_dst_off[b] = wave_dst_start;
    bank_bytes[b] = wave_off;
    total_off += wave_off;
    ++w;
  }

  if (num_fg_banks_ == 2) {
    const int first_rem = (bank_ticket[0] != 0 &&
                           (bank_ticket[1] == 0 || bank_ticket[0] < bank_ticket[1]))
                              ? 0
                              : 1;
    drain_bank(first_rem);
    drain_bank(first_rem ^ 1);
  } else {
    drain_bank(0);
  }

  double ms = elapsed_ms(t0);
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    total_d2h_bytes_ += total_off;
    total_save_ms_ += ms;
  }
  return ms;
}

double DirectPrefixTransfer::l2_load_recurrent(
    int32_t src_l2_ckpt_slot,
    const std::vector<uint64_t>& dst_addrs,
    const std::vector<uint32_t>& byte_sizes) {
  if (dst_addrs.size() != byte_sizes.size()) {
    throw std::invalid_argument("l2_load_recurrent: length mismatch");
  }
  validate_l2_ckpt_slot(src_l2_ckpt_slot, "l2_load_recurrent");
  if (dst_addrs.empty()) return 0.0;
  if (!l2_enabled_) {
    throw std::runtime_error("l2_load_recurrent: L2 Host RAM cache is disabled");
  }
  uint64_t total_payload = 0;
  for (uint32_t sz : byte_sizes) total_payload += sz;
  if (total_payload > ckpt_total_bytes_) {
    throw std::runtime_error("l2_load_recurrent: payload exceeds ckpt_total_bytes");
  }
  if (total_payload == 0) return 0.0;

  wait_all_async_saves();
  auto t0 = std::chrono::steady_clock::now();
  L2SlotRef ckpt_ref = get_l2_ckpt_slot_const(static_cast<uint32_t>(src_l2_ckpt_slot));
  const bool use_pmmu = (ckpt_ref.dev_addr != 0ull);
  if (!use_pmmu) {
    ensure_fallback_host_stage();
  }
  rt_.wait_all_async();

  const uint64_t max_wave =
      use_pmmu ? hbm_bank_bytes_ : std::min(hbm_bank_bytes_, host_bank_bytes_);

  std::vector<EdmaCopyItem> items;
  uint64_t total_off = 0;
  size_t idx = 0;
  uint64_t slice_pos = 0;
  uint64_t bank_ticket[2]{0, 0};
  int w = 0;

  while (idx < dst_addrs.size()) {
    const int b = (num_fg_banks_ == 2) ? (w & 1) : 0;
    const uint64_t hbm_base = hbm_bank_addr_[b];
    items.clear();
    uint64_t wave_off = 0;
    const uint64_t wave_src_start = total_off;
    while (idx < dst_addrs.size() && wave_off < max_wave && items.size() < 1024u) {
      uint64_t s_rem = uint64_t(byte_sizes[idx]) - slice_pos;
      if (s_rem == 0) {
        ++idx;
        slice_pos = 0;
        continue;
      }
      uint64_t space = max_wave - wave_off;
      uint32_t take = static_cast<uint32_t>(std::min(s_rem, space));
      items.push_back({hbm_base + wave_off, dst_addrs[idx] + slice_pos, take, false});
      wave_off += take;
      slice_pos += take;
      if (slice_pos == byte_sizes[idx]) {
        ++idx;
        slice_pos = 0;
      }
    }
    if (wave_off == 0) break;

    if (bank_ticket[b] != 0) {
      rt_.wait_fence_target(bank_ticket[b]);
      bank_ticket[b] = 0;
    }
    if (!use_pmmu) {
      std::memcpy(fg_host_data_[b].host_ptr, ckpt_ref.host_ptr + wave_src_start, size_t(wave_off));
    }

    DirectPlan& wp = wave_plan_[b];
    wp.reset(b == 0 ? "prefix_l2_rec_load_b0" : "prefix_l2_rec_load_b1");
    wp.set_sob_base_offset(static_cast<uint16_t>(b * 16));
    wp.set_monitor_base_offset(static_cast<uint16_t>(b * 64));
    SyncToken tk = wp.add_edma_batch(items);
    wp.set_terminals({tk});
    DirectRuntime::PdmaAsyncCopy plan_h2d = DirectPlan::finalize_batch_to_slot(
        {&wp}, wave_plan_hbm_[b], fg_host_plan_[b].host_ptr,
        fg_host_plan_[b].dev_addr, kPlanStageBytes);
    __sync_synchronize();

    const uint64_t h2d_src =
        use_pmmu ? (ckpt_ref.dev_addr + wave_src_start) : fg_host_data_[b].dev_addr;
    std::vector<DirectRuntime::PdmaAsyncCopy> pre_h2d{
        {h2d_src, hbm_base, static_cast<uint32_t>(wave_off)},
        plan_h2d};
    bank_ticket[b] = rt_.submit_chain_async(pre_h2d, {&wp}, {});
    total_off += wave_off;
    ++w;
  }

  const uint64_t max_ticket = std::max(bank_ticket[0], bank_ticket[1]);
  if (max_ticket != 0) {
    rt_.wait_fence_target(max_ticket);
  }

  double ms = elapsed_ms(t0);
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    total_h2d_bytes_ += total_off;
    total_load_ms_ += ms;
  }
  return ms;
}

// ---------------------------------------------------------------------------
// Async Background C++ D2H Save Thread (over dedicated vllm_direct1 PDMA_RX)
// ---------------------------------------------------------------------------

void DirectPrefixTransfer::start_bg_thread_if_needed_locked() {
  if (!bg_thread_started_) {
    bg_thread_started_ = true;
    bg_thread_ = std::thread(&DirectPrefixTransfer::bg_worker_loop, this);
  }
}

void DirectPrefixTransfer::enqueue_l2_save_async(
    int64_t entry_id,
    const std::vector<uint64_t>& src_rec_addrs,
    const std::vector<uint32_t>& rec_byte_sizes,
    int32_t dst_l2_ckpt_slot,
    const std::vector<int32_t>& src_kblks,
    const std::vector<int32_t>& dst_l2_slots) {
  if (src_kblks.size() != dst_l2_slots.size()) {
    throw std::invalid_argument("enqueue_l2_save_async: src_kblks/dst_l2_slots length mismatch");
  }
  if (dst_l2_ckpt_slot >= 0) {
    validate_l2_ckpt_slot(dst_l2_ckpt_slot, "enqueue_l2_save_async");
    if (src_rec_addrs.empty() || src_rec_addrs.size() != rec_byte_sizes.size()) {
      throw std::invalid_argument("enqueue_l2_save_async: invalid recurrent slice vectors");
    }
    uint64_t tot_rec = 0;
    for (size_t i = 0; i < src_rec_addrs.size(); ++i) {
      if (src_rec_addrs[i] == 0 && rec_byte_sizes[i] > 0) {
        throw std::invalid_argument("enqueue_l2_save_async: null recurrent HBM slice address");
      }
      tot_rec += rec_byte_sizes[i];
    }
    if (tot_rec > ckpt_total_bytes_) {
      throw std::invalid_argument("enqueue_l2_save_async: recurrent slices exceed ckpt_total_bytes");
    }
  }
  for (size_t i = 0; i < src_kblks.size(); ++i) {
    validate_kblk(src_kblks[i], "enqueue_l2_save_async");
    validate_l2_kv_slot(dst_l2_slots[i], "enqueue_l2_save_async");
  }
  if (!l2_enabled_) {
    throw std::runtime_error("enqueue_l2_save_async: L2 Host RAM cache is disabled");
  }
  if (!src_kblks.empty() && packed_kv_block_bytes_ == 0) {
    throw std::invalid_argument("enqueue_l2_save_async: no KV tensors registered");
  }

  AsyncSaveJob job;
  job.entry_id = entry_id;
  job.src_rec_addrs = src_rec_addrs;
  job.rec_byte_sizes = rec_byte_sizes;
  job.dst_l2_ckpt_slot = dst_l2_ckpt_slot;
  job.src_kblks = src_kblks;
  job.dst_l2_slots = dst_l2_slots;

  {
    std::lock_guard<std::mutex> lk(bg_q_mu_);
    start_bg_thread_if_needed_locked();
    bg_pending_.push_back(std::move(job));
    ++bg_inflight_count_;
  }
  bg_cv_.notify_one();
}

void DirectPrefixTransfer::bg_worker_loop() {
  while (true) {
    AsyncSaveJob job;
    {
      std::unique_lock<std::mutex> lk(bg_q_mu_);
      bg_cv_.wait(lk, [&]() { return bg_stop_ || !bg_pending_.empty(); });
      if (bg_pending_.empty() && bg_stop_) {
        return;
      }
      job = std::move(bg_pending_.front());
      bg_pending_.pop_front();
    }

    double ms = 0.0;
    std::string err;
    try {
      ms = run_bg_save_job(job);
    } catch (const std::exception& exc) {
      err = exc.what();
    } catch (...) {
      err = "unknown exception in run_bg_save_job";
    }

    if (!err.empty()) {
      std::fprintf(stderr,
                   "[DirectPrefixTransfer] WARNING: async L2 save failed for entry %lld: %s\n",
                   (long long)job.entry_id, err.c_str());
    }

    {
      std::lock_guard<std::mutex> lk(bg_q_mu_);
      if (err.empty()) {
        bg_completed_ids_.push_back(job.entry_id);
        bg_unreported_save_ms_ += ms;
      } else {
        bg_failed_ids_.push_back(job.entry_id);
      }
      if (bg_inflight_count_ > 0) {
        --bg_inflight_count_;
      }
    }
    bg_done_cv_.notify_all();
  }
}

double DirectPrefixTransfer::run_bg_save_job(const AsyncSaveJob& job) {
  auto t0 = std::chrono::steady_clock::now();
  uint64_t job_d2h_bytes = 0;

  // 1. PDMA_RX D2H of packed recurrent slices -> L2 ckpt slab
  //    (identical packed byte layout to l2_save_recurrent / l2_load_recurrent!).
  if (job.dst_l2_ckpt_slot >= 0 && !job.src_rec_addrs.empty()) {
    L2SlotRef dst_ckpt_ref =
        ensure_l2_ckpt_slot(static_cast<uint32_t>(job.dst_l2_ckpt_slot));
    if (dst_ckpt_ref.dev_addr != 0ull) {
      // Zero-copy direct PDMA_RX: submit all recurrent slices in one batch targeting PMMU slab!
      std::vector<DirectRuntime::PdmaAsyncCopy> d2h_items;
      d2h_items.reserve(job.src_rec_addrs.size());
      uint64_t total_off = 0;
      for (size_t i = 0; i < job.src_rec_addrs.size(); ++i) {
        const uint32_t sz = job.rec_byte_sizes[i];
        if (sz == 0) continue;
        d2h_items.push_back({job.src_rec_addrs[i], dst_ckpt_ref.dev_addr + total_off, sz});
        total_off += sz;
      }
      if (!d2h_items.empty()) {
        uint64_t tk = rt_.submit_bg_pdma_d2h(d2h_items);
        rt_.wait_bg_pdma_target(tk);
        __sync_synchronize();
        job_d2h_bytes += total_off;
      }
    } else {
      ensure_fallback_host_stage();
      uint64_t ticket[2]{0, 0};
      uint64_t dst_off[2]{0, 0};
      uint64_t chunk_len[2]{0, 0};
      std::vector<DirectRuntime::PdmaAsyncCopy> d2h_items;
      d2h_items.reserve(job.src_rec_addrs.size());

      auto drain_rec = [&](int b) {
        if (ticket[b] == 0) return;
        rt_.wait_bg_pdma_target(ticket[b]);
        __sync_synchronize();
        std::memcpy(dst_ckpt_ref.host_ptr + dst_off[b], bg_host_data_[b].host_ptr,
                    size_t(chunk_len[b]));
        ticket[b] = 0;
      };

      size_t idx = 0;
      uint64_t slice_pos = 0;
      uint64_t total_off = 0;
      int w = 0;
      while (idx < job.src_rec_addrs.size()) {
        const int b = w & 1;
        drain_rec(b);
        d2h_items.clear();
        uint64_t wave_off = 0;
        const uint64_t wave_dst_start = total_off;
        const uint64_t host_dev_base = bg_host_data_[b].dev_addr;
        while (idx < job.src_rec_addrs.size() && wave_off < bg_bank_bytes_) {
          uint64_t s_rem = uint64_t(job.rec_byte_sizes[idx]) - slice_pos;
          if (s_rem == 0) {
            ++idx;
            slice_pos = 0;
            continue;
          }
          uint64_t space = bg_bank_bytes_ - wave_off;
          uint32_t take = static_cast<uint32_t>(std::min(s_rem, space));
          d2h_items.push_back(
              {job.src_rec_addrs[idx] + slice_pos, host_dev_base + wave_off, take});
          wave_off += take;
          slice_pos += take;
          if (slice_pos == job.rec_byte_sizes[idx]) {
            ++idx;
            slice_pos = 0;
          }
        }
        if (wave_off == 0) break;
        ticket[b] = rt_.submit_bg_pdma_d2h(d2h_items);
        dst_off[b] = wave_dst_start;
        chunk_len[b] = wave_off;
        total_off += wave_off;
        job_d2h_bytes += wave_off;
        ++w;
      }
      const int first_rem =
          (ticket[0] != 0 && (ticket[1] == 0 || ticket[0] < ticket[1])) ? 0 : 1;
      drain_rec(first_rem);
      drain_rec(first_rem ^ 1);
    }
  }

  // 2. PDMA_RX D2H of deduplicated new KV blocks -> L2 KV slabs (zero-copy PMMU with per-slot fallback).
  if (!job.src_kblks.empty() && !kv_tensors_.empty()) {
    const size_t n_total = job.src_kblks.size();
    const size_t pmmu_bpw = std::max<size_t>(
        1u, std::min<size_t>(64u, 256u / std::max<size_t>(1u, kv_tensors_.size())));
    std::vector<DirectRuntime::PdmaAsyncCopy> d2h_items;
    d2h_items.reserve(pmmu_bpw * kv_tensors_.size());
    std::vector<L2SlotRef> wave_refs;
    wave_refs.reserve(pmmu_bpw);

    struct BgFallbackCopy {
      uint8_t* dst_host;
      size_t stage_off;
    };
    uint64_t ticket[2]{0, 0};
    std::vector<BgFallbackCopy> bank_fb[2];

    auto drain_kv = [&](int b) {
      if (ticket[b] == 0) return;
      rt_.wait_bg_pdma_target(ticket[b]);
      __sync_synchronize();
      if (!bank_fb[b].empty()) {
        const auto* stage_p = static_cast<const uint8_t*>(bg_host_data_[b].host_ptr);
        for (const auto& fc : bank_fb[b]) {
          std::memcpy(fc.dst_host, stage_p + fc.stage_off, size_t(packed_kv_block_bytes_));
        }
        bank_fb[b].clear();
      }
      ticket[b] = 0;
    };

    for (size_t start = 0, w = 0; start < n_total; ++w) {
      const int b = static_cast<int>(w & 1u);
      wave_refs.clear();
      size_t fb_cnt = 0;
      size_t max_fb_slots = pmmu_bpw;
      const size_t max_cnt = std::min(pmmu_bpw, n_total - start);
      for (size_t i = 0; i < max_cnt; ++i) {
        L2SlotRef dr = ensure_l2_kv_slot(static_cast<uint32_t>(job.dst_l2_slots[start + i]));
        if (dr.dev_addr == 0ull) {
          if (fb_cnt == 0) {
            ensure_fallback_host_stage();
            max_fb_slots = std::max<size_t>(1u, bg_blocks_per_wave_);
          }
          if (fb_cnt >= max_fb_slots && !wave_refs.empty()) {
            break;
          }
          ++fb_cnt;
        }
        wave_refs.push_back(dr);
      }
      const size_t cnt = wave_refs.size();

      drain_kv(b);

      d2h_items.clear();
      bank_fb[b].clear();
      const uint64_t host_dev_base = (fb_cnt > 0) ? bg_host_data_[b].dev_addr : 0ull;
      size_t fb_idx = 0;
      for (size_t i = 0; i < cnt; ++i) {
        const uint64_t kblk = static_cast<uint64_t>(job.src_kblks[start + i]);
        uint64_t blk_dst_dev = 0ull;
        if (wave_refs[i].dev_addr != 0ull) {
          blk_dst_dev = wave_refs[i].dev_addr;
        } else {
          const size_t off = fb_idx * size_t(packed_kv_block_bytes_);
          blk_dst_dev = host_dev_base + uint64_t(off);
          bank_fb[b].push_back({wave_refs[i].host_ptr, off});
          ++fb_idx;
        }
        for (size_t t = 0; t < kv_tensors_.size(); ++t) {
          const auto& td = kv_tensors_[t];
          d2h_items.push_back({td.base_addr + kblk * td.row_stride_bytes,
                               blk_dst_dev + kv_tensor_offsets_[t],
                               td.row_bytes});
        }
      }
      if (!d2h_items.empty()) {
        ticket[b] = rt_.submit_bg_pdma_d2h(d2h_items);
        job_d2h_bytes += uint64_t(cnt) * packed_kv_block_bytes_;
      }
      start += cnt;
    }

    const int first_rem =
        (ticket[0] != 0 && (ticket[1] == 0 || ticket[0] < ticket[1])) ? 0 : 1;
    drain_kv(first_rem);
    drain_kv(first_rem ^ 1);
  }

  double ms = elapsed_ms(t0);
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    total_d2h_bytes_ += job_d2h_bytes;
    total_save_ms_ += ms;
  }
  return ms;
}

std::pair<std::vector<int64_t>, double> DirectPrefixTransfer::poll_completed_l2_saves() {
  std::lock_guard<std::mutex> lk(bg_q_mu_);
  std::vector<int64_t> out;
  out.swap(bg_completed_ids_);
  double ms = bg_unreported_save_ms_;
  bg_unreported_save_ms_ = 0.0;
  return {std::move(out), ms};
}

std::vector<int64_t> DirectPrefixTransfer::poll_failed_l2_saves() {
  std::lock_guard<std::mutex> lk(bg_q_mu_);
  std::vector<int64_t> out;
  out.swap(bg_failed_ids_);
  return out;
}

void DirectPrefixTransfer::wait_all_async_saves() {
  std::unique_lock<std::mutex> lk(bg_q_mu_);
  bg_done_cv_.wait(lk, [&]() { return bg_inflight_count_ == 0 && bg_pending_.empty(); });
}

uint32_t DirectPrefixTransfer::num_inflight_async_saves() const {
  std::lock_guard<std::mutex> lk(bg_q_mu_);
  return bg_inflight_count_;
}

uint32_t DirectPrefixTransfer::num_pmmu_mapped_slabs() const {
  std::lock_guard<std::mutex> lk(slab_mu_);
  return pmmu_mapped_slabs_;
}

uint32_t DirectPrefixTransfer::num_host_slabs() const {
  std::lock_guard<std::mutex> lk(slab_mu_);
  return kv_slabs_alloc_ + ckpt_slabs_alloc_;
}

DirectPrefixStats DirectPrefixTransfer::stats() const {
  DirectPrefixStats s{};
  s.l2_budget_bytes = uint64_t(l2_max_kv_slots_) * packed_kv_block_bytes_ +
                      uint64_t(l2_max_ckpt_slots_) * ckpt_total_bytes_;
  uint64_t alloc_kv = 0;
  uint64_t alloc_ck = 0;
  {
    std::lock_guard<std::mutex> lk(slab_mu_);
    for (size_t i = 0; i < l2_kv_slabs_.size(); ++i) {
      if (l2_kv_slabs_[i].host_ptr != nullptr) {
        uint32_t slots = std::min(kKvSlabSlots, l2_max_kv_slots_ - uint32_t(i) * kKvSlabSlots);
        alloc_kv += slots;
      }
    }
    for (size_t i = 0; i < l2_ckpt_slabs_.size(); ++i) {
      if (l2_ckpt_slabs_[i].host_ptr != nullptr) {
        uint32_t slots =
            std::min(kCkptSlabSlots, l2_max_ckpt_slots_ - uint32_t(i) * kCkptSlabSlots);
        alloc_ck += slots;
      }
    }
  }
  s.l2_kv_slots_alloc = static_cast<uint32_t>(alloc_kv);
  s.l2_ckpt_slots_alloc = static_cast<uint32_t>(alloc_ck);
  s.l2_alloc_bytes = alloc_kv * packed_kv_block_bytes_ + alloc_ck * ckpt_total_bytes_;
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    s.total_edma_bytes = total_edma_bytes_;
    s.total_h2d_bytes = total_h2d_bytes_;
    s.total_d2h_bytes = total_d2h_bytes_;
    s.total_load_ms = total_load_ms_;
    s.total_save_ms = total_save_ms_;
  }
  return s;
}

}  // namespace vllm_direct
