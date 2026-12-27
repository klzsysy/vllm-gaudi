// SPDX-License-Identifier: Apache-2.0
// Embedded Gaudi2 Direct 3-Engine (5xEDMA || 2xMME || 24xTPC) + 48 MiB SRAM
// runtime with zero-copy PyTorch HPU / Synapse coexistence.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "mme_desc_cache.hpp"
#include "third_party/habana_mit/hcl/gaudi2_arc_common_packets.h"
#include "third_party/habana_mit/hcl/gaudi2_arc_eng_packets.h"
#include "third_party/habana_mit/hcl/gaudi2_arc_sched_packets.h"
#include "third_party/habana_mit/hcl/scal.h"
#include "third_party/habana_mit/synapseai-core/gaudi2/gaudi2_tpc_descriptor.h"

namespace vllm_direct {

// Gaudi2 Hardware Constants
constexpr uint64_t kGaudi2CfgBase = 0x1000007FF8000000ull;
constexpr uint64_t kGaudi2SramBase = 0x1000FFFFFD000000ull;
constexpr uint64_t kGaudi2SramTotalBytes = 48ull * 1024ull * 1024ull;
// Top 2 KiB reserved for Synapse tpc_barrier_in_sram=true coexistence.
constexpr uint64_t kGaudi2SramUsableBytes = kGaudi2SramTotalBytes - SCAL_RESERVED_SRAM_SIZE_H6;
constexpr uint64_t kGaudi2Sm2Base = 0x1000007FFC500000ull;

constexpr uint32_t kNumMmeEngines = 2;
constexpr uint32_t kNumTpcEngines = 24;
constexpr uint32_t kNumEdmaEngines = 5;

inline uint32_t gaudi2_to_lbu(uint64_t phys_cfg_addr) {
  return 0xF0000000u | static_cast<uint32_t>(phys_cfg_addr - kGaudi2CfgBase);
}

inline uint64_t gaudi2_mme_fence2_addr(uint32_t eng) {
  // DCORE0_MME_0 (0), DCORE2_MME_0 (1) CP_FENCE2_RDATA_4
  return 0x1000007FFC0CA2C8ull + uint64_t(eng) * 0x400000ull;
}

inline uint64_t gaudi2_mme_fence3_addr(uint32_t eng) {
  // DCORE0_MME_0 (0), DCORE2_MME_0 (1) CP_FENCE3_RDATA_4
  return 0x1000007FFC0CA2DCull + uint64_t(eng) * 0x400000ull;
}

inline uint64_t gaudi2_tpc_fence2_addr(uint32_t eng) {
  // DCORE{eng/6}_TPC_{eng%6} CP_FENCE2_RDATA_4
  return 0x1000007FFC00A2C8ull + uint64_t(eng / 6u) * 0x200000ull +
         uint64_t(eng % 6u) * 0x10000ull;
}

inline uint64_t gaudi2_tpc_fence3_addr(uint32_t eng) {
  // DCORE{eng/6}_TPC_{eng%6} CP_FENCE3_RDATA_4
  return 0x1000007FFC00A2DCull + uint64_t(eng / 6u) * 0x200000ull +
         uint64_t(eng % 6u) * 0x10000ull;
}

inline uint64_t gaudi2_edma_fence2_addr(uint32_t eng) {
  // DCORE0_EDMA0/1, DCORE1_EDMA0/1, DCORE2_EDMA0 CP_FENCE2_RDATA_4
  return 0x1000007FFC1CA2C8ull + uint64_t(eng / 2u) * 0x200000ull +
         uint64_t(eng % 2u) * 0x10000ull;
}

inline uint64_t gaudi2_edma_fence3_addr(uint32_t eng) {
  // DCORE0_EDMA0/1, DCORE1_EDMA0/1, DCORE2_EDMA0 CP_FENCE3_RDATA_4
  return 0x1000007FFC1CA2DCull + uint64_t(eng / 2u) * 0x200000ull +
         uint64_t(eng % 2u) * 0x10000ull;
}

// Explicit 48 MiB SRAM arena allocator with bottom scratch bump + top pinned region.
class SramArena {
 public:
  SramArena(uint64_t base = kGaudi2SramBase,
            uint64_t usable = kGaudi2SramUsableBytes)
      : base_(base), usable_(usable), pinned_top_(usable), cur_(0) {}

  uint64_t base() const { return base_; }
  uint64_t usable() const { return usable_; }
  uint64_t scratch_used() const { return cur_; }
  uint64_t scratch_free() const {
    return (pinned_top_ > cur_) ? (pinned_top_ - cur_) : 0;
  }
  uint64_t pinned_bytes() const { return usable_ - pinned_top_; }
  uint64_t pinned_base() const { return base_ + pinned_top_; }

  // Allocate aligned scratch from bottom of SRAM.
  uint64_t alloc(uint64_t bytes, uint64_t align = 256);

  // Allocate persistent pinned region from top of SRAM (survives scratch reset).
  uint64_t alloc_pinned(uint64_t bytes, uint64_t align = 256);

  uint64_t save() const { return cur_; }
  void restore(uint64_t mark) { cur_ = mark; }
  void reset_scratch() { cur_ = 0; }
  void reset_all() {
    cur_ = 0;
    pinned_top_ = usable_;
  }

 private:
  uint64_t base_;
  uint64_t usable_;
  uint64_t pinned_top_;
  uint64_t cur_;
};

// Producer engine group tag for conflict-free dual hardware fence routing (FENCE2 vs FENCE3).
enum class ProducerGroup : uint8_t { NONE = 0, MME = 1, TPC = 2, EDMA = 3 };

// Synchronisation token returned by every op added to a DirectPlan.
struct SyncToken {
  uint16_t sob_id = 0;   // Physical SM2 SOB index (within vllm_direct_sos pool)
  uint16_t count = 0;    // Expected completion increment count
  ProducerGroup producer = ProducerGroup::NONE;

  bool valid() const { return count > 0; }
};

// Tensor descriptor helper for direct TPC launches (matches Gaudi2 HW tensor_config.data_type!).
enum class TpcDtype : uint8_t {
  INT8 = 0,
  INT16 = 1,
  INT32 = 2,
  UINT8 = 3,
  UINT16 = 4,
  UINT32 = 5,
  BF16 = 6,
  FP32 = 7,
  FP16 = 8,
  FP8_152 = 9,
  FP8_143 = 10,  // Gaudi2 float8_e4m3fn (expBias=7)
  BOOL = 3,
};

struct TpcTensorSpec {
  uint64_t addr = 0;
  TpcDtype dtype = TpcDtype::BF16;
  std::array<uint32_t, 5> sizes = {1, 1, 1, 1, 1};
  std::array<uint32_t, 5> strides = {0, 0, 0, 0, 0};  // 0 => auto contiguous
  uint8_t ndims = 1;
  uint32_t padding_value = 0;
  bool l0cd = false;
};

struct TpcKernelLaunch {
  uint64_t kernel_addr = 0;
  std::vector<TpcTensorSpec> tensors;
  std::vector<uint32_t> srfs;  // up to 32 scalar registers
  // Per-TPC index space grid split: for active core c in [0, num_cores),
  // grid_dim specifies which dim (0..4) is partitioned across cores, or
  // explicit per_core_tid_base / per_core_tid_size can be supplied.
  std::array<uint32_t, 5> grid_size = {1, 1, 1, 1, 1};
  uint32_t num_cores = 24;
  uint8_t split_dim = 0;
  bool small_vlm = false;  // false => 80 KiB VLM, strictly 0 VPU LUTs across all Direct kernels (never triggers LUT ECC!)
  uint32_t tpc_cmd_flags = 0x0Eu;  // D/L/T cache invalidate (add 0x01 for icache)
  // Optional explicit per-core overrides (when non-empty, length == num_cores)
  std::vector<std::array<uint32_t, 5>> core_tid_base;
  std::vector<std::array<uint32_t, 5>> core_tid_size;
};

struct EdmaCopyItem {
  uint64_t src_addr = 0;
  uint64_t dst_addr = 0;
  uint32_t bytes = 0;
  bool is_memset = false;  // if true, src_addr is 64-bit fill pattern
};

// Reference to a runtime-patchable 64-bit address or 32-bit word inside a finalized DirectPlan.
struct PatchSlot {
  uint64_t hbm_addr = 0;  // Device address inside plan's hbm_shared buffer
  uint32_t hbm_off = 0;   // Byte offset inside plan's hbm_shared buffer
  uint8_t width_bytes = 8;
};

struct DirectHbmBlock {
  uint64_t dev_addr = 0;
  uint32_t core_addr = 0;
  uint64_t offset_from_base = 0;
  uint64_t size = 0;
};

struct DirectHostBlock {
  void* host_ptr = nullptr;
  uint64_t dev_addr = 0;
  uint64_t size = 0;
};

class DirectPlan;

class DirectRuntime {
 public:
  // Attach to existing PyTorch/Synapse device 0 (or acquire if standalone).
  static std::shared_ptr<DirectRuntime> instance();

  DirectRuntime();
  ~DirectRuntime();

  DirectRuntime(const DirectRuntime&) = delete;
  DirectRuntime& operator=(const DirectRuntime&) = delete;

  bool is_initialized() const { return initialized_; }
  int device_fd() const { return fd_; }
  scal_handle_t scal_handle() const { return scal_; }

  uint64_t sram_base() const { return kGaudi2SramBase; }
  uint64_t sram_usable() const { return kGaudi2SramUsableBytes; }
  SramArena& sram() { return sram_; }
  MmeDescCache& mme_cache() { return mme_cache_; }

  uint64_t hbm_arena_base_dev() const { return hbm_arena_info_.device_address; }
  uint32_t hbm_arena_base_core() const { return hbm_arena_info_.core_address; }
  uint64_t hbm_arena_free() const {
    return (hbm_arena_size_ > hbm_arena_cur_) ? (hbm_arena_size_ - hbm_arena_cur_) : 0;
  }

  uint16_t sob_pool_base() const { return static_cast<uint16_t>(so_info_.baseIdx); }
  uint16_t sob_pool_size() const { return static_cast<uint16_t>(so_info_.size); }
  uint16_t mon_pool_base() const { return static_cast<uint16_t>(mon_info_.baseIdx); }
  uint16_t mon_pool_size() const { return static_cast<uint16_t>(mon_info_.size); }
  uint16_t hfc_so_index() const { return static_cast<uint16_t>(hfc_info_.so_index); }
  uint64_t sm2_base() const { return kGaudi2Sm2Base; }

  // Allocate from our runtime's persistent hbm_shared arena [0..48 MiB) (256B aligned).
  DirectHbmBlock alloc_hbm(uint64_t size, uint64_t align = 256);

  // Allocate from evictable plan-cache hbm_shared arena [48 MiB..size-32 MiB).
  DirectHbmBlock alloc_hbm_cache(uint64_t size, uint64_t align = 256);
  uint64_t hbm_cache_free() const {
    return (hbm_cache_limit_ > hbm_cache_cur_) ? (hbm_cache_limit_ - hbm_cache_cur_) : 0;
  }
  uint64_t hbm_cache_gen() const { return hbm_cache_gen_; }
  // Ensures at least min_bytes remain in the evictable plan-cache arena; resets & bumps gen if needed.
  // Returns true if the cache arena was reset.
  bool ensure_hbm_cache_headroom(uint64_t min_bytes);

  // Allocate from transient scratch hbm_shared arena [size-32 MiB..size) (reset between dynamic plans).
  DirectHbmBlock alloc_hbm_scratch(uint64_t size, uint64_t align = 256);
  uint64_t hbm_scratch_free() const {
    return (hbm_arena_size_ > hbm_scratch_cur_) ? (hbm_arena_size_ - hbm_scratch_cur_) : 0;
  }
  uint64_t save_hbm_scratch() const { return hbm_scratch_cur_; }
  void restore_hbm_scratch(uint64_t mark) { hbm_scratch_cur_ = mark; }
  void reset_hbm_scratch() { hbm_scratch_cur_ = hbm_scratch_base_off_; }

  // Reusable device HBM data scratch pool (registered from PyTorch HPU tensor or synDeviceMalloc).
  void set_data_scratch_hbm(uint64_t addr, uint64_t bytes);
  uint64_t ensure_data_scratch_hbm(uint64_t min_bytes);

  // Allocate from host_shared pool (pinned, device-DMA accessible).
  DirectHostBlock alloc_host(uint64_t size, uint64_t align = 256);

  // Acquire cached atomic pinned host_shared staging block & persistent HBM plan slots for
  // DirectPrefixTransfer so fallback retries and repeated instantiations never leak host_shared.
  DirectHostBlock acquire_prefix_host_stage(uint64_t target_bytes,
                                            uint64_t min_bytes,
                                            uint64_t align = 4096);
  std::pair<DirectHbmBlock, DirectHbmBlock> acquire_prefix_plan_slots(
      uint64_t slot_bytes = 65536);
  std::pair<DirectHostBlock, DirectHostBlock> acquire_prefix_plan_host_slots(
      uint64_t per_slot_bytes = 65536);

  // Acquire reusable pinned host_shared staging buffer for MoE cnt_host D2H + async plan upload
  // + DirectChainSink zero-sync transient plan staging (allocated once per process).
  DirectHostBlock acquire_moe_host_stage(
      uint64_t min_bytes = 5ull * 1024ull * 1024ull + 262144ull + 4096ull);

  // Acquire reusable persistent HBM I/O block & double-buffered async staging slots for
  // DirectQwen4DecodeEngine so repeated instantiations never exhaust the 24 MiB persistent arena.
  DirectHbmBlock acquire_decode_io_block(uint64_t bytes = 6ull * 1024ull * 1024ull);
  std::pair<DirectHbmBlock, DirectHbmBlock> acquire_decode_async_slots(
      uint64_t slot_bytes = 256ull * 1024ull);
  DirectHostBlock acquire_decode_async_host_ring(uint64_t total_bytes);

  // Stage 3: 2 MiB THP Host RAM + Gaudi2 PMMU Zero-Copy Mapping (e.g., 19.07 GiB FP8 PLE -> 0 GiB HBM!).
  DirectHostBlock alloc_host_thp(uint64_t size);
  void free_host_thp(uint64_t dev_addr);

  // Load TPC machine code from an ELF (.o or .so) into HBM and return device address.
  // If symbol is empty, loads the full .text section (standard for single-kernel .o).
  uint64_t load_tpc_elf(const std::string& elf_path, const std::string& symbol = "");

  // Synchronous PDMA transfers via SCAL compute_media_scheduler (or debug memcpy fallback).
  void h2d_sync(uint64_t dst_dev, const void* src_host, uint64_t bytes);
  void d2h_sync(void* dst_host, uint64_t src_dev, uint64_t bytes);
  void d2d_sync(uint64_t dst_dev, uint64_t src_dev, uint64_t bytes);

  // Submit and execute a finalized DirectPlan (with optional wait timeout in us).
  void run_plan(const DirectPlan& plan, uint64_t timeout_us = 10000000ull);

  // Asynchronous single-plan submit + matching wait (for overlapping CPU plan build behind device op!).
  void submit_plan_async(const DirectPlan& plan);
  void wait_async(uint64_t timeout_us = 10000000ull);

  // Execute a sequence of finalized DirectPlans back-to-back with ZERO host
  // round-trips using on-device SM2 -> ARCFARM_0 scheduler fence chaining.
  void run_chain(const std::vector<const DirectPlan*>& plans,
                 uint64_t timeout_us = 10000000ull);

  // Asynchronous pipelined chain submission with optional in-stream pre-H2D and post-D2H PDMA.
  // Returns a monotonic host-fence ticket; call wait_fence_target(ticket) when results are needed.
  struct PdmaAsyncCopy {
    uint64_t src_dev;
    uint64_t dst_dev;
    uint32_t bytes;
  };
  uint64_t submit_chain_async(const std::vector<PdmaAsyncCopy>& pre_h2d,
                              const std::vector<const DirectPlan*>& plans,
                              const std::vector<PdmaAsyncCopy>& post_d2h);
  void wait_fence_target(uint64_t target, uint64_t timeout_us = 10000000ull);
  void wait_all_async(uint64_t timeout_us = 10000000ull);
  uint64_t hfc_submitted() const { return hfc_submitted_; }

  // Dedicated independent background SCAL PDMA D2H stream (vllm_direct1 + vllm_direct_fence1)
  // for overlapping L2 prefix checkpoint saves concurrently with foreground vllm_direct0 compute.
  bool has_bg_pdma_stream() const { return has_bg_pdma_stream_; }
  uint64_t submit_bg_pdma_d2h(const std::vector<PdmaAsyncCopy>& items);
  void wait_bg_pdma_target(uint64_t target, uint64_t timeout_us = 10000000ull);
  void wait_all_bg_pdma(uint64_t timeout_us = 10000000ull);

  // Utility: spin-wait on host fence counter for ultra-low latency (<1 us jitter).
  void wait_fence(uint64_t credits = 1, uint64_t timeout_us = 10000000ull);

  // Patch arbitrary 32-bit/64-bit values into HBM plan buffers via PDMA.
  void patch_u64(uint64_t dst_dev, uint64_t val);
  void patch_u32(uint64_t dst_dev, uint32_t val);

  // Low-level CCB emission helpers (used by DirectPlan & PDMA).
  struct LbwWrite {
    uint32_t lbu_addr;
    uint32_t data;
  };

 private:
  friend class DirectPlan;

  void init();
  void emit_ccb_align(size_t cmd_bytes);
  void emit_ccb_raw(const void* data, size_t bytes);
  void emit_lbw_writes(const std::vector<LbwWrite>& writes);
  void append_monitor_cached(
      std::vector<LbwWrite>& out, uint16_t mon_id, uint16_t sob_id,
      uint16_t target_val,
      const std::pair<uint64_t, uint32_t>* writes, size_t n_writes);
  void emit_update_recipe_base(uint64_t base0, uint8_t eng_mask);
  void emit_dispatch_ecb(uint8_t engine_group, uint32_t dyn_core_addr,
                         uint32_t static_off_chunks,
                         uint32_t static_eng_stride_chunks,
                         bool single_static_chunk);
  void emit_sched_fence_wait(uint8_t fence_id, uint8_t target);
  void emit_pdma_batch_to_sob(const std::vector<PdmaAsyncCopy>& items,
                              bool is_d2h, uint16_t sob_id,
                              bool signal_each_batch = false);
  void submit_ccb();
  void wait_all_async_unlocked(uint64_t timeout_us = 10000000ull);
  DirectHbmBlock alloc_hbm_unlocked(uint8_t alloc_mode, uint64_t size, uint64_t align);
  void pdma_h2d_from_stage_unlocked(uint64_t dst_dev, uint64_t bytes);

  struct MmeDiffKey {
    const MmeActivationDesc* prev;
    const MmeActivationDesc* cur;
    bool operator==(const MmeDiffKey& o) const { return prev == o.prev && cur == o.cur; }
  };
  struct MmeDiffKeyHash {
    size_t operator()(const MmeDiffKey& k) const {
      uint64_t a = reinterpret_cast<uintptr_t>(k.prev);
      uint64_t b = reinterpret_cast<uintptr_t>(k.cur);
      return static_cast<size_t>((a >> 4) ^ (b * 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2)));
    }
  };
  const std::vector<uint8_t>& get_mme_diff_qman(const MmeActivationDesc* prev,
                                                const MmeActivationDesc* cur);

  bool initialized_ = false;
  bool owns_syn_init_ = false;
  int fd_ = -1;
  scal_handle_t scal_ = nullptr;

  scal_stream_handle_t stream_ = nullptr;
  scal_stream_info_t stream_info_{};
  scal_host_fence_counter_handle_t hfc_ = nullptr;
  scal_host_fence_counter_info_t hfc_info_{};
  scal_so_pool_handle_t so_pool_ = nullptr;
  scal_so_pool_info so_info_{};
  scal_monitor_pool_handle_t mon_pool_ = nullptr;
  scal_monitor_pool_info mon_info_{};
  scal_core_handle_t sched_core_ = nullptr;
  scal_control_core_info_t sched_info_{};

  scal_pool_handle_t host_pool_ = nullptr;
  scal_pool_handle_t hbm_pool_ = nullptr;

  // CCB ring buffer in host_shared (2 MiB so multi-wave 256-expert chains never wrap within one submit).
  scal_buffer_handle_t ccb_buf_ = nullptr;
  scal_buffer_info_t ccb_info_{};
  uint32_t ccb_size_ = 2u * 1024u * 1024u;
  uint32_t ccb_pi_bytes_ = 0;

  // Host staging buffer in host_shared for PDMA.
  scal_buffer_handle_t stage_buf_ = nullptr;
  scal_buffer_info_t stage_info_{};
  uint64_t stage_size_ = 16ull * 1024ull * 1024ull;

  // Main HBM workspace in hbm_shared (up to 192 MiB: persistent + evictable plan cache + 32 MiB scratch).
  scal_buffer_handle_t hbm_arena_buf_ = nullptr;
  scal_buffer_info_t hbm_arena_info_{};
  uint64_t hbm_arena_size_ = 192ull * 1024ull * 1024ull;
  uint64_t hbm_persistent_limit_ = 48ull * 1024ull * 1024ull;
  uint64_t hbm_arena_cur_ = 0;
  uint64_t hbm_cache_base_off_ = 48ull * 1024ull * 1024ull;
  uint64_t hbm_cache_limit_ = 160ull * 1024ull * 1024ull;
  uint64_t hbm_cache_cur_ = 48ull * 1024ull * 1024ull;
  uint64_t hbm_cache_gen_ = 1;
  uint64_t hbm_scratch_base_off_ = 160ull * 1024ull * 1024ull;
  uint64_t hbm_scratch_cur_ = 160ull * 1024ull * 1024ull;

  uint64_t data_scratch_hbm_addr_ = 0;
  uint64_t data_scratch_hbm_size_ = 0;
  bool data_scratch_owned_ = false;

  // Tracked extra host allocations to free on shutdown.
  std::vector<scal_buffer_handle_t> extra_host_bufs_;
  DirectHostBlock prefix_host_stage_{};
  bool prefix_host_stage_maxed_ = false;
  DirectHbmBlock prefix_plan_slots_[2]{};
  DirectHostBlock prefix_plan_host_slots_[2]{};
  DirectHostBlock moe_host_stage_{};
  DirectHbmBlock decode_io_block_{};
  DirectHbmBlock decode_async_slots_[2]{};
  DirectHostBlock decode_async_host_ring_{};

  // Optional independent background PDMA D2H stream (vllm_direct1 + vllm_direct_fence1).
  bool has_bg_pdma_stream_ = false;
  scal_stream_handle_t bg_stream_ = nullptr;
  scal_stream_info_t bg_stream_info_{};
  scal_host_fence_counter_handle_t bg_hfc_ = nullptr;
  scal_host_fence_counter_info_t bg_hfc_info_{};
  scal_buffer_handle_t bg_ccb_buf_ = nullptr;
  scal_buffer_info_t bg_ccb_info_{};
  uint32_t bg_ccb_size_ = 64u * 1024u;
  uint32_t bg_ccb_pi_bytes_ = 0;
  uint64_t bg_hfc_expected_ = 0;
  uint64_t bg_hfc_submitted_ = 0;
  std::mutex bg_mu_;
  struct ThpHostMapping {
    void* mmap_raw = nullptr;
    uint64_t mmap_len = 0;
    void* aligned_ptr = nullptr;
    uint64_t dev_addr = 0;
    uint64_t mapped_bytes = 0;
  };
  std::vector<ThpHostMapping> thp_mappings_;

  uint64_t hfc_expected_ = 0;
  uint64_t hfc_submitted_ = 0;
  bool recipe_base_dirty_ = true;

  // Host-side SM2 Monitor Config Cache (mon_rearm_only): skips PAY_ADDRL/H/DATA/MON_CONFIG
  // whenever a monitor slot already holds the exact target configuration, emitting only MON_ARM!
  struct MonSlotState {
    uint64_t addr = 0;
    uint32_t data = 0;
    uint32_t cfg = 0;
    bool valid = false;
  };
  std::array<MonSlotState, 2048> mon_cache_{};
  std::vector<LbwWrite> lbw_scratch_;

  SramArena sram_;
  MmeDescCache mme_cache_;
  std::unordered_map<MmeDiffKey, std::vector<uint8_t>, MmeDiffKeyHash> mme_diff_cache_;
  std::mutex mme_diff_mu_;
  std::unordered_map<std::string, uint64_t> loaded_kernels_;
  std::mutex mu_;
};

// Unified 3-Engine (5xEDMA || 2xMME || 24xTPC) execution plan with automatic
// SM2 SOB/Monitor dependency wiring.
class DirectPlan {
 public:
  explicit DirectPlan(DirectRuntime& rt, std::string name = "plan");

  // Reset a plan for zero-allocation reuse (retains all internal buffer capacities!).
  void reset(const char* new_name = nullptr);

  // Pre-reserve internal QMAN/monitor buffers to avoid heap reallocations during dynamic plan build.
  void reserve_hint(size_t mme_bytes_per_eng, size_t tpc_blob_bytes,
                    size_t edma_bytes_per_eng = 4096, size_t num_monitors = 256);

  // --- 5xEDMA Engine Group (SCAL_EDMA_COMPUTE_GROUP) ---
  // Splits a contiguous copy/memset evenly across up to 5 EDMA engines (~950 GB/s).
  SyncToken add_edma_copy(uint64_t src_addr, uint64_t dst_addr, uint64_t bytes,
                          const std::vector<SyncToken>& waits = {},
                          uint32_t num_engines = kNumEdmaEngines);

  SyncToken add_edma_memset(uint64_t dst_addr, uint64_t fill_pattern64,
                            uint64_t bytes,
                            const std::vector<SyncToken>& waits = {},
                            uint32_t num_engines = kNumEdmaEngines);

  // Explicit batch of independent copies distributed round-robin across 5 EDMA engines.
  SyncToken add_edma_batch(const std::vector<EdmaCopyItem>& items,
                           const std::vector<SyncToken>& waits = {});

  // Zero-alloc pre-partitioned per-engine EDMA batch (exact 5-EDMA byte balance, no sort/heap alloc).
  SyncToken add_edma_per_engine(
      const std::array<std::vector<EdmaCopyItem>, kNumEdmaEngines>& per_eng,
      const std::vector<SyncToken>& waits = {});

  // --- 2xMME Engine Group (SCAL_MME_COMPUTE_GROUP) ---
  // Adds a 2-engine MME GEMM using the cached/compiled MmeGemmProgram.
  SyncToken add_mme_gemm(const MmeShapeKey& shape, uint64_t a_addr,
                         uint64_t b_addr, uint64_t c0_addr,
                         uint64_t c1_addr = 0,
                         const std::vector<SyncToken>& waits = {});

  struct MmeGemmItem {
    MmeShapeKey shape;
    uint64_t a_addr = 0;
    uint64_t b_addr = 0;
    uint64_t c0_addr = 0;
    uint64_t c1_addr = 0;
  };

  struct MmeGemmProgItem {
    const MmeGemmProgram* prog = nullptr;
    uint64_t a_addr = 0;
    uint64_t b_addr = 0;
    uint64_t c0_addr = 0;
    uint64_t c1_addr = 0;
  };

  // Adds a sequence of MME GEMMs sharing ONE completion SOB and ONE wait fence!
  SyncToken add_mme_gemm_batch(const std::vector<MmeGemmItem>& items,
                               const std::vector<SyncToken>& waits = {});

  // Zero-lookup overload taking pre-cached MmeGemmProgram pointers directly.
  SyncToken add_mme_gemm_batch_progs(const std::vector<MmeGemmProgItem>& items,
                                     const std::vector<SyncToken>& waits = {});

  // --- 24xTPC Engine Group (SCAL_TPC_COMPUTE_GROUP) ---
  // Dispatches a TPC kernel across up to 24 TPCs.
  SyncToken add_tpc_grid(const TpcKernelLaunch& launch,
                         const std::vector<SyncToken>& waits = {});

  // Mark terminal SyncTokens (defaults to all emitted SyncTokens if not called).
  void set_terminals(const std::vector<SyncToken>& terms) { terminals_ = terms; }

  enum class AllocMode : uint8_t { PERSISTENT = 0, TRANSIENT = 1, CACHE = 2 };

  // Pack QMAN streams, Static/Dynamic ECBs, and SM2 monitor setups into HBM.
  // If transient=true, allocates plan HBM from the resettable scratch arena.
  void finalize(bool transient = false);
  void finalize_mode(AllocMode mode);
  // Split finalize for CPU/device overlap: build ECB+QMAN directly into stage buffer (0 SCAL/PDMA calls),
  // then upload_staged() after the preceding async device plan completes!
  void finalize_to_stage(AllocMode mode);
  void upload_staged();

  // Batch-finalize multiple plans into ONE contiguous HBM upload (1 PDMA round-trip!).
  static void finalize_batch(DirectRuntime& rt,
                             const std::vector<DirectPlan*>& plans,
                             bool transient = false);
  static void finalize_batch_mode(DirectRuntime& rt,
                                  const std::vector<DirectPlan*>& plans,
                                  AllocMode mode);
  // Async zero-sync batch finalize: packs & patches plans against pre-allocated HBM block `dst_hbm`
  // into pinned host staging buffer `(host_stage, host_stage_dev)` (0 PDMA calls!) and returns the
  // PdmaAsyncCopy descriptor to be submitted in-stream via DirectRuntime::submit_chain_async.
  static DirectRuntime::PdmaAsyncCopy finalize_batch_to_slot(
      const std::vector<DirectPlan*>& plans,
      const DirectHbmBlock& dst_hbm,
      void* host_stage, uint64_t host_stage_dev, size_t max_bytes);

  bool is_finalized() const { return finalized_; }
  const std::string& name() const { return name_; }
  uint32_t num_sobs_used() const { return next_sob_off_; }
  uint32_t num_monitors_used() const { return next_mon_off_; }
  void set_sob_base_offset(uint16_t off) { next_sob_off_ = off; }
  void set_monitor_base_offset(uint16_t off) { next_mon_off_ = off; }

  // Convenience shortcut: rt_.run_plan(*this).
  void run(uint64_t timeout_us = 10000000ull) const { rt_.run_plan(*this, timeout_us); }

 private:
  friend class DirectRuntime;

  struct MonitorSetup {
    uint16_t mon_id;       // First monitor ID in SM2 (consumes num_writes consecutive slots)
    uint16_t sob_id;       // SM2 SOB watched
    uint16_t target_val;   // Fires when SOB >= target_val
    uint8_t num_writes = 0;
    std::array<std::pair<uint64_t, uint32_t>, 4> writes{};  // (64-bit target addr, 32-bit payload), 1..4
  };

  uint16_t alloc_sob();
  uint16_t alloc_monitors(uint16_t count);
  uint16_t alloc_special_monitor();
  // Arm SM2 monitors for waits routed to producer-dedicated FENCE2/FENCE3 and return (n_f2, n_f3).
  std::pair<uint8_t, uint8_t> arm_wait_monitors(
      const std::vector<SyncToken>& waits, ProducerGroup consumer_group,
      const uint64_t* fence2_addrs,
      const uint64_t* fence3_addrs,
      const uint32_t* active_engs, size_t n_active);
  void wire_waits_to_engines(const std::vector<SyncToken>& waits,
                             ProducerGroup consumer_group,
                             const uint64_t* fence2_addrs,
                             const uint64_t* fence3_addrs,
                             std::vector<std::vector<uint8_t>>& eng_qman,
                             const uint32_t* active_engs, size_t n_active);
  SyncToken add_edma_uniform(uint64_t src_or_pat, uint64_t dst_addr,
                             uint64_t bytes, bool is_memset,
                             const std::vector<SyncToken>& waits,
                             uint32_t num_engines);

  static void append_u32(std::vector<uint8_t>& buf, uint32_t v);
  static void append_u64(std::vector<uint8_t>& buf, uint64_t v);
  static void emit_fence(std::vector<uint8_t>& buf, uint8_t fence_id,
                         uint8_t count);
  static void emit_wreg32(std::vector<uint8_t>& buf, uint16_t reg, uint32_t val,
                          bool eb = false, bool swtc = false, bool mb = true);
  static void emit_wreg_bulk(std::vector<uint8_t>& buf, uint16_t reg,
                             const uint32_t* words, size_t n_words,
                             bool eb = false, bool swtc = false, bool mb = true);
  static void emit_msg_long(std::vector<uint8_t>& buf, uint64_t addr,
                            uint32_t val, bool eb = false, bool swtc = false,
                            bool mb = true);
  static void emit_lin_dma(std::vector<uint8_t>& buf, uint64_t src,
                           uint64_t dst, uint32_t bytes, bool is_memset,
                           bool wrcomp = false, bool eb = false,
                           bool swtc = false, bool mb = false);
  static void emit_nop(std::vector<uint8_t>& buf, bool eb = true,
                       bool swtc = false, bool mb = true);

  struct TpcCmdRef {
    uint8_t cpu_index;            // 0..23 or CPU_INDEX_ALL (0xFE)
    uint32_t off;
    uint32_t len;
  };

  struct BuiltPlanImage {
    std::vector<uint8_t> hbm_img;
    std::vector<std::pair<size_t, size_t>> fixups;  // (img_off, rel_qman_off)
    struct GroupRel {
      bool active = false;
      uint8_t engine_group = 0;
      size_t dyn_rel_off = 0;
      size_t static_rel_off = 0;
      size_t static_size = 0;
    };
    std::array<GroupRel, 3> rel_ecbs{};
  };

  BuiltPlanImage build_image_locked();
  void commit_image_locked(const BuiltPlanImage& built,
                           const DirectHbmBlock& blk,
                           std::vector<uint8_t>& img_mut);

  struct GroupEcbLayout {
    bool active = false;
    uint8_t engine_group = 0;
    uint32_t dyn_core_addr = 0;
    uint32_t static_off_chunks = 0;
    uint32_t static_eng_stride_chunks = 0;
    bool single_static_chunk = true;
  };
  friend struct DirectChainSink;

  DirectRuntime& rt_;
  std::string name_;
  bool finalized_ = false;

  // Per-engine raw QMAN static packet buffers (MME/EDMA) & flat broadcast/per-core TPC blob:
  std::vector<std::vector<uint8_t>> mme_qman_;   // [2]
  std::vector<uint8_t> tpc_qman_blob_;           // Single flat QMAN buffer (zero per-core heap allocs!)
  std::vector<TpcCmdRef> tpc_cmd_refs_;          // Ordered CPU_INDEX_ALL + per-core slices into blob
  std::vector<std::vector<uint8_t>> edma_qman_;  // [5]

  // Cached last MME activation & sync words per engine for O(1) pre-baked diff-encoding!
  std::array<bool, kNumMmeEngines> mme_has_prev_{false, false};
  std::array<const MmeActivationDesc*, kNumMmeEngines> mme_prev_act_{nullptr, nullptr};
  std::array<std::array<uint32_t, 3>, kNumMmeEngines> mme_prev_so_{};

  // Reusable scratch buffers for zero-alloc direct-to-staging finalize_mode().
  struct StaticChunkEntry {
    uint8_t cpu_index;
    size_t rel_off;
    size_t chunk_bytes;
  };
  std::array<std::vector<StaticChunkEntry>, 3> fin_chunks_{};
  std::vector<std::pair<size_t, size_t>> fin_fixups_;
  std::vector<uint8_t> fin_st_ecb_;

  uint16_t next_sob_off_ = 0;
  uint16_t next_mon_off_ = 0;
  uint16_t next_special_mon_off_ = 0;  // Allocated downward from top 32 reserved special-payload monitors
  std::vector<uint16_t> used_sobs_;
  std::vector<SyncToken> all_tokens_;
  std::vector<SyncToken> terminals_;
  std::vector<MonitorSetup> monitors_;
  std::vector<MonitorSetup> special_monitors_;

  // Finalized device memory:
  DirectHbmBlock hbm_block_{};
  size_t staged_bytes_ = 0;
  std::array<GroupEcbLayout, 3> groups_{};  // 0=MME, 1=TPC, 2=EDMA
  uint8_t active_eng_mask_ = 0;             // bit0=MME, bit1=TPC, bit2=EDMA
  uint16_t done_sob_ = 0;                   // Aggregated completion SOB for the whole plan
  uint16_t done_count_ = 0;
};

// Collector for zero-drain cross-module / cross-layer DirectPlan chaining via submit_chain_async().
// Manages linear transient HBM scratch growth and safe pre-eviction draining so queued ECBs are
// never overwritten mid-chain.
struct DirectChainSink {
  DirectRuntime* rt = nullptr;
  uint64_t hbm_scratch_mark = 0;
  size_t host_stage_cur = 0;
  std::vector<DirectRuntime::PdmaAsyncCopy> pre_h2d;
  std::vector<const DirectPlan*> plans;
  std::vector<std::unique_ptr<DirectPlan>> owned_transient;

  void reset_after_drain() {
    plans.clear();
    pre_h2d.clear();
    owned_transient.clear();
    host_stage_cur = 0;
    if (rt) rt->restore_hbm_scratch(hbm_scratch_mark);
  }

  void flush_and_wait() {
    if (!rt) return;
    if (plans.empty()) {
      rt->wait_all_async();
      reset_after_drain();
      return;
    }
    uint64_t tk = rt->submit_chain_async(pre_h2d, plans, {});
    rt->wait_fence_target(tk);
    reset_after_drain();
  }

  void ensure_transient_headroom(uint64_t need_bytes = 2ull * 1024ull * 1024ull) {
    if (rt && rt->hbm_scratch_free() < need_bytes) {
      flush_and_wait();
    }
  }

  bool ensure_cache_headroom_safe(uint64_t min_bytes) {
    if (!rt) return false;
    if (rt->hbm_cache_free() < min_bytes) {
      flush_and_wait();
    }
    return rt->ensure_hbm_cache_headroom(min_bytes);
  }

  void push_cached(const DirectPlan* p) { plans.push_back(p); }

  void push_cached_chain(const std::vector<const DirectPlan*>& ps) {
    plans.insert(plans.end(), ps.begin(), ps.end());
  }

  void push_transient(std::unique_ptr<DirectPlan> p) {
    plans.push_back(p.get());
    owned_transient.push_back(std::move(p));
  }

  // Zero-sync async transient plan finalization: packs into dedicated [4MiB+132KiB .. 5MiB+132KiB)
  // pinned host_shared ring + linear hbm_scratch without calling h2d_sync/wait_all_async(),
  // allowing CPU to build QSA/PLE/tail plans concurrently while Gaudi2 executes MoE!
  void finalize_and_push_transient_batch(std::vector<std::unique_ptr<DirectPlan>>& batch);
  void finalize_and_push_transient(std::unique_ptr<DirectPlan> p) {
    std::vector<std::unique_ptr<DirectPlan>> one;
    one.push_back(std::move(p));
    finalize_and_push_transient_batch(one);
  }
};

}  // namespace vllm_direct
