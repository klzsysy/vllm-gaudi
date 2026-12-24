// SPDX-License-Identifier: Apache-2.0
// Gaudi2 Direct 5xEDMA + 3-Stage Pipelined SCAL PDMA + Async Background D2H Prefix Transfer Engine.
// Supports:
//   - L1 HBM <-> HBM KV block copies & recurrent state checkpoints via 5xEDMA (~813 GiB/s)
//   - L2 Host RAM <-> HBM KV blocks & recurrent state checkpoints via true 3-stage
//     2x8 MiB HBM ping-pong + zero-sync finalize_batch_to_slot + SCAL PDMA (~10+ GiB/s)
//   - Non-blocking background C++ D2H save thread over dedicated vllm_direct1 PDMA_RX stream
//   - Lazy 2 MiB-aligned THP-friendly L2 Host RAM slab allocation bounded by configurable budget
//   - TODO(Phase13-P1-L3): Optional NVMe O_DIRECT cold tier extension point.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "direct_runtime.hpp"

namespace vllm_direct {

struct PrefixTensorDesc {
  uint64_t base_addr = 0;         // Device HBM base address of layer tensor
  uint64_t row_stride_bytes = 0;  // Byte stride between consecutive 128-tok kernel blocks
  uint32_t row_bytes = 0;         // Active contiguous bytes per 128-tok kernel block
  uint32_t num_rows = 0;          // Optional upper-bound row count (0 => unchecked upper bound)
};

struct DirectPrefixStats {
  uint64_t l2_budget_bytes = 0;
  uint64_t l2_alloc_bytes = 0;
  uint32_t l2_kv_slots_alloc = 0;
  uint32_t l2_ckpt_slots_alloc = 0;
  uint64_t total_edma_bytes = 0;
  uint64_t total_h2d_bytes = 0;
  uint64_t total_d2h_bytes = 0;
  double total_load_ms = 0.0;
  double total_save_ms = 0.0;
};

class DirectPrefixTransfer {
 public:
  DirectPrefixTransfer(DirectRuntime& rt,
                       uint64_t hbm_stage_addr,
                       uint64_t hbm_stage_bytes,
                       std::vector<PrefixTensorDesc> kv_tensors,
                       uint32_t l2_max_kv_slots,
                       uint32_t l2_max_ckpt_slots,
                       uint64_t ckpt_total_bytes);
  ~DirectPrefixTransfer();

  DirectPrefixTransfer(const DirectPrefixTransfer&) = delete;
  DirectPrefixTransfer& operator=(const DirectPrefixTransfer&) = delete;

  uint64_t packed_kv_block_bytes() const { return packed_kv_block_bytes_; }
  uint64_t ckpt_total_bytes() const { return ckpt_total_bytes_; }
  uint32_t l2_max_kv_slots() const { return l2_max_kv_slots_; }
  uint32_t l2_max_ckpt_slots() const { return l2_max_ckpt_slots_; }
  uint32_t blocks_per_wave() const { return blocks_per_wave_; }

  // L1 HBM -> HBM KV block copy across all registered QSA layer tensors (5xEDMA).
  // Coalesces adjacent (src_kblk, dst_kblk) runs for near-peak HBM bandwidth.
  double edma_copy_kv_blocks(const std::vector<int32_t>& src_kblks,
                             const std::vector<int32_t>& dst_kblks);

  // Generic HBM <-> HBM slice copy (e.g., 84 recurrent state slices = ~61.6 MiB).
  double edma_copy_slices(const std::vector<uint64_t>& src_addrs,
                          const std::vector<uint64_t>& dst_addrs,
                          const std::vector<uint32_t>& byte_sizes);

  // Synchronous L2 Host RAM Save (3-stage 2x8 MiB HBM ping-pong + zero-sync plan upload).
  double l2_save_kv_blocks(const std::vector<int32_t>& src_kblks,
                           const std::vector<int32_t>& dst_l2_slots);

  // Synchronous L2 Host RAM Load (3-stage CPU memcpy || SCAL PDMA H2D || 5xEDMA scatter).
  double l2_load_kv_blocks(const std::vector<int32_t>& src_l2_slots,
                           const std::vector<int32_t>& dst_kblks);

  // Synchronous L2 Recurrent State Save/Load (~61.6 MiB packed across 30L GDN + 11L QSA + 1L PLE).
  double l2_save_recurrent(const std::vector<uint64_t>& src_addrs,
                           const std::vector<uint32_t>& byte_sizes,
                           int32_t dst_l2_ckpt_slot);

  double l2_load_recurrent(int32_t src_l2_ckpt_slot,
                           const std::vector<uint64_t>& dst_addrs,
                           const std::vector<uint32_t>& byte_sizes);

  // Non-blocking background L2 Save over dedicated vllm_direct1 SCAL PDMA_RX stream:
  //   - src_rec_addrs / rec_byte_sizes: recurrent slices (ignored if dst_l2_ckpt_slot < 0)
  //   - src_kblks / dst_l2_slots: deduplicated new KV blocks to persist to L2 slabs
  void enqueue_l2_save_async(int64_t entry_id,
                             const std::vector<uint64_t>& src_rec_addrs,
                             const std::vector<uint32_t>& rec_byte_sizes,
                             int32_t dst_l2_ckpt_slot,
                             const std::vector<int32_t>& src_kblks,
                             const std::vector<int32_t>& dst_l2_slots);

  // Non-blocking poll returning (completed_entry_ids, accumulated_bg_save_ms_delta).
  std::pair<std::vector<int64_t>, double> poll_completed_l2_saves();

  // Non-blocking poll returning entry IDs whose background async L2 save failed.
  std::vector<int64_t> poll_failed_l2_saves();

  // Pure barrier draining all queued/in-flight background L2 saves (does NOT consume completed IDs).
  void wait_all_async_saves();

  uint32_t num_inflight_async_saves() const;
  uint32_t num_pmmu_mapped_slabs() const;
  uint32_t num_host_slabs() const;

  DirectPrefixStats stats() const;

 private:
  static constexpr uint32_t kKvSlabSlots = 64;
  static constexpr uint32_t kCkptSlabSlots = 2;
  static constexpr size_t kMaxEdmaItemsPerWave = 2048;
  static constexpr uint64_t kPlanStageBytes = 64ull * 1024ull;

  struct L2HostSlab {
    void* mmap_raw = nullptr;
    size_t mmap_len = 0;
    uint8_t* host_ptr = nullptr;
    uint64_t dev_addr = 0;
    uint64_t mapped_bytes = 0;
  };

  struct L2SlotRef {
    uint8_t* host_ptr = nullptr;
    uint64_t dev_addr = 0;
    uint64_t mapping_id = 0;  // Parent slab base dev_addr (0 if unmapped)
  };

  struct AsyncSaveJob {
    int64_t entry_id = 0;
    std::vector<uint64_t> src_rec_addrs;
    std::vector<uint32_t> rec_byte_sizes;
    int32_t dst_l2_ckpt_slot = -1;
    std::vector<int32_t> src_kblks;
    std::vector<int32_t> dst_l2_slots;
  };

  void validate_kblk(int32_t kblk, const char* caller) const;
  void validate_l2_kv_slot(int32_t slot, const char* caller) const;
  void validate_l2_ckpt_slot(int32_t slot, const char* caller) const;

  L2HostSlab alloc_l2_slab(size_t raw_bytes);
  void free_l2_slab_unlocked(L2HostSlab& slab) const;
  void ensure_fallback_host_stage();

  L2SlotRef ensure_l2_kv_slot(uint32_t slot);
  L2SlotRef get_l2_kv_slot_const(uint32_t slot) const;
  L2SlotRef ensure_l2_ckpt_slot(uint32_t slot);
  L2SlotRef get_l2_ckpt_slot_const(uint32_t slot) const;

  void build_and_run_edma_wave(const std::vector<EdmaCopyItem>& items);
  void start_bg_thread_if_needed_locked();
  void bg_worker_loop();
  double run_bg_save_job(const AsyncSaveJob& job);

  DirectRuntime& rt_;
  uint64_t hbm_stage_addr_ = 0;
  uint64_t hbm_stage_bytes_ = 0;
  std::vector<PrefixTensorDesc> kv_tensors_;
  std::vector<uint64_t> kv_tensor_offsets_;
  uint32_t max_kblks_ = 0;
  uint64_t packed_kv_block_bytes_ = 0;
  uint64_t ckpt_total_bytes_ = 0;
  uint32_t l2_max_kv_slots_ = 0;
  uint32_t l2_max_ckpt_slots_ = 0;
  bool l2_enabled_ = false;
  bool pmmu_enabled_ = true;
  std::atomic<bool> pmmu_fallback_logged_{false};

  // Foreground 3-stage ping-pong buffers (2 HBM banks + 2 tiny 64 KiB Host plan banks + 2 HBM plan slots).
  uint32_t num_fg_banks_ = 1;
  uint64_t hbm_bank_addr_[2]{0, 0};
  uint64_t hbm_bank_bytes_ = 0;
  uint32_t blocks_per_wave_ = 0;
  DirectHostBlock fg_host_plan_[2]{};
  DirectHbmBlock wave_plan_hbm_[2]{};
  DirectPlan wave_plan_[2];

  // Lazily allocated fallback SCAL host_shared staging banks (only touched if a slab has dev_addr == 0).
  mutable std::mutex fallback_stage_mu_;
  std::atomic<bool> fallback_stage_ready_{false};
  bool fallback_banks_shared_ = false;
  DirectHostBlock fg_host_data_[2]{};
  DirectHostBlock bg_host_data_[2]{};
  uint64_t host_bank_bytes_ = 0;
  uint64_t bg_bank_bytes_ = 0;
  uint32_t bg_blocks_per_wave_ = 0;

  // Lazy 2 MiB THP + Gaudi2 PMMU zero-copy L2 Host RAM slab storage (allocated on first write).
  mutable std::mutex slab_mu_;
  std::vector<L2HostSlab> l2_kv_slabs_;
  std::vector<L2HostSlab> l2_ckpt_slabs_;
  uint32_t kv_slabs_alloc_ = 0;
  uint32_t ckpt_slabs_alloc_ = 0;
  uint32_t pmmu_mapped_slabs_ = 0;

  // Background async D2H save thread state.
  mutable std::mutex bg_q_mu_;
  std::condition_variable bg_cv_;
  std::condition_variable bg_done_cv_;
  std::deque<AsyncSaveJob> bg_pending_;
  std::vector<int64_t> bg_completed_ids_;
  std::vector<int64_t> bg_failed_ids_;
  double bg_unreported_save_ms_ = 0.0;
  uint32_t bg_inflight_count_ = 0;
  bool bg_thread_started_ = false;
  bool bg_stop_ = false;
  std::thread bg_thread_;

  // Reusable foreground DirectPlan for L1 EDMA copies.
  DirectPlan edma_plan_;

  mutable std::mutex stats_mu_;
  uint64_t total_edma_bytes_ = 0;
  uint64_t total_h2d_bytes_ = 0;
  uint64_t total_d2h_bytes_ = 0;
  double total_load_ms_ = 0.0;
  double total_save_ms_ = 0.0;
};

}  // namespace vllm_direct
