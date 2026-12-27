// SPDX-License-Identifier: Apache-2.0
// Pybind11 bridge for Gaudi2 Direct 3-Engine (5xEDMA || 2xMME || 24xTPC) + SRAM runtime.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "direct_fp8_dense.hpp"
#include "direct_gdn_prefill.hpp"
#include "direct_moe_prefill.hpp"
#include "direct_qsa_prefill.hpp"
#include "direct_prefix_xfer.hpp"
#include "direct_qwen4_decode.hpp"
#include "direct_qwen4_prefill.hpp"
#include "direct_runtime.hpp"

namespace py = pybind11;
using namespace vllm_direct;

PYBIND11_MODULE(_vllm_qwen4_direct, m) {
  m.doc() = "Intel Gaudi2 Direct 3-Engine (5xEDMA || 2xMME || 24xTPC) + 48 MiB SRAM runtime";

  py::enum_<MmeDtype>(m, "MmeDtype")
      .value("FP8_E4M3", MmeDtype::FP8_E4M3)
      .value("BF16", MmeDtype::BF16)
      .value("FP32", MmeDtype::FP32);

  py::enum_<TpcDtype>(m, "TpcDtype")
      .value("FP32", TpcDtype::FP32)
      .value("BF16", TpcDtype::BF16)
      .value("INT32", TpcDtype::INT32)
      .value("INT16", TpcDtype::INT16)
      .value("INT8", TpcDtype::INT8)
      .value("UINT8", TpcDtype::UINT8)
      .value("BOOL", TpcDtype::BOOL)
      .value("FP16", TpcDtype::FP16)
      .value("UINT16", TpcDtype::UINT16)
      .value("UINT32", TpcDtype::UINT32)
      .value("FP8_143", TpcDtype::FP8_143)
      .value("FP8_152", TpcDtype::FP8_152);

  py::class_<MmeShapeKey>(m, "MmeShapeKey")
      .def(py::init<>())
      .def(py::init([](uint32_t M, uint32_t K, uint32_t N, MmeDtype in_dt,
                       MmeDtype out_dt, bool trans_a, bool trans_b,
                       uint8_t bias_a, uint8_t bias_b, uint32_t batch) {
             MmeShapeKey k;
             k.M = M;
             k.K = K;
             k.N = N;
             k.in_dtype = in_dt;
             k.out_dtype = out_dt;
             k.trans_a = trans_a;
             k.trans_b = trans_b;
             k.fp8_bias_a = bias_a;
             k.fp8_bias_b = bias_b;
             k.batch = batch;
             return k;
           }),
           py::arg("M"), py::arg("K"), py::arg("N"),
           py::arg("in_dtype") = MmeDtype::FP8_E4M3,
           py::arg("out_dtype") = MmeDtype::BF16, py::arg("trans_a") = false,
           py::arg("trans_b") = false, py::arg("fp8_bias_a") = 7,
           py::arg("fp8_bias_b") = 7, py::arg("batch") = 1)
      .def_readwrite("M", &MmeShapeKey::M)
      .def_readwrite("K", &MmeShapeKey::K)
      .def_readwrite("N", &MmeShapeKey::N)
      .def_readwrite("batch", &MmeShapeKey::batch)
      .def_readwrite("in_dtype", &MmeShapeKey::in_dtype)
      .def_readwrite("out_dtype", &MmeShapeKey::out_dtype)
      .def_readwrite("trans_a", &MmeShapeKey::trans_a)
      .def_readwrite("trans_b", &MmeShapeKey::trans_b)
      .def("cache_name", &MmeShapeKey::cache_name);

  py::class_<SyncToken>(m, "SyncToken")
      .def(py::init<>())
      .def_readonly("sob_id", &SyncToken::sob_id)
      .def_readonly("count", &SyncToken::count)
      .def("valid", &SyncToken::valid);

  py::class_<TpcTensorSpec>(m, "TpcTensorSpec")
      .def(py::init<>())
      .def(py::init([](uint64_t addr, TpcDtype dtype,
                       std::vector<uint32_t> sizes,
                       std::vector<uint32_t> strides, uint32_t pad_val,
                       bool l0cd) {
             TpcTensorSpec s;
             s.addr = addr;
             s.dtype = dtype;
             s.ndims = static_cast<uint8_t>(std::min<size_t>(5, sizes.size()));
             for (size_t i = 0; i < s.ndims; ++i) s.sizes[i] = sizes[i];
             for (size_t i = 0; i < std::min<size_t>(5, strides.size()); ++i)
               s.strides[i] = strides[i];
             s.padding_value = pad_val;
             s.l0cd = l0cd;
             return s;
           }),
           py::arg("addr"), py::arg("dtype"), py::arg("sizes"),
           py::arg("strides") = std::vector<uint32_t>{},
           py::arg("padding_value") = 0, py::arg("l0cd") = false)
      .def_readwrite("addr", &TpcTensorSpec::addr)
      .def_readwrite("dtype", &TpcTensorSpec::dtype);

  py::class_<TpcKernelLaunch>(m, "TpcKernelLaunch")
      .def(py::init<>())
      .def_readwrite("kernel_addr", &TpcKernelLaunch::kernel_addr)
      .def_readwrite("tensors", &TpcKernelLaunch::tensors)
      .def_readwrite("srfs", &TpcKernelLaunch::srfs)
      .def_readwrite("grid_size", &TpcKernelLaunch::grid_size)
      .def_readwrite("num_cores", &TpcKernelLaunch::num_cores)
      .def_readwrite("split_dim", &TpcKernelLaunch::split_dim)
      .def_readwrite("small_vlm", &TpcKernelLaunch::small_vlm)
      .def_readwrite("tpc_cmd_flags", &TpcKernelLaunch::tpc_cmd_flags);

  py::class_<EdmaCopyItem>(m, "EdmaCopyItem")
      .def(py::init<>())
      .def(py::init([](uint64_t src, uint64_t dst, uint32_t bytes,
                       bool is_memset) {
             return EdmaCopyItem{src, dst, bytes, is_memset};
           }),
           py::arg("src_addr"), py::arg("dst_addr"), py::arg("bytes"),
           py::arg("is_memset") = false)
      .def_readwrite("src_addr", &EdmaCopyItem::src_addr)
      .def_readwrite("dst_addr", &EdmaCopyItem::dst_addr)
      .def_readwrite("bytes", &EdmaCopyItem::bytes)
      .def_readwrite("is_memset", &EdmaCopyItem::is_memset);

  py::class_<SramArena>(m, "SramArena")
      .def("base", &SramArena::base)
      .def("usable", &SramArena::usable)
      .def("scratch_used", &SramArena::scratch_used)
      .def("scratch_free", &SramArena::scratch_free)
      .def("pinned_bytes", &SramArena::pinned_bytes)
      .def("pinned_base", &SramArena::pinned_base)
      .def("alloc", &SramArena::alloc, py::arg("bytes"), py::arg("align") = 256)
      .def("alloc_pinned", &SramArena::alloc_pinned, py::arg("bytes"),
           py::arg("align") = 256)
      .def("save", &SramArena::save)
      .def("restore", &SramArena::restore)
      .def("reset_scratch", &SramArena::reset_scratch)
      .def("reset_all", &SramArena::reset_all);

  py::class_<DirectRuntime, std::shared_ptr<DirectRuntime>>(m, "DirectRuntime")
      .def_static("instance", &DirectRuntime::instance)
      .def("is_initialized", &DirectRuntime::is_initialized)
      .def("device_fd", &DirectRuntime::device_fd)
      .def("sram_base", &DirectRuntime::sram_base)
      .def("sram_usable", &DirectRuntime::sram_usable)
      .def("sram", &DirectRuntime::sram, py::return_value_policy::reference_internal)
      .def("hbm_arena_base_dev", &DirectRuntime::hbm_arena_base_dev)
      .def("hbm_arena_free", &DirectRuntime::hbm_arena_free)
      .def("set_data_scratch_hbm", &DirectRuntime::set_data_scratch_hbm,
           py::arg("addr"), py::arg("bytes"))
      .def("alloc_host_thp",
           [](DirectRuntime& rt, uint64_t bytes) {
             DirectHostBlock b = rt.alloc_host_thp(bytes);
             return py::make_tuple(reinterpret_cast<uint64_t>(b.host_ptr),
                                   b.dev_addr, b.size);
           },
           py::arg("bytes"))
      .def("free_host_thp", &DirectRuntime::free_host_thp, py::arg("dev_addr"))
      .def("sob_pool_base", &DirectRuntime::sob_pool_base)
      .def("sob_pool_size", &DirectRuntime::sob_pool_size)
      .def("mon_pool_base", &DirectRuntime::mon_pool_base)
      .def("mon_pool_size", &DirectRuntime::mon_pool_size)
      .def("set_mme_cache_dir",
           [](DirectRuntime& rt, const std::string& dir) {
             rt.mme_cache().set_cache_dir(dir);
           })
      .def("set_mme_helper_bin",
           [](DirectRuntime& rt, const std::string& bin) {
             rt.mme_cache().set_helper_bin(bin);
           })
      .def("get_mme_num_acts",
           [](DirectRuntime& rt, const MmeShapeKey& key) {
             const auto& p = rt.mme_cache().get(key);
             return std::make_pair(p.eng_acts[0].size(), p.eng_acts[1].size());
           })
      .def("load_tpc_elf", &DirectRuntime::load_tpc_elf, py::arg("elf_path"),
           py::arg("symbol") = "")
      .def("h2d_bytes",
           [](DirectRuntime& rt, uint64_t dst_dev, py::bytes data) {
             py::buffer_info bi(py::buffer(data).request());
             rt.h2d_sync(dst_dev, bi.ptr, static_cast<uint64_t>(bi.size));
           })
      .def("d2h_bytes",
           [](DirectRuntime& rt, uint64_t src_dev, uint64_t bytes) {
             std::string out(bytes, '\0');
             rt.d2h_sync(out.data(), src_dev, bytes);
             return py::bytes(out);
           })
      .def("run_plan", &DirectRuntime::run_plan, py::arg("plan"),
           py::arg("timeout_us") = 10000000ull)
      .def("run_chain",
           [](DirectRuntime& rt, const std::vector<DirectPlan*>& plans,
              uint64_t timeout_us) {
             std::vector<const DirectPlan*> cp(plans.begin(), plans.end());
             rt.run_chain(cp, timeout_us);
           },
           py::arg("plans"), py::arg("timeout_us") = 10000000ull)
      .def("benchmark_plan_us",
           [](DirectRuntime& rt, const DirectPlan& plan, int warmup,
              int iters) {
             for (int i = 0; i < warmup; ++i) rt.run_plan(plan);
             auto t0 = std::chrono::steady_clock::now();
             for (int i = 0; i < iters; ++i) rt.run_plan(plan);
             auto t1 = std::chrono::steady_clock::now();
             return std::chrono::duration<double, std::micro>(t1 - t0).count() /
                    static_cast<double>(iters);
           },
           py::arg("plan"), py::arg("warmup") = 5, py::arg("iters") = 50);

  py::class_<DirectPlan>(m, "DirectPlan")
      .def(py::init<DirectRuntime&, std::string>(), py::arg("rt"),
           py::arg("name") = "plan", py::keep_alive<1, 2>())
      .def("add_edma_copy", &DirectPlan::add_edma_copy, py::arg("src_addr"),
           py::arg("dst_addr"), py::arg("bytes"),
           py::arg("waits") = std::vector<SyncToken>{},
           py::arg("num_engines") = kNumEdmaEngines)
      .def("add_edma_memset", &DirectPlan::add_edma_memset, py::arg("dst_addr"),
           py::arg("fill_pattern64"), py::arg("bytes"),
           py::arg("waits") = std::vector<SyncToken>{},
           py::arg("num_engines") = kNumEdmaEngines)
      .def("add_edma_batch", &DirectPlan::add_edma_batch, py::arg("items"),
           py::arg("waits") = std::vector<SyncToken>{})
      .def("add_mme_gemm", &DirectPlan::add_mme_gemm, py::arg("shape"),
           py::arg("a_addr"), py::arg("b_addr"), py::arg("c0_addr"),
           py::arg("c1_addr") = 0,
           py::arg("waits") = std::vector<SyncToken>{})
      .def("add_tpc_grid", &DirectPlan::add_tpc_grid, py::arg("launch"),
           py::arg("waits") = std::vector<SyncToken>{})
      .def("set_terminals", &DirectPlan::set_terminals)
      .def("finalize", &DirectPlan::finalize, py::arg("transient") = false)
      .def("is_finalized", &DirectPlan::is_finalized)
      .def("name", &DirectPlan::name)
      .def("num_sobs_used", &DirectPlan::num_sobs_used)
      .def("num_monitors_used", &DirectPlan::num_monitors_used)
      .def("run", &DirectPlan::run, py::arg("timeout_us") = 10000000ull);

  py::class_<DirectMoeScratchAddrs>(m, "DirectMoeScratchAddrs")
      .def(py::init<>())
      .def_readwrite("x_fp8", &DirectMoeScratchAddrs::x_fp8)
      .def_readwrite("x_scale", &DirectMoeScratchAddrs::x_scale)
      .def_readwrite("x_perm_fp8", &DirectMoeScratchAddrs::x_perm_fp8)
      .def_readwrite("x_perm_scale", &DirectMoeScratchAddrs::x_perm_scale)
      .def_readwrite("act_fp8", &DirectMoeScratchAddrs::act_fp8)
      .def_readwrite("wt_perm", &DirectMoeScratchAddrs::wt_perm)
      .def_readwrite("src_tk", &DirectMoeScratchAddrs::src_tk)
      .def_readwrite("y2_bf16", &DirectMoeScratchAddrs::y2_bf16)
      .def_readwrite("y_partials", &DirectMoeScratchAddrs::y_partials)
      .def_readwrite("tk_pad_cap", &DirectMoeScratchAddrs::tk_pad_cap);

  py::class_<DirectMoeRunStats>(m, "DirectMoeRunStats")
      .def_readonly("prep_us", &DirectMoeRunStats::prep_us)
      .def_readonly("d2h_us", &DirectMoeRunStats::d2h_us)
      .def_readonly("build_us", &DirectMoeRunStats::build_us)
      .def_readonly("exec_us", &DirectMoeRunStats::exec_us)
      .def_readonly("total_us", &DirectMoeRunStats::total_us)
      .def_readonly("active_experts", &DirectMoeRunStats::active_experts)
      .def_readonly("total_slices", &DirectMoeRunStats::total_slices)
      .def_readonly("total_waves", &DirectMoeRunStats::total_waves)
      .def_readonly("total_padded_rows", &DirectMoeRunStats::total_padded_rows);

  py::class_<DirectRollingSramMoE>(m, "DirectRollingSramMoE")
      .def(py::init<DirectRuntime&, const std::string&>(), py::arg("rt"),
           py::arg("kernel_dir"), py::keep_alive<1, 2>())
      .def("prewarm_mme_buckets", &DirectRollingSramMoE::prewarm_mme_buckets,
           py::arg("H") = 2048, py::arg("I") = 512, py::arg("tile_step") = 32,
           py::arg("max_tile") = 512)
      .def("run", &DirectRollingSramMoE::run, py::arg("x_bf16_addr"),
           py::arg("topk_ids_addr"), py::arg("topk_wt_addr"),
           py::arg("w13_fp8_addr"), py::arg("w13_scale_addr"),
           py::arg("w2_fp8_addr"), py::arg("w2_scale_addr"),
           py::arg("out_bf16_addr"), py::arg("scratch"), py::arg("T"),
           py::arg("H") = 2048, py::arg("I") = 512, py::arg("E") = 256,
           py::arg("K") = 8, py::arg("fp8_max") = 224.0f,
           py::arg("tile_step") = 32, py::arg("max_tile") = 512,
           py::arg("x_is_prequant") = false,
           py::arg("w13_sc_bf_va") = 0, py::arg("w2_sc_bf_va") = 0);

  py::class_<DirectGdnRunStats>(m, "DirectGdnRunStats")
      .def_readonly("build_us", &DirectGdnRunStats::build_us)
      .def_readonly("exec_us", &DirectGdnRunStats::exec_us)
      .def_readonly("total_us", &DirectGdnRunStats::total_us)
      .def_readonly("num_chunks", &DirectGdnRunStats::num_chunks)
      .def_readonly("num_waves", &DirectGdnRunStats::num_waves)
      .def_readonly("cache_hit", &DirectGdnRunStats::cache_hit);

  py::class_<DirectSramGdnPrefill>(m, "DirectSramGdnPrefill")
      .def(py::init<DirectRuntime&, const std::string&>(), py::arg("rt"),
           py::arg("kernel_dir"), py::keep_alive<1, 2>())
      .def("prewarm_mme_shapes", &DirectSramGdnPrefill::prewarm_mme_shapes)
      .def("run", &DirectSramGdnPrefill::run, py::arg("q_addr"),
           py::arg("k_addr"), py::arg("v_addr"), py::arg("g_addr"),
           py::arg("beta_addr"), py::arg("init_st_addr"),
           py::arg("final_st_addr"), py::arg("out_addr"), py::arg("T"),
           py::arg("has_init") = false,
           py::arg("q_scale") = 0.08838834764831845f, py::arg("Hk") = 16,
           py::arg("HV") = 32, py::arg("state_is_bf16") = false,
           py::arg("snap_chunk") = 0, py::arg("snap_st_addr") = 0);

  py::class_<DirectQsaRunStats>(m, "DirectQsaRunStats")
      .def_readonly("build_us", &DirectQsaRunStats::build_us)
      .def_readonly("exec_us", &DirectQsaRunStats::exec_us)
      .def_readonly("total_us", &DirectQsaRunStats::total_us)
      .def_readonly("num_waves", &DirectQsaRunStats::num_waves)
      .def_readonly("cache_hit", &DirectQsaRunStats::cache_hit);

  py::class_<DirectSramQsaPrefill>(m, "DirectSramQsaPrefill")
      .def(py::init<DirectRuntime&, const std::string&>(), py::arg("rt"),
           py::arg("kernel_dir"), py::keep_alive<1, 2>())
      .def("prewarm_mme_shapes", &DirectSramQsaPrefill::prewarm_mme_shapes)
      .def("run_indexer_tilemax", &DirectSramQsaPrefill::run_indexer_tilemax,
           py::arg("q_idx_addr"), py::arg("comp_addr"), py::arg("bt_addr"),
           py::arg("tile_loc0_addr"), py::arg("tile_end_g_addr"),
           py::arg("out_gids_addr"), py::arg("out_slots_addr"),
           py::arg("B"), py::arg("n_tiles"), py::arg("q_tile"),
           py::arg("m_sel"), py::arg("active_blks"),
           py::arg("max_blocks"), py::arg("num_blks_cap"),
           py::arg("gpb"), py::arg("total_grps_cap"),
           py::arg("is_packed") = false)
      .def("run_sparse_sdpa_fp8", &DirectSramQsaPrefill::run_sparse_sdpa_fp8,
           py::arg("q_addr"), py::arg("tile_slots_addr"),
           py::arg("tile_gids_addr"), py::arg("q_pos_addr"),
           py::arg("fp8_k_addr"), py::arg("fp8_v_addr"),
           py::arg("d_scale_k_addr"), py::arg("d_scale_v_addr"),
           py::arg("out_addr"), py::arg("total_tiles"),
           py::arg("q_tile"), py::arg("m_sel"),
           py::arg("sh_grps"), py::arg("attn_scale") = 0.0625f,
           py::arg("kv_blk_sc_addr") = 0, py::arg("num_blks_p1") = 0)
      .def("write_kv_fp8_blk", &DirectSramQsaPrefill::write_kv_fp8_blk,
           py::arg("k_bf16_addr"), py::arg("v_bf16_addr"), py::arg("bt_row_addr"),
           py::arg("k_cache_fp8_addr"), py::arg("v_cache_fp8_addr"),
           py::arg("kv_tail_bf16_addr"), py::arg("kv_blk_sc_addr"),
           py::arg("T_tot"), py::arg("tok_offset"), py::arg("tok_len"),
           py::arg("lpos_start"), py::arg("max_blks"), py::arg("num_blks_p1"),
           py::arg("num_kv_slots"), py::arg("req_tail_id"),
           py::arg("num_tail_slots"), py::arg("fp8_max") = 224.0f)
      .def("seal_open_tail_blocks", &DirectSramQsaPrefill::seal_open_tail_blocks,
           py::arg("layer_specs"), py::arg("phys_blks"), py::arg("fp8_max") = 224.0f)
      .def("build_comp_summary_blocks", &DirectSramQsaPrefill::build_comp_summary_blocks,
           py::arg("layer_specs"), py::arg("phys_blks"), py::arg("n_subs"));

  py::class_<DirectDenseRunStats>(m, "DirectDenseRunStats")
      .def_readonly("build_us", &DirectDenseRunStats::build_us)
      .def_readonly("exec_us", &DirectDenseRunStats::exec_us)
      .def_readonly("total_us", &DirectDenseRunStats::total_us)
      .def_readonly("num_waves", &DirectDenseRunStats::num_waves);

  py::class_<DirectFp8Dense>(m, "DirectFp8Dense")
      .def(py::init<DirectRuntime&, const std::string&>(), py::arg("rt"),
           py::arg("kernel_dir"), py::keep_alive<1, 2>())
      .def("prewarm_qwen4_prefill_shapes",
           &DirectFp8Dense::prewarm_qwen4_prefill_shapes)
      .def("quantize_weight_fp8", &DirectFp8Dense::quantize_weight_fp8,
           py::arg("w_bf16_addr"), py::arg("w_fp8_addr"),
           py::arg("w_scale_addr"), py::arg("N"), py::arg("K"),
           py::arg("fp8_max") = 224.0f, py::arg("native_f8") = true)
      .def("run_linear_fp8", &DirectFp8Dense::run_linear_fp8,
           py::arg("x_bf16_addr"), py::arg("w_fp8_addr"),
           py::arg("w_scale_addr"), py::arg("out_bf16_addr"), py::arg("M"),
           py::arg("K"), py::arg("N"), py::arg("extra_scale") = 1.0f,
           py::arg("fp8_max") = 224.0f, py::arg("linear_f8") = false)
      .def("run_linear_fp8_prequant", &DirectFp8Dense::run_linear_fp8_prequant,
           py::arg("x_fp8_addr"), py::arg("x_sc_addr"), py::arg("w_fp8_addr"),
           py::arg("w_scale_addr"), py::arg("out_bf16_addr"), py::arg("M"),
           py::arg("K"), py::arg("N"), py::arg("extra_scale") = 1.0f,
           py::arg("fp8_max") = 224.0f)
      .def("run_linear_fp8_se_add", &DirectFp8Dense::run_linear_fp8_se_add,
           py::arg("x_bf16_addr"), py::arg("w_fp8_addr"),
           py::arg("w_scale_addr"), py::arg("se_gate_addr"),
           py::arg("routed_out_addr"), py::arg("out_bf16_addr"), py::arg("M"),
           py::arg("K"), py::arg("N"), py::arg("fp8_max") = 224.0f)
      .def("run_linear_fp8_se_add_prequant",
           &DirectFp8Dense::run_linear_fp8_se_add_prequant,
           py::arg("x_fp8_addr"), py::arg("x_sc_addr"), py::arg("w_fp8_addr"),
           py::arg("w_scale_addr"), py::arg("se_gate_addr"),
           py::arg("routed_out_addr"), py::arg("out_bf16_addr"), py::arg("M"),
           py::arg("K"), py::arg("N"), py::arg("fp8_max") = 224.0f)
      .def("run_shared_expert_fp8", &DirectFp8Dense::run_shared_expert_fp8,
           py::arg("x_bf16_addr"), py::arg("w_gu_fp8_addr"),
           py::arg("w_gu_scale_addr"), py::arg("w_dn_fp8_addr"),
           py::arg("w_dn_scale_addr"), py::arg("se_gate_addr"),
           py::arg("routed_out_addr"), py::arg("out_addr"), py::arg("M"),
           py::arg("H") = 2048, py::arg("I") = 512,
           py::arg("fp8_max") = 224.0f)
      .def("run_hc_combine_and_mix", &DirectFp8Dense::run_hc_combine_and_mix,
           py::arg("hyper_addr"), py::arg("prev_out_addr"),
           py::arg("prev_inj_addr"), py::arg("hc_norm_w_p1_addr"),
           py::arg("w_di_fp8_addr"), py::arg("w_di_sc_addr"),
           py::arg("w_up_fp8_addr"), py::arg("w_up_sc_addr"),
           py::arg("mixed_out_addr"), py::arg("inj_out_addr"), py::arg("T"),
           py::arg("has_prev"), py::arg("use_combine"), py::arg("eps") = 1e-6f,
           py::arg("fp8_max") = 224.0f, py::arg("out_fp8_addr") = 0,
           py::arg("out_sc_addr") = 0, py::arg("write_bf16") = true,
           py::arg("native_f8") = true, py::arg("w_up_sc_is_bf16") = false);

  py::class_<DirectHcWeights>(m, "DirectHcWeights")
      .def(py::init<>())
      .def_readwrite("norm_w_p1", &DirectHcWeights::norm_w_p1)
      .def_readwrite("w_di_fp8", &DirectHcWeights::w_di_fp8)
      .def_readwrite("w_di_sc", &DirectHcWeights::w_di_sc)
      .def_readwrite("w_up_fp8", &DirectHcWeights::w_up_fp8)
      .def_readwrite("w_up_sc", &DirectHcWeights::w_up_sc)
      .def_readwrite("w_up_sc_negk_bf", &DirectHcWeights::w_up_sc_negk_bf);

  py::class_<DirectLayerWeights>(m, "DirectLayerWeights")
      .def(py::init<>())
      .def_readwrite("is_qsa", &DirectLayerWeights::is_qsa)
      .def_readwrite("attn_hc", &DirectLayerWeights::attn_hc)
      .def_readwrite("mlp_hc", &DirectLayerWeights::mlp_hc)
      .def_readwrite("gdn_w_qkvz_ba_fp8", &DirectLayerWeights::gdn_w_qkvz_ba_fp8)
      .def_readwrite("gdn_w_qkvz_ba_sc", &DirectLayerWeights::gdn_w_qkvz_ba_sc)
      .def_readwrite("gdn_w_out_fp8", &DirectLayerWeights::gdn_w_out_fp8)
      .def_readwrite("gdn_w_out_sc", &DirectLayerWeights::gdn_w_out_sc)
      .def_readwrite("gdn_conv_w_t", &DirectLayerWeights::gdn_conv_w_t)
      .def_readwrite("gdn_conv_bias", &DirectLayerWeights::gdn_conv_bias)
      .def_readwrite("gdn_g_decay", &DirectLayerWeights::gdn_g_decay)
      .def_readwrite("gdn_dt_bias", &DirectLayerWeights::gdn_dt_bias)
      .def_readwrite("gdn_norm_w", &DirectLayerWeights::gdn_norm_w)
      .def_readwrite("gdn_conv_state", &DirectLayerWeights::gdn_conv_state)
      .def_readwrite("gdn_ssm_state", &DirectLayerWeights::gdn_ssm_state)
      .def_readwrite("gdn_st_len", &DirectLayerWeights::gdn_st_len)
      .def_readwrite("gdn_num_slots", &DirectLayerWeights::gdn_num_slots)
      .def_readwrite("gdn_gid", &DirectLayerWeights::gdn_gid)
      .def_readwrite("gdn_has_bias", &DirectLayerWeights::gdn_has_bias)
      .def_readwrite("gdn_ssm_is_bf16", &DirectLayerWeights::gdn_ssm_is_bf16)
      .def_readwrite("gdn_gate_is_sigmoid", &DirectLayerWeights::gdn_gate_is_sigmoid)
      .def_readwrite("qsa_w_qkv_idx_fp8", &DirectLayerWeights::qsa_w_qkv_idx_fp8)
      .def_readwrite("qsa_w_qkv_idx_sc", &DirectLayerWeights::qsa_w_qkv_idx_sc)
      .def_readwrite("qsa_w_o_fp8", &DirectLayerWeights::qsa_w_o_fp8)
      .def_readwrite("qsa_w_o_sc", &DirectLayerWeights::qsa_w_o_sc)
      .def_readwrite("qsa_q_norm_w", &DirectLayerWeights::qsa_q_norm_w)
      .def_readwrite("qsa_k_norm_w", &DirectLayerWeights::qsa_k_norm_w)
      .def_readwrite("qsa_idx_qn_w", &DirectLayerWeights::qsa_idx_qn_w)
      .def_readwrite("qsa_idx_kn_w", &DirectLayerWeights::qsa_idx_kn_w)
      .def_readwrite("qsa_key_cache", &DirectLayerWeights::qsa_key_cache)
      .def_readwrite("qsa_value_cache", &DirectLayerWeights::qsa_value_cache)
      .def_readwrite("qsa_comp_cache", &DirectLayerWeights::qsa_comp_cache)
      .def_readwrite("qsa_comp_summary", &DirectLayerWeights::qsa_comp_summary)
      .def_readwrite("qsa_raw_ring", &DirectLayerWeights::qsa_raw_ring)
      .def_readwrite("qsa_pos_ring", &DirectLayerWeights::qsa_pos_ring)
      .def_readwrite("qsa_num_kv_slots", &DirectLayerWeights::qsa_num_kv_slots)
      .def_readwrite("qsa_num_blks_p1", &DirectLayerWeights::qsa_num_blks_p1)
      .def_readwrite("qsa_num_ring_slots", &DirectLayerWeights::qsa_num_ring_slots)
      .def_readwrite("qsa_fp8_k", &DirectLayerWeights::qsa_fp8_k)
      .def_readwrite("qsa_fp8_v", &DirectLayerWeights::qsa_fp8_v)
      .def_readwrite("qsa_fp8_k_sc", &DirectLayerWeights::qsa_fp8_k_sc)
      .def_readwrite("qsa_fp8_v_sc", &DirectLayerWeights::qsa_fp8_v_sc)
      .def_readwrite("qsa_fp8_sh_blks", &DirectLayerWeights::qsa_fp8_sh_blks)
      .def_readwrite("qsa_kv_is_fp8", &DirectLayerWeights::qsa_kv_is_fp8)
      .def_readwrite("qsa_kv_blk_sc", &DirectLayerWeights::qsa_kv_blk_sc)
      .def_readwrite("qsa_kv_def_sc", &DirectLayerWeights::qsa_kv_def_sc)
      .def_readwrite("qsa_kv_tail_bf16", &DirectLayerWeights::qsa_kv_tail_bf16)
      .def_readwrite("qsa_num_tail_slots", &DirectLayerWeights::qsa_num_tail_slots)
      .def_readwrite("moe_w_rt_se_fp8", &DirectLayerWeights::moe_w_rt_se_fp8)
      .def_readwrite("moe_w_rt_se_sc", &DirectLayerWeights::moe_w_rt_se_sc)
      .def_readwrite("moe_w_se_dn_fp8", &DirectLayerWeights::moe_w_se_dn_fp8)
      .def_readwrite("moe_w_se_dn_sc", &DirectLayerWeights::moe_w_se_dn_sc)
      .def_readwrite("moe_w13_fp8_t", &DirectLayerWeights::moe_w13_fp8_t)
      .def_readwrite("moe_w13_sc", &DirectLayerWeights::moe_w13_sc)
      .def_readwrite("moe_w13_sc_bf", &DirectLayerWeights::moe_w13_sc_bf)
      .def_readwrite("moe_w2_fp8_t", &DirectLayerWeights::moe_w2_fp8_t)
      .def_readwrite("moe_w2_sc", &DirectLayerWeights::moe_w2_sc)
      .def_readwrite("moe_w2_sc_bf", &DirectLayerWeights::moe_w2_sc_bf);

  py::class_<DirectPleWeights>(m, "DirectPleWeights")
      .def(py::init<>())
      .def_readwrite("enabled", &DirectPleWeights::enabled)
      .def_readwrite("layer_idx", &DirectPleWeights::layer_idx)
      .def_readwrite("table_dev_va", &DirectPleWeights::table_dev_va)
      .def_readwrite("shard_scales", &DirectPleWeights::shard_scales)
      .def_readwrite("mult_u32", &DirectPleWeights::mult_u32)
      .def_readwrite("sizes_i32", &DirectPleWeights::sizes_i32)
      .def_readwrite("recips_u32", &DirectPleWeights::recips_u32)
      .def_readwrite("offsets_i32", &DirectPleWeights::offsets_i32)
      .def_readwrite("history", &DirectPleWeights::history)
      .def_readwrite("conv_state", &DirectPleWeights::conv_state)
      .def_readwrite("conv_w_t", &DirectPleWeights::conv_w_t)
      .def_readwrite("w_kv_fp8", &DirectPleWeights::w_kv_fp8)
      .def_readwrite("w_kv_sc", &DirectPleWeights::w_kv_sc)
      .def_readwrite("norm_k_w_p1", &DirectPleWeights::norm_k_w_p1)
      .def_readwrite("norm_q_w_p1", &DirectPleWeights::norm_q_w_p1)
      .def_readwrite("norm_c_w_p1", &DirectPleWeights::norm_c_w_p1)
      .def_readwrite("org_vocab_size", &DirectPleWeights::org_vocab_size)
      .def_readwrite("shard_size", &DirectPleWeights::shard_size)
      .def_readwrite("shard_recip", &DirectPleWeights::shard_recip)
      .def_readwrite("num_shards", &DirectPleWeights::num_shards)
      .def_readwrite("ngram_heads", &DirectPleWeights::ngram_heads)
      .def_readwrite("heads_per_ngram", &DirectPleWeights::heads_per_ngram)
      .def_readwrite("eos_token_id", &DirectPleWeights::eos_token_id)
      .def_readwrite("num_slots", &DirectPleWeights::num_slots);

  py::class_<DirectMtpWeights>(m, "DirectMtpWeights")
      .def(py::init<>())
      .def_readwrite("enabled", &DirectMtpWeights::enabled)
      .def_readwrite("enorm_w_p1", &DirectMtpWeights::enorm_w_p1)
      .def_readwrite("hnorm_w_p1", &DirectMtpWeights::hnorm_w_p1)
      .def_readwrite("fc_emb_fp8", &DirectMtpWeights::fc_emb_fp8)
      .def_readwrite("fc_emb_sc", &DirectMtpWeights::fc_emb_sc)
      .def_readwrite("fc_hid_fp8", &DirectMtpWeights::fc_hid_fp8)
      .def_readwrite("fc_hid_sc", &DirectMtpWeights::fc_hid_sc)
      .def_readwrite("layer", &DirectMtpWeights::layer)
      .def_readwrite("final_hc", &DirectMtpWeights::final_hc);

  py::class_<DirectQwen4ModelConfig>(m, "DirectQwen4ModelConfig")
      .def(py::init<>())
      .def_readwrite("num_layers", &DirectQwen4ModelConfig::num_layers)
      .def_readwrite("vocab_size", &DirectQwen4ModelConfig::vocab_size)
      .def_readwrite("max_pos", &DirectQwen4ModelConfig::max_pos)
      .def_readwrite("mrope_sec_h", &DirectQwen4ModelConfig::mrope_sec_h)
      .def_readwrite("mrope_sec_w", &DirectQwen4ModelConfig::mrope_sec_w)
      .def_readwrite("rms_norm_eps", &DirectQwen4ModelConfig::rms_norm_eps)
      .def_readwrite("fp8_max", &DirectQwen4ModelConfig::fp8_max)
      .def_readwrite("qsa_hier_index", &DirectQwen4ModelConfig::qsa_hier_index)
      .def_readwrite("qsa_hier_subs", &DirectQwen4ModelConfig::qsa_hier_subs)
      .def_readwrite("qsa_hier_cand_blks", &DirectQwen4ModelConfig::qsa_hier_cand_blks)
      .def_readwrite("qsa_hier_min_blks", &DirectQwen4ModelConfig::qsa_hier_min_blks)
      .def_readwrite("qsa_shared_v_topk", &DirectQwen4ModelConfig::qsa_shared_v_topk)
      .def_readwrite("embed_tokens", &DirectQwen4ModelConfig::embed_tokens)
      .def_readwrite("cos_sin_cache", &DirectQwen4ModelConfig::cos_sin_cache)
      .def_readwrite("final_hc", &DirectQwen4ModelConfig::final_hc)
      .def_readwrite("lm_head_fp8", &DirectQwen4ModelConfig::lm_head_fp8)
      .def_readwrite("lm_head_sc", &DirectQwen4ModelConfig::lm_head_sc)
      .def_readwrite("ple", &DirectQwen4ModelConfig::ple)
      .def_readwrite("layers", &DirectQwen4ModelConfig::layers)
      .def_readwrite("mtp", &DirectQwen4ModelConfig::mtp);

  py::class_<DirectDecodeStepArgs>(m, "DirectDecodeStepArgs")
      .def(py::init<>())
      .def_readwrite("B", &DirectDecodeStepArgs::B)
      .def_readwrite("V", &DirectDecodeStepArgs::V)
      .def_readwrite("max_blks", &DirectDecodeStepArgs::max_blks)
      .def_readwrite("qsa_bt_stride", &DirectDecodeStepArgs::qsa_bt_stride)
      .def_readwrite("num_gdn_groups", &DirectDecodeStepArgs::num_gdn_groups)
      .def_readwrite("is_mrope3", &DirectDecodeStepArgs::is_mrope3)
      .def_readwrite("use_inputs_embeds", &DirectDecodeStepArgs::use_inputs_embeds)
      .def_readwrite("return_multi_hidden", &DirectDecodeStepArgs::return_multi_hidden)
      .def_readwrite("input_ids", &DirectDecodeStepArgs::input_ids)
      .def_readwrite("inputs_embeds", &DirectDecodeStepArgs::inputs_embeds)
      .def_readwrite("positions", &DirectDecodeStepArgs::positions)
      .def_readwrite("slot_mapping", &DirectDecodeStepArgs::slot_mapping)
      .def_readwrite("qsa_bt", &DirectDecodeStepArgs::qsa_bt)
      .def_readwrite("qsa_lpos", &DirectDecodeStepArgs::qsa_lpos)
      .def_readwrite("gdn_load_slots", &DirectDecodeStepArgs::gdn_load_slots)
      .def_readwrite("gdn_store_slots", &DirectDecodeStepArgs::gdn_store_slots)
      .def_readwrite("qsa_load_slots", &DirectDecodeStepArgs::qsa_load_slots)
      .def_readwrite("qsa_store_slots", &DirectDecodeStepArgs::qsa_store_slots)
      .def_readwrite("ple_load_slots", &DirectDecodeStepArgs::ple_load_slots)
      .def_readwrite("ple_store_slots", &DirectDecodeStepArgs::ple_store_slots)
      .def_readwrite("ple_has_init", &DirectDecodeStepArgs::ple_has_init)
      .def_readwrite("ple_actual_lens", &DirectDecodeStepArgs::ple_actual_lens)
      .def_readwrite("sample_hidden_out", &DirectDecodeStepArgs::sample_hidden_out)
      .def_readwrite("multi_hidden_out", &DirectDecodeStepArgs::multi_hidden_out)
      .def_readwrite("logits_out", &DirectDecodeStepArgs::logits_out)
      .def_readwrite("req_tail_ids", &DirectDecodeStepArgs::req_tail_ids);

  py::class_<DirectMtpMultiStepArgs>(m, "DirectMtpMultiStepArgs")
      .def(py::init<>())
      .def_readwrite("B", &DirectMtpMultiStepArgs::B)
      .def_readwrite("V", &DirectMtpMultiStepArgs::V)
      .def_readwrite("num_spec_tokens", &DirectMtpMultiStepArgs::num_spec_tokens)
      .def_readwrite("max_blks", &DirectMtpMultiStepArgs::max_blks)
      .def_readwrite("qsa_bt_stride", &DirectMtpMultiStepArgs::qsa_bt_stride)
      .def_readwrite("block_size", &DirectMtpMultiStepArgs::block_size)
      .def_readwrite("max_model_len", &DirectMtpMultiStepArgs::max_model_len)
      .def_readwrite("pad_slot_id", &DirectMtpMultiStepArgs::pad_slot_id)
      .def_readwrite("is_mrope3", &DirectMtpMultiStepArgs::is_mrope3)
      .def_readwrite("skip_extra_drafts", &DirectMtpMultiStepArgs::skip_extra_drafts)
      .def_readwrite("input_ids", &DirectMtpMultiStepArgs::input_ids)
      .def_readwrite("positions", &DirectMtpMultiStepArgs::positions)
      .def_readwrite("prev_multi_hidden", &DirectMtpMultiStepArgs::prev_multi_hidden)
      .def_readwrite("last_token_indices", &DirectMtpMultiStepArgs::last_token_indices)
      .def_readwrite("qsa_bt", &DirectMtpMultiStepArgs::qsa_bt)
      .def_readwrite("qsa_lpos", &DirectMtpMultiStepArgs::qsa_lpos)
      .def_readwrite("slot_mapping", &DirectMtpMultiStepArgs::slot_mapping)
      .def_readwrite("qsa_load_slots", &DirectMtpMultiStepArgs::qsa_load_slots)
      .def_readwrite("qsa_store_slots", &DirectMtpMultiStepArgs::qsa_store_slots)
      .def_readwrite("draft_scratch_slots", &DirectMtpMultiStepArgs::draft_scratch_slots)
      .def_readwrite("draft_ids_out", &DirectMtpMultiStepArgs::draft_ids_out)
      .def_readwrite("req_tail_ids", &DirectMtpMultiStepArgs::req_tail_ids);

  py::class_<DirectFusedGreedyDecodeArgs>(m, "DirectFusedGreedyDecodeArgs")
      .def(py::init<>())
      .def_readwrite("B", &DirectFusedGreedyDecodeArgs::B)
      .def_readwrite("V", &DirectFusedGreedyDecodeArgs::V)
      .def_readwrite("K", &DirectFusedGreedyDecodeArgs::K)
      .def_readwrite("G", &DirectFusedGreedyDecodeArgs::G)
      .def_readwrite("max_blks", &DirectFusedGreedyDecodeArgs::max_blks)
      .def_readwrite("mtp_eff_blks", &DirectFusedGreedyDecodeArgs::mtp_eff_blks)
      .def_readwrite("qsa_bt_stride", &DirectFusedGreedyDecodeArgs::qsa_bt_stride)
      .def_readwrite("block_size", &DirectFusedGreedyDecodeArgs::block_size)
      .def_readwrite("max_model_len", &DirectFusedGreedyDecodeArgs::max_model_len)
      .def_readwrite("pad_slot_id", &DirectFusedGreedyDecodeArgs::pad_slot_id)
      .def_readwrite("qsa_gid", &DirectFusedGreedyDecodeArgs::qsa_gid)
      .def_readwrite("ple_gid", &DirectFusedGreedyDecodeArgs::ple_gid)
      .def_readwrite("mtp_gid", &DirectFusedGreedyDecodeArgs::mtp_gid)
      .def_readwrite("run_prep", &DirectFusedGreedyDecodeArgs::run_prep)
      .def_readwrite("run_mtp", &DirectFusedGreedyDecodeArgs::run_mtp)
      .def_readwrite("skip_extra_drafts", &DirectFusedGreedyDecodeArgs::skip_extra_drafts)
      .def_readwrite("is_mrope3", &DirectFusedGreedyDecodeArgs::is_mrope3)
      .def_readwrite("packed_cpu_ptr", &DirectFusedGreedyDecodeArgs::packed_cpu_ptr)
      .def_readwrite("packed_num_i32", &DirectFusedGreedyDecodeArgs::packed_num_i32)
      .def_readwrite("prev_sampled", &DirectFusedGreedyDecodeArgs::prev_sampled)
      .def_readwrite("prev_nv", &DirectFusedGreedyDecodeArgs::prev_nv)
      .def_readwrite("prev_rv", &DirectFusedGreedyDecodeArgs::prev_rv)
      .def_readwrite("prev_drafts", &DirectFusedGreedyDecodeArgs::prev_drafts)
      .def_readwrite("prev_rows_cap", &DirectFusedGreedyDecodeArgs::prev_rows_cap)
      .def_readwrite("prev_cols", &DirectFusedGreedyDecodeArgs::prev_cols)
      .def_readwrite("prev_drafts_rows", &DirectFusedGreedyDecodeArgs::prev_drafts_rows)
      .def_readwrite("has_drafts", &DirectFusedGreedyDecodeArgs::has_drafts)
      .def_readwrite("input_ids", &DirectFusedGreedyDecodeArgs::input_ids)
      .def_readwrite("positions", &DirectFusedGreedyDecodeArgs::positions)
      .def_readwrite("slot_mapping", &DirectFusedGreedyDecodeArgs::slot_mapping)
      .def_readwrite("qsa_lpos", &DirectFusedGreedyDecodeArgs::qsa_lpos)
      .def_readwrite("gdn_load_slots", &DirectFusedGreedyDecodeArgs::gdn_load_slots)
      .def_readwrite("gdn_store_slots", &DirectFusedGreedyDecodeArgs::gdn_store_slots)
      .def_readwrite("qsa_load_slots", &DirectFusedGreedyDecodeArgs::qsa_load_slots)
      .def_readwrite("qsa_store_slots", &DirectFusedGreedyDecodeArgs::qsa_store_slots)
      .def_readwrite("ple_load_slots", &DirectFusedGreedyDecodeArgs::ple_load_slots)
      .def_readwrite("ple_store_slots", &DirectFusedGreedyDecodeArgs::ple_store_slots)
      .def_readwrite("mtp_qsa_load_slots", &DirectFusedGreedyDecodeArgs::mtp_qsa_load_slots)
      .def_readwrite("mtp_qsa_store_slots", &DirectFusedGreedyDecodeArgs::mtp_qsa_store_slots)
      .def_readwrite("qsa_bt", &DirectFusedGreedyDecodeArgs::qsa_bt)
      .def_readwrite("draft_scratch_slots", &DirectFusedGreedyDecodeArgs::draft_scratch_slots)
      .def_readwrite("draft_scratch_base", &DirectFusedGreedyDecodeArgs::draft_scratch_base)
      .def_readwrite("num_draft_tokens", &DirectFusedGreedyDecodeArgs::num_draft_tokens)
      .def_readwrite("req_tail_ids", &DirectFusedGreedyDecodeArgs::req_tail_ids)
      .def_readwrite("use_topkp", &DirectFusedGreedyDecodeArgs::use_topkp)
      .def_readwrite("temp", &DirectFusedGreedyDecodeArgs::temp)
      .def_readwrite("top_k", &DirectFusedGreedyDecodeArgs::top_k)
      .def_readwrite("top_p", &DirectFusedGreedyDecodeArgs::top_p)
      .def_readwrite("rand_u_acc", &DirectFusedGreedyDecodeArgs::rand_u_acc)
      .def_readwrite("rand_u_samp", &DirectFusedGreedyDecodeArgs::rand_u_samp)
      .def_readwrite("sampled_out", &DirectFusedGreedyDecodeArgs::sampled_out)
      .def_readwrite("num_valid_out", &DirectFusedGreedyDecodeArgs::num_valid_out)
      .def_readwrite("draft_ids_out", &DirectFusedGreedyDecodeArgs::draft_ids_out)
      .def_readwrite("delta_out", &DirectFusedGreedyDecodeArgs::delta_out);

  py::class_<DirectDecodeStats>(m, "DirectDecodeStats")
      .def_readonly("copy_us", &DirectDecodeStats::copy_us)
      .def_readonly("exec_us", &DirectDecodeStats::exec_us)
      .def_readonly("total_us", &DirectDecodeStats::total_us)
      .def_readonly("cache_hit", &DirectDecodeStats::cache_hit)
      .def_readonly("restored_sram_weights", &DirectDecodeStats::restored_sram_weights)
      .def_readonly("num_plans", &DirectDecodeStats::num_plans);

  py::class_<DirectAsyncFusedTicket>(m, "DirectAsyncFusedTicket")
      .def_readonly("hfc_target", &DirectAsyncFusedTicket::hfc_target)
      .def_readonly("slot", &DirectAsyncFusedTicket::slot)
      .def_readonly("B", &DirectAsyncFusedTicket::B)
      .def_readonly("V", &DirectAsyncFusedTicket::V)
      .def_readonly("K", &DirectAsyncFusedTicket::K)
      .def_readonly("num_plans", &DirectAsyncFusedTicket::num_plans)
      .def_readonly("cache_hit", &DirectAsyncFusedTicket::cache_hit)
      .def_readonly("submit_us", &DirectAsyncFusedTicket::submit_us);

  py::class_<DirectAsyncFusedResult>(m, "DirectAsyncFusedResult")
      .def_readonly("sampled", &DirectAsyncFusedResult::sampled)
      .def_readonly("num_valid", &DirectAsyncFusedResult::num_valid)
      .def_readonly("wait_us", &DirectAsyncFusedResult::wait_us);

  py::class_<DirectDecodeBlockProfile>(m, "DirectDecodeBlockProfile")
      .def_readonly("hc_us", &DirectDecodeBlockProfile::hc_us)
      .def_readonly("gdn_us", &DirectDecodeBlockProfile::gdn_us)
      .def_readonly("qsa_us", &DirectDecodeBlockProfile::qsa_us)
      .def_readonly("moe_us", &DirectDecodeBlockProfile::moe_us)
      .def_readonly("ple_us", &DirectDecodeBlockProfile::ple_us)
      .def_readonly("total_40l_us", &DirectDecodeBlockProfile::total_40l_us)
      .def_readonly("num_plans", &DirectDecodeBlockProfile::num_plans)
      .def_readonly("total_monitors", &DirectDecodeBlockProfile::total_monitors);

  py::class_<DirectQwen4DecodeEngine>(m, "DirectQwen4DecodeEngine")
      .def(py::init<DirectRuntime&, const std::string&, const DirectQwen4ModelConfig&>(),
           py::arg("rt"), py::arg("kernel_dir"), py::arg("cfg"), py::keep_alive<1, 2>())
      .def("prewarm_decode_mme_shapes", &DirectQwen4DecodeEngine::prewarm_decode_mme_shapes)
      .def("mark_sram_weights_dirty", &DirectQwen4DecodeEngine::mark_sram_weights_dirty)
      .def("run_target_step", &DirectQwen4DecodeEngine::run_target_step, py::arg("args"))
      .def("run_mtp_step", &DirectQwen4DecodeEngine::run_mtp_step,
           py::arg("args"), py::arg("prev_multi_hidden_addr"),
           py::arg("logits_out_addr") = 0)
      .def("run_lm_head", &DirectQwen4DecodeEngine::run_lm_head,
           py::arg("hidden_addr"), py::arg("logits_addr"), py::arg("M"))
      .def("run_mtp_multi_step", &DirectQwen4DecodeEngine::run_mtp_multi_step,
           py::arg("args"))
      .def("run_fused_greedy_decode", &DirectQwen4DecodeEngine::run_fused_greedy_decode,
           py::arg("args"))
      .def("run_fused_greedy_decode_async",
           &DirectQwen4DecodeEngine::run_fused_greedy_decode_async,
           py::arg("args"))
      .def("wait_fused_greedy_async",
           &DirectQwen4DecodeEngine::wait_fused_greedy_async,
           py::arg("ticket"))
      .def("wait_all_async", &DirectQwen4DecodeEngine::wait_all_async,
           py::arg("timeout_us") = 10000000ull)
      .def("profile_blocks", &DirectQwen4DecodeEngine::profile_blocks,
           py::arg("args"), py::arg("iters") = 10)
      .def("pinned_sram_bytes", &DirectQwen4DecodeEngine::pinned_sram_bytes)
      .def("qsa_shared_v_topk", &DirectQwen4DecodeEngine::qsa_shared_v_topk)
      .def("set_qsa_shared_v_topk", &DirectQwen4DecodeEngine::set_qsa_shared_v_topk)
      .def("clear_plan_cache", &DirectQwen4DecodeEngine::clear_plan_cache);

  py::class_<DirectPrefillSeq>(m, "DirectPrefillSeq")
      .def(py::init<>())
      .def_readwrite("tok_offset", &DirectPrefillSeq::tok_offset)
      .def_readwrite("tok_len", &DirectPrefillSeq::tok_len)
      .def_readwrite("lpos_start", &DirectPrefillSeq::lpos_start)
      .def_readwrite("has_init", &DirectPrefillSeq::has_init)
      .def_readwrite("max_blks", &DirectPrefillSeq::max_blks)
      .def_readwrite("active_blks", &DirectPrefillSeq::active_blks)
      .def_readwrite("qsa_bt_row", &DirectPrefillSeq::qsa_bt_row)
      .def_readwrite("shadow_bt_row", &DirectPrefillSeq::shadow_bt_row)
      .def_readwrite("gdn_load_slots", &DirectPrefillSeq::gdn_load_slots)
      .def_readwrite("gdn_store_slots", &DirectPrefillSeq::gdn_store_slots)
      .def_readwrite("qsa_load_slot", &DirectPrefillSeq::qsa_load_slot)
      .def_readwrite("qsa_store_slot", &DirectPrefillSeq::qsa_store_slot)
      .def_readwrite("ple_load_slot", &DirectPrefillSeq::ple_load_slot)
      .def_readwrite("ple_store_slot", &DirectPrefillSeq::ple_store_slot)
      .def_readwrite("ple_has_init", &DirectPrefillSeq::ple_has_init)
      .def_readwrite("req_tail_id", &DirectPrefillSeq::req_tail_id)
      .def_readwrite("snap_tok_len", &DirectPrefillSeq::snap_tok_len)
      .def_readwrite("snap_ckpt_base", &DirectPrefillSeq::snap_ckpt_base);

  py::class_<DirectPrefillStepArgs>(m, "DirectPrefillStepArgs")
      .def(py::init<>())
      .def_readwrite("T", &DirectPrefillStepArgs::T)
      .def_readwrite("is_mrope3", &DirectPrefillStepArgs::is_mrope3)
      .def_readwrite("use_inputs_embeds", &DirectPrefillStepArgs::use_inputs_embeds)
      .def_readwrite("return_multi_hidden", &DirectPrefillStepArgs::return_multi_hidden)
      .def_readwrite("input_ids", &DirectPrefillStepArgs::input_ids)
      .def_readwrite("inputs_embeds", &DirectPrefillStepArgs::inputs_embeds)
      .def_readwrite("positions", &DirectPrefillStepArgs::positions)
      .def_readwrite("slot_mapping", &DirectPrefillStepArgs::slot_mapping)
      .def_readwrite("fp8_slot_mapping", &DirectPrefillStepArgs::fp8_slot_mapping)
      .def_readwrite("sample_hidden_out", &DirectPrefillStepArgs::sample_hidden_out)
      .def_readwrite("multi_hidden_out", &DirectPrefillStepArgs::multi_hidden_out)
      .def_readwrite("seqs", &DirectPrefillStepArgs::seqs);

  py::class_<DirectPrefillStats>(m, "DirectPrefillStats")
      .def_readonly("total_ms", &DirectPrefillStats::total_ms)
      .def_readonly("hc_ms", &DirectPrefillStats::hc_ms)
      .def_readonly("gdn_ms", &DirectPrefillStats::gdn_ms)
      .def_readonly("qsa_ms", &DirectPrefillStats::qsa_ms)
      .def_readonly("moe_ms", &DirectPrefillStats::moe_ms)
      .def_readonly("ple_ms", &DirectPrefillStats::ple_ms)
      .def_readonly("other_ms", &DirectPrefillStats::other_ms);

  py::class_<DirectQwen4PrefillEngine>(m, "DirectQwen4PrefillEngine")
      .def(py::init<DirectRuntime&, const std::string&,
                    const DirectQwen4ModelConfig&, uint64_t, uint64_t, uint32_t>(),
           py::arg("rt"), py::arg("kernel_dir"), py::arg("cfg"),
           py::arg("scratch_addr"), py::arg("scratch_bytes"),
           py::arg("max_tokens") = 8192, py::keep_alive<1, 2>())
      .def("prewarm_prefill_mme_shapes",
           &DirectQwen4PrefillEngine::prewarm_prefill_mme_shapes)
      .def("run_prefill_step", &DirectQwen4PrefillEngine::run_prefill_step,
           py::arg("args"))
      .def("snap_ckpt_total_bytes",
           &DirectQwen4PrefillEngine::snap_ckpt_total_bytes)
      .def_static("required_scratch_bytes",
                  &DirectQwen4PrefillEngine::required_scratch_bytes,
                  py::arg("max_tokens") = 8192);

  py::class_<PrefixTensorDesc>(m, "PrefixTensorDesc")
      .def(py::init<>())
      .def_readwrite("base_addr", &PrefixTensorDesc::base_addr)
      .def_readwrite("row_stride_bytes", &PrefixTensorDesc::row_stride_bytes)
      .def_readwrite("row_bytes", &PrefixTensorDesc::row_bytes)
      .def_readwrite("num_rows", &PrefixTensorDesc::num_rows);

  py::class_<DirectPrefixStats>(m, "DirectPrefixStats")
      .def_readonly("l2_budget_bytes", &DirectPrefixStats::l2_budget_bytes)
      .def_readonly("l2_alloc_bytes", &DirectPrefixStats::l2_alloc_bytes)
      .def_readonly("l2_kv_slots_alloc", &DirectPrefixStats::l2_kv_slots_alloc)
      .def_readonly("l2_ckpt_slots_alloc", &DirectPrefixStats::l2_ckpt_slots_alloc)
      .def_readonly("total_edma_bytes", &DirectPrefixStats::total_edma_bytes)
      .def_readonly("total_h2d_bytes", &DirectPrefixStats::total_h2d_bytes)
      .def_readonly("total_d2h_bytes", &DirectPrefixStats::total_d2h_bytes)
      .def_readonly("total_load_ms", &DirectPrefixStats::total_load_ms)
      .def_readonly("total_save_ms", &DirectPrefixStats::total_save_ms);

  py::class_<DirectPrefixTransfer>(m, "DirectPrefixTransfer")
      .def(py::init<DirectRuntime&, uint64_t, uint64_t,
                    std::vector<PrefixTensorDesc>, uint32_t, uint32_t, uint64_t>(),
           py::arg("rt"), py::arg("hbm_stage_addr"), py::arg("hbm_stage_bytes"),
           py::arg("kv_tensors"), py::arg("l2_max_kv_slots"),
           py::arg("l2_max_ckpt_slots"), py::arg("ckpt_total_bytes"),
           py::keep_alive<1, 2>())
      .def("packed_kv_block_bytes", &DirectPrefixTransfer::packed_kv_block_bytes)
      .def("ckpt_total_bytes", &DirectPrefixTransfer::ckpt_total_bytes)
      .def("l2_max_kv_slots", &DirectPrefixTransfer::l2_max_kv_slots)
      .def("l2_max_ckpt_slots", &DirectPrefixTransfer::l2_max_ckpt_slots)
      .def("blocks_per_wave", &DirectPrefixTransfer::blocks_per_wave)
      .def("num_pmmu_mapped_slabs", &DirectPrefixTransfer::num_pmmu_mapped_slabs)
      .def("num_host_slabs", &DirectPrefixTransfer::num_host_slabs)
      .def("edma_copy_kv_blocks", &DirectPrefixTransfer::edma_copy_kv_blocks,
           py::arg("src_kblks"), py::arg("dst_kblks"),
           py::call_guard<py::gil_scoped_release>())
      .def("edma_copy_slices", &DirectPrefixTransfer::edma_copy_slices,
           py::arg("src_addrs"), py::arg("dst_addrs"), py::arg("byte_sizes"),
           py::call_guard<py::gil_scoped_release>())
      .def("l2_save_kv_blocks", &DirectPrefixTransfer::l2_save_kv_blocks,
           py::arg("src_kblks"), py::arg("dst_l2_slots"),
           py::call_guard<py::gil_scoped_release>())
      .def("l2_load_kv_blocks", &DirectPrefixTransfer::l2_load_kv_blocks,
           py::arg("src_l2_slots"), py::arg("dst_kblks"),
           py::call_guard<py::gil_scoped_release>())
      .def("l2_save_recurrent", &DirectPrefixTransfer::l2_save_recurrent,
           py::arg("src_addrs"), py::arg("byte_sizes"), py::arg("dst_l2_ckpt_slot"),
           py::call_guard<py::gil_scoped_release>())
      .def("l2_load_recurrent", &DirectPrefixTransfer::l2_load_recurrent,
           py::arg("src_l2_ckpt_slot"), py::arg("dst_addrs"), py::arg("byte_sizes"),
           py::call_guard<py::gil_scoped_release>())
      .def("enqueue_l2_save_async", &DirectPrefixTransfer::enqueue_l2_save_async,
           py::arg("entry_id"), py::arg("src_rec_addrs"), py::arg("rec_byte_sizes"),
           py::arg("dst_l2_ckpt_slot"), py::arg("src_kblks"), py::arg("dst_l2_slots"),
           py::call_guard<py::gil_scoped_release>())
      .def("poll_completed_l2_saves", &DirectPrefixTransfer::poll_completed_l2_saves)
      .def("poll_failed_l2_saves", &DirectPrefixTransfer::poll_failed_l2_saves)
      .def("wait_all_async_saves", &DirectPrefixTransfer::wait_all_async_saves,
           py::call_guard<py::gil_scoped_release>())
      .def("num_inflight_async_saves", &DirectPrefixTransfer::num_inflight_async_saves)
      .def("stats", &DirectPrefixTransfer::stats);
}
