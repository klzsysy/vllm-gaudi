#include <tpc_kernel_lib_interface.h>
#include <cstdint>
#include <cstring>
#ifdef VLLM_QWEN4_TPC_BUNDLE
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#endif
#include "params.h"

using namespace tpc_lib_api;

extern "C" const unsigned char vllm_gdn_conv_start[], vllm_gdn_conv_end[];
extern "C" const unsigned char vllm_gdn_rec_norm_start[], vllm_gdn_rec_norm_end[];
extern "C" const unsigned char vllm_gdn_rec_norm_bf16_start[], vllm_gdn_rec_norm_bf16_end[];
extern "C" const unsigned char vllm_hc_combine_norm_start[], vllm_hc_combine_norm_end[];
extern "C" const unsigned char vllm_hc_gate_mix_start[], vllm_hc_gate_mix_end[];
extern "C" const unsigned char vllm_moe_silu_quant_start[], vllm_moe_silu_quant_end[];
extern "C" const unsigned char vllm_moe_router_topk_start[], vllm_moe_router_topk_end[];
extern "C" const unsigned char vllm_qk_norm_rope_start[], vllm_qk_norm_rope_end[];
extern "C" const unsigned char vllm_quant_fp8_start[], vllm_quant_fp8_end[];
extern "C" const unsigned char vllm_moe_fp8_w13_silu_start[], vllm_moe_fp8_w13_silu_end[];
extern "C" const unsigned char vllm_moe_fp8_w2_reduce_start[], vllm_moe_fp8_w2_reduce_end[];
extern "C" const unsigned char vllm_qsa_compress_start[], vllm_qsa_compress_end[];
extern "C" const unsigned char vllm_qsa_idx_s1_start[], vllm_qsa_idx_s1_end[];
extern "C" const unsigned char vllm_qsa_idx_s1r_start[], vllm_qsa_idx_s1r_end[];
extern "C" const unsigned char vllm_qsa_idx_s2_start[], vllm_qsa_idx_s2_end[];
extern "C" const unsigned char vllm_ple_lookup_fp8_start[], vllm_ple_lookup_fp8_end[];
extern "C" const unsigned char vllm_ple_dilated_conv_silu_start[], vllm_ple_dilated_conv_silu_end[];
extern "C" const unsigned char vllm_qsa_prefill_score_topk_start[], vllm_qsa_prefill_score_topk_end[];
extern "C" const unsigned char vllm_moe_bin_pack_start[], vllm_moe_bin_pack_end[];
extern "C" const unsigned char vllm_moe_unpermute_reduce_start[], vllm_moe_unpermute_reduce_end[];
extern "C" const unsigned char vllm_qsa_prefill_topk_summed_start[], vllm_qsa_prefill_topk_summed_end[];
extern "C" const unsigned char vllm_vocab_topk_bf16_start[], vllm_vocab_topk_bf16_end[];
extern "C" const unsigned char vllm_qsa_tile_union_pack_start[], vllm_qsa_tile_union_pack_end[];
extern "C" const unsigned char vllm_qsa_mask_unpack_start[], vllm_qsa_mask_unpack_end[];
extern "C" const unsigned char vllm_moe_plan256_start[], vllm_moe_plan256_end[];
extern "C" const unsigned char vllm_moe_fp8_w13_trans_start[], vllm_moe_fp8_w13_trans_end[];
extern "C" const unsigned char vllm_moe_fp8_w2_trans_start[], vllm_moe_fp8_w2_trans_end[];
extern "C" const unsigned char vllm_moe_sum_k_start[], vllm_moe_sum_k_end[];

static const char* const kGuids[] = {
    "vllm_qwen4_gdn_conv_bf16",
    "vllm_qwen4_gdn_rec_norm_f32",
    "vllm_qwen4_gdn_rec_norm_bf16",
    "vllm_qwen4_hc_combine_norm_bf16",
    "vllm_qwen4_hc_gate_mix_bf16",
    "vllm_qwen4_moe_silu_quant_fp8",
    "vllm_qwen4_moe_router_topk_f32",
    "vllm_qwen4_qk_norm_rope_bf16",
    "vllm_qwen4_quant_fp8",
    "vllm_qwen4_moe_fp8_w13_silu",
    "vllm_qwen4_moe_fp8_w2_reduce",
    "vllm_qwen4_qsa_compress_bf16",
    "vllm_qwen4_qsa_idx_s1_bf16",
    "vllm_qwen4_qsa_idx_s1r_f32",
    "vllm_qwen4_qsa_idx_s2_f32",
    "vllm_qwen4_ple_lookup_fp8",
    "vllm_qwen4_ple_dilated_conv_bf16",
    "vllm_qwen4_qsa_prefill_topk_bf16",
    "vllm_qwen4_moe_bin_pack_i32",
    "vllm_qwen4_moe_unpermute_reduce_bf16",
    "vllm_qwen4_qsa_prefill_topk_summed_bf16",
    "vllm_qwen4_vocab_topk_bf16",
    "vllm_qwen4_qsa_tile_union_pack_i32",
    "vllm_qwen4_qsa_mask_unpack_u8",
    "vllm_qwen4_moe_plan256_i32",
    "vllm_qwen4_moe_fp8_w13_trans",
    "vllm_qwen4_moe_fp8_w2_trans",
    "vllm_qwen4_moe_sum_k_bf16",
};
static constexpr uint32_t kNumGuids = sizeof(kGuids) / sizeof(kGuids[0]);

static inline uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

static void set_all_required(HabanaKernelInstantiation* out, uint32_t nin, uint32_t nout) {
    out->auxiliaryTensorNr = 0;
    for (uint32_t i = 0; i < nin; ++i) {
        std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[i].allRequired = 1;
    }
    for (uint32_t i = 0; i < nout; ++i) {
        std::memset(&out->outputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
        out->outputTensorAccessPattern[i].allRequired = 1;
        out->outputTensorAccessPattern[i].noRmwAccess = 1;
    }
}

static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* s, const unsigned char* e) {
    const uint32_t cap = out->kernel.elfSize;
    out->kernel.elfSize = static_cast<uint32_t>(e - s);
    if (!out->kernel.kernelElf || cap < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s, out->kernel.elfSize);
    return GLUE_SUCCESS;
}

static inline bool is_vllm_qwen4_guid(const char* name) {
    return name && std::strncmp(name, "vllm_qwen4_", 11) == 0;
}

#ifdef VLLM_QWEN4_TPC_BUNDLE
namespace {
struct BasePerfLib {
    void* handle = nullptr;
    pfnGetLibVersion get_lib_version = nullptr;
    pfnGetKernelGuids get_kernel_guids = nullptr;
    pfnGetShapeInference get_shape_inference = nullptr;
    pfnInstantiateTpcKernel instantiate_tpc_kernel = nullptr;
    pfnGetSupportedDataLayout get_supported_data_layouts = nullptr;
    using pfnGetSuggestedManipulation = GlueCodeReturn (*)(const HabanaKernelParams*, void*);
    pfnGetSuggestedManipulation get_suggested_manipulation = nullptr;
};

static const BasePerfLib& base_lib() {
    static BasePerfLib lib;
    static std::once_flag once;
    std::call_once(once, []() {
        const char* path = std::getenv("HABANA_BASE_TPC_LIB");
        if (!path || !path[0]) path = "/usr/lib/habanalabs/libtpc_kernels.so";
        lib.handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
        if (lib.handle) {
            lib.get_lib_version = reinterpret_cast<pfnGetLibVersion>(dlsym(lib.handle, "GetLibVersion"));
            lib.get_kernel_guids = reinterpret_cast<pfnGetKernelGuids>(dlsym(lib.handle, "GetKernelGuids"));
            lib.get_shape_inference = reinterpret_cast<pfnGetShapeInference>(dlsym(lib.handle, "GetShapeInference"));
            lib.instantiate_tpc_kernel = reinterpret_cast<pfnInstantiateTpcKernel>(dlsym(lib.handle, "InstantiateTpcKernel"));
            lib.get_supported_data_layouts = reinterpret_cast<pfnGetSupportedDataLayout>(dlsym(lib.handle, "GetSupportedDataLayouts"));
            lib.get_suggested_manipulation = reinterpret_cast<BasePerfLib::pfnGetSuggestedManipulation>(dlsym(lib.handle, "GetSuggestedManipulation"));
        }
    });
    return lib;
}
} // namespace

static uint64_t custom_kernels_version_hash() {
    struct Span { const unsigned char* s; const unsigned char* e; };
    const Span spans[] = {
        {vllm_gdn_conv_start, vllm_gdn_conv_end},
        {vllm_gdn_rec_norm_start, vllm_gdn_rec_norm_end},
        {vllm_gdn_rec_norm_bf16_start, vllm_gdn_rec_norm_bf16_end},
        {vllm_hc_combine_norm_start, vllm_hc_combine_norm_end},
        {vllm_hc_gate_mix_start, vllm_hc_gate_mix_end},
        {vllm_moe_silu_quant_start, vllm_moe_silu_quant_end},
        {vllm_moe_router_topk_start, vllm_moe_router_topk_end},
        {vllm_qk_norm_rope_start, vllm_qk_norm_rope_end},
        {vllm_quant_fp8_start, vllm_quant_fp8_end},
        {vllm_moe_fp8_w13_silu_start, vllm_moe_fp8_w13_silu_end},
        {vllm_moe_fp8_w2_reduce_start, vllm_moe_fp8_w2_reduce_end},
        {vllm_qsa_compress_start, vllm_qsa_compress_end},
        {vllm_qsa_idx_s1_start, vllm_qsa_idx_s1_end},
        {vllm_qsa_idx_s1r_start, vllm_qsa_idx_s1r_end},
        {vllm_qsa_idx_s2_start, vllm_qsa_idx_s2_end},
        {vllm_ple_lookup_fp8_start, vllm_ple_lookup_fp8_end},
        {vllm_ple_dilated_conv_silu_start, vllm_ple_dilated_conv_silu_end},
        {vllm_qsa_prefill_score_topk_start, vllm_qsa_prefill_score_topk_end},
        {vllm_moe_bin_pack_start, vllm_moe_bin_pack_end},
        {vllm_moe_unpermute_reduce_start, vllm_moe_unpermute_reduce_end},
        {vllm_qsa_prefill_topk_summed_start, vllm_qsa_prefill_topk_summed_end},
        {vllm_vocab_topk_bf16_start, vllm_vocab_topk_bf16_end},
        {vllm_qsa_tile_union_pack_start, vllm_qsa_tile_union_pack_end},
        {vllm_qsa_mask_unpack_start, vllm_qsa_mask_unpack_end},
        {vllm_moe_plan256_start, vllm_moe_plan256_end},
        {vllm_moe_fp8_w13_trans_start, vllm_moe_fp8_w13_trans_end},
        {vllm_moe_fp8_w2_trans_start, vllm_moe_fp8_w2_trans_end},
        {vllm_moe_sum_k_start, vllm_moe_sum_k_end},
    };
    uint64_t h = 14695981039346656037ULL;
    for (const auto& sp : spans) {
        for (const unsigned char* p = sp.s; p < sp.e; ++p) {
            h ^= static_cast<uint64_t>(*p);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

extern "C" uint64_t GetLibVersion() {
    const auto& b = base_lib();
    uint64_t base_ver = b.get_lib_version ? b.get_lib_version() : 1ULL;
    return base_ver ^ custom_kernels_version_hash();
}

extern "C" GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    const auto& b = base_lib();
    uint32_t cap = *count;
    uint32_t extra = (device == DEVICE_ID_GAUDI2) ? kNumGuids : 0;
    uint32_t base_count = 0;
    if (b.get_kernel_guids) {
        GlueCodeReturn r = b.get_kernel_guids(device, &base_count, nullptr);
        if (r != GLUE_SUCCESS) return r;
    }
    *count = base_count + extra;
    if (!guids) return GLUE_SUCCESS;
    if (cap < base_count + extra) return GLUE_INSUFFICIENT_ELF_BUFFER;
    if (b.get_kernel_guids && base_count > 0) {
        uint32_t bc = base_count;
        GlueCodeReturn r = b.get_kernel_guids(device, &bc, guids);
        if (r != GLUE_SUCCESS) return r;
    }
    for (uint32_t i = 0; i < extra; ++i) {
        std::memset(&guids[base_count + i], 0, sizeof(GuidInfo));
        std::strcpy(guids[base_count + i].name, kGuids[i]);
    }
    return GLUE_SUCCESS;
}

extern "C" GlueCodeReturn GetSupportedDataLayouts(
    const HabanaKernelParams* params, NodeDataLayouts* supportedLayouts, uint32_t* layoutCount) {
    if (params && is_vllm_qwen4_guid(params->guid.name)) {
        if (supportedLayouts && layoutCount && *layoutCount > 0) {
            supportedLayouts[0].inputTensorNr = params->inputTensorNr;
            supportedLayouts[0].outputTensorNr = params->outputTensorNr;
            supportedLayouts[0].shapeTensorNr = 0;
            for (uint32_t i = 0; i < params->inputTensorNr; ++i) {
                std::memset(supportedLayouts[0].inputs[i].layout, 0, MAX_TENSOR_DIM);
                std::memcpy(supportedLayouts[0].inputs[i].layout, "*****", 5);
            }
            for (uint32_t i = 0; i < params->outputTensorNr; ++i) {
                std::memset(supportedLayouts[0].outputs[i].layout, 0, MAX_TENSOR_DIM);
                std::memcpy(supportedLayouts[0].outputs[i].layout, "*****", 5);
            }
        }
        if (layoutCount) *layoutCount = 1;
        return GLUE_SUCCESS;
    }
    const auto& b = base_lib();
    return b.get_supported_data_layouts ? b.get_supported_data_layouts(params, supportedLayouts, layoutCount) : GLUE_NODE_NOT_FOUND;
}

extern "C" GlueCodeReturn GetSuggestedManipulation(const HabanaKernelParams* params, void* suggestion) {
    if (params && is_vllm_qwen4_guid(params->guid.name)) return GLUE_NODE_NOT_FOUND;
    const auto& b = base_lib();
    return b.get_suggested_manipulation ? b.get_suggested_manipulation(params, suggestion) : GLUE_NODE_NOT_FOUND;
}
#else
extern "C" uint64_t GetLibVersion() { return 1; }

extern "C" GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    const uint32_t cap = *count;
    *count = (device == DEVICE_ID_GAUDI2) ? kNumGuids : 0;
    if (guids && cap >= kNumGuids && *count) {
        for (uint32_t i = 0; i < kNumGuids; ++i) {
            std::memset(&guids[i], 0, sizeof(GuidInfo));
            std::strcpy(guids[i].name, kGuids[i]);
        }
    }
    return GLUE_SUCCESS;
}
#endif

extern "C" GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    const char* name = (p->pGuid ? p->pGuid : &p->guid)->name;
#ifdef VLLM_QWEN4_TPC_BUNDLE
    if (!is_vllm_qwen4_guid(name)) {
        const auto& b = base_lib();
        return b.get_shape_inference ? b.get_shape_inference(device, p, out) : GLUE_NODE_NOT_FOUND;
    }
#endif
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;

    if (!std::strcmp(name, "vllm_qwen4_gdn_conv_bf16")) {
        const auto& xg = p->inputTensors[0]->geometry;
        const auto& cg = p->inputTensors[1]->geometry;
        out->outputTensors[0]->geometry = xg;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 3;
        o1.dataType = DATA_BF16;
        o1.maxSizes[0] = o1.minSizes[0] = xg.maxSizes[0];
        o1.maxSizes[1] = o1.minSizes[1] = cg.maxSizes[1];
        o1.maxSizes[2] = o1.minSizes[2] = xg.maxSizes[1];
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_gdn_rec_norm_f32") || !std::strcmp(name, "vllm_qwen4_gdn_rec_norm_bf16")) {
        const auto& st = p->inputTensors[0]->geometry;
        const auto& zg = p->inputTensors[3]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = st;
        o0.maxSizes[3] = o0.minSizes[3] = zg.maxSizes[1];
        out->outputTensors[1]->geometry = zg;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_hc_combine_norm_bf16")) {
        const auto& hg = p->inputTensors[0]->geometry;
        out->outputTensors[0]->geometry = hg;
        out->outputTensors[1]->geometry = hg;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_hc_gate_mix_bf16")) {
        const auto& ug = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = ug;
        o0.maxSizes[0] = o0.minSizes[0] = ug.maxSizes[0] / 4;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_silu_quant_fp8")) {
        const auto& gu = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = gu;
        o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = gu.maxSizes[0] / 2;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = gu;
        o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = 1;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_router_topk_f32")) {
        const auto* prm = static_cast<const VllmMoeRouterTopkParams*>(p->nodeParams.nodeParams);
        const auto& lg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = lg;
        o0.dataType = DATA_F32;
        o0.maxSizes[0] = o0.minSizes[0] = static_cast<uint64_t>(prm->topk);
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = lg;
        o1.dataType = DATA_I32;
        o1.maxSizes[0] = o1.minSizes[0] = static_cast<uint64_t>(prm->topk);
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_qk_norm_rope_bf16")) {
        const auto* prm = static_cast<const VllmQkNormRopeParams*>(p->nodeParams.nodeParams);
        const auto& qkv = p->inputTensors[0]->geometry;
        const uint64_t rows = qkv.maxSizes[1];
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3;
        o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = 256;
        o0.maxSizes[1] = o0.minSizes[1] = static_cast<uint64_t>(prm->num_heads);
        o0.maxSizes[2] = o0.minSizes[2] = rows;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = o0;
        o1.maxSizes[1] = o1.minSizes[1] = static_cast<uint64_t>(prm->num_kv_heads);
        out->outputTensors[2]->geometry = o0;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_quant_fp8")) {
        const auto& xg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = xg;
        o0.dataType = DATA_F8_143;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = xg;
        o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = 1;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_fp8_w13_silu")) {
        const auto& xg = p->inputTensors[0]->geometry;
        const auto& wg = p->inputTensors[2]->geometry;
        const auto& tg = p->inputTensors[4]->geometry;
        const uint64_t tokens = xg.maxSizes[1];
        const uint64_t topk = tg.maxSizes[0];
        const uint64_t inter_dim = wg.maxSizes[1] / 2;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3;
        o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = inter_dim;
        o0.maxSizes[1] = o0.minSizes[1] = topk;
        o0.maxSizes[2] = o0.minSizes[2] = tokens;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 3;
        o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = 1;
        o1.maxSizes[1] = o1.minSizes[1] = topk;
        o1.maxSizes[2] = o1.minSizes[2] = tokens;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_fp8_w2_reduce")) {
        const auto& ag = p->inputTensors[0]->geometry;
        const auto& wg = p->inputTensors[2]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 2;
        o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = wg.maxSizes[1];
        o0.maxSizes[1] = o0.minSizes[1] = ag.maxSizes[2];
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_compress_bf16")) {
        const auto& rkg = p->inputTensors[0]->geometry; // [128, S, B]
        const uint64_t seq_len = rkg.maxSizes[1];
        const uint64_t bsz = rkg.maxSizes[2];
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3;
        o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = 128;
        o0.maxSizes[1] = o0.minSizes[1] = 32;
        o0.maxSizes[2] = o0.minSizes[2] = bsz;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1;
        o1.dataType = DATA_I32;
        o1.maxSizes[0] = o1.minSizes[0] = bsz;
        auto& o2 = out->outputTensors[2]->geometry;
        std::memset(&o2, 0, sizeof(TensorGeometry));
        o2.dims = 4;
        o2.dataType = DATA_BF16;
        o2.maxSizes[0] = o2.minSizes[0] = 128;
        o2.maxSizes[1] = o2.minSizes[1] = 4;
        o2.maxSizes[2] = o2.minSizes[2] = seq_len;
        o2.maxSizes[3] = o2.minSizes[3] = bsz;
        auto& o3 = out->outputTensors[3]->geometry;
        std::memset(&o3, 0, sizeof(TensorGeometry));
        o3.dims = 4;
        o3.dataType = DATA_I32;
        o3.maxSizes[0] = o3.minSizes[0] = 3;
        o3.maxSizes[1] = o3.minSizes[1] = 4;
        o3.maxSizes[2] = o3.minSizes[2] = seq_len;
        o3.maxSizes[3] = o3.minSizes[3] = bsz;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_idx_s1_bf16")) {
        const auto& qg = p->inputTensors[0]->geometry; // [128, 4, L, B]
        const auto& btg = p->inputTensors[2]->geometry; // [max_blks, B]
        const uint64_t seq_len = qg.maxSizes[2];
        const uint64_t bsz = qg.maxSizes[3];
        const uint64_t max_blks = btg.maxSizes[0];
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3;
        o0.dataType = DATA_F32;
        o0.maxSizes[0] = o0.minSizes[0] = max_blks * 32;
        o0.maxSizes[1] = o0.minSizes[1] = seq_len;
        o0.maxSizes[2] = o0.minSizes[2] = bsz;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_idx_s1r_f32")) {
        const auto* prm = static_cast<const VllmQsaIdxS1Params*>(p->nodeParams.nodeParams);
        const auto& sg = p->inputTensors[0]->geometry; // [max_blks*32, L, B]
        const uint64_t seq_len = sg.maxSizes[1];
        const uint64_t bsz = sg.maxSizes[2];
        const uint64_t nchunks = static_cast<uint64_t>(prm->num_chunks);
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 4;
        o0.dataType = DATA_F32;
        o0.maxSizes[0] = o0.minSizes[0] = 512;
        o0.maxSizes[1] = o0.minSizes[1] = nchunks;
        o0.maxSizes[2] = o0.minSizes[2] = seq_len;
        o0.maxSizes[3] = o0.minSizes[3] = bsz;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = o0;
        o1.dataType = DATA_I32;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_idx_s2_f32")) {
        const auto& cg = p->inputTensors[0]->geometry; // [total_cand, L, B]
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3;
        o0.dataType = DATA_I32;
        o0.maxSizes[0] = o0.minSizes[0] = 512;
        o0.maxSizes[1] = o0.minSizes[1] = cg.maxSizes[1];
        o0.maxSizes[2] = o0.minSizes[2] = cg.maxSizes[2];
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_ple_lookup_fp8")) {
        const auto* prm = static_cast<const VllmPleLookupFp8Params*>(p->nodeParams.nodeParams);
        const auto& tg = p->inputTensors[0]->geometry;  // [L, B]
        const auto& szg = p->inputTensors[8]->geometry; // [ngram_heads]
        const uint64_t seq_len = tg.maxSizes[0];
        const uint64_t bsz = tg.maxSizes[1];
        const uint64_t nheads = szg.maxSizes[0];
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 2;
        o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = nheads * 128;
        o0.maxSizes[1] = o0.minSizes[1] = bsz * seq_len;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 2;
        o1.dataType = DATA_I32;
        o1.maxSizes[0] = o1.minSizes[0] = 2;
        o1.maxSizes[1] = o1.minSizes[1] = prm->per_tok_hist ? (bsz * seq_len) : bsz;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_ple_dilated_conv_bf16")) {
        const auto& xg = p->inputTensors[0]->geometry;
        out->outputTensors[0]->geometry = xg;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 3;
        o1.dataType = DATA_BF16;
        o1.maxSizes[0] = o1.minSizes[0] = xg.maxSizes[0];
        o1.maxSizes[1] = o1.minSizes[1] = 9;
        o1.maxSizes[2] = o1.minSizes[2] = xg.maxSizes[1];
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_prefill_topk_bf16")) {
        const auto& lg = p->inputTensors[0]->geometry; // [n_grps, 4, L, B]
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3;
        o0.dataType = DATA_F32;
        o0.maxSizes[0] = o0.minSizes[0] = 512;
        o0.maxSizes[1] = o0.minSizes[1] = lg.maxSizes[2];
        o0.maxSizes[2] = o0.minSizes[2] = lg.maxSizes[3];
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = o0;
        o1.dataType = DATA_I32;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_bin_pack_i32")) {
        const auto* prm = static_cast<const VllmMoeBinPackParams*>(p->nodeParams.nodeParams);
        const auto& tg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 1;
        o0.dataType = DATA_I32;
        o0.maxSizes[0] = o0.minSizes[0] =
            static_cast<uint64_t>(prm->m_tiles) * static_cast<uint64_t>(prm->tile_sz);
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1;
        o1.dataType = DATA_I32;
        o1.maxSizes[0] = o1.minSizes[0] = tg.maxSizes[0];
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_unpermute_reduce_bf16")) {
        const auto& eg = p->inputTensors[0]->geometry; // [H, EC]
        const auto& sg = p->inputTensors[1]->geometry; // [K, T]
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 2;
        o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = eg.maxSizes[0];
        o0.maxSizes[1] = o0.minSizes[1] = sg.maxSizes[1];
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_prefill_topk_summed_bf16")) {
        const auto& sg = p->inputTensors[0]->geometry; // [n_grps, L, B]
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3;
        o0.dataType = DATA_F32;
        o0.maxSizes[0] = o0.minSizes[0] = 512;
        o0.maxSizes[1] = o0.minSizes[1] = sg.maxSizes[1];
        o0.maxSizes[2] = o0.minSizes[2] = sg.maxSizes[2];
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = o0;
        o1.dataType = DATA_I32;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_vocab_topk_bf16")) {
        const auto* prm = static_cast<const VllmVocabTopkParams*>(p->nodeParams.nodeParams);
        const auto& rg = p->inputTensors[1]->geometry; // [R]
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 2;
        o0.dataType = DATA_F32;
        o0.maxSizes[0] = o0.minSizes[0] = static_cast<uint64_t>(prm->k_cap);
        o0.maxSizes[1] = o0.minSizes[1] = rg.maxSizes[0];
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = o0;
        o1.dataType = DATA_I32;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_tile_union_pack_i32")) {
        const auto* prm = static_cast<const VllmQsaTileUnionPackParams*>(p->nodeParams.nodeParams);
        const auto& sg = p->inputTensors[0]->geometry; // [N, nt]
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 2;
        o0.dataType = DATA_I32;
        o0.maxSizes[0] = o0.minSizes[0] = static_cast<uint64_t>(prm->u_cap);
        o0.maxSizes[1] = o0.minSizes[1] = sg.maxSizes[1];
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 3;
        o1.dataType = DATA_I32;
        o1.maxSizes[0] = o1.minSizes[0] = static_cast<uint64_t>(prm->u_cap / 4);
        o1.maxSizes[1] = o1.minSizes[1] = static_cast<uint64_t>(prm->t_q);
        o1.maxSizes[2] = o1.minSizes[2] = sg.maxSizes[1];
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_plan256_i32")) {
        const auto* prm = static_cast<const VllmMoePlan256Params*>(p->nodeParams.nodeParams);
        const auto& tg = p->inputTensors[0]->geometry; // [K, T]
        const uint64_t topk = tg.maxSizes[0];
        const uint64_t tokens = tg.maxSizes[1];
        const uint64_t total_tk = tokens * topk;
        uint64_t max_u = (total_tk > 8) ? total_tk : 8;
        if (max_u > 256) max_u = 256;
        uint64_t max_m = (tokens > 16) ? tokens : 16;
        if (max_m > 128) max_m = 128;
        uint64_t max_groups = (total_tk / 4) + max_u;
        if (max_groups > total_tk) max_groups = total_tk;
        const uint64_t nh = static_cast<uint64_t>(prm->n_halves);
        const uint64_t nc = static_cast<uint64_t>(prm->n_chunks);
        uint64_t max_q1 = (max_groups * nh + 23) / 24 + 8;
        if (max_q1 < 8) max_q1 = 8;
        uint64_t q2a = (max_groups * ((nc + 7) / 8) + 23) / 24 + 16;
        uint64_t q2b = (64 * nc + 23) / 24 + 8;
        uint64_t max_q2 = (q2a > q2b) ? q2a : q2b;
        if (max_q2 < 16) max_q2 = 16;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 1; o0.dataType = DATA_I32;
        o0.maxSizes[0] = o0.minSizes[0] = max_u + 1;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 2; o1.dataType = DATA_I32;
        o1.maxSizes[0] = o1.minSizes[0] = max_m;
        o1.maxSizes[1] = o1.minSizes[1] = max_u;
        auto& o2 = out->outputTensors[2]->geometry;
        std::memset(&o2, 0, sizeof(TensorGeometry));
        o2.dims = 2; o2.dataType = DATA_I32;
        o2.maxSizes[0] = o2.minSizes[0] = max_q1 + 1;
        o2.maxSizes[1] = o2.minSizes[1] = 24;
        auto& o3 = out->outputTensors[3]->geometry;
        std::memset(&o3, 0, sizeof(TensorGeometry));
        o3.dims = 2; o3.dataType = DATA_I32;
        o3.maxSizes[0] = o3.minSizes[0] = max_q2 + 1;
        o3.maxSizes[1] = o3.minSizes[1] = 24;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_fp8_w13_trans")) {
        const auto* prm = static_cast<const VllmMoeFp8W13TransParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0]->geometry; // [H, T]
        const auto& wg = p->inputTensors[2]->geometry; // [2*I, H, E]
        const uint64_t tokens = xg.maxSizes[1];
        const uint64_t topk = static_cast<uint64_t>(prm->topk);
        const uint64_t inter_dim = wg.maxSizes[0] / 2;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = inter_dim;
        o0.maxSizes[1] = o0.minSizes[1] = topk;
        o0.maxSizes[2] = o0.minSizes[2] = tokens;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 3; o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = inter_dim / 256;
        o1.maxSizes[1] = o1.minSizes[1] = topk;
        o1.maxSizes[2] = o1.minSizes[2] = tokens;
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_fp8_w2_trans")) {
        const auto& ag = p->inputTensors[0]->geometry; // [I, K, T]
        const auto& wg = p->inputTensors[2]->geometry; // [H, I, E]
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 3; o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = wg.maxSizes[0];
        o0.maxSizes[1] = o0.minSizes[1] = ag.maxSizes[1];
        o0.maxSizes[2] = o0.minSizes[2] = ag.maxSizes[2];
        return GLUE_SUCCESS;
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_sum_k_bf16")) {
        const auto& yg = p->inputTensors[0]->geometry; // [H, K, T]
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 2; o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = yg.maxSizes[0];
        o0.maxSizes[1] = o0.minSizes[1] = yg.maxSizes[2];
        return GLUE_SUCCESS;
    }

    return GLUE_NODE_NOT_FOUND;
}

extern "C" GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    const char* name = p->guid.name;
#ifdef VLLM_QWEN4_TPC_BUNDLE
    if (!is_vllm_qwen4_guid(name)) {
        const auto& b = base_lib();
        return b.instantiate_tpc_kernel ? b.instantiate_tpc_kernel(p, out) : GLUE_NODE_NOT_FOUND;
    }
#endif
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;

    if (!std::strcmp(name, "vllm_qwen4_gdn_conv_bf16")) {
        if (p->inputTensorNr != 5 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmGdnConvParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        const auto& cg = p->inputTensors[1].geometry;
        const auto& lg = p->inputTensors[4].geometry;
        const int channels = int(xg.maxSizes[0]);
        const int batches = int(lg.maxSizes[0]);
        const int seq_len = prm->seq_len;
        const int st_len = int(cg.maxSizes[1]);
        const int num_slots = int(cg.maxSizes[2]);
        if (seq_len < 1 || seq_len > 8 || st_len < 3 || (channels % 128) != 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(channels), uint32_t(batches), uint32_t(seq_len),
            uint32_t(st_len), uint32_t(num_slots), uint32_t(prm->has_bias),
        };
        out->indexSpaceRank = 2;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(channels / 128);
        out->indexSpaceGeometry[1] = static_cast<uint64_t>(batches);
        set_all_required(out, 5, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 6;
        return copy_elf(out, vllm_gdn_conv_start, vllm_gdn_conv_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_gdn_rec_norm_f32") || !std::strcmp(name, "vllm_qwen4_gdn_rec_norm_bf16")) {
        if (p->inputTensorNr != 8 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const bool is_bf16 = !std::strcmp(name, "vllm_qwen4_gdn_rec_norm_bf16");
        const auto* prm = static_cast<const VllmGdnRecNormParams*>(p->nodeParams.nodeParams);
        const auto& st = p->inputTensors[0].geometry;
        const auto& lg = p->inputTensors[7].geometry;
        if (st.dims != 4 || prm->v_hd != 128 || prm->seq_len < 1 || prm->seq_len > 8)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (is_bf16) {
            if (st.dataType != DATA_BF16 || st.maxSizes[0] != 128 || st.maxSizes[1] != 16)
                return GLUE_INCOMPATIBLE_INPUT_SIZE;
        } else {
            if (st.dataType != DATA_F32 || st.maxSizes[0] != 64 || st.maxSizes[1] != 32)
                return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
        const int batches = int(lg.maxSizes[0]);
        const int num_slots = int(st.maxSizes[3]);
        uint32_t sp[] = {
            uint32_t(batches), uint32_t(prm->seq_len), uint32_t(prm->kh),
            uint32_t(prm->vh), uint32_t(num_slots), f2u(prm->eps), uint32_t(prm->gate_is_sigmoid),
        };
        out->indexSpaceRank = 2;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(prm->vh);
        out->indexSpaceGeometry[1] = static_cast<uint64_t>(batches);
        out->preferredSplitDim = 0;
        set_all_required(out, 8, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 7;
        return is_bf16
            ? copy_elf(out, vllm_gdn_rec_norm_bf16_start, vllm_gdn_rec_norm_bf16_end)
            : copy_elf(out, vllm_gdn_rec_norm_start, vllm_gdn_rec_norm_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_hc_combine_norm_bf16")) {
        if (p->inputTensorNr != 4 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmHcCombineNormParams*>(p->nodeParams.nodeParams);
        const auto& hg = p->inputTensors[0].geometry;
        const int hyper_h = int(hg.maxSizes[0]);
        const int rows = int(hg.maxSizes[1]);
        const int hc_count = 4;
        const int hidden_size = hyper_h / hc_count;
        if ((hyper_h % hc_count) != 0 || (hidden_size % 128) != 0 || hidden_size > 3072)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        const int mode_per_row = (rows > 24) ? 1 : 0;
        uint32_t sp[] = {
            uint32_t(hidden_size), uint32_t(hc_count), uint32_t(rows),
            uint32_t(prm->has_prev), uint32_t(prm->has_inj), f2u(prm->eps),
            uint32_t(mode_per_row),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(mode_per_row ? rows : (rows * hc_count));
        out->preferredSplitDim = 0;
        set_all_required(out, 4, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 7;
        return copy_elf(out, vllm_hc_combine_norm_start, vllm_hc_combine_norm_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_hc_gate_mix_bf16")) {
        if (p->inputTensorNr != 2 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto& ug = p->inputTensors[0].geometry;
        const int hyper_h = int(ug.maxSizes[0]);
        const int rows = int(ug.maxSizes[1]);
        const int hc_count = 4;
        const int hidden_size = hyper_h / hc_count;
        if ((hyper_h % hc_count) != 0 || (hidden_size % 128) != 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        const int mode_per_row = (rows >= 24) ? 1 : 0;
        uint32_t sp[] = {
            uint32_t(hidden_size), uint32_t(hc_count), uint32_t(rows), uint32_t(mode_per_row),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(
            mode_per_row ? rows : (rows * (hidden_size / 128)));
        out->preferredSplitDim = 0;
        set_all_required(out, 2, 1);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, vllm_hc_gate_mix_start, vllm_hc_gate_mix_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_silu_quant_fp8")) {
        if (p->inputTensorNr != 1 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmMoeSiluQuantParams*>(p->nodeParams.nodeParams);
        const auto& gu = p->inputTensors[0].geometry;
        const int inter_dim = int(gu.maxSizes[0] / 2);
        const int rows = int(gu.maxSizes[1]);
        if ((gu.maxSizes[0] % 512) != 0 || inter_dim > 2048)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {uint32_t(inter_dim), uint32_t(rows), f2u(prm->fp8_max)};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(rows);
        set_all_required(out, 1, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, vllm_moe_silu_quant_start, vllm_moe_silu_quant_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_router_topk_f32")) {
        if (p->inputTensorNr != 1 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmMoeRouterTopkParams*>(p->nodeParams.nodeParams);
        const auto& lg = p->inputTensors[0].geometry;
        const int num_experts = int(lg.maxSizes[0]);
        const int rows = int(lg.maxSizes[1]);
        if (num_experts < 1 || num_experts > 512 || prm->topk < 1 || prm->topk > 64)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(num_experts), uint32_t(rows), uint32_t(prm->topk), uint32_t(prm->renormalize),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(rows);
        set_all_required(out, 1, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, vllm_moe_router_topk_start, vllm_moe_router_topk_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_qk_norm_rope_bf16")) {
        if (p->inputTensorNr != 4 || p->outputTensorNr != 3) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmQkNormRopeParams*>(p->nodeParams.nodeParams);
        const auto& qkv = p->inputTensors[0].geometry;
        const int rows = int(qkv.maxSizes[1]);
        uint32_t sp[] = {
            uint32_t(prm->num_heads), uint32_t(prm->num_kv_heads),
            uint32_t(rows), uint32_t(prm->add_one), f2u(prm->eps),
        };
        out->indexSpaceRank = 2;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(prm->num_heads + prm->num_kv_heads);
        out->indexSpaceGeometry[1] = static_cast<uint64_t>((rows + 63) / 64);
        out->preferredSplitDim = (rows >= 1536) ? 1 : 0;
        set_all_required(out, 4, 3);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, vllm_qk_norm_rope_start, vllm_qk_norm_rope_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_quant_fp8")) {
        if (p->inputTensorNr != 1 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmQuantFp8Params*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        const int cols = int(xg.maxSizes[0]);
        const int rows = int(xg.maxSizes[1]);
        if (cols < 256 || (cols % 256) != 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {uint32_t(cols), uint32_t(rows), f2u(prm->fp8_max)};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(rows);
        set_all_required(out, 1, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, vllm_quant_fp8_start, vllm_quant_fp8_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_fp8_w13_silu")) {
        if (p->inputTensorNr != 5 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmMoeFp8W13Params*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        const auto& wg = p->inputTensors[2].geometry;
        const auto& tg = p->inputTensors[4].geometry;
        const int hidden_size = int(xg.maxSizes[0]);
        const int tokens = int(xg.maxSizes[1]);
        const int topk = int(tg.maxSizes[0]);
        const int inter_dim = int(wg.maxSizes[1] / 2);
        const int num_experts = int(wg.maxSizes[2]);
        if (hidden_size < 256 || (hidden_size % 256) != 0 || hidden_size > 4096 ||
            inter_dim < 256 || (inter_dim % 256) != 0 || inter_dim > 2048 ||
            tokens < 1 || topk < 1)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(tokens), uint32_t(topk), uint32_t(inter_dim),
            uint32_t(hidden_size), uint32_t(num_experts), f2u(prm->fp8_max),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(tokens * topk);
        set_all_required(out, 5, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 6;
        return copy_elf(out, vllm_moe_fp8_w13_silu_start, vllm_moe_fp8_w13_silu_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_fp8_w2_reduce")) {
        if (p->inputTensorNr != 6 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto& ag = p->inputTensors[0].geometry;
        const auto& wg = p->inputTensors[2].geometry;
        const int inter_dim = int(ag.maxSizes[0]);
        const int topk = int(ag.maxSizes[1]);
        const int tokens = int(ag.maxSizes[2]);
        const int hidden_size = int(wg.maxSizes[1]);
        const int num_experts = int(wg.maxSizes[2]);
        if (inter_dim < 256 || (inter_dim % 256) != 0 || inter_dim > 2048 ||
            hidden_size < 64 || (hidden_size % 64) != 0 || tokens < 1 || topk < 1)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(tokens), uint32_t(topk), uint32_t(inter_dim),
            uint32_t(hidden_size), uint32_t(num_experts),
        };
        out->indexSpaceRank = 2;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(hidden_size / 64);
        out->indexSpaceGeometry[1] = static_cast<uint64_t>(tokens);
        set_all_required(out, 6, 1);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, vllm_moe_fp8_w2_reduce_start, vllm_moe_fp8_w2_reduce_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_compress_bf16")) {
        if (p->inputTensorNr != 10 || p->outputTensorNr != 4) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmQsaCompressParams*>(p->nodeParams.nodeParams);
        const auto& rkg = p->inputTensors[0].geometry;  // [128, S, B]
        const auto& btg = p->inputTensors[3].geometry;  // [max_blks, B]
        const auto& rrg = p->inputTensors[5].geometry;  // [128, 4, num_slots]
        const auto& csg = p->inputTensors[8].geometry;  // [64, max_pos]
        const auto& ccg = p->inputTensors[9].geometry;  // [128, 32, num_blks_p1]
        const int seq_len = int(rkg.maxSizes[1]);
        const int bsz = int(rkg.maxSizes[2]);
        const int max_blks = int(btg.maxSizes[0]);
        const int num_slots = int(rrg.maxSizes[2]);
        const int max_pos = int(csg.maxSizes[1]);
        const int num_blks_p1 = int(ccg.maxSizes[2]);
        if (rkg.maxSizes[0] != 128 || seq_len < 1 || seq_len > 4 ||
            ccg.maxSizes[0] != 128 || ccg.maxSizes[1] != 32 || csg.maxSizes[0] != 64)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(bsz), uint32_t(seq_len), uint32_t(max_blks), uint32_t(num_slots),
            uint32_t(num_blks_p1), uint32_t(max_pos),
            uint32_t(prm->mrope_sec_h), uint32_t(prm->mrope_sec_w), f2u(prm->eps),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(bsz);
        set_all_required(out, 10, 4);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 9;
        return copy_elf(out, vllm_qsa_compress_start, vllm_qsa_compress_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_idx_s1_bf16")) {
        if (p->inputTensorNr != 4 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmQsaIdxS1Params*>(p->nodeParams.nodeParams);
        const auto& qg = p->inputTensors[0].geometry;   // [128, 4, L, B]
        const auto& cg = p->inputTensors[1].geometry;   // [128, 32, num_blks_p1]
        const auto& btg = p->inputTensors[2].geometry;  // [max_blks, B]
        const int seq_len = int(qg.maxSizes[2]);
        const int bsz = int(qg.maxSizes[3]);
        const int max_blks = int(btg.maxSizes[0]);
        const int num_blks_p1 = int(cg.maxSizes[2]);
        const int num_chunks = prm->num_chunks;
        if (qg.maxSizes[0] != 128 || qg.maxSizes[1] != 4 ||
            cg.maxSizes[0] != 128 || cg.maxSizes[1] != 32 ||
            num_chunks < 1 || num_chunks > 64)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(bsz), uint32_t(seq_len), uint32_t(max_blks),
            uint32_t(num_blks_p1), uint32_t(num_chunks),
        };
        out->indexSpaceRank = 2;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(num_chunks);
        out->indexSpaceGeometry[1] = static_cast<uint64_t>(bsz);
        out->preferredSplitDim = 0;
        set_all_required(out, 4, 1);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, vllm_qsa_idx_s1_start, vllm_qsa_idx_s1_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_idx_s1r_f32")) {
        if (p->inputTensorNr != 2 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmQsaIdxS1Params*>(p->nodeParams.nodeParams);
        const auto& sg = p->inputTensors[0].geometry;   // [max_blks*32, L, B]
        const int max_grps = int(sg.maxSizes[0]);
        const int seq_len = int(sg.maxSizes[1]);
        const int bsz = int(sg.maxSizes[2]);
        const int num_chunks = prm->num_chunks;
        if ((max_grps % 32) != 0 || max_grps < 32 || num_chunks < 1 || num_chunks > 64)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        const int max_blks = max_grps / 32;
        uint32_t sp[] = {
            uint32_t(bsz), uint32_t(seq_len), uint32_t(max_blks), uint32_t(num_chunks),
        };
        out->indexSpaceRank = 2;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(num_chunks);
        out->indexSpaceGeometry[1] = static_cast<uint64_t>(bsz);
        out->preferredSplitDim = 0;
        set_all_required(out, 2, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, vllm_qsa_idx_s1r_start, vllm_qsa_idx_s1r_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_idx_s2_f32")) {
        if (p->inputTensorNr != 3 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto& cg = p->inputTensors[0].geometry; // [total_cand, L, B]
        const int total_cand = int(cg.maxSizes[0]);
        const int seq_len = int(cg.maxSizes[1]);
        const int bsz = int(cg.maxSizes[2]);
        if (total_cand < 512 || (total_cand % 64) != 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {uint32_t(bsz), uint32_t(seq_len), uint32_t(total_cand)};
        out->indexSpaceRank = 2;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(seq_len);
        out->indexSpaceGeometry[1] = static_cast<uint64_t>(bsz);
        set_all_required(out, 3, 1);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, vllm_qsa_idx_s2_start, vllm_qsa_idx_s2_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_ple_lookup_fp8")) {
        if (p->inputTensorNr != 11 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmPleLookupFp8Params*>(p->nodeParams.nodeParams);
        const auto& tg = p->inputTensors[0].geometry;   // [L, B]
        const auto& hg = p->inputTensors[1].geometry;   // [2, num_slots]
        const auto& wg = p->inputTensors[5].geometry;   // [128, org_vocab_size]
        const auto& sg = p->inputTensors[6].geometry;   // [num_shards]
        const auto& szg = p->inputTensors[8].geometry;  // [ngram_heads]
        const int seq_len = int(tg.maxSizes[0]);
        const int bsz = int(tg.maxSizes[1]);
        const int num_slots = int(hg.maxSizes[1]);
        const int org_vocab_size = int(wg.maxSizes[1]);
        const int num_shards = int(sg.maxSizes[0]);
        const int ngram_heads = int(szg.maxSizes[0]);
        if (hg.maxSizes[0] != 2 || wg.maxSizes[0] != 128 || ngram_heads < 1 ||
            prm->heads_per_ngram < 1 || seq_len < 1 || bsz < 1)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(bsz), uint32_t(seq_len), uint32_t(num_slots), uint32_t(org_vocab_size),
            uint32_t(prm->shard_size), uint32_t(prm->shard_recip), uint32_t(num_shards),
            uint32_t(ngram_heads), uint32_t(prm->heads_per_ngram),
            uint32_t(prm->eos_token_id), uint32_t(prm->per_tok_hist),
        };
        out->indexSpaceRank = 3;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(ngram_heads);
        out->indexSpaceGeometry[1] = static_cast<uint64_t>(seq_len);
        out->indexSpaceGeometry[2] = static_cast<uint64_t>(bsz);
        out->preferredSplitDim = (seq_len >= 24) ? 1 : 0;
        set_all_required(out, 11, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 11;
        return copy_elf(out, vllm_ple_lookup_fp8_start, vllm_ple_lookup_fp8_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_ple_dilated_conv_bf16")) {
        if (p->inputTensorNr != 4 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmPleDilatedConvParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        const auto& cg = p->inputTensors[1].geometry;
        const auto& lg = p->inputTensors[3].geometry;
        const int channels = int(xg.maxSizes[0]);
        const int batches = int(lg.maxSizes[0]);
        const int seq_len = prm->seq_len;
        const int num_slots = int(cg.maxSizes[2]);
        if (seq_len < 1 || seq_len > 8 || cg.maxSizes[1] != 9 || (channels % 128) != 0)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(channels), uint32_t(batches), uint32_t(seq_len), uint32_t(num_slots),
        };
        out->indexSpaceRank = 2;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(channels / 128);
        out->indexSpaceGeometry[1] = static_cast<uint64_t>(batches);
        set_all_required(out, 4, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, vllm_ple_dilated_conv_silu_start, vllm_ple_dilated_conv_silu_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_prefill_topk_bf16")) {
        if (p->inputTensorNr != 5 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmQsaPrefillTopkParams*>(p->nodeParams.nodeParams);
        const auto& lg = p->inputTensors[0].geometry; // [n_grps, 4, L, B]
        const int n_grps = int(lg.maxSizes[0]);
        const int n_heads = int(lg.maxSizes[1]);
        const int seq_len = int(lg.maxSizes[2]);
        const int bsz = int(lg.maxSizes[3]);
        if (n_heads != 4 || n_grps < 512 || n_grps > 8192 || (n_grps % 64) != 0 ||
            seq_len < 1 || bsz < 1)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(bsz), uint32_t(seq_len), uint32_t(n_grps), uint32_t(prm->has_prev),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(bsz * seq_len);
        out->preferredSplitDim = 0;
        set_all_required(out, 5, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, vllm_qsa_prefill_score_topk_start, vllm_qsa_prefill_score_topk_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_bin_pack_i32")) {
        if (p->inputTensorNr != 5 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmMoeBinPackParams*>(p->nodeParams.nodeParams);
        const auto& tg = p->inputTensors[0].geometry;  // [N]
        const auto& wg = p->inputTensors[1].geometry;  // [num_experts, num_workers]
        const int total_items = int(tg.maxSizes[0]);
        const int num_experts = int(wg.maxSizes[0]);
        const int num_workers = int(wg.maxSizes[1]);
        const int slice_len = prm->slice_len;
        const int tile_sz = prm->tile_sz;
        const int m_tiles = prm->m_tiles;
        if (total_items < 1 || num_experts < 1 || num_experts > 4096 ||
            num_workers < 1 || slice_len < 1 ||
            tile_sz < 64 || (tile_sz % 64) != 0 || m_tiles < 1)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(total_items), uint32_t(num_experts), uint32_t(num_workers),
            uint32_t(slice_len), uint32_t(tile_sz), uint32_t(m_tiles),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(num_workers);
        out->preferredSplitDim = 0;
        set_all_required(out, 5, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 6;
        return copy_elf(out, vllm_moe_bin_pack_start, vllm_moe_bin_pack_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_unpermute_reduce_bf16")) {
        if (p->inputTensorNr != 10 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmMoeUnpermuteReduceParams*>(p->nodeParams.nodeParams);
        const auto& eg = p->inputTensors[0].geometry;   // [H, EC]
        const auto& sg = p->inputTensors[1].geometry;   // [K, T]
        const auto& w13g = p->inputTensors[6].geometry; // [H, 2*I, E]
        const int hidden_size = int(eg.maxSizes[0]);
        const int ec = int(eg.maxSizes[1]);
        const int topk = int(sg.maxSizes[0]);
        const int tokens = int(sg.maxSizes[1]);
        const int inter_dim = int(w13g.maxSizes[1]) / 2;
        const int num_experts = int(w13g.maxSizes[2]);
        if (tokens < 1 || topk < 1 || (hidden_size % 256) != 0 || hidden_size > 4096 ||
            (inter_dim % 256) != 0 || inter_dim > 2048 || num_experts < 1 || ec < 1)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        const int num_workers = (tokens < 384) ? tokens : 384;
        uint32_t sp[] = {
            uint32_t(tokens), uint32_t(topk), uint32_t(inter_dim), uint32_t(hidden_size),
            uint32_t(num_experts), uint32_t(ec), uint32_t(num_workers), f2u(prm->fp8_max),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(num_workers);
        out->preferredSplitDim = 0;
        set_all_required(out, 10, 1);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 8;
        return copy_elf(out, vllm_moe_unpermute_reduce_start, vllm_moe_unpermute_reduce_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_prefill_topk_summed_bf16")) {
        if (p->inputTensorNr != 7 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmQsaPrefillTopkParams*>(p->nodeParams.nodeParams);
        const auto& sg = p->inputTensors[0].geometry;  // [n_grps, L, B]
        const auto& mg = p->inputTensors[5].geometry;  // [8, L, B] (or [8, 1, 1] dummy)
        const auto& bg = p->inputTensors[6].geometry;  // [2, L, B]
        const int n_grps = int(sg.maxSizes[0]);
        const int seq_len = int(sg.maxSizes[1]);
        const int bsz = int(sg.maxSizes[2]);
        if (sg.dims != 3 || n_grps < 512 || n_grps > 16384 || (n_grps % 128) != 0 ||
            seq_len < 1 || bsz < 1 || int(mg.maxSizes[0]) != 8 || int(bg.maxSizes[0]) != 2)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(bsz), uint32_t(seq_len), uint32_t(n_grps), uint32_t(prm->has_prev),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(bsz * seq_len);
        out->preferredSplitDim = 0;
        set_all_required(out, 7, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, vllm_qsa_prefill_topk_summed_start, vllm_qsa_prefill_topk_summed_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_vocab_topk_bf16")) {
        if (p->inputTensorNr != 2 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmVocabTopkParams*>(p->nodeParams.nodeParams);
        const auto& lg = p->inputTensors[0].geometry; // [V, num_rows_in]
        const auto& rg = p->inputTensors[1].geometry; // [R]
        const int vocab_size = int(lg.maxSizes[0]);
        const int num_rows_in = int(lg.maxSizes[1]);
        const int num_rows_out = int(rg.maxSizes[0]);
        const int k_cap = prm->k_cap;
        if (lg.dims != 2 || rg.dims != 1 || lg.dataType != DATA_BF16 ||
            vocab_size < 128 || (vocab_size % 128) != 0 || vocab_size > 524288 ||
            num_rows_in < 1 || num_rows_out < 1 ||
            k_cap < 1 || k_cap > 256 || k_cap > vocab_size)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(num_rows_out), uint32_t(num_rows_in), uint32_t(vocab_size), uint32_t(k_cap),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(num_rows_out);
        out->preferredSplitDim = 0;
        set_all_required(out, 2, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, vllm_vocab_topk_bf16_start, vllm_vocab_topk_bf16_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_tile_union_pack_i32")) {
        if (p->inputTensorNr != 1 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmQsaTileUnionPackParams*>(p->nodeParams.nodeParams);
        const auto& sg = p->inputTensors[0].geometry; // [N, nt]
        const int N = int(sg.maxSizes[0]);
        const int nt = int(sg.maxSizes[1]);
        const int t_q = prm->t_q;
        const int u_cap = prm->u_cap;
        if (sg.dims != 2 || sg.dataType != DATA_I32 ||
            nt < 1 || N < 1 || t_q < 1 || t_q > 32 ||
            u_cap < 64 || (u_cap % 64) != 0 || u_cap > 8192)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(nt), uint32_t(N), uint32_t(t_q), uint32_t(u_cap),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(nt);
        out->preferredSplitDim = 0;
        set_all_required(out, 1, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, vllm_qsa_tile_union_pack_start, vllm_qsa_tile_union_pack_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_qsa_mask_unpack_u8")) {
        if (p->inputTensorNr != 1 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmQsaMaskUnpackParams*>(p->nodeParams.nodeParams);
        const auto& mg = p->inputTensors[0].geometry; // [u_cap, nt]
        const int u_cap = int(mg.maxSizes[0]);
        const int nt = int(mg.maxSizes[1]);
        const int t_q = prm->t_q;
        if (mg.dims != 2 || mg.dataType != DATA_I32 ||
            nt < 1 || t_q < 1 || t_q > 32 ||
            u_cap < 64 || (u_cap % 64) != 0 || u_cap > 8192)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(nt), uint32_t(t_q), uint32_t(u_cap),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(nt);
        out->preferredSplitDim = 0;
        set_all_required(out, 1, 1);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, vllm_qsa_mask_unpack_start, vllm_qsa_mask_unpack_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_plan256_i32")) {
        if (p->inputTensorNr != 1 || p->outputTensorNr != 4) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmMoePlan256Params*>(p->nodeParams.nodeParams);
        const auto& tg = p->inputTensors[0].geometry; // [K, T]
        const int topk = int(tg.maxSizes[0]);
        const int tokens = int(tg.maxSizes[1]);
        if (tg.dims != 2 || tg.dataType != DATA_I32 ||
            tokens < 1 || tokens > 128 || topk < 1 || topk > 16 || (tokens * topk) > 1024 ||
            prm->num_experts < 1 || prm->num_experts > 256 ||
            prm->n_halves < 1 || prm->n_halves > 8 ||
            prm->n_chunks < 1 || prm->n_chunks > 16)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(tokens), uint32_t(topk), uint32_t(prm->num_experts),
            uint32_t(prm->n_halves), uint32_t(prm->n_chunks),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = 1;
        set_all_required(out, 1, 4);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, vllm_moe_plan256_start, vllm_moe_plan256_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_fp8_w13_trans")) {
        if (p->inputTensorNr != 7 || p->outputTensorNr != 2) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto* prm = static_cast<const VllmMoeFp8W13TransParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry; // [H, T]
        const auto& wg = p->inputTensors[2].geometry; // [2*I, H, E]
        const int hidden_size = int(xg.maxSizes[0]);
        const int tokens = int(xg.maxSizes[1]);
        const int inter_dim = int(wg.maxSizes[0] / 2);
        const int num_experts = int(wg.maxSizes[2]);
        const int topk = prm->topk;
        if (hidden_size < 256 || (hidden_size % 256) != 0 || hidden_size > 4096 ||
            int(wg.maxSizes[1]) != hidden_size ||
            inter_dim < 256 || (inter_dim % 256) != 0 || inter_dim > 2048 ||
            tokens < 1 || tokens > 128 || topk < 1 || num_experts < 1 || num_experts > 256)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(tokens), uint32_t(topk), uint32_t(inter_dim),
            uint32_t(hidden_size), uint32_t(num_experts), f2u(prm->fp8_max),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = 24;
        out->preferredSplitDim = 0;
        set_all_required(out, 7, 2);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 6;
        return copy_elf(out, vllm_moe_fp8_w13_trans_start, vllm_moe_fp8_w13_trans_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_fp8_w2_trans")) {
        if (p->inputTensorNr != 8 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto& ag = p->inputTensors[0].geometry; // [I, K, T]
        const auto& wg = p->inputTensors[2].geometry; // [H, I, E]
        const int inter_dim = int(ag.maxSizes[0]);
        const int topk = int(ag.maxSizes[1]);
        const int tokens = int(ag.maxSizes[2]);
        const int hidden_size = int(wg.maxSizes[0]);
        const int num_experts = int(wg.maxSizes[2]);
        if (inter_dim < 256 || (inter_dim % 256) != 0 || inter_dim > 2048 ||
            int(wg.maxSizes[1]) != inter_dim ||
            hidden_size < 256 || (hidden_size % 256) != 0 || hidden_size > 4096 ||
            tokens < 1 || tokens > 128 || topk < 1 || num_experts < 1 || num_experts > 256)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {
            uint32_t(tokens), uint32_t(topk), uint32_t(inter_dim),
            uint32_t(hidden_size), uint32_t(num_experts),
        };
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = 24;
        out->preferredSplitDim = 0;
        set_all_required(out, 8, 1);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, vllm_moe_fp8_w2_trans_start, vllm_moe_fp8_w2_trans_end);
    }

    if (!std::strcmp(name, "vllm_qwen4_moe_sum_k_bf16")) {
        if (p->inputTensorNr != 1 || p->outputTensorNr != 1) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
        const auto& yg = p->inputTensors[0].geometry; // [H, K, T]
        const int hidden_size = int(yg.maxSizes[0]);
        const int topk = int(yg.maxSizes[1]);
        const int tokens = int(yg.maxSizes[2]);
        if (yg.dims != 3 || yg.dataType != DATA_BF16 ||
            hidden_size < 128 || (hidden_size % 128) != 0 || topk < 1 || tokens < 1)
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        uint32_t sp[] = {uint32_t(tokens), uint32_t(topk), uint32_t(hidden_size)};
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = static_cast<uint64_t>(tokens * (hidden_size / 128));
        out->preferredSplitDim = 0;
        set_all_required(out, 1, 1);
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, vllm_moe_sum_k_start, vllm_moe_sum_k_end);
    }

    return GLUE_NODE_NOT_FOUND;
}
