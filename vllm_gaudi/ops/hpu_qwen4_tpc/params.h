#pragma once
#include <cstdint>

struct VllmGdnConvParams {
    int32_t seq_len;
    int32_t has_bias;
};

struct VllmGdnRecNormParams {
    int32_t seq_len;
    int32_t kh;
    int32_t vh;
    int32_t v_hd;
    float eps;
    int32_t gate_is_sigmoid;
};

struct VllmHcCombineNormParams {
    int32_t has_prev;
    int32_t has_inj;
    float eps;
};

struct VllmMoeSiluQuantParams {
    float fp8_max;
};

struct VllmMoeRouterTopkParams {
    int32_t topk;
    int32_t renormalize;
};

struct VllmQkNormRopeParams {
    int32_t num_heads;
    int32_t num_kv_heads;
    int32_t add_one;
    float eps;
};

struct VllmQuantFp8Params {
    float fp8_max;
};

struct VllmMoeFp8W13Params {
    float fp8_max;
};

struct VllmQsaCompressParams {
    int32_t mrope_sec_h;
    int32_t mrope_sec_w;
    float eps;
};

struct VllmQsaIdxS1Params {
    int32_t num_chunks;
};

struct VllmPleLookupFp8Params {
    int32_t shard_size;
    int32_t shard_recip;
    int32_t heads_per_ngram;
    int32_t eos_token_id;
    int32_t per_tok_hist;
};

struct VllmPleDilatedConvParams {
    int32_t seq_len;
};

struct VllmQsaPrefillTopkParams {
    int32_t has_prev;
};

struct VllmMoeBinPackParams {
    int32_t slice_len;
    int32_t tile_sz;
    int32_t m_tiles;
};

struct VllmMoeUnpermuteReduceParams {
    float fp8_max;
};

struct VllmVocabTopkParams {
    int32_t k_cap;
};

struct VllmQsaTileUnionPackParams {
    int32_t t_q;
    int32_t u_cap;
};

struct VllmQsaMaskUnpackParams {
    int32_t t_q;
};

struct VllmMoePlan256Params {
    int32_t num_experts;
    int32_t n_halves;
    int32_t n_chunks;
};

struct VllmMoeFp8W13TransParams {
    int32_t topk;
    float fp8_max;
};
