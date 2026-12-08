// BF16-storage variant of vllm_gdn_rec_norm (100% FP32 recurrence compute in VLM,
// 2x lower HBM state traffic on native vLLM BF16 ssm_state [N, vh*8, 16, 128]).
#define GDN_STATE_BF16 1
#include "vllm_gdn_rec_norm.c"
