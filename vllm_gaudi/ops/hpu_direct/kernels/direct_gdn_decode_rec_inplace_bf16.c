// SPDX-License-Identifier: Apache-2.0
// BF16-storage variant of direct_gdn_decode_rec_inplace (100% FP32 VLM recurrence, 0 LUTs!).
#define GDN_STATE_BF16 1
#include "direct_gdn_decode_rec_inplace.c"
