// 24-Core 0-LUT Gaudi2 TPC-C Bit-Plane Mask Unpacker (Kernel #23, paired with Kernel #22).
//
// Reads compacted 32-bit query bitmasks u_masks_u32[u_cap, nt] (output of Kernel #22,
// hardware-synchronized across Synapse nodes -> zero HBM RAW hazard) and unpacks
// bit q in [0, t_q) into 256-byte coalesced boolean stores u_mask[u_cap, t_q, nt].
//
// 0 LUT, 0 VLM, 0 SLM, 0 SQZ.

void main(tensor u_masks_u32, tensor u_mask, int nt, int t_q, int u_cap) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();

    for (int t = begin[0]; t < end[0] && t < nt; ++t) {
        for (int u = 0; u < u_cap; u += 256) {
            uint64 m0_v = v_u32_ld_tnsr_b((int5){u +   0, t, 0, 0, 0}, u_masks_u32);
            uint64 m1_v = v_u32_ld_tnsr_b((int5){u +  64, t, 0, 0, 0}, u_masks_u32);
            uint64 m2_v = v_u32_ld_tnsr_b((int5){u + 128, t, 0, 0, 0}, u_masks_u32);
            uint64 m3_v = v_u32_ld_tnsr_b((int5){u + 192, t, 0, 0, 0}, u_masks_u32);
            for (int q = 0; q < t_q; ++q) {
                int64 b0 = (int64)(m0_v & 1u);
                int64 b1 = (int64)(m1_v & 1u);
                int64 b2 = (int64)(m2_v & 1u);
                int64 b3 = (int64)(m3_v & 1u);
                m0_v = v_u32_shr_b(m0_v, 1, 0, 0, 1, 0);
                m1_v = v_u32_shr_b(m1_v, 1, 0, 0, 1, 0);
                m2_v = v_u32_shr_b(m2_v, 1, 0, 0, 1, 0);
                m3_v = v_u32_shr_b(m3_v, 1, 0, 0, 1, 0);
                short128 s0 = v_convert_i32_to_i16_all_b((int128){b0, b1}, SW_LINEAR, (short128){0}, 1, 0);
                short128 s1 = v_convert_i32_to_i16_all_b((int128){b2, b3}, SW_LINEAR, (short128){0}, 1, 0);
                uchar256 packed = v_convert_i16_to_u8_all_b((short256){s0, s1}, SW_LINEAR, (uchar256){0}, 1, 0);
                v_u8_st_tnsr((int5){u, q, t, 0, 0}, u_mask, packed);
            }
        }
    }
}
