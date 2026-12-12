// quantize() of copy_to_quant.comp (SET_ROWS) for the TurboQuant codebook types; must match tq_quantize_block in
// ggml-quants.c: normalize, (KTQ) rotate, then assign the elements to the codebook at 32 trial scales (1 bit: only
// the signs) and keep the assignment with the smallest angle to the block; the stored scale norm/<r, c> keeps the
// reconstruction unbiased along the input.
// One workgroup of 32 invocations encodes one block together (see the fork branch in main): invocation j holds
// element j for the rotation and tries scale 1 + 0.04*(j - 16). Sums and the choice of the scale run in the order
// of the CPU loops.
#if defined(TQ_BITS)
shared float tq_r[QUANT_K_TQ];
shared float tq_rc[QUANT_K_TQ];
shared float tq_cc[QUANT_K_TQ];
shared float tq_norm;
shared uint  tq_best;

void quantize(uint dst_idx, uint src_idx)
{
    const uint lane = gl_LocalInvocationID.x;
    const uint n_cb = 1u << TQ_BITS;

    tq_r[lane] = float(data_s[src_idx + lane]);
    barrier();
    if (lane == 0) {
        precise float s = 0.0;
        for (uint j = 0; j < QUANT_K_TQ; ++j) {
            s += tq_r[j] * tq_r[j];
        }
        tq_norm = tq_sqrt_rn(s);
    }
    barrier();
    const float norm = tq_norm;

    if (norm < 1e-30) {
        // all invocations take this branch together
        if (lane < TQ_QS_BYTES) {
            data_q[dst_idx].qs[lane] = uint8_t(0);
        }
        if (lane == 0) {
            data_q[dst_idx].d = uint16_t(0);
        }
#if defined(TQ_KTQ)
        if (lane < QUANT_K_TQ/8) {
            data_q[dst_idx].sb[lane] = uint8_t(0);
        }
#endif
        return;
    }

    float x = tq_r[lane] * tq_div_rn(1.0, norm);
#if defined(TQ_KTQ)
    // the rotation of tq_ktq_rotate, one element per invocation
    x = ((TQ_KTQ_SIGNS >> lane) & 1u) != 0u ? x : -x;
    for (uint len = 1; len < QUANT_K_TQ; len <<= 1) {
        barrier();
        tq_r[lane] = x;
        barrier();
        x = (lane & len) == 0u ? tq_r[lane] + tq_r[lane + len] : tq_r[lane - len] - tq_r[lane];
    }
    x *= float(TQ_CB_SCALE);
#endif
    barrier();
    tq_r[lane] = x;
    barrier();

    // trial scale of this invocation
    const float cb_scale = float(TQ_CB_SCALE);
    const bool  tries   = TQ_BITS == 1 ? lane == 0u : true;
    // 1.0f + QK_KTQ_SCALE_STEP * k as on the CPU (0.04f * k, then + 1)
    precise const float t = TQ_BITS == 1 ? 1.0 : 1.0 + 0.04 * float(int(lane) - 16);
    uint  idx_w[4] = uint[4](0u, 0u, 0u, 0u);
    precise float rc = 0.0, cc = 0.0;
    if (tries) {
        for (uint j = 0; j < QUANT_K_TQ; ++j) {
            const float r = tq_r[j];
            uint idx = 0;
            if (TQ_BITS == 1) {
                idx = r >= 0.0 ? 1u : 0u;
            } else {
                for (uint step = n_cb / 2; step > 0; step >>= 1) {
                    precise const float th = t * ((TQ_CB(idx + step - 1) + TQ_CB(idx + step)) * 0.5) * cb_scale;
                    if (r > th) {
                        idx += step;
                    }
                }
            }
            precise const float cj = TQ_CB(idx) * cb_scale;
            rc += r * cj;
            cc += cj * cj;
            const uint off = TQ_BITS * j;
            idx_w[off / 32] |= idx << (off % 32);
            if (off % 32 > 32 - TQ_BITS) {
                idx_w[off / 32 + 1] |= idx >> (32 - off % 32);
            }
        }
    }
    tq_rc[lane] = rc;
    tq_cc[lane] = cc;
    barrier();
    if (lane == 0) {
        float best_rc = 0.0, best_cc = 1.0;
        uint best = 0;
        for (uint k = 0; k < (TQ_BITS == 1 ? 1u : QUANT_K_TQ); ++k) {
            precise const float lhs = tq_rc[k] * tq_rc[k] * best_cc;
            precise const float rhs = best_rc * best_rc * tq_cc[k];
            if (lhs > rhs) {
                best_rc = tq_rc[k];
                best_cc = tq_cc[k];
                best = k;
            }
        }
        tq_best = best;
        data_q[dst_idx].d = uint16_t(tq_f32_to_f16_rne(tq_div_rn(norm, best_rc)));
#if defined(TQ_KTQ)
        for (uint b = 0; b < QUANT_K_TQ/8; ++b) {
            data_q[dst_idx].sb[b] = uint8_t((TQ_KTQ_SIGNS >> (8 * b)) & 0xFFu);
        }
#endif
    }
    barrier();
    if (lane == tq_best) {
        for (uint m = 0; m < TQ_QS_BYTES; ++m) {
            data_q[dst_idx].qs[m] = uint8_t((idx_w[m / 4] >> (8 * (m % 4))) & 0xFFu);
        }
    }
}
#endif
