// Asymmetric K/V flash attention: aliased SSBO views of bindings 1 (K) and 2 (V)
// covering every supported FA element type, plus an uber dequantize4() that
// switches on FaTypeK / FaTypeV. After spec-constant specialization the driver
// folds away every path except the one matching the K/V type for this pipeline.
//
// Included by flash_attn.comp and flash_attn_cm1.comp. Not included by
// flash_attn_cm2.comp, which has its own buffer_reference-based decode path.
//
// We use macros (rather than per-quant decode functions taking a struct) on
// purpose: the FA shaders don't enable GL_EXT_shader_explicit_arithmetic_types_float16
// when FLOAT16 isn't defined, which makes float16-containing struct values
// illegal to return from / pass to functions. Macros expand inline where the
// float16 stays in storage and is converted to FLOAT_TYPE at use.

// F32 is fed as a vec4 "block" (4 floats), matching what dequant_funcs_cm2.glsl
// does for F32 in the cm2 shader. FaBlockBytesK/V == 16 for F32.
layout (binding = 1) readonly buffer K_PACKED_F32  { vec4 data[]; }                k_packed_f32;
layout (binding = 2) readonly buffer V_PACKED_F32  { vec4 data[]; }                v_packed_f32;

layout (binding = 1) readonly buffer K_PACKED_Q4_0 { block_q4_0_packed16 data[]; } k_packed_q4_0;
layout (binding = 2) readonly buffer V_PACKED_Q4_0 { block_q4_0_packed16 data[]; } v_packed_q4_0;
layout (binding = 1) readonly buffer K_PACKED_Q4_1 { block_q4_1_packed16 data[]; } k_packed_q4_1;
layout (binding = 2) readonly buffer V_PACKED_Q4_1 { block_q4_1_packed16 data[]; } v_packed_q4_1;
layout (binding = 1) readonly buffer K_PACKED_Q5_0 { block_q5_0_packed16 data[]; } k_packed_q5_0;
layout (binding = 2) readonly buffer V_PACKED_Q5_0 { block_q5_0_packed16 data[]; } v_packed_q5_0;
layout (binding = 1) readonly buffer K_PACKED_Q5_1 { block_q5_1_packed16 data[]; } k_packed_q5_1;
layout (binding = 2) readonly buffer V_PACKED_Q5_1 { block_q5_1_packed16 data[]; } v_packed_q5_1;
layout (binding = 1) readonly buffer K_PACKED_Q8_0 { block_q8_0_packed16 data[]; } k_packed_q8_0;
layout (binding = 2) readonly buffer V_PACKED_Q8_0 { block_q8_0_packed16 data[]; } v_packed_q8_0;
layout (binding = 1) readonly buffer K_PACKED_IQ4_NL { block_iq4_nl_packed16 data[]; } k_packed_iq4_nl;
layout (binding = 2) readonly buffer V_PACKED_IQ4_NL { block_iq4_nl_packed16 data[]; } v_packed_iq4_nl;

// fork: TurboQuant KV cache types (K: ktq*_1, read in the rotated basis; V: vtq*_1)
layout (binding = 1) readonly buffer K_PACKED_KTQ1_1 { block_ktq1_1_packed16 data[]; } k_packed_ktq1_1;
layout (binding = 1) readonly buffer K_PACKED_KTQ2_1 { block_ktq2_1_packed16 data[]; } k_packed_ktq2_1;
layout (binding = 1) readonly buffer K_PACKED_KTQ3_1 { block_ktq3_1_packed16 data[]; } k_packed_ktq3_1;
layout (binding = 1) readonly buffer K_PACKED_KTQ4_1 { block_ktq4_1_packed16 data[]; } k_packed_ktq4_1;
layout (binding = 2) readonly buffer V_PACKED_VTQ1_1 { block_vtq1_1_packed16 data[]; } v_packed_vtq1_1;
layout (binding = 2) readonly buffer V_PACKED_VTQ2_1 { block_vtq2_1_packed16 data[]; } v_packed_vtq2_1;
layout (binding = 2) readonly buffer V_PACKED_VTQ3_1 { block_vtq3_1_packed16 data[]; } v_packed_vtq3_1;
layout (binding = 2) readonly buffer V_PACKED_VTQ4_1 { block_vtq4_1_packed16 data[]; } v_packed_vtq4_1;

layout (binding = 2) readonly buffer V_PACKED_VTQ2_2 { block_vtq2_2_packed16 data[]; } v_packed_vtq2_2;
layout (binding = 2) readonly buffer V_PACKED_VTQ3_2 { block_vtq3_2_packed16 data[]; } v_packed_vtq3_2;
layout (binding = 2) readonly buffer V_PACKED_VTQ4_2 { block_vtq4_2_packed16 data[]; } v_packed_vtq4_2;
layout (binding = 2) readonly buffer V_PACKED_VTQ2_3 { block_vtq2_3_packed16 data[]; } v_packed_vtq2_3;
layout (binding = 2) readonly buffer V_PACKED_VTQ3_3 { block_vtq3_3_packed16 data[]; } v_packed_vtq3_3;
layout (binding = 2) readonly buffer V_PACKED_VTQ4_3 { block_vtq4_3_packed16 data[]; } v_packed_vtq4_3;
layout (binding = 2) readonly buffer V_PACKED_VTQ3_V8 { block_vtq3_v8_packed16 data[]; } v_packed_vtq3_v8;
layout (binding = 2) readonly buffer V_PACKED_VTQ2_2S { block_vtq2_2s_packed16 data[]; } v_packed_vtq2_2s;
layout (binding = 2) readonly buffer V_PACKED_VTQ3_2S { block_vtq3_2s_packed16 data[]; } v_packed_vtq3_2s;
layout (binding = 2) readonly buffer V_PACKED_VTQ4_2S { block_vtq4_2s_packed16 data[]; } v_packed_vtq4_2s;

layout (binding = 1) readonly buffer K_PACKED_KTQ2_3S { block_ktq2_3s_packed16 data[]; } k_packed_ktq2_3s;
layout (binding = 1) readonly buffer K_PACKED_KTQ3_3S { block_ktq3_3s_packed16 data[]; } k_packed_ktq3_3s;
layout (binding = 1) readonly buffer K_PACKED_KTQ4_3S { block_ktq4_3s_packed16 data[]; } k_packed_ktq4_3s;
layout (binding = 1) readonly buffer K_PACKED_BF16 { u16vec4 data[]; } k_packed_bf16;
layout (binding = 2) readonly buffer V_PACKED_BF16 { u16vec4 data[]; } v_packed_bf16;

// Q4_1 and Q5_1 packed32 views: aliased to the same memory as the packed16
// views, used by the MMQ K-side hot path for fast 4-uint loads.
layout (binding = 1) readonly buffer K_PACKED_Q4_1_P32 { block_q4_1_packed32 data[]; } k_packed_q4_1_p32;
layout (binding = 1) readonly buffer K_PACKED_Q5_1_P32 { block_q5_1_packed32 data[]; } k_packed_q5_1_p32;

// Per-quant decode bodies are expanded once for the K view set and once for
// the V view set. The macros take the buffer name as a parameter.
#define FA_DEQUANT4_F32(BUF) \
    return FLOAT_TYPEV4(BUF.data[a_offset + ib]);

#define FA_DEQUANT4_Q4_0(BUF) {                                                                   \
    uint vui_lo = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 0]);                          \
    uint vui_hi = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 1]);                          \
    uint shift = (iqs & 0x10) >> 2;                                                               \
    vui_lo >>= shift;                                                                             \
    vui_hi >>= shift;                                                                             \
    FLOAT_TYPEV4 nibbles = FLOAT_TYPEV4(vui_lo & 0xF, (vui_lo >> 8) & 0xF,                        \
                                        vui_hi & 0xF, (vui_hi >> 8) & 0xF);                       \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * (nibbles - FLOAT_TYPE(8.0f));                  \
}

#define FA_DEQUANT4_Q4_1(BUF) {                                                                   \
    uint vui_lo = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 0]);                          \
    uint vui_hi = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 1]);                          \
    uint shift = (iqs & 0x10) >> 2;                                                               \
    vui_lo >>= shift;                                                                             \
    vui_hi >>= shift;                                                                             \
    FLOAT_TYPEV4 nibbles = FLOAT_TYPEV4(vui_lo & 0xF, (vui_lo >> 8) & 0xF,                        \
                                        vui_hi & 0xF, (vui_hi >> 8) & 0xF);                       \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * nibbles                                        \
         + FLOAT_TYPE(BUF.data[a_offset + ib].m);                                                 \
}

#define FA_DEQUANT4_Q5_0(BUF) {                                                                   \
    uint vui_lo = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 0]);                          \
    uint vui_hi = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 1]);                          \
    uint shift = (iqs & 0x10) >> 2;                                                               \
    vui_lo >>= shift;                                                                             \
    vui_hi >>= shift;                                                                             \
    uint qh = uint(BUF.data[a_offset + ib].qh[0])                                                 \
            | (uint(BUF.data[a_offset + ib].qh[1]) << 16);                                        \
    FLOAT_TYPEV4 hb = FLOAT_TYPEV4((qh >> iqs)       & 1, (qh >> (iqs + 1)) & 1,                  \
                                   (qh >> (iqs + 2)) & 1, (qh >> (iqs + 3)) & 1)                  \
                      * FLOAT_TYPE(16.0f);                                                        \
    FLOAT_TYPEV4 nibbles = FLOAT_TYPEV4(vui_lo & 0xF, (vui_lo >> 8) & 0xF,                        \
                                        vui_hi & 0xF, (vui_hi >> 8) & 0xF);                       \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * (nibbles + hb - FLOAT_TYPE(16.0f));            \
}

#define FA_DEQUANT4_Q5_1(BUF) {                                                                   \
    uint vui_lo = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 0]);                          \
    uint vui_hi = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 1]);                          \
    uint shift = (iqs & 0x10) >> 2;                                                               \
    vui_lo >>= shift;                                                                             \
    vui_hi >>= shift;                                                                             \
    uint qh = BUF.data[a_offset + ib].qh;                                                         \
    FLOAT_TYPEV4 hb = FLOAT_TYPEV4((qh >> iqs)       & 1, (qh >> (iqs + 1)) & 1,                  \
                                   (qh >> (iqs + 2)) & 1, (qh >> (iqs + 3)) & 1)                  \
                      * FLOAT_TYPE(16.0f);                                                        \
    FLOAT_TYPEV4 nibbles = FLOAT_TYPEV4(vui_lo & 0xF, (vui_lo >> 8) & 0xF,                        \
                                        vui_hi & 0xF, (vui_hi >> 8) & 0xF);                       \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * (nibbles + hb)                                 \
         + FLOAT_TYPE(BUF.data[a_offset + ib].m);                                                 \
}

#define FA_DEQUANT4_Q8_0(BUF) {                                                                   \
    const i8vec2 v0 = unpack8(int32_t(BUF.data[a_offset + ib].qs[iqs / 2    ])).xy;               \
    const i8vec2 v1 = unpack8(int32_t(BUF.data[a_offset + ib].qs[iqs / 2 + 1])).xy;               \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * FLOAT_TYPEV4(v0.x, v0.y, v1.x, v1.y);          \
}

#define FA_DEQUANT4_IQ4_NL(BUF) {                                                                 \
    const uint shift = (iqs & 0x10) >> 2;                                                         \
    const uint qs_i = (iqs & 0xC) >> 1;                                                           \
    const uint qsw = uint(BUF.data[a_offset + ib].qs[qs_i])                                       \
                   | (uint(BUF.data[a_offset + ib].qs[qs_i + 1u]) << 16);                         \
    const FLOAT_TYPE d = FLOAT_TYPE(BUF.data[a_offset + ib].d);                                   \
    const u8vec4 q = unpack8((qsw >> shift) & 0x0F0F0F0Fu);                                       \
    return d * FLOAT_TYPEV4(kvalues_iq4nl[q.x], kvalues_iq4nl[q.y],                               \
                            kvalues_iq4nl[q.z], kvalues_iq4nl[q.w]);                              \
}

// TurboQuant codebooks of the K and V types, filled once per workgroup by fa_tq_init_shmem (a lookup in shared
// memory compiles to far less code than one in a constant table, see tq.glsl)
shared float tq_cb_k[16];
shared float tq_cb_v[16];

bool fa_type_is_tq(uint ty) {
    return ty == GGML_TYPE_KTQ1_1 || ty == GGML_TYPE_KTQ2_1 || ty == GGML_TYPE_KTQ3_1 || ty == GGML_TYPE_KTQ4_1 ||
           ty == GGML_TYPE_VTQ1_1 || ty == GGML_TYPE_VTQ2_1 || ty == GGML_TYPE_VTQ3_1 || ty == GGML_TYPE_VTQ4_1;
}

float fa_tq_codebook(uint ty, uint i) {
    switch (ty) {
        case GGML_TYPE_KTQ1_1: case GGML_TYPE_VTQ1_1: return tq_cb1(i & 1u);
        case GGML_TYPE_KTQ2_1:                        return tq_cb2(i & 3u);
        case GGML_TYPE_VTQ2_1:                        return tq_vcb2(i & 3u);
        case GGML_TYPE_KTQ3_1: case GGML_TYPE_VTQ3_1: return tq_cb3(i & 7u);
        case GGML_TYPE_KTQ4_1: case GGML_TYPE_VTQ4_1: return tq_cb4(i);
        default:                                      return 0.0;
    }
}

// needs uniform control flow (barrier)
void fa_tq_init_shmem(uint tid) {
    if (tid < 16u) {
        tq_cb_k[tid] = fa_tq_codebook(FaTypeK, tid);
        tq_cb_v[tid] = fa_tq_codebook(FaTypeV, tid);
    }
    barrier();
}

// elements iqs..iqs+3 (iqs % 4 == 0) are bits BITS*iqs .. BITS*iqs + 4*BITS - 1 of qs, LSB first; only 3-bit
// groups can straddle two 16-bit words
#define FA_DEQUANT4_TQ(BUF, BITS, CB) {                                                           \
    const uint bo = iqs * BITS;                                                                   \
    const uint sh = bo % 16;                                                                      \
    uint q = uint(BUF.data[a_offset + ib].qs[bo / 16]) >> sh;                                     \
    if (BITS == 3 && sh > 4) {                                                                    \
        q |= uint(BUF.data[a_offset + ib].qs[bo / 16 + 1]) << (16 - sh);                          \
    }                                                                                             \
    const uint m = (1u << BITS) - 1u;                                                             \
    const float d = float(BUF.data[a_offset + ib].d) * float(TQ_CB_SCALE);                        \
    return FLOAT_TYPEV4(d * vec4(CB[q & m], CB[(q >> BITS) & m],                                  \
                                 CB[(q >> (2 * BITS)) & m], CB[(q >> (3 * BITS)) & m]));          \
}

// trellis V block (128 samples): every sample decoded from its own state window, then the outlier patch
#define FA_TRELLIS_SAMPLE(BUF, K, L, j, OUT) {                                                     \
    const uint i_ = iqs + (j);                                                                    \
    const uint b_ = K * (i_ + 1u);                                                                \
    const uint w_ = b_ >= L ? (b_ - L) / 16u : 0u;                                                \
    const uint w0_ = uint(BUF.data[a_offset + ib].qs[w_]);                                        \
    const uint w1_ = (b_ >= L && (b_ - L) % 16u + L > 16u) ? uint(BUF.data[a_offset + ib].qs[w_ + 1u]) : 0u; \
    OUT = tq_trellis_code(tq_trellis_state(uint(BUF.data[a_offset + ib].start_state), w0_, w1_, K, L, i_)); \
}
#define FA_TRELLIS_OUTLIERS(BUF, NOUT, v) {                                                       \
    [[unroll]] for (uint k_ = 0; k_ < NOUT; ++k_) {                                               \
        const uint p_ = (uint(BUF.data[a_offset + ib].outlier_pos[k_ / 2]) >> (8u * (k_ % 2u))) & 0xFFu; \
        if (p_ >= iqs && p_ < iqs + 4u) {                                                         \
            v[p_ - iqs] = float(BUF.data[a_offset + ib].outlier_val[k_]);                         \
        }                                                                                         \
    }                                                                                             \
}
#define FA_DEQUANT4_TRELLIS(BUF, K, L) {                                                          \
    vec4 v;                                                                                       \
    FA_TRELLIS_SAMPLE(BUF, K, L, 0u, v.x) FA_TRELLIS_SAMPLE(BUF, K, L, 1u, v.y)                   \
    FA_TRELLIS_SAMPLE(BUF, K, L, 2u, v.z) FA_TRELLIS_SAMPLE(BUF, K, L, 3u, v.w)                   \
    v *= float(BUF.data[a_offset + ib].d) * float(TQ_TRELLIS_SCALE);                              \
    return FLOAT_TYPEV4(v);                                                                       \
}
#define FA_DEQUANT4_TRELLIS_OUT(BUF, K, L, NOUT) {                                                \
    vec4 v;                                                                                       \
    FA_TRELLIS_SAMPLE(BUF, K, L, 0u, v.x) FA_TRELLIS_SAMPLE(BUF, K, L, 1u, v.y)                   \
    FA_TRELLIS_SAMPLE(BUF, K, L, 2u, v.z) FA_TRELLIS_SAMPLE(BUF, K, L, 3u, v.w)                   \
    v *= float(BUF.data[a_offset + ib].d) * float(TQ_TRELLIS_SCALE);                              \
    FA_TRELLIS_OUTLIERS(BUF, NOUT, v)                                                             \
    return FLOAT_TYPEV4(v);                                                                       \
}

#define FA_DEQUANT4_BF16(BUF) \
    return FLOAT_TYPEV4(bf16_to_fp32(uvec4(BUF.data[(a_offset + ib) / 4])));

// --- trellis K (ktq*_3s), read in the rotated basis like ktq*_1 ---
// The CPU dequantizes y = D H t (t the decoded samples) and then overwrites y at the outlier positions p_k with the stored
// val_k. With q rotated (q_rot = H D q): <q, y> = <q_rot, t + sum_k delta_k * s(p_k) * H(., p_k) / sqrt(128)>, with
// delta_k = val_k - x_k and x_k = (D H t)[p_k]. fa_ktrellis_prepare computes delta_k * s(p_k) / sqrt(128) and p_k for
// the K rows of a tile (one decode of the block), fa_ktrellis_corr adds the term to four decoded samples.
bool fa_type_is_ktrellis(uint ty) {
    return ty == GGML_TYPE_KTQ2_3S || ty == GGML_TYPE_KTQ3_3S || ty == GGML_TYPE_KTQ4_3S;
}

#if defined(BINDING_IDX_V) // not in lightning_indexer.comp: no FA tile (Bc, HSK), no trellis K
const uint FA_KTR_SLOTS = (FaTypeK == GGML_TYPE_KTQ2_3S || FaTypeK == GGML_TYPE_KTQ3_3S || FaTypeK == GGML_TYPE_KTQ4_3S) ? Bc * (HSK / QUANT_K_TRELLIS) * 4 : 1;
shared float fa_ktr_a[FA_KTR_SLOTS];
shared uint  fa_ktr_p[FA_KTR_SLOTS];

float tq_sign128(uint i) { return ((TQ_KTQ_SIGNS128[i / 32u] >> (i % 32u)) & 1u) != 0u ? 1.0 : -1.0; }
float tq_hsign(uint m, uint p) { return (bitCount(m & p) & 1) != 0 ? -1.0 : 1.0; }

#define FA_KTRELLIS_PREP(BUF, K) {                                                                \
    const uint lmask = 0xFFFu;                                                                    \
    const float ds = float(BUF.data[a_offset + ib].d) * float(TQ_TRELLIS_SCALE);                  \
    uint pk[4]; float sum[4] = float[4](0.0, 0.0, 0.0, 0.0);                                      \
    [[unroll]] for (uint k = 0; k < 4u; ++k) {                                                    \
        pk[k] = (uint(BUF.data[a_offset + ib].outlier_pos[k / 2u]) >> (8u * (k % 2u))) & 0xFFu;   \
    }                                                                                             \
    uint state = uint(BUF.data[a_offset + ib].start_state) & lmask;                               \
    for (uint m = 0; m < QUANT_K_TRELLIS; ++m) {                                                  \
        const uint o = K * m;                                                                     \
        uint bits = uint(BUF.data[a_offset + ib].qs[o / 16u]) >> (o % 16u);                       \
        if (o % 16u + K > 16u) {                                                                  \
            bits |= uint(BUF.data[a_offset + ib].qs[o / 16u + 1u]) << (16u - o % 16u);            \
        }                                                                                         \
        state = ((state >> K) | ((bits & ((1u << K) - 1u)) << (12u - K))) & lmask;                \
        const float t = ds == 0.0 ? 0.0 : tq_trellis_code(state) * ds;                            \
        [[unroll]] for (uint k = 0; k < 4u; ++k) {                                                \
            sum[k] += tq_hsign(m, pk[k]) * t;                                                     \
        }                                                                                         \
    }                                                                                             \
    [[unroll]] for (uint k = 0; k < 4u; ++k) {                                                    \
        const float sk = tq_sign128(pk[k]) * float(TQ_TRELLIS_SCALE);                             \
        const float xk = sk * sum[k];                                                             \
        fa_ktr_a[slot * 4u + k] = (float(BUF.data[a_offset + ib].outlier_val[k]) - xk) * sk;      \
        fa_ktr_p[slot * 4u + k] = pk[k];                                                          \
    }                                                                                             \
}

// K block ib of the tile slot `slot` (row-in-tile * HSK/128 + block of the row)
void fa_ktrellis_prepare(uint slot, uint ib, uint a_offset) {
    switch (FaTypeK) {
        case GGML_TYPE_KTQ2_3S: FA_KTRELLIS_PREP(k_packed_ktq2_3s, 2u) break;
        case GGML_TYPE_KTQ3_3S: FA_KTRELLIS_PREP(k_packed_ktq3_3s, 3u) break;
        case GGML_TYPE_KTQ4_3S: FA_KTRELLIS_PREP(k_packed_ktq4_3s, 4u) break;
    }
}

void fa_ktrellis_zero(uint slot) {
    [[unroll]] for (uint k = 0; k < 4u; ++k) {
        fa_ktr_a[slot * 4u + k] = 0.0;
        fa_ktr_p[slot * 4u + k] = 0u;
    }
}

vec4 fa_ktrellis_corr(uint slot, uint iqs) {
    vec4 c = vec4(0.0);
    [[unroll]] for (uint k = 0; k < 4u; ++k) {
        const float a = fa_ktr_a[slot * 4u + k];
        const uint  p = fa_ktr_p[slot * 4u + k];
        c += a * vec4(tq_hsign(iqs, p), tq_hsign(iqs + 1u, p), tq_hsign(iqs + 2u, p), tq_hsign(iqs + 3u, p));
    }
    return c;
}

#endif // defined(BINDING_IDX_V)

FLOAT_TYPEV4 dequantize4(uint ib, uint iqs, uint a_offset, uint binding_idx) {
    if (binding_idx == BINDING_IDX_K) {
        switch (FaTypeK) {
            case GGML_TYPE_F32:  FA_DEQUANT4_F32 (k_packed_f32)
            case GGML_TYPE_Q4_0: FA_DEQUANT4_Q4_0(k_packed_q4_0)
            case GGML_TYPE_Q4_1: FA_DEQUANT4_Q4_1(k_packed_q4_1)
            case GGML_TYPE_Q5_0: FA_DEQUANT4_Q5_0(k_packed_q5_0)
            case GGML_TYPE_Q5_1: FA_DEQUANT4_Q5_1(k_packed_q5_1)
            case GGML_TYPE_Q8_0: FA_DEQUANT4_Q8_0(k_packed_q8_0)
            case GGML_TYPE_IQ4_NL: FA_DEQUANT4_IQ4_NL(k_packed_iq4_nl)
            case GGML_TYPE_KTQ1_1: FA_DEQUANT4_TQ(k_packed_ktq1_1, 1, tq_cb_k) // fork
            case GGML_TYPE_KTQ2_1: FA_DEQUANT4_TQ(k_packed_ktq2_1, 2, tq_cb_k) // fork
            case GGML_TYPE_KTQ3_1: FA_DEQUANT4_TQ(k_packed_ktq3_1, 3, tq_cb_k) // fork
            case GGML_TYPE_KTQ4_1: FA_DEQUANT4_TQ(k_packed_ktq4_1, 4, tq_cb_k) // fork
            case GGML_TYPE_KTQ2_3S: FA_DEQUANT4_TRELLIS(k_packed_ktq2_3s, 2u, 12u) // fork: rotated samples, see fa_ktrellis_*
            case GGML_TYPE_KTQ3_3S: FA_DEQUANT4_TRELLIS(k_packed_ktq3_3s, 3u, 12u) // fork: rotated samples, see fa_ktrellis_*
            case GGML_TYPE_KTQ4_3S: FA_DEQUANT4_TRELLIS(k_packed_ktq4_3s, 4u, 12u) // fork: rotated samples, see fa_ktrellis_*
            case GGML_TYPE_BF16: FA_DEQUANT4_BF16(k_packed_bf16)
        }
    } else {
        switch (FaTypeV) {
            case GGML_TYPE_F32:  FA_DEQUANT4_F32 (v_packed_f32)
            case GGML_TYPE_Q4_0: FA_DEQUANT4_Q4_0(v_packed_q4_0)
            case GGML_TYPE_Q4_1: FA_DEQUANT4_Q4_1(v_packed_q4_1)
            case GGML_TYPE_Q5_0: FA_DEQUANT4_Q5_0(v_packed_q5_0)
            case GGML_TYPE_Q5_1: FA_DEQUANT4_Q5_1(v_packed_q5_1)
            case GGML_TYPE_Q8_0: FA_DEQUANT4_Q8_0(v_packed_q8_0)
            case GGML_TYPE_IQ4_NL: FA_DEQUANT4_IQ4_NL(v_packed_iq4_nl)
            case GGML_TYPE_VTQ1_1: FA_DEQUANT4_TQ(v_packed_vtq1_1, 1, tq_cb_v) // fork
            case GGML_TYPE_VTQ2_1: FA_DEQUANT4_TQ(v_packed_vtq2_1, 2, tq_cb_v) // fork
            case GGML_TYPE_VTQ3_1: FA_DEQUANT4_TQ(v_packed_vtq3_1, 3, tq_cb_v) // fork
            case GGML_TYPE_VTQ4_1: FA_DEQUANT4_TQ(v_packed_vtq4_1, 4, tq_cb_v) // fork
            case GGML_TYPE_VTQ2_2: FA_DEQUANT4_TRELLIS(v_packed_vtq2_2, 2u, 16u) // fork
            case GGML_TYPE_VTQ3_2: FA_DEQUANT4_TRELLIS(v_packed_vtq3_2, 3u, 16u) // fork
            case GGML_TYPE_VTQ4_2: FA_DEQUANT4_TRELLIS(v_packed_vtq4_2, 4u, 16u) // fork
            case GGML_TYPE_VTQ2_3: FA_DEQUANT4_TRELLIS_OUT(v_packed_vtq2_3, 2u, 16u, 4u) // fork
            case GGML_TYPE_VTQ3_3: FA_DEQUANT4_TRELLIS_OUT(v_packed_vtq3_3, 3u, 16u, 4u) // fork
            case GGML_TYPE_VTQ4_3: FA_DEQUANT4_TRELLIS_OUT(v_packed_vtq4_3, 4u, 16u, 4u) // fork
            case GGML_TYPE_VTQ3_V8: FA_DEQUANT4_TRELLIS_OUT(v_packed_vtq3_v8, 3u, 16u, 2u) // fork
            case GGML_TYPE_VTQ2_2S: FA_DEQUANT4_TRELLIS(v_packed_vtq2_2s, 2u, 12u) // fork
            case GGML_TYPE_VTQ3_2S: FA_DEQUANT4_TRELLIS(v_packed_vtq3_2s, 3u, 12u) // fork
            case GGML_TYPE_VTQ4_2S: FA_DEQUANT4_TRELLIS(v_packed_vtq4_2s, 4u, 12u) // fork
            case GGML_TYPE_BF16: FA_DEQUANT4_BF16(v_packed_bf16)
        }
    }
    return FLOAT_TYPEV4(0);
}
