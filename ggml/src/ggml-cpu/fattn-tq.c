#include "fattn-tq.h"

#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "vec.h"
#include "ggml-quants.h"
#include "ggml-trellis.h"

#include <assert.h>
#include <math.h>
#include <string.h>

// --- the KTQ rotation ---

// the sign of value i in the KTQ rotation (signs = ggml_ktq_signs()), +1 or -1
static inline float tq_sign(const uint8_t * signs, int i) {
    return (float) (2*((signs[i / 8] >> (i % 8)) & 1) - 1);
}

// (-1)^parity(a & b) for a, b < 8: the 8-point Walsh-Hadamard matrix
static const float tq_walsh8[8][8] = {
    { 1,  1,  1,  1,  1,  1,  1,  1 },
    { 1, -1,  1, -1,  1, -1,  1, -1 },
    { 1,  1, -1, -1,  1,  1, -1, -1 },
    { 1, -1, -1,  1,  1, -1, -1,  1 },
    { 1,  1,  1,  1, -1, -1, -1, -1 },
    { 1, -1,  1, -1, -1,  1, -1,  1 },
    { 1,  1, -1, -1, -1, -1,  1,  1 },
    { 1, -1, -1,  1, -1,  1,  1, -1 },
};

// r = H D x over one block of n = 32 or 128 values
static void tq_rotate(const float * GGML_RESTRICT x, float * GGML_RESTRICT r, int n) {
    const uint8_t * signs = ggml_ktq_signs();
    for (int i = 0; i < n; i++) {
        r[i] = tq_sign(signs, i) * x[i];
    }
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += 2*len) {
            for (int j = i; j < i + len; j++) {
                const float u = r[j];
                const float v = r[j + len];
                r[j]       = u + v;
                r[j + len] = u - v;
            }
        }
    }
    const float scale = 1.0f / sqrtf((float) n);
    for (int i = 0; i < n; i++) {
        r[i] *= scale;
    }
}

void ggml_fa_tq_rotate_q(enum ggml_type type, const float * GGML_RESTRICT q, float * GGML_RESTRICT qr, int64_t n) {
    const int bs = GGML_TYPE_IS_KTQ(type) ? QK_KTQ : QK_VTQ_TRELLIS;
    assert(n % bs == 0);
    for (int64_t i = 0; i < n; i += bs) {
        tq_rotate(q + i, qr + i, bs);
    }
}

// --- codebook blocks (KTQ{B}_1, VTQ{B}_1): QK_KTQ = QK_VTQ = 32 B-bit codebook indices and a scale ---

static int tq_codebook_bits(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_KTQ1_1: case GGML_TYPE_VTQ1_1: return 1;
        case GGML_TYPE_KTQ2_1: case GGML_TYPE_VTQ2_1: return 2;
        case GGML_TYPE_KTQ3_1: case GGML_TYPE_VTQ3_1: return 3;
        case GGML_TYPE_KTQ4_1: case GGML_TYPE_VTQ4_1: return 4;
        default:                                      return 0;
    }
}

// y[j] = cbs[index j] * scale for the 32 indices of qs (bits each, little-endian bit order); cbs holds 16 values
static void tq_codes32(const uint8_t * GGML_RESTRICT qs, int bits, const float * GGML_RESTRICT cbs, float scale,
                       float * GGML_RESTRICT y) {
#if defined(__AVX2__)
    // 8 indices are 8*bits bits from byte bits*g on: one lane each, then a lookup in the codebook registers
    const __m256i shift = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(bits));
    const __m256i mask  = _mm256_set1_epi32((1 << bits) - 1);
    const __m256  lo    = _mm256_loadu_ps(cbs);
    const __m256  hi    = _mm256_loadu_ps(cbs + 8);
    const __m256  vs    = _mm256_set1_ps(scale);
    for (int g = 0; g < 4; g++) {
        uint32_t w = 0;
        for (int b = 0; b < bits; b++) {
            w |= (uint32_t) qs[bits*g + b] << (8*b);
        }
        const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) w), shift), mask);
        __m256 v = _mm256_permutevar8x32_ps(lo, idx);
        if (bits == 4) {
            // index bit 3 to the sign bit selects the upper 8 values
            v = _mm256_blendv_ps(v, _mm256_permutevar8x32_ps(hi, idx), _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28)));
        }
        _mm256_storeu_ps(y + 8*g, _mm256_mul_ps(v, vs));
    }
#else
    for (int j = 0; j < 32; j++) {
        const int o = j * bits;
        int w = qs[o / 8] >> (o % 8);
        if (o % 8 + bits > 8) {
            w |= qs[o / 8 + 1] << (8 - o % 8);
        }
        y[j] = cbs[w & ((1 << bits) - 1)] * scale;
    }
#endif
}

// the codebook of the type times 1/sqrt(32), as the to_float of the type scales it, padded to 16 values
static void tq_scaled_codebook(enum ggml_type type, float * cbs) {
    const float * cb       = ggml_tq_codebook(type);
    const float   cb_scale = 1.0f / sqrtf((float) QK_KTQ);
    for (int i = 0; i < 16; i++) {
        cbs[i] = i < (1 << tq_codebook_bits(type)) ? cb[i] * cb_scale : 0.0f;
    }
}

// a row of KTQ{B}_1 blocks in the rotated domain; the blocks store their sign pattern, a block with another than the
// shared one is decoded and rotated with the shared one
static int ktq_codebook_decode_rot(enum ggml_type type, const void * GGML_RESTRICT vx, float * GGML_RESTRICT kr,
                                   int64_t n) {
    const int    bits = tq_codebook_bits(type);
    const size_t bs   = ggml_type_size(type);
    float cbs[16];
    tq_scaled_codebook(type, cbs);
    for (int64_t i = 0; i < n / QK_KTQ; i++) {
        const uint8_t * b = (const uint8_t *) vx + i*bs; // d, qs[4*bits], sb[4]
        float         * y = kr + i*QK_KTQ;
        ggml_fp16_t d;
        memcpy(&d, b, sizeof(d));
        const float norm = GGML_CPU_FP16_TO_FP32(d);
        if (norm < 1e-30f) {
            memset(y, 0, QK_KTQ*sizeof(float));
        } else if (memcmp(b + sizeof(d) + 4*bits, ggml_ktq_signs(), QK_KTQ/8) == 0) {
            tq_codes32(b + sizeof(d), bits, cbs, norm, y);
        } else {
            float x[QK_KTQ];
            ggml_get_type_traits(type)->to_float(b, x, QK_KTQ);
            tq_rotate(x, y, QK_KTQ);
        }
    }
    return 0;
}

static void vtq_codebook_decode(enum ggml_type type, const void * GGML_RESTRICT vx, float * GGML_RESTRICT y,
                                int64_t n) {
    const int    bits = tq_codebook_bits(type);
    const size_t bs   = ggml_type_size(type);
    float cbs[16];
    tq_scaled_codebook(type, cbs);
    for (int64_t i = 0; i < n / QK_VTQ; i++) {
        const uint8_t * b = (const uint8_t *) vx + i*bs; // d, qs
        ggml_fp16_t d;
        memcpy(&d, b, sizeof(d));
        const float norm = GGML_CPU_FP16_TO_FP32(d);
        if (norm < 1e-30f) {
            memset(y + i*QK_VTQ, 0, QK_VTQ*sizeof(float));
        } else {
            tq_codes32(b + sizeof(d), bits, cbs, norm, y + i*QK_VTQ);
        }
    }
}

#define TQ_CODEBOOK_DECODERS(name, NAME)                                                                       \
    static int name##_decode_rot(const void * GGML_RESTRICT x, float * GGML_RESTRICT y,                       \
                                 struct ggml_fa_tq_k_outlier * GGML_RESTRICT out, int64_t n) {                 \
        GGML_UNUSED(out);                                                                                      \
        return ktq_codebook_decode_rot(GGML_TYPE_K##NAME, x, y, n);                                           \
    }                                                                                                          \
    static void v##name##_decode(const void * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t n) {          \
        vtq_codebook_decode(GGML_TYPE_V##NAME, x, y, n);                                                      \
    }

TQ_CODEBOOK_DECODERS(tq1_1, TQ1_1)
TQ_CODEBOOK_DECODERS(tq2_1, TQ2_1)
TQ_CODEBOOK_DECODERS(tq3_1, TQ3_1)
TQ_CODEBOOK_DECODERS(tq4_1, TQ4_1)

// --- trellis blocks: QK_VTQ_TRELLIS values from K-bit codes through an L-bit shift register ---

// written out, so that the compiler makes one load of it
static inline uint64_t tq_load_le64(const uint8_t * p) {
    return (uint64_t) p[0]       | (uint64_t) p[1] <<  8 | (uint64_t) p[2] << 16 | (uint64_t) p[3] << 24 |
           (uint64_t) p[4] << 32 | (uint64_t) p[5] << 40 | (uint64_t) p[6] << 48 | (uint64_t) p[7] << 56;
}

// the trellis table times cb_scale = 1/sqrt(QK_VTQ_TRELLIS), the first product of the decoder (ggml_fa_tq_init)
static float tq_trellis_scaled[1u << GGML_TRELLIS_L];

void ggml_fa_tq_init(void) {
    const float * table    = ggml_trellis_table();
    const float   cb_scale = 1.0f / sqrtf((float) QK_VTQ_TRELLIS);
    for (uint32_t s = 0; s < 1u << GGML_TRELLIS_L; s++) {
        tq_trellis_scaled[s] = table[s] * cb_scale;
    }
}

// the values of ggml_trellis_decode_group: value i is table[state after code i] * cb_scale * d, and that state is the
// L-bit window of the bit string start_state . qs (little-endian bit order) that ends with code i, so the values
// do not depend on each other
static void tq_trellis_decode(uint16_t start_state, int K, int L, float d, const uint8_t * GGML_RESTRICT qs,
                              float * GGML_RESTRICT y) {
    const int N = QK_VTQ_TRELLIS;
    if (d == 0.0f) {
        memset(y, 0, N*sizeof(float));
        return;
    }
    const uint32_t Lmask = (1u << L) - 1u;

    // the bit string with start_state in the upper L of 16 bits, so that the window of value i starts at bit
    // (i + 1)*K + 16 - L, and 8 bytes for the 64-bit reads of the last values
    uint8_t buf[2 + QK_VTQ_TRELLIS/2 + 8] = {0};
    const uint32_t s16 = (start_state & Lmask) << (16 - L);
    buf[0] = (uint8_t) s16;
    buf[1] = (uint8_t) (s16 >> 8);
    memcpy(buf + 2, qs, N*K/8);

    for (int i = 0; i < N; i += 8) {
        // the windows of values i .. i + 7 lie in 7*K + L <= 44 bits after bit p
        const int      p = (i + 1)*K + 16 - L;
        const uint64_t w = tq_load_le64(buf + p/8) >> (p % 8);
        for (int m = 0; m < 8; m++) {
            y[i + m] = tq_trellis_scaled[(w >> (m*K)) & Lmask] * d;
        }
    }
}

#define TQ_TRELLIS_DECODER(name, K, L)                                                                         \
    static void name##_decode(const void * GGML_RESTRICT vx, float * GGML_RESTRICT y, int64_t n) {            \
        const block_##name * x = (const block_##name *) vx;                                                    \
        for (int64_t i = 0; i < n / QK_VTQ_TRELLIS; i++) {                                                     \
            tq_trellis_decode(x[i].start_state, K, L, GGML_CPU_FP16_TO_FP32(x[i].d), x[i].qs,                  \
                              y + i*QK_VTQ_TRELLIS);                                                           \
        }                                                                                                      \
    }

// with n_out exact values written over the trellis values (a later one at the same position wins)
#define TQ_TRELLIS_OUTLIER_DECODER(name, K, n_out)                                                             \
    static void name##_decode(const void * GGML_RESTRICT vx, float * GGML_RESTRICT y, int64_t n) {            \
        const block_##name * x = (const block_##name *) vx;                                                    \
        for (int64_t i = 0; i < n / QK_VTQ_TRELLIS; i++) {                                                     \
            float * yi = y + i*QK_VTQ_TRELLIS;                                                                 \
            tq_trellis_decode(x[i].start_state, K, GGML_TRELLIS_L, GGML_CPU_FP16_TO_FP32(x[i].d), x[i].qs, yi); \
            ggml_trellis_outliers_apply(x[i].outlier_pos, (const ggml_fp16_t *) x[i].outlier_val, n_out, yi);  \
        }                                                                                                      \
    }

TQ_TRELLIS_DECODER(vtq2_2,  2, GGML_TRELLIS_L)
TQ_TRELLIS_DECODER(vtq3_2,  3, GGML_TRELLIS_L)
TQ_TRELLIS_DECODER(vtq4_2,  4, GGML_TRELLIS_L)
TQ_TRELLIS_DECODER(vtq2_2s, 2, GGML_TRELLIS_L_S)
TQ_TRELLIS_DECODER(vtq3_2s, 3, GGML_TRELLIS_L_S)
TQ_TRELLIS_DECODER(vtq4_2s, 4, GGML_TRELLIS_L_S)
TQ_TRELLIS_OUTLIER_DECODER(vtq2_3,  2, VTQ_OUTLIER_K)
TQ_TRELLIS_OUTLIER_DECODER(vtq3_3,  3, VTQ_OUTLIER_K)
TQ_TRELLIS_OUTLIER_DECODER(vtq4_3,  4, VTQ_OUTLIER_K)
TQ_TRELLIS_OUTLIER_DECODER(vtq3_v8, 3, VTQ_OUTLIER_K_V8)

// the first row r of butterfly k (rows r and r + len) of a Walsh-Hadamard stage, len a power of two
static inline int tq_wht_pair(int k, int len) {
    return (k & ~(len - 1))*2 + (k & (len - 1));
}

#if defined(__AVX2__)
// one stage over 8 rows held in registers
static inline void tq_wht8_stage(__m256 v[8], int len) {
    for (int k = 0; k < 4; k++) {
        const int    r = tq_wht_pair(k, len);
        const __m256 u = v[r];
        v[r]       = _mm256_add_ps(u, v[r + len]);
        v[r + len] = _mm256_sub_ps(u, v[r + len]);
    }
}

// the remaining stages over 8 rows, stored to y
static inline void tq_wht8_store(__m256 v[8], float * y) {
    tq_wht8_stage(v, 1);
    tq_wht8_stage(v, 2);
    tq_wht8_stage(v, 4);
    for (int r = 0; r < 8; r++) {
        _mm256_storeu_ps(y + 8*r, v[r]);
    }
}
#else
// one stage over 16 rows from x to y
static void tq_wht16_stage(const float * GGML_RESTRICT x, float * GGML_RESTRICT y, int len) {
    for (int k = 0; k < 8; k++) {
        const int r = tq_wht_pair(k, len);
        for (int lo = 0; lo < 8; lo++) {
            y[8*r + lo]         = x[8*r + lo] + x[8*(r + len) + lo];
            y[8*(r + len) + lo] = x[8*r + lo] - x[8*(r + len) + lo];
        }
    }
}
#endif

// y[a] = sum over r of (-1)^parity(a & r) x[r] for 16 rows of 8 values (the Walsh-Hadamard transform over the row
// index, unscaled)
static void tq_wht16_rows(const float * GGML_RESTRICT x, float * GGML_RESTRICT y) {
#if defined(__AVX2__)
    // the butterflies of rows r and r + 8 first, then each half on its own, so that 8 rows are held at a time
    __m256 v[8];
    for (int r = 0; r < 8; r++) {
        const __m256 a = _mm256_loadu_ps(x + 8*r);
        const __m256 b = _mm256_loadu_ps(x + 8*(r + 8));
        v[r] = _mm256_add_ps(a, b);
        _mm256_storeu_ps(y + 8*(r + 8), _mm256_sub_ps(a, b));
    }
    tq_wht8_store(v, y);
    for (int r = 0; r < 8; r++) {
        v[r] = _mm256_loadu_ps(y + 8*(r + 8));
    }
    tq_wht8_store(v, y + 64);
#else
    // each stage from one buffer into another, so that the compiler sees that the rows do not overlap
    float a[16*8];
    float b[16*8];
    tq_wht16_stage(x, a, 1);
    tq_wht16_stage(a, b, 2);
    tq_wht16_stage(b, a, 4);
    tq_wht16_stage(a, y, 8);
#endif
}

// a . b over 8 values, summed as a tree
static inline float tq_dot8(const float * a, const float * b) {
    return ((a[0]*b[0] + a[1]*b[1]) + (a[2]*b[2] + a[3]*b[3])) + ((a[4]*b[4] + a[5]*b[5]) + (a[6]*b[6] + a[7]*b[7]));
}

// A KTQ{K}_3S block decodes to y = D H t (t the trellis values) with VTQ_OUTLIER_K exact values written over it (a later
// one at the same position wins). In the rotated domain y is t, and an outlier val at p adds q_p (val - y_p) to q . y,
// with y_p = s_p h_p . t (s_p its sign, h_p column p of H: (-1)^parity(p & j) / sqrt(128)). As 16 rows of 8 values
// (j = 8*r + lo, p = 8*a + l), (-1)^parity(p & j) is (-1)^parity(a & r) (-1)^parity(l & lo): the sum over r is row a of
// the Walsh-Hadamard transform over the rows. Writes t to kr and the outliers at offset i0 of the row to out.
static int ktq_trellis_block_rot(int K, ggml_half d, uint16_t start_state, const uint8_t * GGML_RESTRICT qs,
                                 const uint8_t * GGML_RESTRICT opos, const ggml_half * GGML_RESTRICT oval,
                                 float * GGML_RESTRICT kr, int64_t i0,
                                 struct ggml_fa_tq_k_outlier * GGML_RESTRICT out) {
    const int N = QK_VTQ_TRELLIS;
    tq_trellis_decode(start_state, K, GGML_TRELLIS_L_S, GGML_CPU_FP16_TO_FP32(d), qs, kr);

    float tw[16][8];
    tq_wht16_rows(kr, &tw[0][0]);

    const float     h_scale = 1.0f / sqrtf((float) N);
    const uint8_t * signs   = ggml_ktq_signs();
    int n_out = 0;
    for (int o = 0; o < VTQ_OUTLIER_K; o++) {
        const int p = opos[o];
        bool later = false;
        for (int o2 = o + 1; o2 < VTQ_OUTLIER_K; o2++) {
            later |= opos[o2] == p;
        }
        if (p >= N || later) {
            continue;
        }
        const float yp = tq_sign(signs, p) * tq_dot8(tq_walsh8[p % 8], tw[p / 8]) * h_scale;
        out[n_out].pos   = (int32_t) (i0 + p);
        out[n_out].delta = GGML_CPU_FP16_TO_FP32(oval[o]) - yp;
        n_out++;
    }
    return n_out;
}

#define KTQ_TRELLIS_DECODER(name, K)                                                                           \
    static int name##_decode_rot(const void * GGML_RESTRICT vx, float * GGML_RESTRICT kr,                      \
                                 struct ggml_fa_tq_k_outlier * GGML_RESTRICT out, int64_t n) {                 \
        const block_##name * x = (const block_##name *) vx;                                                    \
        int n_out = 0;                                                                                         \
        for (int64_t i = 0; i < n / QK_VTQ_TRELLIS; i++) {                                                     \
            n_out += ktq_trellis_block_rot(K, x[i].d, x[i].start_state, x[i].qs, x[i].outlier_pos,             \
                                           x[i].outlier_val, kr + i*QK_VTQ_TRELLIS, i*QK_VTQ_TRELLIS,          \
                                           out + n_out);                                                       \
        }                                                                                                      \
        return n_out;                                                                                          \
    }

KTQ_TRELLIS_DECODER(ktq2_3s, 2)
KTQ_TRELLIS_DECODER(ktq3_3s, 3)
KTQ_TRELLIS_DECODER(ktq4_3s, 4)

ggml_fa_tq_k_decode_t ggml_fa_tq_k_decoder(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_KTQ1_1:  return tq1_1_decode_rot;
        case GGML_TYPE_KTQ2_1:  return tq2_1_decode_rot;
        case GGML_TYPE_KTQ3_1:  return tq3_1_decode_rot;
        case GGML_TYPE_KTQ4_1:  return tq4_1_decode_rot;
        case GGML_TYPE_KTQ2_3S: return ktq2_3s_decode_rot;
        case GGML_TYPE_KTQ3_3S: return ktq3_3s_decode_rot;
        case GGML_TYPE_KTQ4_3S: return ktq4_3s_decode_rot;
        default:                return NULL;
    }
}

int64_t ggml_fa_tq_k_max_outliers(int64_t n) {
    return n / QK_VTQ_TRELLIS * VTQ_OUTLIER_K;
}

ggml_to_float_t ggml_fa_tq_v_decoder(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_VTQ1_1:  return vtq1_1_decode;
        case GGML_TYPE_VTQ2_1:  return vtq2_1_decode;
        case GGML_TYPE_VTQ3_1:  return vtq3_1_decode;
        case GGML_TYPE_VTQ4_1:  return vtq4_1_decode;
        case GGML_TYPE_VTQ2_2:  return vtq2_2_decode;
        case GGML_TYPE_VTQ3_2:  return vtq3_2_decode;
        case GGML_TYPE_VTQ4_2:  return vtq4_2_decode;
        case GGML_TYPE_VTQ2_2S: return vtq2_2s_decode;
        case GGML_TYPE_VTQ3_2S: return vtq3_2s_decode;
        case GGML_TYPE_VTQ4_2S: return vtq4_2s_decode;
        case GGML_TYPE_VTQ2_3:  return vtq2_3_decode;
        case GGML_TYPE_VTQ3_3:  return vtq3_3_decode;
        case GGML_TYPE_VTQ4_3:  return vtq4_3_decode;
        case GGML_TYPE_VTQ3_V8: return vtq3_v8_decode;
        default:                return NULL;
    }
}
