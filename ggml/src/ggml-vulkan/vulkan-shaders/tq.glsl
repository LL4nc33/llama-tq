// TurboQuant KV cache types of this fork (ktq*_1 / vtq*_1), see ggml/src/ggml-common.h and ggml-quants.c.
// Codebook blocks of 32 values: element j holds the index of codebook entry c (bits*j .. bits*j + bits - 1 of qs,
// LSB first), its value is c * TQ_CB_SCALE * d. KTQ blocks are stored after a randomized Hadamard rotation of the
// block (element signs, then a normalized 32-point Walsh-Hadamard transform). The signs are the same for every
// block (TQ_KTQ_SIGNS, as stored in sb), so <k, q> = <stored k, H (signs * q)>: attention rotates q once instead of
// rotating every key back. VTQ blocks are plain codebook blocks; the graph rotates V before and after attention.

#if !defined(GGML_TQ_COMP)
#define GGML_TQ_COMP

#define QUANT_K_TQ 32
#define TQ_CB_SCALE 0.17677669529663688  // 1/sqrt(32)
#define TQ_KTQ_SIGNS 0x1f0a79a5u         // bit i set: element i keeps its sign

// Lloyd-Max codebooks (PQ_CODEBOOK_*BIT, VTQ_CODEBOOK_2BIT in ggml-quants.c). Functions on constant vectors, not
// const arrays: glslang copies a whole const array into a local variable for every access with a variable index,
// which in the flash attention loops multiplies the code size (very slow pipeline compiles, huge shaders).
float tq_cb1(uint i) { return i != 0u ? 0.797885 : -0.797885; }
float tq_cb2(uint i) { return vec4(-1.489560, -0.451428, 0.451428, 1.489560)[i]; }
float tq_vcb2(uint i) { return vec4(-1.810000, -0.395000, 0.395000, 1.810000)[i]; }
float tq_cb3(uint i) {
    return (i < 4u ? vec4(-2.071926, -1.314996, -0.745325, -0.242405)
                   : vec4( 0.242405,  0.745325,  1.314996,  2.071926))[i & 3u];
}
float tq_cb4(uint i) {
    const vec4 c = i < 8u ? (i < 4u ? vec4(-2.732590, -2.069017, -1.618046, -1.256231)
                                    : vec4(-0.942340, -0.656759, -0.388048, -0.128395))
                          : (i < 12u ? vec4( 0.128395,  0.388048,  0.656759,  0.942340)
                                     : vec4( 1.256231,  1.618046,  2.069017,  2.732590));
    return c[i & 3u];
}

struct block_ktq1_1
{
    uint16_t d; // fp16 bits
    uint8_t qs[4];
    uint8_t sb[QUANT_K_TQ/8];
};

struct block_ktq1_1_packed16
{
    float16_t d;
    uint16_t qs[2];
    uint16_t sb[QUANT_K_TQ/8/2];
};

#if defined(DATA_A_KTQ1_1)
#define QUANT_K QUANT_K_TQ
#define QUANT_R 1
#define QUANT_AUXF 1
#define A_TYPE block_ktq1_1
#define A_TYPE_PACKED16 block_ktq1_1_packed16
#define TQ_BITS 1
#define TQ_QS_BYTES 4
#define TQ_CB tq_cb1
#define TQ_KTQ 1
#endif

struct block_ktq2_1
{
    uint16_t d; // fp16 bits
    uint8_t qs[8];
    uint8_t sb[QUANT_K_TQ/8];
};

struct block_ktq2_1_packed16
{
    float16_t d;
    uint16_t qs[4];
    uint16_t sb[QUANT_K_TQ/8/2];
};

#if defined(DATA_A_KTQ2_1)
#define QUANT_K QUANT_K_TQ
#define QUANT_R 1
#define QUANT_AUXF 1
#define A_TYPE block_ktq2_1
#define A_TYPE_PACKED16 block_ktq2_1_packed16
#define TQ_BITS 2
#define TQ_QS_BYTES 8
#define TQ_CB tq_cb2
#define TQ_KTQ 1
#endif

struct block_ktq3_1
{
    uint16_t d; // fp16 bits
    uint8_t qs[12];
    uint8_t sb[QUANT_K_TQ/8];
};

struct block_ktq3_1_packed16
{
    float16_t d;
    uint16_t qs[6];
    uint16_t sb[QUANT_K_TQ/8/2];
};

#if defined(DATA_A_KTQ3_1)
#define QUANT_K QUANT_K_TQ
#define QUANT_R 1
#define QUANT_AUXF 1
#define A_TYPE block_ktq3_1
#define A_TYPE_PACKED16 block_ktq3_1_packed16
#define TQ_BITS 3
#define TQ_QS_BYTES 12
#define TQ_CB tq_cb3
#define TQ_KTQ 1
#endif

struct block_ktq4_1
{
    uint16_t d; // fp16 bits
    uint8_t qs[16];
    uint8_t sb[QUANT_K_TQ/8];
};

struct block_ktq4_1_packed16
{
    float16_t d;
    uint16_t qs[8];
    uint16_t sb[QUANT_K_TQ/8/2];
};

#if defined(DATA_A_KTQ4_1)
#define QUANT_K QUANT_K_TQ
#define QUANT_R 1
#define QUANT_AUXF 1
#define A_TYPE block_ktq4_1
#define A_TYPE_PACKED16 block_ktq4_1_packed16
#define TQ_BITS 4
#define TQ_QS_BYTES 16
#define TQ_CB tq_cb4
#define TQ_KTQ 1
#endif

struct block_vtq1_1
{
    uint16_t d; // fp16 bits
    uint8_t qs[4];
};

struct block_vtq1_1_packed16
{
    float16_t d;
    uint16_t qs[2];
};

#if defined(DATA_A_VTQ1_1)
#define QUANT_K QUANT_K_TQ
#define QUANT_R 1
#define QUANT_AUXF 1
#define A_TYPE block_vtq1_1
#define A_TYPE_PACKED16 block_vtq1_1_packed16
#define TQ_BITS 1
#define TQ_QS_BYTES 4
#define TQ_CB tq_cb1

#endif

struct block_vtq2_1
{
    uint16_t d; // fp16 bits
    uint8_t qs[8];
};

struct block_vtq2_1_packed16
{
    float16_t d;
    uint16_t qs[4];
};

#if defined(DATA_A_VTQ2_1)
#define QUANT_K QUANT_K_TQ
#define QUANT_R 1
#define QUANT_AUXF 1
#define A_TYPE block_vtq2_1
#define A_TYPE_PACKED16 block_vtq2_1_packed16
#define TQ_BITS 2
#define TQ_QS_BYTES 8
#define TQ_CB tq_vcb2

#endif

struct block_vtq3_1
{
    uint16_t d; // fp16 bits
    uint8_t qs[14];
};

struct block_vtq3_1_packed16
{
    float16_t d;
    uint16_t qs[7];
};

#if defined(DATA_A_VTQ3_1)
#define QUANT_K QUANT_K_TQ
#define QUANT_R 1
#define QUANT_AUXF 1
#define A_TYPE block_vtq3_1
#define A_TYPE_PACKED16 block_vtq3_1_packed16
#define TQ_BITS 3
#define TQ_QS_BYTES 14
#define TQ_CB tq_cb3

#endif

struct block_vtq4_1
{
    uint16_t d; // fp16 bits
    uint8_t qs[16];
};

struct block_vtq4_1_packed16
{
    float16_t d;
    uint16_t qs[8];
};

#if defined(DATA_A_VTQ4_1)
#define QUANT_K QUANT_K_TQ
#define QUANT_R 1
#define QUANT_AUXF 1
#define A_TYPE block_vtq4_1
#define A_TYPE_PACKED16 block_vtq4_1_packed16
#define TQ_BITS 4
#define TQ_QS_BYTES 16
#define TQ_CB tq_cb4

#endif

// IEEE-exact helpers for the encoder: GPUs may round sqrt, division and the conversion to fp16 differently from the
// CPU (and contract a*b + c into fma), which flips codebook choices at the boundaries. x > 0 for the first three.
float tq_ulp_step(float x, int d) { return uintBitsToFloat(uint(int(floatBitsToUint(x)) + d)); }

float tq_sqrt_rn(float x) {
    float s = sqrt(x);
    for (int it = 0; it < 2; ++it) {
        const float lo = tq_ulp_step(s, -1), hi = tq_ulp_step(s, 1);
        float best = s, rb = abs(fma(-s, s, x));
        float r = abs(fma(-lo, lo, x)); if (r < rb) { best = lo; rb = r; }
        r = abs(fma(-hi, hi, x));       if (r < rb) { best = hi; rb = r; }
        s = best;
    }
    return s;
}

float tq_div_rn(float a, float b) {
    float q = a / b;
    for (int it = 0; it < 2; ++it) {
        const float lo = tq_ulp_step(q, -1), hi = tq_ulp_step(q, 1);
        float best = q, rb = abs(fma(-q, b, a));
        float r = abs(fma(-lo, b, a)); if (r < rb) { best = lo; rb = r; }
        r = abs(fma(-hi, b, a));       if (r < rb) { best = hi; rb = r; }
        q = best;
    }
    return q;
}

// fp32 -> fp16 bits, round to nearest even (GGML_FP32_TO_FP16)
uint tq_f32_to_f16_rne(float f) {
    const uint x = floatBitsToUint(f);
    const uint sign = (x >> 16) & 0x8000u;
    const uint e = (x >> 23) & 0xFFu;
    uint m = x & 0x7FFFFFu;
    if (e == 255u) {
        return sign | 0x7C00u | (m != 0u ? 0x200u : 0u);
    }
    const int E = int(e) - 112;
    if (E >= 31) {
        return sign | 0x7C00u;
    }
    if (E <= 0) {
        if (E < -10) {
            return sign;
        }
        m |= 0x800000u;
        const uint sh = uint(14 - E);
        uint h = m >> sh;
        const uint rem = m & ((1u << sh) - 1u), hlf = 1u << (sh - 1u);
        if (rem > hlf || (rem == hlf && (h & 1u) != 0u)) {
            h++;
        }
        return sign | h;
    }
    uint h = (uint(E) << 10) | (m >> 13);
    const uint rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) {
        h++;
    }
    return sign | h;
}

// q -> H (signs * q) for one 32-element block: the rotation the KTQ quantizer applies to the keys
void tq_ktq_rotate(inout float v[QUANT_K_TQ])
{
    for (uint j = 0; j < QUANT_K_TQ; ++j) {
        v[j] = ((TQ_KTQ_SIGNS >> j) & 1u) != 0u ? v[j] : -v[j];
    }
    for (uint len = 1; len < QUANT_K_TQ; len <<= 1) {
        for (uint i = 0; i < QUANT_K_TQ; i += len << 1) {
            for (uint j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (uint j = 0; j < QUANT_K_TQ; ++j) {
        v[j] *= float(TQ_CB_SCALE);
    }
}


// --- Trellis types (vtq*_2, vtq*_2s, vtq*_3, vtq3_v8, ktq*_3s), see ggml-trellis.h ---
// A block holds 128 samples: sample i is code(state_i) / sqrt(128) * d, with state_i = ((state_{i-1} >> K) | (bits_i <<
// (L - K))) mod 2^L, state_-1 = start_state and bits_i the K bits of qs at bit K*i. state_i is therefore the L-bit
// window at bit K*(i + 1) of the stream start_state (L bits) || qs, which makes every sample readable on its own.
// code(s) = ggml_trellis_table()[s], read from the uploaded table.
// The _3 types then overwrite n_out positions with stored fp16 values; the ktq*_3s blocks are additionally rotated
// over the whole block (128-point FWHT after the signs TQ_KTQ_SIGNS128), the outliers taken out before.

#define QUANT_K_TRELLIS 128
#define TQ_TRELLIS_SCALE 0.08838834764831845 // 1/sqrt(128)
const uint TQ_KTQ_SIGNS128[4] = uint[4](0x1f0a79a5u, 0x48f481d1u, 0x2ac2c5fcu, 0x55980a88u);

// the table of ggml_trellis_table, uploaded behind the IQ grids (ggml_vk_init_iq_grids)
#define TQ_TRELLIS_TABLE_OFFSET 29696 // bytes, sizeof(vk_iq_grids)
layout (binding = IQ_GRID_BINDING) readonly buffer TQTrellisTable { float tq_trellis_table[]; };

float tq_trellis_code(uint state) {
    return tq_trellis_table[TQ_TRELLIS_TABLE_OFFSET / 4 + state];
}

// state of sample i from start_state and the two 16-bit qs words w0 = qs[o/16], w1 = qs[o/16 + 1] at o = K*(i+1) - L
// (only read when the window reaches into them); for K*(i+1) < L the window starts in start_state and w0 = qs[0]
uint tq_trellis_state(uint start, uint w0, uint w1, uint K, uint L, uint i) {
    const uint b = K * (i + 1u);
    const uint lmask = (1u << L) - 1u;
    if (b >= L) {
        const uint sh = (b - L) % 16u;
        return ((w0 | (w1 << 16)) >> sh) & lmask;
    }
    return ((start >> b) | ((w0 & ((1u << b) - 1u)) << (L - b))) & lmask;
}

struct block_vtq2_2_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[16];
};

#if defined(DATA_A_VTQ2_2)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_vtq2_2_packed16
#define A_TYPE_PACKED16 block_vtq2_2_packed16
#define TQ_TRELLIS_K 2
#define TQ_TRELLIS_L 16
#define TQ_TRELLIS_NOUT 0
#define TQ_TRELLIS_QS_WORDS 16

#endif

struct block_vtq3_2_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[24];
};

#if defined(DATA_A_VTQ3_2)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_vtq3_2_packed16
#define A_TYPE_PACKED16 block_vtq3_2_packed16
#define TQ_TRELLIS_K 3
#define TQ_TRELLIS_L 16
#define TQ_TRELLIS_NOUT 0
#define TQ_TRELLIS_QS_WORDS 24

#endif

struct block_vtq4_2_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[32];
};

#if defined(DATA_A_VTQ4_2)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_vtq4_2_packed16
#define A_TYPE_PACKED16 block_vtq4_2_packed16
#define TQ_TRELLIS_K 4
#define TQ_TRELLIS_L 16
#define TQ_TRELLIS_NOUT 0
#define TQ_TRELLIS_QS_WORDS 32

#endif

struct block_vtq2_2s_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[16];
};

#if defined(DATA_A_VTQ2_2S)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_vtq2_2s_packed16
#define A_TYPE_PACKED16 block_vtq2_2s_packed16
#define TQ_TRELLIS_K 2
#define TQ_TRELLIS_L 12
#define TQ_TRELLIS_NOUT 0
#define TQ_TRELLIS_QS_WORDS 16

#endif

struct block_vtq3_2s_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[24];
};

#if defined(DATA_A_VTQ3_2S)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_vtq3_2s_packed16
#define A_TYPE_PACKED16 block_vtq3_2s_packed16
#define TQ_TRELLIS_K 3
#define TQ_TRELLIS_L 12
#define TQ_TRELLIS_NOUT 0
#define TQ_TRELLIS_QS_WORDS 24

#endif

struct block_vtq4_2s_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[32];
};

#if defined(DATA_A_VTQ4_2S)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_vtq4_2s_packed16
#define A_TYPE_PACKED16 block_vtq4_2s_packed16
#define TQ_TRELLIS_K 4
#define TQ_TRELLIS_L 12
#define TQ_TRELLIS_NOUT 0
#define TQ_TRELLIS_QS_WORDS 32

#endif

struct block_vtq2_3_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[16];
    uint16_t outlier_pos[2];
    float16_t outlier_val[4];
};

#if defined(DATA_A_VTQ2_3)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_vtq2_3_packed16
#define A_TYPE_PACKED16 block_vtq2_3_packed16
#define TQ_TRELLIS_K 2
#define TQ_TRELLIS_L 16
#define TQ_TRELLIS_NOUT 4
#define TQ_TRELLIS_QS_WORDS 16

#endif

struct block_vtq3_3_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[24];
    uint16_t outlier_pos[2];
    float16_t outlier_val[4];
};

#if defined(DATA_A_VTQ3_3)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_vtq3_3_packed16
#define A_TYPE_PACKED16 block_vtq3_3_packed16
#define TQ_TRELLIS_K 3
#define TQ_TRELLIS_L 16
#define TQ_TRELLIS_NOUT 4
#define TQ_TRELLIS_QS_WORDS 24

#endif

struct block_vtq4_3_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[32];
    uint16_t outlier_pos[2];
    float16_t outlier_val[4];
};

#if defined(DATA_A_VTQ4_3)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_vtq4_3_packed16
#define A_TYPE_PACKED16 block_vtq4_3_packed16
#define TQ_TRELLIS_K 4
#define TQ_TRELLIS_L 16
#define TQ_TRELLIS_NOUT 4
#define TQ_TRELLIS_QS_WORDS 32

#endif

struct block_vtq3_v8_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[24];
    uint16_t outlier_pos[1];
    float16_t outlier_val[2];
};

#if defined(DATA_A_VTQ3_V8)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_vtq3_v8_packed16
#define A_TYPE_PACKED16 block_vtq3_v8_packed16
#define TQ_TRELLIS_K 3
#define TQ_TRELLIS_L 16
#define TQ_TRELLIS_NOUT 2
#define TQ_TRELLIS_QS_WORDS 24

#endif

struct block_ktq2_3s_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[16];
    uint16_t outlier_pos[2];
    float16_t outlier_val[4];
};

#if defined(DATA_A_KTQ2_3S)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_ktq2_3s_packed16
#define A_TYPE_PACKED16 block_ktq2_3s_packed16
#define TQ_TRELLIS_K 2
#define TQ_TRELLIS_L 12
#define TQ_TRELLIS_NOUT 4
#define TQ_TRELLIS_QS_WORDS 16
#define TQ_TRELLIS_ROT 1
#endif

struct block_ktq3_3s_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[24];
    uint16_t outlier_pos[2];
    float16_t outlier_val[4];
};

#if defined(DATA_A_KTQ3_3S)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_ktq3_3s_packed16
#define A_TYPE_PACKED16 block_ktq3_3s_packed16
#define TQ_TRELLIS_K 3
#define TQ_TRELLIS_L 12
#define TQ_TRELLIS_NOUT 4
#define TQ_TRELLIS_QS_WORDS 24
#define TQ_TRELLIS_ROT 1
#endif

struct block_ktq4_3s_packed16
{
    float16_t d;
    uint16_t start_state;
    uint16_t qs[32];
    uint16_t outlier_pos[2];
    float16_t outlier_val[4];
};

#if defined(DATA_A_KTQ4_3S)
#define QUANT_K QUANT_K_TRELLIS
#define QUANT_R 1
#define A_TYPE block_ktq4_3s_packed16
#define A_TYPE_PACKED16 block_ktq4_3s_packed16
#define TQ_TRELLIS_K 4
#define TQ_TRELLIS_L 12
#define TQ_TRELLIS_NOUT 4
#define TQ_TRELLIS_QS_WORDS 32
#define TQ_TRELLIS_ROT 1
#endif

// write views of the 12-state-bit trellis blocks for the encoder (fp16 values as raw bits, rounded by tq_f32_to_f16_rne)
struct block_vtq2_2s_w
{
    uint16_t d;
    uint16_t start_state;
    uint16_t qs[16];
};
#if defined(DATA_A_VTQ2_2S)
#define A_TYPE_W block_vtq2_2s_w
#endif
struct block_vtq3_2s_w
{
    uint16_t d;
    uint16_t start_state;
    uint16_t qs[24];
};
#if defined(DATA_A_VTQ3_2S)
#define A_TYPE_W block_vtq3_2s_w
#endif
struct block_vtq4_2s_w
{
    uint16_t d;
    uint16_t start_state;
    uint16_t qs[32];
};
#if defined(DATA_A_VTQ4_2S)
#define A_TYPE_W block_vtq4_2s_w
#endif
struct block_ktq2_3s_w
{
    uint16_t d;
    uint16_t start_state;
    uint16_t qs[16];
    uint16_t outlier_pos[2];
    uint16_t outlier_val[4];
};
#if defined(DATA_A_KTQ2_3S)
#define A_TYPE_W block_ktq2_3s_w
#endif
struct block_ktq3_3s_w
{
    uint16_t d;
    uint16_t start_state;
    uint16_t qs[24];
    uint16_t outlier_pos[2];
    uint16_t outlier_val[4];
};
#if defined(DATA_A_KTQ3_3S)
#define A_TYPE_W block_ktq3_3s_w
#endif
struct block_ktq4_3s_w
{
    uint16_t d;
    uint16_t start_state;
    uint16_t qs[32];
    uint16_t outlier_pos[2];
    uint16_t outlier_val[4];
};
#if defined(DATA_A_KTQ4_3S)
#define A_TYPE_W block_ktq4_3s_w
#endif

#endif // !defined(GGML_TQ_COMP)
