// Mat-vec for the codebook i-quants (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) on Turing, 1 to 8 columns.
//
// Why: in the generic mmvq kernel a 128-thread block computes one output row (two rows for 2..8 columns). For these
// types every 32 weights need codebook gathers; on sm_75 a gather from a __device__ table with a different index per
// lane costs one L1 wavefront per distinct cache line, so the kernel is bound by instructions and latency, not by
// memory: a 27B model with a 2-bit i-quant mix reaches 87-165 GB/s of the 336 GB/s of an RTX 2060. The shared memory
// staging of the IQ2_XXS / IQ2_XS grid in the generic kernel speeds up the gathers but costs 2-4 KiB of loads and a
// barrier per row, as much as the row's own weights at K = 5120. Every block also reads the activations again from L2.
// From 3 or 6 columns on MMQ takes over, whose int8 tiles cost about as much as the decoding of the i-quants.
//
// Here the blocks are persistent: a block stages the codebook and the activations of all columns into shared memory
// once and then walks over many rows. A warp computes IQT_ROWS rows at a time with no block-level reduction. One lane
// handles one 32-weight piece (one q8_1 block of the activations) per step: it decodes the piece of each of its rows
// once into 8 packed int8x4 words and multiplies it with every column. The activations are planar in shared memory:
// per column the first 16 bytes of all pieces, then the second 16 bytes, then one (d, s) pair per 32. The lanes read
// consecutive pieces, so each 16-byte load of a warp covers 512 contiguous bytes without bank conflicts. The codebook
// lies in shared memory in several interleaved copies (iqt_rep), lane l reads copy l % rep: the indices are random,
// and only lanes of the same copy can hit the same bank. After the K loop a warp sums its NCOLS*IQT_ROWS partial sums
// with a reduce-scatter (iqt_reduce_scatter): 7 instead of 40 shuffles per 8 sums, so the shared memory pipe, which
// the shuffles share, is free for the loads. The signs are decoded with integer multiplications (FMA pipe) instead of
// the emulated __vcmpne4 / __vsub4 (ALU pipe); a sign table in shared memory was 10-20 % slower.
// A K range whose activations do not fit into shared memory (ffn_down with 3 or more columns) is split into slices of
// whole x blocks, run as consecutive launches: the first writes dst, the following ones add to it.
//
// The integer arithmetic of a piece is the one of the generic vec_dot_*_q8_1 functions (same partial sums, same
// integer scaling). Only the fp32 summation order differs: a lane adds its pieces in K order, then the warp reduces
// with xor shuffles. The result of a (row, column) depends only on the weights and that column's activations, not on
// the number of rows, columns or blocks.
//
// RTX 2060, Qwen3.8-27B UD-IQ2_XXS (IQ1_S/IQ2_*/IQ3_* mix): decode 15.8 -> 27.3 t/s, 6 parallel sequences
// 57.0 -> 87.6 t/s, 8 sequences 71 -> 93 t/s. An int8 tensor core variant (mma m8n8k16, a warp per 8 rows x 8
// columns, ~45 registers) was 30 % slower at 4..8 columns: each lane decodes a quarter of a piece, so the per-piece
// overhead and the shuffles of the raw words count four times.
#pragma once

#include "common.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>

#define IQT_ROWS     4           // rows per warp step
#define IQT_MAX_SMEM (64*1024)   // shared memory per block (opt-in above 48 KiB, the Turing maximum)

// warps per block: one column needs little shared memory, so several blocks of 8 warps share an SM; with more columns
// one block of 16 warps (at most 128 registers per thread) holds the larger activation slice
static constexpr __host__ __device__ int iqt_nwarps(const int ncols_dst) {
    return ncols_dst == 1 ? 8 : 16;
}

template <ggml_type type> struct iqt_traits;
template <> struct iqt_traits<GGML_TYPE_IQ2_XXS> { using block = block_iq2_xxs; using grid_t = uint2;    static constexpr int ngrid = 256;        static constexpr int vdr = VDR_IQ2_XXS_Q8_1_MMVQ; static constexpr int qi = QI2_XXS; };
template <> struct iqt_traits<GGML_TYPE_IQ2_XS>  { using block = block_iq2_xs;  using grid_t = uint2;    static constexpr int ngrid = 512;        static constexpr int vdr = VDR_IQ2_XS_Q8_1_MMVQ;  static constexpr int qi = QI2_XS;  };
template <> struct iqt_traits<GGML_TYPE_IQ2_S>   { using block = block_iq2_s;   using grid_t = uint2;    static constexpr int ngrid = 1024;       static constexpr int vdr = VDR_IQ2_S_Q8_1_MMVQ;   static constexpr int qi = QI2_S;   };
template <> struct iqt_traits<GGML_TYPE_IQ3_XXS> { using block = block_iq3_xxs; using grid_t = uint32_t; static constexpr int ngrid = 256;        static constexpr int vdr = VDR_IQ3_XXS_Q8_1_MMVQ; static constexpr int qi = QI3_XXS; };
template <> struct iqt_traits<GGML_TYPE_IQ3_S>   { using block = block_iq3_s;   using grid_t = uint32_t; static constexpr int ngrid = 512;        static constexpr int vdr = VDR_IQ3_S_Q8_1_MMVQ;   static constexpr int qi = QI3_S;   };
template <> struct iqt_traits<GGML_TYPE_IQ1_S>   { using block = block_iq1_s;   using grid_t = uint32_t; static constexpr int ngrid = NGRID_IQ1S; static constexpr int vdr = VDR_IQ1_S_Q8_1_MMVQ;  static constexpr int qi = QI1_S;   };

template <ggml_type type> static __device__ __forceinline__ const void * iqt_grid_src();
template <> __device__ __forceinline__ const void * iqt_grid_src<GGML_TYPE_IQ2_XXS>() { return iq2xxs_grid;   }
template <> __device__ __forceinline__ const void * iqt_grid_src<GGML_TYPE_IQ2_XS>()  { return iq2xs_grid;    }
template <> __device__ __forceinline__ const void * iqt_grid_src<GGML_TYPE_IQ2_S>()   { return iq2s_grid;     }
template <> __device__ __forceinline__ const void * iqt_grid_src<GGML_TYPE_IQ3_XXS>() { return iq3xxs_grid;   }
template <> __device__ __forceinline__ const void * iqt_grid_src<GGML_TYPE_IQ3_S>()   { return iq3s_grid;     }
template <> __device__ __forceinline__ const void * iqt_grid_src<GGML_TYPE_IQ1_S>()   { return iq1s_grid_gpu; }

// The signs of 8 weights from 8 sign bits b (bit k for weight k): the bits of each half are spread to bit 0 of the 4
// bytes (multiplication with 0x00204081, no carries), times 0xFF gives the byte mask, and (g ^ mask) + bit is
// __vsub4(g ^ mask, mask), exact since no codebook byte is 0. __vcmpne4 and __vsub4 are emulated on sm_75 (ALU pipe),
// the multiplications run on the FMA pipe.
static __device__ __forceinline__ void iqt_signs8(const uint32_t b, const uint32_t g0, const uint32_t g1,
                                                  int & w0, int & w1) {
    const uint32_t t0 = ((b & 0x0F) * 0x00204081u) & 0x01010101u;
    const uint32_t t1 = (((b >> 4) & 0x0F) * 0x00204081u) & 0x01010101u;
    w0 = (int) ((g0 ^ (t0 * 0xFFu)) + t0);
    w1 = (int) ((g1 ^ (t1 * 0xFFu)) + t1);
}
// 7 sign bits with the 8th as their parity (IQ2_XXS, IQ2_XS, IQ3_XXS)
static __device__ __forceinline__ uint32_t iqt_ksigns(const uint32_t v7) {
    const uint32_t v = v7 & 0x7F;
    return v | ((__popc(v) & 1) << 7);
}

// One decoded 32-weight piece: w[8] are the signed int8x4 weights in activation order, the rest is the scaling.
// load() takes the x block and the quant offset iqs of the generic vec_dot; dot() is that vec_dot for one column with
// the 32 activation quants u[8] and the (d, d*sum) pair ds of their q8_1 block.
template <ggml_type type> struct iqt_piece;

template <> struct iqt_piece<GGML_TYPE_IQ2_XXS> {
    int w[8]; int ls; float d;
    template <int REP>
    __device__ __forceinline__ void load(const block_iq2_xxs * bq2, const int iqs, const uint2 * grid) {
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t * aux8 = (const uint8_t *) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = grid[(aux8[k0/2])*REP];
            iqt_signs8(iqt_ksigns(aux32 >> (7 * k0 / 2)), grid_pos.x, grid_pos.y, w[k0 + 0], w[k0 + 1]);
        }
        ls = aux32 >> 27 | 1;
        d  = __half2float(bq2->d);
    }
    __device__ __forceinline__ float dot(const int (&u)[8], const float2 ds) const {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sumi = ggml_cuda_dp4a(w[i], u[i], sumi);
        }
        sumi = sumi * ls / 8;
        return d * ds.x * sumi;
    }
};

// IQ2_XS and IQ2_S: two 16-weight halves with their own 4-bit scale
struct iqt_piece_2scales {
    int w[8]; int ls0; int ls1; float d;
    __device__ __forceinline__ float dot(const int (&u)[8], const float2 ds) const {
        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sumi0 = ggml_cuda_dp4a(w[i + 0], u[i + 0], sumi0);
            sumi1 = ggml_cuda_dp4a(w[i + 4], u[i + 4], sumi1);
        }
        const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
        return d * ds.x * sumi;
    }
};

template <> struct iqt_piece<GGML_TYPE_IQ2_XS> : iqt_piece_2scales {
    template <int REP>
    __device__ __forceinline__ void load(const block_iq2_xs * bq2, const int iqs, const uint2 * grid) {
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
        const uint16_t * q2 = (const uint16_t *) &q2_packed;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = grid[(q2[l0/2] & 0x1FF)*REP];
            iqt_signs8(iqt_ksigns(q2[l0/2] >> 9), grid_pos.x, grid_pos.y, w[l0 + 0], w[l0 + 1]);
        }
        ls0 = bq2->scales[iqs/2] & 0x0F;
        ls1 = bq2->scales[iqs/2] >> 4;
        d   = __half2float(bq2->d);
    }
};

template <> struct iqt_piece<GGML_TYPE_IQ2_S> : iqt_piece_2scales {
    template <int REP>
    __device__ __forceinline__ void load(const block_iq2_s * bq2, const int iqs, const uint2 * grid) {
        const int       qs_packed = get_int_b2(bq2->qs, iqs/2);
        const uint8_t * qs        = (const uint8_t *) &qs_packed;
        const int qh = bq2->qh[iqs/2];
        const int       signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iqs/2);
        const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = grid[(qs[l0/2] | ((qh << (8-l0)) & 0x300))*REP];
            iqt_signs8(signs_packed_8[l0/2], grid_pos.x, grid_pos.y, w[l0 + 0], w[l0 + 1]);
        }
        ls0 = bq2->scales[iqs/2] & 0x0F;
        ls1 = bq2->scales[iqs/2] >> 4;
        d   = __half2float(bq2->d);
    }
};

template <> struct iqt_piece<GGML_TYPE_IQ3_XXS> {
    int w[8]; int ls; float d;
    template <int REP>
    __device__ __forceinline__ void load(const block_iq3_xxs * bq3, const int iqs, const uint32_t * grid) {
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs+1));
        const uint8_t * q3 = (const uint8_t *) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iqs/2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            iqt_signs8(iqt_ksigns(aux32 >> (7*l0/2)), grid[(q3[l0 + 0])*REP], grid[(q3[l0 + 1])*REP],
                       w[l0 + 0], w[l0 + 1]);
        }
        ls = aux32 >> 28;
        d  = __half2float(bq3->d);
    }
    __device__ __forceinline__ float dot(const int (&u)[8], const float2 ds) const {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sumi = ggml_cuda_dp4a(w[i], u[i], sumi);
        }
        sumi = (ls*sumi + sumi/2)/2;
        return d * ds.x * sumi;
    }
};

template <> struct iqt_piece<GGML_TYPE_IQ3_S> {
    int w[8]; int scale; float d;
    template <int REP>
    __device__ __forceinline__ void load(const block_iq3_s * bq3, const int iqs, const uint32_t * grid) {
        const int2      qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t * qs        = (const uint8_t *) &qs_packed;
        const int qh = bq3->qh[iqs/2];
        const int       signs_packed_32 = get_int_b2(bq3->signs, iqs/2);
        const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid_x = grid[(qs[l0 + 0] | ((qh << (8 - l0)) & 0x100))*REP];
            const int grid_y = grid[(qs[l0 + 1] | ((qh << (7 - l0)) & 0x100))*REP];
            iqt_signs8(signs_packed_8[l0/2], grid_x, grid_y, w[l0 + 0], w[l0 + 1]);
        }
        scale = 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
        d     = __half2float(bq3->d);
    }
    __device__ __forceinline__ float dot(const int (&u)[8], const float2 ds) const {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sumi = ggml_cuda_dp4a(w[i], u[i], sumi);
        }
        return d * ds.x * (sumi * scale);
    }
};

template <> struct iqt_piece<GGML_TYPE_IQ1_S> {
    int w[8]; float d1q; float delta;
    template <int REP>
    __device__ __forceinline__ void load(const block_iq1_s * bq1, const int iqs, const uint32_t * grid) {
        const int       qs_packed = get_int_b2(bq1->qs, iqs);
        const uint8_t * qs        = (const uint8_t *) &qs_packed;
        const int qh = bq1->qh[iqs];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int g = grid[(qs[l0/2] | (((qh >> 3*(l0/2)) & 0x07) << 8))*REP];
            w[l0 + 0] = (g >> 0) & 0x0F0F0F0F;
            w[l0 + 1] = (g >> 4) & 0x0F0F0F0F;
        }
        d1q   = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
        delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
    }
    __device__ __forceinline__ float dot(const int (&u)[8], const float2 ds) const {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sumi = ggml_cuda_dp4a(w[i], u[i], sumi);
        }
        return d1q * (ds.x*sumi + ds.y*delta);
    }
};

template <ggml_type type>
static constexpr bool iqt_is_supported_type() {
    return type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
           type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S  || type == GGML_TYPE_IQ1_S;
}

template <ggml_type type>
static constexpr __host__ __device__ size_t iqt_grid_bytes() {
    return iqt_traits<type>::ngrid * sizeof(typename iqt_traits<type>::grid_t);
}

// copies of the codebook in shared memory: entry i of copy c lies at i*rep + c and lane l reads copy l % rep, so only
// lanes of the same copy can hit the same bank (the indices are random). Up to 8 KiB with one column (several blocks
// share an SM), up to 16 KiB with 2..7 columns and 8 KiB with 8, so that the activations of K = 5120 still fit into one
// launch next to the copies.
template <ggml_type type>
static constexpr __host__ __device__ int iqt_rep(const int ncols_dst) {
    const int bytes  = (int) iqt_grid_bytes<type>();
    const int budget = ncols_dst == 1 || ncols_dst >= 8 ? 8192 : 16384;
    int rep = 1;
    while (rep < 16 && 2*rep*bytes <= budget) {
        rep *= 2;
    }
    return rep;
}

// shared memory: the codebook, then per column npieces*32 int8 quants, then per column npieces (d, s) pairs
template <ggml_type type>
static constexpr size_t iqt_smem_bytes(const int npieces, const int ncols_dst) {
    return iqt_rep<type>(ncols_dst)*iqt_grid_bytes<type>() + (size_t) ncols_dst*npieces*(QK8_1 + sizeof(float2));
}

static __device__ __forceinline__ float iqt_glu(const float x, const float gate, const ggml_glu_op glu_op) {
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:     return x * ggml_cuda_op_silu_single(gate);
        case GGML_GLU_OP_GEGLU:      return x * ggml_cuda_op_gelu_single(gate);
        case GGML_GLU_OP_SWIGLU_OAI: return ggml_cuda_op_swiglu_oai_single(gate, x);
        default:                     return x * gate;
    }
}

// Sums V values over the 32 lanes of a warp with P-1 + (5 - log2 P) shuffles instead of 5*V (P = V rounded up to a
// power of two, at most 32): each xor step sends half of the values still held and keeps the other half, so after
// log2 P steps lane l holds the sum of value l >> (5 - log2 P). The additions pair the same lanes in the same order
// as warp_reduce_sum (xor 16, 8, 4, 2, 1), the sums are bit-identical. Returns the sum, idx is its value index.
template <int V>
static __device__ __forceinline__ float iqt_reduce_scatter(const float (&v)[V], int & idx) {
    static_assert(V >= 1 && V <= WARP_SIZE, "at most 32 values");
    constexpr int P     = V <= 1 ? 1 : V <= 2 ? 2 : V <= 4 ? 4 : V <= 8 ? 8 : V <= 16 ? 16 : 32;
    constexpr int steps = P == 1 ? 0 : P == 2 ? 1 : P == 4 ? 2 : P == 8 ? 3 : P == 16 ? 4 : 5;
    const int lane = threadIdx.x;
    float a[P];
#pragma unroll
    for (int i = 0; i < P; ++i) {
        a[i] = i < V ? v[i] : 0.0f;
    }
#pragma unroll
    for (int s = 0; s < steps; ++s) {
        const int  o    = WARP_SIZE/2 >> s;
        const int  half = P >> (s + 1);
        const bool up   = lane & o;
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float keep = up ? a[i + half] : a[i];
            const float send = up ? a[i] : a[i + half];
            a[i] = keep + __shfl_xor_sync(0xFFFFFFFF, send, o, WARP_SIZE);
        }
    }
#pragma unroll
    for (int o = WARP_SIZE/2 >> steps; o > 0; o >>= 1) {
        a[0] += __shfl_xor_sync(0xFFFFFFFF, a[0], o, WARP_SIZE);
    }
    idx = lane >> (5 - steps);
    return a[0];
}

// pieces [p_begin, p_begin + npieces) of K for NCOLS columns; dst = (accumulate ? dst : 0) + x*y.
// Fusion as in the generic kernel, 1 column only: dst = x*y + x_bias, with has_gate glu(x*y + x_bias, gate*y + gate_bias);
// the biases may be null.
template <ggml_type type, int NCOLS, bool has_gate>
__launch_bounds__(iqt_nwarps(NCOLS)*WARP_SIZE, 1)
static __global__ void mul_mat_vec_iq_turing(
        const void * __restrict__ vx, const void * __restrict__ vgate, const block_q8_1 * __restrict__ y,
        const float * __restrict__ x_bias, const float * __restrict__ gate_bias, float * __restrict__ dst,
        const int p_begin, const int npieces, const bool accumulate, const int nrows_x, const int stride_row_x,
        const int stride_col_y, const int stride_col_dst, const ggml_glu_op glu_op) {
    using traits = iqt_traits<type>;
    using block  = typename traits::block;
    using grid_t = typename traits::grid_t;
    constexpr int pieces_per_block = traits::qi / traits::vdr; // 32-weight pieces per 256-weight x block
    constexpr int nwarps   = iqt_nwarps(NCOLS);
    constexpr int nthreads = nwarps*WARP_SIZE;
    static_assert(!has_gate || NCOLS == 1, "the fused gate is only supported for 1 column");

    extern __shared__ int4 iqt_smem[];
    grid_t * s_grid = (grid_t *) iqt_smem;
    constexpr int rep = iqt_rep<type>(NCOLS);
    int    * s_q    = (int *) ((char *) iqt_smem + rep*iqt_grid_bytes<type>());   // [NCOLS][npieces*32 int8]
    float2 * s_ds   = (float2 *) ((char *) s_q + NCOLS*npieces*QK8_1);      // [NCOLS][npieces]

    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;
    ggml_cuda_pdl_sync();
    {
        const grid_t * src = (const grid_t *) iqt_grid_src<type>(); // the tables are only aligned to their element
        for (int i = tid; i < traits::ngrid*rep; i += nthreads) {
            s_grid[i] = src[i / rep];
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const block_q8_1 * yj = y + (int64_t) j*stride_col_y + p_begin;
            int    * q  = s_q  + j*npieces*(QK8_1/4);
            float2 * ds = s_ds + j*npieces;
            // two int4 halves per piece, all first halves then all second halves: the lanes of a warp read
            // consecutive pieces, so a half of 32 pieces is 512 contiguous bytes (no bank conflicts)
            for (int i = tid; i < npieces*(QK8_1/4); i += nthreads) {
                const int piece = i / (QK8_1/4);
                const int k     = i % (QK8_1/4);
                q[((k/4)*npieces + piece)*4 + k%4] = get_int_b4(yj[piece].qs, k);
            }
            for (int i = tid; i < npieces; i += nthreads) {
                ds[i] = __half22float2(yj[i].ds);
            }
        }
    }
    __syncthreads();

    const int lane   = threadIdx.x;
    const int stride = gridDim.x*nwarps*IQT_ROWS;

    for (int row0 = (blockIdx.x*nwarps + threadIdx.y)*IQT_ROWS; row0 < nrows_x; row0 += stride) {
        float sum[NCOLS][IQT_ROWS] = { { 0.0f } };
        float sum_gate[IQT_ROWS]   = { 0.0f };

        for (int p = lane; p < npieces; p += WARP_SIZE) {
            const int kbx = (p_begin + p) / pieces_per_block;
            const int iqs = traits::vdr * ((p_begin + p) % pieces_per_block);
            int    u[NCOLS][8];
            float2 ds[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int4 * q = (const int4 *) (s_q + j*npieces*(QK8_1/4)) + p;
                const int4 u0 = q[0];
                const int4 u1 = q[npieces];
                u[j][0] = u0.x; u[j][1] = u0.y; u[j][2] = u0.z; u[j][3] = u0.w;
                u[j][4] = u1.x; u[j][5] = u1.y; u[j][6] = u1.z; u[j][7] = u1.w;
                ds[j] = s_ds[j*npieces + p];
            }
#pragma unroll
            for (int r = 0; r < IQT_ROWS; ++r) {
                const int64_t row = min(row0 + r, nrows_x - 1); // a tail row repeats the last row, it is not written
                iqt_piece<type> wx;
                wx.template load<rep>((const block *) vx + row*stride_row_x + kbx, iqs, s_grid + lane % rep);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    sum[j][r] += wx.dot(u[j], ds[j]);
                }
                if constexpr (has_gate) {
                    iqt_piece<type> wg;
                    wg.template load<rep>((const block *) vgate + row*stride_row_x + kbx, iqs, s_grid + lane % rep);
                    sum_gate[r] += wg.dot(u[0], ds[0]);
                }
            }
        }

        if constexpr (!has_gate) {
            // one value per lane after the reduction: lane writes column j, row row0 + r of value idx = j*IQT_ROWS + r
            float vals[NCOLS*IQT_ROWS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int r = 0; r < IQT_ROWS; ++r) {
                    vals[j*IQT_ROWS + r] = sum[j][r];
                }
            }
            // in chunks of 8 values (few registers), a lane writes one value per chunk
            constexpr int nv = NCOLS*IQT_ROWS;
            constexpr int CH = nv < 8 ? nv : 8;
#pragma unroll
            for (int c = 0; c < (nv + CH - 1)/CH; ++c) {
                float part[CH];
#pragma unroll
                for (int i = 0; i < CH; ++i) {
                    part[i] = c*CH + i < nv ? vals[c*CH + i] : 0.0f;
                }
                int idx;
                const float v = iqt_reduce_scatter(part, idx);
                idx += c*CH;
                const int j = idx / IQT_ROWS;
                const int r = idx % IQT_ROWS;
                if (idx < nv && row0 + r < nrows_x) {
                    float * d = dst + (int64_t) j*stride_col_dst + row0 + r;
                    float result = (accumulate ? *d : 0.0f) + v;
                    if (NCOLS == 1 && x_bias) {
                        result += x_bias[row0 + r];
                    }
                    *d = result;
                }
            }
            continue;
        }
        // with the gate every lane holds the sums of all rows after the reduction; lane r writes row row0 + r
#pragma unroll
        for (int r = 0; r < IQT_ROWS; ++r) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                sum[j][r] = warp_reduce_sum<WARP_SIZE>(sum[j][r]);
            }
            if constexpr (has_gate) {
                sum_gate[r] = warp_reduce_sum<WARP_SIZE>(sum_gate[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < IQT_ROWS; ++r) {
            if (lane != r || row0 + r >= nrows_x) {
                continue;
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                float * d = dst + (int64_t) j*stride_col_dst + row0 + r;
                float result = (accumulate ? *d : 0.0f) + sum[j][r];
                if constexpr (NCOLS == 1) {
                    if (x_bias) {
                        result += x_bias[row0 + r];
                    }
                    if constexpr (has_gate) {
                        result = iqt_glu(result, sum_gate[r] + (gate_bias ? gate_bias[row0 + r] : 0.0f), glu_op);
                    }
                }
                *d = result;
            }
        }
    }
    GGML_UNUSED_VARS(x_bias, gate_bias, glu_op);
}

template <ggml_type type, int NCOLS, bool has_gate>
static void iqt_launch(const void * vx, const void * vgate, const void * vy, const float * x_bias,
                       const float * gate_bias, float * dst, const int ncols_x, const int nrows_x,
                       const int stride_row_x, const int stride_col_y, const int stride_col_dst,
                       const ggml_glu_op glu_op, cudaStream_t stream) {
    constexpr int nwarps = iqt_nwarps(NCOLS);
    constexpr int ppb    = iqt_traits<type>::qi / iqt_traits<type>::vdr;
    auto kernel = mul_mat_vec_iq_turing<type, NCOLS, has_gate>;

    // slices of whole x blocks that fit into shared memory, as even as possible; with 1 column and the biases or the
    // gate in the call the whole K must fit (the fusion is applied once), which mul_mat_vec_iq_turing_try checks
    const int npieces    = ncols_x / QK8_1;
    const int max_pieces = (int) ((IQT_MAX_SMEM - iqt_rep<type>(NCOLS)*iqt_grid_bytes<type>()) / (NCOLS*(QK8_1 + sizeof(float2)))) / ppb * ppb;
    const int nslices    = (npieces + max_pieces - 1) / max_pieces;
    const int slice      = ((npieces + nslices - 1) / nslices + ppb - 1) / ppb * ppb;

    // persistent grid: as many blocks as fit on the device at once; the occupancy only depends on the shared memory,
    // it is cached per device and 4 KiB class
    static int blocks_per_sm[GGML_CUDA_MAX_DEVICES][IQT_MAX_SMEM/4096] = { { 0 } };
    static bool smem_attr_set[GGML_CUDA_MAX_DEVICES] = { false };
    const int device = ggml_cuda_get_device();
    if (!smem_attr_set[device]) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, IQT_MAX_SMEM));
        smem_attr_set[device] = true;
    }

    for (int p_begin = 0; p_begin < npieces; p_begin += slice) {
        const int    np   = std::min(slice, npieces - p_begin);
        const size_t smem = iqt_smem_bytes<type>(np, NCOLS);
        const int    cls  = (int) ((smem - 1) / 4096);
        if (blocks_per_sm[device][cls] == 0) {
            int n = 0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, nwarps*WARP_SIZE, 4096*(cls + 1)));
            blocks_per_sm[device][cls] = std::max(n, 1);
        }
        const int nrow_groups = (nrows_x + nwarps*IQT_ROWS - 1) / (nwarps*IQT_ROWS);
        const int nblocks = std::max(1, std::min(nrow_groups, ggml_cuda_info().devices[device].nsm*blocks_per_sm[device][cls]));
        kernel<<<nblocks, dim3(WARP_SIZE, nwarps, 1), smem, stream>>>(
            vx, vgate, (const block_q8_1 *) vy, x_bias, gate_bias, dst, p_begin, np, p_begin > 0, nrows_x, stride_row_x,
            stride_col_y, stride_col_dst, glu_op);
        CUDA_CHECK(cudaGetLastError());
    }
}

// the GPUs and calls the kernel covers: Turing, 1..8 columns, one matrix (no ids, no broadcast), fusion with 1 column.
// GGML_CUDA_MMVQ_IQ_TURING=0 turns it off (generic MMVQ / MMQ as before).
static bool iqt_can_use(const int cc, const int ncols_dst, const bool has_ids, const int nchannels_dst,
                        const int nsamples_dst) {
    static const bool disabled = getenv("GGML_CUDA_MMVQ_IQ_TURING") != nullptr && atoi(getenv("GGML_CUDA_MMVQ_IQ_TURING")) == 0;
    return !disabled && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING &&
        ncols_dst >= 1 && ncols_dst <= 8 && !has_ids && nchannels_dst == 1 && nsamples_dst == 1;
}

// returns false when the call is not covered (then the generic kernel runs)
template <ggml_type type>
static bool mul_mat_vec_iq_turing_try(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int stride_row_x,
        const int stride_col_y, const int stride_col_dst, const int nchannels_dst, const int nsamples_dst,
        const int cc, cudaStream_t stream) {
    if constexpr (!iqt_is_supported_type<type>()) {
        GGML_UNUSED_VARS(vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y,
                         stride_col_dst, nchannels_dst, nsamples_dst, cc, stream);
        return false;
    } else {
        const bool has_fusion = fusion.gate || fusion.x_bias || fusion.gate_bias;
        if (!iqt_can_use(cc, ncols_dst, ids != nullptr, nchannels_dst, nsamples_dst) || ncols_x % QK_K != 0 ||
                (has_fusion && (ncols_dst != 1 || iqt_smem_bytes<type>(ncols_x/QK8_1, 1) > IQT_MAX_SMEM))) {
            return false;
        }
        const float * x_bias    = (const float *) fusion.x_bias;
        const float * gate_bias = (const float *) fusion.gate_bias;
#define IQT_LAUNCH(N) iqt_launch<type, N, false>(vx, nullptr, vy, x_bias, nullptr, dst, ncols_x, nrows_x, stride_row_x, \
                                                 stride_col_y, stride_col_dst, GGML_GLU_OP_SWIGLU, stream)
        switch (ncols_dst) {
            case 1:
                if (fusion.gate) {
                    iqt_launch<type, 1, true>(vx, fusion.gate, vy, x_bias, gate_bias, dst, ncols_x, nrows_x, stride_row_x,
                                              stride_col_y, stride_col_dst, fusion.glu_op, stream);
                } else {
                    IQT_LAUNCH(1);
                }
                break;
            case 2:  IQT_LAUNCH(2); break;
            case 3:  IQT_LAUNCH(3); break;
            case 4:  IQT_LAUNCH(4); break;
            case 5:  IQT_LAUNCH(5); break;
            case 6:  IQT_LAUNCH(6); break;
            case 7:  IQT_LAUNCH(7); break;
            default: IQT_LAUNCH(8); break;
        }
#undef IQT_LAUNCH
        return true;
    }
}
