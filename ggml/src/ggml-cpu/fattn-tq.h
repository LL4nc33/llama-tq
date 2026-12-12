#pragma once

#include "ggml.h"

// TurboQuant K/V caches in the CPU flash attention
//
// K: a block of a KTQ type is k = D H c (D the constant sign pattern of the KTQ rotation, H the orthonormal
// Walsh-Hadamard transform over the block, c the coded values), so q . k = (H D q) . c. The flash attention rotates
// each query once (ggml_fa_tq_rotate_q) and dots it with K rows decoded in the rotated domain, without the inverse
// transform per K block. The exact values that a KTQ{K}_3S block writes over D H c are separate terms of q . k.
//
// V: decoders that give the same values as the to_float of the VTQ types, faster.

#ifdef __cplusplus
extern "C" {
#endif

// fills the tables of the decoders, once before any of them runs (ggml_cpu_init)
void ggml_fa_tq_init(void);

// an exact value of a K row that its rotated domain leaves out: it adds q[pos] * delta to q . k
struct ggml_fa_tq_k_outlier {
    int32_t pos;
    float   delta;
};

// decodes a K row of n values in the rotated domain, kr = c per block, and writes the exact values of the KTQ{K}_3S
// blocks to out (q . k = qr . kr + sum of q[pos] * delta); returns their number
typedef int (*ggml_fa_tq_k_decode_t)(const void * GGML_RESTRICT x, float * GGML_RESTRICT kr,
                                     struct ggml_fa_tq_k_outlier * GGML_RESTRICT out, int64_t n);

// the K decoder of a type, NULL for types without a rotation
ggml_fa_tq_k_decode_t ggml_fa_tq_k_decoder(enum ggml_type type);

// the most outliers a K decoder writes for a row of n values
int64_t ggml_fa_tq_k_max_outliers(int64_t n);

// qr = H D q per block of the K type (a type with a K decoder)
void ggml_fa_tq_rotate_q(enum ggml_type type, const float * GGML_RESTRICT q, float * GGML_RESTRICT qr, int64_t n);

// a decoder of V rows with the values of the to_float of the type, NULL for types without one
ggml_to_float_t ggml_fa_tq_v_decoder(enum ggml_type type);

#ifdef __cplusplus
}
#endif
