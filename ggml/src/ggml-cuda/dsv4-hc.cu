#include "common.cuh"
#include "dsv4-hc.cuh"

// the strides are passed in elements, so the kernels also accept non-contiguous views

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

template <bool has_comb, bool gated = false>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float   scale_in  = 0.0f,
        float   scale_out = 0.0f) {
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float pv = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        pv = scale_out * (1.0f / (1.0f + expf(-(scale_in * pv))));
    }

    float sum = x[i0*sx0 + it*sx1] * pv;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

// hc_post with one thread per element and token: the hc residual values and x are read once and all hc outputs
// written, instead of one thread per output stream that reads every residual stream again. With pre_out, the
// weighted sum of the new streams that a following hc_pre reads is written as well (pre_w: hc weights).
// At most HC_MAX streams; the sums run in the order of the per-stream kernels, so the results are the same.
#define DSV4_HC_MAX 8
template <bool has_comb, bool with_pre>
static __global__ void dsv4_hc_post_rows_f32(
        const float * x, const float * residual, const float * post, const float * comb, float * dst,
        const float * pre_w, float * pre_out,
        int64_t n_embd, int hc, int64_t n_tokens,
        int64_t sx0, int64_t sx1,
        int64_t sr0, int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd0, int64_t sd1, int64_t sd2,
        int64_t sw0, int64_t sw1,
        int64_t so0, int64_t so1) {
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= n_embd * n_tokens) {
        return;
    }
    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float r[DSV4_HC_MAX];
#pragma unroll
    for (int h = 0; h < DSV4_HC_MAX; ++h) {
        if (h < hc) {
            r[h] = residual[i0*sr0 + h*sr1 + it*sr2];
        }
    }
    const float xv = x[i0*sx0 + it*sx1];

    float pre_sum = 0.0f;
#pragma unroll
    for (int idst = 0; idst < DSV4_HC_MAX; ++idst) {
        if (idst >= hc) {
            break;
        }
        float sum = xv * post[idst*sp0 + it*sp1];
        if constexpr (has_comb) {
            for (int isrc = 0; isrc < hc; ++isrc) {
                sum += r[isrc] * comb[idst*sc0 + isrc*sc1 + it*sc2];
            }
        } else {
            sum += r[idst];
        }
        dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
        if constexpr (with_pre) {
            pre_sum += sum * pre_w[idst*sw0 + it*sw1];
        }
    }
    if constexpr (with_pre) {
        pre_out[i0*so0 + it*so1] = pre_sum;
    }
}

// hc_post (not gated) and, when pre is given, the hc_pre of its result (not gated) in one kernel
void ggml_cuda_op_dsv4_hc_post_pre(ggml_backend_cuda_context & ctx, ggml_tensor * post_node, ggml_tensor * pre_node) {
    const ggml_tensor * x        = post_node->src[0];
    const ggml_tensor * residual = post_node->src[1];
    const ggml_tensor * post     = post_node->src[2];
    const ggml_tensor * comb     = post_node->src[3];
    const ggml_tensor * pre_w    = pre_node ? pre_node->src[1] : nullptr;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int     hc       = (int) residual->ne[1];
    GGML_ASSERT(hc <= DSV4_HC_MAX);

    const auto s = [](const ggml_tensor * t, int d) { return t ? (int64_t) (t->nb[d] / sizeof(float)) : 0; };
    // one token's post, comb and pre weights are used for every token
    const int64_t sp1 = post->ne[1] == 1 ? 0 : s(post, 1);
    const int64_t sc2 = comb && comb->ne[2] > 1 ? s(comb, 2) : 0;
    const int64_t sw1 = pre_w && pre_w->ne[1] > 1 ? s(pre_w, 1) : 0;

    const int block_size = 256;
    const dim3 grid((n_embd*n_tokens + block_size - 1) / block_size, 1, 1);
    cudaStream_t stream = ctx.stream();

#define DSV4_HC_POST_ROWS(HAS_COMB, WITH_PRE) \
    dsv4_hc_post_rows_f32<HAS_COMB, WITH_PRE><<<grid, block_size, 0, stream>>>( \
        (const float *) x->data, (const float *) residual->data, (const float *) post->data, \
        comb ? (const float *) comb->data : nullptr, (float *) post_node->data, \
        pre_w ? (const float *) pre_w->data : nullptr, pre_node ? (float *) pre_node->data : nullptr, \
        n_embd, hc, n_tokens, s(x, 0), s(x, 1), s(residual, 0), s(residual, 1), s(residual, 2), \
        s(post, 0), sp1, s(comb, 0), s(comb, 1), sc2, s(post_node, 0), s(post_node, 1), s(post_node, 2), \
        s(pre_w, 0), sw1, s(pre_node, 0), s(pre_node, 1))

    if (comb) {
        if (pre_node) { DSV4_HC_POST_ROWS(true,  true);  } else { DSV4_HC_POST_ROWS(true,  false); }
    } else {
        if (pre_node) { DSV4_HC_POST_ROWS(false, true);  } else { DSV4_HC_POST_ROWS(false, false); }
    }
#undef DSV4_HC_POST_ROWS
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    // weights of one token are used for every token
    const size_t nbw1_t = !gated && weights->ne[1] == 1 ? 0 : nbw1;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);

    cudaStream_t stream = ctx.stream();

    if (gated) {
        dsv4_hc_pre_f32<true><<<grid_dims, block_dims, 0, stream>>>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1_t / sizeof(float), nbw2 / sizeof(float),
                nbd0 / sizeof(float), nbd1 / sizeof(float),
                scale);
    } else {
        dsv4_hc_pre_f32<false><<<grid_dims, block_dims, 0, stream>>>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1_t / sizeof(float), nbw2 / sizeof(float),
                nbd0 / sizeof(float), nbd1 / sizeof(float),
                scale);
    }
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    // not gated: one thread per element and token
    if ((comb != nullptr || ggml_get_op_params_i32(dst, 0) == 0) && residual->ne[1] <= DSV4_HC_MAX) {
        ggml_cuda_op_dsv4_hc_post_pre(ctx, dst, nullptr);
        return;
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    // post and comb of one token are used for every token
    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb && comb->ne[2] > 1 ? comb->nb[2] : 0;
    const size_t nbp1_t = post->ne[1] == 1 ? 0 : nbp1;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);

    cudaStream_t stream = ctx.stream();

    if (comb) {
        dsv4_hc_post_f32<true><<<grid_dims, block_dims, 0, stream>>>(
                (const float *) x->data, (const float *) residual->data,
                (const float *) post->data, (const float *) comb->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float),
                nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
                nbp0 / sizeof(float), nbp1_t / sizeof(float),
                nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
                nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float));
    } else if (ggml_get_op_params_i32(dst, 0) != 0) {
        // ggml_dsv4_hc_post_gated: the post weights come from logits
        dsv4_hc_post_f32<false, true><<<grid_dims, block_dims, 0, stream>>>(
                (const float *) x->data, (const float *) residual->data,
                (const float *) post->data, nullptr, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float),
                nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
                nbp0 / sizeof(float), nbp1_t / sizeof(float),
                nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
                nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
                ggml_get_op_params_f32(dst, 1), ggml_get_op_params_f32(dst, 2));
    } else {
        dsv4_hc_post_f32<false><<<grid_dims, block_dims, 0, stream>>>(
                (const float *) x->data, (const float *) residual->data,
                (const float *) post->data, nullptr, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float),
                nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
                nbp0 / sizeof(float), nbp1_t / sizeof(float),
                nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
                nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float));
    }
}
