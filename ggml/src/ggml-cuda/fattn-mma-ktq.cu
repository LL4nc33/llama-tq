// MMA-KTQ entry point: TurboQuant K/V are dequantized to f16 scratch buffers and the f16 MMA kernel runs
// unchanged (split-dequant).

#include "fattn-mma-ktq.cuh"
#include "convert.cuh"
#include "fattn-common.cuh"
#include "ggml-cuda/common.cuh"

#ifdef GGML_CUDA_USE_CUB
#   include <cub/cub.cuh>
#endif // GGML_CUDA_USE_CUB

// Dequantizes a TurboQuant K or V view into a contiguous f16 scratch buffer and points the tensor at
// it; restore() puts the original view back.
struct ggml_cuda_tq_f16_view {
    ggml_tensor * t = nullptr;
    ggml_type     type;
    void *        data;
    size_t        nb[GGML_MAX_DIMS];

    void dequantize(ggml_backend_cuda_context & ctx, ggml_tensor * tensor, ggml_cuda_pool_alloc<half> & scratch) {
        if (tensor->type == GGML_TYPE_F16) {
            return;
        }
        to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(tensor->type);
        GGML_ASSERT(to_fp16 != nullptr);

        // the dequantize_block_*_nc kernels take strides in block units, not bytes
        const size_t ts = ggml_type_size(tensor->type);
        GGML_ASSERT(tensor->nb[0] == ts);
        const int64_t ne0 = tensor->ne[0], ne1 = tensor->ne[1], ne2 = tensor->ne[2], ne3 = tensor->ne[3];
        scratch.alloc(ne0*ne1*ne2*ne3);
        to_fp16(tensor->data, scratch.get(), ne0, ne1, ne2, ne3, tensor->nb[1]/ts, tensor->nb[2]/ts, tensor->nb[3]/ts, ctx.stream());

        t    = tensor;
        type = tensor->type;
        data = tensor->data;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            nb[i] = tensor->nb[i];
        }
        tensor->type  = GGML_TYPE_F16;
        tensor->data  = scratch.get();
        tensor->nb[0] = sizeof(half);
        tensor->nb[1] = tensor->nb[0]*ne0;
        tensor->nb[2] = tensor->nb[1]*ne1;
        tensor->nb[3] = tensor->nb[2]*ne2;
    }

    void restore() {
        if (t == nullptr) {
            return;
        }
        t->type = type;
        t->data = data;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            t->nb[i] = nb[i];
        }
    }
};

#ifdef GGML_CUDA_USE_CUB
// Sparse attention (the mask lets each query see at most n_kv_max cells) over a long cache: the queries of one call
// see only a small part of it together, so only those rows are expanded to f16, not the whole cache. The visible
// columns are gathered into a compact K, V and mask, and the f16 kernel runs on those; padding columns stay masked.

// 1 for a column any of the n_q mask rows leaves finite
static __global__ void fattn_ktq_visible_cols(const half * mask, int32_t * flags, const int n_kv, const int n_q, const int64_t s31) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_kv) {
        return;
    }
    int visible = 0;
    for (int q = 0; q < n_q && !visible; ++q) {
        visible = isfinite(__half2float(mask[q*s31 + i]));
    }
    flags[i] = visible;
}

// cols[pos[i]] = i for the visible columns
static __global__ void fattn_ktq_compact_cols(const int32_t * flags, const int32_t * pos, int32_t * cols, const int n_kv) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n_kv && flags[i]) {
        cols[pos[i]] = i;
    }
}

// the padding entries repeat the first visible column: any valid row, the mask hides it
static __global__ void fattn_ktq_pad_cols(int32_t * cols, const int n_union, const int n_pad) {
    const int i = n_union + blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n_pad) {
        cols[i] = cols[0];
    }
}

// row (cell cols[u], head h) of a K or V view into row u of head h of a contiguous [D, n_pad, n_head] copy
static __global__ void fattn_ktq_gather_rows(const char * src, char * dst, const int32_t * cols, const int64_t nb1, const int64_t nb2,
        const int64_t row_bytes, const int n_pad) {
    const int u = blockIdx.x;
    const int h = blockIdx.y;
    const char * s = src + int64_t(cols[u])*nb1 + int64_t(h)*nb2;
    char       * d = dst + (int64_t(h)*n_pad + u)*row_bytes;
    for (int64_t b = threadIdx.x; b < row_bytes; b += blockDim.x) {
        d[b] = s[b];
    }
}

// mask columns cols[u] into a compact mask [n_pad, n_q]; the padding columns are -inf
static __global__ void fattn_ktq_gather_mask(const half * mask, half * dst, const int32_t * cols, const int n_union, const int n_pad, const int64_t s31) {
    const int u = blockIdx.x*blockDim.x + threadIdx.x;
    const int q = blockIdx.y;
    if (u >= n_pad) {
        return;
    }
    dst[int64_t(q)*n_pad + u] = u < n_union ? mask[q*s31 + cols[u]] : __float2half(-INFINITY);
}

// returns false (and does nothing) when the compact path does not apply or would not pay off
static bool ggml_cuda_flash_attn_ext_mma_ktq_compact(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    ggml_tensor       * K    = dst->src[1];
    ggml_tensor       * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    // GGML_CUDA_KTQ_COMPACT_MIN: the cache length from which the compact path is tried (0 turns it off)
    static const int64_t n_kv_min = [] {
        const char * env = getenv("GGML_CUDA_KTQ_COMPACT_MIN");
        return env ? std::max<int64_t>(0, atoll(env)) : 8192;
    }();
    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_min == 0 || mask == nullptr || dst->src[4] != nullptr || n_kv_max <= 0 || Q->ne[1] < 2 || K->ne[1] < n_kv_min ||
            mask->type != GGML_TYPE_F16 || mask->ne[0] != K->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            K->ne[3] != 1 || V->ne[3] != 1 || V->ne[1] != K->ne[1]) {
        return false;
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone) {
        return false; // the union size is read back on the host
    }

    cudaStream_t stream = ctx.stream();
    const int n_kv = K->ne[1];
    const int n_q  = Q->ne[1];
    const int64_t s31 = mask->nb[1]/sizeof(half);

    ggml_cuda_pool_alloc<int32_t> flags(ctx.pool(), n_kv);
    ggml_cuda_pool_alloc<int32_t> pos(ctx.pool(), n_kv);
    fattn_ktq_visible_cols<<<(n_kv + 255)/256, 256, 0, stream>>>((const half *) mask->data, flags.get(), n_kv, n_q, s31);

    size_t tmp_size = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, tmp_size, flags.get(), pos.get(), n_kv, stream);
    ggml_cuda_pool_alloc<uint8_t> tmp(ctx.pool(), tmp_size);
    cub::DeviceScan::ExclusiveSum((void *) tmp.get(), tmp_size, flags.get(), pos.get(), n_kv, stream);

    int32_t last[2];
    CUDA_CHECK(cudaMemcpyAsync(&last[0], pos.get()   + n_kv - 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&last[1], flags.get() + n_kv - 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int n_union = last[0] + last[1]; // the exclusive sum misses the last column

    // only worth it while the visible part is clearly smaller than the cache
    if (n_union == 0 || n_union > n_kv/2) {
        return false;
    }
    const int n_pad = GGML_PAD(n_union, FATTN_KQ_STRIDE);

    ggml_cuda_pool_alloc<int32_t> cols(ctx.pool(), n_pad);
    fattn_ktq_compact_cols<<<(n_kv + 255)/256, 256, 0, stream>>>(flags.get(), pos.get(), cols.get(), n_kv);
    if (n_pad > n_union) {
        fattn_ktq_pad_cols<<<(n_pad - n_union + 255)/256, 256, 0, stream>>>(cols.get(), n_union, n_pad);
    }

    // compact copies of K and V in their own types, [D, n_pad, n_head] contiguous, then the usual expansion to f16
    const int64_t k_row = ggml_row_size(K->type, K->ne[0]);
    const int64_t v_row = ggml_row_size(V->type, V->ne[0]);
    ggml_cuda_pool_alloc<char> kq(ctx.pool(), size_t(n_pad)*K->ne[2]*k_row);
    ggml_cuda_pool_alloc<char> vq(ctx.pool(), size_t(n_pad)*V->ne[2]*v_row);
    fattn_ktq_gather_rows<<<dim3(n_pad, K->ne[2]), 128, 0, stream>>>((const char *) K->data, kq.get(), cols.get(), K->nb[1], K->nb[2], k_row, n_pad);
    fattn_ktq_gather_rows<<<dim3(n_pad, V->ne[2]), 128, 0, stream>>>((const char *) V->data, vq.get(), cols.get(), V->nb[1], V->nb[2], v_row, n_pad);

    ggml_cuda_pool_alloc<half> mask_c(ctx.pool(), size_t(n_pad)*mask->ne[1]);
    fattn_ktq_gather_mask<<<dim3((n_pad + 255)/256, mask->ne[1]), 256, 0, stream>>>((const half *) mask->data, mask_c.get(), cols.get(), n_union, n_pad, s31);

    ggml_tensor K_c = *K;
    ggml_tensor V_c = *V;
    ggml_tensor M_c = *mask;
    K_c.data = kq.get(); K_c.ne[1] = n_pad; K_c.nb[1] = k_row; K_c.nb[2] = k_row*n_pad; K_c.nb[3] = K_c.nb[2]*K->ne[2];
    V_c.data = vq.get(); V_c.ne[1] = n_pad; V_c.nb[1] = v_row; V_c.nb[2] = v_row*n_pad; V_c.nb[3] = V_c.nb[2]*V->ne[2];
    M_c.data = mask_c.get(); M_c.ne[0] = n_pad;
    M_c.nb[1] = M_c.nb[0]*n_pad; M_c.nb[2] = M_c.nb[1]*M_c.ne[1]; M_c.nb[3] = M_c.nb[2];

    ggml_tensor dst_c = *dst;
    dst_c.src[1] = &K_c;
    dst_c.src[2] = &V_c;
    dst_c.src[3] = &M_c;

    ggml_cuda_pool_alloc<half> k_scratch(ctx.pool());
    ggml_cuda_pool_alloc<half> v_scratch(ctx.pool());
    ggml_cuda_tq_f16_view k_view, v_view;
    k_view.dequantize(ctx, &K_c, k_scratch);
    v_view.dequantize(ctx, &V_c, v_scratch);

    ggml_cuda_flash_attn_ext_mma_f16(ctx, &dst_c);
    return true;
}
#endif // GGML_CUDA_USE_CUB

// Split-dequant path for batches: TurboQuant K (KTQ) and/or V (VTQ) are expanded to f16 and the
// tensor-core MMA kernel runs on the copies.
static void ggml_cuda_flash_attn_ext_mma_ktq_split(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * K = dst->src[1];
    ggml_tensor * V = dst->src[2];

#ifdef GGML_CUDA_USE_CUB
    if (ggml_cuda_flash_attn_ext_mma_ktq_compact(ctx, dst)) {
        return;
    }
#endif // GGML_CUDA_USE_CUB

    ggml_cuda_pool_alloc<half> k_scratch(ctx.pool());
    ggml_cuda_pool_alloc<half> v_scratch(ctx.pool());
    ggml_cuda_tq_f16_view k_view, v_view;
    k_view.dequantize(ctx, K, k_scratch);
    v_view.dequantize(ctx, V, v_scratch);

    ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);

    v_view.restore();
    k_view.restore();
}

void ggml_cuda_flash_attn_ext_mma_ktq(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_flash_attn_ext_mma_ktq_split(ctx, dst);
}
