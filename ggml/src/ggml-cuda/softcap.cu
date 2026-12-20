#include "softcap.cuh"
#include "unary.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = tanhf(scale * x[i]) * softcap;
}

// softcap followed by relu and a square (a relu-squared activation clamped by a tanh softcap): the same operations in
// the same order as the softcap and relu_sqr kernels, in one pass
static __global__ void softcap_relu_sqr_f32(const float * x, float * dst, const float scale, const float softcap, const int64_t k) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const float r = fmaxf(tanhf(scale * x[i]) * softcap, 0.0f);
    dst[i] = r * r;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    softcap_f32<<<num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream>>>(x, dst, scale, softcap, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

static __global__ void scale_silu_f32(const float * x, float * dst, const float scale, const float bias, const int64_t k) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = ggml_cuda_op_silu_single(scale * x[i] + bias);
}

void ggml_cuda_op_scale_silu(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_node) {
    const ggml_tensor * src0 = scale_node->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));

    float scale;
    float bias;
    memcpy(&scale, (float *) scale_node->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) scale_node->op_params + 1, sizeof(float));

    const int64_t k = ggml_nelements(src0);
    const int64_t num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    scale_silu_f32<<<num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, ctx.stream()>>>(
            (const float *) src0->data, (float *) dst->data, scale, bias, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE + GGML_UNARY_OP_RELU + GGML_OP_SQR
void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_node, ggml_tensor * softcap_node) {
    const ggml_tensor * src0 = scale_node->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));

    const float scale   = ggml_get_op_params_f32(scale_node,   0);
    const float softcap = ggml_get_op_params_f32(softcap_node, 0);

    const int64_t k = ggml_nelements(src0);
    const int64_t num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    softcap_relu_sqr_f32<<<num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, ctx.stream()>>>(
            (const float *) src0->data, (float *) dst->data, scale, softcap, k);
}
