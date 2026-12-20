#include "common.cuh"

#define CUDA_SOFTCAP_BLOCK_SIZE 256

void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src);

// fused softcap (SCALE, TANH, SCALE) then RELU and SQR: dst = relu(softcap*tanh(scale*x))^2, contiguous F32 only
void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_node, ggml_tensor * softcap_node);

// fused GGML_OP_SCALE + GGML_UNARY_OP_SILU: dst = silu(scale*x + bias), contiguous F32 only
void ggml_cuda_op_scale_silu(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_node);
