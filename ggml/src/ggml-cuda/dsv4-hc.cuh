#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// hc_post (not gated, at most 8 streams) with one thread per element and token; with pre_node (an hc_pre of its
// result, not gated) that weighted sum is written as well
void ggml_cuda_op_dsv4_hc_post_pre(ggml_backend_cuda_context & ctx, ggml_tensor * post_node, ggml_tensor * pre_node);
