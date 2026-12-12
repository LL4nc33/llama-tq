#include "common.cuh"

bool ggml_cuda_ssm_scan_back_supported(const ggml_tensor * op);

void ggml_cuda_op_ssm_scan_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
