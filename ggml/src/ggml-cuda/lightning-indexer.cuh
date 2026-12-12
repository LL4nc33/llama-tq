#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// the indexer with the keys read from rows of src (a get_rows of src by rows that is not computed)
void ggml_cuda_lightning_indexer_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * src, const ggml_tensor * rows);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
