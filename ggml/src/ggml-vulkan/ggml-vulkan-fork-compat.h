#pragma once
// Adapts the upstream Vulkan backend (ggml-org/llama.cpp) to this tree's ggml core, so that its sources stay
// identical to upstream apart from the include of this header and a few initializer lines marked "fork:".

#include "ggml.h"
#include "ggml-impl.h"

// upstream ops this tree does not have yet: ids past GGML_OP_COUNT, which no graph here produces
#define GGML_OP_COL2IM_1D         ((enum ggml_op) (GGML_OP_COUNT + 1))
#define GGML_OP_SLEEP             ((enum ggml_op) (GGML_OP_COUNT + 2))
#define GGML_OP_DSV4_HC_COMB      ((enum ggml_op) (GGML_OP_COUNT + 3))

// weight scales are not attached to MUL_MAT / MUL_MAT_ID as sources in this tree
static inline const struct ggml_tensor * ggml_get_src_scale(const struct ggml_tensor * op, int i) {
    (void) op; (void) i;
    return NULL;
}

// RoPE here always truncates the YaRN correction dims (upstream's default)
static inline bool ggml_rope_get_truncate(const struct ggml_tensor * a) {
    (void) a;
    return true;
}

// GATED_DELTA_NET as upstream defines it: gates already activated (no ggml_gated_delta_net_set_raw_gates), the
// state a contiguous input and the result a tensor of its own (not written into the recurrent cache)
static inline bool ggml_vk_fork_gdn_is_upstream(const struct ggml_tensor * op) {
    // a gated delta product (op param 2: delta steps per token) is checked by the caller
    return ggml_get_op_params_i32(op, 1) == 0 && op->src[7] == NULL && ggml_is_contiguous(op->src[5]) && op->view_src == NULL;
}

// the gated delta product shapes with a Vulkan pipeline: a 128 x 64 state (keys x values) with a scalar gate and no
// replay; every other form of the op has one step per token and a square state
static inline bool ggml_vk_fork_gdn_is_product(const struct ggml_tensor * op) {
    return ggml_get_op_params_i32(op, 2) > 1 || op->src[0]->ne[0] != op->src[2]->ne[0];
}
static inline bool ggml_vk_fork_gdn_product_supported(const struct ggml_tensor * op) {
    return op->src[0]->ne[0] == 128 && op->src[2]->ne[0] == 64 && op->src[3]->ne[0] == 1 && op->src[6] == NULL;
}

// TurboQuant KV cache types with a Vulkan implementation (SET_ROWS and flash attention)
static inline bool ggml_vk_fork_is_tq_kv(enum ggml_type t) {
    return t == GGML_TYPE_KTQ1_1 || t == GGML_TYPE_KTQ2_1 || t == GGML_TYPE_KTQ3_1 || t == GGML_TYPE_KTQ4_1 ||
           t == GGML_TYPE_VTQ1_1 || t == GGML_TYPE_VTQ2_1 || t == GGML_TYPE_VTQ3_1 || t == GGML_TYPE_VTQ4_1;
}

#ifdef __cplusplus
static inline void ggml_rope_yarn_corr_dims(int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow,
                                            bool truncate, float dims[2]) {
    GGML_ASSERT(truncate);
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, dims);
}
#endif
