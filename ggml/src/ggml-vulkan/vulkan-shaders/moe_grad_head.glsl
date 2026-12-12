// shared by the MUL_MAT_ID gradient shaders (moe_route, mul_mat_id_grad_as, mul_mat_id_grad_b, mul_mat_id_grad_b_sum)

#define MAX_EXPERTS 1024

layout(push_constant) uniform parameter {
    uint D_in; uint D_out; uint n_expert; uint n_used; uint n_used_b; uint n_tokens;
    uint ids_s1;
    uint g_s1; uint g_s2;  // grad_c [D_out, n_used, n_tokens]
    uint b_s1; uint b_s2;  // b [D_in, n_used_b, n_tokens] (grad_as); the result of grad_b, same shape
    uint ids_off; uint a_off; uint g_off; uint b_off; uint d_off; // misalignment of each tensor, in elements
} p;
