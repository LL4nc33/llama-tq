#include "ssm-scan-back.cuh"

// Backward pass of SSM_SCAN (GGML_OP_SSM_SCAN_BACK), the math of ggml_compute_forward_ssm_scan_back: per row (element
// p of head h) and state element n, with D_t = softplus(dt_t[h]) and a_t = exp(D_t*A[h, n]), walking the tokens in
// reverse with g = dL/ds_t, which starts as the gradient of the final state:
//   g += dy_t*C_t;  dC_t += dy_t*s_t;  dB_t += g*x_t*D_t;  dx_t = D_t*sum_n g*B_t
//   dD_t += x_t*sum_n g*B_t + sum_n A*g*a_t*s_{t-1};  dA += D_t*g*a_t*s_{t-1};  g = a_t*g
// with ddt_t = dD_t*softplus'(dt_t); the gradient of the initial state is the last g.
//
// A warp holds one row, state element n in lane n % 32, register n / 32, so the sums over n are warp sums. A row
// recomputes its history: a forward pass stores the state at the start of every segment of seg tokens, then per
// segment, in reverse, the state after each token, both in scratch. The rows of a block step through the tokens
// together: dB and dC (shared by the heads of a group) and ddt (by the rows of a head) are summed over the block in
// shared memory and added to the zeroed outputs atomically, dA at the end.

static __device__ __forceinline__ float ssm_back_softplus(float v) {
    return v > 20.0f ? v : logf(1.0f + expf(v));
}

static __device__ __forceinline__ float ssm_back_softplus_grad(float v) {
    return v > 20.0f ? 1.0f : 1.0f / (1.0f + expf(-v));
}

template <int R, int W>
__global__ void __launch_bounds__(WARP_SIZE * W) ssm_scan_back_f32(
        const float * __restrict__ src_s, const char * __restrict__ src_x, const float * __restrict__ dt,
        const float * __restrict__ A, const char * __restrict__ src_B, const char * __restrict__ src_C,
        const int32_t * __restrict__ ids, const float * __restrict__ grad, float * __restrict__ dst,
        float * __restrict__ ckpt, float * __restrict__ segst,
        const int nc, const int nr, const int nh, const int ng, const int nt, const int ns, const int seg, const int n_seg,
        const bool scalar_A,
        const int64_t s_nb2, const int64_t s_nb3,
        const int64_t x_nb2, const int64_t x_nb3,
        const int64_t b_nb1, const int64_t b_nb2, const int64_t b_nb3,
        const int64_t c_nb1, const int64_t c_nb2, const int64_t c_nb3,
        const int64_t n_x, const int64_t n_dt, const int64_t n_A, const int64_t n_B) {
    const int h    = blockIdx.x;
    const int i3   = blockIdx.y;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int p    = blockIdx.z * W + warp;
    const bool row_ok = p < nr;
    const int pp   = row_ok ? p : 0; // rows past the end read row 0 and add nothing
    const int ii   = pp + h * nr;
    const int hpg  = nh / ng;
    const int gh   = h / hpg;

    float * out_dx  = dst;
    float * out_ddt = out_dx  + n_x;
    float * out_dA  = out_ddt + n_dt;
    float * out_dB  = out_dA  + n_A;
    float * out_dC  = out_dB  + n_B;
    float * out_ds  = out_dC  + n_B;

    const float * grad_y = grad;
    const float * grad_s = grad + n_x;

    __shared__ float sh_dB[W][R * WARP_SIZE];
    __shared__ float sh_dC[W][R * WARP_SIZE];
    __shared__ float sh_ddt[W];

    const int64_t row = ((int64_t) i3 * nh + h) * nr + pp;
    float * my_ckpt  = ckpt  + row * n_seg * nc;
    float * my_segst = segst + row * seg   * nc;

    float An[R];
    bool  n_ok[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        const int n = r * WARP_SIZE + lane;
        n_ok[r] = n < nc;
        An[r]   = scalar_A ? A[h] : (n_ok[r] ? A[h * nc + n] : 0.0f);
    }

    const float * s0 = (const float *) ((const char *) src_s + ids[i3] * s_nb3 + h * s_nb2) + pp * nc;

    // one forward step of the row: m := a*m + B*x*D
    auto load_x = [&](int t) { return ((const float *) (src_x + t * x_nb2 + i3 * x_nb3))[ii]; };
    auto ptr_B  = [&](int t) { return (const float *) (src_B + gh * b_nb1 + t * b_nb2 + i3 * b_nb3); };
    auto ptr_C  = [&](int t) { return (const float *) (src_C + gh * c_nb1 + t * c_nb2 + i3 * c_nb3); };

    float m[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        m[r] = n_ok[r] ? s0[r * WARP_SIZE + lane] : 0.0f;
    }
    for (int t = 0; t < nt; t++) {
        if (t % seg == 0) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                if (n_ok[r]) {
                    my_ckpt[(t / seg) * nc + r * WARP_SIZE + lane] = m[r];
                }
            }
        }
        const float D    = ssm_back_softplus(dt[((int64_t) i3 * nt + t) * nh + h]);
        const float x_dt = load_x(t) * D;
        const float * B  = ptr_B(t);
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (n_ok[r]) {
                m[r] = m[r] * expf(D * An[r]) + B[r * WARP_SIZE + lane] * x_dt;
            }
        }
    }

    float g[R], dA_acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        g[r]      = n_ok[r] ? grad_s[(((int64_t) i3 * nh * nr) + ii) * nc + r * WARP_SIZE + lane] : 0.0f;
        dA_acc[r] = 0.0f;
    }

    for (int is = n_seg - 1; is >= 0; is--) {
        const int t0 = is * seg;
        const int t1 = min(t0 + seg, nt);

        // the states after the tokens of the segment
#pragma unroll
        for (int r = 0; r < R; r++) {
            m[r] = n_ok[r] ? my_ckpt[is * nc + r * WARP_SIZE + lane] : 0.0f;
        }
        for (int t = t0; t < t1; t++) {
            const float D    = ssm_back_softplus(dt[((int64_t) i3 * nt + t) * nh + h]);
            const float x_dt = load_x(t) * D;
            const float * B  = ptr_B(t);
#pragma unroll
            for (int r = 0; r < R; r++) {
                if (n_ok[r]) {
                    m[r] = m[r] * expf(D * An[r]) + B[r * WARP_SIZE + lane] * x_dt;
                    my_segst[(t - t0) * nc + r * WARP_SIZE + lane] = m[r];
                }
            }
        }

        for (int t = t1 - 1; t >= t0; t--) {
            const float   dt_v = dt[((int64_t) i3 * nt + t) * nh + h];
            const float   D    = ssm_back_softplus(dt_v);
            const float   x    = load_x(t);
            const float * B    = ptr_B(t);
            const float * C    = ptr_C(t);
            const int64_t iy   = ii + ((int64_t) t + (int64_t) i3 * nt) * nh * nr;
            const float   dy   = grad_y[iy];

            float gB = 0.0f, gAs = 0.0f;
#pragma unroll
            for (int r = 0; r < R; r++) {
                const int n = r * WARP_SIZE + lane;
                float dBn = 0.0f, dCn = 0.0f;
                if (n_ok[r]) {
                    const float a     = expf(D * An[r]);
                    const float s     = my_segst[(t - t0) * nc + n];
                    const float s_prv = t > t0 ? my_segst[(t - t0 - 1) * nc + n] : my_ckpt[is * nc + n];
                    const float gn    = g[r] + dy * C[n];
                    const float gas   = gn * a * s_prv;
                    dCn        = dy * s;
                    dBn        = gn * x * D;
                    gB        += gn * B[n];
                    gAs       += An[r] * gas;
                    dA_acc[r] += D * gas;
                    g[r]       = a * gn;
                }
                sh_dB[warp][n] = row_ok ? dBn : 0.0f;
                sh_dC[warp][n] = row_ok ? dCn : 0.0f;
            }
            gB  = warp_reduce_sum(gB);
            gAs = warp_reduce_sum(gAs);
            if (lane == 0) {
                if (row_ok) {
                    out_dx[iy] = D * gB;
                }
                sh_ddt[warp] = row_ok ? (x * gB + gAs) * ssm_back_softplus_grad(dt_v) : 0.0f;
            }
            __syncthreads();

            // the sums of the block's rows
            const int tid = warp * WARP_SIZE + lane;
            const int64_t ib = (((int64_t) i3 * nt + t) * ng + gh) * nc;
            for (int n = tid; n < nc; n += W * WARP_SIZE) {
                float sb = 0.0f, sc = 0.0f;
#pragma unroll
                for (int w = 0; w < W; w++) {
                    sb += sh_dB[w][n];
                    sc += sh_dC[w][n];
                }
                atomicAdd(&out_dB[ib + n], sb);
                atomicAdd(&out_dC[ib + n], sc);
            }
            if (tid == 0) {
                float sd = 0.0f;
#pragma unroll
                for (int w = 0; w < W; w++) {
                    sd += sh_ddt[w];
                }
                atomicAdd(&out_ddt[((int64_t) i3 * nt + t) * nh + h], sd);
            }
            __syncthreads();
        }
    }

    if (row_ok) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (n_ok[r]) {
                out_ds[(((int64_t) i3 * nh * nr) + ii) * nc + r * WARP_SIZE + lane] = g[r];
            }
        }
        if (scalar_A) {
            float s = 0.0f;
#pragma unroll
            for (int r = 0; r < R; r++) {
                s += dA_acc[r];
            }
            s = warp_reduce_sum(s);
            if (lane == 0) {
                atomicAdd(&out_dA[h], s);
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; r++) {
                if (n_ok[r]) {
                    atomicAdd(&out_dA[h * nc + r * WARP_SIZE + lane], dA_acc[r]);
                }
            }
        }
    }
}

bool ggml_cuda_ssm_scan_back_supported(const ggml_tensor * op) {
    for (int i = 0; i < 8; i++) {
        if (op->src[i] == nullptr || op->src[i]->type != (i == 6 ? GGML_TYPE_I32 : GGML_TYPE_F32)) {
            return false;
        }
    }
    const ggml_tensor * s = op->src[0];
    const ggml_tensor * x = op->src[1];
    const int64_t nc = s->ne[0];
    return (nc == 16 || nc == 32 || nc == 64 || nc == 128 || nc == 256) &&
           ggml_is_contiguous(s) && ggml_is_contiguous(op->src[2]) && ggml_is_contiguous(op->src[3]) &&
           x->nb[0] == sizeof(float) && x->nb[1] == x->ne[0] * sizeof(float) &&
           op->src[4]->nb[0] == sizeof(float) && op->src[5]->nb[0] == sizeof(float) &&
           x->ne[1] % op->src[4]->ne[1] == 0 && ggml_is_contiguous(op->src[7]);
}

template <int R, int W>
static void launch_ssm_scan_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * ckpt, float * segst,
        int nc, int nr, int nh, int ng, int nt, int ns, int seg, int n_seg, bool scalar_A) {
    const ggml_tensor * s = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const ggml_tensor * B = dst->src[4];
    const ggml_tensor * C = dst->src[5];
    const dim3 grid(nh, ns, (nr + W - 1) / W);
    const dim3 block(WARP_SIZE, W, 1);
    ssm_scan_back_f32<R, W><<<grid, block, 0, ctx.stream()>>>(
        (const float *) s->data, (const char *) x->data, (const float *) dst->src[2]->data,
        (const float *) dst->src[3]->data, (const char *) B->data, (const char *) C->data,
        (const int32_t *) dst->src[6]->data, (const float *) dst->src[7]->data, (float *) dst->data, ckpt, segst,
        nc, nr, nh, ng, nt, ns, seg, n_seg, scalar_A,
        s->nb[2], s->nb[3], x->nb[2], x->nb[3], B->nb[1], B->nb[2], B->nb[3], C->nb[1], C->nb[2], C->nb[3],
        ggml_nelements(x), ggml_nelements(dst->src[2]), ggml_nelements(dst->src[3]), ggml_nelements(B));
}

template <int R>
static void launch_ssm_scan_back_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * ckpt, float * segst,
        int nc, int nr, int nh, int ng, int nt, int ns, int seg, int n_seg, bool scalar_A) {
    if (nr == 1) {
        launch_ssm_scan_back<R, 1>(ctx, dst, ckpt, segst, nc, nr, nh, ng, nt, ns, seg, n_seg, scalar_A);
    } else if (nr <= 4) {
        launch_ssm_scan_back<R, 4>(ctx, dst, ckpt, segst, nc, nr, nh, ng, nt, ns, seg, n_seg, scalar_A);
    } else {
        launch_ssm_scan_back<R, 8>(ctx, dst, ckpt, segst, nc, nr, nh, ng, nt, ns, seg, n_seg, scalar_A);
    }
}

void ggml_cuda_op_ssm_scan_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * s = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    GGML_ASSERT(ggml_cuda_ssm_scan_back_supported(dst));

    const int nc = s->ne[0];         // d_state
    const int nr = x->ne[0];         // head_dim
    const int nh = x->ne[1];         // n_head
    const int nt = x->ne[2];         // tokens per sequence
    const int ns = x->ne[3];         // sequences
    const int ng = dst->src[4]->ne[1];
    const bool scalar_A = dst->src[3]->ne[0] == 1;

    // checkpoints every seg tokens: about 2*sqrt(nt) states per row in scratch instead of nt
    const int seg   = std::max(1, (int) ceilf(sqrtf((float) nt)));
    const int n_seg = (nt + seg - 1) / seg;

    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), ctx.stream()));

    const int64_t rows = (int64_t) ns * nh * nr;
    ggml_cuda_pool_alloc<float> ckpt(ctx.pool(),  rows * n_seg * nc);
    ggml_cuda_pool_alloc<float> segst(ctx.pool(), rows * seg   * nc);

    switch (nc) {
        case 16:
        case 32:  launch_ssm_scan_back_rows<1>(ctx, dst, ckpt.get(), segst.get(), nc, nr, nh, ng, nt, ns, seg, n_seg, scalar_A); break;
        case 64:  launch_ssm_scan_back_rows<2>(ctx, dst, ckpt.get(), segst.get(), nc, nr, nh, ng, nt, ns, seg, n_seg, scalar_A); break;
        case 128: launch_ssm_scan_back_rows<4>(ctx, dst, ckpt.get(), segst.get(), nc, nr, nh, ng, nt, ns, seg, n_seg, scalar_A); break;
        case 256: launch_ssm_scan_back_rows<8>(ctx, dst, ckpt.get(), segst.get(), nc, nr, nh, ng, nt, ns, seg, n_seg, scalar_A); break;
        default:  GGML_ABORT("unsupported d_state %d", nc);
    }
}
