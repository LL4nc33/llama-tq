// Operations get views as inputs: transposed or permuted tensors whose elements are not adjacent in memory. A kernel that
// assumes adjacent elements reads the wrong values, and when it checks that only with assert() a release build computes
// silently wrong results. The CPU backend is the reference of test-backend-ops, so such a bug there shows nowhere else.
// This test runs every operation below on each backend twice, once on a permuted view and once on a contiguous copy of
// that view, and compares. A backend that does not support the view is skipped for that case.
// Not listed: operations whose constructor requires contiguous rows (SCALE, the unary ops, SOFT_MAX), and operations
// whose CPU kernel stops with an assertion on such a view (SUM_ROWS, CLAMP, SQR, SQRT, LOG, ADD, MUL, NORM, RMS_NORM,
// CUMSUM, REPEAT): both fail loudly instead of computing something else.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

struct strided_case {
    std::string name;
    bool        positive; // inputs in [0.5, 1.5] (sqrt, log)
    int         n_dims;   // 3: the input is a [64, 6, 3] view; 2: a [192, 6] view; both with nb[0] = 6 floats
    std::function<ggml_tensor * (ggml_context *, ggml_tensor *)> build;
};

static const int64_t NE[4] = { 6, 64, 3, 1 }; // permuted (1, 0, 2, 3) into a [64, 6, 3] view with nb[0] = 6 floats

// mode 0: the operation reads the permuted view; mode 1: it reads a contiguous copy of the view.
// Returns false if the backend cannot run the graph.
static bool run_case(ggml_backend_t backend, const strided_case & c, int mode, std::vector<float> & out_data) {
    ggml_init_params params = { /*.mem_size =*/ 64*ggml_tensor_overhead() + ggml_graph_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * x = c.n_dims == 2 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE[0], NE[1]*NE[2]) : ggml_new_tensor(ctx, GGML_TYPE_F32, 4, NE);
    ggml_set_name(x, "x");
    ggml_set_input(x);
    ggml_tensor * v = ggml_permute(ctx, x, 1, 0, 2, 3);
    if (mode == 1) {
        v = ggml_cont(ctx, v);
    }
    ggml_tensor * out = c.build(ctx, v);
    if (out->type != GGML_TYPE_F32) {
        out = ggml_cast(ctx, out, GGML_TYPE_F32);
    }
    ggml_set_output(out);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);

    bool ok = true;
    for (int i = 0; i < ggml_graph_n_nodes(graph) && ok; i++) {
        ok = ggml_backend_supports_op(backend, ggml_graph_node(graph, i));
    }
    ggml_gallocr_t galloc = nullptr;
    if (ok) {
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ok = ggml_gallocr_alloc_graph(galloc, graph);
    }
    if (ok) {
        std::mt19937 rng(4321);
        std::uniform_real_distribution<float> dist(c.positive ? 0.5f : -1.0f, c.positive ? 1.5f : 1.0f);
        std::vector<float> data(ggml_nelements(x));
        for (float & f : data) {
            f = dist(rng);
        }
        ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
        ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        out_data.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, out_data.data(), 0, ggml_nbytes(out));
    }
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    const char * only = argc > 1 ? argv[1] : nullptr; // run only the cases whose name starts with this

    const std::vector<strided_case> cases = {
        { "SUM",        false, 3, [](ggml_context * ctx, ggml_tensor * v) { return ggml_sum(ctx, v); } },
        { "MEAN",       false, 3, [](ggml_context * ctx, ggml_tensor * v) { return ggml_mean(ctx, v); } },
        { "ARGMAX",     false, 2, [](ggml_context * ctx, ggml_tensor * v) { return ggml_argmax(ctx, v); } },
        { "LEAKY_RELU", false, 3, [](ggml_context * ctx, ggml_tensor * v) { return ggml_leaky_relu(ctx, v, 0.1f, false); } },
        { "PAD",        false, 3, [](ggml_context * ctx, ggml_tensor * v) { return ggml_pad(ctx, v, 2, 1, 0, 0); } },
        { "GET_ROWS",   false, 2, [](ggml_context * ctx, ggml_tensor * v) {
            ggml_tensor * idx = ggml_arange(ctx, 0.0f, (float) v->ne[1], 2.0f);
            return ggml_get_rows(ctx, v, ggml_cast(ctx, idx, GGML_TYPE_I32)); } },
        { "ARGSORT",    false, 3, [](ggml_context * ctx, ggml_tensor * v) { return ggml_argsort(ctx, v, GGML_SORT_ORDER_DESC); } },
        { "CONCAT",     false, 3, [](ggml_context * ctx, ggml_tensor * v) { return ggml_concat(ctx, v, v, 1); } },
    };

    int n_fail = 0, n_pass = 0, n_skip = 0;
    for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            continue;
        }
        printf("%s\n", ggml_backend_dev_name(dev));
        for (const strided_case & c : cases) {
            if (only && c.name.compare(0, strlen(only), only) != 0) {
                continue;
            }
            std::vector<float> ref, got;
            if (!run_case(backend, c, 1, ref) || !run_case(backend, c, 0, got)) {
                printf("  %-13s not supported on a view, skipped\n", c.name.c_str());
                n_skip++;
                continue;
            }
            double max_err = 0.0;
            for (size_t i = 0; i < ref.size(); i++) {
                const double err = std::fabs((double) got[i] - (double) ref[i]) / std::max(1.0, std::fabs((double) ref[i]));
                max_err = std::isnan(err) ? INFINITY : std::max(max_err, err);
            }
            const bool pass = max_err <= 1e-5;
            printf("  %-13s max error %.2e %s\n", c.name.c_str(), max_err, pass ? "OK" : "FAIL");
            pass ? n_pass++ : n_fail++;
        }
        ggml_backend_free(backend);
    }
    printf("%d passed, %d failed, %d skipped\n", n_pass, n_fail, n_skip);
    return n_fail == 0 ? 0 : 1;
}
