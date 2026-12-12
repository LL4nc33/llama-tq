// The graph allocator lets the result of some operations (ggml_op_can_inplace) take over the memory of one of their
// inputs. A kernel that writes part of its result before it has read all of that input then computes something else.
// This test runs every such operation twice on each backend: once with the result in its own memory, and once for every
// input that the result can take over, with the graph allocator placing the result there. Both must agree.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

struct alias_case {
    std::string name;
    int         n_src;
    bool        positive; // inputs in [0.5, 1.5] (sqrt, log, div)
    std::function<ggml_tensor * (ggml_context *, const std::vector<ggml_tensor *> &)> build;
};

static const int64_t NE[4] = { 64, 6, 3, 1 };

// runs the case; alias < 0: no input may be taken over; otherwise only input `alias` may be.
// Returns false if the allocator did not place the result as asked (then the case is skipped).
static bool run_case(ggml_backend_t backend, const alias_case & c, int alias, std::vector<float> & out_data) {
    ggml_init_params params = { /*.mem_size =*/ 64*ggml_tensor_overhead() + ggml_graph_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(params);

    std::vector<ggml_tensor *> srcs;
    for (int i = 0; i < c.n_src; i++) {
        ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, NE);
        ggml_set_name(t, ("src" + std::to_string(i)).c_str());
        srcs.push_back(t);
    }
    ggml_tensor * out = c.build(ctx, srcs);
    ggml_set_name(out, "out");
    ggml_set_output(out);
    // an output is never taken over: mark every input except the one that may be
    for (int i = 0; i < c.n_src; i++) {
        if (i != alias) {
            ggml_set_output(srcs[i]);
        }
    }

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    bool ok = ggml_gallocr_alloc_graph(galloc, graph);
    if (ok && alias >= 0) {
        ok = out->data == srcs[alias]->data;
    }
    if (ok) {
        std::mt19937 rng(1234);
        for (int i = 0; i < c.n_src; i++) {
            std::uniform_real_distribution<float> dist(c.positive ? 0.5f : -1.0f, c.positive ? 1.5f : 1.0f);
            std::vector<float> data(ggml_nelements(srcs[i]));
            for (float & v : data) {
                v = dist(rng);
            }
            ggml_backend_tensor_set(srcs[i], data.data(), 0, ggml_nbytes(srcs[i]));
        }
        ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        out_data.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, out_data.data(), 0, ggml_nbytes(out));
    }

    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_load_all();

    const std::vector<alias_case> cases = {
        { "ADD",           2, false, [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_add(ctx, s[0], s[1]); } },
        { "SUB",           2, false, [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_sub(ctx, s[0], s[1]); } },
        { "MUL",           2, false, [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_mul(ctx, s[0], s[1]); } },
        { "DIV",           2, true,  [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_div(ctx, s[0], s[1]); } },
        { "SCALE",         1, false, [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_scale(ctx, s[0], 1.5f); } },
        { "SQR",           1, false, [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_sqr(ctx, s[0]); } },
        { "SQRT",          1, true,  [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_sqrt(ctx, s[0]); } },
        { "LOG",           1, true,  [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_log(ctx, s[0]); } },
        { "UNARY(silu)",   1, false, [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_silu(ctx, s[0]); } },
        { "UNARY(gelu)",   1, false, [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_gelu(ctx, s[0]); } },
        { "RMS_NORM",      1, false, [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_rms_norm(ctx, s[0], 1e-6f); } },
        { "SOFT_MAX",      1, false, [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_soft_max(ctx, s[0]); } },
        { "SILU_BACK",     2, false, [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_silu_back(ctx, s[0], s[1]); } },
        { "RMS_NORM_BACK", 2, false, [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_rms_norm_back(ctx, s[0], s[1], 1e-6f); } },
        { "SOFT_MAX_BACK", 2, false, [](ggml_context * ctx, const std::vector<ggml_tensor *> & s) { return ggml_soft_max_ext_back(ctx, s[0], s[1], 0.7f, 0.0f); } },
    };

    int n_fail = 0, n_pass = 0, n_skip = 0;
    for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            continue;
        }
        printf("%s\n", ggml_backend_dev_name(dev));
        for (const alias_case & c : cases) {
            std::vector<float> ref;
            if (!run_case(backend, c, -1, ref)) {
                printf("  %-14s not supported\n", c.name.c_str());
                n_skip++;
                continue;
            }
            for (int alias = 0; alias < c.n_src; alias++) {
                std::vector<float> got;
                if (!run_case(backend, c, alias, got)) {
                    printf("  %-14s result over input %d: not placed there, skipped\n", c.name.c_str(), alias);
                    n_skip++;
                    continue;
                }
                double max_err = 0.0;
                for (size_t i = 0; i < ref.size(); i++) {
                    const double err = std::fabs((double) got[i] - (double) ref[i]) / std::max(1.0, std::fabs((double) ref[i]));
                    max_err = std::isnan(err) ? INFINITY : std::max(max_err, err);
                }
                const bool pass = max_err <= 1e-5;
                printf("  %-14s result over input %d: max error %.2e %s\n", c.name.c_str(), alias, max_err, pass ? "OK" : "FAIL");
                pass ? n_pass++ : n_fail++;
            }
        }
        ggml_backend_free(backend);
    }
    printf("%d passed, %d failed, %d skipped\n", n_pass, n_fail, n_skip);
    return n_fail == 0 ? 0 : 1;
}
