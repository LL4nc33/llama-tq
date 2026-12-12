#include "ggml-opt.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cinttypes>
#include <map>
#include <random>
#include <string>
#include <set>
#include <vector>

struct ggml_opt_dataset {
    struct ggml_context   * ctx    = nullptr;
    ggml_backend_buffer_t   buf    = nullptr;
    struct ggml_tensor    * data   = nullptr;
    struct ggml_tensor    * labels = nullptr;

    int64_t ndata       = -1;
    int64_t ndata_shard = -1;
    size_t  nbs_data    = -1;
    size_t  nbs_labels  = -1;

    std::vector<int64_t> permutation;
};

struct ggml_opt_context {
    ggml_backend_sched_t       backend_sched        = nullptr;
    ggml_cgraph              * allocated_graph      = nullptr;
    ggml_cgraph              * allocated_graph_copy = nullptr;
    struct ggml_context      * ctx_static           = nullptr;
    struct ggml_context      * ctx_cpu              = nullptr;
    struct ggml_context      * ctx_compute          = nullptr;
    struct ggml_context      * ctx_copy             = nullptr;
    ggml_backend_buffer_t      buf_static           = nullptr;
    ggml_backend_buffer_t      buf_cpu              = nullptr;
    std::mt19937               rng;
    enum ggml_opt_loss_type    loss_type;
    enum ggml_opt_build_type   build_type;
    enum ggml_opt_build_type   build_type_alloc;

    struct ggml_tensor * inputs  = nullptr;
    struct ggml_tensor * outputs = nullptr;
    struct ggml_tensor * labels  = nullptr;

    struct ggml_tensor * loss     = nullptr;
    struct ggml_tensor * pred     = nullptr;
    struct ggml_tensor * ncorrect = nullptr;
    struct ggml_tensor * nlabeled = nullptr;

    struct ggml_cgraph * gf      = nullptr;
    struct ggml_cgraph * gb_grad = nullptr;
    struct ggml_cgraph * gb_opt  = nullptr;
    bool static_graphs           = false;
    bool eval_ready              = false;
    std::vector<struct ggml_tensor *> grad_accs; // per node of the current forward graph (for ggml_build_backward_expand)

    // per parameter: gradient accumulator and AdamW moments. Keyed by the parameter tensor, as the node indices
    // change whenever a rebuilt (dynamic) graph differs from the previous one.
    struct param_state {
        struct ggml_tensor * acc = nullptr;
        struct ggml_tensor * m   = nullptr;
        struct ggml_tensor * v   = nullptr;
    };
    std::map<const struct ggml_tensor *, param_state> params;
    struct ggml_tensor * loss_acc   = nullptr;
    bool                 has_momenta = false;
    std::vector<struct ggml_context *>  ctx_param_state; // gradient accumulators and moments, one per buffer type of the parameters
    std::vector<ggml_backend_buffer_t>  buf_param_state;

    int64_t iter               = 1;
    int32_t opt_period         = 1;
    int32_t opt_i              = 0;
    bool    loss_per_datapoint = false;

    ggml_opt_get_optimizer_params get_opt_pars    = nullptr;
    void *                        get_opt_pars_ud = nullptr;
    struct ggml_tensor *          opt_step_params = nullptr; // Stores output of get_opt_pars.

    enum ggml_opt_optimizer_type optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    float                        grad_clip = 0.0f;
    bool                         checkpoint = false;

    std::string state_pending; // optimizer state file to apply once the moments are allocated

    // GGML_OPT_PRINT_GRAD_NORM=1: the global gradient norm of every optimizer step, and the parameters with a
    // non-finite gradient if it is not finite
    struct ggml_tensor *                                       grad_norm = nullptr;
    std::vector<std::pair<std::string, struct ggml_tensor *>> grad_sq;   // per parameter: sum of squared gradient
};

struct ggml_opt_result {
    int64_t              ndata    = 0;
    std::vector<float>   loss;
    std::vector<int32_t> pred;
    int64_t              ncorrect = 0;
    int64_t              nlabeled = 0; // datapoints with a label, the base of the accuracy

    int64_t opt_period         = -1;
    bool    loss_per_datapoint = false;
};

// ====== Dataset ======

ggml_opt_dataset_t ggml_opt_dataset_init(
        enum ggml_type type_data,
        enum ggml_type type_label,
        int64_t        ne_datapoint,
        int64_t        ne_label,
        int64_t        ndata,
        int64_t        ndata_shard) {
    GGML_ASSERT(ne_datapoint >  0);
    GGML_ASSERT(ne_label     >= 0);
    GGML_ASSERT(ndata        >  0);
    GGML_ASSERT(ndata_shard  >  0);

    ggml_opt_dataset_t result = new ggml_opt_dataset;
    result->ndata       = ndata;
    result->ndata_shard = ndata_shard;

    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ 2*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        result->ctx = ggml_init(params);
    }

    result->data = ggml_new_tensor_2d(result->ctx, type_data, ne_datapoint, ndata);
    result->nbs_data = ggml_nbytes(result->data) * ndata_shard/ndata;

    if (ne_label > 0) {
        result->labels = ggml_new_tensor_2d(result->ctx, type_label, ne_label, ndata);
        result->nbs_labels = ggml_nbytes(result->labels) * ndata_shard/ndata;
    } else {
        result->labels = nullptr;
        result->nbs_labels = 0;
    }

    result->buf = ggml_backend_alloc_ctx_tensors_from_buft(result->ctx, ggml_backend_cpu_buffer_type());

    const int64_t nshards = ndata/ndata_shard;
    result->permutation.resize(nshards);
    for (int64_t i = 0; i < nshards; ++i) {
        result->permutation[i] = i;
    }
    return result;
}

void ggml_opt_dataset_free(ggml_opt_dataset_t dataset) {
    ggml_backend_buffer_free(dataset->buf);
    ggml_free(dataset->ctx);
    delete dataset;
}

int64_t ggml_opt_dataset_ndata(ggml_opt_dataset_t dataset) {
    return dataset->ndata;
}

struct ggml_tensor * ggml_opt_dataset_data(ggml_opt_dataset_t dataset) {
    return dataset->data;
}

struct ggml_tensor * ggml_opt_dataset_labels(ggml_opt_dataset_t dataset) {
    return dataset->labels;
}

void ggml_opt_dataset_shuffle(ggml_opt_context_t opt_ctx, ggml_opt_dataset_t dataset, int64_t idata) {
    GGML_ASSERT(idata <= dataset->ndata);

    if (idata < 0) {
        std::shuffle(dataset->permutation.begin(), dataset->permutation.end(), opt_ctx->rng);
        return;
    }

    GGML_ASSERT(idata % dataset->ndata_shard == 0);
    const int64_t ishard_max = idata / dataset->ndata_shard;
    std::shuffle(dataset->permutation.begin(), dataset->permutation.begin() + ishard_max, opt_ctx->rng);
}

void ggml_opt_dataset_get_batch(ggml_opt_dataset_t dataset, struct ggml_tensor * data_batch, struct ggml_tensor * labels_batch, int64_t ibatch) {
    GGML_ASSERT(   data_batch && ggml_is_contiguous(data_batch));
    GGML_ASSERT(!labels_batch || ggml_is_contiguous(labels_batch));
    GGML_ASSERT((labels_batch == nullptr) == (dataset->labels == nullptr));
    GGML_ASSERT(                   data_batch->type == dataset->data->type);
    GGML_ASSERT(!labels_batch || labels_batch->type == dataset->labels->type);

    const size_t nb_data_batch = ggml_nbytes(data_batch);
    GGML_ASSERT(nb_data_batch % dataset->nbs_data == 0);
    const int64_t shards_per_batch = nb_data_batch / dataset->nbs_data;

    if (labels_batch) {
        const size_t nb_labels_batch = ggml_nbytes(labels_batch);
        GGML_ASSERT(nb_labels_batch == shards_per_batch*dataset->nbs_labels);
    }

    GGML_ASSERT((ibatch + 1)*shards_per_batch <= int64_t(dataset->permutation.size()));

    for (int64_t ishard_batch = 0; ishard_batch < shards_per_batch; ++ishard_batch) {
        const int64_t ishard = dataset->permutation[ibatch*shards_per_batch + ishard_batch];

        const char * ptr_data = (const char *) dataset->data->data + ishard*dataset->nbs_data;
        ggml_backend_tensor_set(data_batch, ptr_data, ishard_batch*dataset->nbs_data, dataset->nbs_data);

        if (!labels_batch) {
            continue;
        }

        const char * ptr_labels = (const char *) dataset->labels->data + ishard*dataset->nbs_labels;
        ggml_backend_tensor_set(labels_batch, ptr_labels, ishard_batch*dataset->nbs_labels, dataset->nbs_labels);
    }
}

void ggml_opt_dataset_get_batch_host(ggml_opt_dataset_t dataset, void * data_batch, size_t nb_data_batch, void * labels_batch, int64_t ibatch) {
    GGML_ASSERT((labels_batch == nullptr) == (dataset->labels == nullptr));
    GGML_ASSERT(nb_data_batch % dataset->nbs_data == 0);

    const int64_t shards_per_batch = nb_data_batch / dataset->nbs_data;

    GGML_ASSERT((ibatch + 1)*shards_per_batch <= int64_t(dataset->permutation.size()));

    for (int64_t ishard_batch = 0; ishard_batch < shards_per_batch; ++ishard_batch) {
        const int64_t ishard = dataset->permutation[ibatch*shards_per_batch + ishard_batch];

        const char * ptr_data       = (const char *) dataset->data->data + ishard      *dataset->nbs_data;
        char       * ptr_data_batch = (char       *) data_batch          + ishard_batch*dataset->nbs_data;
        memcpy(ptr_data_batch, ptr_data, dataset->nbs_data);

        if (!labels_batch) {
            continue;
        }

        const char * ptr_labels       = (const char *) dataset->labels->data + ishard      *dataset->nbs_labels;
        char       * ptr_labels_batch = (char       *) labels_batch          + ishard_batch*dataset->nbs_labels;
        memcpy(ptr_labels_batch, ptr_labels, dataset->nbs_labels);
    }
}

// ====== Model / Context ======

struct ggml_opt_optimizer_params ggml_opt_get_default_optimizer_params(void * userdata) {
    GGML_UNUSED(userdata);

    ggml_opt_optimizer_params result;

    result.adamw.alpha = 0.001f;
    result.adamw.beta1 = 0.9f;
    result.adamw.beta2 = 0.999f;
    result.adamw.eps   = 1e-8f;
    result.adamw.wd    = 0.0f;

    result.sgd.alpha   = 1e-3f;
    result.sgd.wd      = 0.0f;

    return result;
}


struct ggml_opt_optimizer_params ggml_opt_get_constant_optimizer_params(void * userdata) {
    return *((struct ggml_opt_optimizer_params *) userdata);
}

struct ggml_opt_params ggml_opt_default_params(
        ggml_backend_sched_t      backend_sched,
        enum ggml_opt_loss_type   loss_type) {
    return {
        /*backend_sched   =*/ backend_sched,
        /*ctx_compute     =*/ nullptr,
        /*inputs          =*/ nullptr,
        /*logits          =*/ nullptr,
        /*loss_type       =*/ loss_type,
        /*build_type      =*/ GGML_OPT_BUILD_TYPE_OPT,
        /*opt_period      =*/ 1,
        /*get_opt_pars    =*/ ggml_opt_get_default_optimizer_params,
        /*get_opt_pars_ud =*/ nullptr,
        /*optimizer       =*/ GGML_OPT_OPTIMIZER_TYPE_ADAMW,
        /*grad_clip       =*/ 0.0f,
        /*checkpoint      =*/ false,
    };
}

static ggml_tensor * map_tensor(std::map<ggml_tensor *, ggml_tensor *> & tensor_map, ggml_context * ctx, ggml_tensor * tensor) {
    if (!tensor) {
        return nullptr;
    }

    if (tensor_map.find(tensor) != tensor_map.end()) {
        return tensor_map[tensor];
    }

    ggml_tensor * new_tensor = ggml_dup_tensor(ctx, tensor);
    tensor_map[tensor] = new_tensor;

    new_tensor->op = tensor->op;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        new_tensor->nb[i] = tensor->nb[i];
    }
    new_tensor->flags = tensor->flags;
    memcpy(new_tensor->op_params, tensor->op_params, sizeof(tensor->op_params));
    strcpy(new_tensor->name, tensor->name);
    new_tensor->data = tensor->data;
    new_tensor->buffer = tensor->buffer;
    new_tensor->extra = tensor->extra;
    new_tensor->view_offs = tensor->view_offs;
    new_tensor->view_src = map_tensor(tensor_map, ctx, tensor->view_src);
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        new_tensor->src[i] = map_tensor(tensor_map, ctx, tensor->src[i]);
    }

    return new_tensor;
}

static ggml_cgraph * dup_graph(ggml_context * ctx, ggml_cgraph * src) {
    std::map<ggml_tensor *, ggml_tensor *> tensor_map;

    ggml_cgraph * dst = ggml_new_graph_custom(ctx, src->size, /*grads =*/ true);

    for (int i = 0; i < src->n_leafs; i++) {
        ggml_build_forward_expand(dst, map_tensor(tensor_map, ctx, src->leafs[i]));
    }
    GGML_ASSERT(dst->n_leafs == src->n_leafs);
    for (int i = 0; i < src->n_nodes; i++) {
        ggml_build_forward_expand(dst, map_tensor(tensor_map, ctx, src->nodes[i]));
    }
    GGML_ASSERT(dst->n_nodes == src->n_nodes);
    for (int i = 0; i < src->n_nodes; ++i) {
        const size_t igrad_src = ggml_hash_find(&src->visited_hash_set, src->nodes[i]);
        const size_t igrad_dst = ggml_hash_find(&dst->visited_hash_set, dst->nodes[i]);

        GGML_ASSERT(igrad_src != GGML_HASHSET_FULL);
        GGML_ASSERT(ggml_bitset_get(src->visited_hash_set.used, igrad_src));
        GGML_ASSERT(igrad_dst != GGML_HASHSET_FULL);
        GGML_ASSERT(ggml_bitset_get(dst->visited_hash_set.used, igrad_dst));

        dst->grads[igrad_dst]     = src->grads[igrad_src];
        dst->grad_accs[igrad_dst] = src->grad_accs[igrad_src];
    }

    return dst;
}

static void ggml_opt_build(ggml_opt_context_t opt_ctx) {
    GGML_ASSERT(opt_ctx->ctx_compute && "no compute context set, either use static graphs or set one with ggml_opt_prepare_alloc");
    GGML_ASSERT((!opt_ctx->static_graphs || opt_ctx->inputs->data) && "when using static graphs the inputs must be allocated statically");

    const enum ggml_opt_optimizer_type optimizer = opt_ctx->optimizer;

    const bool accumulate = opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_GRAD &&
        !(opt_ctx->static_graphs && opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT && opt_ctx->opt_period == 1);

    const bool need_momenta = opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT &&
        opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW;

    ggml_set_input(opt_ctx->inputs);
    ggml_set_output(opt_ctx->outputs);

    int n_param = 0;
    for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
        const struct ggml_tensor * node = opt_ctx->gf->nodes[i];
        if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            n_param++;
        }
        GGML_ASSERT(!(node->flags & GGML_TENSOR_FLAG_LOSS) && "support for extra loss terms not implemented");
    }

    if (!opt_ctx->ctx_static) {
        // The static context is used for:
        //   - gradients (1 per loss, 1 tensor per param if using gradient accumulation)
        //   - optimizer momenta (2 tensors per param)
        //   - labels (if using static graphs)
        //   - loss (if using static graphs, up to 5 tensors)
        //   - pred (if using static graphs)
        //   - ncorrect and nlabeled (if using static graphs, 12 tensors).
        constexpr size_t n_loss = 1;
        const size_t tensors_per_param = (accumulate ? 1 : 0) + (need_momenta ? 2 : 0);
        const size_t tensors_const = opt_ctx->static_graphs ? 19 : 0;
        const size_t size_meta = (n_loss + tensors_per_param*n_param + tensors_const) * ggml_tensor_overhead();
        struct ggml_init_params params = {
            /*.mem_size   =*/ size_meta,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        opt_ctx->ctx_static = ggml_init(params);
    }
    GGML_ASSERT(opt_ctx->build_type <= opt_ctx->build_type_alloc);

    {
        // The cpu context is allocated statically if using static graphs, dynamically otherwise.
        // It is used for:
        //   - optimizer parameters (1 shared for all optimizer invocations)
        const size_t size_meta = 1 * ggml_tensor_overhead();
        struct ggml_init_params params = {
            /*.mem_size   =*/ size_meta,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_free(opt_ctx->ctx_cpu);
        opt_ctx->ctx_cpu = ggml_init(params);

        ggml_backend_buffer_free(opt_ctx->buf_cpu);
        opt_ctx->buf_cpu = nullptr;
    }

    struct ggml_context * ctx_results = opt_ctx->static_graphs ? opt_ctx->ctx_static : opt_ctx->ctx_compute;

    switch (opt_ctx->loss_type) {
        case GGML_OPT_LOSS_TYPE_MEAN: {
            opt_ctx->loss = ggml_sum(ctx_results, opt_ctx->outputs);
            ggml_set_name(opt_ctx->loss, "loss_sum");
            const float scale = 1.0f / (opt_ctx->opt_period * ggml_nelements(opt_ctx->outputs));
            opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, scale);
            ggml_set_name(opt_ctx->loss, "loss_mean");
            opt_ctx->loss_per_datapoint = true;
            break;
        }
        case GGML_OPT_LOSS_TYPE_SUM: {
            opt_ctx->loss = ggml_sum(ctx_results, opt_ctx->outputs);
            ggml_set_name(opt_ctx->loss, "loss_sum");
            opt_ctx->loss_per_datapoint = false;
            break;
        }
        case GGML_OPT_LOSS_TYPE_CROSS_ENTROPY: {
            opt_ctx->labels = ggml_dup_tensor(ctx_results, opt_ctx->outputs);
            ggml_set_input(opt_ctx->labels);
            ggml_set_name(opt_ctx->labels, "labels");
            opt_ctx->loss = ggml_cross_entropy_loss(ctx_results, opt_ctx->outputs, opt_ctx->labels);
            ggml_set_name(opt_ctx->loss, "loss_cross_entropy");
            if (opt_ctx->opt_period > 1) {
                opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, 1.0f / opt_ctx->opt_period);
                ggml_set_name(opt_ctx->loss, "loss_cross_entropy_scaled");
            }
            opt_ctx->loss_per_datapoint = true;
            break;
        }
        case GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR: {
            opt_ctx->labels = ggml_dup_tensor(ctx_results, opt_ctx->outputs);
            ggml_set_input(opt_ctx->labels);
            ggml_set_name(opt_ctx->labels, "labels");
            opt_ctx->loss = ggml_sub(ctx_results, opt_ctx->outputs, opt_ctx->labels);
            ggml_set_name(opt_ctx->loss, "loss_error");
            opt_ctx->loss = ggml_sqr(ctx_results, opt_ctx->loss);
            ggml_set_name(opt_ctx->loss, "loss_squared_error");
            opt_ctx->loss = ggml_sum(ctx_results, opt_ctx->loss);
            ggml_set_name(opt_ctx->loss, "loss_sum_squared_error");
            const float scale = 1.0f / (opt_ctx->opt_period * ggml_nelements(opt_ctx->outputs));
            opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, scale);
            ggml_set_name(opt_ctx->loss, "loss_mean_squared_error");
            opt_ctx->loss_per_datapoint = true;
            break;
        }
    }
    ggml_set_output(opt_ctx->loss);
    ggml_set_loss(opt_ctx->loss);
    ggml_build_forward_expand(opt_ctx->gf, opt_ctx->loss);

    if (opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_CROSS_ENTROPY) {
        opt_ctx->pred = ggml_argmax(ctx_results, opt_ctx->outputs);
        ggml_set_name(opt_ctx->pred, "pred");
        ggml_set_output(opt_ctx->pred);
        ggml_build_forward_expand(opt_ctx->gf, opt_ctx->pred);

        // correct predictions among the datapoints with a label; a datapoint without one (an all-zero label row, e.g. a
        // prompt token of a chat example that is not trained) counts neither as correct nor as labeled
        ggml_tensor * label   = ggml_argmax(ctx_results, opt_ctx->labels);
        ggml_tensor * labeled = ggml_step(ctx_results, ggml_reshape_1d(ctx_results,
            ggml_sum_rows(ctx_results, opt_ctx->labels), opt_ctx->labels->ne[1]));
        ggml_tensor * differs = ggml_step(ctx_results, ggml_abs(ctx_results, ggml_sub(ctx_results,
            ggml_cast(ctx_results, opt_ctx->pred, GGML_TYPE_F32), ggml_cast(ctx_results, label, GGML_TYPE_F32))));
        opt_ctx->ncorrect = ggml_sum(ctx_results, ggml_sub(ctx_results, labeled, ggml_mul(ctx_results, labeled, differs)));
        ggml_set_name(opt_ctx->ncorrect, "ncorrect");
        ggml_set_output(opt_ctx->ncorrect);
        ggml_build_forward_expand(opt_ctx->gf, opt_ctx->ncorrect);

        opt_ctx->nlabeled = ggml_sum(ctx_results, labeled);
        ggml_set_name(opt_ctx->nlabeled, "nlabeled");
        ggml_set_output(opt_ctx->nlabeled);
        ggml_build_forward_expand(opt_ctx->gf, opt_ctx->nlabeled);
    }

    if (opt_ctx->buf_static) {
        if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_FORWARD) {
            return;
        }
    } else if (opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_FORWARD) {
        opt_ctx->buf_static = ggml_backend_alloc_ctx_tensors(
            opt_ctx->ctx_static, ggml_backend_sched_get_backend(opt_ctx->backend_sched, 0));
        return;
    }

    {
        GGML_ASSERT(opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_GRAD);

        const int  n_nodes     = opt_ctx->gf->n_nodes;
        const bool want_momenta = need_momenta && opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_OPT;

        // allocate the state of parameters seen for the first time (all of them with the first graph)
        // The optimizer step updates a parameter in place and reads its gradient accumulator and AdamW moments,
        // so those live in the parameter's buffer type (with several GPUs the parameters are spread over them).
        ggml_backend_buffer_type_t buft_default = ggml_backend_get_default_buffer_type(
            ggml_backend_sched_get_backend(opt_ctx->backend_sched, 0));
        std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_by_buft;
        auto ctx_of_param = [&](const ggml_tensor * node) {
            ggml_backend_buffer_t      buf  = node->view_src ? node->view_src->buffer : node->buffer;
            ggml_backend_buffer_type_t buft = buf ? ggml_backend_buffer_get_type(buf) : buft_default;
            ggml_context *& ctx = ctx_by_buft[buft];
            if (!ctx) {
                const ggml_init_params params = {
                    /*.mem_size   =*/ 3*n_nodes*ggml_tensor_overhead(),
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx = ggml_init(params);
            }
            return ctx;
        };
        for (int i = 0; i < n_nodes; ++i) {
            ggml_tensor * node = opt_ctx->gf->nodes[i];
            if (!(node->flags & GGML_TENSOR_FLAG_PARAM)) {
                continue;
            }
            ggml_opt_context::param_state & ps = opt_ctx->params[node];
            if (accumulate && !ps.acc) {
                ps.acc = ggml_new_tensor(ctx_of_param(node), GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
            }
            if (want_momenta && !ps.m) {
                ps.m = ggml_new_tensor(ctx_of_param(node), GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                ps.v = ggml_new_tensor(ctx_of_param(node), GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                // the names identify the moments in a saved optimizer state (ggml_opt_save_state)
                ggml_format_name(ps.m, "%s.m", node->name);
                ggml_format_name(ps.v, "%s.v", node->name);
            }
        }
        opt_ctx->has_momenta = opt_ctx->has_momenta || want_momenta;
        for (auto & [buft, ctx] : ctx_by_buft) {
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            GGML_ASSERT(buf && "ggml-opt: failed to allocate the optimizer state");
            ggml_backend_buffer_clear(buf, 0);
            opt_ctx->ctx_param_state.push_back(ctx);
            opt_ctx->buf_param_state.push_back(buf);
        }

        // the accumulators by node index of this graph
        opt_ctx->grad_accs.assign(n_nodes, nullptr);
        for (int i = 0; i < n_nodes; ++i) {
            ggml_tensor * node = opt_ctx->gf->nodes[i];
            if (accumulate && (node->flags & GGML_TENSOR_FLAG_PARAM)) {
                opt_ctx->grad_accs[i] = opt_ctx->params[node].acc;
            } else if (node->flags & GGML_TENSOR_FLAG_LOSS) {
                if (!opt_ctx->loss_acc) {
                    opt_ctx->loss_acc = ggml_new_tensor(opt_ctx->ctx_static, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                }
                opt_ctx->grad_accs[i] = opt_ctx->loss_acc;
            }
        }
    }

    // gb_grad == graph backward gradients: forward pass + backward pass to
    // compute gradients. `ggml_graph_dup` would allocate dst at `gf->size`
    // exactly, but `ggml_build_backward_expand` below ADDS many new gradient
    // nodes to it — and each new tensor consumes a visited_hash_set slot.
    // On dual-GPU layer-split, the scheduler also injects cross-device copy
    // + split-input tensors, pushing the total past the hash table size and
    // triggering GGML_HASHSET_FULL in graph_cpy on the next dup (gb_opt).
    //
    // Pre-emptively allocate gb_grad with 8x size_gf headroom (matches the
    // ctx_compute pre-sizing in llama-context). 4x was not enough for batch
    // 2 builds on 35B MoE — build_backward expands ~2x forward count, plus
    // dual-GPU scheduler cross-device copies push the total higher.
    // Static graphs (ggml_opt_init with ctx_compute, e.g. ggml_opt_fit) keep the documented contract of a ctx_compute
    // for graphs of gf->size; the headroom is for the dynamic graphs of llama_opt_epoch, whose ctx_compute is sized for it.
    {
        const size_t gb_grad_size = (size_t) opt_ctx->gf->size * (opt_ctx->static_graphs ? 1 : 8);
        opt_ctx->gb_grad = ggml_new_graph_custom(opt_ctx->ctx_compute, gb_grad_size, /*grads =*/ true);
        GGML_ASSERT(opt_ctx->gb_grad && "ggml-opt: gb_grad allocation failed — ctx_compute too small");
        ggml_graph_cpy(opt_ctx->gf, opt_ctx->gb_grad);
    }
    ggml_build_backward_expand(opt_ctx->ctx_compute, opt_ctx->gb_grad, opt_ctx->grad_accs.data());

    // gradient checkpointing at the layer outputs (tensors named "l_out-<il>", or GGML_OPT_CHECKPOINT=1): the
    // backward pass recomputes each layer from its input instead of keeping its activations (one more forward pass)
    static const bool checkpoint_env = getenv("GGML_OPT_CHECKPOINT") != nullptr && atoi(getenv("GGML_OPT_CHECKPOINT")) != 0;
    if ((opt_ctx->checkpoint || checkpoint_env) && !opt_ctx->static_graphs) {
        std::vector<struct ggml_tensor *> checkpoints;
        for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
            struct ggml_tensor * node = opt_ctx->gf->nodes[i];
            if (strncmp(node->name, "l_out-", 6) == 0) {
                checkpoints.push_back(node);
            }
        }
        if (!checkpoints.empty()) {
            ggml_graph_recompute_checkpoints(opt_ctx->ctx_compute, opt_ctx->gb_grad, opt_ctx->gf->n_nodes,
                checkpoints.data(), (int) checkpoints.size());
        }
    }

    if (opt_ctx->buf_static) {
        if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_GRAD) {
            return;
        }
    } else if (opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_GRAD) {
        opt_ctx->buf_static = ggml_backend_alloc_ctx_tensors(opt_ctx->ctx_static, ggml_backend_sched_get_backend(opt_ctx->backend_sched, 0));
        ggml_graph_reset(opt_ctx->gb_grad);
    }

    GGML_ASSERT(opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT);

    // gb_opt == graph backward + optimizer step. Same hash-set sizing issue
    // as gb_grad: the for-loop below adds an OPT_STEP node per trainable
    // param. Use gb_grad's already-expanded size (which has the right
    // headroom) instead of dup'ing at gb_grad->size, which would be the
    // original gf->size and crash on the next hash insert.
    {
        const size_t gb_opt_size = (size_t) opt_ctx->gb_grad->size;
        opt_ctx->gb_opt = ggml_new_graph_custom(opt_ctx->ctx_compute, gb_opt_size, /*grads =*/ true);
        GGML_ASSERT(opt_ctx->gb_opt && "ggml-opt: gb_opt allocation failed — ctx_compute too small");
        ggml_graph_cpy(opt_ctx->gb_grad, opt_ctx->gb_opt);
    }

    opt_ctx->opt_step_params = ggml_new_tensor_1d(opt_ctx->ctx_cpu, GGML_TYPE_F32, need_momenta ? 7 : 2);
    ggml_tensor * adamw_params = opt_ctx->opt_step_params;
    ggml_set_input(adamw_params);
    const char * optimizer_name = ggml_opt_optimizer_name(opt_ctx->optimizer);
    ggml_format_name(adamw_params, "%s_params", optimizer_name);

    // gradient clipping by global norm: every gradient is divided by max(1, ||g|| / grad_clip)
    struct ggml_tensor * clip_div = nullptr;
    static const bool print_grad_norm = getenv("GGML_OPT_PRINT_GRAD_NORM") != nullptr;
    opt_ctx->grad_norm = nullptr;
    opt_ctx->grad_sq.clear();
    if (opt_ctx->grad_clip > 0.0f || print_grad_norm) {
        struct ggml_tensor * sum_sq = nullptr;
        for (int i = opt_ctx->gf->n_nodes-1; i >= 0; --i) {
            struct ggml_tensor * node = opt_ctx->gb_opt->nodes[i];
            struct ggml_tensor * grad = ggml_graph_get_grad(opt_ctx->gb_opt, node);
            if (grad && (node->flags & GGML_TENSOR_FLAG_PARAM)) {
                struct ggml_tensor * s = ggml_sum(opt_ctx->ctx_compute, ggml_sqr(opt_ctx->ctx_compute, grad));
                sum_sq = sum_sq ? ggml_add(opt_ctx->ctx_compute, sum_sq, s) : s;
                if (print_grad_norm) {
                    ggml_set_output(s);
                    ggml_build_forward_expand(opt_ctx->gb_opt, s);
                    opt_ctx->grad_sq.emplace_back(node->name, s);
                }
            }
        }
        if (sum_sq) {
            struct ggml_tensor * norm = ggml_sqrt(opt_ctx->ctx_compute, sum_sq);
            ggml_set_name(norm, "grad_norm");
            if (print_grad_norm) {
                ggml_set_output(norm);
                ggml_build_forward_expand(opt_ctx->gb_opt, norm);
                opt_ctx->grad_norm = norm;
            }
            if (opt_ctx->grad_clip > 0.0f) {
                clip_div = ggml_clamp(opt_ctx->ctx_compute, ggml_scale(opt_ctx->ctx_compute, norm, 1.0f/opt_ctx->grad_clip), 1.0f, INFINITY);
                ggml_set_name(clip_div, "grad_clip_div");
            }
        }
    }

    for (int i = opt_ctx->gf->n_nodes-1; i >= 0; --i) {
        struct ggml_tensor * node = opt_ctx->gb_opt->nodes[i];
        struct ggml_tensor * grad = ggml_graph_get_grad(opt_ctx->gb_opt, node);
        if (grad && clip_div && (node->flags & GGML_TENSOR_FLAG_PARAM)) {
            grad = ggml_div(opt_ctx->ctx_compute, grad, clip_div);
        }

        if (grad && (node->flags & GGML_TENSOR_FLAG_PARAM)) {
            struct ggml_tensor * m = nullptr;
            struct ggml_tensor * v = nullptr;
            if (need_momenta) {
                const ggml_opt_context::param_state & ps = opt_ctx->params.at(node);
                m = ps.m;
                v = ps.v;
            }
            struct ggml_tensor * opt_step;
            switch (optimizer) {
                case GGML_OPT_OPTIMIZER_TYPE_ADAMW:
                    opt_step = ggml_opt_step_adamw(opt_ctx->ctx_compute, node, grad, m, v, adamw_params);
                    break;
                case GGML_OPT_OPTIMIZER_TYPE_SGD:
                    opt_step = ggml_opt_step_sgd(opt_ctx->ctx_compute, node, grad, adamw_params);
                    break;
                default:
                    GGML_ABORT("fatal error");
            }
            ggml_format_name(opt_step, "%s step for %s", optimizer_name, node->name);
            ggml_build_forward_expand(opt_ctx->gb_opt, opt_step);
        }
    }

    if (!opt_ctx->buf_static) {
        opt_ctx->buf_static = ggml_backend_alloc_ctx_tensors(
            opt_ctx->ctx_static, ggml_backend_sched_get_backend(opt_ctx->backend_sched, 0));
        ggml_graph_reset(opt_ctx->gb_opt);
    }

    opt_ctx->buf_cpu = ggml_backend_alloc_ctx_tensors_from_buft(opt_ctx->ctx_cpu, ggml_backend_cpu_buffer_type());
}

ggml_opt_context_t ggml_opt_init(struct ggml_opt_params params) {
    ggml_opt_context_t result = new struct ggml_opt_context;
    result->backend_sched    = params.backend_sched;
    result->ctx_compute      = params.ctx_compute;
    result->loss_type        = params.loss_type;
    result->build_type       = params.build_type;
    result->build_type_alloc = params.build_type;
    result->inputs           = params.inputs;
    result->outputs          = params.outputs;
    result->opt_period       = params.opt_period;
    result->get_opt_pars     = params.get_opt_pars;
    result->get_opt_pars_ud  = params.get_opt_pars_ud;
    result->optimizer        = params.optimizer;
    result->grad_clip        = params.grad_clip;
    result->checkpoint       = params.checkpoint;

    GGML_ASSERT(result->opt_period >= 1);

    result->static_graphs = result->ctx_compute;

    if (!result->static_graphs) {
        GGML_ASSERT(!result->inputs);
        GGML_ASSERT(!result->outputs);
        return result;
    }

    GGML_ASSERT(result->inputs);
    GGML_ASSERT(result->outputs);

    result->gf = ggml_new_graph_custom(result->ctx_compute, GGML_DEFAULT_GRAPH_SIZE, /*grads =*/ true); // Forward pass.
    ggml_build_forward_expand(result->gf, result->outputs);

    ggml_opt_build(result);

    return result;
}

void ggml_opt_free(ggml_opt_context_t opt_ctx) {
    if (opt_ctx == nullptr) {
        return;
    }
    ggml_backend_buffer_free(opt_ctx->buf_static);
    ggml_backend_buffer_free(opt_ctx->buf_cpu);
    for (ggml_backend_buffer_t buf : opt_ctx->buf_param_state) {
        ggml_backend_buffer_free(buf);
    }
    for (ggml_context * ctx : opt_ctx->ctx_param_state) {
        ggml_free(ctx);
    }
    ggml_free(opt_ctx->ctx_static);
    ggml_free(opt_ctx->ctx_cpu);
    ggml_free(opt_ctx->ctx_copy);
    delete opt_ctx;
}

void ggml_opt_reset(ggml_opt_context_t opt_ctx, bool optimizer) {
    if (optimizer) {
        ggml_graph_reset(opt_ctx->gb_opt);
        opt_ctx->iter = 1;
    } else {
        ggml_graph_reset(opt_ctx->gb_grad);
    }
}

bool ggml_opt_static_graphs(ggml_opt_context_t opt_ctx) {
    return opt_ctx->static_graphs;
}

struct ggml_tensor * ggml_opt_inputs(ggml_opt_context_t opt_ctx) {
    return opt_ctx->inputs;
}

struct ggml_tensor * ggml_opt_outputs(ggml_opt_context_t opt_ctx) {
    return opt_ctx->outputs;
}

struct ggml_tensor * ggml_opt_labels(ggml_opt_context_t opt_ctx) {
    return opt_ctx->labels;
}

struct ggml_tensor * ggml_opt_loss(ggml_opt_context_t opt_ctx) {
    return opt_ctx->loss;
}

struct ggml_tensor * ggml_opt_pred(ggml_opt_context_t opt_ctx) {
    return opt_ctx->pred;
}

struct ggml_tensor * ggml_opt_ncorrect(ggml_opt_context_t opt_ctx) {
    return opt_ctx->ncorrect;
}

struct ggml_tensor * ggml_opt_grad_acc(ggml_opt_context_t opt_ctx, struct ggml_tensor * node) {
    return ggml_graph_get_grad_acc(opt_ctx->gb_opt, node);
}

// the AdamW moments are stored under their names, "<parameter name>.m" and "<parameter name>.v"
bool ggml_opt_save_state(ggml_opt_context_t opt_ctx, const char * fname) {
    std::vector<ggml_tensor *> state; // moments in the parameter buffers
    size_t nbytes = 0;
    for (const auto & [param, ps] : opt_ctx->params) {
        if (ps.m) {
            state.push_back(ps.m);
            state.push_back(ps.v);
            nbytes += 2*ggml_nbytes(ps.m);
        }
    }

    const ggml_init_params params = {
        /*.mem_size   =*/ nbytes + (state.size() + 1)*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx  = ggml_init(params);
    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_i64(gguf, "opt.iter", opt_ctx->iter);
    gguf_set_val_u32(gguf, "opt.optimizer", opt_ctx->optimizer);
    for (ggml_tensor * src : state) {
        ggml_tensor * t = ggml_dup_tensor(ctx, src);
        ggml_set_name(t, src->name);
        ggml_backend_tensor_get(src, t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(gguf, t);
    }
    // temporary file + rename: an interrupted save keeps the previous state intact
    const std::string fname_tmp = std::string(fname) + ".tmp";
    const bool ok = gguf_write_to_file(gguf, fname_tmp.c_str(), false) && std::rename(fname_tmp.c_str(), fname) == 0;
    gguf_free(gguf);
    ggml_free(ctx);
    return ok;
}

// copies the moments of a state file into the allocated moments of the parameters
static bool ggml_opt_apply_state(ggml_opt_context_t opt_ctx, const char * fname) {
    ggml_context * ctx = nullptr;
    const gguf_init_params params = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &ctx,
    };
    gguf_context * gguf = gguf_init_from_file(fname, params);
    if (!gguf) {
        GGML_LOG_ERROR("%s: failed to read '%s'\n", __func__, fname);
        return false;
    }
    bool ok = true;
    int  n  = 0;
    for (auto it = opt_ctx->params.begin(); ok && it != opt_ctx->params.end(); ++it) {
        if (!it->second.m) {
            continue;
        }
        for (ggml_tensor * dst : { it->second.m, it->second.v }) {
            const ggml_tensor * src = ggml_get_tensor(ctx, dst->name);
            if (!src || src->type != GGML_TYPE_F32 || !ggml_are_same_shape(src, dst)) {
                GGML_LOG_ERROR("%s: '%s' has no matching tensor '%s'\n", __func__, fname, dst->name);
                ok = false;
                break;
            }
            ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(dst));
            ++n;
        }
    }
    if (ok && n != (int) gguf_get_n_tensors(gguf)) {
        GGML_LOG_ERROR("%s: '%s' has %d moments, the training %d\n", __func__, fname, (int) gguf_get_n_tensors(gguf), n);
        ok = false;
    }
    gguf_free(gguf);
    ggml_free(ctx);
    return ok;
}

bool ggml_opt_load_state(ggml_opt_context_t opt_ctx, const char * fname) {
    const gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };
    gguf_context * gguf = gguf_init_from_file(fname, params);
    if (!gguf) {
        GGML_LOG_ERROR("%s: failed to read '%s'\n", __func__, fname);
        return false;
    }
    const int64_t key_iter = gguf_find_key(gguf, "opt.iter");
    const int64_t key_opt  = gguf_find_key(gguf, "opt.optimizer");
    const bool    ok       = key_iter >= 0 && key_opt >= 0 && gguf_get_val_u32(gguf, key_opt) == (uint32_t) opt_ctx->optimizer;
    const bool has_moments = gguf_get_n_tensors(gguf) > 0; // SGD has none
    if (ok) {
        opt_ctx->iter = gguf_get_val_i64(gguf, key_iter);
    } else {
        GGML_LOG_ERROR("%s: '%s' is no optimizer state of a %s training\n", __func__, fname, ggml_opt_optimizer_name(opt_ctx->optimizer));
    }
    gguf_free(gguf);
    if (!ok || !has_moments) {
        return ok;
    }
    if (!opt_ctx->has_momenta) {
        opt_ctx->state_pending = fname; // the moments are allocated with the first optimizer graph
        return true;
    }
    return ggml_opt_apply_state(opt_ctx, fname);
}

// ====== Optimization Result ======

ggml_opt_result_t ggml_opt_result_init() {
    return new ggml_opt_result;
}

void ggml_opt_result_free(ggml_opt_result_t result) {
    delete result;
}

void ggml_opt_result_reset(ggml_opt_result_t result) {
    result->ndata = 0;
    result->loss.clear();
    result->pred.clear();
    result->ncorrect = 0;
    result->nlabeled = 0;
}

void ggml_opt_result_ndata(ggml_opt_result_t result, int64_t * ndata) {
    *ndata = result->ndata;
}

void ggml_opt_result_loss(ggml_opt_result_t result, double * loss, double * unc) {
    const int64_t nbatches = result->loss.size(); // Number of physical batches.

    if (nbatches == 0) {
        *loss = 0.0;
        *unc  = NAN;
        return;
    }

    double sum         = 0.0;
    double sum_squared = 0.0;

    for (const float & loss : result->loss) {
        // If the loss is per datapoint it was scaled by 1.0f/opt_period for each physical batch.
        const float loss_scaled = result->loss_per_datapoint ? loss*result->opt_period : loss;
        sum         += loss_scaled;
        sum_squared += loss_scaled*loss_scaled;
    }

    const double mean = sum/nbatches;
    *loss = result->loss_per_datapoint ? mean : sum;

    if (!unc) {
        return;
    }

    if (nbatches < 2) {
        *unc = NAN;
        return;
    }

    const double var_sum = sum_squared/nbatches - mean*mean; // variance without Bessel's correction, i.e. nbatches/(nbatches-1)
    *unc = result->loss_per_datapoint ? sqrt(var_sum / (nbatches - 1)) : sqrt(var_sum * nbatches/(nbatches - 1));
}

void ggml_opt_result_pred(ggml_opt_result_t result, int32_t * pred) {
    for (size_t i = 0; i < result->pred.size(); ++i) {
        pred[i] = result->pred[i];
    }
}

void ggml_opt_result_accuracy(ggml_opt_result_t result, double * accuracy, double * unc) {
    *accuracy = result->ncorrect >= 0 && result->nlabeled > 0 ? double(result->ncorrect) / double(result->nlabeled) : NAN;

    if (!unc) {
        return;
    }

    *unc = result->ncorrect >= 0 && result->nlabeled >= 2 ?
        sqrt((*accuracy) * (1.0 - (*accuracy)) / double(result->nlabeled - 1)) : NAN;
}

// ====== Computation ======

void ggml_opt_prepare_alloc(
        ggml_opt_context_t    opt_ctx,
        struct ggml_context * ctx_compute,
        struct ggml_cgraph  * gf,
        struct ggml_tensor  * inputs,
        struct ggml_tensor  * outputs) {
    GGML_ASSERT(!opt_ctx->static_graphs);

    // Dynamic-graph mode (llama-context): caller allocates a fresh ctx_compute
    // per batch and frees the previous one between calls. Any pointer in opt_ctx
    // that points INTO that old ctx (gb_grad, gb_opt, loss, labels, transient
    // build_backward intermediate tensors, the allocated_graph cache) is now
    // dangling — the next opt_build re-creates them in the new ctx, but only
    // if we explicitly invalidate the cached pointers first. Without this clear,
    // build_backward_expand on batch 2 dereferences gb_grad's freed memory and
    // segfaults.
    //
    // PERSISTENT state is NOT touched: ctx_static + buf_static (holding the
    // F32 grad_acc / m / v tensors that carry optimiser momenta across batches),
    // ctx_cpu + buf_cpu, opt_step_params, and the per-parameter accumulators and moments
    // vectors themselves (which hold pointers into ctx_static, not into the
    // per-batch ctx_compute).
    if (opt_ctx->ctx_compute != ctx_compute) {
        opt_ctx->gb_grad              = nullptr;
        opt_ctx->gb_opt               = nullptr;
        opt_ctx->allocated_graph      = nullptr;
        opt_ctx->allocated_graph_copy = nullptr;
        opt_ctx->loss                 = nullptr;
        opt_ctx->labels               = nullptr;
        opt_ctx->pred                 = nullptr;
        opt_ctx->ncorrect             = nullptr;
        opt_ctx->nlabeled             = nullptr;
        opt_ctx->grad_norm            = nullptr;
        opt_ctx->grad_sq.clear();
        opt_ctx->opt_step_params      = nullptr; // lives in ctx_cpu which opt_build recreates
    }

    opt_ctx->ctx_compute = ctx_compute;
    opt_ctx->gf          = gf;
    opt_ctx->inputs      = inputs;
    opt_ctx->outputs     = outputs;
}

void ggml_opt_alloc(ggml_opt_context_t opt_ctx, bool backward) {
    GGML_ASSERT(!opt_ctx->eval_ready);
    // after an optimizer step the gradient accumulation starts over
    if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_OPT && opt_ctx->opt_i == 0) {
        if (opt_ctx->static_graphs) {
            if (opt_ctx->opt_period > 1) {
                ggml_graph_reset(opt_ctx->gb_grad);
            }
        } else {
            // the graphs are rebuilt for every batch, but the parameter accumulators persist (and the backward
            // graph adds into them even with opt_period == 1), so clear them directly; the loss gradient stays 1
            for (const auto & [param, ps] : opt_ctx->params) {
                if (ps.acc && ps.acc->buffer) {
                    ggml_backend_tensor_memset(ps.acc, 0, 0, ggml_nbytes(ps.acc));
                }
            }
        }
    }
    if (backward) {
        const int32_t opt_i_next = (opt_ctx->opt_i + 1) % opt_ctx->opt_period;
        opt_ctx->build_type = opt_i_next == 0 ? GGML_OPT_BUILD_TYPE_OPT : GGML_OPT_BUILD_TYPE_GRAD;
    } else {
        opt_ctx->build_type = GGML_OPT_BUILD_TYPE_FORWARD;
    }

    if (!opt_ctx->static_graphs) {
        ggml_opt_build(opt_ctx);
    }

    struct ggml_cgraph * graph = nullptr;
    switch (opt_ctx->build_type) {
        case GGML_OPT_BUILD_TYPE_FORWARD: {
            graph = opt_ctx->gf;
        } break;
        case GGML_OPT_BUILD_TYPE_GRAD: {
            graph = opt_ctx->gb_grad;
        } break;
        case GGML_OPT_BUILD_TYPE_OPT: {
            graph = opt_ctx->gb_opt;
        } break;
    }
    GGML_ASSERT(graph);

    if (opt_ctx->allocated_graph == graph) {
        opt_ctx->eval_ready = true;
        return;
    }

    ggml_backend_sched_reset(opt_ctx->backend_sched); // clear allocation of previous graph

    if (opt_ctx->static_graphs) {
        ggml_init_params params = {
            /*.mem_size   =*/ graph->size*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph->size, graph->grads),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_free(opt_ctx->ctx_copy);
        opt_ctx->ctx_copy = ggml_init(params);

        opt_ctx->allocated_graph_copy = dup_graph(opt_ctx->ctx_copy, graph);
    } else {
        opt_ctx->allocated_graph_copy = graph;
    }

    // Multi-GPU training graph-shape switching (gf -> gb_grad -> gb_opt):
    // The scheduler caches prev_*_backend_ids from the last alloc; on a
    // shape switch those still match for overlapping indices and mask the
    // change, so sched_alloc_splits skips the reserve-and-retry path. The
    // resulting init_tensor then segfaults on a stale buffer_id whose
    // galloc->buffers[] slot is NULL. Invalidate prev_*_backend_ids so the
    // next alloc_splits always takes the realloc path on a shape change.
    if (opt_ctx->allocated_graph != graph) {
        ggml_backend_sched_invalidate_prev_backend_ids(opt_ctx->backend_sched);
    }

    // the scheduler puts graph inputs on the CPU and copies them to the device of their consumer on every
    // evaluation; the labels of a language model are dense (n_vocab x n_tokens, 311 MB for 151936 x 512), so they
    // are placed on the backend of the output projection instead and filled there
    if (opt_ctx->labels && !opt_ctx->static_graphs) {
        ggml_backend_t backend = nullptr;
        const ggml_tensor * t = opt_ctx->outputs;
        for (int depth = 0; t && !backend && depth < 8; ++depth) {
            for (int i = 0; i < GGML_MAX_SRC && !backend; ++i) {
                const ggml_tensor * src = t->src[i];
                if (!src || !src->buffer || ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                    continue;
                }
                const int n_backends = ggml_backend_sched_get_n_backends(opt_ctx->backend_sched);
                for (int ib = 0; ib < n_backends; ++ib) {
                    ggml_backend_t b = ggml_backend_sched_get_backend(opt_ctx->backend_sched, ib);
                    if (ggml_backend_supports_buft(b, ggml_backend_buffer_get_type(src->buffer))) {
                        backend = b;
                        break;
                    }
                }
            }
            t = t->src[0];
        }
        if (backend) {
            ggml_backend_sched_set_tensor_backend(opt_ctx->backend_sched, opt_ctx->labels, backend);

            // the loss, the accuracy counts and the gradient of the outputs read the dense outputs and labels: computed
            // anywhere else (with the layers on several GPUs the scheduler put them on the first one), each evaluation
            // copied outputs, labels and the outputs' gradient between the devices (3 x 508 MB for a vocabulary of
            // 248320 and 512 tokens). They go to the same backend, every node from these results back to the outputs
            // and the labels.
            std::vector<ggml_tensor *> stack = { opt_ctx->loss, opt_ctx->pred, opt_ctx->ncorrect, opt_ctx->nlabeled };
            if (graph->grads) {
                stack.push_back(ggml_graph_get_grad(graph, opt_ctx->outputs));
            }
            std::set<const ggml_tensor *> seen;
            while (!stack.empty()) {
                ggml_tensor * t = stack.back();
                stack.pop_back();
                if (!t || t == opt_ctx->outputs || t == opt_ctx->labels || t->op == GGML_OP_NONE || !seen.insert(t).second) {
                    continue;
                }
                ggml_backend_sched_set_tensor_backend(opt_ctx->backend_sched, t, backend);
                for (int i = 0; i < GGML_MAX_SRC; ++i) {
                    stack.push_back(t->src[i]);
                }
            }
        }
    }

    if (!ggml_backend_sched_alloc_graph(opt_ctx->backend_sched, opt_ctx->allocated_graph_copy)) {
        GGML_ABORT("ggml-opt: failed to allocate the training graph (out of memory?) - try a smaller context, "
                   "physical batch (-ub) or LoRA rank");
    }
    opt_ctx->allocated_graph = graph;

    opt_ctx->eval_ready = true;
}

void ggml_opt_eval(ggml_opt_context_t opt_ctx, ggml_opt_result_t result) {
    GGML_ASSERT(opt_ctx->eval_ready);
    if (!opt_ctx->state_pending.empty() && opt_ctx->has_momenta) {
        if (!ggml_opt_apply_state(opt_ctx, opt_ctx->state_pending.c_str())) {
            GGML_ABORT("failed to apply the optimizer state '%s'", opt_ctx->state_pending.c_str());
        }
        opt_ctx->state_pending.clear();
    }
    if (opt_ctx->allocated_graph == opt_ctx->gb_opt) {
        const ggml_opt_optimizer_params & opt_pars = opt_ctx->get_opt_pars(opt_ctx->get_opt_pars_ud);

        switch (opt_ctx->optimizer) {
            case GGML_OPT_OPTIMIZER_TYPE_ADAMW: {
                GGML_ASSERT(opt_pars.adamw.alpha > 0.0f);
                GGML_ASSERT(opt_pars.adamw.beta1 >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.beta1 <= 1.0f);
                GGML_ASSERT(opt_pars.adamw.beta2 >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.beta2 <= 1.0f);
                GGML_ASSERT(opt_pars.adamw.eps >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.wd >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.wd <= 1.0f);

                // beta1, beta2 after applying warmup
                const float beta1h = 1.0f / (1.0f - powf(opt_pars.adamw.beta1, opt_ctx->iter));
                const float beta2h = 1.0f / (1.0f - powf(opt_pars.adamw.beta2, opt_ctx->iter));

                float * adamw_par_data = ggml_get_data_f32(opt_ctx->opt_step_params);
                adamw_par_data[0] = opt_pars.adamw.alpha;
                adamw_par_data[1] = opt_pars.adamw.beta1;
                adamw_par_data[2] = opt_pars.adamw.beta2;
                adamw_par_data[3] = opt_pars.adamw.eps;
                adamw_par_data[4] = opt_pars.adamw.wd;
                adamw_par_data[5] = beta1h;
                adamw_par_data[6] = beta2h;
            } break;
            case GGML_OPT_OPTIMIZER_TYPE_SGD: {
                GGML_ASSERT(opt_pars.sgd.alpha > 0.0f);
                GGML_ASSERT(opt_pars.sgd.wd >= 0.0f);
                GGML_ASSERT(opt_pars.sgd.wd <= 1.0f);
                float * sgd = ggml_get_data_f32(opt_ctx->opt_step_params);
                sgd[0] = opt_pars.sgd.alpha;
                sgd[1] = opt_pars.sgd.wd;
            } break;
            default:
                GGML_ABORT("fatal error");
        }
    }

    ggml_backend_sched_graph_compute(opt_ctx->backend_sched, opt_ctx->allocated_graph_copy);
    if (opt_ctx->allocated_graph == opt_ctx->gb_opt && opt_ctx->grad_norm) {
        float norm;
        ggml_backend_tensor_get(opt_ctx->grad_norm, &norm, 0, sizeof(float));
        GGML_LOG_INFO("%s: step %" PRId64 " gradient norm %g\n", __func__, opt_ctx->iter, (double) norm);
        static const bool print_all = getenv("GGML_OPT_PRINT_GRAD_NORM")[0] == '2';
        if (print_all || !std::isfinite(norm) || norm > 1e3f) {
            // the parameters with the largest (or non-finite) gradients
            std::vector<std::pair<float, std::string>> sq_by_param;
            for (const auto & [name, s] : opt_ctx->grad_sq) {
                float sq;
                ggml_backend_tensor_get(s, &sq, 0, sizeof(float));
                sq_by_param.emplace_back(std::isfinite(sq) ? sq : INFINITY, name);
            }
            std::sort(sq_by_param.rbegin(), sq_by_param.rend());
            for (size_t i = 0; i < sq_by_param.size() && (print_all || i < 8); ++i) {
                GGML_LOG_INFO("%s:   gradient norm of %s: %g\n", __func__, sq_by_param[i].second.c_str(), sqrt((double) sq_by_param[i].first));
            }
        }
    }
    opt_ctx->iter += opt_ctx->allocated_graph == opt_ctx->gb_opt;
    opt_ctx->opt_i = (opt_ctx->opt_i + 1) % opt_ctx->opt_period;

    if (!opt_ctx->static_graphs) {
        opt_ctx->gf                   = nullptr;
        opt_ctx->gb_grad              = nullptr;
        opt_ctx->gb_opt               = nullptr;
        opt_ctx->allocated_graph      = nullptr;
        opt_ctx->allocated_graph_copy = nullptr;
    }

    opt_ctx->eval_ready = false;

    if (!result) {
        return;
    }

    if (result->ndata == 0) {
        result->loss_per_datapoint = opt_ctx->loss_per_datapoint;
        result->opt_period         = opt_ctx->opt_period;
    } else {
        GGML_ASSERT(result->loss_per_datapoint == opt_ctx->loss_per_datapoint);
        GGML_ASSERT(result->opt_period         == opt_ctx->opt_period);
    }

    const int64_t ndata = opt_ctx->outputs->ne[1];
    GGML_ASSERT(result->ndata == ndata*int64_t(result->loss.size()) && "varying batch size not supported");
    result->ndata += ndata;

    GGML_ASSERT(ggml_is_scalar(opt_ctx->loss));
    GGML_ASSERT(opt_ctx->loss->type == GGML_TYPE_F32);
    float loss;
    ggml_backend_tensor_get(opt_ctx->loss, &loss, 0, ggml_nbytes(opt_ctx->loss));
    result->loss.push_back(loss);

    if (opt_ctx->pred) {
        GGML_ASSERT(opt_ctx->pred->type == GGML_TYPE_I32);
        std::vector<int32_t> pred(ndata);
        ggml_backend_tensor_get(opt_ctx->pred, pred.data(), 0, ggml_nbytes(opt_ctx->pred));
        result->pred.insert(result->pred.end(), pred.begin(), pred.end());
    }

    if (!opt_ctx->ncorrect || result->ncorrect < 0) {
        result->ncorrect = -1;
        return;
    }

    GGML_ASSERT(ggml_is_scalar(opt_ctx->ncorrect) && ggml_is_scalar(opt_ctx->nlabeled));
    GGML_ASSERT(opt_ctx->ncorrect->type == GGML_TYPE_F32 && opt_ctx->nlabeled->type == GGML_TYPE_F32);
    float ncorrect;
    float nlabeled;
    ggml_backend_tensor_get(opt_ctx->ncorrect, &ncorrect, 0, sizeof(float));
    ggml_backend_tensor_get(opt_ctx->nlabeled, &nlabeled, 0, sizeof(float));
    result->ncorrect += llroundf(ncorrect);
    result->nlabeled += llroundf(nlabeled);
}

// ====== High-Level Functions ======

void ggml_opt_epoch(
        ggml_opt_context_t      opt_ctx,
        ggml_opt_dataset_t      dataset,
        ggml_opt_result_t       result_train,
        ggml_opt_result_t       result_eval,
        int64_t                 idata_split,
        ggml_opt_epoch_callback callback_train,
        ggml_opt_epoch_callback callback_eval) {
    GGML_ASSERT(ggml_opt_static_graphs(opt_ctx) && "ggml_opt_epoch requires static graphs");
    struct ggml_tensor * inputs = ggml_opt_inputs(opt_ctx);
    struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
    struct ggml_tensor * data   = ggml_opt_dataset_data(dataset);
    GGML_ASSERT(data->ne[0] == inputs->ne[0]);

    const int64_t ndata       =   data->ne[1];
    const int64_t ndata_batch = inputs->ne[1];

    GGML_ASSERT(data->ne[1] % inputs->ne[1] == 0);
    const int64_t nbatches = ndata/ndata_batch;

    idata_split = idata_split < 0 ? ndata : idata_split;
    GGML_ASSERT(idata_split % ndata_batch == 0);
    const int64_t ibatch_split = idata_split / ndata_batch;

    int64_t ibatch = 0;
    int64_t t_loop_start = ggml_time_us();
    for (; ibatch < ibatch_split; ++ibatch) {
        ggml_opt_alloc(opt_ctx, /*backward =*/ true);
        ggml_opt_dataset_get_batch(dataset, inputs, labels, ibatch);
        ggml_opt_eval(opt_ctx, result_train);
        if (callback_train) {
            callback_train(true, opt_ctx, dataset, result_train, ibatch+1, ibatch_split, t_loop_start);
        }
    }
    t_loop_start = ggml_time_us();
    for (; ibatch < nbatches; ++ibatch) {
        ggml_opt_alloc(opt_ctx, /*backward =*/ false);
        ggml_opt_dataset_get_batch(dataset, inputs, labels, ibatch);
        ggml_opt_eval(opt_ctx, result_eval);
        if (callback_eval) {
            callback_eval(false, opt_ctx, dataset, result_eval, ibatch+1-ibatch_split, nbatches-ibatch_split, t_loop_start);
        }
    }
}

void ggml_opt_epoch_callback_progress_bar(
        bool               train,
        ggml_opt_context_t opt_ctx,
        ggml_opt_dataset_t dataset,
        ggml_opt_result_t  result,
        int64_t            ibatch,
        int64_t            ibatch_max,
        int64_t            t_start_us) {
    fprintf(stderr, "%s[", train ? "train: " : "val:   ");

    // The progress bar consists of partially filled blocks, unicode has 8 separate fill levels.
    constexpr int64_t bar_length = 8;
    const int64_t ibatch8 = 8 * ibatch;
    for (int64_t j = 0; j < bar_length; ++j) {
        if        (ibatch_max * (8*j + 8) / bar_length < ibatch8) {
            fprintf(stderr, "\u2588"); // full block
        } else if (ibatch_max * (8*j + 7) / bar_length < ibatch8) {
            fprintf(stderr, "\u2589"); // 7/8 filled
        } else if (ibatch_max * (8*j + 6) / bar_length < ibatch8) {
            fprintf(stderr, "\u258A"); // 6/8 filled
        } else if (ibatch_max * (8*j + 5) / bar_length < ibatch8) {
            fprintf(stderr, "\u258B"); // 5/8 filled
        } else if (ibatch_max * (8*j + 4) / bar_length < ibatch8) {
            fprintf(stderr, "\u258C"); // 4/8 filled
        } else if (ibatch_max * (8*j + 3) / bar_length < ibatch8) {
            fprintf(stderr, "\u258D"); // 3/8 filled
        } else if (ibatch_max * (8*j + 2) / bar_length < ibatch8) {
            fprintf(stderr, "\u258E"); // 2/8 filled
        } else if (ibatch_max * (8*j + 1) / bar_length < ibatch8) {
            fprintf(stderr, "\u258F"); // 1/8 filled
        } else {
            fprintf(stderr, " ");
        }
    }

    const int64_t batch_size = ggml_opt_inputs(opt_ctx)->ne[1];
    const int64_t idata      = ibatch*batch_size;
    const int64_t idata_max  = ibatch_max*batch_size;

    double loss;
    double loss_unc;
    ggml_opt_result_loss(result, &loss, &loss_unc);

    double accuracy;
    double accuracy_unc;
    ggml_opt_result_accuracy(result, &accuracy, &accuracy_unc);

    const int64_t t_ibatch_us = ggml_time_us() - t_start_us;
    int64_t t_ibatch_s = t_ibatch_us / 1000000;
    const int64_t t_ibatch_h = t_ibatch_s / 3600;
    t_ibatch_s -= t_ibatch_h * 3600;
    const int64_t t_ibatch_m = t_ibatch_s / 60;
    t_ibatch_s -= t_ibatch_m * 60;

    const int64_t t_eta_us = t_ibatch_us * (ibatch_max - ibatch)/ibatch;
    int64_t t_eta_s = t_eta_us / 1000000;
    const int64_t t_eta_h = t_eta_s / 3600;
    t_eta_s -= t_eta_h * 3600;
    const int64_t t_eta_m = t_eta_s / 60;
    t_eta_s -= t_eta_m * 60;

    // GGML_OPT_LINE_PROGRESS=1 → newline per update (good for tee/pipe/log files).
    // Default keeps the original \r single-line behavior for interactive terminals.
    static int line_progress = -1;
    if (line_progress < 0) {
        const char * env = getenv("GGML_OPT_LINE_PROGRESS");
        line_progress = (env && env[0] && env[0] != '0') ? 1 : 0;
    }
    const char * eol = (line_progress || ibatch == ibatch_max) ? "\n" : "\r";
    fprintf(stderr, "] data=%07" PRId64 "/%07" PRId64 " loss=%.5lf±%.5lf acc=%.2lf±%.2lf%% "
            "t=%02" PRId64 ":%02" PRId64 ":%02" PRId64 " ETA=%02" PRId64 ":%02" PRId64 ":%02" PRId64 " %s",
            idata, idata_max, loss, loss_unc, 100.0*accuracy, 100.0*accuracy_unc,
            t_ibatch_h, t_ibatch_m, t_ibatch_s, t_eta_h, t_eta_m, t_eta_s, eol);
    fflush(stderr);

    GGML_UNUSED(dataset);
}

void ggml_opt_fit(
        ggml_backend_sched_t            backend_sched,
        ggml_context                  * ctx_compute,
        ggml_tensor                   * inputs,
        ggml_tensor                   * outputs,
        ggml_opt_dataset_t              dataset,
        enum ggml_opt_loss_type         loss_type,
        enum ggml_opt_optimizer_type    optimizer,
        ggml_opt_get_optimizer_params   get_opt_pars,
        int64_t                         nepoch,
        int64_t                         nbatch_logical,
        float                           val_split,
        bool                            silent) {
    ggml_time_init();
    const int64_t t_start_us = ggml_time_us();

    const int64_t ndata           = ggml_opt_dataset_data(dataset)->ne[1];
    const int64_t nbatch_physical = inputs->ne[1];
    GGML_ASSERT(ndata          % nbatch_logical  == 0);
    GGML_ASSERT(nbatch_logical % nbatch_physical == 0);

    const int64_t opt_period       = nbatch_logical / nbatch_physical;
    const int64_t nbatches_logical = ndata / nbatch_logical;

    GGML_ASSERT(val_split >= 0.0f);
    GGML_ASSERT(val_split <  1.0f);
    const int64_t ibatch_split = int64_t(((1.0f - val_split) * nbatches_logical)) * opt_period; // train <-> val split index (physical)
    const int64_t idata_split  = ibatch_split * nbatch_physical;

    int64_t epoch = 1;

    ggml_opt_params params = ggml_opt_default_params(backend_sched, loss_type);
    params.ctx_compute     = ctx_compute;
    params.inputs          = inputs;
    params.outputs         = outputs;
    params.opt_period      = opt_period;
    params.get_opt_pars    = get_opt_pars;
    params.get_opt_pars_ud = &epoch;
    params.optimizer       = optimizer;
    ggml_opt_context_t opt_ctx = ggml_opt_init(params);

    // Shuffling the data is generally useful but there is only a point if not all data is used in a single batch.
    if (nbatch_logical < ndata) {
        ggml_opt_dataset_shuffle(opt_ctx, dataset, -1); // Shuffle all data (train + validation).
    }

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_val   = ggml_opt_result_init();

    ggml_opt_epoch_callback epoch_callback = silent ? nullptr : ggml_opt_epoch_callback_progress_bar;

    for (; epoch <= nepoch; ++epoch) {
        if (nbatch_logical < idata_split) {
            ggml_opt_dataset_shuffle(opt_ctx, dataset, idata_split);
        }

        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_val);

        if (!silent) {
            fprintf(stderr, "%s: epoch %04" PRId64 "/%04" PRId64 ":\n", __func__, epoch, nepoch);
        }
        ggml_opt_epoch(opt_ctx, dataset, result_train, result_val, idata_split, epoch_callback, epoch_callback);
        if (!silent) {
            fprintf(stderr, "\n");
        }
    }

    if (!silent) {
        int64_t t_total_s = (ggml_time_us() - t_start_us) / 1000000;
        const int64_t t_total_h = t_total_s / 3600;
        t_total_s -= t_total_h * 3600;
        const int64_t t_total_m = t_total_s / 60;
        t_total_s -= t_total_m * 60;
        fprintf(stderr, "%s: training took %02" PRId64 ":%02" PRId64 ":%02" PRId64 "\n", __func__, t_total_h, t_total_m, t_total_s);
    }

    ggml_opt_free(opt_ctx);
    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_val);
}

enum ggml_opt_optimizer_type ggml_opt_context_optimizer_type(ggml_opt_context_t c) {
    return c->optimizer;
}

GGML_API const char * ggml_opt_optimizer_name(enum ggml_opt_optimizer_type o) {
    switch (o) {
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW:
            return "adamw";
        case GGML_OPT_OPTIMIZER_TYPE_SGD:
            return "sgd";
        default:
            return "undefined";
    };
}
