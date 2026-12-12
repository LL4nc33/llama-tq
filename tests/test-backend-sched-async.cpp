// Checks that the backend scheduler does not read host memory after ggml_backend_sched_graph_compute_async returns:
// user inputs, and the results of CPU splits, which the next graph overwrites.
//
// The device under test queues every operation (async copies, graph computes) and runs them only when it is
// synchronized or an event of it is waited on, like a GPU that is still busy with earlier work.
// A copy that reads host memory after compute_async has returned therefore reads what was written afterwards.

#include <ggml-alloc.h>
#include <ggml-backend-impl.h>
#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml-cpu.h>
#include <ggml-impl.h>
#include <ggml.h>

#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <vector>

struct deferred_context {
    bool fast_async_host_input = false;

    ggml_backend_t cpu = nullptr; // computes the queued graphs

    std::deque<std::function<void()>> queue;
    uint64_t n_submitted = 0;
    uint64_t n_done      = 0;
    int      n_async_set = 0;
    int      n_async_cpy = 0;

    ggml_backend_buffer_type buft{};
    ggml_backend_buffer_i    buffer_iface{};
    ggml_backend_device      device{};
    ggml_backend             backend{};

    void submit(std::function<void()> op) {
        queue.push_back(std::move(op));
        n_submitted++;
    }

    void run_until(uint64_t seq) {
        while (n_done < seq) {
            queue.front()();
            queue.pop_front();
            n_done++;
        }
    }
};

struct deferred_event {
    deferred_context * ctx = nullptr;
    uint64_t           seq = 0;
};

static deferred_context * get_ctx(ggml_backend_t backend) {
    return (deferred_context *) backend->context;
}

// buffer: plain host memory that the CPU backend can compute on, but a different buffer type than the CPU backend

static void deferred_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    delete[] (uint8_t *) buffer->context;
}

static void * deferred_buffer_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

static void deferred_buffer_memset_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    memset((uint8_t *) tensor->data + offset, value, size);
}

static void deferred_buffer_set_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    memcpy((uint8_t *) tensor->data + offset, data, size);
}

static void deferred_buffer_get_tensor(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    memcpy(data, (const uint8_t *) tensor->data + offset, size);
}

static void deferred_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    memset(buffer->context, value, buffer->size);
}

static const char * deferred_buft_get_name(ggml_backend_buffer_type_t) {
    return "deferred";
}

static ggml_backend_buffer_t deferred_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    deferred_context * ctx = (deferred_context *) buft->context;
    return ggml_backend_buffer_init(buft, ctx->buffer_iface, new uint8_t[size], size);
}

static size_t deferred_buft_get_alignment(ggml_backend_buffer_type_t) {
    return alignof(std::max_align_t); // the alignment of new[]
}

// device

static const char * deferred_device_get_name(ggml_backend_dev_t) {
    return "deferred";
}

static void deferred_device_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free  = 0;
    *total = 0;
}

static enum ggml_backend_dev_type deferred_device_get_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void deferred_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    const deferred_context * ctx = (const deferred_context *) dev->context;
    props->name                       = deferred_device_get_name(dev);
    props->description                = deferred_device_get_name(dev);
    props->type                       = deferred_device_get_type(dev);
    props->caps.async                 = true;
    props->caps.events                = true;
    props->caps.fast_async_host_input = ctx->fast_async_host_input;
}

static bool deferred_device_supports_op(ggml_backend_dev_t, const ggml_tensor *) {
    return true;
}

static bool deferred_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft->context == dev->context;
}

static ggml_backend_event_t deferred_device_event_new(ggml_backend_dev_t dev) {
    return new ggml_backend_event { dev, new deferred_event };
}

static void deferred_device_event_free(ggml_backend_dev_t, ggml_backend_event_t event) {
    delete (deferred_event *) event->context;
    delete event;
}

static void deferred_device_event_synchronize(ggml_backend_dev_t, ggml_backend_event_t event) {
    const deferred_event * ev = (const deferred_event *) event->context;
    if (ev->ctx != nullptr) {
        ev->ctx->run_until(ev->seq);
    }
}

// backend: a single in-order stream

static const char * deferred_backend_get_name(ggml_backend_t) {
    return "deferred";
}

static void deferred_backend_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    deferred_context * ctx = get_ctx(backend);
    ctx->n_async_set++;
    ctx->submit([=]() { memcpy((uint8_t *) tensor->data + offset, data, size); });
}

static void deferred_backend_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    get_ctx(backend)->submit([=]() { memcpy(data, (const uint8_t *) tensor->data + offset, size); });
}

// like a GPU that reads pinned host memory: the copy reads the source only when it runs
static bool deferred_backend_cpy_tensor_async(ggml_backend_t, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    if (src->buffer == nullptr || !ggml_backend_buffer_is_host(src->buffer)) {
        return false;
    }
    deferred_context * ctx = get_ctx(backend_dst);
    ctx->n_async_cpy++;
    const size_t size = ggml_nbytes(src);
    ctx->submit([=]() { memcpy(dst->data, src->data, size); });
    return true;
}

static void deferred_backend_synchronize(ggml_backend_t backend) {
    deferred_context * ctx = get_ctx(backend);
    ctx->run_until(ctx->n_submitted);
}

static enum ggml_status deferred_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    deferred_context * ctx = get_ctx(backend);
    ggml_cgraph graph = *cgraph; // the nodes stay valid in the scheduler until it splits a new graph
    ctx->submit([ctx, graph]() mutable { GGML_ASSERT(ggml_backend_graph_compute(ctx->cpu, &graph) == GGML_STATUS_SUCCESS); });
    return GGML_STATUS_SUCCESS;
}

static void deferred_backend_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    deferred_context * ctx = get_ctx(backend);
    deferred_event   * ev  = (deferred_event *) event->context;
    ev->ctx = ctx;
    ev->seq = ctx->n_submitted;
}

static void deferred_backend_event_wait(ggml_backend_t, ggml_backend_event_t) {
    // a single in-order stream waits for its own events implicitly
}

static void deferred_init(deferred_context & ctx, bool fast_async_host_input) {
    ctx.fast_async_host_input = fast_async_host_input;
    ctx.cpu = ggml_backend_cpu_init();
    GGML_ASSERT(ctx.cpu != nullptr);

    ctx.buffer_iface.free_buffer   = deferred_buffer_free_buffer;
    ctx.buffer_iface.get_base      = deferred_buffer_get_base;
    ctx.buffer_iface.memset_tensor = deferred_buffer_memset_tensor;
    ctx.buffer_iface.set_tensor    = deferred_buffer_set_tensor;
    ctx.buffer_iface.get_tensor    = deferred_buffer_get_tensor;
    ctx.buffer_iface.clear         = deferred_buffer_clear;

    ctx.buft.iface.get_name      = deferred_buft_get_name;
    ctx.buft.iface.alloc_buffer  = deferred_buft_alloc_buffer;
    ctx.buft.iface.get_alignment = deferred_buft_get_alignment;
    ctx.buft.device              = &ctx.device;
    ctx.buft.context             = &ctx;

    ctx.device.iface.get_name          = deferred_device_get_name;
    ctx.device.iface.get_description   = deferred_device_get_name;
    ctx.device.iface.get_memory        = deferred_device_get_memory;
    ctx.device.iface.get_type          = deferred_device_get_type;
    ctx.device.iface.get_props         = deferred_device_get_props;
    ctx.device.iface.supports_op       = deferred_device_supports_op;
    ctx.device.iface.supports_buft     = deferred_device_supports_buft;
    ctx.device.iface.event_new         = deferred_device_event_new;
    ctx.device.iface.event_free        = deferred_device_event_free;
    ctx.device.iface.event_synchronize = deferred_device_event_synchronize;
    ctx.device.context                 = &ctx;

    ctx.backend.iface.get_name         = deferred_backend_get_name;
    ctx.backend.iface.set_tensor_async = deferred_backend_set_tensor_async;
    ctx.backend.iface.get_tensor_async = deferred_backend_get_tensor_async;
    ctx.backend.iface.cpy_tensor_async = deferred_backend_cpy_tensor_async;
    ctx.backend.iface.synchronize      = deferred_backend_synchronize;
    ctx.backend.iface.graph_compute    = deferred_backend_graph_compute;
    ctx.backend.iface.event_record     = deferred_backend_event_record;
    ctx.backend.iface.event_wait       = deferred_backend_event_wait;
    ctx.backend.device                 = &ctx.device;
    ctx.backend.context                = &ctx;
}

// The graph out = (zero + one) + in runs on the deferred device and is computed twice without synchronizing,
// with in = {1} and in = {2}. The input is overwritten with {100} right after the second compute_async returns.
// The correct result is {3}, {101} means that the copy of the input read it after compute_async returned.
static bool test_user_input_overwrite_after_async(bool fast_async_host_input, bool parallel, int64_t tensor_len) {
    deferred_context dev;
    deferred_init(dev, fast_async_host_input);
    ggml_backend_ptr cpu(ggml_backend_cpu_init());

    ggml_backend_t backends[2] = { &dev.backend, cpu.get() };
    ggml_backend_buffer_type_t bufts[2] = { &dev.buft, ggml_backend_get_default_buffer_type(cpu.get()) };

    const size_t graph_size = 16;
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, graph_size, parallel, false));

    ggml_init_params params = {
        /*.mem_size   =*/ 16*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_consts(ggml_init(params));
    ggml_context_ptr ctx_input (ggml_init(params));
    ggml_context_ptr ctx       (ggml_init(params));

    ggml_tensor * zero = ggml_new_tensor_1d(ctx_consts.get(), GGML_TYPE_F32, tensor_len);
    ggml_tensor * one  = ggml_new_tensor_1d(ctx_consts.get(), GGML_TYPE_F32, tensor_len);
    ggml_backend_buffer_ptr buf_consts(ggml_backend_alloc_ctx_tensors_from_buft(ctx_consts.get(), &dev.buft));
    GGML_ASSERT(buf_consts != nullptr);

    std::vector<float> data(tensor_len, 0.0f);
    ggml_backend_tensor_set(zero, data.data(), 0, ggml_nbytes(zero));
    std::fill(data.begin(), data.end(), 1.0f);
    ggml_backend_tensor_set(one, data.data(), 0, ggml_nbytes(one));

    ggml_tensor * in = ggml_new_tensor_1d(ctx_input.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_input(in);
    ggml_backend_buffer_ptr buf_input(ggml_backend_alloc_ctx_tensors_from_buft(ctx_input.get(), bufts[1]));
    GGML_ASSERT(buf_input != nullptr);

    ggml_tensor * sum = ggml_add(ctx.get(), zero, one);
    ggml_tensor * out = ggml_add(ctx.get(), sum, in);
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), graph_size, false);
    ggml_build_forward_expand(gf, out);

    ggml_backend_sched_set_tensor_backend(sched.get(), sum, &dev.backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), out, &dev.backend);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));

    for (float value : { 1.0f, 2.0f }) {
        std::fill(data.begin(), data.end(), value);
        ggml_backend_tensor_set(in, data.data(), 0, ggml_nbytes(in));
        GGML_ASSERT(ggml_backend_sched_graph_compute_async(sched.get(), gf) == GGML_STATUS_SUCCESS);
    }

    std::fill(data.begin(), data.end(), 100.0f);
    ggml_backend_tensor_set(in, data.data(), 0, ggml_nbytes(in));

    ggml_backend_sched_synchronize(sched.get());
    ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));

    bool ok = true;
    for (int64_t i = 0; i < tensor_len; i++) {
        if (data[i] != 3.0f) {
            printf("    out[%" PRId64 "] = %f, expected 3.000000\n", i, data[i]);
            ok = false;
            break;
        }
    }

    // the async host input path is taken only for devices with the cap and without pipeline parallelism
    const bool expect_async_set = fast_async_host_input && !parallel;
    if ((dev.n_async_set > 0) != expect_async_set) {
        printf("    %d async input copies, expected %s\n", dev.n_async_set, expect_async_set ? "some" : "none");
        ok = false;
    }

    sched.reset();
    ggml_backend_free(dev.cpu);
    return ok;
}

// The graph out = (zero + one) + 10*in computes 10*in on the CPU backend and the rest on the deferred device, which
// copies the CPU result asynchronously. It is computed twice without synchronizing, with in = {1} and in = {2}, and the
// first result is read asynchronously. The second compute overwrites the CPU result: the first result must be {11},
// {21} means that its copy read the CPU result after compute_async returned.
static bool test_cpu_split_result_overwrite_after_async(bool fast_async_host_input, bool parallel, int64_t tensor_len) {
    deferred_context dev;
    deferred_init(dev, fast_async_host_input);
    ggml_backend_ptr cpu(ggml_backend_cpu_init());

    ggml_backend_t backends[2] = { &dev.backend, cpu.get() };
    ggml_backend_buffer_type_t bufts[2] = { &dev.buft, ggml_backend_get_default_buffer_type(cpu.get()) };

    const size_t graph_size = 16;
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, graph_size, parallel, false));

    ggml_init_params params = {
        /*.mem_size   =*/ 16*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_consts(ggml_init(params));
    ggml_context_ptr ctx_input (ggml_init(params));
    ggml_context_ptr ctx       (ggml_init(params));

    ggml_tensor * zero = ggml_new_tensor_1d(ctx_consts.get(), GGML_TYPE_F32, tensor_len);
    ggml_tensor * one  = ggml_new_tensor_1d(ctx_consts.get(), GGML_TYPE_F32, tensor_len);
    ggml_backend_buffer_ptr buf_consts(ggml_backend_alloc_ctx_tensors_from_buft(ctx_consts.get(), &dev.buft));
    GGML_ASSERT(buf_consts != nullptr);

    std::vector<float> data(tensor_len, 0.0f);
    ggml_backend_tensor_set(zero, data.data(), 0, ggml_nbytes(zero));
    std::fill(data.begin(), data.end(), 1.0f);
    ggml_backend_tensor_set(one, data.data(), 0, ggml_nbytes(one));

    ggml_tensor * in = ggml_new_tensor_1d(ctx_input.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_input(in);
    ggml_backend_buffer_ptr buf_input(ggml_backend_alloc_ctx_tensors_from_buft(ctx_input.get(), bufts[1]));
    GGML_ASSERT(buf_input != nullptr);

    ggml_tensor * scaled = ggml_scale(ctx.get(), in, 10.0f);
    ggml_tensor * sum    = ggml_add(ctx.get(), zero, one);
    ggml_tensor * out    = ggml_add(ctx.get(), sum, scaled);
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), graph_size, false);
    ggml_build_forward_expand(gf, out);

    ggml_backend_sched_set_tensor_backend(sched.get(), scaled, cpu.get());
    ggml_backend_sched_set_tensor_backend(sched.get(), sum, &dev.backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), out, &dev.backend);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));

    std::vector<float> first(tensor_len, 0.0f);
    for (float value : { 1.0f, 2.0f }) {
        std::fill(data.begin(), data.end(), value);
        ggml_backend_tensor_set(in, data.data(), 0, ggml_nbytes(in));
        GGML_ASSERT(ggml_backend_sched_graph_compute_async(sched.get(), gf) == GGML_STATUS_SUCCESS);
        if (value == 1.0f) {
            ggml_backend_tensor_get_async(&dev.backend, out, first.data(), 0, ggml_nbytes(out));
        }
    }

    ggml_backend_sched_synchronize(sched.get());
    ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));

    bool ok = true;
    for (int64_t i = 0; i < tensor_len; i++) {
        if (first[i] != 11.0f || data[i] != 21.0f) {
            printf("    out[%" PRId64 "] = %f and %f, expected 11.000000 and 21.000000\n", i, first[i], data[i]);
            ok = false;
            break;
        }
    }

    sched.reset();
    ggml_backend_free(dev.cpu);
    return ok;
}

int main() {
    int n_pass = 0;
    int n_fail = 0;
    for (bool fast_async_host_input : { false, true }) {
        for (bool parallel : { false, true }) {
            for (int64_t tensor_len : { 2, 4096 }) {
                const bool ok = test_user_input_overwrite_after_async(fast_async_host_input, parallel, tensor_len);
                printf("test_user_input_overwrite_after_async fast_async_host_input = %d, parallel = %d, tensor_len = %4" PRId64 ": %s\n",
                        fast_async_host_input, parallel, tensor_len, ok ? "OK" : "FAIL");
                (ok ? n_pass : n_fail)++;
            }
        }
    }
    for (bool fast_async_host_input : { false, true }) {
        for (bool parallel : { false, true }) {
            for (int64_t tensor_len : { 2, 4096 }) {
                const bool ok = test_cpu_split_result_overwrite_after_async(fast_async_host_input, parallel, tensor_len);
                printf("test_cpu_split_result_overwrite_after_async fast_async_host_input = %d, parallel = %d, tensor_len = %4" PRId64 ": %s\n",
                        fast_async_host_input, parallel, tensor_len, ok ? "OK" : "FAIL");
                (ok ? n_pass : n_fail)++;
            }
        }
    }
    printf("%d/%d tests passed\n", n_pass, n_pass + n_fail);
    return n_fail == 0 ? 0 : 1;
}
