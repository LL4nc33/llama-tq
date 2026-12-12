#include "allreduce-host.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>

// host slots: [parity][device][max_ne] floats; two parities so that a device can write the next sum while
// another device may still read the previous one (it cannot be two sums behind: it raised the flag of the
// previous sum only after finishing the one before)
static constexpr int64_t ar_host_max_ne     = 4*1024*1024;
static constexpr int     ar_host_flag_stride = 32; // uint64 per flag, keeps flags of devices apart
// small sums (one or a few tokens) with two devices: every 8-byte word of the slot carries its own tag
// (ggml_cuda_allreduce_host, k_ar_host_ll2); slots of [parity][device][ar_host_ll_max_words] words
static constexpr int64_t ar_host_ll_max_ne    = 64*1024;
static constexpr int64_t ar_host_ll_max_words = ar_host_ll_max_ne; // one value per word with f32, two with bf16

struct ggml_cuda_allreduce_host_state {
    std::mutex mutex;
    bool       init_done = false;
    bool       usable    = false;
    bool       bf16      = false;
    float    * slots     = nullptr;
    uint64_t * flags     = nullptr;
    uint64_t   epoch     = 0;
    unsigned int * counters[GGML_CUDA_MAX_DEVICES] = {}; // per device: blocks done writing, [2..3] epoch ready
    float        * other[GGML_CUDA_MAX_DEVICES]    = {}; // per device: the other device's part (two devices)
    uint2        * ll_slots = nullptr; // tagged words for small sums, nullptr if not available
    int64_t        ll_max_ne = 0;      // larger sums take the flag protocol

    // large sums with two devices through the copy engines (ggml_cuda_allreduce_host): per device a staging buffer
    // for its own part, streams for the copy out and the copy in, and events that order them across the devices
    bool           ce        = false;
    int64_t        ce_min_ne = 0;
    void         * ce_own[GGML_CUDA_MAX_DEVICES]     = {};
    cudaStream_t   ce_out[GGML_CUDA_MAX_DEVICES]     = {};
    cudaStream_t   ce_in[GGML_CUDA_MAX_DEVICES]      = {};
    cudaEvent_t    ce_ready[GGML_CUDA_MAX_DEVICES]   = {};
    cudaEvent_t    ce_out_done[GGML_CUDA_MAX_DEVICES] = {};
    cudaEvent_t    ce_in_done[GGML_CUDA_MAX_DEVICES] = {};
};

static ggml_cuda_allreduce_host_state & ar_host_state() {
    static ggml_cuda_allreduce_host_state state;
    return state;
}

// One kernel per device: every thread copies its elements to this device's host slot, the last block to
// finish raises the device's flag, then every block waits for the flags of the other devices and adds their
// slots. Blocks that finished writing start reading while others still write, so on a slow link the two
// directions overlap. All blocks must be resident at once (the grid is kept below the SM capacity).
// slot values: f32, or bf16 to halve the traffic (then every device sums the rounded values of all devices,
// its own included, so the results stay identical across devices)
template <typename T> static __device__ __forceinline__ T    ar_host_to_slot(float x);
template <>           __device__ __forceinline__ float          ar_host_to_slot<float>(float x)          { return x; }
template <>           __device__ __forceinline__ unsigned short ar_host_to_slot<unsigned short>(float x) {
    return __bfloat16_as_ushort(__float2bfloat16(x));
}
static __device__ __forceinline__ float ar_host_from_slot(float x)          { return x; }
static __device__ __forceinline__ float ar_host_from_slot(unsigned short x) { return __bfloat162float(__ushort_as_bfloat16(x)); }

// 16 bytes of slot values: 4 f32 or 8 bf16 (two per 32-bit word, the lower index in the low half)
template <typename T> static __device__ __forceinline__ uint32_t ar_host_word(const float * x);
template <> __device__ __forceinline__ uint32_t ar_host_word<float>(const float * x) { return __float_as_uint(x[0]); }
template <> __device__ __forceinline__ uint32_t ar_host_word<unsigned short>(const float * x) {
    return (uint32_t) ar_host_to_slot<unsigned short>(x[0]) | ((uint32_t) ar_host_to_slot<unsigned short>(x[1]) << 16);
}
template <typename T> static __device__ __forceinline__ void ar_host_unword(uint32_t w, float * x);
template <> __device__ __forceinline__ void ar_host_unword<float>(uint32_t w, float * x) { x[0] = __uint_as_float(w); }
template <> __device__ __forceinline__ void ar_host_unword<unsigned short>(uint32_t w, float * x) {
    x[0] = ar_host_from_slot((unsigned short) (w & 0xFFFF));
    x[1] = ar_host_from_slot((unsigned short) (w >> 16));
}

template <typename T>
static __global__ void k_ar_host(float * __restrict__ data, T * __restrict__ slots, const int64_t slot_stride,
        uint64_t * flags, unsigned int * counter, const int dev, const int n_dev, const uint64_t epoch, const int64_t ne) {
    const int64_t i0     = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x*blockDim.x;

    T * own_slot = slots + dev*slot_stride;
    for (int64_t i = i0; i < ne; i += stride) {
        own_slot[i] = ar_host_to_slot<T>(data[i]);
    }

    __shared__ bool last;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(counter, 1u) == gridDim.x - 1;
    }
    __syncthreads();

    // only the last block polls the host flags (polling crosses the link); the others wait on device memory
    volatile uint64_t * vflags = flags;
    volatile unsigned long long * vready = (volatile unsigned long long *) (counter + 2);
    if (threadIdx.x == 0) {
        if (last) {
            *counter = 0; // the next sum on this stream starts after this kernel
            __threadfence_system();
            vflags[dev*ar_host_flag_stride] = epoch;
            for (int k = 0; k < n_dev; ++k) {
                if (k != dev) {
                    while (vflags[k*ar_host_flag_stride] < epoch) {
                    }
                }
            }
            __threadfence_system();
            *vready = epoch;
        } else {
            while (*vready < epoch) {
            }
        }
        __threadfence_system();
    }
    __syncthreads();

    for (int64_t i = i0; i < ne; i += stride) {
        const float own = ar_host_from_slot(ar_host_to_slot<T>(data[i]));
        float sum = 0.0f;
        for (int k = 0; k < n_dev; ++k) {
            // the slots change under the GPU's caches between sums: load without caching
            sum += k == dev ? own : ar_host_from_slot(__ldcv(slots + k*slot_stride + i));
        }
        data[i] = sum;
    }
}

// Two devices: writer blocks copy this device's part to its host slot while reader blocks wait for the other
// device's flag and copy its slot to a device buffer, so both directions of a slow link are busy at once.
// k_ar_host_add then adds the two (in the same rounding on both devices; a + b == b + a, so the results match).
// The slots are written and read in 16-byte groups (8 bf16 or 4 f32 values per thread): with one value per thread
// a warp moves 64 bytes per PCIe transaction, which reached 0.66 GB/s on a 1.6 GB/s link (RTX 2060, PCIe 2.0 x4).
template <typename T>
static __global__ void k_ar_host_xchg2(const float * __restrict__ data, T * __restrict__ slots, const int64_t slot_stride,
        float * __restrict__ other, uint64_t * flags, unsigned int * counter, const int dev, const int n_writers,
        const uint64_t epoch, const int64_t ne) {
    constexpr int n_vec = sizeof(uint4)/sizeof(T); // values per 16-byte group, the slots are 16-byte aligned
    const int64_t ng = ne / n_vec;                 // whole groups; the remaining values one per thread

    volatile uint64_t * vflags = flags;
    if ((int) blockIdx.x < n_writers) {
        T * own_slot = slots + dev*slot_stride;
        const int64_t stride = (int64_t) n_writers*blockDim.x;
        for (int64_t g = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; g < ng; g += stride) {
            const float * x = data + g*n_vec;
            constexpr int n_w = n_vec/4; // values per 32-bit word
            ((uint4 *) own_slot)[g] = make_uint4(ar_host_word<T>(x), ar_host_word<T>(x + n_w),
                                                 ar_host_word<T>(x + 2*n_w), ar_host_word<T>(x + 3*n_w));
        }
        for (int64_t i = ng*n_vec + (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < ne; i += stride) {
            own_slot[i] = ar_host_to_slot<T>(data[i]);
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0 && atomicAdd(counter, 1u) == (unsigned int) n_writers - 1) {
            *counter = 0; // the next sum on this stream starts after this kernel
            __threadfence_system();
            vflags[dev*ar_host_flag_stride] = epoch;
        }
        return;
    }

    // readers: the first one polls the other device's host flag, the others wait on device memory
    const int reader    = blockIdx.x - n_writers;
    const int n_readers = gridDim.x - n_writers;
    volatile unsigned long long * vready = (volatile unsigned long long *) (counter + 2);
    if (threadIdx.x == 0) {
        if (reader == 0) {
            while (vflags[(1 - dev)*ar_host_flag_stride] < epoch) {
            }
            __threadfence_system();
            *vready = epoch;
        } else {
            while (*vready < epoch) {
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    const T * other_slot = slots + (1 - dev)*slot_stride;
    const int64_t stride = (int64_t) n_readers*blockDim.x;
    for (int64_t g = (int64_t) reader*blockDim.x + threadIdx.x; g < ng; g += stride) {
        const uint4 w = __ldcv((const uint4 *) other_slot + g);
        float * x = other + g*n_vec;
        constexpr int n_w = n_vec/4;
        ar_host_unword<T>(w.x, x);
        ar_host_unword<T>(w.y, x + n_w);
        ar_host_unword<T>(w.z, x + 2*n_w);
        ar_host_unword<T>(w.w, x + 3*n_w);
    }
    for (int64_t i = ng*n_vec + (int64_t) reader*blockDim.x + threadIdx.x; i < ne; i += stride) {
        other[i] = ar_host_from_slot(__ldcv(other_slot + i));
    }
}

// Two devices, small sums: every 8-byte word written to the host slot carries the value(s) and the sum's tag,
// so a word that shows the tag is complete (8-byte stores reach the host memory whole). Each thread writes its
// words, then reads the other device's words until their tags match and adds them: no flags, counters, fences
// or second kernel, the latency is one write plus one read across the link. The slots of the previous sum with
// the same parity hold the tag of two sums ago, so a stale word is never taken. bf16: two values per word.
template <bool bf16>
static __global__ void k_ar_host_ll2(float * __restrict__ data, uint4 * own, const uint4 * other, const uint32_t tag,
        const int64_t ng) {
    constexpr int n_val = bf16 ? 4 : 2; // values per 16-byte group (two tagged words)
    const int64_t stride = (int64_t) gridDim.x*blockDim.x;
    const int64_t g0     = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;

    for (int64_t g = g0; g < ng; g += stride) {
        const float * x = data + g*n_val;
        uint32_t w0, w1;
        if constexpr (bf16) {
            w0 = ar_host_word<unsigned short>(x);
            w1 = ar_host_word<unsigned short>(x + 2);
        } else {
            w0 = __float_as_uint(x[0]);
            w1 = __float_as_uint(x[1]);
        }
        asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(own + g), "r"(w0), "r"(tag), "r"(w1), "r"(tag) : "memory");
    }
    for (int64_t g = g0; g < ng; g += stride) {
        uint32_t r0, t0, r1, t1;
        do {
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(t0), "=r"(r1), "=r"(t1) : "l"(other + g) : "memory");
        } while (t0 != tag || t1 != tag);
        float * x = data + g*n_val;
        if constexpr (bf16) {
            float o[4];
            ar_host_unword<unsigned short>(r0, o);
            ar_host_unword<unsigned short>(r1, o + 2);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j] = ar_host_from_slot(ar_host_to_slot<unsigned short>(x[j])) + o[j];
            }
        } else {
            x[0] += __uint_as_float(r0);
            x[1] += __uint_as_float(r1);
        }
    }
}

// this device's part in the slot format, for the copy engines
template <typename T>
static __global__ void k_ar_host_pack(const float * __restrict__ data, T * __restrict__ out, const int64_t ne) {
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < ne; i += (int64_t) gridDim.x*blockDim.x) {
        out[i] = ar_host_to_slot<T>(data[i]);
    }
}

// the sum: this device's part rounded like the other's plus the other's part (still in the slot format)
template <typename T>
static __global__ void k_ar_host_add_packed(float * __restrict__ data, const T * __restrict__ other, const int64_t ne) {
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < ne; i += (int64_t) gridDim.x*blockDim.x) {
        data[i] = ar_host_from_slot(ar_host_to_slot<T>(data[i])) + ar_host_from_slot(other[i]);
    }
}

template <typename T>
static __global__ void k_ar_host_add(float * __restrict__ data, const float * __restrict__ other, const int64_t ne) {
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < ne; i += (int64_t) gridDim.x*blockDim.x) {
        data[i] = ar_host_from_slot(ar_host_to_slot<T>(data[i])) + other[i];
    }
}

// device buffers are created on first use, when the compute buffers may already fill the device: a failure must not
// abort, the caller then takes another path
static bool ar_host_malloc(void ** ptr, size_t size) {
    if (*ptr != nullptr) {
        return true;
    }
    if (cudaMalloc(ptr, size) != cudaSuccess) {
        (void) cudaGetLastError();
        *ptr = nullptr;
        return false;
    }
    return true;
}

static bool ar_host_ce_create(ggml_cuda_allreduce_host_state & st, int d) {
    if (!ar_host_malloc(&st.ce_own[d], ar_host_max_ne*sizeof(float))) {
        return false;
    }
    bool ok = true;
    if (st.ce_out[d] == nullptr) {
        ok = ok && cudaStreamCreateWithFlags(&st.ce_out[d], cudaStreamNonBlocking) == cudaSuccess;
    }
    if (st.ce_in[d] == nullptr) {
        ok = ok && cudaStreamCreateWithFlags(&st.ce_in[d], cudaStreamNonBlocking) == cudaSuccess;
    }
    for (cudaEvent_t * ev : { &st.ce_ready[d], &st.ce_out_done[d], &st.ce_in_done[d] }) {
        if (*ev == nullptr) {
            ok = ok && cudaEventCreateWithFlags(ev, cudaEventDisableTiming) == cudaSuccess;
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
    }
    return ok;
}

bool ggml_cuda_allreduce_host(ggml_backend_t * backends, ggml_tensor ** tensors, size_t n_backends) {
    if (n_backends < 2 || n_backends > GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const int64_t ne = ggml_nelements(tensors[0]);
    if (ne > ar_host_max_ne) {
        return false;
    }
    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i]->type != GGML_TYPE_F32 || ggml_nelements(tensors[i]) != ne || !ggml_is_contiguously_allocated(tensors[i])) {
            return false;
        }
    }
    if (ne == 0) {
        return true;
    }

    ggml_cuda_allreduce_host_state & st = ar_host_state();
    std::lock_guard<std::mutex> lock(st.mutex);

    if (!st.init_done) {
        st.init_done = true;
        const char * env = getenv("GGML_CUDA_HOST_ALLREDUCE");
        if (env && atoi(env) == 0) {
            return false;
        }
        const size_t n_slots = 2*GGML_CUDA_MAX_DEVICES;
        if (cudaHostAlloc((void **) &st.slots, n_slots*ar_host_max_ne*sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void **) &st.flags, GGML_CUDA_MAX_DEVICES*ar_host_flag_stride*sizeof(uint64_t),
                cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: cannot allocate mapped host memory, using the copy fallback\n", __func__);
            return false;
        }
        // bf16 by default, as NCCL is used for large sums: the reductions then differ from f32 sums by less than the
        // summation order of the split does (GGML_CUDA_HOST_ALLREDUCE_BF16=0: f32)
        const char * env_bf16 = getenv("GGML_CUDA_HOST_ALLREDUCE_BF16");
        st.bf16 = !(env_bf16 && atoi(env_bf16) == 0);
        memset(st.flags, 0, GGML_CUDA_MAX_DEVICES*ar_host_flag_stride*sizeof(uint64_t));
        const char * env_ll = getenv("GGML_CUDA_HOST_ALLREDUCE_LL");
        if (!(env_ll && atoi(env_ll) == 0)) {
            const size_t ll_size = 2*GGML_CUDA_MAX_DEVICES*ar_host_ll_max_words*sizeof(uint2);
            if (cudaHostAlloc((void **) &st.ll_slots, ll_size, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                memset(st.ll_slots, 0, ll_size); // tag 0 is never used
                st.ll_max_ne = env_ll && atoi(env_ll) > 1 ? std::min<int64_t>(atoi(env_ll), ar_host_ll_max_ne) : 32*1024;
            } else {
                (void) cudaGetLastError();
                st.ll_slots = nullptr;
            }
        }
        const char * env_ce = getenv("GGML_CUDA_HOST_ALLREDUCE_CE");
        st.ce        = !(env_ce && atoi(env_ce) == 0);
        st.ce_min_ne = env_ce && atoi(env_ce) > 1 ? atoi(env_ce) : 256*1024;
        st.usable = true;
        GGML_LOG_INFO("%s: summing partial results across GPUs through mapped host memory%s\n", __func__,
            st.bf16 ? " (bf16 transfer)" : "");
    }
    if (!st.usable) {
        return false;
    }

    const uint64_t epoch  = ++st.epoch;
    float *        slots  = st.slots + (epoch % 2)*GGML_CUDA_MAX_DEVICES*ar_host_max_ne;
    const int      n_dev  = (int) n_backends;
    const int      block  = 256;
    const int      blocks = (int) std::min<int64_t>((ne + block - 1)/block, 64);

    // large sums of two devices: copy engines, which keep both directions of a slow link busy (not inside a graph
    // capture, where the cross-device events would not be ordered as queued here)
    bool use_ce = st.ce && n_dev == 2 && ne >= st.ce_min_ne;
    for (int i = 0; i < n_dev && use_ce; ++i) {
        ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backends[i]->context;
        ggml_cuda_set_device(ctx->device);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx->stream(), &capture));
        use_ce = capture == cudaStreamCaptureStatusNone;
    }

    // every buffer of every device before anything is queued: a device must not wait for one that never sends
    const int  n_val_ll = st.bf16 ? 4 : 2;
    const bool use_ll   = n_dev == 2 && !use_ce && st.ll_slots != nullptr && ne <= st.ll_max_ne && ne % n_val_ll == 0;
    for (int i = 0; i < n_dev; ++i) {
        const int d = ((ggml_backend_cuda_context *) backends[i]->context)->device;
        ggml_cuda_set_device(d);
        if (use_ce && !(ar_host_ce_create(st, d) && ar_host_malloc((void **) &st.other[d], ar_host_max_ne*sizeof(float)))) {
            GGML_LOG_WARN("%s: not enough device memory for the copy engine buffers, large sums take the flag protocol\n", __func__);
            st.ce  = false;
            use_ce = false;
        }
    }
    for (int i = 0; i < n_dev; ++i) {
        const int d = ((ggml_backend_cuda_context *) backends[i]->context)->device;
        ggml_cuda_set_device(d);
        const bool had_counters = st.counters[d] != nullptr;
        bool ok = ar_host_malloc((void **) &st.counters[d], 4*sizeof(unsigned int));
        if (ok && !had_counters) {
            CUDA_CHECK(cudaMemset(st.counters[d], 0, 4*sizeof(unsigned int)));
        }
        if (ok && n_dev == 2 && !use_ll) {
            ok = ar_host_malloc((void **) &st.other[d], ar_host_max_ne*sizeof(float));
        }
        if (!ok) {
            GGML_LOG_WARN("%s: not enough device memory for the host reduction buffers\n", __func__);
            return false;
        }
    }

    for (int i = 0; i < n_dev; ++i) {
        ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backends[i]->context;
        ggml_cuda_set_device(ctx->device);
        if (use_ce) {
            // the copies are queued in a second pass, once both devices recorded their copy out
            const size_t ts = st.bf16 ? sizeof(unsigned short) : sizeof(float);
            char * slot = (char *) slots + i*ar_host_max_ne*sizeof(float);
            if (st.bf16) {
                k_ar_host_pack<unsigned short><<<blocks, block, 0, ctx->stream()>>>((const float *) tensors[i]->data, (unsigned short *) st.ce_own[ctx->device], ne);
            } else {
                k_ar_host_pack<float><<<blocks, block, 0, ctx->stream()>>>((const float *) tensors[i]->data, (float *) st.ce_own[ctx->device], ne);
            }
            CUDA_CHECK(cudaEventRecord(st.ce_ready[ctx->device], ctx->stream()));
            CUDA_CHECK(cudaStreamWaitEvent(st.ce_out[ctx->device], st.ce_ready[ctx->device]));
            CUDA_CHECK(cudaMemcpyAsync(slot, st.ce_own[ctx->device], ne*ts, cudaMemcpyDeviceToHost, st.ce_out[ctx->device]));
            CUDA_CHECK(cudaEventRecord(st.ce_out_done[ctx->device], st.ce_out[ctx->device]));
        } else if (use_ll) {
            uint2 * ll = st.ll_slots + (epoch % 2)*GGML_CUDA_MAX_DEVICES*ar_host_ll_max_words;
            uint4 * own   = (uint4 *) (ll + i*ar_host_ll_max_words);
            uint4 * other = (uint4 *) (ll + (1 - i)*ar_host_ll_max_words);
            const int64_t ng = ne / n_val_ll;
            const int     nb = (int) std::min<int64_t>((ng + block - 1)/block, 32);
            const uint32_t tag = (uint32_t) epoch != 0 ? (uint32_t) epoch : 1;
            if (st.bf16) {
                k_ar_host_ll2<true><<<nb, block, 0, ctx->stream()>>>((float *) tensors[i]->data, own, other, tag, ng);
            } else {
                k_ar_host_ll2<false><<<nb, block, 0, ctx->stream()>>>((float *) tensors[i]->data, own, other, tag, ng);
            }
        } else if (n_dev == 2) {
            // writer and reader blocks: one 16-byte group of the slot per thread
            const int64_t n_vec  = st.bf16 ? 8 : 4;
            const int     n_half = (int) std::max<int64_t>(1, std::min<int64_t>((ne/n_vec + block - 1)/block, 32));
            float * data = (float *) tensors[i]->data;
            if (st.bf16) {
                k_ar_host_xchg2<<<2*n_half, block, 0, ctx->stream()>>>(data, (unsigned short *) slots, ar_host_max_ne,
                    st.other[ctx->device], st.flags, st.counters[ctx->device], i, n_half, epoch, ne);
                k_ar_host_add<unsigned short><<<blocks, block, 0, ctx->stream()>>>(data, st.other[ctx->device], ne);
            } else {
                k_ar_host_xchg2<<<2*n_half, block, 0, ctx->stream()>>>(data, slots, ar_host_max_ne,
                    st.other[ctx->device], st.flags, st.counters[ctx->device], i, n_half, epoch, ne);
                k_ar_host_add<float><<<blocks, block, 0, ctx->stream()>>>(data, st.other[ctx->device], ne);
            }
        } else if (st.bf16) {
            k_ar_host<<<blocks, block, 0, ctx->stream()>>>((float *) tensors[i]->data, (unsigned short *) slots, ar_host_max_ne,
                st.flags, st.counters[ctx->device], i, n_dev, epoch, ne);
        } else {
            k_ar_host<<<blocks, block, 0, ctx->stream()>>>((float *) tensors[i]->data, slots, ar_host_max_ne,
                st.flags, st.counters[ctx->device], i, n_dev, epoch, ne);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    if (use_ce) {
        // second pass: each device copies the other's part in once that part is out, then adds it
        const size_t ts = st.bf16 ? sizeof(unsigned short) : sizeof(float);
        for (int i = 0; i < n_dev; ++i) {
            ggml_backend_cuda_context * ctx   = (ggml_backend_cuda_context *) backends[i]->context;
            ggml_backend_cuda_context * other = (ggml_backend_cuda_context *) backends[1 - i]->context;
            const int d = ctx->device;
            ggml_cuda_set_device(d);
            const char * slot_other = (const char *) slots + (1 - i)*ar_host_max_ne*sizeof(float);
            // the copy in overwrites the buffer the previous sum added from: after this device's work up to this sum
            // (ce_ready); the next sum's pack overwrites the staging buffer: after this copy out (ce_out_done)
            CUDA_CHECK(cudaStreamWaitEvent(st.ce_in[d], st.ce_ready[d]));
            CUDA_CHECK(cudaStreamWaitEvent(st.ce_in[d], st.ce_out_done[other->device]));
            CUDA_CHECK(cudaMemcpyAsync(st.other[d], slot_other, ne*ts, cudaMemcpyHostToDevice, st.ce_in[d]));
            CUDA_CHECK(cudaEventRecord(st.ce_in_done[d], st.ce_in[d]));
            CUDA_CHECK(cudaStreamWaitEvent(ctx->stream(), st.ce_in_done[d]));
            CUDA_CHECK(cudaStreamWaitEvent(ctx->stream(), st.ce_out_done[d]));
            if (st.bf16) {
                k_ar_host_add_packed<unsigned short><<<blocks, block, 0, ctx->stream()>>>((float *) tensors[i]->data, (const unsigned short *) st.other[d], ne);
            } else {
                k_ar_host_add_packed<float><<<blocks, block, 0, ctx->stream()>>>((float *) tensors[i]->data, (const float *) st.other[d], ne);
            }
            CUDA_CHECK(cudaGetLastError());
        }
    }
    return true;
}
