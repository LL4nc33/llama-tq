#pragma once

#include "common.cuh"

// Quantized mat-vec inputs kept for later mat-vecs of the same graph that read the same input (the q, k and v
// projections of one hidden state, for example): ggml_cuda_mul_mat_vec_q quantizes such an input once. A slot is
// dropped as soon as a node writes into its input's memory; all of them at the start of each graph evaluation.
struct ggml_cuda_q8_reuse {
    static constexpr int    n_slots   = 4;
    static constexpr size_t slot_size = 1u << 20; // bytes of q8_1 data per slot

    struct slot {
        const char * src = nullptr; // first byte of the quantized input, nullptr if the slot is free
        size_t       src_size = 0;  // bytes the input spans
        int64_t      ne[GGML_MAX_DIMS] = {};
        size_t       nb[GGML_MAX_DIMS] = {};
        uint64_t     last_use = 0;
    };

    slot     slots[n_slots];
    char *   buf     = nullptr; // n_slots*slot_size bytes on the context's device, allocated once
    uint64_t clock   = 0;
    bool     enabled = false;   // for the current graph evaluation

    // rows one after another in memory: the q8_1 copy then depends only on the row length and the number of rows
    static bool dense_rows(const int64_t * ne, const size_t * nb) {
        return nb[2] == nb[1]*ne[1] && nb[3] == nb[2]*ne[2];
    }

    static bool same_input(const slot & s, const ggml_tensor * t) {
        if (s.src != (const char *) t->data || s.ne[0] != t->ne[0] || s.nb[0] != t->nb[0] || s.nb[1] != t->nb[1]) {
            return false;
        }
        if (dense_rows(s.ne, s.nb) && dense_rows(t->ne, t->nb)) {
            return s.ne[1]*s.ne[2]*s.ne[3] == ggml_nrows(t);
        }
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            if (s.ne[i] != t->ne[i] || s.nb[i] != t->nb[i]) {
                return false;
            }
        }
        return true;
    }

    // the q8_1 copy of t, nullptr if there is none
    char * find(const ggml_tensor * t) {
        for (int i = 0; i < n_slots; ++i) {
            if (slots[i].src != nullptr && same_input(slots[i], t)) {
                slots[i].last_use = ++clock;
                return buf + i*slot_size;
            }
        }
        return nullptr;
    }

    // a slot for the q8_1 copy of t (the least recently used one)
    char * take(const ggml_tensor * t) {
        int lru = 0;
        for (int i = 1; i < n_slots; ++i) {
            if (slots[i].last_use < slots[lru].last_use) {
                lru = i;
            }
        }
        slot & s = slots[lru];
        s.src      = (const char *) t->data;
        s.src_size = ggml_nbytes(t);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            s.ne[i] = t->ne[i];
            s.nb[i] = t->nb[i];
        }
        s.last_use = ++clock;
        return buf + lru*slot_size;
    }

    // node t writes its output: drop the inputs it may overwrite
    void written(const ggml_tensor * t) {
        if (!enabled || t->data == nullptr) {
            return;
        }
        const char * a0 = (const char *) t->data;
        const char * a1 = a0 + ggml_nbytes(t);
        for (slot & s : slots) {
            if (s.src != nullptr && a0 < s.src + s.src_size && s.src < a1) {
                s.src = nullptr;
            }
        }
    }

    void reset() {
        for (slot & s : slots) {
            s.src = nullptr;
            s.last_use = 0;
        }
    }
};

// the slots of a backend context (kept beside it, so that the context struct, which every kernel file includes, stays as
// it is); ggml_cuda_q8_reuse_free releases them with the context
ggml_cuda_q8_reuse & ggml_cuda_q8_reuse_of(const ggml_backend_cuda_context & ctx);
void ggml_cuda_q8_reuse_free(const ggml_backend_cuda_context & ctx);
