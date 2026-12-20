#include "models.h"

#include "llama-memory-recurrent.h"
#include "llama-memory-hybrid-idx.h"

#include <cmath>
#include <stdexcept>
#include <string>

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,         hparams.nextn_predict_layers, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer);

    // the recurrence takes three Householder steps per token; the squared ReLU of every FFN squashes its input to 16
    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias = "score";
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias, false);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unknown router bias space: " + bias);
    }
    hparams.router_bias_on_logits = bias == "logit";

    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group || hparams.ssm_n_group == 0 ||
            hparams.ssm_d_inner % hparams.ssm_n_group != 0 || hparams.ssm_d_inner / hparams.ssm_n_group > hparams.ssm_d_state ||
            hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult < 1 ||
            hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID || hparams.n_expert_shared != 1 ||
            hparams.indexer_top_k == 0 || hparams.indexer_n_head == 0 || hparams.indexer_head_size == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.nextn_predict_layers >= hparams.n_layer) {
        throw std::runtime_error("NemoChonk: more MTP layers than layers");
    }

    // a mixer layer without KV heads is a recurrent (gated delta product) layer
    const uint32_t n_main = hparams.n_layer - hparams.nextn_predict_layers;
    for (uint32_t il = 0; il < hparams.n_layer; ++il) {
        const bool recr = il < n_main && hparams.n_head_kv(il) == 0;
        hparams.is_recr_impl[il]        = recr;
        hparams.recurrent_layer_arr[il] = recr;
        if (!recr && hparams.n_head_kv(il) != 1) {
            throw std::runtime_error("NemoChonk attention layers have one KV head");
        }
        if (hparams.n_ff(il) != 0 && hparams.n_ff_exp_l(il) != 0) {
            throw std::runtime_error("NemoChonk layer has both a dense and an expert FFN");
        }
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;
    const int64_t n_main   = n_layer - (int64_t) hparams.nextn_predict_layers;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
    hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);

    // the MTP block is loaded only on request (llama_model_params::load_mtp)
    const int mtp_flags = ml.load_mtp ? 0 : TENSOR_SKIP;

    for (int64_t il = 0; il < n_layer; ++il) {
        auto & l = layers[il];
        const bool mtp   = il >= n_main;
        const int  flags = mtp ? mtp_flags : 0;

        l.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", il), {n_embd}, flags);
        if (mtp) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", il), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", il), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", il), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(il)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", il), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", il), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", il), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", il), {v, n_embd}, 0);
            l.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", il), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", il), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", il), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", il), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", il), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   il), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", il), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", il), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", il), {n_embd, hparams.n_embd_k_gqa(il)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", il), {n_embd, hparams.n_embd_v_gqa(il)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", il), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   il), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", il), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   il), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", il), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", il), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", il), {n_embd, h}, flags);
        }

        if (hparams.n_ff(il) == 0 && hparams.n_ff_exp_l(il) == 0) {
            continue; // a mixer layer without its own FFN
        }

        l.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", il), {n_embd}, flags);
        if (!mtp) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", il), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", il), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", il), {n_stream, n_stream}, 0);
        }

        if (hparams.n_ff_exp_l(il) == 0) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd, hparams.n_ff(il)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {hparams.n_ff(il), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp_l(il);

            if (!mtp) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", il), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", il), {n_embd}, mtp ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", il), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   il), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", il), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", il), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", il), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", il), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", il), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", il), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", il), {f, n_embd}, flags);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// the trunk, or with an MTP context the MTP block, which drafts the next token from the trunk's final hidden state
llama_model_nemochonk::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const bool mtp = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (mtp && (hparams.nextn_predict_layers != 1 || !model.layers[n_layer - 1].nextn.eh_proj)) {
        throw std::runtime_error("NemoChonk: MTP block missing, load the model with MTP enabled");
    }

    auto * inp = build_inp_mem_hybrid();
    ggml_tensor * cur = mtp ? build_mtp(inp) : build_trunk(inp);

    ggml_tensor * inp_out_ids = build_inp_out_ids();
    if (crop_before_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    // the final hidden state seeds the MTP block, and the next MTP step when drafting
    res->t_h_nextn = cur;
    cb(cur, "h_nextn", -1);
    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = mtp ? build_mtp_draft_logits(model.output, model.mtp_draft_head, model.mtp_draft_ids, cur)
              : build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    const int64_t n_stream = hparams.dsv4_hc_mult;
    const int     n_main   = n_layer - (int) hparams.nextn_predict_layers;

    ggml_tensor * x = build_inp_embd(model.tok_embd);

    // the residual is kept as n_stream streams [n_embd, n_stream, n_tokens]; every sublayer reads a weighted sum of
    // them (hc_pre) and writes its output back through a mix of the streams plus a weighted copy of the output
    // (hc_post); the weights are the same for every token
    ggml_tensor * streams = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, n_embd, 1, n_tokens), n_embd, n_stream, n_tokens, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        ggml_tensor * sum = ggml_dsv4_hc_pre(ctx0, streams, ggml_reshape_2d(ctx0, weights, n_stream, 1));
        return build_norm(sum, norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        // mix[src, dst] mixes stream src into stream dst; hc_post takes it as comb[dst, src], a transposed view
        streams = ggml_dsv4_hc_post(ctx0, update, streams, ggml_reshape_2d(ctx0, weights, n_stream, 1), ggml_transpose(ctx0, mix));
    };

    for (int il = 0; il < n_main; ++il) {
        const auto & l = model.layers[il];

        ggml_tensor * cur      = read(l.hc_attn_read, l.attn_norm, il);
        // shortcut MoE: the experts take the residual from before the mixer
        ggml_tensor * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);

        cur = hparams.is_recr(il) ? build_gdp(inp->get_recr(), cur, il) : build_mqa(inp, cur, il);
        write(l.hc_attn_mix, l.hc_attn_write, cur);

        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr, nullptr,
                        nullptr,    nullptr, nullptr,
                        l.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }

    return read(model.hc_head_read, model.output_norm, -1);
}

// one block with a plain residual: [enorm(token) ; hnorm(h)] -> eh_proj, sparse MQA, shortcut MoE
ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp) {
    const int il = n_layer - 1;
    const auto & l = model.layers[il];

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(input->tokens);
    input->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->h);
    ggml_set_name(input->h, "mtp_h_input");
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->embd);

    ggml_tensor * e = ggml_get_rows(ctx0, model.tok_embd, input->tokens);
    ggml_tensor * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    cb(x, "mtp_eh_proj", il);

    ggml_tensor * cur      = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));

    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));

    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];

    ggml_tensor * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    ggml_tensor * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    ggml_tensor * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);

    // with a selection, each query sees at most indexer_top_k cells, so the attention can gather just those
    ggml_tensor * mask = build_indexer_mask(inp, x, il);
    return build_attn(inp->get_attn(), l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr,
            1.0f/sqrtf(float(n_embd_head_k)), il, mask, mask ? hparams.indexer_top_k : 0);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];

    // the router reads the pre-mixer residual, the experts work in a latent space of moe_latent_size
    ggml_tensor * logits = build_lora_mm(l.ffn_gate_inp, routed);
    ggml_tensor * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used,
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);

    ggml_tensor * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

// DSA: the indexer scores every cached token for each query and the attention keeps the top indexer_top_k; with
// fewer cached tokens than that the plain causal mask is used
ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * mctx_idx = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn     = inp->get_attn();
    const int64_t dim   = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    ggml_tensor * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    // the indexer cache tracks the attention cache cell for cell, so the attention's cell indices place the keys
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    if (mctx_idx->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    ggml_tensor * keys = mctx_idx->get_k(ctx0, il);
    const int64_t n_streams = keys->ne[3];
    const int64_t n_tok     = n_tokens / n_streams;

    ggml_tensor * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, n_tok, n_streams);
    ggml_tensor * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, n_tok, 1, n_streams);

    ggml_tensor * kq_mask = attn->get_kq_mask();
    ggml_tensor * mask_f16 = kq_mask->type == GGML_TYPE_F16 ? kq_mask : ggml_cast(ctx0, kq_mask, GGML_TYPE_F16);
    ggml_tensor * scores = ggml_lightning_indexer(ctx0, q, keys, weights, mask_f16);
    cb(scores, "indexer_score", il);

    ggml_tensor * top_k = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(top_k, "indexer_top_k", il);

    // keep the causal mask on the picked cells, -inf elsewhere
    ggml_tensor * sel = ggml_top_k_mask(ctx0, kq_mask, top_k, nullptr, nullptr, nullptr);
    cb(sel, "indexer_sel", il);
    return sel;
}

// gated delta product: each token takes ssm_householder_count delta steps with its own keys, values and betas
// (ggml_gated_delta_product); the state of a head is d_state keys by d_inner/heads values
ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    // q, k and v come from separate projections and are convolved channel by channel. A long ubatch joins each of them
    // with its range of the conv state on its own, which saves copying them into one tensor first; a short one (decode)
    // does the concatenation, which takes fewer kernel launches.
    const int64_t width[3] = { h*d, h*d*r, h*v*r };
    ggml_tensor * mixed[3];
    int64_t       offset[3];
    if (t > 8) {
        std::vector<ggml_tensor *> parts = {
            ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), width[0], t, s),
            ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), width[1], t, s),
            ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), width[2], t, s),
        };
        std::vector<ggml_tensor *> conv = build_conv_state_parts(inp, inp->mctx->get_r_l(il), parts, hparams.ssm_d_conv, il);
        int64_t c0 = 0;
        for (int i = 0; i < 3; ++i) {
            ggml_tensor * w = ggml_view_2d(ctx0, l.ssm_conv1d, l.ssm_conv1d->ne[0], width[i], l.ssm_conv1d->nb[1],
                    c0*l.ssm_conv1d->nb[1]);
            mixed[i]  = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv[i], w));
            offset[i] = 0;
            c0 += width[i];
        }
    } else {
        ggml_tensor * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
        qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
        qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);

        ggml_tensor * conv = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
        mixed[0] = mixed[1] = mixed[2] = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));
        offset[0] = 0;
        offset[1] = width[0];
        offset[2] = width[0] + width[1];
    }

    auto part = [&](int i, int64_t w, int64_t steps) {
        ggml_tensor * m = mixed[i];
        return ggml_view_4d(ctx0, m, w, h, steps, n_tokens, w*m->nb[0], w*h*m->nb[0], m->nb[1], offset[i]*m->nb[0]);
    };
    ggml_tensor * q     = build_gdn_l2_norm(ctx0, part(0, d, 1), 1e-6f);
    ggml_tensor * k     = build_gdn_l2_norm(ctx0, part(1, d, r), 1e-6f);
    ggml_tensor * value = part(2, v, r);

    ggml_tensor * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    ggml_tensor * g    = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // the delta product op takes the steps as consecutive positions of k, v and beta; it decays the state before the
    // first step of a token and reads it with q after the last one, so q and g have one position per token
    ggml_tensor * states = inp->mctx->get_s_l(il);
    ggml_tensor * state  = ggml_reshape_4d(ctx0, build_gdn_state(inp, states, s), d, v, h, s);
    gdn_steps = r;
    ggml_tensor * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,                       d, h, t,   s),
            ggml_reshape_4d(ctx0, k,                       d, h, t*r, s),
            ggml_reshape_4d(ctx0, ggml_cont(ctx0, value),  v, h, t*r, s),
            ggml_reshape_4d(ctx0, g,                       1, h, t,   s),
            ggml_reshape_4d(ctx0, beta,                    1, h, t*r, s), state, il);
    gdn_steps = 1;

    out = ggml_reshape_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wqkv_gate, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
