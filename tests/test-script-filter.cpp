// Checks the script suppression (common/script-filter): which tokens a script bans, and that the UTF-8 guard keeps a
// character's bytes together. usage: test-script-filter <vocab.gguf>

#include "common.h"
#include "llama.h"
#include "script-filter.h"

#include <cmath>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

static int n_fail = 0;

static void check(bool ok, const char * what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    n_fail += !ok;
}

static std::set<llama_token> banned(const llama_vocab * vocab, const std::string & script) {
    std::set<llama_token> out;
    for (const auto & b : common_script_logit_bias(vocab, script)) {
        out.insert(b.token);
    }
    return out;
}

static bool all_in(const std::vector<llama_token> & toks, const std::set<llama_token> & set) {
    for (auto t : toks) {
        if (!set.count(t)) {
            return false;
        }
    }
    return !toks.empty();
}

static bool none_in(const std::vector<llama_token> & toks, const std::set<llama_token> & set) {
    for (auto t : toks) {
        if (set.count(t)) {
            return false;
        }
    }
    return true;
}

// the token whose text is exactly this one byte (byte-level vocabularies have one for every byte)
static llama_token byte_token(const llama_vocab * vocab, unsigned char c) {
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
        const std::string piece = common_token_to_piece(vocab, i, false);
        if (piece.size() == 1 && (unsigned char) piece[0] == c) {
            return i;
        }
    }
    return LLAMA_TOKEN_NULL;
}

// whether the guard leaves the token allowed after the tokens accepted so far
static bool guard_allows(llama_sampler * guard, llama_token tok) {
    llama_token_data td = { tok, 0.0f, 0.0f };
    llama_token_data_array arr = { &td, 1, -1, false };
    llama_sampler_apply(guard, &arr);
    return std::isfinite(td.logit);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vocab.gguf>\n", argv[0]);
        return 1;
    }

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (model == nullptr) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // which tokens each script bans
    const auto cjk      = banned(vocab, "cjk");
    const auto cyrillic = banned(vocab, "cyrillic");
    check(all_in(common_tokenize(vocab, "中文", false), cjk),            "Chinese characters are banned with cjk");
    check(all_in(common_tokenize(vocab, "ひらがな", false), cjk),        "kana are banned with cjk");
    check(all_in(common_tokenize(vocab, "，", false), cjk),              "a full-width comma is banned with cjk");
    check(none_in(common_tokenize(vocab, "Grüß Gott – „Wien“", false), cjk), "German text with umlauts and quotes stays allowed");
    check(none_in(common_tokenize(vocab, "снова", false), cjk),          "Cyrillic is not banned with cjk");
    check(!none_in(common_tokenize(vocab, "снова", false), cyrillic),    "Cyrillic is banned with cyrillic");
    check(none_in(common_tokenize(vocab, "λ π Δ", false), cyrillic),    "Greek letters stay allowed with cyrillic");

    // the guard: a character that has begun takes exactly its missing bytes
    const llama_token lead = byte_token(vocab, 0xE4); // first of three bytes
    const llama_token cont = byte_token(vocab, 0xB8); // a continuation byte
    const llama_token cont2 = byte_token(vocab, 0xAD);
    const llama_token ascii = common_tokenize(vocab, "a", false).front();
    if (lead == LLAMA_TOKEN_NULL || cont == LLAMA_TOKEN_NULL || cont2 == LLAMA_TOKEN_NULL) {
        fprintf(stderr, "the vocabulary has no single-byte tokens\n");
        return 1;
    }

    llama_sampler * guard = common_utf8_guard_init(vocab);
    check(guard_allows(guard, ascii),  "plain text is allowed at the start");
    check(!guard_allows(guard, cont),  "a continuation byte cannot start a character");
    llama_sampler_accept(guard, lead);
    check(!guard_allows(guard, ascii), "an open character cannot be broken off by plain text");
    check(guard_allows(guard, cont),   "an open character takes a continuation byte");
    llama_sampler_accept(guard, cont);
    check(!guard_allows(guard, lead),  "a new character cannot start before the open one ends");
    check(guard_allows(guard, cont2),  "the last continuation byte completes the character");
    llama_sampler_accept(guard, cont2);
    check(guard_allows(guard, ascii),  "plain text follows a complete character");
    check(!guard_allows(guard, cont),  "no continuation byte after a complete character");

    // the whole vocabulary in id order takes the fast path: the same decisions
    {
        std::vector<llama_token_data> all(llama_vocab_n_tokens(vocab));
        for (llama_token i = 0; i < (llama_token) all.size(); i++) {
            all[i] = { i, 0.0f, 0.0f };
        }
        llama_token_data_array arr = { all.data(), all.size(), -1, false };
        llama_sampler_accept(guard, lead);
        llama_sampler_apply(guard, &arr);
        check(!std::isfinite(all[ascii].logit) && std::isfinite(all[cont].logit), "the full vocabulary gets the same decisions");
        llama_sampler_accept(guard, cont);
        llama_sampler_accept(guard, cont2);
    }

    llama_sampler_accept(guard, lead);
    llama_sampler_reset(guard);
    check(guard_allows(guard, ascii),  "reset closes an open character");

    llama_sampler_free(guard);
    llama_model_free(model);
    llama_backend_free();

    printf("%s\n", n_fail == 0 ? "all passed" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
