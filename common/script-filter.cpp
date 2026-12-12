#include "script-filter.h"

#include "common.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>

// A token starts a character of a script when its bytes hold that character's first UTF-8 byte (and, for the
// three-byte ranges that share a first byte, the second one). Byte-level vocabularies split rare characters into
// single bytes, so a whole-character test would miss them; these first bytes never occur inside another character.
struct common_script_bytes {
    const char *  name;
    unsigned char lead_lo, lead_hi; // first byte
    unsigned char next_lo, next_hi; // second byte, 0..0xFF when any
};

static const common_script_bytes COMMON_SCRIPT_BYTES[] = {
    { "cjk",      0xE3, 0xED, 0x00, 0xFF }, // U+3000..U+DFFF: CJK punctuation, kana, ideographs, Yi, Hangul
    { "cjk",      0xEF, 0xEF, 0xBC, 0xBD }, // U+FF00..U+FF7F: full-width forms (CJK commas, brackets)
    { "cyrillic", 0xD0, 0xD4, 0x00, 0xFF }, // U+0400..U+052F
    { "greek",    0xCD, 0xCF, 0x00, 0xFF }, // U+0340..U+03FF
    { "hebrew",   0xD6, 0xD7, 0x00, 0xFF }, // U+0580..U+05FF
    { "arabic",   0xD8, 0xDB, 0x00, 0xFF }, // U+0600..U+06FF
    { "thai",     0xE0, 0xE0, 0xB8, 0xB9 }, // U+0E00..U+0E7F
    { "indic",    0xE0, 0xE0, 0xA4, 0xB7 }, // U+0900..U+0DFF: Devanagari to Sinhala
};

const std::vector<std::string> & common_scripts() {
    static const std::vector<std::string> names = { "cjk", "cyrillic", "greek", "hebrew", "arabic", "thai", "indic" };
    return names;
}

std::map<std::string, std::vector<llama_logit_bias>> common_script_logit_biases(const llama_vocab * vocab) {
    std::map<std::string, std::vector<llama_logit_bias>> out;
    for (const auto & name : common_scripts()) {
        out[name];
    }
    std::vector<std::string> hits;
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
        if (llama_vocab_is_control(vocab, i) || llama_vocab_is_eog(vocab, i)) {
            continue;
        }
        const std::string piece = common_token_to_piece(vocab, i, false);
        hits.clear();
        for (size_t k = 0; k < piece.size(); k++) {
            const unsigned char c = (unsigned char) piece[k];
            if (c < 0xC0) {
                continue; // ASCII or a continuation byte: starts no character of these scripts
            }
            for (const auto & sb : COMMON_SCRIPT_BYTES) {
                if (c < sb.lead_lo || c > sb.lead_hi) {
                    continue;
                }
                // a first byte at the end of the token: the second byte follows in the next token, ban it as well
                const bool any_next = sb.next_lo == 0x00 && sb.next_hi == 0xFF;
                if (any_next || k + 1 == piece.size() ||
                        ((unsigned char) piece[k + 1] >= sb.next_lo && (unsigned char) piece[k + 1] <= sb.next_hi)) {
                    if (std::find(hits.begin(), hits.end(), sb.name) == hits.end()) {
                        hits.push_back(sb.name);
                    }
                }
            }
        }
        for (const auto & name : hits) {
            out[name].push_back({i, -INFINITY});
        }
    }
    return out;
}

std::vector<llama_logit_bias> common_script_logit_bias(const llama_vocab * vocab, const std::string & script) {
    return common_script_logit_biases(vocab)[script];
}

// per token: the continuation bytes it starts with, its length, and the continuation bytes still missing at its end
struct common_utf8_token {
    uint8_t lead_cont;
    uint8_t need_end;
    bool    all_cont;
    bool    special; // control and end-of-generation tokens: no bytes, always allowed so a reply can end
};

// the guard's tables for one vocabulary: per token, and per number of open continuation bytes (0..3) the tokens to ban
struct common_utf8_tables {
    std::vector<common_utf8_token> tokens;
    std::vector<uint8_t>           allowed[4];
    std::vector<llama_token>       banned[4];
};

static bool common_utf8_is_cont(unsigned char c) {
    return c >= 0x80 && c <= 0xBF;
}

static bool common_utf8_allows(const common_utf8_token & t, int open) {
    if (t.special) {
        return true;
    }
    if (open == 0) {
        return t.lead_cont == 0;
    }
    // the open character takes exactly its missing bytes, or a token of continuation bytes only that falls short
    return t.lead_cont == open || (t.all_cont && t.lead_cont < open);
}

static std::shared_ptr<const common_utf8_tables> common_utf8_build(const llama_vocab * vocab) {
    // the tables depend only on the vocabulary: build them once per vocabulary, not per request
    static std::mutex mutex;
    static std::map<const llama_vocab *, std::shared_ptr<const common_utf8_tables>> cache;

    std::lock_guard<std::mutex> lock(mutex);
    auto & entry = cache[vocab];
    if (entry) {
        return entry;
    }

    auto tab = std::make_shared<common_utf8_tables>();
    const llama_token n_vocab = llama_vocab_n_tokens(vocab);
    tab->tokens.resize(n_vocab);
    for (llama_token i = 0; i < n_vocab; i++) {
        const std::string piece = common_token_to_piece(vocab, i, false);
        size_t k = 0;
        while (k < piece.size() && common_utf8_is_cont((unsigned char) piece[k])) {
            k++;
        }
        common_utf8_token info = {
            (uint8_t) std::min<size_t>(k, 255), 0, !piece.empty() && k == piece.size(),
            llama_vocab_is_control(vocab, i) || llama_vocab_is_eog(vocab, i),
        };
        int missing = 0;
        for (; k < piece.size(); k++) {
            const unsigned char c = (unsigned char) piece[k];
            if (common_utf8_is_cont(c)) {
                missing = missing > 0 ? missing - 1 : 0;
            } else if (c >= 0xF0) {
                missing = 3;
            } else if (c >= 0xE0) {
                missing = 2;
            } else if (c >= 0xC0) {
                missing = 1;
            } else {
                missing = 0;
            }
        }
        info.need_end = (uint8_t) missing;
        tab->tokens[i] = info;
    }
    for (int open = 0; open < 4; open++) {
        tab->allowed[open].resize(n_vocab);
        for (llama_token i = 0; i < n_vocab; i++) {
            const bool ok = common_utf8_allows(tab->tokens[i], open);
            tab->allowed[open][i] = ok;
            if (!ok) {
                tab->banned[open].push_back(i);
            }
        }
    }
    entry = tab;
    return entry;
}

struct common_utf8_guard_ctx {
    std::shared_ptr<const common_utf8_tables> tab;
    int open = 0; // continuation bytes the current character still needs
};

static const char * common_utf8_guard_name(const struct llama_sampler * /*smpl*/) {
    return "utf8-guard";
}

static void common_utf8_guard_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    const auto * ctx = (const common_utf8_guard_ctx *) smpl->ctx;
    const auto & tab = *ctx->tab;
    const size_t n_vocab = tab.tokens.size();

    // early in the chain the candidates are the whole vocabulary in id order: only the banned entries need touching
    if (cur_p->size == n_vocab && cur_p->data[0].id == 0 && cur_p->data[n_vocab - 1].id == (llama_token) n_vocab - 1) {
        for (const llama_token id : tab.banned[ctx->open]) {
            cur_p->data[id].logit = -INFINITY;
        }
        return;
    }

    const auto & allowed = tab.allowed[ctx->open];
    for (size_t i = 0; i < cur_p->size; i++) {
        const llama_token id = cur_p->data[i].id;
        if (id >= 0 && (size_t) id < n_vocab && !allowed[id]) {
            cur_p->data[i].logit = -INFINITY;
        }
    }
}

static void common_utf8_guard_accept(struct llama_sampler * smpl, llama_token token) {
    auto * ctx = (common_utf8_guard_ctx *) smpl->ctx;
    if (token < 0 || (size_t) token >= ctx->tab->tokens.size()) {
        ctx->open = 0;
        return;
    }
    const auto & t = ctx->tab->tokens[token];
    if (t.special) {
        return;
    }
    if (t.all_cont) {
        ctx->open = std::max(0, ctx->open - (int) t.lead_cont);
    } else {
        ctx->open = t.need_end;
    }
}

static void common_utf8_guard_reset(struct llama_sampler * smpl) {
    ((common_utf8_guard_ctx *) smpl->ctx)->open = 0;
}

static struct llama_sampler * common_utf8_guard_clone(const struct llama_sampler * smpl);

static void common_utf8_guard_free(struct llama_sampler * smpl) {
    delete (common_utf8_guard_ctx *) smpl->ctx;
}

static struct llama_sampler_i common_utf8_guard_i = {
    /* .name              = */ common_utf8_guard_name,
    /* .accept            = */ common_utf8_guard_accept,
    /* .apply             = */ common_utf8_guard_apply,
    /* .reset             = */ common_utf8_guard_reset,
    /* .clone             = */ common_utf8_guard_clone,
    /* .free              = */ common_utf8_guard_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static struct llama_sampler * common_utf8_guard_clone(const struct llama_sampler * smpl) {
    const auto * ctx = (const common_utf8_guard_ctx *) smpl->ctx;
    return llama_sampler_init(&common_utf8_guard_i, new common_utf8_guard_ctx { ctx->tab, ctx->open });
}

struct llama_sampler * common_utf8_guard_init(const llama_vocab * vocab) {
    return llama_sampler_init(&common_utf8_guard_i, new common_utf8_guard_ctx { common_utf8_build(vocab), 0 });
}
