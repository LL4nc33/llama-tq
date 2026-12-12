#pragma once

// Keeps a model from slipping into another script mid-answer, such as Chinese characters in a German reply
// (common_params_sampling::suppress_scripts).

#include "llama.h"

#include <map>
#include <string>
#include <vector>

// the scripts common_script_logit_bias knows: cjk, cyrillic, greek, hebrew, arabic, thai, indic
const std::vector<std::string> & common_scripts();

// -INFINITY biases for the tokens that start a character of the script
std::vector<llama_logit_bias> common_script_logit_bias(const llama_vocab * vocab, const std::string & script);

// the same for every script, in one pass over the vocabulary
std::map<std::string, std::vector<llama_logit_bias>> common_script_logit_biases(const llama_vocab * vocab);

// A sampler that keeps the output valid UTF-8: a token that would continue a character that is not open, or break off
// one that is, gets -INFINITY. A model never needs it on its own, but once the first bytes of a character are banned
// it may reach for the continuation bytes instead, and the reply would hold invalid text.
struct llama_sampler * common_utf8_guard_init(const llama_vocab * vocab);
