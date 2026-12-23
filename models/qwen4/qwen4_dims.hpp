#pragma once

// The qwen4 family's sizes, read from a checkpoint's config.json "text_config" (Qwen3.8-Flash-Next: qwen4_exp_text,
// Qwen4-35B-A3B: qwen4_moe_text). Host-only: the converter records the text_config object in the weights file, and
// the model builds its Qwen4ExpDims from that copy, then checks every size against the tensor shapes as it loads.
// Settings this module does not implement (another activation, attention bias, another QSA block size, ...) are
// refused here by name, with the value found and the value supported.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strix {

// The family's model types (config text_config.model_type): qwen4exp_dims_from_config serves these and refuses
// any other by name; the server logs a loaded model's type against the set at startup. A model of the family is
// a new config, not new code - a new model_type joins this set when the module implements it.
inline constexpr std::string_view kQwen4FamilyModelTypes[] = {"qwen4_exp_text", "qwen4_moe_text"};

inline bool is_known_qwen4_model_type(const std::string &model_type) {
    for (const std::string_view known : kQwen4FamilyModelTypes)
        if (model_type == known) return true;
    return false;
}

// The set as text for error and log messages: "qwen4_exp_text or qwen4_moe_text".
inline std::string known_qwen4_model_types_text() {
    std::string out;
    const size_t count = sizeof(kQwen4FamilyModelTypes) / sizeof(kQwen4FamilyModelTypes[0]);
    for (size_t i = 0; i < count; ++i) {
        if (i != 0) out += (i + 1 == count) ? " or " : ", ";
        out += kQwen4FamilyModelTypes[i];
    }
    return out;
}

struct Qwen4ExpDims {
    std::string model_type;  // config text_config.model_type: qwen4_exp_text or qwen4_moe_text
    // Trunk: hidden size d, hyper-connection streams H and their low rank r, vocabulary, decoder layers.
    int64_t d = 0, H = 0, r = 0, vocab = 0, layers = 0;
    std::vector<bool> is_attention;  // per layer: full attention (QSA) or Gated DeltaNet
    int64_t ple_layer = -1;          // the decoder layer with the PLE block (0-based; ple_layer_ids is 1-based)
    // GDN: gk key heads and gv value heads of gdn_head_dim; conv_c = q|k|v channels, gz = z channels, gstride = the
    // merged in_proj's rows (q|k|v|z|b|a).
    int64_t gk = 0, gv = 0, gdn_head_dim = 0, gdn_conv_taps = 0, conv_c = 0, gz = 0, gstride = 0;
    // Full attention: hq query heads [query hd | gate hd], hkv KV heads, RoPE on rot dims; the QSA indexer's idx_h
    // query heads + idx_kv keys of idx_d follow q|k|v in the merged projection (rows idx_col .. astride).
    int64_t hq = 0, hkv = 0, hd = 0, rot = 0, idx_h = 0, idx_kv = 0, idx_d = 0, astride = 0, idx_col = 0;
    int64_t qsa_budget = 0, qsa_block = 0;  // indexer_budget tokens, picked in blocks of qsa_block keys
    std::vector<int64_t> mrope_section;     // RoPE pairs per position axis (t, h, w), summing to rot / 2
    // MoE: routed experts (plus one shared expert of the same width), expert width inter, top_k per token.
    int64_t experts = 0, inter = 0, top_k = 0;
    // PLE: n-gram rows of ple_e = ple_rows x (row width), key|value projection [ple_ld = (H + 1) d, ple_e], causal
    // conv ple_taps taps x dilation ple_dil.
    int64_t ple_e = 0, ple_rows = 0, ple_ld = 0, ple_taps = 0, ple_dil = 0;
    int64_t mtp_layers = 0;  // MTP head decoder layers (full attention)
    float eps = 0.0f, rope_theta = 0.0f;
    // Positions: the checkpoint is trained for trained_positions (config max_position_embeddings, rope_type default).
    // YaRN (kernels/rope.hpp rope_yarn) stretches that by yarn_factor (1 = plain RoPE, as trained); rope_scale is its
    // attention factor on cos/sin (1 without YaRN). Set by Qwen4ExpModel from its yarn_factor argument.
    int64_t trained_positions = 0;
    float yarn_factor = 1.0f, rope_scale = 1.0f;
    int64_t max_positions() const { return (int64_t)((double)trained_positions * (double)yarn_factor); }
    int64_t dense_key_limit() const { return qsa_budget + qsa_block - 1; }  // up to here the indexer keeps every key
};

// Builds the dims from the text_config object's JSON text. `where` names the source in errors (a file and key).
// Throws on a missing or wrong-typed key, a non-positive size, an inconsistent pair (mrope_section vs rot, layer_types
// vs num_hidden_layers) and every setting the module does not implement.
Qwen4ExpDims qwen4exp_dims_from_config(const std::string &text_config_json, const std::string &where);

// The text_config object's JSON text from the checkpoint's config.json at config_path. Throws, naming the path, when
// the file can't be read, isn't JSON, or has no text_config object, or when qwen4exp_dims_from_config refuses it.
std::string read_text_config(const std::string &config_path);

}  // namespace strix