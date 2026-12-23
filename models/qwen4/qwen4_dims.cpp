#include "models/qwen4/qwen4_dims.hpp"

#include "common/check.hpp"
#include "serve/json.hpp"

#include <cmath>
#include <fstream>
#include <iterator>

namespace strix {

namespace {

// Typed, checked access to one text_config object; every error names the source and the key.
class ConfigReader {
public:
    ConfigReader(const json::Value &object, const std::string &where) : object_(object), where_(where) {}

    const json::Value &need(const char *key) const {
        const json::Value *value = object_.find(key);
        STRIX_CHECK(value != nullptr, "qwen4exp_dims_from_config: ", where_, " has no '", key, "'");
        return *value;
    }
    int64_t positive(const char *key) const {
        const int64_t value = need(key).as_int(where_ + "." + key);
        STRIX_CHECK(value > 0, "qwen4exp_dims_from_config: ", where_, ".", key, " = ", value, ", expected > 0");
        return value;
    }
    double number(const char *key) const { return need(key).as_double(where_ + "." + key); }
    const std::string &text(const char *key) const { return need(key).as_string(where_ + "." + key); }
    bool flag(const char *key) const { return need(key).as_bool(where_ + "." + key); }

    void expect_text(const char *key, const std::string &supported) const {
        const std::string &found = text(key);
        STRIX_CHECK(found == supported, "qwen4exp_dims_from_config: ", where_, ".", key, " is '", found,
                    "'; this module implements '", supported, "'");
    }
    void expect_flag(const char *key, bool supported) const {
        const bool found = flag(key);
        STRIX_CHECK(found == supported, "qwen4exp_dims_from_config: ", where_, ".", key, " is ", found,
                    "; this module implements ", supported);
    }
    void expect_int(const char *key, int64_t supported) const {
        const int64_t found = need(key).as_int(where_ + "." + key);
        STRIX_CHECK(found == supported, "qwen4exp_dims_from_config: ", where_, ".", key, " = ", found,
                    "; this module implements ", supported);
    }

private:
    const json::Value &object_;
    const std::string &where_;
};

}  // namespace

Qwen4ExpDims qwen4exp_dims_from_config(const std::string &text_config_json, const std::string &where) {
    STRIX_CHECK(!text_config_json.empty(), "qwen4exp_dims_from_config: ", where, " is empty; expected the "
                "checkpoint's config.json text_config object (reconvert with tools/convert_qwen4exp)");
    const json::Value root = json::Value::parse(text_config_json, 16);
    STRIX_CHECK(root.is_object(), "qwen4exp_dims_from_config: ", where, " is a JSON ", json::type_name(root.type()),
                ", expected an object");
    const ConfigReader config(root, where);
    const std::string &model_type = config.text("model_type");
    STRIX_CHECK(is_known_qwen4_model_type(model_type), "qwen4exp_dims_from_config: ", where, ".model_type is '",
                model_type, "', expected ", known_qwen4_model_types_text());

    // What the module implements, refused otherwise.
    config.expect_text("hidden_act", "silu");
    config.expect_text("output_gate_type", "sigmoid");
    config.expect_flag("attention_bias", false);
    config.expect_flag("tie_word_embeddings", false);
    config.expect_int("full_attention_interval", 4);

    Qwen4ExpDims D;
    D.model_type = model_type;
    D.d = config.positive("hidden_size");
    D.H = config.positive("hc_count");
    D.r = config.positive("hc_lowrank");
    D.vocab = config.positive("vocab_size");
    D.layers = config.positive("num_hidden_layers");
    D.eps = (float)config.number("rms_norm_eps");
    STRIX_CHECK(D.eps > 0.0f && D.eps < 1e-2f, "qwen4exp_dims_from_config: ", where, ".rms_norm_eps = ", D.eps,
                ", expected in (0, 0.01)");
    D.trained_positions = config.positive("max_position_embeddings");

    const auto &layer_types = config.need("layer_types").as_array(where + ".layer_types");
    STRIX_CHECK((int64_t)layer_types.size() == D.layers, "qwen4exp_dims_from_config: ", where, ".layer_types has ",
                layer_types.size(), " entries, num_hidden_layers is ", D.layers);
    for (size_t i = 0; i < layer_types.size(); ++i) {
        const std::string &kind = layer_types[i].as_string(where + ".layer_types[" + std::to_string(i) + "]");
        STRIX_CHECK(kind == "full_attention" || kind == "linear_attention", "qwen4exp_dims_from_config: ", where,
                    ".layer_types[", i, "] is '", kind, "', expected full_attention or linear_attention");
        D.is_attention.push_back(kind == "full_attention");
    }

    // Gated DeltaNet.
    D.gk = config.positive("linear_num_key_heads");
    D.gv = config.positive("linear_num_value_heads");
    D.gdn_head_dim = config.positive("linear_key_head_dim");
    const int64_t value_head_dim = config.positive("linear_value_head_dim");
    STRIX_CHECK(value_head_dim == D.gdn_head_dim, "qwen4exp_dims_from_config: ", where, ".linear_value_head_dim = ",
                value_head_dim, " but linear_key_head_dim = ", D.gdn_head_dim, "; the module needs them equal");
    STRIX_CHECK(D.gv % D.gk == 0, "qwen4exp_dims_from_config: ", where, ": ", D.gv,
                " value heads are not a multiple of ", D.gk, " key heads");
    D.gdn_conv_taps = config.positive("linear_conv_kernel_dim");
    D.conv_c = 2 * D.gk * D.gdn_head_dim + D.gv * D.gdn_head_dim;
    D.gz = D.gv * D.gdn_head_dim;
    D.gstride = D.conv_c + D.gz + 2 * D.gv;

    // Full attention and the QSA indexer.
    D.hq = config.positive("num_attention_heads");
    D.hkv = config.positive("num_key_value_heads");
    D.hd = config.positive("head_dim");
    STRIX_CHECK(D.hq % D.hkv == 0, "qwen4exp_dims_from_config: ", where, ": ", D.hq,
                " query heads are not a multiple of ", D.hkv, " KV heads");
    D.idx_h = config.positive("indexer_n_heads");
    D.idx_kv = config.positive("indexer_kv_heads");
    D.idx_d = config.positive("indexer_head_dim");
    D.qsa_budget = config.positive("indexer_budget");
    D.qsa_block = config.positive("indexer_compress_ratio");
    STRIX_CHECK(D.qsa_budget % D.qsa_block == 0, "qwen4exp_dims_from_config: ", where, ".indexer_budget = ",
                D.qsa_budget, " is not a multiple of indexer_compress_ratio = ", D.qsa_block);
    D.idx_col = D.hq * 2 * D.hd + 2 * D.hkv * D.hd;
    D.astride = D.idx_col + (D.idx_h + D.idx_kv) * D.idx_d;

    const ConfigReader rope(config.need("rope_parameters"), where + ".rope_parameters");
    rope.expect_text("rope_type", "default");
    rope.expect_flag("mrope_interleaved", true);
    D.rope_theta = (float)rope.number("rope_theta");
    STRIX_CHECK(std::isfinite(D.rope_theta) && D.rope_theta > 1.0f, "qwen4exp_dims_from_config: ", where,
                ".rope_parameters.rope_theta = ", D.rope_theta, ", expected > 1");
    const double rotary_fraction = rope.number("partial_rotary_factor");
    const double rot = rotary_fraction * (double)D.hd;
    STRIX_CHECK(rot >= 2 && rot <= (double)D.hd && rot == std::floor(rot) && (int64_t)rot % 2 == 0,
                "qwen4exp_dims_from_config: ", where, ".rope_parameters.partial_rotary_factor = ", rotary_fraction,
                " gives ", rot, " rotary dims of head_dim ", D.hd, ", expected an even whole number");
    D.rot = (int64_t)rot;
    int64_t section_pairs = 0;
    for (const json::Value &section : rope.need("mrope_section").as_array(where + ".rope_parameters.mrope_section")) {
        const int64_t pairs = section.as_int(where + ".rope_parameters.mrope_section[]");
        STRIX_CHECK(pairs > 0, "qwen4exp_dims_from_config: ", where, ".rope_parameters.mrope_section has ", pairs);
        D.mrope_section.push_back(pairs);
        section_pairs += pairs;
    }
    STRIX_CHECK(D.mrope_section.size() == 3 && section_pairs * 2 == D.rot, "qwen4exp_dims_from_config: ", where,
                ".rope_parameters.mrope_section has ", D.mrope_section.size(), " axes summing to ", section_pairs,
                " pairs; expected 3 axes summing to rot / 2 = ", D.rot / 2);

    // Mixture of experts: the shared expert has the routed experts' width.
    D.experts = config.positive("num_experts");
    D.top_k = config.positive("num_experts_per_tok");
    D.inter = config.positive("moe_intermediate_size");
    STRIX_CHECK(D.top_k <= D.experts, "qwen4exp_dims_from_config: ", where, ".num_experts_per_tok = ", D.top_k,
                ", more than num_experts = ", D.experts);
    const int64_t shared_inter = config.positive("shared_expert_intermediate_size");
    STRIX_CHECK(shared_inter == D.inter, "qwen4exp_dims_from_config: ", where,
                ".shared_expert_intermediate_size = ", shared_inter, " but moe_intermediate_size = ", D.inter,
                "; the module stacks them and needs them equal");

    // PLE: one block, at ple_layer_ids[0] (1-based: the block runs after that many decoder layers).
    const auto &ple_ids = config.need("ple_layer_ids").as_array(where + ".ple_layer_ids");
    STRIX_CHECK(ple_ids.size() == 1, "qwen4exp_dims_from_config: ", where, ".ple_layer_ids has ", ple_ids.size(),
                " entries; the module implements one PLE block");
    const int64_t ple_id = ple_ids[0].as_int(where + ".ple_layer_ids[0]");
    STRIX_CHECK(ple_id >= 1 && ple_id <= D.layers, "qwen4exp_dims_from_config: ", where, ".ple_layer_ids[0] = ",
                ple_id, ", expected 1..", D.layers);
    D.ple_layer = ple_id - 1;
    D.ple_e = config.positive("ple_embed_dim");
    D.ple_taps = config.positive("ple_conv_kernel_size");
    D.ple_dil = config.positive("ngram_size");
    D.ple_rows = (D.ple_dil - 1) * config.positive("heads_per_ngram");
    STRIX_CHECK(D.ple_rows >= 1 && D.ple_e % D.ple_rows == 0, "qwen4exp_dims_from_config: ", where,
                ": ple_embed_dim ", D.ple_e, " is not a multiple of the ", D.ple_rows,
                " n-gram rows ((ngram_size - 1) x heads_per_ngram)");
    D.ple_ld = (D.H + 1) * D.d;

    // MTP head.
    config.expect_flag("mtp_use_dedicated_embeddings", false);
    D.mtp_layers = config.positive("mtp_num_hidden_layers");
    const ConfigReader mtp(config.need("mtp"), where + ".mtp");
    const auto &mtp_types = mtp.need("layer_types").as_array(where + ".mtp.layer_types");
    STRIX_CHECK((int64_t)mtp_types.size() == D.mtp_layers, "qwen4exp_dims_from_config: ", where,
                ".mtp.layer_types has ", mtp_types.size(), " entries, mtp_num_hidden_layers is ", D.mtp_layers);
    for (size_t i = 0; i < mtp_types.size(); ++i)
        STRIX_CHECK(mtp_types[i].as_string(where + ".mtp.layer_types[]") == "full_attention",
                    "qwen4exp_dims_from_config: ", where, ".mtp.layer_types[", i, "] is '",
                    mtp_types[i].as_string("mtp.layer_types[]"), "'; the module implements full_attention");
    const double mtp_theta = mtp.number("rope_theta");
    STRIX_CHECK(mtp_theta == (double)D.rope_theta, "qwen4exp_dims_from_config: ", where, ".mtp.rope_theta = ",
                mtp_theta, " but the trunk's is ", D.rope_theta, "; the module shares one RoPE table");
    return D;
}

std::string read_text_config(const std::string &config_path) {
    STRIX_CHECK(!config_path.empty(), "read_text_config: empty path; expected the checkpoint's config.json");
    std::ifstream in(config_path, std::ios::binary);
    STRIX_CHECK(in.is_open(), "read_text_config: can't open '", config_path, "' (the model's text_config comes from it)");
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    STRIX_CHECK(!in.bad(), "read_text_config: reading '", config_path, "' failed");
    const json::Value config = json::Value::parse(text, 64);
    const json::Value *text_config = config.find("text_config");
    STRIX_CHECK(text_config != nullptr && text_config->is_object(), "read_text_config: '", config_path,
                "' has no text_config object");
    const std::string dumped = text_config->dump();
    (void)qwen4exp_dims_from_config(dumped, "'" + config_path + "' text_config");
    return dumped;
}

}  // namespace strix