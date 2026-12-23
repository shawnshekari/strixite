#pragma once

// Qwen3.8-Flash-Next's chat template (the checkpoint's chat_template.jinja), rendered by hand in C++ - no Jinja
// engine. Output is byte-identical to transformers' apply_chat_template
// for the same messages / tools / options, including its `trim` (Python str.strip) and `tojson`
// (json.dumps, ensure_ascii=False) semantics. What the template would reject (no messages, a system message not
// first, no user query, an unknown role or content type, a bad reasoning effort) throws strix::Error with the
// template's reason; so do the shapes it would render nonsensically from (non-string role, non-object parts).
//
// Messages are OpenAI-shaped: {role, content (string | null | [{type: "text", text}]), reasoning_content?,
// tool_calls?: [{function: {name, arguments}}]}; `arguments` may be an object or a JSON string holding one (as
// OpenAI clients send it) - an empty string renders no parameters. Image / video parts are refused (vision is
// cut from v1).

#include "serve/json.hpp"

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strix {

// The chat protocols the server speaks, one per model family member: the model's config.json model_type picks it.
//   FlashNext: Qwen3.8-Flash-Next (qwen4_exp_text), this file's render_chat;
//   Qwen4:     Qwen4-35B-A3B (qwen4_moe_text), serve/chat_qwen4.hpp.
enum class ChatProtocol { FlashNext, Qwen4 };
// Throws on a model_type with no protocol, naming the ones there are.
ChatProtocol chat_protocol_for_model_type(const std::string &model_type);
const char *chat_protocol_name(ChatProtocol protocol);  // "flash-next" | "qwen4"

struct ChatTemplateOptions {
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking;          // unset = the template's default (thinking on)
    std::optional<bool> preserve_thinking;        // unset = on (earlier assistant turns keep their reasoning)
    // FlashNext: "xhigh" | "medium" | "low", unset = xhigh. Qwen4: "xhigh" | "high" | "low" | "off", unset = high.
    std::optional<std::string> reasoning_effort;
};

// A past turn's reasoning without the thinking-budget stop it ends in, if it ends in one (the engine's kThinkingStop
// or the model's own copies of it): a last paragraph of at most 300 bytes that starts with "Considering" and speaks
// of the user's time. reasoning: already stripped of outer white space; the result is too.
std::string drop_budget_stop(const std::string &reasoning);

// tools: nullptr or the request's `tools` array (rendered only when it's a non-empty array).
// plain_spans (optional): set to the byte ranges of the rendered text that came from the request rather than the
// template - system / user / tool message content, tool-call argument values, the tool schemas - for
// Tokenizer::encode(text, spans): a special token's text there is the user's or a file's text, not a control token
// (an opencode tool result holding "<|im_end|>" otherwise ended up as a real end of turn in the prompt). Assistant
// content and reasoning are left out: the model wrote those, and a special token it emitted there must re-encode
// as that token (the session / prompt cache resume on the exact ids).
// vision (default off - the v1 refusal stands): image content parts render as the template's
// vision triplet (vision_start / image_pad / vision_end - server control tokens, kept outside the
// plain spans); the single pad per image is the processor's contract, expanded to the merged-token
// count by the caller (serve/vision_request.cpp). Videos stay refused.
std::string render_chat(const json::Value &messages, const json::Value *tools, const ChatTemplateOptions &opt,
                        std::vector<std::pair<size_t, size_t>> *plain_spans = nullptr, bool vision = false);

// The turns that follow a finished assistant turn, for a conversation kept as tokens (the Responses route's
// previous_response_id): the newline the template puts after that turn's <|im_end|>, `messages` rendered as
// render_chat renders them there, and the generation prompt. The caller's tokens must end with the assistant turn's
// <|im_end|>. render_chat(history + messages) == render_chat(history, no generation prompt) +
// render_chat_continuation(messages) when history ends with an assistant turn and preserve_thinking is unset or on.
// No system message; preserve_thinking off is refused (the earlier turns' tokens are not re-rendered, so their
// reasoning stays).
std::string render_chat_continuation(const json::Value &messages, const ChatTemplateOptions &opt,
                                     std::vector<std::pair<size_t, size_t>> *plain_spans = nullptr, bool vision = false);

}  // namespace strix
