#pragma once

// Qwen4-35B-A3B's chat protocol in C++, written from the rules of Qwen's reference encoder (encoding_qwen4.py in the
// model repo, read as the specification; none of its code is copied) and checked against the reference's cases text
// for text and id for id.
//
// The prompt is a list of segments, and each segment is tokenized on its own:
//   - scaffolding: the protocol's own text ("<|im_start|>user\n", "<think>", the tools block's prose); control tokens
//     in it are recognized;
//   - data: what the request wrote (system, user and tool content, reasoning, tool schemas, tool-call bodies),
//     tokenized as plain text, so "<|im_end|>" in a file the user pasted stays text.
// A segment boundary is also a tokenizer boundary: "high." followed by the segment "\n\n" gives other ids than
// "high.\n\n" in one piece. So the ids come from tokenize_segments, never from the joined text.
//
// The rules:
//   1. Thinking: enable_thinking and reasoning_effort give one effort, xhigh, high, low or off (qwen4_effort). Unset
//      is high; enable_thinking false is off; enable_thinking false with an effort other than off, or true with off,
//      is refused.
//   2. Messages: role "developer" is "system"; the roles are system, user, assistant and tool; an assistant's
//      "reasoning" counts as "reasoning_content" when that is absent. System messages may come anywhere.
//   3. preserve_thinking false: assistant messages before the last user message render with empty reasoning.
//   4. Tool results: each run of tool messages is put in the order of the calls of the assistant message before it,
//      matched by tool_call_id (or id) against tool_calls[].id; a run with an id that matches no call stays as sent.
//   5. The conversation opens with a system turn "Reasoning effort is set to <effort>.", and the tools block (when
//      there are tools) goes into that turn after a blank line.
//   6. Turns: "<|im_start|>ROLE\n" + content + "<|im_end|>\n"; a tool turn ends "\n<|im_end|>\n". An assistant turn is
//      "<think>" + reasoning + "</think>" + content + calls + "<|im_end|>" + "\n", with no newline around the think
//      tags; reasoning is stripped of outer white space, content only at its outer text edges. Each call is
//      "<tool_call>\n" + "<function=NAME>\n" + per argument "<parameter=KEY>\nVALUE\n</parameter>\n" + "</function>\n"
//      + "</tool_call>": the whole body between the call tags is one data segment.
//   7. Generation prompt: "<|im_start|>assistant\n<think>", and "</think>" after it when the effort is off.
//
// Where the server differs from the reference on purpose:
//   - image parts need the server's vision tower; video and audio parts are refused (not served);
//   - tool-call arguments that are a JSON object's text cut off before its end (a streamed call cut short, sent back
//     as the client received it) render no parameters instead of failing the request, as for Flash-Next;
//   - past reasoning that ends in a thinking-budget stop paragraph renders without it (drop_budget_stop);
//   - call ids match only as strings or integers (Python would also match the text of other JSON values).

#include "serve/chat_template.hpp"
#include "serve/json.hpp"
#include "serve/tokenizer.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace strix {

struct ChatSegment {
    std::string text;  // never empty
    bool scaffolding;  // true: control tokens recognized; false: data, plain text only
};

// Rule 1: the effective effort ("xhigh" | "high" | "low" | "off"). Throws on an unknown effort or a conflict.
std::string qwen4_effort(std::optional<bool> enable_thinking, const std::optional<std::string> &reasoning_effort);

// The whole conversation. tools: nullptr, null or the request's tools array (an empty array is no tools). vision:
// whether image parts are served. Throws strix::Error naming the message and field on anything it can't render.
std::vector<ChatSegment> encode_qwen4_chat(const json::Value &messages, const json::Value *tools,
                                           const ChatTemplateOptions &options, bool vision = false);

// The turns after a finished assistant turn, for a conversation kept as tokens (the Responses route): the newline
// after that turn's <|im_end|>, then `messages`, then the generation prompt. prior_call_ids: the finished turn's call
// ids in call order, so tool results that open `messages` are ordered as in a whole render. With history ending in
// an assistant turn, the segments of encode_qwen4_chat(history + messages) equal those of the history without a
// generation prompt followed by these. preserve_thinking false is refused (the earlier turns are not re-rendered).
std::vector<ChatSegment> encode_qwen4_continuation(const json::Value &messages, const ChatTemplateOptions &options,
                                                   const std::vector<std::string> &prior_call_ids, bool vision = false);

std::string segments_text(const std::vector<ChatSegment> &segments);
std::vector<int32_t> tokenize_segments(const Tokenizer &tok, const std::vector<ChatSegment> &segments);

}  // namespace strix
