#pragma once

// The OpenAI Responses API, over WebSocket and over plain HTTP POST: the request side translates a
// `response.create` message (or a POST body) into the chat-completions body the rest of the server already parses
// (one parser for sampling, thinking, tools and structured output), and the stream side turns the engine's output
// events into Responses server events. The routes themselves, and the conversations each WebSocket connection
// keeps, are in serve/http_server.cpp.

#include "serve/json.hpp"
#include "serve/output_parser.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strix {

struct GenerationResult;

// A `response.create` message, translated.
struct ResponsesCreate {
    // A /v1/chat/completions body for parse_chat_request: `messages` (on a continuation: the new items only), and
    // tools, sampling, reasoning, max_tokens and response_format mapped from their Responses spellings.
    json::Value chat_body;
    std::string previous_response_id;  // empty: the input is the whole conversation
    // The request fields that shape the rendered prompt outside the new items (instructions, tools, tool_choice,
    // reasoning, text.format), printed compactly. A continuation must carry the same key as the response it
    // continues: that conversation was rendered under those settings.
    std::string settings_key;
    std::string model;        // as asked (logged, not checked - the chat route's rule)
};

// Translates a `response.create` message: the request fields at the top level, or under `response` (both shapes
// are in use). Every refusal is an ApiError(400) naming the field (serve/openai.hpp): a field of the wrong type,
// unsupported item types (item_reference, built-in tool calls), tools other than `function`, `background`,
// `conversation`, truncation other than "disabled". A system / developer message after the conversation started or
// in a continuation becomes a user turn that says what it is. Fields this server has no use for (store, metadata,
// include, ...) are ignored, as on the chat route.
ResponsesCreate parse_responses_create(const json::Value &message);

// The same translation for a request that arrives as an HTTP POST body: the request fields at the top level, with
// no `type` (`stream` is the route's to read; it is ignored here like the other fields this parser has no use for).
ResponsesCreate parse_responses_request(const json::Value &request);

// The Responses server events of one response, written through `send` with the event's type and its JSON (one
// WebSocket text message per event, or one SSE event on the HTTP route). A false return from `send` means the
// connection is gone: the writer sends nothing more and its calls return false.
// Output items come in the order the model produces them: a reasoning item, a message item, one function_call item
// per tool call.
class ResponsesStream {
public:
    using Send = std::function<bool(const std::string &type, const std::string &event_json)>;
    ResponsesStream(std::string response_id, std::string model, std::string previous_response_id, int64_t created_at,
                    Send send);

    // response.created, then response.in_progress.
    bool start();
    // The engine's output events, in order.
    bool on_events(const std::vector<OutputEvent> &events);
    // Closes the open item and ends the response: response.completed (stop, tool_calls), response.incomplete
    // (length: max_output_tokens; cancelled), or response.failed (error, with the engine's message).
    bool finish(const GenerationResult &result);

private:
    enum class ItemKind { None, Reasoning, Message, FunctionCall };
    json::Value response_object(const std::string &status) const;
    json::Value item_event(const char *type) const;  // {type, item_id, output_index} of the open item
    bool emit(json::Value event);
    bool open_item(ItemKind kind, const ToolCallOut *call);
    bool close_item();

    std::string response_id_, model_, previous_response_id_;
    int64_t created_at_ = 0;
    Send send_;
    int64_t next_sequence_ = 0;
    bool connected_ = true;
    json::Value finished_items_ = json::Value::array();
    json::Value usage_;  // set by finish
    // The item being streamed.
    ItemKind open_kind_ = ItemKind::None;
    std::string open_item_id_, open_text_, open_call_id_, open_call_name_;
};

// The `error` event for a request refused before it starts: status is the HTTP status the same refusal would
// have, code the Responses error code ("previous_response_not_found", "invalid_request_error", "server_error").
std::string responses_error_event(int status, const std::string &code, const std::string &message,
                                  const std::string &param);

}  // namespace strix
