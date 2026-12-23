#include "serve/responses.hpp"

#include "common/check.hpp"
#include "serve/engine.hpp"
#include "serve/openai.hpp"

#include <utility>

namespace strix {

namespace {

[[noreturn]] void refuse(const std::string &param, const std::string &message) {
    throw ApiError(400, message, param);
}

std::string field_path(const std::string &parent, const std::string &key) {
    return parent.empty() ? key : parent + "." + key;
}

// obj[key]: absent or null.
const json::Value *find_set(const json::Value &obj, const char *key) {
    const json::Value *value = obj.find(key);
    return value && !value->is_null() ? value : nullptr;
}

const std::string &required_string(const json::Value &obj, const char *key, const std::string &parent) {
    const std::string path = field_path(parent, key);
    const json::Value *value = find_set(obj, key);
    if (!value) refuse(path, "'" + path + "' is required (a string)");
    if (!value->is_string()) refuse(path, "'" + path + "' must be a string, got " + json::type_name(value->type()));
    return value->as_string(path);
}

// "" when absent or null; any other non-string is refused.
std::string optional_string(const json::Value &obj, const char *key, const std::string &parent) {
    return find_set(obj, key) ? required_string(obj, key, parent) : std::string();
}

const json::Value &required_object(const json::Value *value, const std::string &path) {
    if (!value->is_object()) refuse(path, "'" + path + "' must be an object, got " + json::type_name(value->type()));
    return *value;
}

// An input item's type; an item with a role and no type is a message (the API's "easy input message").
std::string item_type(const json::Value &item, const std::string &path) {
    required_object(&item, path);
    if (!find_set(item, "type")) {
        if (!find_set(item, "role")) refuse(path, "'" + path + "' has no 'type' (and no 'role')");
        return "message";
    }
    return required_string(item, "type", path);
}

json::Value text_part(const std::string &text) {
    json::Value part = json::Value::object();
    part.set("type", json::Value::string("text"));
    part.set("text", json::Value::string(text));
    return part;
}

// Message content in the chat shape: a string stays a string; parts input_text / output_text -> {type: text},
// input_image -> {type: image_url, image_url: {url}} (a data: URL; file ids are refused).
json::Value chat_content(const json::Value &content, const std::string &path) {
    if (content.is_string()) return content;
    if (!content.is_array())
        refuse(path, "'" + path + "' must be a string or an array of parts, got " + json::type_name(content.type()));
    json::Value parts = json::Value::array();
    const std::vector<json::Value> &input_parts = content.as_array(path);
    for (size_t k = 0; k < input_parts.size(); ++k) {
        const std::string part_path = path + "[" + std::to_string(k) + "]";
        const json::Value &part = input_parts[k];
        const std::string type = item_type(part, part_path);
        if (type == "input_text" || type == "output_text") {
            parts.push(text_part(required_string(part, "text", part_path)));
        } else if (type == "input_image") {
            if (find_set(part, "file_id"))
                refuse(field_path(part_path, "file_id"), "input_image by file_id is not supported (send image_url, "
                                                         "a data: URL)");
            json::Value url = json::Value::object();
            url.set("url", json::Value::string(required_string(part, "image_url", part_path)));
            json::Value image = json::Value::object();
            image.set("type", json::Value::string("image_url"));
            image.set("image_url", std::move(url));
            parts.push(std::move(image));
        } else {
            refuse(field_path(part_path, "type"), "content part type '" + type + "' is not supported (input_text, "
                                                  "output_text, input_image)");
        }
    }
    return parts;
}

// An assistant message's text: a string, or its output_text parts joined.
std::string assistant_text(const json::Value &content, const std::string &path) {
    if (content.is_string()) return content.as_string(path);
    if (!content.is_array())
        refuse(path, "'" + path + "' must be a string or an array of parts, got " + json::type_name(content.type()));
    std::string text;
    const std::vector<json::Value> &parts = content.as_array(path);
    for (size_t k = 0; k < parts.size(); ++k) {
        const std::string part_path = path + "[" + std::to_string(k) + "]";
        const std::string type = item_type(parts[k], part_path);
        if (type != "output_text" && type != "input_text")
            refuse(field_path(part_path, "type"), "an assistant message holds text parts only, got '" + type + "'");
        text += required_string(parts[k], "text", part_path);
    }
    return text;
}

// A reasoning item's text: its reasoning_text content if any, else its summary_text parts, joined by blank lines.
// Encrypted-only reasoning has no text this server can read: empty.
std::string reasoning_text(const json::Value &item, const std::string &path) {
    std::string text;
    const auto collect = [&](const char *key, const char *part_type) {
        const json::Value *list = find_set(item, key);
        if (!list) return;
        const std::string list_path = field_path(path, key);
        if (!list->is_array()) refuse(list_path, "'" + list_path + "' must be an array");
        const std::vector<json::Value> &parts = list->as_array(list_path);
        for (size_t k = 0; k < parts.size(); ++k) {
            const std::string part_path = list_path + "[" + std::to_string(k) + "]";
            const std::string type = item_type(parts[k], part_path);
            if (type != part_type)
                refuse(field_path(part_path, "type"), "'" + part_path + ".type' must be '" + part_type + "', got '" +
                                                          type + "'");
            if (!text.empty()) text += "\n\n";
            text += required_string(parts[k], "text", part_path);
        }
    };
    collect("content", "reasoning_text");
    if (text.empty()) collect("summary", "summary_text");
    return text;
}

// The assistant turn being assembled from consecutive output items, in the template's order: reasoning, text, calls.
struct AssistantTurn {
    bool open = false;
    std::string reasoning, text;
    json::Value calls = json::Value::array();

    bool has_calls() const { return !calls.as_array("tool_calls").empty(); }
    // Appends the turn to messages (if one is open) and starts over.
    void flush_to(json::Value &messages) {
        if (!open) return;
        json::Value message = json::Value::object();
        message.set("role", json::Value::string("assistant"));
        if (!reasoning.empty()) message.set("reasoning_content", json::Value::string(reasoning));
        message.set("content", json::Value::string(text));
        if (has_calls()) message.set("tool_calls", calls);
        messages.push(std::move(message));
        *this = AssistantTurn();
    }
};

json::Value role_message(const char *role, json::Value content) {
    json::Value message = json::Value::object();
    message.set("role", json::Value::string(role));
    message.set("content", std::move(content));
    return message;
}

// A system / developer message that comes after the conversation started, or in a continuation, as a user turn. The
// template takes a system prompt first only, and changing the first request's system prompt would throw away the
// prompt cache of the whole conversation; OpenCode sends such a message when its instruction files change during a
// session (a merge rewrote one mid-session), and refusing it ended the client's run. The turn says what it is,
// so the model reads it as the client's instructions and not as the user's words.
json::Value folded_system_content(const std::string &role, json::Value content) {
    const std::string marker = "[" + role + " message from the client, sent after the conversation started]\n\n";
    if (content.is_string()) return json::Value::string(marker + content.as_string("content"));
    json::Value parts = json::Value::array();
    parts.push(text_part(marker));
    for (const json::Value &part : content.as_array("content")) parts.push(part);
    return parts;
}

// The input items as chat messages. System / developer messages before the conversation's first other item stay
// system messages (the chat parser joins them); later ones, and any in a continuation (its system prompt is the
// first request's), become user turns that say what they are (folded_system_content).
json::Value chat_messages(const json::Value &input, const std::string &instructions, bool continuation) {
    json::Value messages = json::Value::array();
    // Instructions render once, as the first request's system prompt; a continuation checks them through
    // settings_key instead.
    if (!instructions.empty() && !continuation) messages.push(role_message("system", json::Value::string(instructions)));
    if (input.is_string()) {
        messages.push(role_message("user", input));
        return messages;
    }
    if (!input.is_array())
        refuse("input", std::string("'input' must be a string or an array of items, got ") + json::type_name(input.type()));
    const std::vector<json::Value> &items = input.as_array("input");
    if (items.empty()) refuse("input", "'input' holds no items");
    AssistantTurn turn;
    bool conversation_started = false;  // an item other than a system / developer message seen
    for (size_t k = 0; k < items.size(); ++k) {
        const std::string path = "input[" + std::to_string(k) + "]";
        const json::Value &item = items[k];
        const std::string type = item_type(item, path);
        if (type == "message") {
            const std::string &role = required_string(item, "role", path);
            const json::Value *content = find_set(item, "content");
            if (!content) refuse(field_path(path, "content"), "'" + path + "' has no 'content'");
            const std::string content_path = field_path(path, "content");
            if (role == "system" || role == "developer") {
                if (continuation || conversation_started) {
                    turn.flush_to(messages);
                    messages.push(role_message("user", folded_system_content(role, chat_content(*content, content_path))));
                    conversation_started = true;
                    continue;
                }
                messages.push(role_message(role == "system" ? "system" : "developer",
                                           chat_content(*content, content_path)));
                continue;
            }
            conversation_started = true;
            if (role == "user") {
                turn.flush_to(messages);
                messages.push(role_message("user", chat_content(*content, content_path)));
            } else if (role == "assistant") {
                if (turn.has_calls()) turn.flush_to(messages);  // text after calls: a new turn
                turn.open = true;
                if (!turn.text.empty()) turn.text += "\n\n";
                turn.text += assistant_text(*content, content_path);
            } else {
                refuse(field_path(path, "role"), "'" + path + ".role' is '" + role + "'; supported: user, assistant, "
                       "system, developer");
            }
        } else if (type == "reasoning") {
            conversation_started = true;
            if (turn.has_calls() || !turn.text.empty()) turn.flush_to(messages);  // reasoning opens a new turn
            turn.open = true;
            const std::string reasoning = reasoning_text(item, path);
            if (!turn.reasoning.empty() && !reasoning.empty()) turn.reasoning += "\n\n";
            turn.reasoning += reasoning;
        } else if (type == "function_call") {
            conversation_started = true;
            turn.open = true;
            json::Value function = json::Value::object();
            function.set("name", json::Value::string(required_string(item, "name", path)));
            function.set("arguments", json::Value::string(required_string(item, "arguments", path)));
            json::Value call = json::Value::object();
            call.set("id", json::Value::string(required_string(item, "call_id", path)));
            call.set("type", json::Value::string("function"));
            call.set("function", std::move(function));
            turn.calls.push(std::move(call));
        } else if (type == "function_call_output") {
            conversation_started = true;
            turn.flush_to(messages);
            const json::Value *output = find_set(item, "output");
            if (!output) refuse(field_path(path, "output"), "'" + path + "' has no 'output'");
            json::Value message = json::Value::object();
            message.set("role", json::Value::string("tool"));
            message.set("tool_call_id", json::Value::string(required_string(item, "call_id", path)));
            message.set("content", chat_content(*output, field_path(path, "output")));
            messages.push(std::move(message));
        } else {
            refuse(field_path(path, "type"), "input item type '" + type + "' is not supported (message, reasoning, "
                   "function_call, function_call_output)");
        }
    }
    turn.flush_to(messages);
    return messages;
}

// Responses tools ({type: function, name, description, parameters, strict}) in the chat shape. strict is dropped:
// arguments are not constrained by the schema on either route.
json::Value chat_tools(const json::Value &tools) {
    if (!tools.is_array()) refuse("tools", std::string("'tools' must be an array, got ") + json::type_name(tools.type()));
    json::Value chat = json::Value::array();
    const std::vector<json::Value> &input_tools = tools.as_array("tools");
    for (size_t k = 0; k < input_tools.size(); ++k) {
        const std::string path = "tools[" + std::to_string(k) + "]";
        const json::Value &tool = input_tools[k];
        const std::string type = item_type(tool, path);
        if (type != "function")
            refuse(field_path(path, "type"), "tool type '" + type + "' is not supported (function tools only; "
                   "built-in tools run on OpenAI's servers)");
        json::Value function = json::Value::object();
        function.set("name", json::Value::string(required_string(tool, "name", path)));
        if (find_set(tool, "description"))
            function.set("description", json::Value::string(required_string(tool, "description", path)));
        if (const json::Value *parameters = find_set(tool, "parameters"))
            function.set("parameters", required_object(parameters, field_path(path, "parameters")));
        json::Value entry = json::Value::object();
        entry.set("type", json::Value::string("function"));
        entry.set("function", std::move(function));
        chat.push(std::move(entry));
    }
    return chat;
}

// text.format in the chat shape (response_format).
json::Value chat_response_format(const json::Value &format) {
    const std::string type = required_string(format, "type", "text.format");
    json::Value response_format = json::Value::object();
    response_format.set("type", json::Value::string(type));
    if (type == "json_schema") {
        json::Value spec = json::Value::object();
        for (const char *key : {"name", "schema", "strict"})
            if (const json::Value *value = find_set(format, key)) spec.set(key, *value);
        response_format.set("json_schema", std::move(spec));
    }
    return response_format;
}

}  // namespace

ResponsesCreate parse_responses_create(const json::Value &message) {
    if (!message.is_object())
        refuse("", std::string("a WebSocket message must be a JSON object, got ") + json::type_name(message.type()));
    const std::string type = required_string(message, "type", "");
    if (type != "response.create") refuse("type", "expected a message of type 'response.create', got '" + type + "'");
    // The request: under `response`, or the message's own fields.
    const json::Value *nested = find_set(message, "response");
    return parse_responses_request(nested ? required_object(nested, "response") : message);
}

ResponsesCreate parse_responses_request(const json::Value &request) {
    if (!request.is_object())
        refuse("", std::string("a Responses request must be a JSON object, got ") + json::type_name(request.type()));
    ResponsesCreate create;
    create.previous_response_id = optional_string(request, "previous_response_id", "");
    create.model = optional_string(request, "model", "");
    if (const json::Value *background = find_set(request, "background")) {
        if (!background->is_bool()) refuse("background", "'background' must be a boolean");
        if (background->as_bool("background")) refuse("background", "'background' responses are not supported");
    }
    if (find_set(request, "conversation"))
        refuse("conversation", "'conversation' is not supported; chain responses with previous_response_id");
    const std::string truncation = optional_string(request, "truncation", "");
    if (!truncation.empty() && truncation != "disabled")
        refuse("truncation", "truncation '" + truncation + "' is not supported, only 'disabled' (the server never "
               "drops context on its own)");
    const json::Value *input = find_set(request, "input");
    if (!input) refuse("input", "'input' is required");
    const std::string instructions = optional_string(request, "instructions", "");

    json::Value body = json::Value::object();
    body.set("messages", chat_messages(*input, instructions, !create.previous_response_id.empty()));
    json::Value settings = json::Value::object();
    settings.set("instructions", json::Value::string(instructions));
    if (const json::Value *tools = find_set(request, "tools")) {
        json::Value chat = chat_tools(*tools);
        settings.set("tools", chat);
        body.set("tools", std::move(chat));
    }
    if (const json::Value *tool_choice = find_set(request, "tool_choice")) {
        if (!tool_choice->is_string())
            refuse("tool_choice", "a named tool_choice is not supported; 'tool_choice' must be \"auto\" or \"none\"");
        settings.set("tool_choice", *tool_choice);
        body.set("tool_choice", *tool_choice);
    }
    // Checked by the chat parser, under its own names.
    if (const json::Value *max_output = find_set(request, "max_output_tokens")) body.set("max_tokens", *max_output);
    for (const char *key : {"temperature", "top_p", "top_k", "min_p", "seed", "stop"})
        if (const json::Value *value = find_set(request, key)) body.set(key, *value);
    if (const json::Value *reasoning = find_set(request, "reasoning")) {
        required_object(reasoning, "reasoning");
        if (const json::Value *effort = find_set(*reasoning, "effort")) body.set("reasoning_effort", *effort);
        if (const json::Value *budget = find_set(*reasoning, "max_tokens")) {
            json::Value chat_reasoning = json::Value::object();
            chat_reasoning.set("max_tokens", *budget);
            body.set("reasoning", std::move(chat_reasoning));
        }
        settings.set("reasoning", *reasoning);
    }
    if (const json::Value *text = find_set(request, "text")) {
        required_object(text, "text");
        if (const json::Value *format = find_set(*text, "format")) {
            body.set("response_format", chat_response_format(required_object(format, "text.format")));
            settings.set("format", *format);
        }
    }
    create.chat_body = std::move(body);
    create.settings_key = settings.dump();
    return create;
}

std::string responses_error_event(int status, const std::string &code, const std::string &message,
                                  const std::string &param) {
    STRIX_CHECK(status >= 400 && status <= 599, "responses_error_event: status ", status, " is not an error status");
    STRIX_CHECK(!code.empty(), "responses_error_event: empty error code (message '", message, "')");
    json::Value error = json::Value::object();
    error.set("type", json::Value::string(code == "previous_response_not_found" ? "invalid_request_error" : code));
    error.set("code", json::Value::string(code));
    error.set("message", json::Value::string(message));
    error.set("param", param.empty() ? json::Value() : json::Value::string(param));
    json::Value event = json::Value::object();
    event.set("type", json::Value::string("error"));
    event.set("status", json::Value::integer(status));
    event.set("error", std::move(error));
    return event.dump();
}

ResponsesStream::ResponsesStream(std::string response_id, std::string model, std::string previous_response_id,
                                 int64_t created_at, Send send)
    : response_id_(std::move(response_id)), model_(std::move(model)),
      previous_response_id_(std::move(previous_response_id)), created_at_(created_at), send_(std::move(send)) {
    STRIX_CHECK(response_id_.rfind("resp_", 0) == 0 && response_id_.size() > 5,
                "ResponsesStream: response id '", response_id_, "' must start with 'resp_'");
    STRIX_CHECK(send_ != nullptr, "ResponsesStream: no send function for response ", response_id_);
}

json::Value ResponsesStream::response_object(const std::string &status) const {
    json::Value response = json::Value::object();
    response.set("id", json::Value::string(response_id_));
    response.set("object", json::Value::string("response"));
    response.set("created_at", json::Value::integer(created_at_));
    response.set("status", json::Value::string(status));
    response.set("model", json::Value::string(model_));
    response.set("previous_response_id",
                 previous_response_id_.empty() ? json::Value() : json::Value::string(previous_response_id_));
    response.set("output", finished_items_);
    if (!usage_.is_null()) response.set("usage", usage_);
    return response;
}

json::Value ResponsesStream::item_event(const char *type) const {
    json::Value event = json::Value::object();
    event.set("type", json::Value::string(type));
    event.set("item_id", json::Value::string(open_item_id_));
    event.set("output_index", json::Value::integer((int64_t)finished_items_.as_array("output").size()));
    return event;
}

bool ResponsesStream::emit(json::Value event) {
    if (!connected_) return false;
    event.set("sequence_number", json::Value::integer(next_sequence_++));
    const json::Value *type = event.find("type");
    STRIX_CHECK(type && type->is_string(), "ResponsesStream::emit: an event without a string type (response ",
                response_id_, "): ", event.dump());
    connected_ = send_(type->as_string("type"), event.dump());
    return connected_;
}

bool ResponsesStream::start() {
    for (const char *type : {"response.created", "response.in_progress"}) {
        json::Value event = json::Value::object();
        event.set("type", json::Value::string(type));
        event.set("response", response_object("in_progress"));
        if (!emit(std::move(event))) return false;
    }
    return true;
}

bool ResponsesStream::open_item(ItemKind kind, const ToolCallOut *call) {
    STRIX_CHECK(kind != ItemKind::None, "ResponsesStream::open_item: no item kind (response ", response_id_, ")");
    STRIX_CHECK((kind == ItemKind::FunctionCall) == (call != nullptr), "ResponsesStream::open_item: a function_call "
                "item needs its call and no other item takes one (response ", response_id_, ")");
    if (!close_item()) return false;
    // Item ids: the response id's suffix and the item's output index, so they are unique within and across responses.
    const std::string suffix = response_id_.substr(5) + "_" + std::to_string(finished_items_.as_array("output").size());
    json::Value item = json::Value::object();
    if (kind == ItemKind::Reasoning) {
        open_item_id_ = "rs_" + suffix;
        item.set("type", json::Value::string("reasoning"));
        item.set("id", json::Value::string(open_item_id_));
        item.set("summary", json::Value::array());
    } else if (kind == ItemKind::Message) {
        open_item_id_ = "msg_" + suffix;
        item.set("type", json::Value::string("message"));
        item.set("id", json::Value::string(open_item_id_));
        item.set("status", json::Value::string("in_progress"));
        item.set("role", json::Value::string("assistant"));
        item.set("content", json::Value::array());
    } else {
        open_item_id_ = "fc_" + suffix;
        open_call_id_ = call->id, open_call_name_ = call->name;
        item.set("type", json::Value::string("function_call"));
        item.set("id", json::Value::string(open_item_id_));
        item.set("status", json::Value::string("in_progress"));
        item.set("call_id", json::Value::string(open_call_id_));
        item.set("name", json::Value::string(open_call_name_));
        item.set("arguments", json::Value::string(""));
    }
    open_kind_ = kind;
    open_text_.clear();
    json::Value added = json::Value::object();
    added.set("type", json::Value::string("response.output_item.added"));
    added.set("output_index", json::Value::integer((int64_t)finished_items_.as_array("output").size()));
    added.set("item", std::move(item));
    if (!emit(std::move(added))) return false;
    if (kind != ItemKind::Message) return true;
    json::Value part_added = item_event("response.content_part.added");
    part_added.set("content_index", json::Value::integer(0));
    json::Value part = json::Value::object();
    part.set("type", json::Value::string("output_text"));
    part.set("text", json::Value::string(""));
    part.set("annotations", json::Value::array());
    part_added.set("part", std::move(part));
    return emit(std::move(part_added));
}

bool ResponsesStream::close_item() {
    if (open_kind_ == ItemKind::None) return true;
    json::Value item = json::Value::object();
    if (open_kind_ == ItemKind::Reasoning) {
        json::Value done = item_event("response.reasoning_text.done");
        done.set("content_index", json::Value::integer(0));
        done.set("text", json::Value::string(open_text_));
        if (!emit(std::move(done))) return false;
        // The text goes both in `content` (reasoning_text, the raw reasoning) and in `summary` (one summary_text
        // part), with `encrypted_content` null: that is how OpenCode 2 sends a reasoning item back in the next step's
        // input, and it sends only the new items with previous_response_id when the last response's output items
        // match what it sends back. With an empty summary every step went out whole.
        json::Value raw_part = json::Value::object();
        raw_part.set("type", json::Value::string("reasoning_text"));
        raw_part.set("text", json::Value::string(open_text_));
        json::Value content = json::Value::array();
        content.push(std::move(raw_part));
        json::Value summary_part = json::Value::object();
        summary_part.set("type", json::Value::string("summary_text"));
        summary_part.set("text", json::Value::string(open_text_));
        json::Value summary = json::Value::array();
        summary.push(std::move(summary_part));
        item.set("type", json::Value::string("reasoning"));
        item.set("id", json::Value::string(open_item_id_));
        item.set("summary", std::move(summary));
        item.set("content", std::move(content));
        item.set("encrypted_content", json::Value::null());
    } else if (open_kind_ == ItemKind::Message) {
        json::Value text_done = item_event("response.output_text.done");
        text_done.set("content_index", json::Value::integer(0));
        text_done.set("text", json::Value::string(open_text_));
        if (!emit(std::move(text_done))) return false;
        json::Value part = json::Value::object();
        part.set("type", json::Value::string("output_text"));
        part.set("text", json::Value::string(open_text_));
        part.set("annotations", json::Value::array());
        json::Value part_done = item_event("response.content_part.done");
        part_done.set("content_index", json::Value::integer(0));
        part_done.set("part", part);
        if (!emit(std::move(part_done))) return false;
        json::Value content = json::Value::array();
        content.push(std::move(part));
        item.set("type", json::Value::string("message"));
        item.set("id", json::Value::string(open_item_id_));
        item.set("status", json::Value::string("completed"));
        item.set("role", json::Value::string("assistant"));
        item.set("content", std::move(content));
    } else {
        json::Value done = item_event("response.function_call_arguments.done");
        done.set("arguments", json::Value::string(open_text_));
        if (!emit(std::move(done))) return false;
        item.set("type", json::Value::string("function_call"));
        item.set("id", json::Value::string(open_item_id_));
        item.set("status", json::Value::string("completed"));
        item.set("call_id", json::Value::string(open_call_id_));
        item.set("name", json::Value::string(open_call_name_));
        item.set("arguments", json::Value::string(open_text_));
    }
    json::Value item_done = json::Value::object();
    item_done.set("type", json::Value::string("response.output_item.done"));
    item_done.set("output_index", json::Value::integer((int64_t)finished_items_.as_array("output").size()));
    item_done.set("item", item);
    finished_items_.push(std::move(item));
    open_kind_ = ItemKind::None;
    open_text_.clear();
    return emit(std::move(item_done));
}

bool ResponsesStream::on_events(const std::vector<OutputEvent> &events) {
    for (const OutputEvent &event : events) {
        switch (event.kind) {
        case OutputEvent::Kind::ToolCallStart:  // a streamed call: its arguments follow as ToolCallArgs
            if (!open_item(ItemKind::FunctionCall, &event.call)) return false;
            continue;
        case OutputEvent::Kind::ToolCall: {  // a whole call: its arguments as one delta, then closed
            if (!open_item(ItemKind::FunctionCall, &event.call)) return false;
            STRIX_CHECK(event.call.arguments.is_object(), "ResponsesStream::on_events: tool call '", event.call.name,
                        "' has ", json::type_name(event.call.arguments.type()), " arguments, expected an object (response ",
                        response_id_, ")");
            open_text_ = event.call.arguments.dump();
            json::Value delta = item_event("response.function_call_arguments.delta");
            delta.set("delta", json::Value::string(open_text_));
            if (!emit(std::move(delta)) || !close_item()) return false;
            continue;
        }
        case OutputEvent::Kind::ToolCallArgs: {
            STRIX_CHECK(open_kind_ == ItemKind::FunctionCall, "ResponsesStream::on_events: tool call arguments with no "
                        "call open (response ", response_id_, ")");
            open_text_ += event.text;
            json::Value delta = item_event("response.function_call_arguments.delta");
            delta.set("delta", json::Value::string(event.text));
            if (!emit(std::move(delta))) return false;
            continue;
        }
        case OutputEvent::Kind::Reasoning:
        case OutputEvent::Kind::Content: {
            const bool reasoning = event.kind == OutputEvent::Kind::Reasoning;
            const ItemKind kind = reasoning ? ItemKind::Reasoning : ItemKind::Message;
            if (open_kind_ != kind && !open_item(kind, nullptr)) return false;
            open_text_ += event.text;
            json::Value delta = item_event(reasoning ? "response.reasoning_text.delta" : "response.output_text.delta");
            delta.set("content_index", json::Value::integer(0));
            delta.set("delta", json::Value::string(event.text));
            if (!emit(std::move(delta))) return false;
            continue;
        }
        }
        STRIX_FAIL("ResponsesStream::on_events: unexpected output event kind ", (int)event.kind, " (response ",
                   response_id_, ")");
    }
    return true;
}

bool ResponsesStream::finish(const GenerationResult &result) {
    const std::string &reason = result.finish_reason;
    const bool completed = reason == "stop" || reason == "tool_calls";
    const bool incomplete = reason == "length" || reason == "cancelled";
    STRIX_CHECK(completed || incomplete || reason == "error", "ResponsesStream::finish: unexpected finish_reason '",
                reason, "' (response ", response_id_, ")");
    if (reason != "error" && !close_item()) return false;
    json::Value input_details = json::Value::object(), output_details = json::Value::object();
    input_details.set("cached_tokens", json::Value::integer(result.cached_tokens));
    output_details.set("reasoning_tokens", json::Value::integer(result.reasoning_tokens));
    usage_ = json::Value::object();
    usage_.set("input_tokens", json::Value::integer(result.prompt_tokens));
    usage_.set("input_tokens_details", std::move(input_details));
    usage_.set("output_tokens", json::Value::integer(result.completion_tokens));
    usage_.set("output_tokens_details", std::move(output_details));
    usage_.set("total_tokens", json::Value::integer(result.prompt_tokens + result.completion_tokens));
    json::Value event = json::Value::object();
    json::Value response;
    if (completed) {
        event.set("type", json::Value::string("response.completed"));
        response = response_object("completed");
    } else if (incomplete) {
        event.set("type", json::Value::string("response.incomplete"));
        response = response_object("incomplete");
        json::Value details = json::Value::object();
        details.set("reason", json::Value::string(reason == "length" ? "max_output_tokens" : "cancelled"));
        response.set("incomplete_details", std::move(details));
    } else {
        event.set("type", json::Value::string("response.failed"));
        response = response_object("failed");
        json::Value error = json::Value::object();
        error.set("code", json::Value::string(result.error_type.empty() ? "server_error" : result.error_type));
        error.set("message", json::Value::string(result.error));
        response.set("error", std::move(error));
    }
    event.set("response", std::move(response));
    return emit(std::move(event));
}

}  // namespace strix
