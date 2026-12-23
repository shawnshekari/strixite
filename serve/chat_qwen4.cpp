#include "serve/chat_qwen4.hpp"

#include "common/check.hpp"
#include "serve/unicode.hpp"

#include <algorithm>
#include <map>

namespace strix {

namespace {

constexpr const char *kEfforts[] = {"xhigh", "high", "low", "off"};
constexpr const char *kVisionTokens = "<|vision_start|><|image_pad|><|vision_end|>";
constexpr const char *kToolsProse =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
constexpr const char *kToolsFormatIntro = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
constexpr const char *kToolsFormatBody =
    "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

struct Segments {
    std::vector<ChatSegment> list;
    void scaffolding(std::string text) {
        if (!text.empty()) list.push_back({std::move(text), true});
    }
    void data(std::string text) {
        if (!text.empty()) list.push_back({std::move(text), false});
    }
    void append(std::vector<ChatSegment> &&more) {
        for (ChatSegment &s : more) list.push_back(std::move(s));
    }
};

// One message as rendered: its role after rule 2 and its JSON (reasoning looked up per rule 2).
struct Message {
    std::string role;
    const json::Value *json;
    std::string path;              // "messages[3]", for errors
    bool drop_reasoning = false;   // rule 3
};

std::string text_of(const json::Value &v, const std::string &path, const char *what) {
    STRIX_CHECK(v.is_string(), "chat protocol: '", path, "' (", what, ") must be a string, got ", json::type_name(v.type()));
    return v.as_string(path);
}

// A message's content (rule 6's "content"): null or absent renders nothing, a string is data, an array is parts
// (a string or a text part is data, an image part the vision tokens), anything else is data as its JSON text.
std::vector<ChatSegment> content_segments(const json::Value *content, const std::string &path, bool vision) {
    Segments out;
    if (!content || content->is_null()) return {};
    if (content->is_string()) {
        out.data(content->as_string(path));
        return std::move(out.list);
    }
    if (!content->is_array()) {
        out.data(content->dump_python());
        return std::move(out.list);
    }
    const auto &parts = content->as_array(path);
    for (size_t k = 0; k < parts.size(); ++k) {
        const std::string pp = path + "[" + std::to_string(k) + "]";
        const json::Value &part = parts[k];
        if (part.is_string()) {
            out.data(part.as_string(pp));
            continue;
        }
        STRIX_CHECK(part.is_object(), "chat protocol: '", pp, "' must be a string or an object, got ",
                    json::type_name(part.type()));
        const json::Value *type = part.find("type");
        const std::string kind = type && type->is_string() ? type->as_string(pp + ".type") : std::string();
        STRIX_CHECK(type && type->is_string(), "chat protocol: '", pp, ".type' must be a string, got ",
                    type ? json::type_name(type->type()) : "nothing");
        if (kind == "text") {
            const json::Value *text = part.find("text");
            if (text) out.data(text_of(*text, pp + ".text", "a text part's text"));
        } else if (kind == "image" || kind == "image_url") {
            STRIX_CHECK(vision, "chat protocol: '", pp, "' is an image part; vision is not served (config vision)");
            out.scaffolding(kVisionTokens);
        } else if (kind == "video" || kind == "video_url" || kind == "audio" || kind == "audio_url") {
            STRIX_FAIL("chat protocol: '", pp, "' is a ", kind, " part; video and audio are not served");
        } else {
            STRIX_FAIL("chat protocol: '", pp, ".type' is '", kind, "'; supported: text, image, image_url");
        }
    }
    return std::move(out.list);
}

// Rule 2: the message's role, with developer as system.
std::string role_of(const json::Value &m, const std::string &path) {
    STRIX_CHECK(m.is_object(), "chat protocol: '", path, "' must be an object, got ", json::type_name(m.type()));
    const json::Value *r = m.find("role");
    STRIX_CHECK(r != nullptr, "chat protocol: '", path, "' has no 'role'");
    const std::string role = text_of(*r, path + ".role", "the role");
    if (role == "developer") return "system";
    STRIX_CHECK(role == "system" || role == "user" || role == "assistant" || role == "tool", "chat protocol: '", path,
                ".role' is '", role, "'; supported: system, developer, user, assistant, tool");
    return role;
}

// A call id as the text the reference compares (rule 4): a string as is, an integer as its digits. Other values
// (null, booleans, floats, objects) have no key here.
std::optional<std::string> id_key(const json::Value *id) {
    if (!id) return std::nullopt;
    if (id->is_string()) return id->as_string("id");
    if (id->is_int()) return id->int_literal();
    return std::nullopt;
}

// An assistant's calls by id: the 1-based position of each call in tool_calls (every entry counts, an entry
// without a usable id is skipped, the first of two equal ids is kept).
std::map<std::string, size_t> call_positions(const json::Value *tool_calls) {
    std::map<std::string, size_t> index;
    if (!tool_calls || !tool_calls->is_array()) return index;
    const auto &calls = tool_calls->as_array("tool_calls");
    for (size_t k = 0; k < calls.size(); ++k) {
        if (!calls[k].is_object()) continue;
        if (const std::optional<std::string> key = id_key(calls[k].find("id"))) index.emplace(*key, k + 1);
    }
    return index;
}

// Rule 4 over the messages, in place. index: the call positions of the assistant turn before messages[0] (empty
// when there is none).
void reorder_tool_results(std::vector<Message> &msgs, std::map<std::string, size_t> index) {
    std::vector<Message> out;
    out.reserve(msgs.size());
    for (size_t k = 0; k < msgs.size();) {
        if (msgs[k].role == "assistant") index = call_positions(msgs[k].json->find("tool_calls"));
        if (msgs[k].role != "tool") {
            out.push_back(std::move(msgs[k++]));
            continue;
        }
        std::vector<std::pair<size_t, Message>> run;  // (position, message)
        bool unmatched = false;
        for (; k < msgs.size() && msgs[k].role == "tool"; ++k) {
            const json::Value &m = *msgs[k].json;
            const json::Value *id = m.find("tool_call_id");
            if (!id) id = m.find("id");
            const std::optional<std::string> key = id && !id->is_null() ? id_key(id) : std::nullopt;
            const auto hit = key ? index.find(*key) : index.end();
            unmatched = unmatched || hit == index.end();
            run.emplace_back(hit == index.end() ? 0 : hit->second, std::move(msgs[k]));
        }
        if (!unmatched)
            std::stable_sort(run.begin(), run.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        for (auto &[position, message] : run) out.push_back(std::move(message));
    }
    msgs = std::move(out);
}

// Rules 2 and 3: the messages with their roles, reasoning dropped where preserve_thinking is off.
std::vector<Message> normalized_messages(const json::Value &messages, const std::string &where, bool preserve_thinking) {
    STRIX_CHECK(messages.is_array(), "chat protocol: '", where, "' must be an array, got ", json::type_name(messages.type()));
    const auto &ms = messages.as_array(where);
    std::vector<Message> out;
    out.reserve(ms.size());
    for (size_t k = 0; k < ms.size(); ++k) {
        const std::string path = where + "[" + std::to_string(k) + "]";
        out.push_back({role_of(ms[k], path), &ms[k], path});
    }
    if (!preserve_thinking) {
        // A conversation without a user message keeps all its reasoning (no task boundary to go by).
        long last_user = -1;
        for (size_t k = 0; k < out.size(); ++k)
            if (out[k].role == "user") last_user = (long)k;
        for (long k = 0; k < last_user; ++k)
            if (out[(size_t)k].role == "assistant") out[(size_t)k].drop_reasoning = true;
    }
    return out;
}

// The reasoning's text: a string, or parts (a string or a text part gives its text, any other part its JSON text),
// or any other value's JSON text; null or absent is empty.
std::string reasoning_text(const json::Value *reasoning, const std::string &path) {
    if (!reasoning || reasoning->is_null()) return "";
    if (reasoning->is_string()) return reasoning->as_string(path);
    if (!reasoning->is_array()) return reasoning->dump_python();
    std::string out;
    const auto &parts = reasoning->as_array(path);
    for (size_t k = 0; k < parts.size(); ++k) {
        const json::Value &part = parts[k];
        const std::string pp = path + "[" + std::to_string(k) + "]";
        if (part.is_string()) {
            out += part.as_string(pp);
            continue;
        }
        const json::Value *type = part.is_object() ? part.find("type") : nullptr;
        const bool text_part = part.is_object() && (!type || type->is_null() || (type->is_string() && type->as_string(pp) == "text"));
        if (!text_part) {
            out += part.dump_python();
            continue;
        }
        if (const json::Value *text = part.find("text")) out += text_of(*text, pp + ".text", "a reasoning part's text");
    }
    return out;
}

// A call's arguments as (key, value) pairs in order: null or absent, or a string that is empty after stripping,
// is none; a string is parsed as JSON first; an object gives its members; an array of objects gives each one's
// members in turn. Anything else is refused - except the text of an object cut off before its end (see the header).
std::vector<std::pair<std::string, json::Value>> argument_pairs(const json::Value *arguments, const std::string &path) {
    if (!arguments || arguments->is_null()) return {};
    json::Value parsed;
    const json::Value *value = arguments;
    if (arguments->is_string()) {
        const std::string text = unicode::python_strip(arguments->as_string(path));
        if (text.empty()) return {};
        try {
            parsed = json::Value::parse(text);
        } catch (const Error &e) {
            for (const char *close : {"}", "\"}"}) {
                try {
                    if (json::Value::parse(text + close).is_object()) return {};
                } catch (const Error &) {
                    // not this closing either: the next one, then the refusal below
                }
            }
            STRIX_FAIL("chat protocol: '", path, "' is a string but not JSON: ", e.what());
        }
        value = &parsed;
    }
    std::vector<std::pair<std::string, json::Value>> pairs;
    if (value->is_object()) {
        for (const auto &[key, v] : value->as_object(path)) pairs.emplace_back(key, v);
        return pairs;
    }
    STRIX_CHECK(value->is_array(), "chat protocol: '", path, "' must be an object, an array of objects or a JSON "
                "string holding one, got ", json::type_name(value->type()));
    const auto &items = value->as_array(path);
    for (size_t k = 0; k < items.size(); ++k) {
        STRIX_CHECK(items[k].is_object(), "chat protocol: '", path, "[", k, "]' must be an object, got ",
                    json::type_name(items[k].type()));
        for (const auto &[key, v] : items[k].as_object(path)) pairs.emplace_back(key, v);
    }
    return pairs;
}

// Rule 6's call: "<tool_call>\n", the body as one data segment, "</tool_call>".
void render_call(const json::Value &call, const std::string &path, Segments &out) {
    STRIX_CHECK(call.is_object(), "chat protocol: '", path, "' must be an object, got ", json::type_name(call.type()));
    const json::Value *fn = call.find("function");
    const bool nested = fn && fn->is_object();
    const json::Value &holder = nested ? *fn : call;
    const std::string hp = nested ? path + ".function" : path;
    const json::Value *name = holder.find("name");
    const std::string name_text = name ? text_of(*name, hp + ".name", "the function name") : std::string();
    std::string body = "<function=" + name_text + ">\n";
    for (const auto &[key, value] : argument_pairs(holder.find("arguments"), hp + ".arguments"))
        body += "<parameter=" + key + ">\n" + (value.is_string() ? value.as_string(key) : value.dump_python()) +
                "\n</parameter>\n";
    body += "</function>\n";
    out.scaffolding("<tool_call>\n");
    out.data(std::move(body));
    out.scaffolding("</tool_call>");
}

// Rule 6's assistant content: the content's outer data text stripped of white space - from the front up to the
// first non-space character or vision tokens, the same from the back.
void trim_outer_text(std::vector<ChatSegment> &content) {
    for (ChatSegment &s : content) {
        if (s.scaffolding) break;
        s.text = unicode::python_lstrip(s.text);
        if (!s.text.empty()) break;
    }
    for (auto it = content.rbegin(); it != content.rend(); ++it) {
        if (it->text.empty()) continue;
        if (it->scaffolding) break;
        it->text = unicode::python_rstrip(it->text);
        if (!it->text.empty()) break;
    }
    content.erase(std::remove_if(content.begin(), content.end(), [](const ChatSegment &s) { return s.text.empty(); }),
                  content.end());
}

void render_assistant(const Message &m, bool vision, Segments &out) {
    const json::Value &j = *m.json;
    out.scaffolding("<|im_start|>assistant\n");
    std::vector<ChatSegment> content = content_segments(j.find("content"), m.path + ".content", vision);
    trim_outer_text(content);
    const json::Value *reasoning = j.find("reasoning_content");
    std::string reasoning_path = m.path + ".reasoning_content";
    if (!reasoning) reasoning = j.find("reasoning"), reasoning_path = m.path + ".reasoning";
    const std::string thought =
        m.drop_reasoning ? std::string() : drop_budget_stop(unicode::python_strip(reasoning_text(reasoning, reasoning_path)));
    out.scaffolding("<think>");
    out.data(thought);
    out.scaffolding("</think>");
    out.append(std::move(content));
    const json::Value *calls = j.find("tool_calls");
    if (calls && !calls->is_null()) {
        STRIX_CHECK(calls->is_array(), "chat protocol: '", m.path, ".tool_calls' must be an array, got ",
                    json::type_name(calls->type()));
        const auto &cs = calls->as_array(m.path + ".tool_calls");
        for (size_t k = 0; k < cs.size(); ++k) render_call(cs[k], m.path + ".tool_calls[" + std::to_string(k) + "]", out);
    }
    out.scaffolding("<|im_end|>");
    out.scaffolding("\n");
}

// The tools as rule 5 renders them: a tool with type "function" and a function as is, any other with a function as
// {"type": "function", "function": ...}, and a bare schema wrapped the same way.
std::vector<json::Value> normalized_tools(const json::Value *tools) {
    std::vector<json::Value> out;
    if (!tools || tools->is_null()) return out;
    STRIX_CHECK(tools->is_array(), "chat protocol: 'tools' must be an array, got ", json::type_name(tools->type()));
    const auto &ts = tools->as_array("tools");
    for (size_t k = 0; k < ts.size(); ++k) {
        const json::Value &t = ts[k];
        STRIX_CHECK(t.is_object(), "chat protocol: 'tools[", k, "]' must be an object, got ", json::type_name(t.type()));
        const json::Value *type = t.find("type"), *fn = t.find("function");
        if (fn && type && type->is_string() && type->as_string("type") == "function") {
            out.push_back(t);
            continue;
        }
        json::Value wrapped = json::Value::object();
        wrapped.set("type", json::Value::string("function"));
        wrapped.set("function", fn ? *fn : t);
        out.push_back(std::move(wrapped));
    }
    return out;
}

void render_tools_block(const std::vector<json::Value> &tools, Segments &out) {
    out.scaffolding(kToolsProse);
    for (const json::Value &t : tools) {
        out.data(t.dump_python());
        out.scaffolding("\n");
    }
    out.scaffolding(kToolsFormatIntro);
    out.scaffolding("<tool_call>\n");
    out.data(kToolsFormatBody);
    out.scaffolding("</tool_call>");
}

// The turns of rule 6. tools: rendered into the first message's turn (a system turn) when not empty.
void render_turns(const std::vector<Message> &msgs, const std::vector<json::Value> &tools, bool vision, Segments &out) {
    for (size_t k = 0; k < msgs.size(); ++k) {
        const Message &m = msgs[k];
        if (m.role == "assistant") {
            render_assistant(m, vision, out);
            continue;
        }
        out.scaffolding("<|im_start|>" + m.role + "\n");
        std::vector<ChatSegment> content = content_segments(m.json->find("content"), m.path + ".content", vision);
        const bool has_text = !content.empty();
        out.append(std::move(content));
        if (k == 0 && !tools.empty()) {
            STRIX_CHECK(m.role == "system", "chat protocol: the tools go into a system turn, but turn 0 is ", m.role);
            if (has_text) out.scaffolding("\n\n");
            render_tools_block(tools, out);
        }
        out.scaffolding(m.role == "tool" ? "\n<|im_end|>\n" : "<|im_end|>\n");
    }
}

void generation_prompt(const std::string &effort, Segments &out) {
    out.scaffolding("<|im_start|>assistant\n");
    out.scaffolding("<think>");
    if (effort == "off") out.scaffolding("</think>");
}

}  // namespace

std::string qwen4_effort(std::optional<bool> enable_thinking, const std::optional<std::string> &reasoning_effort) {
    if (reasoning_effort) {
        const bool known = std::any_of(std::begin(kEfforts), std::end(kEfforts),
                                       [&](const char *e) { return *reasoning_effort == e; });
        STRIX_CHECK(known, "chat protocol: reasoning_effort '", *reasoning_effort, "', expected xhigh, high, low or off");
    }
    if (!enable_thinking) return reasoning_effort.value_or("high");
    if (*enable_thinking) {
        STRIX_CHECK(reasoning_effort != "off", "chat protocol: conflicting thinking settings: enable_thinking true "
                    "with reasoning_effort 'off'");
        return reasoning_effort.value_or("high");
    }
    STRIX_CHECK(!reasoning_effort || *reasoning_effort == "off", "chat protocol: conflicting thinking settings: "
                "enable_thinking false with reasoning_effort '", reasoning_effort.value_or(""), "'");
    return "off";
}

std::vector<ChatSegment> encode_qwen4_chat(const json::Value &messages, const json::Value *tools,
                                           const ChatTemplateOptions &options, bool vision) {
    const std::string effort = qwen4_effort(options.enable_thinking, options.reasoning_effort);
    std::vector<Message> msgs = normalized_messages(messages, "messages", options.preserve_thinking.value_or(true));
    STRIX_CHECK(!msgs.empty(), "chat protocol: 'messages' is empty");
    reorder_tool_results(msgs, {});
    // Rule 5: the effort's system turn first; the tools go into it.
    json::Value effort_message = json::Value::object();
    effort_message.set("role", json::Value::string("system"));
    effort_message.set("content", json::Value::string("Reasoning effort is set to " + effort + "."));
    msgs.insert(msgs.begin(), Message{"system", &effort_message, "(the reasoning effort message)"});
    Segments out;
    render_turns(msgs, normalized_tools(tools), vision, out);
    if (options.add_generation_prompt) generation_prompt(effort, out);
    return std::move(out.list);
}

std::vector<ChatSegment> encode_qwen4_continuation(const json::Value &messages, const ChatTemplateOptions &options,
                                                   const std::vector<std::string> &prior_call_ids, bool vision) {
    const std::string effort = qwen4_effort(options.enable_thinking, options.reasoning_effort);
    STRIX_CHECK(options.preserve_thinking.value_or(true), "chat protocol continuation: preserve_thinking is off, but a "
                "continuation keeps the earlier turns' tokens as they are (their reasoning included)");
    std::vector<Message> msgs = normalized_messages(messages, "input", true);
    STRIX_CHECK(!msgs.empty(), "chat protocol continuation: no new messages - a continuation needs at least one");
    std::map<std::string, size_t> index;
    for (size_t k = 0; k < prior_call_ids.size(); ++k) index.emplace(prior_call_ids[k], k + 1);
    reorder_tool_results(msgs, std::move(index));
    Segments out;
    out.scaffolding("\n");  // the newline after the finished turn's <|im_end|>
    render_turns(msgs, {}, vision, out);
    if (options.add_generation_prompt) generation_prompt(effort, out);
    return std::move(out.list);
}

std::string segments_text(const std::vector<ChatSegment> &segments) {
    std::string text;
    for (const ChatSegment &s : segments) text += s.text;
    return text;
}

std::vector<int32_t> tokenize_segments(const Tokenizer &tok, const std::vector<ChatSegment> &segments) {
    std::vector<int32_t> ids;
    for (size_t k = 0; k < segments.size(); ++k) {
        const ChatSegment &s = segments[k];
        STRIX_CHECK(!s.text.empty(), "tokenize_segments: segment ", k, " of ", segments.size(), " is empty");
        const std::vector<int32_t> part =
            s.scaffolding ? tok.encode(s.text) : tok.encode(s.text, {{(size_t)0, s.text.size()}});
        ids.insert(ids.end(), part.begin(), part.end());
    }
    return ids;
}

}  // namespace strix
