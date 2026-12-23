#include "serve/http_server.hpp"

#include "common/check.hpp"
#include "serve/chat_qwen4.hpp"
#include "serve/chat_template.hpp"
#include "serve/log.hpp"
#include "serve/openai.hpp"
#include "serve/responses.hpp"
#include <httplib.h>  // third_party/cpp-httplib (vendored, SYSTEM include)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <optional>
#include <random>
#include <thread>

namespace strix {

namespace {

int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string random_id(const char *prefix) {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    static const char *kAlnum = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string s = prefix;
    for (int k = 0; k < 24; ++k) s += kAlnum[rng() % 62];
    return s;
}

// The engine's events for one request, handed to the HTTP thread through a queue.
class QueueSink : public GenerationSink {
public:
    struct Item {
        enum class Kind { Start, Progress, Events, Done } kind;
        PrefillProgress progress;
        std::vector<OutputEvent> events;
        GenerationResult result;
    };
    void on_start() override { push({Item::Kind::Start, {}, {}, {}}); }
    void on_prefill(const PrefillProgress &p) override { push({Item::Kind::Progress, p, {}, {}}); }
    void on_events(std::vector<OutputEvent> &events) override {
        push({Item::Kind::Events, {}, std::move(events), {}});
        events.clear();
    }
    void on_done(const GenerationResult &r) override { push({Item::Kind::Done, {}, {}, r}); }
    bool cancelled() override { return cancelled_.load(); }
    void cancel() { cancelled_ = true; }

    // Waits up to `timeout` for the next item; false on timeout.
    bool pop(Item &out, double timeout_s) {
        std::unique_lock<std::mutex> lock(mu_);
        if (!cv_.wait_for(lock, std::chrono::duration<double>(timeout_s), [&] { return !q_.empty(); })) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

private:
    void push(Item it) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            q_.push_back(std::move(it));
        }
        cv_.notify_one();
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> q_;
    std::atomic<bool> cancelled_{false};
};

void send_error(httplib::Response &res, int status, const std::string &msg, const std::string &type = "invalid_request_error",
                const std::string &param = {}) {
    res.status = status;
    res.set_content(error_body(msg, type, param), "application/json");
}

// A request the engine failed: the spent K/V generation budget is 503 with its own error type (the server is up
// and serves the conversation its slot holds; a restart reclaims the budget), anything else 500 server_error.
int engine_error_status(const GenerationResult &r) { return r.error_type == kErrorKvBudget ? 503 : 500; }
std::string engine_error_type(const GenerationResult &r) { return r.error_type.empty() ? "server_error" : r.error_type; }

// A request answered with an error before reaching the engine (no block - one line): 4xx the client's (warning),
// 5xx the server's (error).
void log_error(int64_t id, const httplib::Request &req, int status, const std::string &msg) {
    slog(status >= 500 ? LogLevel::Error : LogLevel::Warning, "Request %lld failed: %s %s from %s: %d - %s", (long long)id,
         req.method.c_str(), req.path.c_str(), req.remote_addr.c_str(), status, msg.c_str());
    slog(LogLevel::Info, "\xc2\xa0");  // a blank line after each request
}

// The top rows of a request's log block (GenerationRequest::log_header): where it came from and what it asked.
std::vector<std::pair<std::string, std::string>> header_rows(const httplib::Request &req, bool stream,
                                                             const std::string &model) {
    char from[256];
    std::snprintf(from, sizeof from, "%s, %s %s, %s KB, %s", req.remote_addr.c_str(), req.method.c_str(),
                  req.path.c_str(), fmt_rate(req.body.size() / 1e3, 1).c_str(), stream ? "streamed" : "not streamed");
    // The model asked for is only logged: any name is served, and responses carry the real one.
    return {{"from", from}, {"model", model.empty() ? "none requested" : "\"" + model + "\" requested"}};
}

// The max_tokens row: what the request gets, and why when that isn't what it asked for.
std::string max_tokens_text(const std::optional<int64_t> &asked, int64_t granted) {
    if (!asked) return fmt_n(granted) + " (none asked: the room the context leaves)";
    if (*asked > granted)
        return fmt_n(granted) + " (asked " + fmt_n(*asked) + ", clamped to the room the context leaves)";
    return fmt_n(granted);
}

// The sampling row: the values the request decodes with, and which of them it set itself (the rest are the server's
// defaults: generation_config.json or the conf) - so a report of odd output says what the client sent.
std::string sampling_text(const SamplingParams &s, bool seeded, const std::vector<std::string> &asked) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "temperature %g, top_p %g, top_k %lld", s.temperature, s.top_p, (long long)s.top_k);
    std::string out = buf;
    if (seeded) out += ", seed " + std::to_string(s.seed);
    if (asked.empty()) return out + " (none asked: server defaults)";
    std::string names;
    for (const std::string &a : asked) names += (names.empty() ? "" : ", ") + a;
    return out + " (asked: " + names + ")";
}

// logit_bias against the tokenizer (the API layer can't know its size): an id past it is a 400 naming it.
std::shared_ptr<const LogitBias> checked_logit_bias(const std::shared_ptr<const LogitBias> &b, int64_t n_valid) {
    if (b == nullptr || b->empty()) return nullptr;
    for (int32_t id : b->id)
        if (id >= n_valid)
            throw ApiError(400, "'logit_bias' token id " + std::to_string(id) + " is outside the vocabulary (ids 0.." +
                                    std::to_string(n_valid - 1) + ")",
                           "logit_bias");
    return b;
}

// The logit_bias row: how many tokens, how many pushed down / up and the strongest of each ("3 tokens: 2 down (to
// -100), 1 up (to +5)"; a direction with none is left out).
std::string logit_bias_text(const LogitBias &b) {
    int64_t down = 0, up = 0;
    float lowest = 0, highest = 0;
    for (float v : b.v) {
        if (v < 0) ++down, lowest = std::min(lowest, v);
        else ++up, highest = std::max(highest, v);
    }
    auto part = [](int64_t n, const char *dir, float extreme) {
        char buf[64];
        std::snprintf(buf, sizeof buf, " %s (to %+g)", dir, extreme);
        return fmt_n((long long)n) + buf;
    };
    std::string out = fmt_n((long long)b.id.size()) + " tokens:";
    if (down > 0) out += " " + part(down, "down", lowest);
    if (up > 0) out += std::string(down > 0 ? "," : "") + " " + part(up, "up", highest);
    return out;
}

}  // namespace

HttpServer::HttpServer(Engine &engine, const Tokenizer &tok, ServerConfig cfg)
    : engine_(engine), tok_(tok), cfg_(std::move(cfg)), started_(unix_now()), svr_(std::make_unique<httplib::Server>()) {
    STRIX_CHECK(cfg_.port >= 0 && cfg_.port <= 65535, "HttpServer: port ", cfg_.port);
    STRIX_CHECK(cfg_.keepalive_s > 0, "HttpServer: keepalive_s ", cfg_.keepalive_s);
    STRIX_CHECK(cfg_.request_read_timeout_s >= 1 && cfg_.request_read_timeout_s <= 3600,
                "HttpServer: request_read_timeout_s ", cfg_.request_read_timeout_s, ", expected 1..3600");
    // The sampling defaults (generation_config.json) seed every request that doesn't set them: a bad one fails
    // startup here, naming it, instead of every such request in the Sampler.
    try {
        Sampler probe(cfg_.defaults, 1);
    } catch (const std::exception &e) {
        STRIX_CHECK(false, "HttpServer: the sampling defaults (temperature ", cfg_.defaults.temperature, ", top_k ",
                    cfg_.defaults.top_k, ", top_p ", cfg_.defaults.top_p, ") are invalid: ", e.what());
    }
    svr_->set_payload_max_length(cfg_.max_body_bytes);
    // The default 5 s is httplib's, sized for local APIs: a multi-MB history over a weak Wi-Fi uplink can pause
    // longer than that mid-body (strixite #15).
    svr_->set_read_timeout(cfg_.request_read_timeout_s, 0);
    routes();
}

HttpServer::~HttpServer() { stop(); }

int HttpServer::bind() {
    const int port = cfg_.port == 0 ? svr_->bind_to_any_port(cfg_.host) : (svr_->bind_to_port(cfg_.host, cfg_.port) ? cfg_.port : -1);
    STRIX_CHECK(port > 0, "HttpServer: can't bind ", cfg_.host, ":", cfg_.port);
    return port;
}

void HttpServer::serve() { svr_->listen_after_bind(); }
void HttpServer::stop() {
    stopping_ = true;  // open /v1/responses connections end within their next poll
    if (svr_) svr_->stop();
}

HttpServer::PreparedChat HttpServer::prepare_chat(int64_t id, const httplib::Request &req, ChatRequest &cr,
                                                  const ResponsesConversation *history,
                                                  ResponsesConversation *prompt_out) {
    PreparedChat p;
    bool thinking_defaulted_off = false;
    std::string format_row;  // the response_format row of the log block, if one was asked
    std::string vision_note;  // the "vision" row of the log block, if the request carried images
    p.gen.logit_bias = checked_logit_bias(cr.logit_bias, tok_.size());
    // The server's thinking default (config `thinking`) for a request that doesn't say either way.
    if (!cfg_.thinking_default && !cr.template_options.enable_thinking.has_value() && !thinking_requested(cr)) {
        cr.template_options.enable_thinking = false;
        thinking_defaulted_off = true;
    }
    // Structured output: the response format compiled (or found compiled) here, on the HTTP thread; a schema
    // the compiler can't enforce is a 400 naming the keyword and where it is.
    if (cr.response_format != ChatRequest::ResponseFormat::Text) {
        const int64_t misses = grammars_.misses();
        try {
            p.gen.grammar = cr.response_format == ChatRequest::ResponseFormat::JsonObject
                              ? grammars_.any_object()
                              : grammars_.schema(cr.response_schema, "response_format.json_schema.schema");
        } catch (const Error &e) {
            // The check's own prefix (function, file:line, condition) goes to the log; the client gets the reason.
            const std::string full = e.what();
            const size_t at = full.find("failed: ");
            throw ApiError(400, at == std::string::npos ? full : full.substr(at + 8), "response_format");
        }
        format_row = std::string(cr.response_format == ChatRequest::ResponseFormat::JsonObject ? "json_object"
                                                                                                : "json_schema") +
                     (cr.response_schema_name.empty() ? "" : " '" + cr.response_schema_name + "'") + " (grammar " +
                     (grammars_.misses() > misses ? "compiled" : "cached") + ", " + fmt_n(grammars_.size()) +
                     " cached)";
    }
    STRIX_CHECK(history == nullptr || !history->tokens.empty(), "prepare_chat: request ", id,
                ": the stored conversation is empty");
    // The new turns' images (they render as pads), then - on a continuation - the stored conversation's images
    // ahead of them: the prompt's pads are in that order.
    const bool new_images = !cr.images.empty();  // image parts (parsed only when the server has a tower)
    if (prompt_out) {
        prompt_out->images = history ? history->images : std::vector<std::shared_ptr<const vision::ParsedImage>>{};
        for (const vision::ParsedImage &im : cr.images)
            prompt_out->images.push_back(std::make_shared<const vision::ParsedImage>(im));
    }
    if (history && !history->images.empty()) {
        std::vector<vision::ParsedImage> all;
        all.reserve(history->images.size() + cr.images.size());
        for (const std::shared_ptr<const vision::ParsedImage> &im : history->images) all.push_back(*im);
        for (vision::ParsedImage &im : cr.images) all.push_back(std::move(im));
        cr.images = std::move(all);
    }
    const bool vision = !cr.images.empty();
    // The prompt: the whole conversation rendered, or (history) the stored tokens and the new turns after them.
    const auto encode_prompt = [&] {
        std::vector<int32_t> more;
        try {
            if (cfg_.protocol == ChatProtocol::Qwen4) {
                // Segments, each tokenized on its own (serve/chat_qwen4.hpp): the joined text would tokenize
                // differently across segment boundaries.
                more = tokenize_segments(
                    tok_, history ? encode_qwen4_continuation(cr.messages, cr.template_options, history->call_ids,
                                                              new_images)
                                  : encode_qwen4_chat(cr.messages, cr.tools.is_null() ? nullptr : &cr.tools,
                                                      cr.template_options, vision));
            } else {
                std::vector<std::pair<size_t, size_t>> plain_spans;  // what the request wrote: never control tokens
                const std::string prompt =
                    history ? render_chat_continuation(cr.messages, cr.template_options, &plain_spans, new_images)
                            : render_chat(cr.messages, cr.tools.is_null() ? nullptr : &cr.tools, cr.template_options,
                                          &plain_spans, vision);
                more = tok_.encode(prompt, plain_spans);
            }
        } catch (const Error &e) {
            throw ApiError(400, e.what(), history ? "input" : "messages");
        }
        if (!history) {
            p.gen.prompt = std::move(more);
            return;
        }
        p.gen.prompt = history->tokens;
        p.gen.prompt.insert(p.gen.prompt.end(), more.begin(), more.end());
    };
    encode_prompt();
    // A user message last (not a tool result): the disk cache keeps this turn as a checkpoint.
    if (cr.messages.is_array() && !cr.messages.as_array("messages").empty()) {
        const json::Value &last = cr.messages.as_array("messages").back();
        const json::Value *role = last.find("role"), *content = last.find("content");
        const bool tool_results = content && content->is_string() &&
                                  content->as_string("content").rfind("<tool_response>", 0) == 0;
        p.gen.user_turn = role && role->is_string() && role->as_string("role") == "user" && !tool_results;
        // One message, no tools: nothing a later turn extends - its cache entries stay in RAM only.
        p.gen.one_shot = !history && cr.messages.as_array("messages").size() == 1 &&
                       (cr.tools.is_null() || (cr.tools.is_array() && cr.tools.as_array("tools").empty()));
    }
    p.gen.max_tokens = clamp_max_tokens(cr.max_tokens, (int64_t)p.gen.prompt.size(), engine_.capacity(), p.clamped);
    // No room to think (max_tokens <= the answer room, no budget asked): render without the think block.
    if (thinking_left_out(cr, p.gen.max_tokens)) {
        cr.template_options.enable_thinking = false;
        p.thinking_skipped = true;
        encode_prompt();
        p.gen.max_tokens = clamp_max_tokens(cr.max_tokens, (int64_t)p.gen.prompt.size(), engine_.capacity(), p.clamped);
    }
    if (prompt_out) prompt_out->tokens = p.gen.prompt;  // before the image pads expand
    if (vision) {
        // The image pipeline: decode + resize + pack on this thread for every image the server hasn't
        // decoded before (a repeat takes its grid from vision_memo_ and keeps its bytes - the engine
        // decodes it only if its prefill reaches the block), the template's single pad expanded to each
        // image's merged rows, and the mRoPE walk + the cache-key stream.
        // Every failure here is the client's image (a 400 naming what was expected).
        if (cfg_.vision == nullptr)
            throw ApiError(400, "image parts need the server's vision tower (config vision)", "messages");
        // The transient-RAM bound first, before any bytes decode (serve/vision_request.hpp
        // PreprocessGate): all slots held is a server-load refusal (503, retryable), not the
        // client's error. The slot releases when the vision block below unwinds.
        vision::PreprocessGate::Slot preprocess_slot;
        try {
            preprocess_slot = vision_gate_.acquire(cfg_.vision_preprocess_limit);
        } catch (const Error &e) {
            throw ApiError(503, e.what(), "messages", "server_error");
        }
        try {
            std::vector<vision::ServedImage> images = vision::prepare_images(std::move(cr.images), *cfg_.vision,
                                                                              &vision_memo_);
            int64_t decoded = 0;
            for (const vision::ServedImage &im : images) decoded += !im.prefill.pixel_values.empty();
            std::vector<int64_t> counts;
            counts.reserve(images.size());
            for (const vision::ServedImage &im : images) counts.push_back(im.merged_tokens);
            const int64_t pre_tokens = (int64_t)p.gen.prompt.size();
            p.gen.prompt = vision::expand_image_pads(p.gen.prompt, cfg_.vision->image_token_id, counts);
            vision::VisionPromptPlan plan =
                vision::plan_vision_prompt(p.gen.prompt, images, cfg_.vision->cfg,
                                           cfg_.vision->image_token_id, engine_.backend().max_positions());
            p.gen.image_pos3 = std::move(plan.pos3);
            p.gen.cache_key = std::move(plan.cache_prompt);
            p.gen.prefill_images.clear();
            for (vision::ServedImage &im : images)
                p.gen.prefill_images.push_back(PrefillImage{std::move(im.prefill), im.row_start, im.rows});
            // An image block is forwarded whole in one forward (the session's forward limit is
            // the chunk size): a server configured with a tiny chunk cannot serve big images.
            const int64_t max_block = engine_.backend().max_chunk();
            for (const PrefillImage &im : p.gen.prefill_images)
                if (im.rows > max_block)
                    throw ApiError(400,
                                   cat("the image expands to ", im.rows, " rows, past this server's "
                                       "forward chunk of ", max_block, " (config chunk) - it cannot "
                                       "be forwarded in one piece"),
                                   "messages");
            if (pre_tokens != (int64_t)p.gen.prompt.size())
                vision_note = std::to_string((long long)images.size()) +
                              (images.size() == 1 ? " image (" : " images (") +
                              std::to_string((long long)decoded) + " decoded, " +
                              std::to_string((long long)(images.size() - decoded)) + " known), " +
                              std::to_string((long long)plan.merged_rows_total) + " expanded rows (prompt " +
                              std::to_string((long long)pre_tokens) + " -> " +
                              std::to_string((long long)p.gen.prompt.size()) + " tokens, rope positions to " +
                              std::to_string((long long)plan.rope_positions_reached) + ")";
            p.gen.max_tokens = clamp_max_tokens(cr.max_tokens, (int64_t)p.gen.prompt.size(), engine_.capacity(),
                                              p.clamped);
        } catch (const Error &e) {
            throw ApiError(400, e.what(), "messages");
        } catch (const std::exception &e) {
            throw ApiError(400, e.what(), "messages");
        }
    }
    {
        const size_t msgs = cr.messages.is_array() ? cr.messages.as_array("messages").size() : 0;
        const size_t tools = cr.tools.is_array() ? cr.tools.as_array("tools").size() : 0;
        const bool thinking = !(cr.template_options.enable_thinking.has_value() && !*cr.template_options.enable_thinking);
        p.gen.log_header = header_rows(req, cr.stream, cr.model);
        p.gen.log_header.emplace_back("prompt", fmt_n((long long)p.gen.prompt.size()) + " tokens, " + fmt_n((long long)msgs) +
                                                  (msgs == 1 ? " message, " : " messages, ") + fmt_n((long long)tools) +
                                                  (tools == 1 ? " tool, thinking " : " tools, thinking ") +
                                                  (p.thinking_skipped      ? "skipped (no room)"
                                                   : thinking             ? "on"
                                                   : thinking_defaulted_off ? "off (server default)"
                                                                          : "off"));
        p.gen.log_header.emplace_back("max_tokens", max_tokens_text(cr.max_tokens, p.gen.max_tokens));
        p.gen.log_header.emplace_back("sampling", sampling_text(cr.sampling, cr.seeded, cr.sampling_asked));
        if (p.gen.logit_bias) p.gen.log_header.emplace_back("logit_bias", logit_bias_text(*p.gen.logit_bias));
        if (!format_row.empty()) p.gen.log_header.emplace_back("format", format_row);
        if (!vision_note.empty()) p.gen.log_header.emplace_back("vision", vision_note);
    }
    p.gen.id = id, p.gen.stream = cr.stream;
    if (!cr.seeded) cr.sampling.seed = std::random_device{}();
    p.gen.sampling = cr.sampling;
    p.tools = std::make_shared<json::Value>(cr.tools);  // outlives the request inside the engine
    p.gen.parser.thinking = !(cr.template_options.enable_thinking.has_value() && !*cr.template_options.enable_thinking);
    p.gen.parser.tools = p.tools->is_null() ? nullptr : p.tools.get();
    p.gen.parser.stop = cr.stop;
    p.gen.parser.id_seed = std::random_device{}();
    p.gen.parser.stream_calls = cr.stream;
    p.gen.thinking_budget = thinking_budget_for(cr, p.gen.max_tokens);
    if (cfg_.thinking_cap > 0 && !cr.thinking_budget.has_value() && p.gen.thinking_budget > cfg_.thinking_cap) {
        p.gen.thinking_budget = cfg_.thinking_cap;
        p.gen.thinking_budget_grace = cfg_.thinking_cap_grace;
        p.gen.log_header.emplace_back("thinking", cat("capped to ", fmt_n(cfg_.thinking_cap), " tokens (the answer's "
                                    "room was larger; +", fmt_n(cfg_.thinking_cap_grace), " grace to a sentence end)"));
    }
    return p;
}

namespace {

// One WebSocket connection's incoming messages, read on a thread of their own so a running response can see a
// response.cancel or the connection closing (httplib: one thread reads, any thread sends - send is mutex-guarded).
class WsInbox {
public:
    explicit WsInbox(httplib::ws::WebSocket &ws) : ws_(ws) {
        // A bounded read lets the reader notice stop() instead of sitting in read() for the connection's life; the
        // connection itself stays open while idle (httplib pings it).
        ws_.set_read_timeout(1);
        reader_ = std::thread([this] { run(); });
    }
    ~WsInbox() {
        stop_ = true;
        if (reader_.joinable()) reader_.join();
    }
    // Waits up to timeout_s for the next message; false on timeout. closed() says whether the connection is gone.
    bool pop(std::string &message, double timeout_s) {
        std::unique_lock<std::mutex> lock(mu_);
        if (!cv_.wait_for(lock, std::chrono::duration<double>(timeout_s), [&] { return !q_.empty() || closed_; }))
            return false;
        if (q_.empty()) return false;
        message = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    bool closed() {
        std::lock_guard<std::mutex> lock(mu_);
        return closed_ && q_.empty();
    }

private:
    // An exception must not leave this thread (it would end the process): a read that throws ends the connection.
    void run() {
        try {
            std::string message;
            while (!stop_) {
                const httplib::ws::ReadResult result = ws_.read(message);
                if (result == httplib::ws::Timeout) continue;
                if (result == httplib::ws::Fail) break;
                // A binary message is not a Responses message: kept as is, the JSON parse refuses it.
                std::lock_guard<std::mutex> lock(mu_);
                q_.push_back(std::move(message));
                cv_.notify_all();
            }
        } catch (const std::exception &e) {
            slog(LogLevel::Error, "WebSocket read failed: %s - closing the connection", e.what());
        } catch (...) {
            slog(LogLevel::Error, "WebSocket read failed with a non-standard exception - closing the connection");
        }
        std::lock_guard<std::mutex> lock(mu_);
        closed_ = true;
        cv_.notify_all();
    }
    httplib::ws::WebSocket &ws_;
    std::thread reader_;
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    bool closed_ = false;
};

// A message's `type`, or "" when it isn't a JSON object with a string type.
std::string message_type(const json::Value &m) {
    const json::Value *t = m.is_object() ? m.find("type") : nullptr;
    return t && t->is_string() ? t->as_string("type") : std::string();
}

}  // namespace

void HttpServer::serve_responses(const httplib::Request &upgrade, httplib::ws::WebSocket &ws) {
    // The conversations this connection can continue, newest last: a client chains from its newest response, so a
    // few are enough. Freed with the connection: after a reconnect or a restart the client gets
    // previous_response_not_found and sends the conversation whole.
    struct StoredConversation {
        std::string response_id, settings_key;
        ResponsesConversation conversation;  // the prompt and the response, closed with <|im_end|>
    };
    constexpr size_t kConversationsKept = 4;
    std::deque<StoredConversation> conversations;
    const int32_t im_end = tok_.id_of("<|im_end|>"), end_of_text = tok_.id_of("<|endoftext|>");
    const auto send = [&ws](const std::string &text) { return ws.send(text); };
    const ResponsesStream::Send send_event = [&ws](const std::string &, const std::string &text) {
        return ws.send(text);
    };
    const auto refuse = [&](int64_t id, const ApiError &e) {
        log_error(id, upgrade, e.status, e.what());
        const std::string code = e.type == "previous_response_not_found" ? e.type
                                 : e.status >= 500                      ? std::string("server_error")
                                                                        : std::string("invalid_request_error");
        send(responses_error_event(e.status, code, e.what(), e.param));
    };

    WsInbox inbox(ws);
    std::string text;
    while (!stopping_) {
        if (!inbox.pop(text, 0.5)) {
            if (inbox.closed()) return;
            continue;
        }
        const int64_t id = ++next_id_;
        std::shared_ptr<QueueSink> sink;  // set once the engine has the request
        try {
            json::Value message;
            try {
                message = json::Value::parse(text);
            } catch (const Error &e) {
                throw ApiError(400, std::string("WebSocket message: ") + e.what());
            }
            if (message_type(message) == "response.cancel") continue;  // nothing running: nothing to cancel
            const ResponsesCreate create = parse_responses_create(message);
            const StoredConversation *continued = nullptr;
            if (!create.previous_response_id.empty()) {
                for (const StoredConversation &c : conversations)
                    if (c.response_id == create.previous_response_id) continued = &c;
                const auto not_found = [&](const std::string &why) {
                    return ApiError(400, "previous_response_id '" + create.previous_response_id + "' " + why +
                                             " - send the conversation whole",
                                    "previous_response_id", "previous_response_not_found");
                };
                if (!continued)
                    throw not_found("is not known on this connection (it keeps only its last " +
                                    std::to_string(kConversationsKept) + " responses)");
                if (continued->settings_key != create.settings_key)
                    throw not_found("was rendered under other instructions, tools or reasoning settings");
            }
            ChatRequest cr = parse_chat_request(create.chat_body, cfg_.defaults, /*vision_enabled=*/cfg_.vision != nullptr, cfg_.protocol);
            cr.stream = true;  // events stream as they are generated, tool calls included
            cr.model = create.model;
            ResponsesConversation prompt;  // this request's prompt, kept with the response for the next step
            PreparedChat prepared = prepare_chat(id, upgrade, cr, continued ? &continued->conversation : nullptr, &prompt);
            prepared.gen.want_session_tokens = true;
            // The stream the engine's session will start with: an image prompt's is its cache-key stream.
            const std::vector<int32_t> fed_prompt =
                prepared.gen.image_pos3.empty() ? prepared.gen.prompt : prepared.gen.cache_key;
            const int64_t stored = continued ? (int64_t)continued->conversation.tokens.size() : 0;
            prepared.gen.log_header.emplace_back(
                "responses", continued ? cat("continues ", continued->response_id, " (", fmt_n(stored), " stored tokens + ",
                                             fmt_n((int64_t)prompt.tokens.size() - stored), " new)")
                                       : std::string("whole conversation (WebSocket)"));
            sink = std::make_shared<QueueSink>();
            try {
                engine_.submit(std::move(prepared.gen), sink);
            } catch (const std::exception &e) {
                sink.reset();
                throw ApiError(503, e.what(), "", "server_error");
            }

            const std::string response_id = random_id("resp_");
            ResponsesStream stream(response_id, cfg_.model_id, create.previous_response_id, unix_now(), send_event);
            bool connected = stream.start();
            std::vector<std::string> call_ids;  // the response's tool calls, for the conversation kept below
            QueueSink::Item item;
            for (;;) {
                // A connection runs one response at a time: response.cancel cancels it, anything else is refused.
                std::string incoming;
                while (inbox.pop(incoming, 0)) {
                    json::Value incoming_message;
                    try {
                        incoming_message = json::Value::parse(incoming);
                    } catch (const Error &) {
                    }  // not JSON: refused below like any other message
                    const std::string incoming_type = message_type(incoming_message);
                    if (incoming_type == "response.cancel") sink->cancel();
                    else if (connected)
                        connected = send(responses_error_event(
                            400, "invalid_request_error",
                            "a response is already in progress on this connection - '" +
                                (incoming_type.empty() ? std::string("(no type)") : incoming_type) + "' refused",
                            "type"));
                }
                if (!connected || inbox.closed()) sink->cancel();
                if (!sink->pop(item, 0.25)) continue;
                if (item.kind == QueueSink::Item::Kind::Events) {
                    for (const OutputEvent &e : item.events)
                        if (e.kind == OutputEvent::Kind::ToolCall || e.kind == OutputEvent::Kind::ToolCallStart)
                            call_ids.push_back(e.call.id);
                    if (connected) connected = stream.on_events(item.events);
                }
                if (item.kind == QueueSink::Item::Kind::Done) break;
            }
            sink.reset();  // the engine is done with the request
            const GenerationResult &result = item.result;
            if (connected) stream.finish(result);
            // Keep the conversation for the next step: the prompt as rendered (image pads not expanded), then the
            // tokens the session fed after the prompt it was given, closed with <|im_end|> as the template closes an
            // assistant turn (the end-of-turn token is in them only when a verify fed it).
            const std::vector<int32_t> &session = result.session_tokens;
            if (!session.empty()) {
                STRIX_CHECK(session.size() >= fed_prompt.size() &&
                                std::equal(fed_prompt.begin(), fed_prompt.end(), session.begin()),
                            "serve_responses: request ", id, ": the session's ", session.size(), " tokens do not "
                            "start with the ", fed_prompt.size(), " prompt tokens it was given");
                StoredConversation c{response_id, create.settings_key, std::move(prompt)};
                std::vector<int32_t> &tokens = c.conversation.tokens;
                tokens.insert(tokens.end(), session.begin() + (std::ptrdiff_t)fed_prompt.size(), session.end());
                if (tokens.back() == im_end || tokens.back() == end_of_text) tokens.pop_back();
                tokens.push_back(im_end);
                c.conversation.call_ids = std::move(call_ids);
                conversations.push_back(std::move(c));
                while (conversations.size() > kConversationsKept) conversations.pop_front();
            }
        } catch (const ApiError &e) {
            refuse(id, e);
        } catch (const std::exception &e) {
            // Past the request checks (a failed send, a check in the event writer): the running response is
            // cancelled and fails; the connection stays.
            if (sink) sink->cancel();
            refuse(id, ApiError(500, e.what(), "", "server_error"));
        }
        if (inbox.closed()) return;
    }
}

void HttpServer::routes() {
    svr_->Post("/v1/chat/completions", [this](const httplib::Request &req, httplib::Response &res) {
        const int64_t id = ++next_id_;
        ChatRequest cr;
        PreparedChat p;
        try {
            json::Value body;
            try {
                body = json::Value::parse(req.body);
            } catch (const Error &e) {
                throw ApiError(400, std::string("request body: ") + e.what());
            }
            cr = parse_chat_request(body, cfg_.defaults, /*vision_enabled=*/cfg_.vision != nullptr, cfg_.protocol);
            p = prepare_chat(id, req, cr);
        } catch (const ApiError &e) {
            log_error(id, req, e.status, e.what());
            return send_error(res, e.status, e.what(), e.type, e.param);
        } catch (const std::exception &e) {
            log_error(id, req, 500, e.what());
            return send_error(res, 500, e.what(), "server_error");
        }
        GenerationRequest &gen = p.gen;
        const bool clamped = p.clamped, thinking_skipped = p.thinking_skipped;
        const std::shared_ptr<json::Value> tools = p.tools;
        auto sink = std::make_shared<QueueSink>();
        const bool thinking_on = !(cr.template_options.enable_thinking.has_value() && !*cr.template_options.enable_thinking);
        const ResponseMeta meta{random_id("chatcmpl-"), cfg_.model_id, unix_now(),
                                thinking_skipped ? "skipped" : thinking_on ? "on" : "off"};
        try {
            engine_.submit(std::move(gen), sink);
        } catch (const std::exception &e) {
            log_error(id, req, 503, e.what());
            return send_error(res, 503, e.what(), "server_error");
        }
        const double keepalive = cfg_.keepalive_s;

        if (!cr.stream) {
            std::string reasoning, content;
            std::vector<ToolCallOut> calls;
            QueueSink::Item it;
            for (;;) {
                if (!sink->pop(it, 0.25)) {
                    if (req.is_connection_closed()) sink->cancel();
                    continue;
                }
                if (it.kind == QueueSink::Item::Kind::Events)
                    for (OutputEvent &e : it.events) {
                        if (e.kind == OutputEvent::Kind::Reasoning) reasoning += e.text;
                        else if (e.kind == OutputEvent::Kind::Content) content += e.text;
                        else if (e.kind == OutputEvent::Kind::ToolCall) calls.push_back(std::move(e.call));
                    }
                if (it.kind == QueueSink::Item::Kind::Done) break;
            }
            if (it.result.finish_reason == "error")
                return send_error(res, engine_error_status(it.result), it.result.error, engine_error_type(it.result));
            res.set_content(completion_body(meta, reasoning, content, calls, it.result, clamped), "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [sink, meta, clamped, keepalive, tools, rp = cr.return_progress](size_t, httplib::DataSink &out) {
            const auto frame = [&](const std::string &f) {
                if (!out.write(f.data(), f.size())) {
                    sink->cancel();
                    return false;
                }
                return true;
            };
            const auto send = [&](const std::string &data) { return frame("data: " + data + "\n\n"); };
            const auto comment = [&](const std::string &text) { return frame(": " + text + "\n\n"); };
            // The role chunk waits for the first output or the finish: a request that fails before its first token
            // (refused for K/V room in prefill) must not look like the start of a reply (strixite #43).
            bool role_sent = false;
            const auto send_role = [&]() {
                if (role_sent) return true;
                role_sent = true;
                json::Value first = json::Value::object();
                first.set("role", json::Value::string("assistant"));
                first.set("content", json::Value::string(""));
                return send(chunk_body(meta, first, nullptr));
            };
            int tool_index = 0;
            QueueSink::Item it;
            std::string progress;
            for (;;) {
                if (!sink->pop(it, keepalive)) {
                    if (!comment(progress.empty() ? "keep-alive" : progress)) return false;
                    continue;
                }
                switch (it.kind) {
                case QueueSink::Item::Kind::Start: progress = "started"; break;
                case QueueSink::Item::Kind::Progress:
                    progress = "prefill " + std::to_string(it.progress.processed) + "/" + std::to_string(it.progress.total);
                    if (rp) {
                        if (!send(prompt_progress_chunk_body(meta, false, it.progress))) return false;
                    } else if (!comment(progress)) {
                        return false;
                    }
                    break;
                case QueueSink::Item::Kind::Events:
                    if (!send_role()) return false;
                    for (size_t k = 0; k < it.events.size(); ++k) {
                        const OutputEvent &e = it.events[k];
                        json::Value d = json::Value::object();
                        if (e.kind == OutputEvent::Kind::Reasoning) d.set("reasoning_content", json::Value::string(e.text));
                        else if (e.kind == OutputEvent::Kind::Content) d.set("content", json::Value::string(e.text));
                        else {
                            json::Value tcs = json::Value::array();
                            if (e.kind == OutputEvent::Kind::ToolCall) {
                                tcs.push(tool_call_delta(e.call, tool_index++));
                            } else if (e.kind == OutputEvent::Kind::ToolCallStart) {
                                tcs.push(tool_call_start_delta(e.call, tool_index++));
                            } else {  // ToolCallArgs: consecutive pieces (one token can complete several), as one delta
                                std::string piece = e.text;
                                while (k + 1 < it.events.size() && it.events[k + 1].kind == OutputEvent::Kind::ToolCallArgs)
                                    piece += it.events[++k].text;
                                tcs.push(tool_call_args_delta(piece, tool_index - 1));
                            }
                            d.set("tool_calls", std::move(tcs));
                        }
                        if (!send(chunk_body(meta, d, nullptr))) return false;
                    }
                    break;
                case QueueSink::Item::Kind::Done: {
                    const GenerationResult &r = it.result;
                    // A failed request ends in an `error` event, then a finish chunk with finish_reason "error", and no
                    // [DONE]: SDKs that read the event or the error object raise, parsers that only read chunks see a
                    // finish that isn't "stop", and none takes the stream for a complete reply (strixite #43).
                    if (r.finish_reason == "error") {
                        if (frame("event: error\ndata: " + error_body(r.error, engine_error_type(r), "") + "\n\n"))
                            send(chunk_body(meta, json::Value::object(), "error"));
                    } else if (r.finish_reason != "cancelled") {
                        if (send_role() && send(chunk_body(meta, json::Value::object(), r.finish_reason.c_str())) &&
                            send(usage_chunk_body(meta, r, clamped))) {
                            frame("data: [DONE]\n\n");
                        }
                    }
                    out.done();
                    return true;
                }
                }
            }
        });
    });

    // Legacy completions: the raw prompt as is - no chat template, no
    // thinking or tool parsing; the same engine, queue, prefix reuse and prompt cache as chat.
    svr_->Post("/v1/completions", [this](const httplib::Request &req, httplib::Response &res) {
        const int64_t id = ++next_id_;
        CompletionRequest cr;
        GenerationRequest gen;
        bool clamped = false;
        try {
            json::Value body;
            try {
                body = json::Value::parse(req.body);
            } catch (const Error &e) {
                throw ApiError(400, std::string("request body: ") + e.what());
            }
            cr = parse_completion_request(body, cfg_.defaults);
            gen.logit_bias = checked_logit_bias(cr.logit_bias, tok_.size());
            try {
                gen.prompt = tok_.encode(cr.prompt);
            } catch (const Error &e) {
                throw ApiError(400, e.what(), "prompt");
            }
            gen.max_tokens = clamp_max_tokens(cr.max_tokens, (int64_t)gen.prompt.size(), engine_.capacity(), clamped);
        } catch (const ApiError &e) {
            log_error(id, req, e.status, e.what());
            return send_error(res, e.status, e.what(), e.type, e.param);
        } catch (const std::exception &e) {
            log_error(id, req, 500, e.what());
            return send_error(res, 500, e.what(), "server_error");
        }
        gen.log_header = header_rows(req, cr.stream, cr.model);
        gen.log_header.emplace_back("prompt", fmt_n((long long)gen.prompt.size()) + " tokens, raw completion (no chat template)");
        gen.log_header.emplace_back("max_tokens", max_tokens_text(cr.max_tokens, gen.max_tokens));
        gen.log_header.emplace_back("sampling", sampling_text(cr.sampling, cr.seeded, cr.sampling_asked));
        if (gen.logit_bias) gen.log_header.emplace_back("logit_bias", logit_bias_text(*gen.logit_bias));
        gen.id = id, gen.stream = cr.stream;
        gen.one_shot = true;  // a raw prompt: its cache entries stay in RAM (benchmarks send many unique ones)
        if (!cr.seeded) cr.sampling.seed = std::random_device{}();
        gen.sampling = cr.sampling;
        gen.parser.thinking = false;  // no think block: every token is text
        gen.parser.trim_ws = false;   // white space is part of a raw continuation
        gen.parser.tools = nullptr;
        gen.parser.stop = cr.stop;
        gen.parser.id_seed = 0;
        gen.thinking_budget = -1;
        auto sink = std::make_shared<QueueSink>();
        const ResponseMeta meta{random_id("cmpl-"), cfg_.model_id, unix_now(), ""};
        try {
            engine_.submit(std::move(gen), sink);
        } catch (const std::exception &e) {
            log_error(id, req, 503, e.what());
            return send_error(res, 503, e.what(), "server_error");
        }
        const double keepalive = cfg_.keepalive_s;

        if (!cr.stream) {
            std::string text;
            QueueSink::Item it;
            for (;;) {
                if (!sink->pop(it, 0.25)) {
                    if (req.is_connection_closed()) sink->cancel();
                    continue;
                }
                if (it.kind == QueueSink::Item::Kind::Events)
                    for (const OutputEvent &e : it.events)
                        if (e.is_text()) text += e.text;
                if (it.kind == QueueSink::Item::Kind::Done) break;
            }
            if (it.result.finish_reason == "error")
                return send_error(res, engine_error_status(it.result), it.result.error, engine_error_type(it.result));
            res.set_content(text_completion_body(meta, text, it.result, clamped), "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [sink, meta, clamped, keepalive, rp = cr.return_progress](size_t, httplib::DataSink &out) {
            const auto frame = [&](const std::string &f) {
                if (!out.write(f.data(), f.size())) {
                    sink->cancel();
                    return false;
                }
                return true;
            };
            QueueSink::Item it;
            std::string progress;
            for (;;) {
                if (!sink->pop(it, keepalive)) {
                    if (!frame(": " + (progress.empty() ? std::string("keep-alive") : progress) + "\n\n")) return false;
                    continue;
                }
                switch (it.kind) {
                case QueueSink::Item::Kind::Start: progress = "started"; break;
                case QueueSink::Item::Kind::Progress:
                    progress = "prefill " + std::to_string(it.progress.processed) + "/" + std::to_string(it.progress.total);
                    if (!frame(rp ? "data: " + prompt_progress_chunk_body(meta, true, it.progress) + "\n\n" : ": " + progress + "\n\n"))
                        return false;
                    break;
                case QueueSink::Item::Kind::Events:
                    for (const OutputEvent &e : it.events)
                        if (e.is_text() && !e.text.empty())
                            if (!frame("data: " + text_chunk_body(meta, e.text, nullptr) + "\n\n")) return false;
                    break;
                case QueueSink::Item::Kind::Done: {
                    const GenerationResult &r = it.result;
                    // Same ending as chat completions: an `error` event, a finish "error" chunk, no [DONE] (strixite #43).
                    if (r.finish_reason == "error") {
                        if (frame("event: error\ndata: " + error_body(r.error, engine_error_type(r), "") + "\n\n"))
                            frame("data: " + text_chunk_body(meta, "", "error") + "\n\n");
                    } else if (r.finish_reason != "cancelled") {
                        if (frame("data: " + text_chunk_body(meta, "", r.finish_reason.c_str()) + "\n\n") &&
                            frame("data: " + text_usage_chunk_body(meta, r, clamped) + "\n\n"))
                            frame("data: [DONE]\n\n");
                    }
                    out.done();
                    return true;
                }
                }
            }
        });
    });

    // The Responses API over WebSocket: each step sends only its new items after previous_response_id.
    svr_->WebSocket("/v1/responses", [this](const httplib::Request &req, httplib::ws::WebSocket &ws) {
        serve_responses(req, ws);
    });


    // The Responses API over plain HTTP: one request carrying the whole conversation. OpenCode sends it this way
    // even when its provider speaks WebSocket, and falls back to it for the rest of a session when the WebSocket
    // would not connect. previous_response_id is refused here: the stored conversations belong to a WebSocket
    // connection. "stream": true answers with the same events the WebSocket route sends, as SSE (one event: <type>
    // line and one data: <json> line per event); otherwise the finished response object is the body.
    svr_->Post("/v1/responses", [this](const httplib::Request &req, httplib::Response &res) {
        const int64_t id = ++next_id_;
        bool stream = false;
        PreparedChat p;
        try {
            json::Value body;
            try {
                body = json::Value::parse(req.body);
            } catch (const Error &e) {
                throw ApiError(400, std::string("request body: ") + e.what());
            }
            if (!body.is_object())
                throw ApiError(400, std::string("the request body must be a JSON object, got ") +
                                        json::type_name(body.type()));
            if (const json::Value *stream_field = body.find("stream"); stream_field && !stream_field->is_null()) {
                if (!stream_field->is_bool())
                    throw ApiError(400, std::string("'stream' must be a boolean, got ") +
                                            json::type_name(stream_field->type()), "stream");
                stream = stream_field->as_bool("stream");
            }
            const ResponsesCreate create = parse_responses_request(body);
            if (!create.previous_response_id.empty())
                throw ApiError(400, "previous_response_id '" + create.previous_response_id + "' cannot be continued "
                               "over HTTP: the stored conversations belong to a /v1/responses WebSocket connection - "
                               "send the conversation whole", "previous_response_id");
            ChatRequest cr = parse_chat_request(create.chat_body, cfg_.defaults, /*vision_enabled=*/cfg_.vision != nullptr, cfg_.protocol);
            cr.stream = stream;
            cr.model = create.model;
            p = prepare_chat(id, req, cr);
            p.gen.log_header.emplace_back("responses", "whole conversation (HTTP)");
        } catch (const ApiError &e) {
            log_error(id, req, e.status, e.what());
            return send_error(res, e.status, e.what(), e.type, e.param);
        } catch (const std::exception &e) {
            log_error(id, req, 500, e.what());
            return send_error(res, 500, e.what(), "server_error");
        }
        auto sink = std::make_shared<QueueSink>();
        try {
            engine_.submit(std::move(p.gen), sink);
        } catch (const std::exception &e) {
            log_error(id, req, 503, e.what());
            return send_error(res, 503, e.what(), "server_error");
        }
        const std::string response_id = random_id("resp_");
        const int64_t created_at = unix_now();

        if (!stream) {
            // The writer runs as it does for a stream; only its last event (response.completed, .incomplete or
            // .failed) is kept, and the response object inside it becomes the body.
            std::string last_event;
            try {
                ResponsesStream writer(response_id, cfg_.model_id, "", created_at,
                                       [&last_event](const std::string &, const std::string &event_json) {
                                           last_event = event_json;
                                           return true;
                                       });
                writer.start();
                QueueSink::Item item;
                for (;;) {
                    if (!sink->pop(item, 0.25)) {
                        if (req.is_connection_closed()) sink->cancel();
                        continue;
                    }
                    if (item.kind == QueueSink::Item::Kind::Events) writer.on_events(item.events);
                    if (item.kind == QueueSink::Item::Kind::Done) break;
                }
                const GenerationResult &result = item.result;
                if (result.finish_reason == "error")
                    return send_error(res, engine_error_status(result), result.error, engine_error_type(result));
                writer.finish(result);
                const json::Value event = json::Value::parse(last_event);
                const json::Value *response = event.find("response");
                STRIX_CHECK(response && response->is_object(), "POST /v1/responses: request ", id,
                            ": the last event carries no response object: ", last_event);
                res.set_content(response->dump(), "application/json");
            } catch (const std::exception &e) {
                sink->cancel();  // the engine ends the request on its own; the sink outlives this handler
                log_error(id, req, 500, e.what());
                send_error(res, 500, e.what(), "server_error");
            }
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [sink, id, response_id, created_at, model = cfg_.model_id,
                                                              keepalive = cfg_.keepalive_s](size_t, httplib::DataSink &out) {
            const auto frame = [&](const std::string &text) {
                if (!out.write(text.data(), text.size())) {
                    sink->cancel();
                    return false;
                }
                return true;
            };
            try {
                ResponsesStream writer(response_id, model, "", created_at,
                                       [&](const std::string &type, const std::string &event_json) {
                                           return frame("event: " + type + "\ndata: " + event_json + "\n\n");
                                       });
                if (!writer.start()) return false;
                QueueSink::Item item;
                for (;;) {
                    if (!sink->pop(item, keepalive)) {
                        if (!frame(": keep-alive\n\n")) return false;
                        continue;
                    }
                    if (item.kind == QueueSink::Item::Kind::Events && !writer.on_events(item.events)) return false;
                    if (item.kind == QueueSink::Item::Kind::Done) break;
                }
                if (!writer.finish(item.result)) return false;
                out.done();
                return true;
            } catch (const std::exception &e) {
                // Past the request checks (a check in the event writer): the response is cancelled and the
                // connection closed, so the client does not read the stream as a complete response.
                sink->cancel();
                slog(LogLevel::Error, "Request %lld failed: POST /v1/responses: %s - the stream is closed",
                     (long long)id, e.what());
                return false;
            }
        });
    });

    svr_->Get("/v1/models", [this](const httplib::Request &, httplib::Response &res) {
        json::Value m = json::Value::object();
        m.set("id", json::Value::string(cfg_.model_id));
        m.set("object", json::Value::string("model"));
        m.set("created", json::Value::integer(started_));
        m.set("owned_by", json::Value::string("strix-infer"));
        m.set("context_length", json::Value::integer(engine_.capacity()));
        json::Value data = json::Value::array();
        data.push(std::move(m));
        json::Value b = json::Value::object();
        b.set("object", json::Value::string("list"));
        b.set("data", std::move(data));
        res.set_content(b.dump(), "application/json");
    });

    svr_->Get("/health", [this](const httplib::Request &, httplib::Response &res) {
        const EngineStats s = engine_.stats();
        const std::string fatal = engine_.fatal_error();
        json::Value b = json::Value::object();
        // After a GpuFatalError: 503 and the error, until the process exits (strix_server) or forever (no on_fatal).
        if (!fatal.empty()) res.status = 503;
        // The K/V generation budget (kv-generations): what is left of it, and "degraded" (HTTP 200 - the server
        // is up and serves what its slots hold) once a slot's next switch would be refused, the shared parked
        // budget is spent (switches then save copies), or a request was refused. Only a restart reclaims; the
        // gauges in /metrics say the same over time.
        const BackendStats bs = engine_.backend_stats();
        const std::string kv_refusal = engine_.kv_budget_refusal();
        std::vector<std::string> kv_reasons;
        json::Value kv = json::Value::object();
        if (!bs.kv_generation_capacity.empty() && bs.kv_generation_capacity[0] > 1) {
            json::Value left = json::Value::array();
            for (size_t k = 0; k < bs.kv_generation_used.size() && k < bs.kv_generation_capacity.size(); ++k) {
                const int64_t l = bs.kv_generation_capacity[k] - 1 - bs.kv_generation_used[k];
                left.push(json::Value::integer(l));
                if (l <= 0)
                    kv_reasons.push_back(cat("slot ", k, " is at K/V generation ", bs.kv_generation_used[k], " of ",
                                             bs.kv_generation_capacity[k], " (its last): it serves only the "
                                             "conversation it holds"));
            }
            kv.set("generations_left", std::move(left));
            kv.set("generations_capacity", json::Value::integer(bs.kv_generation_capacity[0]));
            if (bs.parked_generation_capacity >= 0) {
                const int64_t pl = bs.parked_generation_capacity - bs.parked_generation_used;
                kv.set("parked_left", json::Value::integer(pl));
                if (pl <= 0)
                    kv_reasons.push_back(cat("the parked budget is spent (", bs.parked_generation_used, " of ",
                                             bs.parked_generation_capacity, "): a switch saves a copy, not pages"));
            }
        }
        if (!kv_refusal.empty()) kv_reasons.push_back("a request was refused: " + kv_refusal);
        if (!kv.as_object("kv_budget").empty() || s.kv_renewals > 0 || s.kv_renew_failures > 0) {
            kv.set("renewals", json::Value::integer(s.kv_renewals));  // soft K/V resets since startup
            if (s.kv_renew_failures > 0) {
                kv.set("renew_failures", json::Value::integer(s.kv_renew_failures));
                kv_reasons.push_back("a soft K/V reset failed (the log says why): a restart reclaims the budget");
            }
        }
        const bool kv_degraded = !kv_reasons.empty();
        if (kv_degraded) {
            json::Value why = json::Value::array();
            for (const std::string &r : kv_reasons) why.push(json::Value::string(r));
            kv.set("degraded", std::move(why));
            kv.set("action", json::Value::string(engine_.kv_renew_available()
                                                     ? "none: the session renews itself (the soft K/V reset) once the "
                                                       "running requests finish"
                                                     : "restart the server to reclaim the K/V generation budget"));
        }
        b.set("status", json::Value::string(!fatal.empty() ? "error" : kv_degraded ? "degraded" : "ok"));
        if (!fatal.empty()) b.set("error", json::Value::string(fatal));
        if (!kv.as_object("kv_budget").empty()) b.set("kv_budget", std::move(kv));
        if (!engine_.degraded().empty()) b.set("degraded", json::Value::string(engine_.degraded()));
        b.set("model", json::Value::string(cfg_.model_id));
        b.set("backend", json::Value::string(engine_.backend().describe()));
        // Vision (Phase D): what the served engine can answer, not what the config asked for.
        json::Value vis = json::Value::object();
        vis.set("enabled", json::Value::boolean(engine_.backend().has_vision()));
        b.set("vision", std::move(vis));
        b.set("context_length", json::Value::integer(engine_.capacity()));
        b.set("busy", json::Value::boolean(s.busy != 0));
        b.set("queued", json::Value::integer(s.queued));
        b.set("idle_seconds", json::Value::number(s.idle_seconds));
        b.set("live_tokens", json::Value::integer(s.live_tokens));
        // Slots (total-slots): each one's running request (0: idle) and the tokens its state holds.
        b.set("slots", json::Value::integer(s.slots));
        b.set("busy_slots", json::Value::integer(s.busy));
        json::Value per = json::Value::array();
        for (size_t k = 0; k < s.slot_request.size(); ++k) {
            json::Value o = json::Value::object();
            o.set("request", json::Value::integer(s.slot_request[k]));
            o.set("live_tokens", json::Value::integer(k < s.slot_live_tokens.size() ? s.slot_live_tokens[k] : 0));
            o.set("snapshot_pos", json::Value::integer(k < s.slot_snapshot_pos.size() ? s.slot_snapshot_pos[k] : -1));
            per.push(std::move(o));
        }
        b.set("slot_states", std::move(per));
        res.set_content(b.dump(), "application/json");
    });

    svr_->Get("/cache", [this](const httplib::Request &, httplib::Response &res) {
        const EngineStats s = engine_.stats();
        json::Value b = json::Value::object();
        b.set("hits", json::Value::integer(s.cache_hits));
        b.set("misses", json::Value::integer(s.cache_misses));
        b.set("prompt_tokens_saved", json::Value::integer(s.cached_tokens));
        b.set("live_tokens", json::Value::integer(s.live_tokens));
        json::Value snaps = json::Value::array();  // per slot (-1: none)
        for (int64_t v : s.slot_snapshot_pos) snaps.push(json::Value::integer(v));
        b.set("snapshot_pos", std::move(snaps));
        b.set("disk_hits", json::Value::integer(s.disk_hits));
        b.set("disk_tokens_saved", json::Value::integer(s.disk_tokens));
        if (const PromptCache *pc = engine_.prompt_cache()) {
            const PromptCacheStats d = pc->stats();
            json::Value disk = json::Value::object();
            disk.set("dir", json::Value::string(pc->dir()));
            disk.set("entries", json::Value::integer(d.entries));
            disk.set("ram_entries", json::Value::integer(d.ram_entries));
            disk.set("ram_bytes", json::Value::integer(d.ram_bytes));
            disk.set("spare_bytes", json::Value::integer(d.spare_bytes));
            disk.set("ram_hits", json::Value::integer(d.ram_hits));
            disk.set("ram_evicted", json::Value::integer(d.ram_evicted));
            disk.set("ram_only_dropped", json::Value::integer(d.ram_only_dropped));
            json::Value pts = json::Value::object();
            pts.set("held", json::Value::integer(d.points)), pts.set("bytes", json::Value::integer(d.point_bytes));
            pts.set("saved", json::Value::integer(d.point_puts)), pts.set("hits", json::Value::integer(d.point_hits));
            pts.set("dropped", json::Value::integer(d.points_dropped));
            pts.set("evicted", json::Value::integer(d.points_evicted));
            disk.set("resume_points", std::move(pts));
            disk.set("room_refused", json::Value::integer(d.room_refused));
            disk.set("room_waits", json::Value::integer(d.room_waits));
            disk.set("turn_buffers_reused", json::Value::integer(d.turn_buffers_reused));
            disk.set("disk_entries", json::Value::integer(d.disk_entries));
            disk.set("bytes", json::Value::integer(d.bytes));
            disk.set("max_bytes", json::Value::integer(d.max_bytes));
            disk.set("loads", json::Value::integer(d.loads));
            disk.set("writes", json::Value::integer(d.writes));
            disk.set("pending", json::Value::integer(d.pending));
            disk.set("evicted", json::Value::integer(d.evicted));
            disk.set("replaced", json::Value::integer(d.replaced));
            disk.set("bytes_written", json::Value::integer(d.bytes_written));
            disk.set("writes_evict", json::Value::integer(d.writes_evict));
            disk.set("writes_idle", json::Value::integer(d.writes_idle));
            disk.set("writes_shutdown", json::Value::integer(d.writes_shutdown));
            disk.set("rejected_space", json::Value::integer(d.rejected_space));
            disk.set("rejected_budget", json::Value::integer(d.rejected_budget));
            disk.set("rejected_queue", json::Value::integer(d.rejected_queue));
            disk.set("invalid", json::Value::integer(d.invalid));
            disk.set("write_failures", json::Value::integer(d.write_failures));
            b.set("disk", std::move(disk));
        }
        res.set_content(b.dump(), "application/json");
    });

    svr_->Get("/metrics", [this](const httplib::Request &, httplib::Response &res) {
        const EngineStats s = engine_.stats();
        std::string m;
        const auto metric = [&](const char *name, const char *type, const char *help, double v, const char *labels = "") {
            char buf[512];
            std::snprintf(buf, sizeof buf, "# HELP %s %s\n# TYPE %s %s\n%s%s %.17g\n", name, help, name, type, name, labels, v);
            m += buf;
        };
        const auto sample = [&](const char *name, const char *labels, double v) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s%s %.17g\n", name, labels, v);
            m += buf;
        };
        metric("strix_requests_total", "counter", "Chat completion requests by outcome.", (double)s.requests_ok, "{outcome=\"ok\"}");
        sample("strix_requests_total", "{outcome=\"error\"}", (double)s.requests_error);
        sample("strix_requests_total", "{outcome=\"cancelled\"}", (double)s.requests_cancelled);
        metric("strix_prompt_tokens_total", "counter", "Prompt tokens of finished prefills.", (double)s.prompt_tokens);
        metric("strix_prompt_tokens_cached_total", "counter", "Prompt tokens reused from the session.", (double)s.cached_tokens);
        metric("strix_prefill_tokens_total", "counter", "Prompt tokens prefilled.", (double)s.prefill_tokens);
        metric("strix_generated_tokens_total", "counter", "Tokens generated.", (double)s.generated_tokens);
        metric("strix_mtp_drafted_tokens_total", "counter", "MTP candidate tokens drafted.", (double)s.mtp_drafted_tokens);
        metric("strix_think_nudges_total", "counter", "Thinking nudges fed into a think block going in circles.",
               (double)s.think_nudges);
        metric("strix_think_end_blocked_total", "counter",
               "Ends of turn the guard took out inside the think block or a tool call while they were the top token.", (double)s.think_end_blocked);
        metric("strix_think_closed_for_call_total", "counter",
               "Think blocks the engine closed ahead of a tool call the model began inside them.", (double)s.think_closed_for_call);
        metric("strix_mtp_accepted_tokens_total", "counter", "MTP candidate tokens accepted.", (double)s.mtp_accepted_tokens);
        metric("strix_mtp_rollbacks_total", "counter", "MTP speculation rollbacks on rejection.", (double)s.mtp_rollbacks);
        metric("strix_mtp_rejections_total", "counter",
               "MTP rollbacks by the number of drafts accepted before the rejected one.", (double)s.mtp_reject_at[0],
               "{accepted=\"0\"}");
        for (int64_t i = 1; i < kMtpMaxDraft; ++i) {
            const std::string l = "{accepted=\"" + std::to_string(i) + (i == kMtpMaxDraft - 1 ? "+" : "") + "\"}";
            sample("strix_mtp_rejections_total", l.c_str(), (double)s.mtp_reject_at[i]);
        }
        const BackendStats bs = engine_.backend_stats();
        metric("strix_ngram_rows_requested_total", "counter", "PLE n-gram rows requested by forwards.",
               (double)bs.ngram_rows_requested);
        metric("strix_ngram_rows_unique_total", "counter", "Distinct PLE n-gram rows per gather, summed.",
               (double)bs.ngram_rows_unique);
        metric("strix_ngram_rows_cached_total", "counter",
               "Distinct rows served from the row cache (or the resident in-RAM table).",
               (double)bs.ngram_rows_cached);
        metric("strix_ngram_rows_read_total", "counter",
               "Distinct rows read from the table file (SSD / page cache; 0 when the table is resident).",
               (double)bs.ngram_rows_read);
        metric("strix_ngram_rows_prefetched_total", "counter",
               "Rows read from the table file into the row cache ahead of their gather (gathers count them as cached).",
               (double)bs.ngram_rows_prefetched);
        metric("strix_ple_prefetches_total", "counter", "PLE row prefetch jobs run.", (double)bs.ple_prefetches);
        metric("strix_ple_prefetch_seconds_total", "counter", "Time spent in PLE row prefetches.", bs.ple_prefetch_seconds);
        metric("strix_ple_prefetch_skipped_total", "counter", "PLE row prefetches skipped (queue full).",
               (double)bs.ple_prefetch_skipped);
        metric("strix_ple_gathers_total", "counter", "PLE row gathers.", (double)bs.ple_gathers);
        metric("strix_ple_gather_seconds_total", "counter", "Time spent gathering PLE rows.", bs.ple_gather_seconds);
        metric("strix_ple_wait_seconds_total", "counter", "Time forwards waited for PLE rows (the GPU idle).",
               bs.ple_wait_seconds);
        metric("strix_ple_wait_max_seconds", "gauge", "Longest single wait for PLE rows.", bs.ple_wait_max_seconds);
        metric("strix_vision_images_total", "counter", "Images through the vision tower (one forward each).",
               (double)bs.vision_images);
        metric("strix_vision_patches_total", "counter", "Patches the tower forwards ran over.",
               (double)bs.vision_patches);
        metric("strix_vision_merged_tokens_total", "counter", "Merged image tokens scattered into prompts by the tower.",
               (double)bs.vision_merged_tokens);
        metric("strix_vision_tower_seconds_total", "counter",
               "Time in vision tower runs (upload, tower, scatter; the journal line's span).", bs.vision_tower_seconds);
        metric("strix_vision_tower_max_seconds", "gauge", "Longest single vision tower run.", bs.vision_tower_max_seconds);
        metric("strix_mtp_acceptance_rate", "gauge", "MTP acceptance rate [0, 1].",
               s.mtp_drafted_tokens > 0 ? (double)s.mtp_accepted_tokens / (double)s.mtp_drafted_tokens : 0.0);
        metric("strix_prefill_seconds_total", "counter", "Time spent prefilling.", s.prefill_seconds);
        metric("strix_decode_seconds_total", "counter", "Time spent generating.", s.decode_seconds);
        metric("strix_cache_hits_total", "counter", "Requests that reused part of the session.", (double)s.cache_hits);
        metric("strix_cache_misses_total", "counter", "Requests prefilled from scratch.", (double)s.cache_misses);
        metric("strix_last_prefill_tokens_per_second", "gauge", "Prefill rate of the last request.", s.last_prefill_tps);
        metric("strix_last_decode_tokens_per_second", "gauge", "Decode rate of the last request.", s.last_decode_tps);
        metric("strix_queue_depth", "gauge", "Requests waiting.", (double)s.queued);
        metric("strix_busy", "gauge", "Requests running (0..strix_slots).", (double)s.busy);
        metric("strix_slots", "gauge", "Conversations served at once (total-slots).", (double)s.slots);
        metric("strix_verify_batches_total", "counter", "Batched MTP verifies across slots.", (double)s.verify_batches);
        metric("strix_verify_batch_runs_total", "counter",
               "Slots' runs in those batched verifies (/ batches = runs per batched forward).", (double)s.verify_batch_runs);
        metric("strix_verify_alone_total", "counter",
               "Verifies run alone because their conversation holds image rows (a shared forward takes scalar "
               "positions only).", (double)s.verify_alone);
        metric("strix_idle_seconds", "gauge",
               "Seconds since the last request finished; 0 while one runs or waits. Batch clients: wait for a gap here.",
               s.idle_seconds);
        metric("strix_live_tokens", "gauge", "Tokens held across all slots.", (double)s.live_tokens);
        metric("strix_kv_generation_used", "gauge", "K/V generation each slot is mapped in (one spent per "
               "conversation switch; capacity next to exhaustion, which refuses new conversations cleanly).",
               bs.kv_generation_used.empty() ? 0.0 : (double)bs.kv_generation_used[0],
               "{slot=\"0\"}");
        for (size_t k = 1; k < bs.kv_generation_used.size(); ++k) {
            const std::string l = "{slot=\"" + std::to_string(k) + "\"}";
            sample("strix_kv_generation_used", l.c_str(), (double)bs.kv_generation_used[k]);
        }
        metric("strix_kv_generation_capacity", "gauge", "K/V generations the slot's reservation holds "
               "(kv-generations; -1: the backend has no generation cursor).",
               bs.kv_generation_capacity.empty() ? -1.0 : (double)bs.kv_generation_capacity[0],
               "{slot=\"0\"}");
         for (size_t k = 1; k < bs.kv_generation_capacity.size(); ++k) {
             const std::string l = "{slot=\"" + std::to_string(k) + "\"}";
             sample("strix_kv_generation_capacity", l.c_str(), (double)bs.kv_generation_capacity[k]);
         }
         metric("strix_parked_generation_used", "gauge", "Parked K/V generations taken (one shared budget across "
                "slots, one per park; a resume or eviction never returns one - capacity next to exhaustion, which "
                "refuses a park cleanly).", (double)bs.parked_generation_used);
         metric("strix_parked_generation_capacity", "gauge", "Parked generations the reservation holds "
                "(= kv-generations, the shared budget; -1: the backend has no parked budget).",
                (double)bs.parked_generation_capacity);
         metric("strix_kv_renewals_total", "counter", "Soft K/V resets: the session rebuilt on the loaded model "
                "when the generation budget neared its end (kv-renew-margin); the generation gauges start over at "
                "each.", (double)s.kv_renewals);
         metric("strix_kv_renew_failures_total", "counter", "Soft K/V resets that failed (no further one runs in "
                "this process; exhaustion then refuses until a restart).", (double)s.kv_renew_failures);
         metric("strix_context_length", "gauge", "Positions the session holds.", (double)engine_.capacity());
        metric("strix_prompt_cache_disk_hits_total", "counter", "Requests resumed from the prompt cache (RAM or disk).", (double)s.disk_hits);
        metric("strix_prompt_cache_disk_tokens_total", "counter", "Prompt tokens restored from the prompt cache.", (double)s.disk_tokens);
        metric("strix_prompt_cache_export_seconds_total", "counter", "Time copying states out for the prompt cache.", s.export_seconds);
        if (const PromptCache *pc = engine_.prompt_cache()) {
            const PromptCacheStats d = pc->stats();
            metric("strix_prompt_cache_entries", "gauge", "Entries on disk.", (double)d.disk_entries);
            metric("strix_prompt_cache_bytes", "gauge", "Bytes on disk.", (double)d.bytes);
            metric("strix_prompt_cache_ram_entries", "gauge", "Entries in RAM.", (double)d.ram_entries);
            metric("strix_prompt_cache_ram_bytes", "gauge", "Host memory held by RAM entries.", (double)d.ram_bytes);
            metric("strix_prompt_cache_spare_bytes", "gauge", "Host memory held by spare buffers.", (double)d.spare_bytes);
            metric("strix_prompt_cache_ram_hits_total", "counter", "Entries resumed from RAM.", (double)d.ram_hits);
            metric("strix_prompt_cache_ram_evicted_total", "counter", "Entries that left RAM for lack of memory.", (double)d.ram_evicted);
            metric("strix_prompt_cache_ram_only_dropped_total", "counter",
                   "One-shot requests' entries that left RAM (never written to disk, by design).", (double)d.ram_only_dropped);
            metric("strix_prompt_cache_points", "gauge", "Resume points held in RAM (message boundaries, small state only).",
                   (double)d.points);
            metric("strix_prompt_cache_point_hits_total", "counter",
                   "Requests resumed from a resume point (a client edited an older message).", (double)d.point_hits);
            metric("strix_prompt_cache_room_refused_total", "counter",
                   "Saves skipped or disk loads refused: no room in RAM above the margin.", (double)d.room_refused);
            metric("strix_prompt_cache_room_waits_total", "counter",
                   "Polls make_room_for spent waiting for evicted entries' writes to give their RAM back.", (double)d.room_waits);
            metric("strix_prompt_cache_buffers_reused_total", "counter",
                   "Exports / loads given an on-disk entry's RAM buffer instead of a fresh mapping.", (double)d.buffers_reused);
            metric("strix_prompt_cache_prefaulted_total", "counter", "Spare buffers populated ahead of an export.", (double)d.prefaulted);
            metric("strix_prompt_cache_writes_total", "counter", "Entries written to disk.", (double)d.writes);
            metric("strix_prompt_cache_writes_by_rule_total", "counter", "Entries written to disk, by write rule.",
                   (double)d.writes_evict, "{rule=\"evict\"}");
            sample("strix_prompt_cache_writes_by_rule_total", "{rule=\"idle\"}", (double)d.writes_idle);
            sample("strix_prompt_cache_writes_by_rule_total", "{rule=\"shutdown\"}", (double)d.writes_shutdown);
            metric("strix_prompt_cache_bytes_written_total", "counter", "Bytes written to disk.", (double)d.bytes_written);
            metric("strix_prompt_cache_rejected_total", "counter", "Entries leaving RAM that weren't written, by reason.",
                   (double)d.rejected_space, "{reason=\"space\"}");
            sample("strix_prompt_cache_rejected_total", "{reason=\"budget\"}", (double)d.rejected_budget);
            sample("strix_prompt_cache_rejected_total", "{reason=\"queue\"}", (double)d.rejected_queue);
            metric("strix_prompt_cache_loads_total", "counter", "Entries loaded.", (double)d.loads);
            metric("strix_prompt_cache_load_seconds_total", "counter", "Time loading entries.", d.load_seconds);
            metric("strix_prompt_cache_write_seconds_total", "counter", "Time writing entries.", d.write_seconds);
            metric("strix_prompt_cache_evicted_total", "counter", "Entries evicted for room.", (double)d.evicted);
            metric("strix_prompt_cache_invalid_total", "counter", "Entries dropped as damaged or foreign.", (double)d.invalid);
        }
        res.set_content(m, "text/plain; version=0.0.4");
    });

    // One handler for every error status. 404 gets its JSON body; a 400 whose body never fully arrived gets turned
    // into the retryable 408 the client can act on (strixite #15: httplib answers the abandoned read itself,
    // before any route ran - an empty, unlogged 400, which OpenCode took for its own fault and stopped the
    // session; the OpenAI SDKs retry 408 and x-should-retry, not 400). Errors raised inside a route carry their own JSON and pass
    // through untouched, as do parse failures (which never get a POST's framing).
    svr_->set_error_handler([this](const httplib::Request &req, httplib::Response &res) {
        if (res.status == 404) {
            send_error(res, 404, "no route " + req.method + " " + req.path, "not_found_error");
            return;
        }
        if (res.status != 400 || !res.body.empty() || req.method != "POST" || req.target.empty()) return;
        const std::string content_length = req.get_header_value("Content-Length");
        if (!content_length.empty() && content_length.find_first_not_of("0123456789") != std::string::npos)
            return;  // a malformed Content-Length also reads as this empty 400 - that's the client's framing to fix, not a slow upload
        const std::string arrived = content_length.empty()
            ? std::to_string(req.body.size()) + " bytes arrived"
            : fmt_n((int64_t)req.body.size()) + " of " + content_length + " bytes arrived";
        slog(LogLevel::Warning, "Request failed: POST %s from %s: the body stopped arriving (read timeout %d s, %s) - "
             "answered 408 (retryable)", req.path.c_str(), req.remote_addr.c_str(), cfg_.request_read_timeout_s,
             arrived.c_str());
        send_error(res, 408, "the request body stopped arriving (read timeout " + std::to_string(cfg_.request_read_timeout_s) +
                             " s of silence on the connection" + (content_length.empty() ? "" : ", " + arrived) +
                             ") - the upload may be slow or the connection was lost; safe to retry", "api_error");
        res.set_header("x-should-retry", "true");
    });
}

}  // namespace strix
