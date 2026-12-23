#pragma once

// The HTTP surface on cpp-httplib: POST /v1/chat/completions and POST /v1/responses (JSON or SSE),
// GET /v1/models, /health, /metrics (Prometheus text), /cache (prefix-reuse counters). Requests are
// rendered and tokenized on the HTTP thread, then queued on the Engine; a streaming response relays the engine's
// events as they come, with SSE comment keep-alives while the request waits or prefills; a client that goes away
// cancels its request.

#include "serve/engine.hpp"
#include "serve/grammar_cache.hpp"
#include "serve/openai.hpp"
#include "serve/tokenizer.hpp"
#include "serve/vision_request.hpp"

#include <atomic>
#include <memory>
#include <string>

namespace httplib {
class Server;
struct Request;
namespace ws {
class WebSocket;
}
}

namespace strix {

struct ServerConfig {
    std::string host = "0.0.0.0";
    int port = 5300;
    std::string model_id = "qwen4-35b-a3b";
    ChatProtocol protocol = ChatProtocol::FlashNext;  // the served model's (chat_protocol_for_model_type)
    SamplingParams defaults;  // generation_config.json's
    // Thinking for requests that don't say (no enable_thinking in any spelling, no reasoning_effort, no budget): false
    // renders them without the think block (config `thinking`).
    bool thinking_default = true;
    // thinking-cap: the cap on thinking tokens for requests that name no budget of their own (0 = off). A request's own
    // budget always wins. thinking-cap-grace: past the cap, at most this many more thinking tokens while the engine
    // waits for a sentence end (GenerationRequest::thinking_budget_grace).
    int64_t thinking_cap = 0, thinking_cap_grace = 0;
    double keepalive_s = 10;  // SSE comment interval while nothing else is sent
    size_t max_body_bytes = 64u << 20;
    // Seconds a connection may go silent while its request body is still arriving before the read is abandoned and
    // the (retryable, x-should-retry) 408 goes out; inactivity per socket read, not total upload time (strixite #15:
    // httplib's 5 s default killed whole-history agent uploads over weak Wi-Fi with an empty, unlogged 400).
    int request_read_timeout_s = 30;
    // Vision (Phase D): non-null when the server loaded with vision on - the image parts parse, preprocess
    // (on the HTTP thread) and reach the engine; /health reports engine_.backend().has_vision().
    // vision_preprocess_limit (config vision-preprocess-limit): how many image preprocesses may run at once -
    // see vision::PreprocessGate (serve/vision_request.hpp).
    const vision::ServedVision *vision = nullptr;
    int64_t vision_preprocess_limit = 2;
};

class HttpServer {
public:
    HttpServer(Engine &engine, const Tokenizer &tok, ServerConfig cfg);
    ~HttpServer();
    // Binds (port 0 = any free port; returns the port) - then serve() blocks until stop().
    int bind();
    void serve();
    void stop();

private:
    Engine &engine_;
    const Tokenizer &tok_;
    ServerConfig cfg_;
    int64_t started_;
    std::atomic<int64_t> next_id_{0};  // request ids for the log ("req <id> ...")
    GrammarCache grammars_;            // compiled response formats (structured output), shared across requests
    vision::PreprocessGate vision_gate_;  // image preprocesses in flight (cfg_.vision_preprocess_limit)
    vision::DecodeMemo vision_memo_;      // grids of the images already decoded (their repeats skip the decode)
    std::unique_ptr<httplib::Server> svr_;
    void routes();

    // A parsed chat request made ready for the engine: rendered and tokenized, max_tokens clamped, thinking left
    // out when there is no room for it, images prepared, the parser, thinking budget and log rows set. Refusals
    // are ApiError (400 for the request, 503 when the image preprocess slots are all taken).
    // The Responses route: `history` is the conversation this request continues - cr.messages then holds only the
    // new turns, rendered after its tokens (render_chat_continuation), and its images come before the new ones.
    // `prompt_out` receives this request's prompt in the same form (history included), for the route to keep.
    struct ResponsesConversation {
        std::vector<int32_t> tokens;  // as rendered: one image_pad per image (the pads not yet expanded)
        std::vector<std::shared_ptr<const vision::ParsedImage>> images;  // in prompt order; shared between steps
        // The call ids of the response's tool calls, in call order: Qwen4 orders the tool results that answer them
        // by these (encode_qwen4_continuation).
        std::vector<std::string> call_ids;
    };
    struct PreparedChat {
        GenerationRequest gen;
        std::shared_ptr<json::Value> tools;  // the parser's tools (outlive the request inside the engine)
        bool clamped = false, thinking_skipped = false;
    };
    PreparedChat prepare_chat(int64_t id, const httplib::Request &req, ChatRequest &cr,
                              const ResponsesConversation *history = nullptr,
                              ResponsesConversation *prompt_out = nullptr);
    // One WebSocket connection on /v1/responses, until it closes or the server stops.
    void serve_responses(const httplib::Request &upgrade, httplib::ws::WebSocket &ws);
    std::atomic<bool> stopping_{false};
};

}  // namespace strix
