# What the server accepts

strixite's server speaks the OpenAI API on port 5300. This page covers the parts where it does something you might
not expect: how thinking is switched and limited, the thinking nudge, prefill progress in a stream, the Responses API
and the conversations it stores, conversations served together, the K/V budget behind long uptimes, resume points for
edited messages, exactly what structured output enforces - and what it refuses - and token bias.

| endpoint | what it is |
|---|---|
| `POST /v1/chat/completions` | chat, with streaming, tool calls, reasoning and structured output |
| `POST /v1/completions` | a raw prompt, no chat template (same engine, queue and prompt cache) |
| `POST /v1/responses` | the OpenAI Responses API: items in, items out; the same path over WebSocket, where the connection keeps the conversation for `previous_response_id` |
| `GET /v1/models` | the one served model |
| `GET /health`, `GET /cache`, `GET /metrics` | liveness, the prompt cache's state, Prometheus counters |

The chat and completion responses carry a `strix` object next to `usage` with what the server did: whether thinking
was `on`, `off` or `skipped`, a thinking budget that was hit, MTP acceptance, and the number of thinking nudges. A
`/v1/responses` response carries `usage` but no `strix` object.

## Thinking

The model thinks before it answers, in a think block returned as `reasoning_content`. Thinking is **on** unless the
request turns it off. Any of these spellings works - clients differ, so the server accepts them all:

| to... | send any of |
|---|---|
| turn thinking off | `"enable_thinking": false`, `"chat_template_kwargs": {"enable_thinking": false}`, `"thinking": {"type": "disabled"}`, `"reasoning_effort": "none"` |
| turn it on explicitly | the same with `true` / `"enabled"`, or any other `reasoning_effort` |
| cap it | `"max_thinking_tokens": N`, `"reasoning": {"max_tokens": N}`, `"thinking": {"budget_tokens": N}`, `"chat_template_kwargs": {"thinking_budget": N}` |

Two spellings that disagree (on and off, or two different budgets) are a 400, never a guess.

**Reasoning effort.** `reasoning_effort` - top level, or inside `chat_template_kwargs` - sets how hard the model
thinks, and the two models have different levels. Qwen4-35B-A3B, the default model, has `xhigh`, `high`, `low` and
`off`, and defaults to `high`; `medium` means `high` and `minimal` means `low`, so an OpenAI client's levels all have
a landing, and both `none` and `off` turn thinking off. Qwen3.8-Flash-Next has `xhigh` (its default; `high` means
`xhigh`), `medium` and `low` (`minimal` means `low`), and `none` turns thinking off. On Qwen4 the switches must
agree: `enable_thinking: false` with an effort other than `off` is a 400, as is `enable_thinking: true` with `off` -
the two settings contradict each other.

When a budget runs out, the server closes the think block itself and the model goes on to answer. Without a budget,
thinking may use whatever `max_tokens` leaves after room for the answer - 1024 tokens, or 15% of `max_tokens` if
that's more. A request that asked for thinking by name (an effort or `enable_thinking: true`) leaves at least 64
tokens for the answer instead of 1024, so a small `max_tokens` still thinks a little. A request that didn't ask for
thinking and whose `max_tokens` leaves no room at all is answered with thinking skipped, and `strix.thinking` says
so.

Server setting: `thinking = off` in the config makes requests that don't say either way run without thinking. I
measured it on terminal-bench (Flash-Next's runs): the model took 4-7 times as many steps and was no faster, so the
shipped default is on - for both models.

Server setting: `thinking-cap = N` caps the thinking of every request that sets no budget of its own: past N tokens
(and the end of the sentence it's in) the server closes the think block and the model answers. The shipped default
is 32,768. It's a backstop for runaway thinking, not a limit on normal answers: from v0.4.0 to v0.7.0 the default was
`0`, no cap, and one request thought for over 61,000 tokens and held its slot for minutes (#47). v0.3 shipped 2,048,
and people told me the model seemed less smart with it, so the cap stays well above what real thinking uses. Set
`thinking-cap = 0` to turn it off. A request's own budget always wins.

## The thinking nudge

Sometimes the model's thinking goes in circles - the same calculation, the same doubt, again and again. When the
server sees that, it writes one sentence into the think block in the model's own voice, suggesting it commit to an
approach. It never closes the think block itself; the model decides whether to wrap up.

- **When:** at least 25% of the last 1024 thinking tokens repeat 8-token sequences seen earlier in the same thinking,
  and the thinking is at least 3072 tokens long. It waits for a paragraph break, so it never lands mid-sentence.
- **At most twice** per turn: a firmer second nudge if the circling goes on well past the first.
- **How often:** rarely. On a full terminal-bench run (Flash-Next) it fired in 14 of ~550 requests, and most of those
  turns finished thinking within ~1.4k tokens. On turns forked at the exact point it fires (also Flash-Next), no
  nudge meant no turn stopped within 2000 more tokens; with the nudge, a quarter did.
- **What I tried and dropped:** nudging earlier (10% repetition from 1024 tokens) - mostly ignored; and a nudge on
  length alone - ignored, or it made the model write its answer inside the think block.
- **Settings:** `think-nudge = on|off`, `think-nudge-rate` (0.25), `think-nudge-min-tokens` (3072). Turn it off for
  like-for-like comparisons with engines that don't have it. `strix.think_nudges` in a response counts the nudges.

## Streaming

A streamed response (`"stream": true`) sends server-sent events: one `data:` chunk per piece of reasoning, content
or tool call, then a chunk with the `finish_reason`, a last chunk with `usage` and `strix`, and `data: [DONE]`.

**When a request fails after its stream started** (for example, no room for its K/V), the stream ends with an
`event: error` frame carrying the usual error object, then a chunk with `finish_reason` `"error"`, and no
`data: [DONE]`. Before v0.7.1 such a failure could look like an empty, successful reply (#43). Clients that read the
error event raise it; clients that only read chunks see a finish that isn't `stop`. `/v1/completions` ends the same way.

**Prefill progress.** A long prompt can take minutes to read before the first token. By default the stream says how
far it got only in SSE comment lines (`: prefill 24576/65536`), which keep the connection alive but which clients
don't show. A request that sends `"return_progress": true` gets it as `data:` chunks instead - one when the prefill
begins, one after each prefill chunk - with a top-level `prompt_progress` object and an empty delta:

```json
{"id": "chatcmpl-...", "object": "chat.completion.chunk", "created": 1760000000, "model": "...",
 "choices": [{"index": 0, "delta": {}, "finish_reason": null}],
 "prompt_progress": {"total": 65536, "cache": 8192, "processed": 24576, "time_ms": 9120}}
```

`total` is the prompt's tokens, `cache` the ones reused from the prompt cache rather than read again, `processed`
the ones in the model's state so far (cached ones included; it reaches `total` when the prefill is done), `time_ms`
the time since the prefill began. llama.cpp's server streams the same field with the same keys for the same flag,
so a harness that asks llama.cpp for it (llama.cpp's own web UI does, when it streams) can ask strixite too.
`/v1/completions` takes the flag as well (its chunks carry empty `text`); without streaming it does nothing.

## The Responses API

The Responses API is the shape agent clients speak when they run step by step: each step sends only what is new since
the last one, and the server keeps the conversation between the steps. OpenCode 2 uses it - over WebSocket when the
WebSocket connects, and over the HTTP route for the rest of a session when it would not. Under the surface it's the
same engine: the server translates a Responses request into the chat-completions body the rest of the server already
parses - one parser for sampling, thinking, tools and structured output - and turns the engine's output back into
Responses events. Everything the chat route does works here: thinking, tool calls, structured output and images.

Two routes, one path. Over **HTTP**, `POST /v1/responses` carries the whole conversation in one request;
`"stream": true` answers with the same events the WebSocket route sends, one SSE frame per event, and without it the
finished response object is the body. Over **WebSocket**, `ws://localhost:5300/v1/responses`, the conversation lives
on the connection: the first message carries the whole input, and each step after it names the response it continues
and carries only the items new since. One response runs at a time per connection; `response.cancel` cancels the
running one, and any other message while one runs is refused with a 400 error event. Messages may be up to 64 MiB,
the same bound as an HTTP request body. The request fields may sit at the top level of the message or under a
`response` object - both shapes are in use.

An HTTP request that works:

```sh
curl http://localhost:5300/v1/responses -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "input": "What is the capital of France?"
}'
```

The body is the finished response object: an id (`resp_...`), a status, the output items - reasoning, message, one
function_call per tool call, in the order the model produced them - and usage (input, output and total tokens, with
the cached and reasoning tokens in the details).

A WebSocket connection that works - a first step, then a follow-up that continues it (`resp_...` is the id from the
first step's events):

```json
{"type": "response.create", "model": "qwen4-35b-a3b",
 "input": "What is the capital of France?"}
{"type": "response.create", "previous_response_id": "resp_...",
 "input": "And of Italy?"}
```

After a tool call, the next step's `input` is the result:
`[{"type": "function_call_output", "call_id": "call_...", "output": "..."}]`.

Each event arrives as one WebSocket text message, or one SSE frame on the HTTP route: `response.created` and
`response.in_progress` to start; then per output item `response.output_item.added`, the item's deltas -
`response.reasoning_text.delta` for thinking, `response.output_text.delta` for the answer,
`response.function_call_arguments.delta` for a tool call - and the matching done events; then `response.completed`,
or `response.incomplete` when `max_output_tokens` cut the response or the client cancelled it, or `response.failed`.
A request refused before it starts answers an error that names what was wrong and which field: an `error` event over
WebSocket, carrying the HTTP status too, an error body over HTTP. Every event carries a `sequence_number`. A
reasoning item carries its text in both `content` and `summary`, so a client can send it back in the next step's
input and the chain keeps the model's own reasoning.

What `previous_response_id` saves. On the wire: a step sends only its new items - a tool result, a new user message -
instead of the whole history again. On the server: the connection stores the conversation, the prompt's tokens and
every token the engine produced, so the next step's prompt is the stored conversation plus the new items, and the
engine resumes the live session and prefills only what is new. An image from a stored step is kept with the
conversation and not decoded again.

How long a stored response lives: each WebSocket connection keeps the last four conversations, in its own memory.
Nothing goes to disk, and no other connection can use them; they end with the connection, so a client that
reconnects - or a server restart - gets `previous_response_not_found` on the next step and sends the conversation
whole. A conversation is kept only when its response ended where the model ended its turn: a complete reply or
finished tool calls. One cut off by `max_tokens`, a stop string, a cancel or an error keeps nothing, and its id is
not found later.

When it is unknown: a `previous_response_id` the connection doesn't know is a 400 whose error code is
`previous_response_not_found`, and the message says to send the conversation whole. The same answer for an id whose
response was rendered under other instructions, tools, tool_choice, reasoning or output format - a continuation must
carry the same settings as the response it continues, so changing the effort mid-session means that step goes out
whole once. Over HTTP, `previous_response_id` is always a 400 naming it: the stored conversations belong to a
WebSocket connection.

The fields. Accepted:

- `input` (required): a string, or a list of items. A message item has role `user`, `assistant`, `system` or
  `developer`, and content a string or parts: `input_text` / `output_text`, and `input_image` - an image as a
  `data:` URL (the image's own bytes in the request), not a stored file id. `reasoning`, `function_call` and
  `function_call_output` items are the shapes a client sends back from an earlier step.
- `instructions`: a system prompt. It becomes the conversation's first system message; on a continuation it must
  match the stored response's (it's checked as a setting, not re-rendered).
- `tools` and `tool_choice`: function tools only, and `"auto"` or `"none"`.
- `max_output_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`: as on the chat route - `max_output_tokens`
  is `max_tokens` there.
- `reasoning`: `{"effort": ...}` and/or `{"max_tokens": N}` - the same thinking switches as chat completions.
- `text`: `{"format": {"type": "json_object" | "json_schema", ...}}` - structured output.
- `model`: any name is served; it's logged, not checked - the chat route's rule.
- `previous_response_id`: WebSocket only.

A system or developer message after the conversation started, or in a continuation, is not refused: it becomes a
user turn that says it came from the client after the conversation started, so a client whose instruction files
change mid-session doesn't lose its run.

Ignored: `store`, `metadata`, `include` and any other field the server has no use for - ignored as on the chat
route; `min_p` reaches the chat parser, which doesn't read it either. A response is not kept to be fetched back by
id; `previous_response_id` is the only way to continue.

Refused with a 400 naming the field: `background` set to `true`, `conversation`, `truncation` other than
`"disabled"`, an item type outside the four above (an `item_reference`, say), a role outside the four, a content
part type that is neither text nor `input_image`, a tool that is not a function tool (the built-in tools run on
OpenAI's servers), a `tool_choice` that is not `"auto"` or `"none"`, and `previous_response_id` over HTTP.

## Conversations at once

The server holds `total-slots` conversations at the same time (2 by default, up to 8; [how many fit a given
memory](memory.md#more-conversations-at-once)). Each slot is one conversation's
state at the full context, so a coding agent and its subagents, or two clients, don't evict one another - and their
decode steps share one forward through the model, so the weights are read once for all of them. Two conversations
cost nearly nothing extra; more of them share the step but read more expert weights each, so deep conversations
stay best in pairs and shallow ones run in crowds. Requests past the slots wait
in arrival order; `strix_busy` out of `strix_slots` in `/metrics` shows how many are taken, and while one slot reads
a long prompt the others keep decoding, because the prefill runs in small chunks when a second slot is busy. A slot's
memory grows with its conversation: [memory and the slot recipes](memory.md#slots-conversations-at-once).

A conversation that has held an image takes its decode steps on its own instead of sharing them: its positions
aren't the plain kind a shared step takes. The other slots still share with each other, and
`strix_verify_alone_total` in `/metrics` counts the steps that ran alone.

## Long uptimes: the K/V budget

On this GPU, memory released and mapped again at the same virtual address can read the wrong data without any
error. So whenever a slot switches to a different conversation, the new conversation's K/V goes at addresses the
process has never used. That costs no RAM, only address space, and address space is large but not endless: each
slot gets `kv-generations` switches. The default, 0, means auto - the most, up to 1024, that fit your slots and
capacity. The reservation takes (total-slots + 1) generations of one 512k state each and may use at most 32 TiB of
address space: on Qwen4-35B-A3B one state is ~7 GiB, so the served two slots of 512k get the full 1024 (3 x 1024 x
~7 GiB = ~21 TiB), one or three slots also get 1024, and four slots get 940 instead - 5 x 1024 states would need
~35 TiB, past the ceiling. Flash-Next's
states are larger: 1024 at one or two slots of 512k, 1001 at three, 801 at four. The startup log prints the count. A conversation that continues in its slot spends nothing; only a switch does.

You don't have to restart to get the budget back. When a slot comes within `kv-renew-margin` (16) switches of its
last, the server renews itself: it holds new requests, lets the running ones finish, writes the conversations it
kept in memory to disk and rebuilds its working state on the loaded model. The weights stay loaded and the prompt
cache stays; it takes seconds, and every conversation resumes from the cache. Set an explicit `kv-generations` only
if you want a different number - startup refuses one that doesn't fit and names the most that would.

What to watch:

- `GET /health` carries `kv_budget`: `generations_left` per slot, `generations_capacity`, `parked_left` (the
  shared budget for conversations kept in memory at a switch) and `renewals` since startup. `status` turns
  `degraded` - still HTTP 200, the server keeps serving - with the reasons and an `action` when a slot is at its last
  switch, the shared budget is spent, a request was refused, or a renewal failed.
- With `kv-renew-margin = 0` (renewal off), a switch past the last is refused with HTTP 503 and the error type
  `kv_budget_exhausted`, and only a restart gets the budget back.
- `/metrics`: `strix_kv_generation_used` / `strix_kv_generation_capacity` per slot,
  `strix_parked_generation_used` / `strix_parked_generation_capacity`, `strix_kv_renewals_total` and
  `strix_kv_renew_failures_total`.

## Editing old messages: resume points

The model's linear-attention layers keep a running state instead of a history, so a conversation can only resume
where its state was saved, and only for a prompt that matches it from the first token. Most clients only ever append,
and every turn resumes where the last one ended. Some rewrite what they sent long ago: an agent that trims old tool
output to keep its context small, a client that drops old screenshots to stay under an image limit, a chat that lets
you edit an earlier message. Everything after such an edit has to be read again - before, everything after the
system prompt did.

So the server also keeps small resume points: at the start of every reply and every user message it saves the part
of the state that the K/V rows don't hold - about 0.11 GB however deep the conversation is. The K/V rows before a
point are the same in every version of the conversation that shares those tokens, so a point resumes over the
previous version's K/V: still in its slot, or saved in the prompt cache. An edit then costs only what comes after the
last point before it. With several slots, the request goes to the slot that holds the previous version, waiting for
it if it is still finishing a reply.

`prompt-cache-points` (16) is how many the server keeps, in RAM only - they are never written to disk, and when
memory gets short they go before anything else. `GET /cache` reports them under `resume_points`, and `/metrics` has
`strix_prompt_cache_points` and `strix_prompt_cache_point_hits_total`. An edit inside the system prompt or the tool
list still means reading the whole conversation again: keep those stable within a conversation.

Thanks to @mikenavi for the idea and the two designs in #32 and #33.

## Structured output

`response_format` with `json_object` or `json_schema` (`{name, strict, schema}`) constrains the answer token by token:
the model can only produce text the schema allows. Thinking is unaffected - the constraint starts at the first token
after the think block (or the first token, with thinking off).

**Enforced:** `type`, `properties`, `required`, `additionalProperties: false`, `items`, `enum`, `const`, `anyOf` /
`oneOf`, `$ref` with `$defs`, `minLength` / `maxLength` (in code points) and `minItems` / `maxItems` (bounds up to
4096).

**Stricter than the schema in two ways, on purpose:**
- `strict: false` is constrained exactly like `strict: true`.
- Whitespace between JSON tokens is bounded, so the model can't run away with spaces.

**Ignored** (they describe, they don't constrain): `description`, `title`, `default`, `examples`, `$comment`.

**Refused with a 400 naming the keyword and where it is** - never accepted and silently left unenforced: numeric
bounds (`minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`), `pattern`, `format`,
`uniqueItems`, `allOf`, `not`, `if` / `then` / `else`, `prefixItems`, `patternProperties`, `propertyNames`,
`dependentRequired` / `dependentSchemas`, and a schema for `additionalProperties`. Also refused: `json_object` /
`json_schema` together with tools (the answer is one or the other), and `tool_choice` `required` or a named tool.

These wait for a real client that needs them. If one of these 400s gets in your way, please open an issue with the
schema - that's what moves a keyword up the list.

A schema is compiled once and cached (the 16 most recent), so repeating one costs nothing the second time. Long
`maxLength` bounds cost a little on a schema's first use, since every position in the string is its own state.

## Token bias: logit_bias

`logit_bias` works as in OpenAI's API, on `/v1/chat/completions` and `/v1/completions`: an object from token ids to
a bias between -100 and 100, e.g. `"logit_bias": {"12345": -100, "678": 5}`. The bias is added to the token's logit
on every token the model samples - thinking and answer alike - before top-k, top-p and temperature, so -100 all but
bans a token and +100 all but forces it; values in between make a token more or less likely.

- **Token ids are the model's own**, from `tokenizer.json` in the model directory (the Hugging Face tokenizer gives
  the same ids). Keys are plain decimal ids: `"05"`, `"+5"` or `"5.0"` are a 400, and so is an id past the
  vocabulary. `{}`, `null` and biases of 0 mean no bias.
- **It biases tokens, not words.** A word usually has several tokens - with and without a leading space, in
  different cases - and can still be spelled from smaller pieces. Banning the four "Paris" tokens on "What is the
  capital of France?" gets the answer in another script: 巴黎. To keep a script out of the replies, bias every
  token that holds one of its characters (for the CJK scripts, about 66,000 of them, the same on both
  models).
- **A schema still wins.** With `response_format`, a token the schema doesn't allow stays out whatever its bias, and
  when every allowed token is biased down the model still picks among them.
- **Only sampled tokens.** Text the server writes into the reply itself - the thinking nudge, the end of a thinking
  budget - is not sampled, so a bias doesn't touch it.
- **Cost:** under 1% slower decode with a 66,000-token list (measured on Flash-Next: -0.6%), nothing measurable with
  a few tokens. Drafts from the multi-token-prediction head stay unbiased; the server rejects a draft the biased
  model wouldn't pick, so the output is the biased model's either way - but a token you ban that the draft head
  keeps proposing costs some speed.

There's no server-side default list: what to bias is the client's choice, per request.

Thanks to @maxm86545 for the request and the use cases in #26.

## Streamed tool calls

In a streamed response (`"stream": true`) a tool call goes out as the model writes it, the way OpenAI streams one:
the call's `id`, `type` and function `name` as soon as the model has written the name, then its `arguments` piece by
piece - a string parameter (a file's content, a command) as its characters come, a number, boolean, object or array
whole once the model closes it, and the closing `}` when the call ends. Joined, the pieces are exactly the
`arguments` a non-streamed response would have.

A streamed call can't be taken back. A call that turns out malformed - a tag out of place, text after
`</function>`, a parameter named twice - would come back as plain `content` without streaming (or, named twice,
with the last value); streamed, it stays a call whose `arguments` never get their closing `}`, so they don't parse
as JSON. A call cut off - by `max_tokens`, or by the model ending its turn inside it - is left the same way. Either
way `finish_reason` is `tool_calls` (`length` for a `max_tokens` cut), and `strix.malformed_tool_calls` in the last
chunk counts such calls (`strix.dropped_partial_tool_call` says one was cut off).

What a client does with unparseable arguments is up to it: most report an error back to the model, which then tries
again; openai-python's parsing stream helpers (strict tools) raise; a client that repairs partial JSON (LangChain)
can run the repaired call - complete when the call broke between parameters, wrong when it was cut off inside a
value. Sent back in the conversation, a call whose arguments were left open this way is shown to the model with no
parameters, rather than failing the request.
