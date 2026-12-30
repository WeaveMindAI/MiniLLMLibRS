# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.2] - 2026-12-30

### Fixed

- A streamed answer that starts with a UTF-8 byte order mark no longer panics.
  The mark is dropped before the stream is parsed. The panic is in
  `eventsource-stream` ([RUSTSEC-2026-0733](https://rustsec.org/advisories/RUSTSEC-2026-0733)),
  which has no fixed release, so `cargo audit` still names that crate; this one
  never hands it such a stream.
- Needs rustls 0.23.46 or newer, which fixes four security advisories in it.

## [0.6.1] - 2026-10-27

### Changed

- Built on reqwest 0.13 and reqwest-middleware 0.5. A client you pass to
  `with_http_client` or `LLMClient::with_client` has to come from those
  versions now; a 0.12 `reqwest::Client` no longer converts. The same goes for
  the reqwest types this crate exposes: `MiniLLMError::Http` carries a 0.13
  `reqwest::Error`, and `provider::wire` uses 0.13's `StatusCode` and
  `HeaderMap`.
- The shared client keeps the TLS it had: ring as the crypto library (or the
  process default, if your program installed one), the Mozilla root
  certificates built into the library, and HTTP/2 when the server offers it.
  It is now set up by this crate rather than by reqwest, because reqwest
  0.13's own `rustls` feature builds aws-lc-rs and checks certificates against
  the operating system's trust store. This crate does not turn that feature
  on, so a `reqwest::Client` you build yourself needs it, or a crypto library
  installed as the process default.

## [0.6.0] - 2026-10-18

### Changed

- The Anthropic provider sends images and PDFs, as Anthropic `image` and
  `document` blocks (inline bytes as base64, a URL for Anthropic to fetch),
  in user messages and tool results. It used to refuse any media. Audio and
  video are still refused, since Anthropic's API takes neither, and so is
  media in a system message.
- The library sends only what you set. `CompletionParameters::default()`
  used to send `temperature: 0.7` and `max_tokens: 4096` on every request
  that did not set them. Now an unset field is not sent and the provider's
  own default applies. Set `with_temperature` or
  `with_max_tokens` if you relied on the old values.
- `max_tokens` counts everything the model writes, reasoning included, which
  is how OpenAI, Anthropic and OpenRouter all count their cap. Unset, nothing
  is sent, except on Anthropic, whose API requires a cap: it gets the model's
  largest output, or 4096 when that is unknown.
- `Reasoning` replaces `ReasoningConfig`: unset (nothing sent), `Off`, or
  `On(effort)`, where `None` is a low effort and `Some("high")` is sent as
  written. Nothing is checked; a model that cannot do it refuses at the API.
  `Off` is now sent on OpenAI (`reasoning_effort: "none"`) and Anthropic
  (`thinking: disabled`), where 0.5.11 wrote nothing, so a model that always
  reasons, or never does, refuses it. The budget translation for Claude 4.5
  and earlier is gone: send `thinking` through `with_extra`. `Provider::openai_reasoning_value` is now
  `openai_reasoning_field`, which returns the key and the value. For each
  provider's spelling, see the parameters chapter.
- What the library knows about a model is one `ModelInfo` (price, largest
  output, context window), used the same way for every provider: to estimate
  a call, to bill a call that returns only token counts, and to fill the cap
  Anthropic requires. Give what you know with `GeneratorInfo::with_model_info`
  or `with_token_price`; the provider looks up the rest through the new
  `Provider::model_info`, and `GeneratorInfo::model_info` returns it. A
  looked-up price now bills too: OpenAI and Anthropic calls are priced from
  OpenRouter's catalog when you give no price (an OpenAI model is found as
  `openai/<model>`; an Anthropic one is tried as `anthropic/<model>`, which
  usually misses, so give its catalog id with `with_openrouter_name`). For where
  each provider looks, see the cost estimation chapter.
- Model lookups go through the new `SideCall::get_cached(path, timeout,
  parse)`. Each lookup is shared by the whole program and kept for an
  hour after a success or a 404. Any other reply is not kept, and a source
  that does not answer is asked again after a minute. A request looks up
  only the cap it needs, and billing looks up only the price. A lookup never
  fails a request: whatever it cannot find stays unknown, with a warning. If
  the lookup takes longer than half the request's timeout, the request goes
  out with 4096 and keeps the other half. A custom provider can read
  OpenRouter's catalog with `provider::catalog_info` and `catalog_call`.
- The default client no longer cuts a request off after 600 seconds in
  total, which killed any stream longer than ten minutes. It now fails a
  connection after 600 seconds of silence.
- On Anthropic, `with_bearer_token` sends only `Authorization: Bearer`; it no
  longer adds the `anthropic-beta: oauth-2025-04-20` header.
- `provider::openai_wire` exposes its request builder and usage parsers
  (`openai_build_request`, `openai_reasoning_field`, `parse_openai_usage`,
  `parse_openai_usage_field`, `usage_field`), so a custom provider can reuse
  them.
- `provider::kept_cache_breakpoints` is public, so a custom `build_request`
  that writes cache markers can honour `max_cache_breakpoints`.
- The estimate counts tool definitions, and the tool calls already in the
  conversation, as input (both were priced at zero).
- Anthropic now refuses `seed` and the three penalties, which its API has no
  field for, the way it already refused `response_format`, instead of
  dropping them silently.
- `Provider::resolve_post_stream` is now `usage_out_of_band`: it returns the
  generation's usage, and the cost is worked out from it like any other
  usage. Its context, `PostStreamCtx`, is now `UsageQuery` and no longer
  carries a price.
- The `_tracked` methods refuse a cost callback (they report to their
  `CompletionContext`); they used to drop it without a word.
- `GeneratorInfo::estimate_cost_usd` returns `Option<f64>`: `None` when the
  model's price, or how much it can write, is unknown. The free function
  `estimate_cost_usd` takes a `ModelInfo`.
- `Provider::requires_max_tokens` (new) declares a wire whose API refuses a
  request without a cap; the generator fills it.
- `GeneratorInfo::request_params` (new, async) returns the parameters a call
  sends: the generator's `default_params` under the caller's, plus the
  required cap. Every request goes through it, including direct `LLMClient`
  calls, which used to ignore `default_params`.
- `NodeCompletionParameters::retry` defaults to 0: a failed request is not
  repeated unless you ask (`with_retry(n)`). It used to retry 4 times, each
  a new paid request. With no retries a failure is the attempt's own error;
  `MaxRetriesExceeded` wraps the last one only when retries happened. With
  retries on, a negative, infinite, NaN or too-large backoff is now an error
  instead of a panic.
- Every billed response is reported. A response rejected by
  `crash_on_empty_response` or `crash_on_refusal` was billed, so the cost
  callback fires for it and the tracked paths report it; `complete_costed`
  returns one `CostInfo` per billed request (a `Vec`, was an `Option`), also
  when the completion fails. `complete_streaming`, whose raw stream reports
  no cost, refuses a cost callback. `TrackedStream::reject` is gone: a
  streamed response that was billed is booked, like a rejected non-streaming
  one.
- An image of declared size is estimated at the higher of OpenAI's tile price
  and Anthropic's pixel price (width x height / 750, up to 1,600), so a Claude
  model no longer comes in under the estimate.
- `NodeCompletionParameters::params` is a plain `CompletionParameters` (was
  `Option`). `with_params` is unchanged.
- `ProviderSettings` is now `OpenRouterRouting`, and lives with the
  OpenRouter provider.
- New error variants: `SideRequest` (a side request failed, shared by every
  caller waiting on it) and `Internal` (a side request that panicked, or whose
  runtime shut down under it).

### Removed

- `GeneratorInfo::claude_subscription` and `resolve_claude_subscription_auth`,
  because Anthropic's usage policy no longer allows a Claude Pro/Max
  subscription in a library like this one. Use `GeneratorInfo::anthropic` with
  an API key.
- `Auth::is_some`: match on `Auth::None` instead.
- `CompletionContext::is_byok`: the library never reads your metadata, so
  read `"isByok"` from `ctx.meta` yourself.
- `GeneratorInfo::model_rates`, `model_rates_served_by`, `pricing_key`,
  `ModelRates`, `ProviderSettings::billing_provider` and
  `Provider::openrouter_slug`: prices are part of `ModelInfo`, looked up by
  each provider. An OpenRouter model's looked-up price (used for estimates,
  and to bill a call only when OpenRouter reports no cost) is the dearest
  rate of any provider serving it; routing settings are not read.
- `GeneratorInfo::token_price`: the price lives in `GeneratorInfo::info`.
- `NodeCompletionParameters::token_price` and its `with_token_price`: a
  model has one price, on its generator; if some calls need another price,
  clone the generator and give the clone that price.
- `GeneratorInfo::supports_streaming`, `supports_vision`, `supports_audio`,
  `max_context_length`, and `with_vision`, `with_audio`, `with_max_context`:
  nothing read them.

## [0.5.11] - 2026-09-06

### Changed

- `ReasoningConfig` is now translated per wire instead of written as
  OpenRouter's `reasoning` object everywhere. The contract every wire
  honours: "off" (`effort: "none"`) never fails a request, and "on" is the
  wire's own spelling of the effort.
  - OpenRouter: the normalized object goes through verbatim, as before;
    `none` is its spelling of off, which mandatory-reasoning models refuse
    loudly.
  - OpenAI (and any generic OpenAI-compatible server): `reasoning_effort:
    <effort>`; `none` writes nothing (a plain model refuses the key in any
    value, and off is its state anyway); a budget with no effort is refused,
    since the wire has no budget knob.
  - Anthropic: translated at last, in the dialect the model speaks. Claude
    4.5 and earlier get `thinking: {type: "enabled", budget_tokens}` (an
    explicit budget, or the effort's share of `max_tokens`, floored at 1024
    and refused when `max_tokens` leaves no room); 4.6 onward get
    `thinking: {type: "adaptive"}` plus `output_config.effort` (`minimal`
    rounds to `low`). Off writes nothing on every model, always-on ones
    included. `reasoning.exclude` stays untranslated and is refused.
  - New `Provider::openai_reasoning_value` hook for OpenAI-wire providers
    with their own dialect.

## [0.5.10] - 2026-08-27

### Fixed

- Sampling parameters (`temperature`, `top_p`, `frequency_penalty`,
  `presence_penalty`, `repetition_penalty`) and `VideoData.frame_rate` are
  now `f64` instead of `f32`. These values reach the wire as JSON numbers,
  and an f32 0.9 widens to `0.8999999761581421` on serialization; providers
  that cap the number of decimals (Z.AI allows two on temperature) rejected
  the request with a 400. `f64` carries the value the caller wrote,
  verbatim.

## [0.5.9] - 2026-08-10

### Added

- `DocumentData`: a fourth media type for documents (PDF), alongside
  image/audio/video. Same `MediaData` surface (`from_file`, `from_bytes`,
  `from_url`, data-URL projection); `guess_format` recognizes only `.pdf`
  and `from_file` fails loudly on anything else (no provider wire accepts
  other document formats today). Carries an optional `filename` (the
  display name the model sees; when unset, a URL-backed document is named
  after its URL's last path segment and inline bytes get the generic
  `document.pdf`) and an optional `page_count`, estimation metadata like
  an audio clip's `duration_secs`.
- `ContentPart::File` / `FileData`: the OpenAI-compatible `type: "file"`
  content part (`file.filename` + `file.file_data`), built via
  `ContentPart::document`. OpenRouter translates it to each downstream
  provider's native document shape (e.g. Anthropic `document` blocks), so
  the model reads the PDF natively: layout, tables, figures, scanned
  pages. `Media::Document` and `MessageContent::with_documents` round out
  the plumbing.
- Cost estimation prices a document per page (extracted text at the text
  rate plus the page rendered as an image at the still-image bound,
  Anthropic's published PDF pricing model), from the declared
  `page_count` or a 20-page default (a declared zero is nonsense and
  prices as undeclared, never as free). `page_count` follows the same
  wire-tolerance rule as the other estimation metadata: shed on strict
  wires, kept on tolerant ones, always survives serde round trips.

## [0.5.8] - 2026-07-30

### Added

- `CompletionResponse.media`: media the model RETURNED (image-generation
  output), normalized to the same typed `Media` the request side uses.
  The general shape is provider-agnostic; HOW a wire carries returned
  media is the new `Provider::parse_response_media` hook, whose default
  parses the OpenAI-wire `message.images` entries (OpenRouter's
  normalized image-output field). A provider whose wire returns media
  elsewhere overrides the hook without re-implementing the response
  parse. A malformed entry fails loudly rather than silently dropping a
  generated (and billed) image. Empty for text-only completions, for
  wires with no media, and for streaming (deltas carry no media entries
  on any wire we speak). Serde-skipped like `raw_response`.
  (Note for custom `Provider` impls that build `CompletionResponse` as
  a struct literal: add the one `media: Vec::new()` line.)
- `provider::openai_wire`: the shared OpenAI `/chat/completions` dialect
  as a PUBLIC module (request building, envelope/usage/chunk parsing,
  and the wire projections of the normalized types), reusable by custom
  OpenAI-compatible providers.

### Changed

- Internal restructure: one file per provider under
  `provider/providers/` (each owning ALL of its provider's wire
  knowledge and tests), the shared OpenAI dialect in
  `provider::openai_wire`, and the `Provider` trait plus pricing types
  alone in the wire module. The Claude subscription-token resolver
  moved into the Anthropic provider's file (public name unchanged).
- The per-wire projections moved OFF the normalized types into the
  wire that owns them: `message::messages_to_payload` and
  `MessageContent::to_api_format` are now
  `provider::openai_wire::{messages_to_payload, content_value}`, and
  the `to_openai_value` / `to_anthropic_value` / `to_anthropic_block`
  methods on `ToolDefinition` / `ToolChoice` / `ToolCall` /
  `ResponseFormat` are module functions of `openai_wire` and the
  Anthropic provider. The normalized message/tool/param types now
  carry no wire knowledge at all. `ResponseFormat` is re-exported from
  `generator` (it was previously unnameable).
- Audio wire normalization: an audio part whose `data` holds a
  `data:<mime>;base64,<payload>` URL is split into raw base64 +
  `format` at `to_api_format` time (the audio wire's shape), so callers
  that hold media uniformly as data URLs need no audio special case.
  Image and video parts take data URLs verbatim, as before.
- `CompletionResponse::to_assistant_message()`: the canonical
  response-to-history conversion (plain text content, or text + returned
  media as parts, tool calls carried over), so callers never assemble
  the assistant message by hand.

## [0.5.7] - 2026-07-15

### Added

- Image and video parts carry pixel dimensions as estimation metadata
  (`ImageData::with_dimensions`, `ImageUrl`/`VideoUrl` `width`/`height`),
  alongside the existing clip durations.
- `Provider::wire_keeps_estimation_metadata`: the provider impl decides
  whether media estimation metadata (`duration_secs`, `width`, `height`)
  rides the request payload. Default false (a strict schema like OpenAI's
  rejects unknown keys, so the payload sheds them, as before). OpenRouter
  keeps them: it normalizes requests before forwarding, so unknown part keys
  never reach a strict upstream (verified empirically against OpenAI- and
  Anthropic-served models), and keeping them lets anything metering the
  request in flight price the media exactly from the bytes.

### Changed

- The pre-send estimator prices a still image by OpenAI-style tiling when
  its dimensions are declared (capped well under the unknown-size flat
  bound); unknown dimensions keep the flat bound.
- `MessageContent::to_api_format` and `messages_to_payload` take the
  keep-estimation-metadata flag (provider-impl-facing API).

## [0.5.6] - 2026-07-15

### Added

- `LLMClient::with_client` and `GeneratorInfo::with_http_client`: supply your
  own HTTP client (a plain `reqwest::Client` or a
  `reqwest_middleware::ClientWithMiddleware`). EVERY request the crate makes
  for that generator (completions, streaming, the OpenRouter price catalog,
  out-of-band cost queries) rides the injected client, so a caller's routing
  and middleware see the whole conversation with the provider.

### Changed

- Streaming no longer uses `reqwest-eventsource`. That crate owns the request
  (it only accepts a bare `reqwest::RequestBuilder`, defeating client
  injection) and silently RECONNECTS on error, which for a POST completion
  would replay the generation and double-spend. The request is now sent once
  through the (possibly injected) client and SSE frames are parsed off the
  response's own byte stream (`eventsource-stream`); a broken stream fails
  loudly instead of re-sending.
- The streaming idle timeout now also bounds the wait for the response to
  START: a server that accepts and goes silent fails with `Timeout` instead
  of parking until the pool timeout.
- The out-of-band cost query rides the generator's client instead of a
  crate-internal static `reqwest::Client`, so it can no longer bypass an
  injected client's routing. `PostStreamCtx.client` is now an owned
  `ClientWithMiddleware` (provider-impl-facing API).
- `StreamingCompletion::from_event_source` is replaced by
  `from_sse_events` (takes a stream of parsed SSE events).

## [0.5.5] - 2026-07-12

### Fixed

- The crate forced a native-TLS (OpenSSL) dependency on every consumer: its
  `reqwest` used default features. A consumer building in a slim container
  (no OpenSSL dev headers) failed to compile. It now uses rustls, which needs
  nothing from the system.

## [0.5.4] - 2026-07-11

### Added

- `GeneratorInfo::with_base_url`: point a generator at a different address (a
  gateway, a proxy, a self-hosted endpoint). EVERY request the crate makes
  for that generator goes there.

### Fixed

- The OpenRouter cost lookup (`/generation`) hardcoded `openrouter.ai`, so a
  generator pointed at a gateway resolved its costs past the gateway (and
  with a credential that gateway had not substituted). It now uses the
  generator's own address, like every other request.
- `PostStreamCtx` (the context a provider gets for an out-of-band cost query)
  carries `base_url` instead of assuming the provider's host. Affects only
  code implementing the `Provider` trait itself.

## [0.5.3] - 2026-07-11

### Added

- `TrackedStream::collect_or_cancel(interrupt)`: drain until the stream
  finishes or the given future fires, with the cost reported on every
  outcome (`CollectOutcome::{Finished, Interrupted, Failed}`): a finished
  stream books from usage, an interrupted one is cancelled and resolves the
  actual out-of-band, a transport-errored one books nothing. The one-call
  shape for consumers with a kill switch; hand-rolling the race and
  forgetting `cancel().await` would silently lose the interrupted call's
  cost.

## [0.5.2] - 2026-07-11

### Fixed

- `/generation` record resolution booked $0 for BYOK routes: the record's
  `total_cost` is OpenRouter's credits charge only, and on BYOK it is 0 with
  the real upstream charge (billed on the user's own provider key) in
  `upstream_inference_cost`. The parsed cost is now their sum. The parse is
  extracted into a pure function pinned by tests built from live records.
- The out-of-band `/generation` resolver gave up before records become
  readable. Measured live: a completed generation's record appears ~9s after
  it finishes, and a CANCELLED call's only after the upstream generation runs
  to its own end (client aborts do not stop these routes) plus the same ~9s.
  The resolver now polls every second for 25s (the endpoint is free; backoff
  only added latency).

### Added

- `TrackedStream::id()`: the provider's generation/response id (empty until
  the first chunk), so callers can correlate a stream with the provider's
  ledger.

## [0.5.1] - 2026-07-10

### Added

- `ChatNode::complete_costed(&generator, params)`: complete and get the
  [`CostInfo`] back WITH the result, no `CompletionContext`/callback ceremony.
  Same accounting as `complete_tracked` (usage from the response, the
  provider's out-of-band resolution as backstop, never a fake $0); an errored
  completion carries no cost info.
- `CompletionParameters` (and `ResponseFormat`) are now serde types: camelCase
  keys, every field optional (missing ones take the defaults), unknown keys
  ignored, so a flat JSON settings object deserializes directly.

## [0.5.0] - 2026-07-10

### Added

- **Pre-send cost estimation** (opt-in feature `estimate`). Ask a
  `GeneratorInfo` what a completion will cost BEFORE sending it:
  `generator.estimate_cost_usd(&messages, &params).await` returns a
  deliberately high USD figure to reserve against (assumes no caching, the
  largest completion the request permits including any reasoning budget, and a
  one-minute clip for media of unstated length). Text is counted by a built-in
  `o200k_base` BPE tokenizer (no external tokenizer dependency; 1.6 MB
  embedded vocabulary) corrected by a measured safety multiplier; images,
  video frames, and audio seconds are priced at each model's published media
  rates. A prompt larger than the model accepts is priced as the largest input
  it does accept, so an estimate always exists; the one error is a model the
  catalog does not know.
- **Published price lookup on the generator** (no feature needed):
  `generator.model_rates()` fetches OpenRouter's per-provider price sheet (the
  only public one; it lists first-party vendors at their own standard rates,
  so it also prices direct OpenAI/Anthropic calls). A price is a property of
  (model, provider): rates are the serving provider's own when known
  (`Provider::openrouter_slug`), else the dearest rate any provider of the
  model charges, the only ceiling that holds wherever routing lands. Prices
  are cached on the generator for an hour and clones share the cache; pool
  long-lived generators keyed by `generator.pricing_key()`.
  `generator.model_rates_served_by(Some(slug))` prices a per-request routing
  pin (see `ProviderSettings::billing_provider()`).
- `GeneratorInfo::with_openrouter_name` sets the model's OpenRouter catalog id
  when the generator's own model id differs (e.g. Anthropic's dated ids); this
  is what unlocks estimation for direct-vendor generators.
- `AudioData::with_duration` / `VideoData::with_duration` declare a clip's
  length so media estimates stop guessing. The duration is estimation
  metadata: saved conversation trees keep it, and it is stripped from request
  payloads so provider schemas never see an unknown key.
- `TokenPrice` gained `audio_per_mtok` / `image_per_mtok` with honest
  fallbacks (an unpublished image rate bills as text; an unpublished audio
  rate at a measured premium multiple).
- Opt-in `live` feature gates the network/billed integration tests.

### Changed

- **Breaking:** `GeneratorInfo` gained a private field (its price cache), so
  struct-literal construction outside the crate no longer compiles; use the
  constructors and builders.
- **Breaking:** `ProviderSettings::billing_provider()` now returns
  `Option<String>` (the pinned provider slug, or `None` when routing is free).
- `ModelRates` is re-exported from the crate root and now lives beside the
  generator rather than the provider internals.

## [0.4.6] - 2026-07-07

### Security

- Refreshed `Cargo.lock` to pull transitively-depended crates to patched
  versions, clearing all open advisories: `openssl` 0.10.75 -> 0.10.81
  (GHSA-xp3w-r5p5-63rr and others), `rustls-webpki` 0.103.8 -> 0.103.13
  (GHSA-82j2-j2ch-gfr8), and `bytes` 1.11.0 -> 1.12.0 (GHSA-434x-w66g-qw3r),
  plus routine bumps across the rest of the locked graph. No direct dependency
  version ranges changed; the manifest floors stay loose for downstream
  compatibility. `reqwest` is held at 0.12 (its 0.13 line has no compatible
  `reqwest-eventsource` release yet).
- **MSRV raised to 1.86** (was 1.83). The refreshed graph pulls `indexmap`
  2.14 (edition 2024, needs 1.85) and the `icu_*` crates 2.2 (need 1.86), so
  building on the latest transitive versions requires 1.86. Holding those
  crates back to keep an older MSRV would reintroduce the stale-pin problem
  the dep refresh was meant to remove.

## [0.4.5] - 2026-07-07

### Added

- **Prompt caching now works through OpenRouter for Claude models.** A
  `Message::cache_breakpoint` was only translated on the native Anthropic wire;
  OpenRouter (an OpenAI-dialect wire) silently dropped every mark, so the
  documented "switch the provider and the same code works" caching story did not
  actually hold there. The `OpenRouterProvider` now renders breakpoints as
  Anthropic-style `cache_control` blocks that OpenRouter passes through, gated to
  Claude models (other backends OpenRouter fronts either auto-cache or would lose
  routing candidates to the supporting-endpoints-only filter). Consumer code is
  unchanged: the same `cache_breakpoint()` / `with_cache(true)` marks now take
  effect on Anthropic, OpenRouter-Claude, and OpenAI alike.
- **`Provider::max_cache_breakpoints`**: the per-request breakpoint cap is now a
  provider property (default unlimited; Anthropic and OpenRouter override it to
  4) instead of a hardcoded constant, so the "keep the last N marks" logic is
  driven by each wire's own limit.

### Changed

- **`Provider::openai_messages_value`**: a new dialect hook (alongside
  `openai_tools_value`, `openai_request_usage`, ...) letting an OpenAI-envelope
  provider customize how the `messages` array is serialized. Defaults to the
  plain payload; OpenRouter overrides it to emit `cache_control`. Providers with
  their own request builder (Anthropic) are unaffected.

## [0.4.4] - 2026-07-07

### Added

- **`ArgumentStream` + `FieldHandle`: per-field live decoding of streamed tool
  arguments.** Every field of a call is a uniform handle: consume it with
  `wait().await` (the complete parsed value) or `delta().await` (the DECODED
  text chunk by chunk as the model generates it, escapes undone), your choice
  per field; any number of fields can stream (a `patch(old_code, new_code)`
  tool works). Fields without a handle are parsed into `fields()` as they
  complete, so non-streaming consumers still get everything extracted.
  Fragments may split at arbitrary positions (mid-escape included) without
  changing the output.
  - **Lenient mode** (opt-in) covers every top-level string value with a
    deterministic rule: an unescaped `"` closes a string only when followed by
    a `, "key":` field boundary (key parsed as a full JSON string, whitespace
    optional) or by `}` at the true end of the call; everything else is
    literal content, and a stream that just stops still delivers what arrived.
    On `finish()`, lenient mode additionally repair-parses the raw arguments
    (via the crate's JSON repair) and fills anything the incremental parse
    missed into `fields()`.
- **`ToolCall::arguments_json_repaired()`**: the non-streaming counterpart,
  parsing a completed call's arguments through the crate's JSON repair
  (trailing commas, unclosed braces, single quotes).

### Changed

- **BREAKING:** `PayloadExtractor` (introduced in 0.4.3) is replaced by
  `ArgumentStream`: the "one designated payload field" concept is gone;
  streaming vs buffering is now the consumer's per-field choice.

## [0.4.3] - 2026-07-07

### Added

- **`PayloadExtractor`: live decoded extraction of a single-string tool
  argument.** For the `{"content": "<big payload>"}` pattern, it turns the
  streaming argument fragments into the payload's decoded text as the model
  generates it (JSON escapes undone), fed fragments split at arbitrary
  positions (mid-escape included). Strict mode fails loudly on malformed
  input; opt-in lenient mode deterministically tolerates sloppy escaping
  (an unescaped `"` not at the true end is literal, raw newlines are
  themselves, `\` before a non-escape is a literal backslash, a stream that
  just stops still yields the full payload). Used by
  `examples/agent_loop.rs`; documented in the Tool Calling guide chapter.

## [0.4.2] - 2026-07-07

### Added

- **Normalized tool / function calling** across every provider (`src/tools.rs`):
  - `ToolDefinition` (name, description, JSON-Schema parameters, `strict`),
    `ToolChoice` (`Auto`/`None`/`Required`/`Tool(name)`), and
    `CompletionParameters::{with_tools, with_tool, with_tool_choice,
    with_parallel_tool_calls}`. Each provider emits its own wire: OpenAI-wire
    `tools`/`tool_choice`/`parallel_tool_calls`; Anthropic `input_schema` tools,
    `{"type":"auto"|"none"|"any"|"tool"}` choice with
    `disable_parallel_tool_use` folded in.
  - Typed `ToolCall { id, name, arguments }` (arguments as raw JSON text, with
    `arguments_json()` parsing loudly) replaces the raw `serde_json::Value`
    tool-call passthrough in `Message`, `CompletionResponse`, and node trees.
  - Streaming tool calls: typed `ToolCallDelta` fragments assembled by
    `ToolCallAccumulator` (sparse-index safe). Anthropic streaming now parses
    `content_block_start` (tool_use) and `input_json_delta` events; previously
    streamed Anthropic tool calls were silently dropped.
  - The Anthropic provider now translates the full loop: assistant `tool_calls`
    become `tool_use` blocks, `Role::Tool` messages become `tool_result` blocks
    (consecutive user-side messages merge into one alternating-role turn, so
    parallel results are grouped as the wire requires).
  - `ChatNode::tool_calls()` and `ChatNode::add_tool_result(call_id, content)`
    complete the agent loop on the tree API; `ChatNode::append_response(..)`
    appends the assistant node after a hand-driven streaming loop (e.g.
    piping tool-argument fragments into a tool as the model generates them).
  - Custom OpenAI-envelope providers can override just the tool wire via new
    `Provider::openai_tools_value` / `openai_tool_choice_value` hooks.
  - Docs: a new "Tool Calling" guide chapter; live round-trip + streaming
    integration tests for both wires; a runnable full agent loop
    (`examples/agent_loop.rs`) mixing a streaming tool (fed argument bytes as
    the model generates them) with a buffered one.

### Changed

- **BREAKING:** `CompletionParameters::tools` is now `Option<Vec<ToolDefinition>>`
  and `tool_choice` is `Option<ToolChoice>` (previously raw `serde_json::Value`
  passthrough). `Message::tool_calls`, `CompletionResponse::tool_calls`, and
  `StreamChunk::tool_calls` are typed likewise.

## [0.4.1] - 2026-06-16

### Changed

- Moved the repository to the `WeaveMindAI` organization and updated the
  `repository` / `homepage` / CI-badge / docs links accordingly. No code changes.

## [0.4.0] - 2026-06-16

A breaking release that generalizes the provider layer so one library API drives
every provider identically, adds native Anthropic + Claude subscription support,
provider-agnostic prompt caching, and honest per-provider cost accounting.

### Added

- **Provider trait owns the full wire dialect.** A `Provider` now owns the
  endpoint, auth headers, request body, response envelope, streaming chunks, usage
  parsing, and cost accounting. The rest of the crate deals only in normalized
  types, so switching providers is a one-line change.
  - Ships `OpenAiProvider`, `OpenRouterProvider`, `GenericProvider` (OpenAI-compatible
    default for self-hosted servers, with a `legacy_token_limit` switch), and
    `AnthropicProvider` (native `/v1/messages`, `content[]` envelope).
  - A custom/enterprise API is a small hand-written `impl Provider`.
- **`Auth` strategy on `GeneratorInfo`** (`ApiKey` / `BearerToken` / `None`), mapped
  to concrete headers by the provider. New builders: `with_api_key`,
  `with_api_key_from_env`, `with_bearer_token`, `with_bearer_token_from_env`,
  `with_auth`, `with_provider`, `with_token_price`, `with_app_attribution`.
- **Native Anthropic provider**: `GeneratorInfo::anthropic(model)` over
  `/v1/messages` with `x-api-key` auth.
- **Claude subscription**: `GeneratorInfo::claude_subscription(model)` uses a Pro/Max
  OAuth token (env `ANTHROPIC_AUTH_TOKEN`, else the live Claude Code credential) so
  usage draws on the subscription quota; cost is a token-count estimate via
  `TokenPrice`. New `resolve_claude_subscription_auth()`.
- **Provider-agnostic prompt caching.** Mark breakpoints on the tree
  (`ChatNode::cache_breakpoint`, `clear_cache_breakpoint`, `clear_all_cache_breakpoints`),
  or auto-mark the prefix per request (`NodeCompletionParameters::with_cache`).
  Anthropic enforces `cache_control` (4-breakpoint cap); OpenAI/OpenRouter auto-cache.
  `ChatNode::ensure_cached` warms the cache and returns its cost.
- **Honest cost accounting.** `Usage` split into disjoint `uncached_input_tokens` /
  `cache_read_tokens` / `cache_write_tokens` buckets; `TokenPrice` with distinct
  cache read/write rates (`with_cache_rates`); `CostResolution`
  (`Resolved` / `Unpriced` / `Unknown`) so a cost is never silently reported as a
  fake `$0`. In-band streaming provider errors now surface loudly instead of
  booking a phantom cost.
- **Live integration tests** behind a `live` Cargo feature (off by default, so
  `cargo test` is free and offline). Mock-server contract tests for the custom /
  self-hosted provider path (OpenAI-compatible and a non-OpenAI wire).
- **Documentation site**: an mdBook guide (`docs/src/`) deployed to GitHub Pages,
  alongside the auto-generated API reference on docs.rs.

### Changed

- **BREAKING:** `ChatNode` is now a cheap, cloneable handle into a shared arena
  (was `Arc<ChatNode>` with `Weak` parents). Methods take `&self`; holding any
  handle keeps its tree alive.
- **BREAKING:** `GeneratorInfo` replaces `api_key` / `organization_id` with the
  `auth: Auth` field and a `provider`.
- **BREAKING:** `CompletionParameters` is normalized intent, not a wire shape (no
  longer (de)serialized directly); the `provider` and `stream` fields are gone
  (OpenRouter routing now goes through `with_openrouter_routing`).
- **BREAKING:** `NodeCompletionParameters` replaces `cost_tracking: CostTrackingType`
  with `track_cost: bool` (+ `token_price`); `with_openrouter_cost_tracking()` is
  removed in favor of `with_cost_tracking(true)`.
- **BREAKING:** `CostInfo` replaces `cached_tokens` with `cache_read_tokens` /
  `cache_write_tokens` and adds `resolution`.
- **BREAKING:** `MediaData` uses an explicit `is_url` flag instead of a magic
  `format == "url"` sentinel; `from_file` fails loudly when the format can't be
  determined.
- Streaming uses an idle timeout (max silence between chunks) rather than a total
  deadline, so a long live generation isn't killed but a dead connection fails fast.

### Removed

- **BREAKING:** `CostTrackingType` enum, `LLMClient::with_timeout`,
  `validate_json_response`, `configure_logging_with_filter`, and the
  `MissingConfig` / `Url` / `NodeNotFound` / `Other` error variants.

### Fixed

- OpenAI/OpenRouter cache-write tokens are read from the correct field
  (`prompt_tokens_details.cache_write_tokens`) and treated as additive (not
  subtracted from `prompt_tokens`), fixing cost underestimation on cache-heavy
  requests.
- JSON repair: depth guard against stack overflow on pathological input, correct
  duplicate-key collapsing, float-overflow handling, smart-quote delimiters.

## [0.3.0] - 2026-02-12

### Added

- **CompletionContext**: Enforced cost tracking wrapper for LLM completions. Wraps a `GeneratorInfo` and guarantees every completion reports cost via an async callback. This is the mechanism WeaveMind uses to track AI usage costs.
  - `CompletionContext::new()`, `report_cost()`, `is_byok()`
  - `CompletionMeta` struct with userId, workflowId, executionId, nodeId, isByok
  - `AsyncCostCallback` type for async cost ingestion (database writes, HTTP, etc.)
- **TrackedStream**: Streaming completion wrapper that automatically reports cost when the stream finishes or is cancelled (dropped).
  - `next_chunk()`, `collect_and_report()`, `accumulated()`, `is_finished()`
  - Drop impl spawns background cost query for cancelled streams
- **Tracked completion methods on ChatNode**:
  - `complete_tracked()`: non-streaming with enforced cost reporting
  - `complete_streaming_tracked()`: returns a `TrackedStream`
  - `complete_streaming_collect_tracked()`: streaming collect with cost reporting
- **OpenRouter generation cost fallback**: When usage data is missing (cancelled streams, some providers), queries OpenRouter's `/api/v1/generation` endpoint with retry backoff

### Changed

- `CompletionMeta` derives `Serialize` and `Deserialize` for downstream use
- Drop-based cost reporting uses `Handle::try_current()` guard (no panic if dropped outside tokio runtime)
- Generation cost query URL-encodes the generation ID parameter
- Cancelled stream cost query retries 3 times (1s, 2s, 4s backoff) instead of a single 2s wait

## [0.2.0] - 2025-12-14

### Added

- **Tree Navigation**: `get_root()` to navigate to root from any node
- **Tree Manipulation**: `detach()` to remove a node from its parent, `merge()` to combine trees
- **Tree Iteration**: `iter_depth_first()`, `iter_breadth_first()`, `iter_leaves()`, `node_count()`
- **Format Kwargs**: Template substitution with `{placeholders}` in message content
  - `set_format_kwarg()`, `get_format_kwarg()`, `formatted_thread()`
  - Supports null placeholders in JSON (filled at runtime)
- **Thread Serialization**: Save and load conversation threads to/from JSON
  - `save_thread()`, `from_thread_file()`, `from_thread_json()`, `from_messages()`
  - `ThreadData` and `ThreadMessage` structs for serialization
- **Cost Tracking**: OpenRouter usage accounting with callbacks
  - `CostInfo`, `CostTrackingType`, `CostCallback` types
  - `with_openrouter_cost_tracking()`, `with_cost_callback()` on `NodeCompletionParameters`
  - Works with both streaming and non-streaming completions
- **Role Helper**: `Role::as_str()` method for string conversion

### Changed

- `Usage` struct now includes `cost`, `cached_tokens`, and `reasoning_tokens` fields
- `pretty_messages()` and `format_conversation()` now apply format_kwargs
- Streaming now waits for usage chunk after finish_reason (OpenRouter sends usage last)

### Fixed

- Streaming completions now correctly receive usage data from OpenRouter

## [0.1.1] - 2025-12-13

### Fixed
- Fixed rustdoc warnings for bare URLs
- Fixed clippy warning: use `is_none_or` instead of `map_or`
- Updated MSRV to 1.83 (required by `icu_properties_data` dependency)

## [0.1.0] - 2025-12-13

### Added

- Initial release
- **ChatNode**: Tree-based conversation structure with branching support
- **Streaming**: SSE-based streaming completions via `reqwest-eventsource`
- **Multimodal**: Support for images (`ImageData`) and audio (`AudioData`)
- **JSON Repair**: Robust JSON repair for malformed LLM outputs
- **Retry Logic**: Exponential backoff with configurable retry attempts
- **Provider Settings**: OpenRouter provider routing (sort, ignore, data_collection)
- **Force Prepend**: Constrained generation with forced response prefixes
- **Pretty Print**: Conversation formatting utilities
- **Pre-configured Providers**: OpenRouter, OpenAI, Anthropic presets
- **Custom Parameters**: Pass arbitrary extra parameters to APIs
- **CLI Tool**: JSON repair command-line utility

### Supported Providers

- OpenRouter (primary target)
- OpenAI
- Any OpenAI-compatible API

### Dependencies

- `tokio` for async runtime
- `reqwest` for HTTP client
- `reqwest-eventsource` for SSE streaming
- `serde` / `serde_json` for serialization
- `tracing` for logging
