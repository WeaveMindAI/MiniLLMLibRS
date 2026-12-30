//! HTTP client for LLM API requests

use super::response::{preview_str, CompletionResponse};
use super::streaming::StreamingCompletion;
use crate::error::{MiniLLMError, Result};
use crate::generator::{CompletionParameters, GeneratorInfo};
use crate::message::Message;
use bytes::{Buf, Bytes};
use eventsource_stream::Eventsource;
use futures::{Stream, StreamExt};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, CONTENT_TYPE};
use reqwest_middleware::ClientWithMiddleware;
use std::time::{Duration, Instant};

/// Map a transport error from `send()` into a typed error, surfacing timeouts
/// as the distinct `Timeout` variant (consumers and retry logic discriminate on
/// it) rather than collapsing every transport failure into `Http`. An error
/// raised by an injected middleware layer (not the wire) surfaces as
/// `InvalidParameter`: it is the caller's own client refusing the request,
/// with the middleware's message.
fn map_send_error(e: reqwest_middleware::Error) -> MiniLLMError {
    match e {
        reqwest_middleware::Error::Reqwest(e) if e.is_timeout() => MiniLLMError::Timeout,
        reqwest_middleware::Error::Reqwest(e) => MiniLLMError::Http(e),
        reqwest_middleware::Error::Middleware(e) => {
            MiniLLMError::InvalidParameter(format!("injected client refused the request: {e:#}"))
        }
    }
}

/// Body-read errors come from plain reqwest (the middleware only wraps the
/// send), so they keep the original timeout/Http mapping.
fn map_body_error(e: reqwest::Error) -> MiniLLMError {
    if e.is_timeout() {
        MiniLLMError::Timeout
    } else {
        MiniLLMError::Http(e)
    }
}

/// What is left of `timeout` since `started`: a request's one deadline covers
/// both the lookup its body may wait on and the send.
fn time_left(timeout: Option<Duration>, started: Instant) -> Option<Duration> {
    timeout.map(|t| t.saturating_sub(started.elapsed()))
}

/// GET `url` with `headers`, within `timeout`: the status and the body text.
/// Every side call the crate makes (model lookups, price reads, cost queries)
/// goes through here, so its failures map the way a request's do.
pub(crate) async fn get_text(
    client: &ClientWithMiddleware,
    url: &str,
    headers: HeaderMap,
    timeout: Duration,
) -> Result<(reqwest::StatusCode, String)> {
    let response = client
        .get(url)
        .headers(headers)
        .timeout(timeout)
        .send()
        .await
        .map_err(map_send_error)?;
    let status = response.status();
    let body = response.text().await.map_err(map_body_error)?;
    Ok((status, body))
}

/// The headers a request for `generator` carries, besides its content type:
/// the provider's auth and attribution headers, then the generator's custom
/// headers, which win on a key collision.
pub(crate) fn generator_headers(generator: &GeneratorInfo) -> Result<HeaderMap> {
    let mut headers = HeaderMap::new();
    let auth = generator.provider.auth_headers(&generator.auth)?;
    let attribution = generator
        .provider
        .attribution_headers(generator.app_attribution.as_ref());
    for (name, value) in auth
        .iter()
        .chain(attribution.iter())
        .chain(generator.custom_headers.iter())
    {
        let header_name = HeaderName::try_from(name.as_str()).map_err(|e| {
            MiniLLMError::InvalidParameter(format!("Invalid header name '{}': {}", name, e))
        })?;
        let header_value = HeaderValue::from_str(value).map_err(|e| {
            MiniLLMError::InvalidParameter(format!("Invalid header value for '{}': {}", name, e))
        })?;
        headers.insert(header_name, header_value);
    }
    Ok(headers)
}

/// HTTP client for making LLM API requests.
///
/// Wraps a `reqwest_middleware::ClientWithMiddleware`, so a caller can inject
/// its own client ([`LLMClient::with_client`]) and every request this crate
/// makes for a completion (including streaming and out-of-band cost queries)
/// rides the caller's routing and middleware. A plain `reqwest::Client`
/// converts into one, so injection costs the caller nothing extra.
#[derive(Clone)]
pub struct LLMClient {
    client: ClientWithMiddleware,
}

impl Default for LLMClient {
    fn default() -> Self {
        Self::new()
    }
}

impl LLMClient {
    /// The underlying client, for the crate's other HTTP needs (the model
    /// catalog, out-of-band cost queries), so they share one pool AND one
    /// middleware stack.
    pub(crate) fn http(&self) -> &ClientWithMiddleware {
        &self.client
    }

    /// Create a new LLM client with default settings.
    ///
    /// The backstop is 600s of SILENCE on a connection, never a total
    /// duration, so a long live stream is not cut off while a dead connection
    /// still fails. A request's own timeout (`with_timeout`) applies on top.
    /// TLS runs on ring (or the process default crypto library, if one is
    /// installed) and trusts the Mozilla root certificates built into the
    /// library, so it needs no CA certificates from the system.
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .read_timeout(Duration::from_secs(600))
            .tls_backend_preconfigured(default_tls_config())
            .build()
            .expect("Failed to create HTTP client");
        Self::with_client(client)
    }

    /// Create an LLM client over a caller-supplied HTTP client. Accepts a
    /// plain `reqwest::Client` or a `ClientWithMiddleware`; every request
    /// this crate makes goes through it.
    pub fn with_client(client: impl Into<ClientWithMiddleware>) -> Self {
        Self {
            client: client.into(),
        }
    }

    /// Build headers for a request.
    ///
    /// The provider owns BOTH the auth headers (OpenAI `Authorization: Bearer`,
    /// Anthropic `x-api-key`/bearer + version) and the app-attribution headers
    /// (e.g. OpenRouter's `HTTP-Referer`/`X-Title`); the generator supplies the
    /// `Auth` strategy and the app identity. Custom headers are applied last and
    /// win on a key collision.
    fn build_headers(&self, generator: &GeneratorInfo) -> Result<HeaderMap> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        // Added after the content type, so a custom header may override it.
        headers.extend(generator_headers(generator)?);
        Ok(headers)
    }

    /// Build the request body via the generator's provider (the provider owns the
    /// wire shape: OpenAI `/chat/completions` vs Anthropic `/v1/messages`).
    /// Every request passes here, so this is where the caller's `params` become
    /// [`GeneratorInfo::request_params`]: the same parameters a cost estimate
    /// prices. Any lookup it takes (a required cap the caller left unset)
    /// rides this client and waits at most half of the request's `timeout`,
    /// after which the request goes out with 4096: a lookup never fails a
    /// request, and the request keeps the other half (see [`time_left`]).
    pub(crate) async fn build_body_with_usage(
        &self,
        generator: &GeneratorInfo,
        messages: &[Message],
        params: &CompletionParameters,
        stream: bool,
        include_usage: bool,
        timeout: Option<Duration>,
    ) -> Result<serde_json::Value> {
        let sent = generator
            .request_params_over(&self.client, params, timeout.map(|t| t / 2))
            .await;
        generator
            .provider
            .build_request(&generator.model, messages, &sent, stream, include_usage)
    }

    /// Make a non-streaming completion request
    pub async fn complete(
        &self,
        generator: &GeneratorInfo,
        messages: &[Message],
        params: &CompletionParameters,
    ) -> Result<CompletionResponse> {
        self.complete_with_usage_tracking(generator, messages, params, false, None)
            .await
    }

    /// Make a non-streaming completion request with usage tracking option.
    ///
    /// `timeout` overrides the pooled client's default timeout for this single
    /// request, so callers needing a custom timeout reuse the shared connection
    /// pool instead of building a throwaway client.
    pub async fn complete_with_usage_tracking(
        &self,
        generator: &GeneratorInfo,
        messages: &[Message],
        params: &CompletionParameters,
        include_usage: bool,
        timeout: Option<Duration>,
    ) -> Result<CompletionResponse> {
        let started = Instant::now();
        let url = generator.completions_url();
        let headers = self.build_headers(generator)?;
        let body = self
            .build_body_with_usage(generator, messages, params, false, include_usage, timeout)
            .await?;

        tracing::debug!(url = %url, model = %generator.model, include_usage = %include_usage, "Making completion request");

        let mut request = self.client.post(&url).headers(headers).json(&body);
        if let Some(left) = time_left(timeout, started) {
            request = request.timeout(left);
        }
        let response = request.send().await.map_err(map_send_error)?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response.text().await.unwrap_or_default();
            tracing::error!(status = %status, error = %error_text, "API request failed");
            return Err(MiniLLMError::Api {
                status: status.as_u16(),
                message: error_text,
            });
        }

        // A read failure here is a transport error → MiniLLMError::Http.
        let response_bytes = response.bytes().await.map_err(map_body_error)?;

        let raw: serde_json::Value = serde_json::from_slice(&response_bytes).map_err(|e| {
            let preview = preview_str(&String::from_utf8_lossy(&response_bytes));
            tracing::error!(
                "Failed to parse LLM response as JSON: {}. Body: {}",
                e,
                preview
            );
            MiniLLMError::MalformedResponse(format!("non-JSON body: {}", preview))
        })?;

        tracing::debug!("Received completion response");

        generator.provider.parse_response(raw)
    }

    /// Make a streaming completion request
    pub async fn complete_streaming(
        &self,
        generator: &GeneratorInfo,
        messages: &[Message],
        params: &CompletionParameters,
    ) -> Result<StreamingCompletion> {
        self.complete_streaming_with_usage(generator, messages, params, false, None)
            .await
    }

    /// Make a streaming completion request with usage tracking option.
    ///
    /// `timeout` is an **idle** timeout (max silence between SSE events), not a
    /// total-duration cap: a long but live generation must not be killed, but a
    /// dead connection that goes silent should fail loudly. It is enforced
    /// per-event inside the stream, not via the request builder.
    pub async fn complete_streaming_with_usage(
        &self,
        generator: &GeneratorInfo,
        messages: &[Message],
        params: &CompletionParameters,
        include_usage: bool,
        idle_timeout: Option<Duration>,
    ) -> Result<StreamingCompletion> {
        let started = Instant::now();
        let url = generator.completions_url();
        let headers = self.build_headers(generator)?;
        let body = self
            .build_body_with_usage(
                generator,
                messages,
                params,
                true,
                include_usage,
                idle_timeout,
            )
            .await?;

        tracing::debug!(url = %url, model = %generator.model, include_usage = %include_usage, "Starting streaming completion");

        // Note: deliberately NOT `.timeout()` on the request builder, which caps
        // total duration, which wrongly kills long legitimate streams. The idle
        // timeout is applied per-event by the stream task instead.
        //
        // The request is sent ONCE, through the (possibly injected) client,
        // and the SSE frames are parsed off the response's own byte stream.
        // No reconnect-and-replay: a broken completion stream surfaces as a
        // loud stream error, never a silently re-sent (re-billed) request.
        let send = self.client.post(&url).headers(headers).json(&body).send();
        // The idle timeout bounds the wait for the stream's START too:
        // silence before the response headers is still silence, and a dead
        // host must fail loudly, not park until the pool timeout.
        let response = match time_left(idle_timeout, started) {
            Some(dur) => tokio::time::timeout(dur, send)
                .await
                .map_err(|_| MiniLLMError::Timeout)?,
            None => send.await,
        }
        .map_err(map_send_error)?;
        let status = response.status();
        if !status.is_success() {
            let error_text = response.text().await.unwrap_or_default();
            tracing::error!(status = %status, error = %error_text, "streaming API request failed");
            return Err(MiniLLMError::Api {
                status: status.as_u16(),
                message: error_text,
            });
        }
        let events = without_bom(response.bytes_stream()).eventsource();

        // Wait for a trailing usage chunk only if the PROVIDER will actually send
        // one (not merely because the caller asked to track cost): a provider with
        // no usage opt-in would otherwise wedge the stream until the idle timeout.
        let expect_usage = generator.provider.emits_stream_usage(include_usage);

        // The real generation id arrives on the SSE chunks (the provider's
        // `gen-...`); the stream starts with an empty id and adopts the first one
        // it sees, so out-of-band cost resolution targets the real generation.
        Ok(StreamingCompletion::from_sse_events(
            events,
            generator.model.clone(),
            expect_usage,
            idle_timeout,
            generator.provider.clone(),
        ))
    }
}

/// `body` without the UTF-8 byte order mark it may start with, which an event
/// stream is allowed to and which means nothing. `eventsource-stream` panics
/// on one (RUSTSEC-2026-0733), so none reaches it. The mark can arrive cut
/// over several chunks.
fn without_bom<E>(
    body: impl Stream<Item = std::result::Result<Bytes, E>>,
) -> impl Stream<Item = std::result::Result<Bytes, E>> {
    const BOM: &[u8] = b"\xEF\xBB\xBF";
    // How much of the mark came so far; `None` past the start of the body.
    let mut seen = Some(0);
    body.map(move |chunk| {
        let mut chunk = chunk?;
        while let Some(matched) = seen {
            match chunk.first() {
                None => break,
                Some(byte) if *byte == BOM[matched] => {
                    chunk.advance(1);
                    seen = (matched + 1 < BOM.len()).then_some(matched + 1);
                }
                // Not the mark after all: what was held back goes first.
                Some(_) => {
                    seen = None;
                    if matched > 0 {
                        chunk = [&BOM[..matched], &chunk[..]].concat().into();
                    }
                }
            }
        }
        Ok(chunk)
    })
}

/// The TLS setup of the client this crate builds itself: ring as the crypto
/// library, unless the program installed another one as the process default,
/// and the Mozilla root certificates bundled by `webpki-roots`, so a host with
/// no CA certificates of its own (a slim container image) still connects.
///
/// reqwest sets nothing on a config handed to it this way, so the ALPN list
/// is set here: `h2` first, then `http/1.1`, the same list reqwest sets on a
/// config it builds itself, so a server that speaks HTTP/2 is reached over it.
///
/// rustls marks ring deprecated because it has no post-quantum key exchange.
/// It stays the default here because it builds with no C library; a program
/// that wants another one installs it as the process default.
#[allow(deprecated)]
fn default_tls_config() -> rustls::ClientConfig {
    let provider = rustls::crypto::CryptoProvider::get_default()
        .cloned()
        .unwrap_or_else(|| std::sync::Arc::new(rustls::crypto::ring::default_provider()));
    let roots = rustls::RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    let mut config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .expect("the crypto provider supports neither TLS 1.2 nor TLS 1.3")
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    config
}

/// Global shared client instance
static GLOBAL_CLIENT: std::sync::OnceLock<LLMClient> = std::sync::OnceLock::new();

/// The client a generator uses when nobody gave it one with
/// [`GeneratorInfo::with_http_client`](crate::GeneratorInfo::with_http_client):
/// one per program, its connections reused across calls. It suits a program
/// with one tokio runtime. A connection belongs to the runtime that opened
/// it, so with several runtimes, give each its own client.
pub fn global_client() -> &'static LLMClient {
    GLOBAL_CLIENT.get_or_init(LLMClient::new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::{CompletionParameters, GeneratorInfo};
    use crate::message::Message;
    use crate::provider::OpenRouterRouting;

    /// The body a request with these inputs would carry.
    fn request_body(
        client: &LLMClient,
        generator: &GeneratorInfo,
        messages: &[Message],
        params: &CompletionParameters,
        stream: bool,
        include_usage: bool,
    ) -> Result<serde_json::Value> {
        futures::executor::block_on(client.build_body_with_usage(
            generator,
            messages,
            params,
            stream,
            include_usage,
            None,
        ))
    }

    /// The `data` of every event of a body that arrives as `chunks`.
    fn events_of(chunks: &[&'static [u8]]) -> Vec<String> {
        let body = futures::stream::iter(chunks.to_vec())
            .map(|chunk| Ok::<_, std::convert::Infallible>(Bytes::from_static(chunk)));
        futures::executor::block_on(
            without_bom(body)
                .eventsource()
                .map(|event| event.unwrap().data)
                .collect(),
        )
    }

    /// A body may start with a byte order mark, whole or cut over chunks,
    /// which `eventsource-stream` alone panics on.
    #[test]
    fn a_stream_that_starts_with_a_byte_order_mark_is_read() {
        let read = ["hi", "you"];
        assert_eq!(events_of(&[b"\xEF\xBB\xBFdata: hi\n\ndata: you\n\n"]), read);
        assert_eq!(
            events_of(&[b"\xEF", b"", b"\xBB", b"\xBFdata: hi\n\n", b"data: you\n\n"]),
            read
        );
        assert_eq!(events_of(&[b"data: hi\n\n", b"data: you\n\n"]), read);
    }

    /// Only the mark at the very start goes: a first character that shares
    /// its first bytes, and a mark further on, are the body's own.
    #[test]
    fn only_a_whole_mark_at_the_start_is_dropped() {
        let kept = |chunks: &[&'static [u8]]| -> Vec<u8> {
            let body = futures::stream::iter(chunks.to_vec())
                .map(|chunk| Ok::<_, std::convert::Infallible>(Bytes::from_static(chunk)));
            let parts: Vec<_> = futures::executor::block_on(without_bom(body).collect());
            parts.into_iter().flat_map(|part| part.unwrap()).collect()
        };
        assert_eq!(kept(&[b"\xEF\xBB", b"\xBEx"]), b"\xEF\xBB\xBEx");
        assert_eq!(kept(&[b"\xEF\xBC\x81"]), b"\xEF\xBC\x81");
        assert_eq!(kept(&[b"a\xEF\xBB\xBF"]), b"a\xEF\xBB\xBF");
        assert_eq!(kept(&[b"\xEF\xBB\xBF\xEF\xBB\xBF"]), b"\xEF\xBB\xBF");
    }

    fn test_generator() -> GeneratorInfo {
        GeneratorInfo::new("Test", "https://api.example.com/v1", "test-model")
    }

    fn test_messages() -> Vec<Message> {
        vec![Message::system("You are helpful."), Message::user("Hello")]
    }

    #[test]
    fn test_body_includes_basic_fields() {
        let client = LLMClient::new();
        let gen = test_generator();
        let params = CompletionParameters::new()
            .with_temperature(0.5)
            .with_max_tokens(1024);
        let body = request_body(&client, &gen, &test_messages(), &params, false, false).unwrap();

        assert_eq!(body["model"], "test-model");
        assert_eq!(body["stream"], false);
        assert_eq!(body["temperature"], 0.5);
        // Default generator uses the modern max_completion_tokens key, not max_tokens.
        assert_eq!(body["max_completion_tokens"], 1024);
        assert!(body.get("max_tokens").is_none());
        assert!(body.get("usage").is_none());
    }

    #[test]
    fn test_body_legacy_token_field() {
        use crate::provider::GenericProvider;
        use std::sync::Arc;
        let client = LLMClient::new();
        let gen = test_generator().with_provider(Arc::new(GenericProvider {
            legacy_token_limit: true,
        }));
        let params = CompletionParameters::new().with_max_tokens(1024);
        let body = request_body(&client, &gen, &test_messages(), &params, false, false).unwrap();

        // Legacy generator uses max_tokens and never emits max_completion_tokens.
        assert_eq!(body["max_tokens"], 1024);
        assert!(body.get("max_completion_tokens").is_none());
    }

    #[test]
    fn test_body_includes_usage_when_requested() {
        use crate::provider::OpenRouterProvider;
        use std::sync::Arc;
        let client = LLMClient::new();
        // The usage opt-in is provider-specific; OpenRouter uses usage:{include:true}.
        let gen = test_generator().with_provider(Arc::new(OpenRouterProvider));
        let params = CompletionParameters::new();
        let body = request_body(&client, &gen, &test_messages(), &params, false, true).unwrap();

        assert_eq!(body["usage"]["include"], true);
    }

    #[test]
    fn test_openai_streaming_usage_opt_in() {
        use crate::provider::OpenAiProvider;
        use std::sync::Arc;
        let client = LLMClient::new();
        let gen = test_generator().with_provider(Arc::new(OpenAiProvider));
        let params = CompletionParameters::new();
        // OpenAI opts into streaming usage via stream_options, only when streaming.
        let body = request_body(&client, &gen, &test_messages(), &params, true, true).unwrap();
        assert_eq!(body["stream_options"]["include_usage"], true);
        // Non-streaming: no opt-in needed (usage always present).
        let body = request_body(&client, &gen, &test_messages(), &params, false, true).unwrap();
        assert!(body.get("stream_options").is_none());
    }

    /// Every request carries the generator's defaults under the caller's
    /// params, also when it is made straight through the client.
    #[test]
    fn a_request_carries_the_generator_defaults_under_the_callers_params() {
        let client = LLMClient::new();
        let gen = test_generator().with_default_params(
            CompletionParameters::new()
                .with_temperature(0.2)
                .with_max_tokens(50),
        );
        let params = CompletionParameters::new().with_temperature(0.9);
        let body = request_body(&client, &gen, &test_messages(), &params, false, false).unwrap();
        assert_eq!(body["temperature"], 0.9);
        assert_eq!(body["max_completion_tokens"], 50);
    }

    #[test]
    fn test_extra_param_collision_fails_loudly() {
        let client = LLMClient::new();
        let gen = test_generator();
        // An `extra` key colliding with a typed param must error, not silently clobber.
        let params = CompletionParameters::new()
            .with_temperature(0.5)
            .with_extra("temperature", serde_json::json!(2.0));
        assert!(request_body(&client, &gen, &test_messages(), &params, false, false).is_err());
        // ...and one colliding with a request-owned key.
        let params = CompletionParameters::new().with_extra("model", serde_json::json!("x"));
        assert!(request_body(&client, &gen, &test_messages(), &params, false, false).is_err());
        // A genuinely-extra key is fine.
        let params = CompletionParameters::new().with_extra("logit_bias", serde_json::json!({}));
        assert!(request_body(&client, &gen, &test_messages(), &params, false, false).is_ok());
    }

    #[test]
    fn test_body_includes_all_sampling_params() {
        let client = LLMClient::new();
        let gen = test_generator();
        let params = CompletionParameters {
            max_tokens: Some(512),
            temperature: Some(0.9),
            top_p: Some(0.95),
            top_k: Some(40),
            frequency_penalty: Some(0.5),
            presence_penalty: Some(0.3),
            repetition_penalty: Some(1.2),
            stop: Some(vec!["END".to_string()]),
            seed: Some(42),
            response_format: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            reasoning: None,
            extra: None,
        };
        let body = request_body(&client, &gen, &test_messages(), &params, false, false).unwrap();

        assert_eq!(body["max_completion_tokens"], 512);
        // EXACT equality, not approximate: these reach the wire as JSON
        // text, and the one historical bug here was f32 fields widening
        // 0.9 into "0.8999999761581421" on the wire (rejected by
        // providers that cap the decimals, e.g. Z.AI at two).
        assert_eq!(body["temperature"], serde_json::json!(0.9));
        assert_eq!(body["top_p"], serde_json::json!(0.95));
        assert_eq!(body["top_k"], 40);
        assert_eq!(body["frequency_penalty"], serde_json::json!(0.5));
        assert_eq!(body["presence_penalty"], serde_json::json!(0.3));
        assert_eq!(body["repetition_penalty"], serde_json::json!(1.2));
        assert_eq!(body["stop"][0], "END");
        assert_eq!(body["seed"], 42);
    }

    #[test]
    fn test_body_includes_provider_settings() {
        let client = LLMClient::new();
        let gen = test_generator();
        let params = CompletionParameters::new()
            .with_openrouter_routing(OpenRouterRouting::new().deny_data_collection());
        let body = request_body(&client, &gen, &test_messages(), &params, false, false).unwrap();

        assert_eq!(body["provider"]["data_collection"], "deny");
    }

    #[test]
    fn test_body_includes_provider_order_and_sort() {
        let client = LLMClient::new();
        let gen = test_generator();
        let params = CompletionParameters::new().with_openrouter_routing(
            OpenRouterRouting::new()
                .with_order(vec!["Anthropic".to_string(), "OpenAI".to_string()])
                .sort_by_latency()
                .with_fallbacks(false),
        );
        let body = request_body(&client, &gen, &test_messages(), &params, false, false).unwrap();

        assert_eq!(body["provider"]["order"][0], "Anthropic");
        assert_eq!(body["provider"]["order"][1], "OpenAI");
        assert_eq!(body["provider"]["sort"], "latency");
        assert_eq!(body["provider"]["allow_fallbacks"], false);
    }

    #[test]
    fn test_body_includes_extra_params() {
        let client = LLMClient::new();
        let gen = test_generator();
        let params = CompletionParameters::new()
            .with_extra("custom_field", serde_json::json!("custom_value"))
            .with_extra("custom_number", serde_json::json!(42));
        let body = request_body(&client, &gen, &test_messages(), &params, false, false).unwrap();

        assert_eq!(body["custom_field"], "custom_value");
        assert_eq!(body["custom_number"], 42);
    }

    #[test]
    fn test_body_includes_tools_and_tool_choice() {
        use crate::tools::{ToolChoice, ToolDefinition};
        let client = LLMClient::new();
        let gen = test_generator();
        let params = CompletionParameters::new()
            .with_tool(ToolDefinition::new(
                "get_weather",
                "Get the weather",
                serde_json::json!({ "type": "object", "properties": {} }),
            ))
            .with_tool_choice(ToolChoice::Auto)
            .with_parallel_tool_calls(false);
        let body = request_body(&client, &gen, &test_messages(), &params, false, false).unwrap();

        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["tools"][0]["function"]["name"], "get_weather");
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["parallel_tool_calls"], false);
    }

    #[test]
    fn test_body_includes_response_format() {
        let client = LLMClient::new();
        let gen = test_generator();
        let params = CompletionParameters::new().with_json_response();
        let body = request_body(&client, &gen, &test_messages(), &params, false, false).unwrap();

        assert_eq!(body["response_format"]["type"], "json_object");
    }

    #[test]
    fn test_body_omits_none_fields() {
        let client = LLMClient::new();
        let gen = test_generator();
        let params = CompletionParameters {
            max_tokens: None,
            temperature: None,
            top_p: None,
            top_k: None,
            frequency_penalty: None,
            presence_penalty: None,
            repetition_penalty: None,
            stop: None,
            seed: None,
            response_format: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            reasoning: None,
            extra: None,
        };
        let body = request_body(&client, &gen, &test_messages(), &params, false, false).unwrap();

        // Only model, messages, stream should be present
        assert!(body.get("max_tokens").is_none());
        assert!(body.get("max_completion_tokens").is_none());
        assert!(body.get("temperature").is_none());
        assert!(body.get("top_p").is_none());
        assert!(body.get("top_k").is_none());
        assert!(body.get("frequency_penalty").is_none());
        assert!(body.get("presence_penalty").is_none());
        assert!(body.get("repetition_penalty").is_none());
        assert!(body.get("stop").is_none());
        assert!(body.get("seed").is_none());
        assert!(body.get("response_format").is_none());
        assert!(body.get("tools").is_none());
        assert!(body.get("tool_choice").is_none());
        assert!(body.get("provider").is_none());
    }

    #[test]
    fn test_body_stream_flag() {
        let client = LLMClient::new();
        let gen = test_generator();
        let params = CompletionParameters::new();

        let body_no_stream =
            request_body(&client, &gen, &test_messages(), &params, false, false).unwrap();
        assert_eq!(body_no_stream["stream"], false);

        let body_stream =
            request_body(&client, &gen, &test_messages(), &params, true, false).unwrap();
        assert_eq!(body_stream["stream"], true);
    }

    #[test]
    fn test_body_messages_serialization() {
        let client = LLMClient::new();
        let gen = test_generator();
        let params = CompletionParameters::new();
        let body = request_body(&client, &gen, &test_messages(), &params, false, false).unwrap();

        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[0]["content"], "You are helpful.");
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[1]["content"], "Hello");
    }

    #[tokio::test]
    async fn test_per_request_timeout_is_respected() {
        // Start a TCP listener that accepts but never responds
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        // Accept connections but never send a response
        tokio::spawn(async move {
            loop {
                let (_socket, _) = listener.accept().await.unwrap();
                // Hold the connection open, never respond
                tokio::time::sleep(Duration::from_secs(60)).await;
            }
        });

        // The pooled client only fails a connection after 600s of silence; the per-request timeout is the deadline here.
        let client = LLMClient::new();
        let gen = GeneratorInfo::new("Test", format!("http://{}", addr), "test-model")
            .with_api_key("fake-key");
        let messages = vec![Message::user("Hello")];
        let params = CompletionParameters::new();

        let start = std::time::Instant::now();
        let result = client
            .complete_with_usage_tracking(
                &gen,
                &messages,
                &params,
                false,
                Some(Duration::from_secs(1)),
            )
            .await;
        let elapsed = start.elapsed();

        // Should fail (timeout or connection error)
        assert!(result.is_err(), "Expected timeout error, got success");
        // Should complete in roughly 1-3 seconds, not 600
        assert!(
            elapsed.as_secs() < 5,
            "Timeout took too long: {:?} (expected ~1s)",
            elapsed
        );
    }

    #[tokio::test]
    async fn test_streaming_idle_timeout_fires_on_silence() {
        // A server that accepts but never answers must trip the idle
        // timeout, not hang to the pool timeout. Silence before the
        // response headers counts as silence, so the loud error surfaces
        // at the send itself.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (_socket, _) = listener.accept().await.unwrap();
                tokio::time::sleep(Duration::from_secs(60)).await;
            }
        });

        let client = LLMClient::new();
        let gen = GeneratorInfo::new("Test", format!("http://{}", addr), "test-model")
            .with_api_key("fake-key");
        let messages = vec![Message::user("Hello")];
        let params = CompletionParameters::new();

        let start = std::time::Instant::now();
        let result = client
            .complete_streaming_with_usage(
                &gen,
                &messages,
                &params,
                false,
                Some(Duration::from_secs(1)),
            )
            .await;
        let elapsed = start.elapsed();
        assert!(
            matches!(result, Err(MiniLLMError::Timeout)),
            "expected a loud Timeout on pre-response silence"
        );
        assert!(
            elapsed.as_secs() < 5,
            "idle timeout took too long: {:?} (expected ~1s)",
            elapsed
        );
    }

    #[test]
    fn attribution_headers_are_provider_specific() {
        use crate::provider::{OpenAiProvider, OpenRouterProvider};
        use std::sync::Arc;
        let client = LLMClient::new();

        // OpenRouter turns app attribution into HTTP-Referer / X-Title.
        let gen = test_generator()
            .with_provider(Arc::new(OpenRouterProvider))
            .with_app_attribution("https://app.example", "MyApp");
        let headers = client.build_headers(&gen).unwrap();
        assert_eq!(headers.get("HTTP-Referer").unwrap(), "https://app.example");
        assert_eq!(headers.get("X-Title").unwrap(), "MyApp");

        // A non-OpenRouter provider injects NO attribution headers, even with an
        // app identity set (attribution is provider-specific wire).
        let gen = test_generator()
            .with_provider(Arc::new(OpenAiProvider))
            .with_app_attribution("https://app.example", "MyApp");
        let headers = client.build_headers(&gen).unwrap();
        assert!(headers.get("HTTP-Referer").is_none());
        assert!(headers.get("X-Title").is_none());
    }
}
