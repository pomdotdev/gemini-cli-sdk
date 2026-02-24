//! Integration tests using `MockTransport`.
//!
//! These tests exercise the full `Client` → `MockTransport` path without
//! spawning a real subprocess. All tests require the `testing` crate feature.
//!
//! Run with:
//!   cargo test -p gemini-cli-sdk --features testing

#![cfg(feature = "testing")]

use std::sync::Arc;

use gemini_cli_sdk::{
    Client, ClientConfig, Error, HookDecision, HookEvent, HookInput, HookMatcher, HookOutput,
    Message, Transport, UserContent,
};
use gemini_cli_sdk::testing::{
    MockTransport, ScenarioBuilder, assistant_text, plan, prompt_result, thought_text, tool_call,
    tool_result,
};
use tokio_stream::StreamExt as _;

// ── Helpers ──────────────────────────────────────────────────────────────────

/// Minimal config — only the required `prompt` field.
fn minimal_config() -> ClientConfig {
    ClientConfig::builder().prompt("test").build()
}

/// Config with a specific model set.
fn config_with_model(model: &str) -> ClientConfig {
    ClientConfig::builder()
        .prompt("test")
        .model(model)
        .build()
}

// ── Pre-connect state tests ───────────────────────────────────────────────────

/// A freshly constructed client backed by a mock transport must not report
/// itself as connected and must not have a session ID.
#[test]
fn test_mock_client_initial_state() {
    let transport = Arc::new(MockTransport::new(vec![]));
    let client = Client::with_mock_transport(minimal_config(), transport);

    assert!(
        !client.is_connected(),
        "is_connected must be false before connect()"
    );
    assert!(
        client.session_id().is_none(),
        "session_id must be None before connect()"
    );
}

/// The `prompt()` accessor must reflect the value set in the config.
#[test]
fn test_mock_client_prompt_accessor() {
    let config = ClientConfig::builder().prompt("what is 2+2?").build();
    let transport = Arc::new(MockTransport::new(vec![]));
    let client = Client::with_mock_transport(config, transport);

    assert_eq!(client.prompt(), "what is 2+2?");
}

/// `send()` before `connect()` must return `Err(Error::NotConnected)`.
#[tokio::test]
async fn test_mock_send_before_connect_returns_not_connected() {
    let transport = Arc::new(MockTransport::new(vec![]));
    let client = Client::with_mock_transport(minimal_config(), transport);

    let result = client.send("hello").await;
    assert!(result.is_err(), "send before connect must fail");
    let err = result.err().unwrap();
    assert!(
        matches!(err, Error::NotConnected),
        "error must be NotConnected, got: {err:?}"
    );
}

/// `send_content()` before `connect()` must return `Err(Error::NotConnected)`.
#[tokio::test]
async fn test_mock_send_content_before_connect_returns_not_connected() {
    let transport = Arc::new(MockTransport::new(vec![]));
    let client = Client::with_mock_transport(minimal_config(), transport);

    let result = client.send_content(vec![UserContent::text("hi")]).await;
    assert!(result.is_err(), "send_content before connect must fail");
    let err = result.err().unwrap();
    assert!(
        matches!(err, Error::NotConnected),
        "error must be NotConnected, got: {err:?}"
    );
}

// ── connect() tests ───────────────────────────────────────────────────────────

/// After `connect()`, the transport must be marked ready, the client must
/// report `is_connected() == true`, and `session_id()` must be `Some`.
///
/// The Mock transport's `send_request` path returns an empty JSON object for
/// both `initialize` and `session/new`. All fields on the wire response types
/// have `#[serde(default)]`, so deserialization succeeds — `session_id` in the
/// result defaults to an empty string, which the client stores as-is.
#[tokio::test]
async fn test_mock_connect_sets_connected_state() {
    let transport = Arc::new(MockTransport::new(vec![]));
    let mut client = Client::with_mock_transport(minimal_config(), transport.clone());

    client.connect().await.expect("connect must succeed");

    assert!(
        client.is_connected(),
        "is_connected must be true after connect()"
    );
    // session_id is Some after connect (may be an empty string from the mock).
    assert!(
        client.session_id().is_some(),
        "session_id must be Some after connect()"
    );
    assert!(
        transport.is_ready(),
        "transport must be ready after connect()"
    );
}

/// Calling `connect()` a second time on an already-connected client must
/// return `Err(Error::Config(_))`.
#[tokio::test]
async fn test_mock_double_connect_returns_error() {
    let transport = Arc::new(MockTransport::new(vec![]));
    let mut client = Client::with_mock_transport(minimal_config(), transport);

    client.connect().await.expect("first connect must succeed");

    let result = client.connect().await;
    let err = result.expect_err("second connect must fail");
    assert!(
        matches!(err, Error::Config(_)),
        "second connect must return Error::Config, got: {err:?}"
    );
}

/// `connect()` must capture the `initialize` and `session/new` JSON-RPC
/// requests in the mock's write buffer.
#[tokio::test]
async fn test_mock_connect_captures_initialize_and_session_new_writes() {
    let transport = Arc::new(MockTransport::new(vec![]));
    let mut client = Client::with_mock_transport(minimal_config(), transport.clone());

    client.connect().await.expect("connect must succeed");

    let writes = transport.captured_writes().await;
    // At minimum two writes: one for `initialize`, one for `session/new`.
    assert!(
        writes.len() >= 2,
        "expected at least 2 captured writes after connect, got {}",
        writes.len()
    );

    // The first write must be the `initialize` request.
    let first: serde_json::Value =
        serde_json::from_str(&writes[0]).expect("first write must be valid JSON");
    assert_eq!(first["method"], "initialize", "first request must be initialize");
    assert_eq!(first["jsonrpc"], "2.0");

    // The second write must be `session/new` (or `session/load` on resume).
    let second: serde_json::Value =
        serde_json::from_str(&writes[1]).expect("second write must be valid JSON");
    let method = second["method"].as_str().unwrap_or("");
    assert!(
        method == "session/new" || method == "session/load",
        "second request must be session/new or session/load, got: {method}"
    );
}

/// `close()` after `connect()` must succeed and mark the client as disconnected.
#[tokio::test]
async fn test_mock_close_after_connect() {
    let transport = Arc::new(MockTransport::new(vec![]));
    let mut client = Client::with_mock_transport(minimal_config(), transport);

    client.connect().await.expect("connect must succeed");
    client.close().await.expect("close must succeed");

    assert!(
        !client.is_connected(),
        "is_connected must be false after close()"
    );
}

/// `interrupt()` on a connected client must not return an error. The mock
/// transport's interrupt is a no-op, so this should always succeed.
#[tokio::test]
async fn test_mock_interrupt_does_not_panic() {
    let transport = Arc::new(MockTransport::new(vec![]));
    let mut client = Client::with_mock_transport(minimal_config(), transport);

    client.connect().await.expect("connect must succeed");
    client.interrupt().await.expect("interrupt must succeed");
}

// ── send() / streaming tests ──────────────────────────────────────────────────

/// After `connect()`, a `send()` call followed by `close()` must succeed even
/// when no messages are pre-loaded. The stream terminates immediately because
/// the channel has no items and `close()` drops the sender.
#[tokio::test]
async fn test_mock_send_empty_stream_terminates() {
    let transport = Arc::new(MockTransport::new(vec![]));
    let mut client = Client::with_mock_transport(minimal_config(), transport.clone());

    client.connect().await.expect("connect must succeed");

    // `send()` dispatches a `session/prompt` notification then returns the
    // notification-draining stream.
    let stream = client.send("hello").await.expect("send must succeed");
    tokio::pin!(stream);

    // Close the transport sender so the stream terminates.
    transport.close_stream().await;

    let messages: Vec<Message> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .filter_map(|r| r.ok())
        .collect();

    // No session/update notifications were pushed, so no messages are emitted.
    assert!(
        messages.is_empty(),
        "empty mock stream must yield no messages"
    );
}

/// Pre-loading an `assistant_text` message causes `send()` to yield one
/// `Message::Assistant` item with the expected text content.
#[tokio::test]
async fn test_mock_send_yields_preloaded_assistant_text() {
    let transport = Arc::new(MockTransport::new(vec![
        assistant_text("Hello from Gemini!"),
    ]));
    let mut client = Client::with_mock_transport(minimal_config(), transport.clone());

    client.connect().await.expect("connect must succeed");

    let stream = client.send("ping").await.expect("send must succeed");
    tokio::pin!(stream);

    // Close the sender so the stream terminates after the pre-loaded item.
    transport.close_stream().await;

    let messages: Vec<Message> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .filter_map(|r| r.ok())
        .collect();

    assert_eq!(messages.len(), 1, "expected exactly one assistant message");

    let text = messages[0]
        .assistant_text()
        .expect("first message must carry assistant text");
    assert_eq!(text, "Hello from Gemini!");
}

/// Multiple pre-loaded `assistant_text` chunks must be translated and yielded
/// in order. The translation context accumulates text, so the second message
/// carries the concatenation of both chunks.
#[tokio::test]
async fn test_mock_send_accumulates_multiple_text_chunks() {
    let transport = Arc::new(MockTransport::new(vec![
        assistant_text("foo"),
        assistant_text("bar"),
    ]));
    let mut client = Client::with_mock_transport(minimal_config(), transport.clone());

    client.connect().await.expect("connect must succeed");

    let stream = client.send("hi").await.expect("send must succeed");
    tokio::pin!(stream);
    transport.close_stream().await;

    let messages: Vec<Message> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .filter_map(|r| r.ok())
        .collect();

    assert_eq!(messages.len(), 2, "expected two streamed messages");

    // First message: "foo"
    assert_eq!(
        messages[0].assistant_text().as_deref(),
        Some("foo"),
        "first chunk text mismatch"
    );

    // Second message: accumulated "foobar"
    assert_eq!(
        messages[1].assistant_text().as_deref(),
        Some("foobar"),
        "second chunk must carry the full accumulated text"
    );
}

/// A pre-loaded `thought_text` notification must produce a `Message::Assistant`
/// carrying a `ContentBlock::Thinking` block, not a text block.
#[tokio::test]
async fn test_mock_send_yields_thinking_block() {
    use gemini_cli_sdk::ContentBlock;

    let transport = Arc::new(MockTransport::new(vec![thought_text("pondering...")]));
    let mut client = Client::with_mock_transport(minimal_config(), transport.clone());

    client.connect().await.expect("connect must succeed");

    let stream = client.send("think").await.expect("send must succeed");
    tokio::pin!(stream);
    transport.close_stream().await;

    let messages: Vec<Message> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .filter_map(|r| r.ok())
        .collect();

    assert_eq!(messages.len(), 1);

    match &messages[0] {
        Message::Assistant(m) => {
            assert_eq!(m.message.content.len(), 1);
            let block = &m.message.content[0];
            assert!(block.is_thinking(), "thought_text must produce a Thinking block");
            match block {
                ContentBlock::Thinking(t) => assert_eq!(t.thinking, "pondering..."),
                _ => unreachable!(),
            }
        }
        other => panic!("expected Message::Assistant, got: {other:?}"),
    }
}

/// A tool-call / tool-result exchange must emit the expected sequence of
/// `Message::StreamEvent` and `Message::Assistant` (ToolUse + ToolResult)
/// messages.
#[tokio::test]
async fn test_mock_tool_call_exchange_messages() {
    let transport = Arc::new(MockTransport::new(vec![
        tool_call("tc-1", "Read file", "file_read"),
        tool_result("tc-1", "file contents here"),
    ]));
    let mut client = Client::with_mock_transport(minimal_config(), transport.clone());

    client.connect().await.expect("connect must succeed");

    let stream = client.send("read").await.expect("send must succeed");
    tokio::pin!(stream);
    transport.close_stream().await;

    let messages: Vec<Message> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .filter_map(|r| r.ok())
        .collect();

    // tool_call → 1 StreamEvent
    // tool_result ("completed") → 3 messages: StreamEvent + ToolUse + ToolResult
    assert_eq!(
        messages.len(),
        4,
        "tool call + result must yield 4 messages total"
    );

    // Message 0: tool_call StreamEvent
    match &messages[0] {
        Message::StreamEvent(ev) => {
            assert_eq!(ev.event_type, "tool_call");
            assert_eq!(ev.data["title"], "Read file");
            assert_eq!(ev.data["kind"], "file_read");
        }
        other => panic!("expected StreamEvent at index 0, got: {other:?}"),
    }

    // Message 1: tool_call_update StreamEvent
    match &messages[1] {
        Message::StreamEvent(ev) => {
            assert_eq!(ev.event_type, "tool_call_update");
        }
        other => panic!("expected StreamEvent at index 1, got: {other:?}"),
    }

    // Message 2: ToolUse AssistantMessage
    match &messages[2] {
        Message::Assistant(m) => {
            use gemini_cli_sdk::ContentBlock;
            match &m.message.content[0] {
                ContentBlock::ToolUse(tu) => assert_eq!(tu.id, "tc-1"),
                other => panic!("expected ToolUse at index 2, got: {other:?}"),
            }
        }
        other => panic!("expected Assistant(ToolUse) at index 2, got: {other:?}"),
    }

    // Message 3: ToolResult AssistantMessage
    match &messages[3] {
        Message::Assistant(m) => {
            use gemini_cli_sdk::{ContentBlock, ToolResultContent};
            match &m.message.content[0] {
                ContentBlock::ToolResult(tr) => {
                    assert_eq!(tr.tool_use_id, "tc-1");
                    assert!(!tr.is_error);
                    match &tr.content[0] {
                        ToolResultContent::Text { text } => {
                            assert_eq!(text, "file contents here");
                        }
                        other => panic!("expected ToolResultContent::Text, got: {other:?}"),
                    }
                }
                other => panic!("expected ToolResult at index 3, got: {other:?}"),
            }
        }
        other => panic!("expected Assistant(ToolResult) at index 3, got: {other:?}"),
    }
}

/// A `plan` notification must produce a `Message::StreamEvent` with
/// `event_type == "plan"` and an array payload.
#[tokio::test]
async fn test_mock_plan_notification_yields_stream_event() {
    let transport = Arc::new(MockTransport::new(vec![plan(vec![
        ("Read the source file", "done"),
        ("Summarise findings", "pending"),
    ])]));
    let mut client = Client::with_mock_transport(minimal_config(), transport.clone());

    client.connect().await.expect("connect must succeed");

    let stream = client.send("plan something").await.expect("send must succeed");
    tokio::pin!(stream);
    transport.close_stream().await;

    let messages: Vec<Message> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .filter_map(|r| r.ok())
        .collect();

    assert_eq!(messages.len(), 1);
    match &messages[0] {
        Message::StreamEvent(ev) => {
            assert_eq!(ev.event_type, "plan");
            assert!(ev.data.is_array(), "plan data must be an array");
            assert_eq!(
                ev.data.as_array().unwrap().len(),
                2,
                "plan must contain 2 entries"
            );
        }
        other => panic!("expected StreamEvent(plan), got: {other:?}"),
    }
}

/// `prompt_result` is a JSON-RPC response, not a `session/update` notification.
/// The client stream only processes `session/update` notifications, so this
/// message is filtered out and the stream emits nothing.
#[tokio::test]
async fn test_mock_prompt_result_is_filtered_from_stream() {
    let transport = Arc::new(MockTransport::new(vec![prompt_result("end_turn")]));
    let mut client = Client::with_mock_transport(minimal_config(), transport.clone());

    client.connect().await.expect("connect must succeed");

    let stream = client.send("go").await.expect("send must succeed");
    tokio::pin!(stream);
    transport.close_stream().await;

    let messages: Vec<Message> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .filter_map(|r| r.ok())
        .collect();

    assert!(
        messages.is_empty(),
        "prompt_result (non-session/update) must be filtered out; got {} messages",
        messages.len()
    );
}

// ── ScenarioBuilder integration ───────────────────────────────────────────────

/// `ScenarioBuilder` must produce a `MockTransport` with the expected session
/// ID and model accessors, and the built transport must work correctly
/// with `Client::with_mock_transport`.
#[test]
fn test_scenario_builder_accessors() {
    let builder = ScenarioBuilder::new("sess-42").with_model("gemini-2.0-flash");
    assert_eq!(builder.session_id(), "sess-42");
    assert_eq!(builder.model(), "gemini-2.0-flash");
}

/// An exchange built with `ScenarioBuilder` must be consumed correctly through
/// the client stream.
#[tokio::test]
async fn test_scenario_builder_exchange_consumed_by_client() {
    let transport = Arc::new(
        ScenarioBuilder::new("sess-scenario")
            .with_model("gemini-2.5-pro")
            .exchange(vec![
                assistant_text("Part one."),
                assistant_text(" Part two."),
            ])
            .build(),
    );

    let mut client = Client::with_mock_transport(minimal_config(), transport.clone());

    client.connect().await.expect("connect must succeed");

    let stream = client.send("question").await.expect("send must succeed");
    tokio::pin!(stream);
    transport.close_stream().await;

    let messages: Vec<Message> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .filter_map(|r| r.ok())
        .collect();

    assert_eq!(messages.len(), 2, "expected two text chunks from exchange");
}

// ── MockTransport direct API tests ────────────────────────────────────────────

/// `MockTransport::push_message` delivers messages to the stream after connect.
#[tokio::test]
async fn test_mock_push_message_mid_session() {
    use gemini_cli_sdk::transport::Transport;

    let transport = Arc::new(MockTransport::new(vec![]));
    transport.connect().await.expect("transport connect must succeed");

    transport.push_message(assistant_text("dynamic message")).await;
    transport.close_stream().await;

    let stream = transport.read_messages();
    tokio::pin!(stream);

    let mut items = Vec::new();
    while let Some(item) = stream.next().await {
        items.push(item.unwrap());
    }

    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["params"]["content"]["text"], "dynamic message");
}

/// `MockTransport::push_error` delivers an error item through the stream.
#[tokio::test]
async fn test_mock_push_error_yields_err_item() {
    use gemini_cli_sdk::transport::Transport;

    let transport = Arc::new(MockTransport::new(vec![]));
    transport.connect().await.expect("transport connect must succeed");

    transport.push_error(Error::NotConnected).await;
    transport.close_stream().await;

    let stream = transport.read_messages();
    tokio::pin!(stream);

    let first = stream.next().await.expect("stream must yield at least one item");
    assert!(
        first.is_err(),
        "pushed error must surface as an Err item in the stream"
    );
}

/// `MockTransport::last_write_json` returns the last written payload as JSON.
#[tokio::test]
async fn test_mock_last_write_json() {
    use gemini_cli_sdk::transport::Transport;

    let transport = MockTransport::new(vec![]);
    transport.connect().await.unwrap();
    transport.write(r#"{"jsonrpc":"2.0","method":"ping","id":1}"#).await.unwrap();

    let last = transport.last_write_json().await.expect("must return Some after a write");
    assert_eq!(last["method"], "ping");
}

/// `MockTransport::captured_writes` returns all writes in order.
#[tokio::test]
async fn test_mock_captured_writes_ordering() {
    use gemini_cli_sdk::transport::Transport;

    let transport = MockTransport::new(vec![]);
    transport.connect().await.unwrap();

    transport.write(r#"{"id":1}"#).await.unwrap();
    transport.write(r#"{"id":2}"#).await.unwrap();
    transport.write(r#"{"id":3}"#).await.unwrap();

    let writes = transport.captured_writes().await;
    assert_eq!(writes.len(), 3);
    assert!(writes[0].contains("\"id\":1"));
    assert!(writes[1].contains("\"id\":2"));
    assert!(writes[2].contains("\"id\":3"));
}

// ── Hook tests ────────────────────────────────────────────────────────────────
//
// Hooks operate at the Client level and are exercised through the config. They
// do not require a specific transport — a fake GeminiTransport (pointed at a
// nonexistent binary) is sufficient because the hook fires before the transport
// is ever called in `send()`. However, the simplest path is a MockTransport
// after connect, which IS exercised here.

/// A `UserPromptSubmit` hook that returns `Block` must cause `send()` to
/// return `Err(Error::Config(_))` without dispatching to the transport.
#[tokio::test]
async fn test_hook_user_prompt_submit_block_prevents_send() {
    let blocking_hook = HookMatcher {
        event: HookEvent::UserPromptSubmit,
        tool_name: None,
        callback: Arc::new(|_input: HookInput, _ctx| {
            Box::pin(async {
                HookOutput {
                    decision: HookDecision::Block,
                    updated_input: None,
                    message: Some("blocked by test hook".to_string()),
                }
            })
        }),
        timeout: None,
    };

    let config = ClientConfig::builder()
        .prompt("test")
        .hooks(vec![blocking_hook])
        .build();

    let transport = Arc::new(MockTransport::new(vec![]));
    let mut client = Client::with_mock_transport(config, transport);

    client.connect().await.expect("connect must succeed");

    let result = client.send("this should be blocked").await;
    assert!(result.is_err(), "blocked hook must prevent send");
    let err = result.err().unwrap();
    assert!(
        matches!(err, Error::Config(_)),
        "blocked hook must return Error::Config, got: {err:?}"
    );
}

/// A `UserPromptSubmit` hook that returns `Continue` must not prevent `send()`.
#[tokio::test]
async fn test_hook_user_prompt_submit_continue_allows_send() {
    let continuing_hook = HookMatcher {
        event: HookEvent::UserPromptSubmit,
        tool_name: None,
        callback: Arc::new(|_input: HookInput, _ctx| {
            Box::pin(async { HookOutput::default() })
        }),
        timeout: None,
    };

    let config = ClientConfig::builder()
        .prompt("test")
        .hooks(vec![continuing_hook])
        .build();

    let transport = Arc::new(MockTransport::new(vec![]));
    let transport_clone = transport.clone();
    let mut client = Client::with_mock_transport(config, transport);

    client.connect().await.expect("connect must succeed");

    let result = client.send("this should be allowed").await;
    assert!(
        result.is_ok(),
        "Continue hook must not block send; got: {:?}",
        result.err()
    );

    // Drain the stream so the Mutex is released before close.
    transport_clone.close_stream().await;
    if let Ok(stream) = result {
        tokio::pin!(stream);
        while stream.next().await.is_some() {}
    }
}

/// A `Stop` hook fires during `close()`. Confirm that `close()` still
/// succeeds even when the hook is registered.
#[tokio::test]
async fn test_hook_stop_fires_during_close() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let fired = Arc::new(AtomicBool::new(false));
    let fired_clone = fired.clone();

    let stop_hook = HookMatcher {
        event: HookEvent::Stop,
        tool_name: None,
        callback: Arc::new(move |_input: HookInput, _ctx| {
            let flag = fired_clone.clone();
            Box::pin(async move {
                flag.store(true, Ordering::SeqCst);
                HookOutput::default()
            })
        }),
        timeout: None,
    };

    let config = ClientConfig::builder()
        .prompt("test")
        .hooks(vec![stop_hook])
        .build();

    let transport = Arc::new(MockTransport::new(vec![]));
    let mut client = Client::with_mock_transport(config, transport);

    client.connect().await.expect("connect must succeed");
    client.close().await.expect("close must succeed");

    assert!(
        fired.load(Ordering::SeqCst),
        "Stop hook must have fired during close()"
    );
}

// ── `send()` captures session/prompt notification ─────────────────────────────

/// After `send()`, the mock's write buffer must contain a `session/prompt`
/// notification. This confirms the client dispatches the prompt to the
/// transport correctly.
#[tokio::test]
async fn test_send_captures_session_prompt_notification() {
    let transport = Arc::new(MockTransport::new(vec![]));
    let transport_clone = transport.clone();
    let mut client = Client::with_mock_transport(minimal_config(), transport.clone());

    client.connect().await.expect("connect must succeed");

    let stream = client.send("hello transport").await.expect("send must succeed");
    tokio::pin!(stream);
    transport_clone.close_stream().await;

    // Drain the stream.
    while stream.next().await.is_some() {}

    let writes = transport.captured_writes().await;

    // Find the session/prompt notification among the captured writes.
    let session_prompt_write = writes.iter().find(|w| {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(w) {
            val["method"].as_str() == Some("session/prompt")
        } else {
            false
        }
    });

    assert!(
        session_prompt_write.is_some(),
        "send() must dispatch a session/prompt notification; writes: {writes:?}"
    );
}

// ── Model reflected in translated messages ────────────────────────────────────

/// The model set in `ClientConfig` must appear in the `model` field of
/// translated `AssistantMessage` payloads.
#[tokio::test]
async fn test_translated_message_carries_configured_model() {
    let transport = Arc::new(MockTransport::new(vec![assistant_text("hi")]));
    let config = config_with_model("gemini-2.0-flash");
    let mut client = Client::with_mock_transport(config, transport.clone());

    client.connect().await.expect("connect must succeed");

    let stream = client.send("test").await.expect("send must succeed");
    tokio::pin!(stream);
    transport.close_stream().await;

    let messages: Vec<Message> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .filter_map(|r| r.ok())
        .collect();

    assert_eq!(messages.len(), 1);
    match &messages[0] {
        Message::Assistant(m) => {
            assert_eq!(
                m.message.model, "gemini-2.0-flash",
                "model in translated message must match ClientConfig"
            );
        }
        other => panic!("expected Message::Assistant, got: {other:?}"),
    }
}
