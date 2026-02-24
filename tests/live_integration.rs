//! Live integration tests — require a real `gemini` CLI binary.
//!
//! These tests spawn an actual subprocess and are **not** run in CI. They are
//! gated behind the `live-tests` feature flag so they never accidentally run
//! during normal `cargo test` invocations.
//!
//! Enable with:
//!   cargo test -p gemini-cli-sdk --features live-tests -- --nocapture
//!
//! Prerequisites:
//!   - `gemini` CLI installed and on `PATH`
//!   - Valid Google credentials (API key via `GEMINI_API_KEY`, or OAuth)
//!   - Network access to Gemini API endpoints

#![cfg(feature = "live-tests")]

use gemini_cli_sdk::{
    Client, ClientConfig, Message, UserContent, find_cli, version_satisfies, MIN_CLI_VERSION,
};
use tokio_stream::StreamExt as _;

// ── Discovery ─────────────────────────────────────────────────────────────────

/// Verify that `find_cli()` can locate the installed `gemini` binary.
///
/// This test fails fast with a descriptive message when the CLI is not
/// installed, rather than letting every subsequent test time out.
#[tokio::test]
async fn live_find_cli_locates_binary() {
    let path = find_cli().expect(
        "gemini CLI binary not found on PATH. \
         Install it with: npm install -g @google/gemini-cli",
    );
    assert!(
        path.exists(),
        "find_cli returned a path that does not exist: {}",
        path.display()
    );
    println!("gemini CLI found at: {}", path.display());
}

/// Verify that the installed CLI version meets the minimum requirement for
/// JSON-RPC mode.
#[tokio::test]
async fn live_cli_version_meets_minimum() {
    use gemini_cli_sdk::check_cli_version;
    use std::time::Duration;

    let cli_path = find_cli().expect("gemini CLI not found");
    let version = check_cli_version(&cli_path, Some(Duration::from_secs(10)))
        .await
        .expect("version check failed");

    println!("CLI version: {version}");

    assert!(
        version_satisfies(&version, MIN_CLI_VERSION),
        "CLI version {version} does not meet the minimum requirement {MIN_CLI_VERSION}"
    );
}

// ── Client lifecycle ───────────────────────────────────────────────────────────

/// `Client::new` with a default config must resolve the CLI binary and
/// construct a client without error.
#[test]
fn live_client_new_succeeds_with_gemini_on_path() {
    // If gemini is not on PATH, Client::new returns Err(CliNotFound). This
    // test documents that expectation — it should only run when the CLI is
    // present.
    let config = ClientConfig::builder()
        .prompt("test")
        .build();

    let result = Client::new(config);
    assert!(
        result.is_ok(),
        "Client::new must succeed when gemini CLI is on PATH; got: {:?}",
        result.err()
    );
}

/// Connect to the Gemini CLI and verify that `connect()` returns a valid
/// `SessionInfo`.
#[tokio::test]
async fn live_connect_returns_session_info() {
    let config = ClientConfig::builder()
        .prompt("test")
        .build();

    let mut client = Client::new(config).expect("Client::new must succeed");
    let info = client
        .connect()
        .await
        .expect("connect() must succeed when CLI is available");

    assert!(
        !info.session_id.is_empty(),
        "session_id must not be empty after connect"
    );
    assert!(
        !info.model.is_empty(),
        "model must not be empty after connect; got empty string"
    );

    println!("Connected. session_id={} model={}", info.session_id, info.model);

    client.close().await.expect("close must succeed");
}

// ── One-shot query ─────────────────────────────────────────────────────────────

/// Run a minimal one-shot query and verify that at least one assistant message
/// is returned with non-empty text.
///
/// This is the simplest possible end-to-end live test — it directly exercises
/// `gemini_cli_sdk::query`.
#[tokio::test]
async fn live_query_returns_assistant_text() {
    let messages = gemini_cli_sdk::query("Reply with exactly the word: PONG")
        .await
        .expect("query must succeed");

    assert!(
        !messages.is_empty(),
        "query must return at least one message"
    );

    let text = messages
        .iter()
        .find_map(|m| m.assistant_text())
        .expect("at least one message must carry assistant text");

    assert!(
        !text.is_empty(),
        "assistant text must not be empty"
    );

    println!("Response: {text}");
}

// ── Multi-turn send ───────────────────────────────────────────────────────────

/// Perform a two-turn conversation and verify that both turns produce assistant
/// messages. This exercises the `send()` → stream → `send()` → stream pattern.
#[tokio::test]
async fn live_multi_turn_sends_produce_messages() {
    let config = ClientConfig::builder()
        .prompt("start conversation")
        .build();

    let mut client = Client::new(config).expect("Client::new must succeed");
    client.connect().await.expect("connect must succeed");

    // Turn 1
    let turn1_messages: Vec<Message> = {
        let stream = client.send("Reply with: TURN_ONE").await.expect("first send must succeed");
        tokio::pin!(stream);
        let mut acc = Vec::new();
        while let Some(item) = stream.next().await {
            if let Ok(msg) = item {
                acc.push(msg);
            }
        }
        acc
    };

    assert!(
        !turn1_messages.is_empty(),
        "first turn must produce at least one message"
    );

    let turn1_text = turn1_messages
        .iter()
        .find_map(|m| m.assistant_text())
        .expect("turn 1 must contain assistant text");
    println!("Turn 1: {turn1_text}");

    // Turn 2
    let turn2_messages: Vec<Message> = {
        let stream = client.send("Reply with: TURN_TWO").await.expect("second send must succeed");
        tokio::pin!(stream);
        let mut acc = Vec::new();
        while let Some(item) = stream.next().await {
            if let Ok(msg) = item {
                acc.push(msg);
            }
        }
        acc
    };

    assert!(
        !turn2_messages.is_empty(),
        "second turn must produce at least one message"
    );

    let turn2_text = turn2_messages
        .iter()
        .find_map(|m| m.assistant_text())
        .expect("turn 2 must contain assistant text");
    println!("Turn 2: {turn2_text}");

    client.close().await.expect("close must succeed");
}

// ── send_content with structured content ──────────────────────────────────────

/// `send_content` with multiple `UserContent` blocks must succeed and return
/// a non-empty response.
#[tokio::test]
async fn live_send_content_with_text_blocks() {
    let config = ClientConfig::builder()
        .prompt("multi-block test")
        .build();

    let mut client = Client::new(config).expect("Client::new must succeed");
    client.connect().await.expect("connect must succeed");

    let content = vec![
        UserContent::text("Instruction: "),
        UserContent::text("reply with the word ECHO"),
    ];

    let messages: Vec<Message> = {
        let stream = client.send_content(content).await.expect("send_content must succeed");
        tokio::pin!(stream);
        let mut acc = Vec::new();
        while let Some(item) = stream.next().await {
            if let Ok(msg) = item {
                acc.push(msg);
            }
        }
        acc
    };

    assert!(
        !messages.is_empty(),
        "send_content must produce at least one message"
    );

    let text = messages
        .iter()
        .find_map(|m| m.assistant_text())
        .expect("response must contain assistant text");
    println!("send_content response: {text}");

    client.close().await.expect("close must succeed");
}

// ── session_id is populated ───────────────────────────────────────────────────

/// After `connect()`, `session_id()` must return a non-empty string that
/// matches the `session_id` returned from `SessionInfo`.
#[tokio::test]
async fn live_session_id_matches_connect_result() {
    let config = ClientConfig::builder()
        .prompt("session id test")
        .build();

    let mut client = Client::new(config).expect("Client::new must succeed");
    let info = client.connect().await.expect("connect must succeed");

    let client_session_id = client
        .session_id()
        .expect("session_id must be Some after connect");

    assert_eq!(
        client_session_id, info.session_id,
        "client.session_id() must match the SessionInfo returned from connect()"
    );

    client.close().await.expect("close must succeed");
}

// ── `is_connected` lifecycle ──────────────────────────────────────────────────

/// Verify the full `is_connected` lifecycle: `false` → `connect()` → `true`
/// → `close()` → `false`.
#[tokio::test]
async fn live_is_connected_lifecycle() {
    let config = ClientConfig::builder()
        .prompt("lifecycle test")
        .build();

    let mut client = Client::new(config).expect("Client::new must succeed");

    assert!(!client.is_connected(), "must not be connected before connect()");

    client.connect().await.expect("connect must succeed");
    assert!(client.is_connected(), "must be connected after connect()");

    client.close().await.expect("close must succeed");
    assert!(!client.is_connected(), "must not be connected after close()");
}
