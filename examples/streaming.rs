//! Streaming response — consume messages via `query_stream` as they arrive.
//!
//! `query_stream` returns an `impl futures_core::Stream<Item = Result<Message>>`.
//! Each `Message` is yielded as soon as it is translated from a wire notification,
//! allowing the caller to display text, track tool calls, and react to result
//! metadata without waiting for the full response to buffer.
//!
//! Usage: cargo run -p gemini-cli-sdk --example streaming

use gemini_cli_sdk::{query_stream, Message};
use tokio_stream::StreamExt as _;

#[tokio::main]
async fn main() -> gemini_cli_sdk::Result<()> {
    // `query_stream` takes a plain &str. It resolves the entire response into
    // a Vec internally and then yields items — the stream variant is provided
    // for API symmetry and backpressure-friendly consumption patterns.
    let stream = query_stream("Write a haiku about Rust programming").await;
    tokio::pin!(stream);

    let mut total_input = 0u32;
    let mut total_output = 0u32;

    while let Some(item) = stream.next().await {
        let msg = item?;
        match &msg {
            Message::System(s) => {
                eprintln!("[Session] id={} model={}", s.session_id, s.model);
            }
            Message::Assistant(_) => {
                // `assistant_text()` concatenates all Text blocks in the message.
                if let Some(text) = msg.assistant_text() {
                    print!("{text}");
                }
            }
            Message::Result(r) => {
                total_input = r.usage.input_tokens;
                total_output = r.usage.output_tokens;
                if r.is_error {
                    eprintln!("\n[Error] stop_reason={}", r.stop_reason);
                }
            }
            Message::StreamEvent(ev) => {
                // Stream events carry structured data about tool calls, plan
                // updates, and usage deltas. Log them at trace level here.
                eprintln!("[Event] type={}", ev.event_type);
            }
            Message::User(_) => {}
        }
    }

    println!("\n\n[Tokens] input={total_input} output={total_output}");

    Ok(())
}
