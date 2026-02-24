//! Simple single-prompt query using the top-level `query` free function.
//!
//! This is the minimal path to get a response from Gemini: one call, one result.
//! The `query` function creates a temporary `Client`, connects, sends the prompt,
//! collects all messages into a `Vec`, and closes the session automatically.
//!
//! Usage: cargo run -p gemini-cli-sdk --example simple_query

#[allow(unused_imports)]
use gemini_cli_sdk::{query, ClientConfig, Message};

#[tokio::main]
async fn main() -> gemini_cli_sdk::Result<()> {
    // `query` accepts a plain &str prompt. It uses default config internally.
    // For model selection or other options, use `Client` directly (see multi_turn.rs).
    let messages = query("Explain the Rust ownership model in 3 sentences").await?;

    for msg in &messages {
        match msg {
            Message::Assistant(_) => {
                if let Some(text) = msg.assistant_text() {
                    println!("{text}");
                }
            }
            Message::Result(r) => {
                println!(
                    "\n[Done] turns={} input_tokens={} output_tokens={}",
                    r.num_turns, r.usage.input_tokens, r.usage.output_tokens
                );
            }
            Message::System(s) => {
                eprintln!("[Session] id={} model={}", s.session_id, s.model);
            }
            _ => {}
        }
    }

    Ok(())
}
