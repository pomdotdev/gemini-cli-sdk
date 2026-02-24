//! Multi-turn conversation using the stateful `Client` API.
//!
//! `Client` manages a single Gemini CLI subprocess. Multiple calls to
//! `client.send()` within the same session share conversation context —
//! the model remembers prior turns automatically. Use `close()` to
//! terminate the subprocess cleanly when the conversation ends.
//!
//! Usage: cargo run -p gemini-cli-sdk --example multi_turn

use gemini_cli_sdk::{Client, ClientConfig, Message};
use tokio_stream::StreamExt as _;

#[tokio::main]
async fn main() -> gemini_cli_sdk::Result<()> {
    let config = ClientConfig::builder()
        .prompt("You are a concise Rust programming assistant")
        .model("gemini-2.5-pro")
        .build();

    let mut client = Client::new(config)?;
    let session = client.connect().await?;

    println!(
        "[Connected] session={} model={}",
        session.session_id, session.model
    );
    if !session.tools.is_empty() {
        println!("[Tools] available: {}", session.tools.join(", "));
    }

    // ── Turn 1 ──────────────────────────────────────────────────────────────

    println!("\n--- Turn 1: What is a HashMap? ---");
    {
        let stream = client.send("What is a HashMap in Rust?").await?;
        tokio::pin!(stream);
        while let Some(item) = stream.next().await {
            let msg = item?;
            if let Some(text) = msg.assistant_text() {
                print!("{text}");
            }
            if let Message::Result(r) = &msg {
                println!(
                    "\n[Turn 1] tokens: in={} out={}",
                    r.usage.input_tokens, r.usage.output_tokens
                );
            }
        }
    }

    // ── Turn 2 (same session — model has context from Turn 1) ────────────────

    println!("\n--- Turn 2: Compare to BTreeMap ---");
    {
        let stream = client.send("How does it compare to BTreeMap?").await?;
        tokio::pin!(stream);
        while let Some(item) = stream.next().await {
            let msg = item?;
            if let Some(text) = msg.assistant_text() {
                print!("{text}");
            }
            if let Message::Result(r) = &msg {
                println!(
                    "\n[Turn 2] tokens: in={} out={}",
                    r.usage.input_tokens, r.usage.output_tokens
                );
            }
        }
    }

    // ── Turn 3 — access session_id mid-conversation ──────────────────────────

    println!("\n--- Turn 3: Quick follow-up ---");
    {
        let session_id = client.session_id().unwrap_or("unknown").to_string();
        eprintln!("[Debug] still on session={session_id}");

        let stream = client.send("Give me one concrete use case for each.").await?;
        tokio::pin!(stream);
        while let Some(item) = stream.next().await {
            if let Some(text) = item?.assistant_text() {
                print!("{text}");
            }
        }
    }

    println!();
    client.close().await?;
    println!("[Closed]");

    Ok(())
}
