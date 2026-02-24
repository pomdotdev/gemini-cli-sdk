//! Hook system — intercept and react to session lifecycle events.
//!
//! Hooks fire at defined points during a session:
//! - `PreToolUse`         — before a tool executes; can modify input or block the call
//! - `PostToolUse`        — after a tool succeeds; observation only
//! - `PostToolUseFailure` — after a tool fails; observation only
//! - `UserPromptSubmit`   — before a user prompt is sent to the model
//! - `Stop`               — when the session ends (turn complete or process exits)
//!
//! This example registers three hooks: one that logs every completed tool use,
//! one that blocks tools whose names start with "Execute", and one that logs
//! the session shutdown event.
//!
//! Usage: cargo run -p gemini-cli-sdk --example with_hooks

use std::pin::Pin;
use std::sync::Arc;

use gemini_cli_sdk::{
    ClientConfig, HookContext, HookDecision, HookEvent, HookInput, HookMatcher, HookOutput,
    Message,
};

#[tokio::main]
async fn main() -> gemini_cli_sdk::Result<()> {
    // ── Hook 1: Log every successful tool completion ─────────────────────────
    //
    // `HookCallback` is:
    //   Arc<dyn Fn(HookInput, HookContext) -> Pin<Box<dyn Future<Output = HookOutput> + Send>> + Send + Sync>
    //
    // The closure must return `Pin<Box<dyn Future<...>>>` — not a concrete async
    // block. Cast with `as Pin<Box<dyn Future<Output = HookOutput> + Send>>` to
    // coerce the concrete async block type to the trait object.
    let post_tool_hook = HookMatcher {
        event: HookEvent::PostToolUse,
        tool_name: None, // `None` matches all tool names
        callback: Arc::new(|input: HookInput, _ctx: HookContext| -> Pin<Box<dyn std::future::Future<Output = HookOutput> + Send>> {
            Box::pin(async move {
                if let Some(name) = &input.tool_name {
                    println!("[Hook:PostToolUse] completed: {name}");
                }
                if let Some(output) = &input.tool_output {
                    // Truncate large outputs for display purposes.
                    let preview = output.to_string();
                    let truncated = if preview.len() > 120 {
                        format!("{}…", &preview[..120])
                    } else {
                        preview
                    };
                    println!("[Hook:PostToolUse] output preview: {truncated}");
                }
                HookOutput::default() // Continue — do not interfere
            })
        }),
        timeout: None,
    };

    // ── Hook 2: Block tools whose names start with "Execute" ─────────────────
    //
    // Returning `HookDecision::Block` prevents the tool from running. The
    // optional `message` field is forwarded to the model as denial context.
    let pre_execute_hook = HookMatcher {
        event: HookEvent::PreToolUse,
        tool_name: Some("Execute*".to_string()), // glob: matches any name starting with "Execute"
        callback: Arc::new(|input: HookInput, _ctx: HookContext| -> Pin<Box<dyn std::future::Future<Output = HookOutput> + Send>> {
            Box::pin(async move {
                println!(
                    "[Hook:PreToolUse] blocking Execute* tool: {:?}",
                    input.tool_name
                );
                HookOutput {
                    decision: HookDecision::Block,
                    updated_input: None,
                    message: Some("Execute-category tools are disabled by policy".to_string()),
                }
            })
        }),
        timeout: None,
    };

    // ── Hook 3: Log when the session stops ───────────────────────────────────
    let stop_hook = HookMatcher {
        event: HookEvent::Stop,
        tool_name: None,
        callback: Arc::new(|_input: HookInput, ctx: HookContext| -> Pin<Box<dyn std::future::Future<Output = HookOutput> + Send>> {
            Box::pin(async move {
                println!(
                    "[Hook:Stop] session ended. session_id={} cwd={}",
                    ctx.session_id, ctx.cwd
                );
                HookOutput::default()
            })
        }),
        timeout: None,
    };

    // Hooks are registered on `ClientConfig` and apply to every session turn.
    // They execute in registration order; the first non-Skip decision wins.
    let config = ClientConfig::builder()
        .prompt("Create a simple Python hello-world script")
        .model("gemini-2.5-flash")
        .hooks(vec![pre_execute_hook, post_tool_hook, stop_hook])
        .build();

    // Use the `query` free function for a one-shot request with hooks applied.
    // `query` takes a plain &str prompt — the config is separate from the prompt
    // passed to the free function; hooks from config are not applied this way.
    // For hooks to fire, use `Client` directly with `client.send()`.
    //
    // Since hooks are carried on `ClientConfig` and `query` constructs its own
    // internal config, we demonstrate here with a direct `Client` approach:
    let messages = {
        use gemini_cli_sdk::Client;
        use tokio_stream::StreamExt as _;

        let mut client = Client::new(config)?;
        client.connect().await?;

        let mut all_messages = Vec::new();
        {
            let stream = client
                .send("Create a simple Python hello-world script")
                .await?;
            tokio::pin!(stream);
            while let Some(item) = stream.next().await {
                all_messages.push(item?);
            }
        }
        client.close().await?;
        all_messages
    };

    println!("\n--- Assistant response ---");
    for msg in &messages {
        match msg {
            Message::Assistant(_) => {
                if let Some(text) = msg.assistant_text() {
                    println!("{text}");
                }
            }
            Message::Result(r) => {
                println!(
                    "\n[Done] turns={} tokens: in={} out={}",
                    r.num_turns, r.usage.input_tokens, r.usage.output_tokens
                );
            }
            _ => {}
        }
    }

    Ok(())
}
