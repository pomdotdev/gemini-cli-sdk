//! Custom permission handling — approve or deny tool usage programmatically.
//!
//! The `can_use_tool` callback on `ClientConfig` intercepts every tool-use
//! request before it executes. The callback receives the tool name, its raw
//! JSON input, and a `PermissionContext` with metadata, then returns a
//! `PermissionDecision` that either grants or denies access.
//!
//! This example allows all read-style operations and denies shell execution.
//!
//! Usage: cargo run -p gemini-cli-sdk --example with_permissions

#[allow(unused_imports)]
use serde_json::Value;
use std::sync::Arc;

use gemini_cli_sdk::{
    CanUseToolCallback, Client, ClientConfig, Message, PermissionContext, PermissionDecision,
};
use tokio_stream::StreamExt as _;

#[tokio::main]
async fn main() -> gemini_cli_sdk::Result<()> {
    // The callback signature is:
    //   Fn(&str, &Value, PermissionContext) -> Pin<Box<dyn Future<Output = PermissionDecision> + Send>>
    //
    // All closures must be `'static + Send + Sync` because the callback is
    // shared across the async runtime. Use `Arc` to share state if needed.
    let permission_callback: CanUseToolCallback = Arc::new(
        |tool_name: &str, _input: &Value, ctx: PermissionContext| {
            let tool_name = tool_name.to_string();
            let tool_kind = ctx.tool_kind.clone();

            Box::pin(async move {
                println!("[Permission] tool=\"{tool_name}\"");
                if let Some(kind) = &tool_kind {
                    println!("  kind={kind}");
                }
                println!("  options_available={}", ctx.permission_options.len());

                // Allow read-style operations; block shell/exec.
                let kind_str = tool_kind.as_deref().unwrap_or("");
                if kind_str.to_lowercase().contains("read")
                    || tool_name.to_lowercase().contains("read")
                    || tool_name.to_lowercase().contains("list")
                {
                    println!("  -> Allowed (read-only operation)");
                    PermissionDecision::allow()
                } else if kind_str.to_lowercase().contains("exec")
                    || kind_str.to_lowercase().contains("shell")
                    || tool_name.to_lowercase().contains("shell")
                    || tool_name.to_lowercase().contains("execute")
                {
                    println!("  -> Denied (shell execution blocked by policy)");
                    PermissionDecision::deny("Shell execution is not permitted in this environment")
                } else {
                    // Default: allow with a note
                    println!("  -> Allowed (default policy)");
                    PermissionDecision::allow()
                }
            })
        },
    );

    let config = ClientConfig::builder()
        .prompt("List the files in the current directory and read the first one you find")
        .model("gemini-2.5-flash")
        .can_use_tool(permission_callback)
        .build();

    let mut client = Client::new(config)?;
    client.connect().await?;

    println!("[Connected] — permission callback registered\n");

    // The stream borrows `client` for its lifetime. Wrap consumption in a block
    // so the borrow ends before calling `client.close()` (which requires `&mut`).
    {
        let stream = client
            .send("List the files in the current directory and read the first one you find")
            .await?;
        tokio::pin!(stream);

        while let Some(item) = stream.next().await {
            let msg = item?;
            match &msg {
                Message::Assistant(_) => {
                    if let Some(text) = msg.assistant_text() {
                        print!("{text}");
                    }
                }
                Message::Result(r) => {
                    println!(
                        "\n[Done] is_error={} turns={} tokens: in={} out={}",
                        r.is_error, r.num_turns, r.usage.input_tokens, r.usage.output_tokens
                    );
                }
                _ => {}
            }
        }
    }

    println!();
    client.close().await?;

    Ok(())
}
