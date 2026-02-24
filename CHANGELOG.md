# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-02-22

### Added

- `query()` / `query_with_content()` helpers for one-shot interactions
- `query_stream()` / `query_stream_with_content()` for streamed responses
- `Client` for stateful multi-turn sessions with `send()` / `send_content()`
- `ClientConfig` with typed-builder pattern, hooks, permissions, MCP, and auth
- `GeminiTransport` JSON-RPC 2.0 transport (`gemini --experimental-acp`)
- Permission callbacks (`CanUseToolCallback`) with allow/deny decisions
- Lifecycle hooks (`HookMatcher`) for tool and session events
- MCP server configuration support (`McpServers`, `McpServerConfig`)
- Message callbacks (`MessageCallback`, `sync_callback`, `tracing_callback`)
- `MockTransport` and `ScenarioBuilder` under the `testing` feature flag
- CLI discovery + version check (`find_cli`, `check_cli_version`)
- Cross-platform support: macOS, Linux, Windows

[Unreleased]: https://github.com/anoviumlabs/gemini-cli-sdk/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/anoviumlabs/gemini-cli-sdk/releases/tag/v0.1.0
