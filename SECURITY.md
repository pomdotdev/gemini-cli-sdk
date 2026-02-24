# Security Policy

## Scope

`gemini-cli-sdk` is a local SDK that wraps the Google Gemini CLI process via
JSON-RPC 2.0. It does not make network connections itself - all network access
is managed by the underlying CLI binary.

The SDK handles:
- Process spawning and lifecycle management
- JSON-RPC message framing and translation
- Permission and hook callback dispatch
- Sandbox flag propagation (delegated to the CLI)

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | Yes       |

## Reporting a Vulnerability

If you discover a security vulnerability, please report it responsibly:

1. **Preferred**: Open a [GitHub Security Advisory](https://github.com/anoviumlabs/gemini-cli-sdk/security/advisories/new)
2. **Alternative**: Email the maintainers directly (see repository contacts)

Please do **not** open a public issue for security vulnerabilities.

### What to include

- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

### Response timeline

- **Acknowledgment**: Within 48 hours
- **Initial assessment**: Within 1 week
- **Fix and disclosure**: Coordinated with reporter

## Security Considerations

- The SDK spawns child processes - ensure `cli_path` is trusted if set explicitly
- `PermissionMode::BypassPermissions` auto-approves all tool actions - use with care
- `sandbox=true` relies on the Gemini CLI sandbox implementation
- Environment variables passed via `ClientConfig::env` are forwarded to the child process
