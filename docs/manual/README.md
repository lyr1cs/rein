# Rein Manual

Updated for Rein v1.0.0 (2026-05-31).

Rein is a local-first, self-adaptive memory system for AI agents. It provides a
single Rust binary with CLI, MCP, REST, GUI, hook, and record-only proxy
surfaces over one local SQLite memory store.

## Start Here

- New users: [Installation](02-installation.md)
- Operators: [Operations](06-operations.md)
- Contributors: [Architecture](04-architecture.md)
- Algorithm readers: [Algorithms](05-algorithms.md)
- Security reviewers: [Security](07-security.md)

## Chapters

1. [Overview](01-overview.md)
2. [Installation](02-installation.md)
3. [Mechanism](03-mechanism.md)
4. [Architecture](04-architecture.md)
5. [Algorithms](05-algorithms.md)
6. [Operations](06-operations.md)
7. [Security](07-security.md)
8. [Agent integrations](integrations.md): hooks, proxy, HTTP/SSE, GUI
9. [Feature reference](feature-reference.md): features, defaults and diagrams in one place

## References

- [CLI reference](../reference/cli.md)
- [MCP tools](../reference/mcp-tools.md)
- [REST API](../reference/rest-api.md)
- [Configuration](../reference/config.md)
- [Bibliography](../reference/bibliography.md)

## Repository Context

The manual is written for GitHub Markdown and explains stable public behavior.
The root [README](../../README.md) remains the quick project entry point. The
manual chapters provide longer explanations, while reference material under
`docs/reference/` is intended for command tables, API inventories, configuration
keys, and citations.
