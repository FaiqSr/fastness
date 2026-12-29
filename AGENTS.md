# AGENTS.md

## Project Overview

`fastness` is a single-crate Rust terminal agentic AI built on `tokio`, `reqwest` (rustls), `ratatui 0.29`, `crossterm 0.28`, `syntect`, `scraper`, and optional `chromiumoxide` (`browser` default feature).

Core architectural invariant: **ultra-minimal initial context (< 700 tokens)**, enforced by unit test `tools::tests::initial_context_is_ultra_minimal`. Only 4 core tools (`shell`, `read_file`, `write_file`, `load_tools`) are loaded in the initial tool schema; all other tools, MCP tools, and discovered skills are advertised via a compact lazy index line and loaded on demand.

```text
src/
├── main.rs         CLI entry point (clap), config/session load, MCP startup
├── agent.rs        ReAct loop, slash commands, permissions, streaming select loop
├── config.rs       TOML config, multi-provider, profiles, MCP server configs
├── context.rs      Static system prompt builder, token accounting, spill-to-disk
├── guard.rs        Read-only command classifier & dangerous command guard
├── llm.rs          OpenAI-compatible SSE client, /models fetch, title gen, summarize
├── mcp.rs          MCP client (stdio + Streamable HTTP/SSE)
├── proc_mgr.rs     In-memory background process manager & 1000-line log ring buffer
├── session.rs      Cross-directory JSONL session store (~/.local/share/fastness/sessions/)
├── skills.rs       Local & global skill discovery (.fastness/skills, .agents/skills)
├── undo.rs         In-memory turn-based rewind stack & file checkpoints
├── types.rs        Shared Message, ToolCall, AgentEvent, UiCommand, snapshot structs
├── tools/
│   ├── mod.rs      ToolRegistry, lazy index, diff preview, pruning
│   ├── core.rs     shell, read_file, write_file
│   ├── fs_extra.rs edit_file, .gitignore-aware search_files, list_workspace_files
│   ├── web.rs      DuckDuckGo / SearXNG web_search, recursive HTML web_fetch
│   └── browser.rs  Lazy chromiumoxide CDP browser (feature = "browser")
└── ui/
    ├── mod.rs      ratatui TUI, O(viewport) chat & diff caches, full-screen modals
    ├── markdown.rs syntect code highlighting + Unicode box-drawing tables
    └── theme.rs    Dark color palette and style helpers
```

## Setup Commands

- Build debug binary: `cargo build`
- Build release binary: `cargo build --release`
- Build without optional CDP browser: `cargo build --no-default-features`
- Install globally to `~/.cargo/bin/fastness`: `cargo install --path . --force`
- Run directly: `cargo run -- [flags]`

## Development Workflow

- Run `fastness` in any workspace directory; press `Ctrl+O` to expand/collapse AI process details, `Ctrl+T` for thinking only, `Ctrl+H` for `/resume`, `Ctrl+B` for the Inspector sidebar, and `Shift+Tab` to toggle `PLAN` / `BUILD`.
- Config precedence: CLI flags → env vars (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `FASTNESS_MODEL`, `FASTNESS_SEARXNG_URL`, `FASTNESS_CHROME_PATH`) → `~/.config/fastness/config.toml` → defaults.
- When changing user-facing behavior or TUI layout, reinstall the global binary with `cargo install --path . --force` so the `fastness` CLI on `PATH` matches the repo.

## Testing Instructions

- Run all tests: `cargo test`
- Run a specific test module or test: `cargo test proc_mgr::` or `cargo test initial_context_is_ultra_minimal`
- Fast compile check: `cargo check`
- Tests live in `#[cfg(test)] mod tests` blocks inside their respective modules (`tools`, `guard`, `session`, `skills`, `config`, `undo`, `proc_mgr`, etc.).
- **Always** keep `tools::tests::initial_context_is_ultra_minimal` passing; never add bulky always-on text to `build_system_prompt()` or new core tools.

## Code Style & Architecture Guidelines

- Standard Rust 2021 edition formatting (`rustfmt` defaults).
- **Prompt cache preservation**: Keep the system prompt returned by `build_system_prompt()` static across `PLAN` ↔ `BUILD` toggles. Ephemeral mode reminders are appended to the outgoing message slice only (never persisted in `self.history` and never prepended to `sys_prompt`).
- **Low SSD write footprint**: Do not write per-token during streaming or on UI redraws. Keep undo checkpoints and background process logs in RAM; append session messages as single JSONL lines.
- **TUI performance**:
  - Cache pre-wrapped lines in `App::cached_lines` (chat) and `DiffViewerState::cached_lines` (`/diff`) and slice to `O(viewport_height)` before passing to `Paragraph`.
  - Reuse `syntect::easy::HighlightLines` once per file rather than per line.
  - Skip cursor-blink / spinner redraw ticks while full-screen overlays are open.
- **Streaming responsiveness**: Inside the `tokio::select!` stream loop in `src/agent.rs`, `stream_fut` borrows `&self` immutably. Handle read-only commands (`/diff`, `/status`, `/model`, `/provider`, `/tools`, `/skills`, `/mcp`, `/ps`, `TogglePlanMode`) using `&self` / spawned tasks; queue turn-mutating slash commands (`/undo`, `/compact`, `/new`, `/clear`, `/plan`, `/use`) in `App::queued_prompts` when `self.busy`.
- **Modals**: Keep secondary views (`/model`, `/provider`, `/settings`, `/diff`, `/artifact` viewer, `/resume`, `/queue`, `/ps`) full-screen (`rect = area`).

## Security & Permissions

- Dangerous commands checked by `guard::check_dangerous_command()` must always prompt for explicit confirmation, even in `--auto` mode.
- Read-only inspection commands are classified in `guard::is_safe_readonly_command()`; keep `PLAN` mode blocking mutations (`write_file` outside `Config::artifacts_dir()`, `edit_file`, `shell_bg`, and non-readonly `shell`).
- Permission dock summaries must use human-readable descriptions from `describe_tool_action()` rather than dumping raw JSON payloads.

## Common Gotchas

- `ratatui 0.29`'s `Paragraph::line_count` is private — always compute wrapped line counts from cached `Vec<Line<'static>>`.
- `scraper 0.20` does not re-export `ego_tree` publicly — `src/tools/web.rs` uses recursive traversal instead.
- `generate_title()` in `src/llm.rs` uses `max_tokens: 256` and strips `<think>...</think>` blocks so reasoning models do not return empty titles.
- Some terminals send `Ctrl+H` as `Backspace`; `fastness` enables `PushKeyboardEnhancementFlags(DISAMBIGUATE_ESCAPE_CODES)` for modern terminals (Ghostty, Kitty, WezTerm, Alacritty).
- `find_git_repo()` checks `cwd` ancestors first, then direct 1-level child directories (useful for workspace wrapper folders containing a single git repo).

## Commit & Verification Guidelines

- Before committing, run `cargo test` and ensure the build is clean.
- Use Conventional Commits (e.g., `feat: ...`, `fix: ...`, `refactor: ...`).
