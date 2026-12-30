<p align="center">
  <img src="assets/logo.png" alt="fastness logo" width="480">
</p>

# fastness

A terminal-based agentic AI built in Rust with an **ultra-minimal initial context (< 700 tokens)**, hybrid lazy tool loading, headless browser automation, MCP client support, and a responsive `ratatui` TUI.

Works with any OpenAI-compatible API — including OpenRouter, OpenAI, DeepSeek, Groq, Gemini, Ollama, and LM Studio.

## Features

- **Ultra-minimal initial context**: Only 4 core tools (`shell`, `read_file`, `write_file`, `load_tools`) are loaded at startup; all other built-in tools, MCP tools, and local skills are indexed on demand and auto-unloaded after idle turns.
- **Multi-provider & live `/models` picker**: Configure multiple providers in `~/.config/fastness/config.toml` or interactively via `/provider` and `/model` with automatic `/models` fetching and live filtering.
- **Full-screen TUI tools**: Dedicated full-screen viewers for `/diff` (Unified & Split with line numbers, syntax highlighting, and `/` search), `/artifact` (Open / Accept / Decline with `/` search), `/ps` (background processes & in-memory live logs), `/model`, `/settings`, `/resume`, and `/queue`.
- **PLAN & BUILD modes**: Press `Shift+Tab` to toggle between read-only `PLAN` mode (keeps the system prompt static to preserve prompt caching and writes plans to a temp artifacts dir) and `BUILD` mode. Accepting a plan automatically switches to `BUILD`.
- **Turn-based `/undo` rewind**: Rewinds both the chat history and every `write_file` / `edit_file` change made during that turn in reverse order.
- **Web search & CDP browser**: Built-in DuckDuckGo / SearXNG `web_search`, clean `web_fetch`, and pure-Rust headless browser automation (`browser_open`, `browser_click`, `browser_type`, `browser_eval`) via `chromiumoxide`.
- **MCP client (v1)**: Connects to `stdio` and Streamable HTTP/SSE servers defined under `[mcp_servers.<name>]` and exposes their tools lazily.
- **Skills discovery**: Automatically discovers skills from `.fastness/skills`, `.agents/skills`, `~/.config/fastness/skills`, and `~/.agents/skills`, invocable directly as `/<skill-name>`.
- **Background processes**: Start long-running commands (`shell_bg`), inspect logs (`bg_logs`), and kill processes (`bg_kill`) with an in-memory ring buffer — zero disk churn.
- **Smart permissions & safety**: Read-only inspection commands run without prompts, dangerous commands always trigger an explicit red confirmation banner (even in `--auto`), and prompts show concise action descriptions instead of raw JSON dumps.

> [!NOTE]
> `fastness` keeps disk writes minimal: session history appends one JSONL line per completed message, undo checkpoints and background process logs live entirely in RAM, and no writes occur during streaming or rendering.

## Requirements

- Rust toolchain (`cargo` / `rustc`)
- Any OpenAI-compatible API endpoint (or a local server such as Ollama / LM Studio)
- Optional: Chromium / Brave / Chrome for headless browser tools (auto-detected)
- Optional: `wl-copy`, `xclip`, or `xsel` for `/copy` (falls back to OSC52)

## Installation

Build and install globally from the repository root:

```sh
cargo install --path . --force
```

To build without the optional headless browser feature:

```sh
cargo install --path . --no-default-features --force
```

## Usage

Start the interactive TUI in the current directory:

```sh
fastness
```

### CLI Options

| Flag | Description |
| :--- | :--- |
| `--auto` | Start in autonomous mode (dangerous commands still require confirmation) |
| `--resume <ID\|latest>` | Resume a saved session (restores its working directory if available) |
| `--model <NAME>` | Override the configured model name |
| `--base-url <URL>` | Override the OpenAI-compatible API base URL |
| `--config <PATH>` | Load a custom `config.toml` file |

### Slash Commands

| Command | Description |
| :--- | :--- |
| `/help` | Show all commands and shortcuts |
| `/provider` | Open full-screen provider & `/models` manager |
| `/model [name]` | Open `/models` picker or switch model directly |
| `/profile <name>` | Switch named profile from `config.toml` |
| `/settings` | Open full-screen configuration editor (17 fields) |
| `/plan <task>` | Create a plan artifact in temp (keeps repo clean) |
| `/artifact` | Review, search, accept, or decline plan artifacts |
| `/diff` | Open full-screen git diff viewer (`Unified` / `Split`) |
| `/status` | Show `git status --short` (0 LLM tokens) |
| `/ps` | Open full-screen background process manager & live logs |
| `/undo` | Rewind last chat turn and revert its file edits |
| `/copy [code]` | Copy last AI reply or last code block to clipboard |
| `/tools` | List active and lazy tools |
| `/load <name>` | Load lazy tool(s) or skill(s) |
| `/unload <name\|all>` | Unload lazy tool(s) |
| `/skills` | List discovered local and global skills |
| `/use <skill>` | Load a skill into context |
| `/<skill-name>` | Invoke an installed skill directly |
| `/compact` | Summarize older history and unload lazy tools |
| `/auto` | Toggle `ASK` / `AUTO` approval mode |
| `/queue` | Open full-screen queue manager |
| `/find <text>` | Search and jump in chat history |
| `/resume [id]` | Open full-screen session picker (cross-directory) |
| `/new` / `/clear` | Start a fresh session |
| `/mcp` | Show connected MCP server statuses |
| `/inspector` | Toggle right Inspector sidebar |
| `/think` | Expand / collapse reasoning blocks |
| `/quit` | Exit `fastness` |

> [!TIP]
> Prefix a line with `!` to run a quick shell command without spending LLM tokens (for example, `!ls -la`), and use `@<path>` with `Tab` autocomplete to attach file context.

### Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Shift+Enter` / `Alt+Enter` | Insert newline in prompt |
| `Up` / `Down` | Move across lines in multiline input, or browse history on first/last line |
| `Enter` (while running) | Steer prompt right after the current step/tool finishes |
| `Shift+Tab` | Toggle `PLAN` / `BUILD` mode |
| `Ctrl+O` | Expand / collapse all AI process details (tool cards + thinking) |
| `Ctrl+T` | Expand / collapse live thinking blocks |
| `Ctrl+H` | Open / close full-screen `/resume` session picker |
| `Ctrl+B` | Toggle right Inspector sidebar |
| `Esc` | Cancel active turn / close active modal |

## Configuration

Configuration is stored at `~/.config/fastness/config.toml` and follows this precedence:

**CLI flags > environment variables > `config.toml` > defaults**

```toml
base_url = "https://openrouter.ai/api/v1"
api_key = ""
model = "openai/gpt-4o-mini"
active_provider = "openrouter"

max_context_tokens = 128000
compact_threshold_ratio = 0.75
max_steps_per_turn = 25
lazy_unload_turns = 4
spill_threshold_chars = 6000

# Optional generation parameters (omitted when unset)
# temperature = 0.7
# top_p = 0.95
# max_tokens = 4096
# reasoning_effort = "medium"

# Optional web / browser overrides
# searxng_url = "http://localhost:8080"
# chrome_path = "/usr/bin/brave-browser"

# Optional cost tracking (USD per 1M tokens)
input_cost_per_1m = 0.0
output_cost_per_1m = 0.0
cached_cost_per_1m = 0.0

[providers.openrouter]
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"

[providers.ollama]
base_url = "http://localhost:11434/v1"

[mcp_servers.filesystem]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
```

Supported environment variables: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `FASTNESS_MODEL`, `FASTNESS_SEARXNG_URL`, `FASTNESS_CHROME_PATH`.

> [!IMPORTANT]
> When switching between `PLAN` and `BUILD` mode, `fastness` keeps the system prompt byte-for-byte identical and injects the plan-mode reminder ephemerally at the end of the request so provider prompt caches stay intact.

## Built-in Tools

| Tier | Tools |
| :--- | :--- |
| **Core (always loaded)** | `shell`, `read_file`, `write_file`, `load_tools` |
| **Lazy (on demand)** | `edit_file`, `search_files`, `web_search`, `web_fetch`, `browser_open`, `browser_click`, `browser_type`, `browser_eval`, `shell_bg`, `bg_logs`, `bg_kill`, `ask_user` |
| **External** | Discovered MCP server tools and installed skills |

## Project Structure

```text
src/
├── main.rs         CLI entry point & startup
├── agent.rs        ReAct loop, slash commands, permissions, streaming
├── config.rs       TOML config, providers, profiles, MCP definitions
├── context.rs      Static prompt builder, token accounting, disk spill
├── guard.rs        Read-only command classifier & dangerous command guard
├── llm.rs          OpenAI-compatible SSE client, /models fetch, title gen
├── mcp.rs          MCP stdio + Streamable HTTP/SSE client
├── proc_mgr.rs     In-memory background process manager & log ring buffer
├── session.rs      Cross-directory JSONL session store
├── skills.rs       Local & global skill discovery
├── undo.rs         Turn-based rewind & file checkpoint stack
├── types.rs        Shared messages, events, commands, and snapshots
├── tools/          Core, filesystem, web, and CDP browser tools
└── ui/             ratatui TUI, markdown renderer, and theme
```

## Development

Run the test suite (includes the ultra-minimal initial context token check):

```sh
cargo test
```

## Storage Locations

| Data | Path |
| :--- | :--- |
| Config | `~/.config/fastness/config.toml` |
| Sessions | `~/.local/share/fastness/sessions/*.jsonl` |
| Artifacts / Plans | `~/.local/share/fastness/artifacts/<session_id>/` |
| Large tool output spills | `~/.local/share/fastness/spills/` |
