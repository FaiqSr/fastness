mod agent;
mod config;
mod context;
mod guard;
mod llm;
mod mcp;
mod proc_mgr;
mod session;
mod skills;
mod tools;
mod types;
mod ui;
mod undo;

use crate::agent::AgentRuntime;
use crate::config::Config;
use crate::mcp::McpManager;
use crate::session::SessionStore;
use crate::ui::App;
use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use tokio::sync::mpsc;

#[derive(Parser, Debug)]
#[command(
    name = "fastness",
    version,
    about = "Ultra-minimal initial context terminal agentic AI (lazy tools, web search, CDP browser, MCP, ratatui TUI)"
)]
struct Cli {
    /// Start in autonomous mode (dangerous commands still require explicit confirmation)
    #[arg(long)]
    auto: bool,

    /// Resume a previous session by ID or `latest`
    #[arg(long)]
    resume: Option<String>,

    /// Override LLM model name
    #[arg(long)]
    model: Option<String>,

    /// Override OpenAI-compatible API base URL
    #[arg(long)]
    base_url: Option<String>,

    /// Path to custom config.toml
    #[arg(long)]
    config: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut cwd = std::env::current_dir()?;
    let cfg = Config::load(
        cli.config.as_deref(),
        cli.model.as_deref(),
        cli.base_url.as_deref(),
    )?;

    let (session, history) = match cli.resume.as_deref() {
        Some(id) => {
            let (s, h) = SessionStore::open_existing(id)?;
            if let Some(ref saved_cwd) = s.cwd {
                if saved_cwd.is_dir() {
                    cwd = saved_cwd.clone();
                }
            }
            (s, h)
        }
        None => (SessionStore::new_session_in(Some(cwd.clone()))?, Vec::new()),
    };

    // Connect configured MCP servers (stdio + HTTP/SSE) with per-server timeouts
    let mcp = McpManager::connect_all(&cfg.mcp_servers).await;

    let (evt_tx, evt_rx) = mpsc::unbounded_channel();
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();

    let session_id = session.id.clone();
    let runtime = AgentRuntime::new(
        cfg.clone(),
        cwd.clone(),
        mcp,
        session,
        history.clone(),
        cli.auto,
        evt_tx,
        cmd_rx,
    );

    let agent_handle = tokio::spawn(async move {
        runtime.run().await;
    });

    let mut app = App::new(cwd, &cfg, session_id, history, cli.auto, cmd_tx, evt_rx);
    let ui_res = app.run().await;
    drop(app);
    let _ = agent_handle.await;

    ui_res
}
