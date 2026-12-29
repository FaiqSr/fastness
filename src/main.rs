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
use crate::config::{Config, McpServerConfig};
use crate::mcp::McpManager;
use crate::session::SessionStore;
use crate::ui::App;
use anyhow::Result;
use clap::{Parser, Subcommand};
use std::collections::BTreeMap;
use std::path::PathBuf;
use tokio::sync::mpsc;

#[derive(Subcommand, Debug)]
enum Commands {
    /// Manage MCP servers in config.toml
    Mcp {
        #[command(subcommand)]
        action: Option<McpAction>,
    },
}

#[derive(Subcommand, Debug)]
enum McpAction {
    /// List configured MCP servers (default)
    List,
    /// Add a stdio or remote HTTP/SSE MCP server
    Add {
        /// Server name
        name: String,
        /// Remote Streamable HTTP/SSE URL
        #[arg(long)]
        url: Option<String>,
        /// Environment variables (KEY=VAL) for stdio servers
        #[arg(long = "env")]
        envs: Vec<String>,
        /// HTTP headers (KEY=VAL) for remote servers
        #[arg(long = "header")]
        headers: Vec<String>,
        /// Stdio command and args (after `--`)
        #[arg(last = true)]
        command: Vec<String>,
    },
    /// Remove a configured MCP server
    #[command(alias = "rm")]
    Remove {
        /// Server name to remove
        name: String,
    },
}

#[derive(Parser, Debug)]
#[command(
    name = "fastness",
    version,
    about = "Ultra-minimal initial context terminal agentic AI (lazy tools, web search, CDP browser, MCP, ratatui TUI)"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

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
    let mut cfg = Config::load(
        cli.config.as_deref(),
        cli.model.as_deref(),
        cli.base_url.as_deref(),
    )?;

    if let Some(Commands::Mcp { action }) = cli.command {
        let cfg_path = cli
            .config
            .clone()
            .unwrap_or_else(Config::default_config_path);
        match action.unwrap_or(McpAction::List) {
            McpAction::List => {
                if cfg.mcp_servers.is_empty() {
                    println!("No MCP servers configured in {}.", cfg_path.display());
                    println!("Add one with:");
                    println!("  fastness mcp add fs -- npx -y @modelcontextprotocol/server-filesystem .");
                    println!("  fastness mcp add remote --url https://example.com/mcp");
                } else {
                    for (name, srv) in &cfg.mcp_servers {
                        if let Some(url) = &srv.url {
                            println!("  {name:<16} http   {url}");
                        } else if let Some(cmd) = &srv.command {
                            let args = srv.args.join(" ");
                            println!("  {name:<16} stdio  {cmd} {args}");
                        }
                    }
                }
            }
            McpAction::Add {
                name,
                url,
                envs,
                headers,
                command,
            } => {
                let parse_kv = |items: Vec<String>| -> BTreeMap<String, String> {
                    items
                        .into_iter()
                        .filter_map(|s| {
                            let (k, v) = s.split_once('=')?;
                            Some((k.trim().to_string(), v.trim().to_string()))
                        })
                        .collect()
                };
                let srv = if let Some(u) = url {
                    McpServerConfig {
                        command: None,
                        args: Vec::new(),
                        env: BTreeMap::new(),
                        url: Some(u),
                        headers: parse_kv(headers),
                    }
                } else if let Some((cmd, rest)) = command.split_first() {
                    McpServerConfig {
                        command: Some(cmd.clone()),
                        args: rest.to_vec(),
                        env: parse_kv(envs),
                        url: None,
                        headers: BTreeMap::new(),
                    }
                } else {
                    anyhow::bail!(
                        "Provide either --url <URL> or a stdio command after `--`, e.g.\n  fastness mcp add fs -- npx -y @modelcontextprotocol/server-filesystem ."
                    );
                };
                cfg.mcp_servers.insert(name.clone(), srv);
                cfg.save_to(&cfg_path)?;
                println!("Added MCP server '{name}' to {}.", cfg_path.display());
            }
            McpAction::Remove { name } => {
                if cfg.mcp_servers.remove(&name).is_some() {
                    cfg.save_to(&cfg_path)?;
                    println!("Removed MCP server '{name}' from {}.", cfg_path.display());
                } else {
                    println!("MCP server '{name}' not found.");
                }
            }
        }
        return Ok(());
    }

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
