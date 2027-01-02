use crate::config::{Config, McpServerConfig, ModeConfig, ProviderConfig};
use crate::context::{
    build_system_prompt, compute_token_breakdown, detect_project_rules_pointer, short_preview,
    spill_or_truncate,
};
use crate::guard::{check_dangerous_command, is_safe_readonly_command};
use crate::llm::LlmClient;
use crate::mcp::McpManager;
use crate::proc_mgr::ProcessManager;
use crate::session::SessionStore;
use crate::skills::{discover_skills, summarize_skills, SkillEntry};
use crate::tools::browser::{dispatch as browser_dispatch, SharedBrowser};
use crate::tools::core::{read_file, run_shell, write_file};
use crate::tools::dev::{git_info, http_request, list_dir, memory_note, multi_edit, outline_file, run_checks};
use crate::tools::fs_extra::{edit_file, search_files};
use crate::tools::web::{web_fetch, web_search};
use crate::tools::ToolRegistry;
use crate::types::{
    AgentEvent, ApprovalDecision, ApprovalRequest, AskUserRequest, BgProcessSnapshot,
    DiffFileEntry, Message, ProviderSummary, Role, TodoItem, ToolCardStatus, UiCommand, UsageStats,
};
use crate::undo::UndoStack;
use anyhow::Result;
use serde_json::Value;
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;

pub struct AgentRuntime {
    pub cfg: Config,
    pub cwd: PathBuf,
    pub llm: LlmClient,
    pub mcp: McpManager,
    pub registry: ToolRegistry,
    pub skills: Vec<SkillEntry>,
    pub rules_pointer: Option<String>,
    pub session: SessionStore,
    pub history: Vec<Message>,
    pub undo: UndoStack,
    pub usage: UsageStats,
    pub turn_number: usize,
    pub auto_mode: bool,
    pub plan_mode: bool,
    pub active_mode: Option<String>,
    pub session_allowed: HashSet<String>,
    pub pending_steer: VecDeque<String>,
    pub last_prompt_tokens: Option<usize>,
    pub browser: Arc<SharedBrowser>,
    pub procs: ProcessManager,
    pub todos: Vec<TodoItem>,
    pub tx: mpsc::UnboundedSender<AgentEvent>,
    pub rx: mpsc::UnboundedReceiver<UiCommand>,
}

fn parse_git_diff_files(raw: &str) -> Vec<DiffFileEntry> {
    let mut files: Vec<DiffFileEntry> = Vec::new();
    let mut cur_path = String::new();
    let mut cur_lines: Vec<&str> = Vec::new();
    let mut added = 0usize;
    let mut removed = 0usize;

    let flush = |files: &mut Vec<DiffFileEntry>,
                 cur_path: &mut String,
                 cur_lines: &mut Vec<&str>,
                 added: &mut usize,
                 removed: &mut usize| {
        if !cur_path.is_empty() {
            files.push(DiffFileEntry {
                path: std::mem::take(cur_path),
                added: *added,
                removed: *removed,
                diff_text: cur_lines.join("\n"),
            });
            cur_lines.clear();
            *added = 0;
            *removed = 0;
        }
    };

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            flush(&mut files, &mut cur_path, &mut cur_lines, &mut added, &mut removed);
            // Parse "a/path b/path" -> take "b/" path
            cur_path = rest
                .split(" b/")
                .nth(1)
                .map(|s| s.to_string())
                .unwrap_or_else(|| rest.to_string());
            cur_lines.push(line);
        } else if !cur_path.is_empty() {
            if line.starts_with('+') && !line.starts_with("+++") {
                added += 1;
            } else if line.starts_with('-') && !line.starts_with("---") {
                removed += 1;
            }
            cur_lines.push(line);
        }
    }
    flush(&mut files, &mut cur_path, &mut cur_lines, &mut added, &mut removed);
    files
}

fn describe_tool_action(name: &str, args: &Value, cwd: &std::path::Path) -> String {
    match name {
        "write_file" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("file");
            let lines = args
                .get("content")
                .and_then(|v| v.as_str())
                .map(|c| c.lines().count())
                .unwrap_or(0);
            let full = crate::tools::resolve_path(cwd, path);
            if full.exists() {
                format!("Menimpa file {path} ({lines} baris)")
            } else {
                format!("Membuat file baru {path} ({lines} baris)")
            }
        }
        "edit_file" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("file");
            format!("Mengedit isi file {path}")
        }
        "shell" => {
            let cmd = args
                .get("command")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let lower = cmd.to_lowercase();
            if lower.contains("rm -rf") || lower.starts_with("rm ") || lower.contains(" rm ") {
                "Menghapus file atau folder".to_string()
            } else if lower.contains("npm install")
                || lower.contains("npm i ")
                || lower.contains("pnpm add")
                || lower.contains("pnpm install")
                || lower.contains("yarn add")
                || lower.contains("cargo add")
            {
                "Menginstall package / dependency".to_string()
            } else if lower.contains("build") {
                "Menjalankan build proyek".to_string()
            } else if lower.contains("test") || lower.contains("pytest") {
                "Menjalankan test".to_string()
            } else if lower.contains("git commit") {
                "Membuat git commit".to_string()
            } else if lower.contains("git push") {
                "Push perubahan ke remote git".to_string()
            } else if lower.contains("git pull") || lower.contains("git fetch") {
                "Mengambil update dari remote git".to_string()
            } else if lower.contains("git checkout") || lower.contains("git switch") {
                "Pindah branch / mengembalikan file git".to_string()
            } else if lower.starts_with("mkdir") || lower.contains(" mkdir ") {
                "Membuat folder baru".to_string()
            } else if lower.starts_with("mv ") || lower.contains(" mv ") {
                "Memindahkan atau mengganti nama file".to_string()
            } else if lower.starts_with("cp ") || lower.contains(" cp ") {
                "Menyalin file atau folder".to_string()
            } else if lower.contains("curl ") || lower.contains("wget ") {
                "Mengirim request / mengunduh dari jaringan".to_string()
            } else {
                let first = cmd.split_whitespace().next().unwrap_or("command");
                format!("Menjalankan perintah shell ({first})")
            }
        }
        "web_search" => {
            let q = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let short: String = q.chars().take(40).collect();
            format!("Mencari di web: \"{short}\"")
        }
        "web_fetch" => {
            let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("URL");
            let short: String = url.chars().take(48).collect();
            format!("Mengambil isi halaman: {short}")
        }
        "browser_open" => "Membuka halaman di browser headless".to_string(),
        "browser_click" => "Mengklik elemen di halaman browser".to_string(),
        "browser_type" => "Mengetik teks di halaman browser".to_string(),
        "browser_eval" => "Menjalankan JavaScript di browser".to_string(),
        "shell_bg" => {
            let cmd = args.get("command").and_then(|v| v.as_str()).unwrap_or("command");
            let first = cmd.split_whitespace().next().unwrap_or("command");
            format!("Menjalankan proses background ({first})")
        }
        _ => format!("Menjalankan tool {name}"),
    }
}

fn image_mime_for_path(path: &std::path::Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        _ => None,
    }
}

fn resolve_path_with_tilde(cwd: &std::path::Path, raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    crate::tools::resolve_path(cwd, raw)
}

fn load_image_data_url(path: &std::path::Path, mime: &str) -> Result<(String, usize)> {
    const MAX_IMAGE_BYTES: u64 = 10 * 1024 * 1024;
    let meta = std::fs::metadata(path)?;
    if meta.len() > MAX_IMAGE_BYTES {
        anyhow::bail!("image exceeds 10 MB limit ({} bytes)", meta.len());
    }
    let bytes = std::fs::read(path)?;
    let b64 = base64_encode_bytes(&bytes);
    Ok((format!("data:{mime};base64,{b64}"), bytes.len()))
}

fn base64_encode_bytes(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = chunk.get(1).copied().unwrap_or(0) as usize;
        let b2 = chunk.get(2).copied().unwrap_or(0) as usize;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[(n >> 18) & 63] as char);
        out.push(TABLE[(n >> 12) & 63] as char);
        out.push(if chunk.len() > 1 { TABLE[(n >> 6) & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[n & 63] as char } else { '=' });
    }
    out
}

pub(crate) fn find_git_repo(cwd: &std::path::Path) -> Option<PathBuf> {
    if cwd.ancestors().any(|p| p.join(".git").exists()) {
        return Some(cwd.to_path_buf());
    }
    if let Ok(entries) = std::fs::read_dir(cwd) {
        let mut candidates: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir() && p.join(".git").exists())
            .collect();
        candidates.sort();
        if let Some(first) = candidates.into_iter().next() {
            return Some(first);
        }
    }
    None
}

impl AgentRuntime {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: Config,
        cwd: PathBuf,
        mcp: McpManager,
        session: SessionStore,
        history: Vec<Message>,
        auto_mode: bool,
        tx: mpsc::UnboundedSender<AgentEvent>,
        rx: mpsc::UnboundedReceiver<UiCommand>,
    ) -> Self {
        let registry = ToolRegistry::new(&mcp.tools);
        let skills = discover_skills(&cwd);
        let rules_pointer = detect_project_rules_pointer(&cwd);
        let browser = Arc::new(SharedBrowser::new(cfg.chrome_path.clone()));
        Self {
            cfg,
            cwd,
            llm: LlmClient::new(),
            mcp,
            registry,
            skills,
            rules_pointer,
            session,
            history,
            undo: UndoStack::new(50),
            usage: UsageStats::default(),
            turn_number: 0,
            auto_mode,
            plan_mode: false,
            active_mode: None,
            session_allowed: HashSet::new(),
            pending_steer: VecDeque::new(),
            last_prompt_tokens: None,
            browser,
            procs: ProcessManager::new(),
            todos: Vec::new(),
            tx,
            rx,
        }
    }

    pub async fn run(mut self) {
        let _ = self.tx.send(AgentEvent::McpStatusUpdated(self.mcp.statuses.clone()));
        self.emit_context_update();
        self.emit_git_status();

        while let Some(cmd) = self.rx.recv().await {
            match cmd {
                UiCommand::SendPrompt(text) => {
                    let trimmed = text.trim().to_string();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Err(e) = self.handle_user_turn_with_images(trimmed, Vec::new()).await {
                        let _ = self.tx.send(AgentEvent::Error(e.to_string()));
                    }
                    self.emit_git_status();
                    let _ = self.tx.send(AgentEvent::TurnFinished);
                }
                UiCommand::SendPromptWithImages { text, images } => {
                    let trimmed = text.trim().to_string();
                    if trimmed.is_empty() && images.is_empty() {
                        continue;
                    }
                    let prompt = if trimmed.is_empty() {
                        "Describe this image.".to_string()
                    } else {
                        trimmed
                    };
                    if let Err(e) = self.handle_user_turn_with_images(prompt, images).await {
                        let _ = self.tx.send(AgentEvent::Error(e.to_string()));
                    }
                    self.emit_git_status();
                    let _ = self.tx.send(AgentEvent::TurnFinished);
                }
                UiCommand::RunShellEscape(cmd_str) => {
                    let args = serde_json::json!({ "command": cmd_str });
                    match run_shell(&args, &self.cwd).await {
                        Ok((out, ok)) => {
                            let (compact, _) = spill_or_truncate(
                                &out,
                                self.cfg.spill_threshold_chars,
                                &self.session.id,
                                "escape",
                            );
                            let _ = self.tx.send(AgentEvent::ShellEscapeOutput {
                                command: cmd_str,
                                output: compact,
                                success: ok,
                            });
                        }
                        Err(e) => {
                            let _ = self.tx.send(AgentEvent::ShellEscapeOutput {
                                command: cmd_str,
                                output: e.to_string(),
                                success: false,
                            });
                        }
                    }
                }
                UiCommand::SlashCommand(raw) => {
                    self.handle_slash(&raw).await;
                }
                UiCommand::TogglePlanMode => {
                    self.active_mode = None;
                    self.plan_mode = !self.plan_mode;
                    self.emit_mode_changed();
                }
                UiCommand::LoadSession(id) => match SessionStore::open_existing(&id) {
                    Ok((store, msgs)) => {
                        let restored_cwd = store.cwd.clone().filter(|p| p.is_dir());
                        if let Some(ref new_cwd) = restored_cwd {
                            self.cwd = new_cwd.clone();
                            self.skills = discover_skills(&self.cwd);
                            self.rules_pointer = detect_project_rules_pointer(&self.cwd);
                        }
                        self.session = store;
                        self.history = msgs.clone();
                        self.last_prompt_tokens = None;
                        self.undo.clear();
                        let _ = self.tx.send(AgentEvent::SessionLoaded {
                            session_id: self.session.id.clone(),
                            cwd: restored_cwd.map(|p| p.to_string_lossy().to_string()),
                            messages: msgs,
                        });
                        self.emit_context_update();
                        self.emit_git_status();
                    }
                    Err(e) => {
                        let _ = self.tx.send(AgentEvent::Error(e.to_string()));
                    }
                },
                UiCommand::RenameSession { id, title } => {
                    if let Err(e) = SessionStore::rename_session(&id, &title) {
                        let _ = self.tx.send(AgentEvent::Error(format!("rename failed: {e}")));
                    } else if id == self.session.id {
                        let clean = title.trim().chars().take(60).collect::<String>();
                        self.session.title = if clean.is_empty() { None } else { Some(clean.clone()) };
                        let _ = self.tx.send(AgentEvent::SessionTitleUpdated(clean));
                    }
                }
                UiCommand::DeleteSession(id) => {
                    if let Err(e) = SessionStore::delete_session(&id) {
                        let _ = self.tx.send(AgentEvent::Error(format!("delete failed: {e}")));
                    }
                }
                UiCommand::ListArtifacts => {
                    let dir = Config::artifacts_dir().join(&self.session.id);
                    if dir.is_dir() {
                        if let Ok(entries) = std::fs::read_dir(&dir) {
                            let mut found = false;
                            for entry in entries.flatten() {
                                let p = entry.path();
                                if p.is_file() {
                                    found = true;
                                    let title = p
                                        .file_name()
                                        .and_then(|s| s.to_str())
                                        .unwrap_or("artifact")
                                        .to_string();
                                    let _ = self.tx.send(AgentEvent::ArtifactReady {
                                        path: p.to_string_lossy().to_string(),
                                        title,
                                    });
                                }
                            }
                            if !found {
                                let _ = self.tx.send(AgentEvent::SystemNotice(
                                    "No artifacts yet for this session. Use /plan <task> first.".into(),
                                ));
                            }
                        }
                    } else {
                        let _ = self.tx.send(AgentEvent::SystemNotice(
                            "No artifacts yet for this session. Use /plan <task> first.".into(),
                        ));
                    }
                }
                UiCommand::ListProviders => {
                    self.emit_providers_loaded();
                }
                UiCommand::ListBgProcesses => {
                    self.emit_bg_processes();
                }
                UiCommand::GetBgLogs(id) => {
                    self.emit_bg_logs(id);
                }
                UiCommand::KillBgProcess(id) => {
                    let procs = self.procs.clone();
                    let tx = self.tx.clone();
                    tokio::spawn(async move {
                        let ok = procs.kill(&id).await;
                        if ok {
                            let _ = tx.send(AgentEvent::SystemNotice(format!("Stopped background process {id}.")));
                        }
                        let list = procs.list().await;
                        let snaps = list
                            .into_iter()
                            .map(|p| BgProcessSnapshot {
                                id: p.id,
                                command: p.command,
                                running: p.status.is_running(),
                                status_label: p.status.label(),
                                line_count: p.line_count,
                                started_at: p.started_at,
                            })
                            .collect();
                        let _ = tx.send(AgentEvent::BgProcessesUpdated(snaps));
                    });
                }
                UiCommand::ClearBgProcesses => {
                    let procs = self.procs.clone();
                    let tx = self.tx.clone();
                    tokio::spawn(async move {
                        procs.clear_finished().await;
                        let list = procs.list().await;
                        let snaps = list
                            .into_iter()
                            .map(|p| BgProcessSnapshot {
                                id: p.id,
                                command: p.command,
                                running: p.status.is_running(),
                                status_label: p.status.label(),
                                line_count: p.line_count,
                                started_at: p.started_at,
                            })
                            .collect();
                        let _ = tx.send(AgentEvent::BgProcessesUpdated(snaps));
                    });
                }
                UiCommand::AddMcpServer {
                    name,
                    command,
                    args,
                    url,
                } => {
                    let clean_name = name.trim().to_string();
                    if clean_name.is_empty() {
                        let _ = self.tx.send(AgentEvent::Error("MCP server name is required.".into()));
                    } else {
                        let srv = McpServerConfig {
                            command: command.filter(|s| !s.trim().is_empty()),
                            args,
                            env: std::collections::BTreeMap::new(),
                            url: url.filter(|s| !s.trim().is_empty()),
                            headers: std::collections::BTreeMap::new(),
                        };
                        self.cfg.mcp_servers.insert(clean_name.clone(), srv);
                        let _ = self.cfg.save_to(&Config::default_config_path());
                        self.reload_mcp().await;
                        let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                            "Added & connected MCP server '{clean_name}'."
                        )));
                    }
                }
                UiCommand::RemoveMcpServer(name) => {
                    if self.cfg.mcp_servers.remove(&name).is_some() {
                        let _ = self.cfg.save_to(&Config::default_config_path());
                        self.reload_mcp().await;
                        let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                            "Removed MCP server '{name}'."
                        )));
                    }
                }
                UiCommand::DisconnectMcpServer(name) => {
                    if self.mcp.disconnect(&name) {
                        self.registry = ToolRegistry::new(&self.mcp.tools);
                        let _ = self
                            .tx
                            .send(AgentEvent::McpStatusUpdated(self.mcp.statuses.clone()));
                        self.emit_context_update();
                        let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                            "Disconnected MCP server '{name}'."
                        )));
                    }
                }
                UiCommand::ConnectMcpServer(name) => {
                    if let Some(cfg) = self.cfg.mcp_servers.get(&name).cloned() {
                        self.mcp.connect_one(&name, &cfg).await;
                        self.registry = ToolRegistry::new(&self.mcp.tools);
                        let _ = self
                            .tx
                            .send(AgentEvent::McpStatusUpdated(self.mcp.statuses.clone()));
                        self.emit_context_update();
                        let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                            "Reconnected MCP server '{name}'."
                        )));
                    }
                }
                UiCommand::ReloadMcpServers => {
                    self.reload_mcp().await;
                }
                UiCommand::SelectProvider(name) => {
                    match self.cfg.apply_provider(&name) {
                        Ok(()) => {
                            let _ = self.cfg.save_to(&Config::default_config_path());
                            let _ = self.tx.send(AgentEvent::ModelChanged {
                                model: self.cfg.model.clone(),
                                profile: Some(name.clone()),
                                base_url: self.cfg.base_url.clone(),
                            });
                            self.emit_providers_loaded();
                            self.spawn_fetch_models(
                                name,
                                self.cfg.base_url.clone(),
                                self.cfg.api_key.clone(),
                            );
                        }
                        Err(e) => {
                            let _ = self.tx.send(AgentEvent::Error(e.to_string()));
                        }
                    }
                }
                UiCommand::FetchModels {
                    provider,
                    base_url,
                    api_key,
                } => {
                    let resolved_key = if !api_key.trim().is_empty() {
                        api_key
                    } else if let Some(p) = self.cfg.providers.get(&provider) {
                        p.resolved_api_key()
                    } else if base_url.trim_end_matches('/') == self.cfg.base_url.trim_end_matches('/') {
                        self.cfg.api_key.clone()
                    } else {
                        String::new()
                    };
                    self.spawn_fetch_models(provider, base_url, resolved_key);
                }
                UiCommand::AddProvider {
                    name,
                    base_url,
                    api_key,
                    api_key_env,
                } => {
                    let clean_name = name.trim().to_string();
                    let clean_url = base_url.trim().trim_end_matches('/').to_string();
                    if clean_name.is_empty() || clean_url.is_empty() {
                        let _ = self
                            .tx
                            .send(AgentEvent::Error("Provider name and base URL are required.".into()));
                    } else {
                        self.cfg.providers.insert(
                            clean_name.clone(),
                            ProviderConfig {
                                base_url: clean_url.clone(),
                                api_key: api_key.trim().to_string(),
                                api_key_env: api_key_env
                                    .map(|s| s.trim().to_string())
                                    .filter(|s| !s.is_empty()),
                                default_model: None,
                            },
                        );
                        let _ = self.cfg.apply_provider(&clean_name);
                        let _ = self.cfg.save_to(&Config::default_config_path());
                        let _ = self.tx.send(AgentEvent::ModelChanged {
                            model: self.cfg.model.clone(),
                            profile: Some(clean_name.clone()),
                            base_url: self.cfg.base_url.clone(),
                        });
                        self.emit_providers_loaded();
                        self.spawn_fetch_models(
                            clean_name,
                            self.cfg.base_url.clone(),
                            self.cfg.api_key.clone(),
                        );
                    }
                }
                UiCommand::SelectModel { provider, model } => {
                    let clean_model = model.trim().to_string();
                    if !clean_model.is_empty() {
                        if let Some(ref pname) = provider {
                            if let Some(p) = self.cfg.providers.get_mut(pname) {
                                p.default_model = Some(clean_model.clone());
                            }
                            let _ = self.cfg.apply_provider(pname);
                        }
                        self.cfg.model = clean_model.clone();
                        let _ = self.cfg.save_to(&Config::default_config_path());
                        let _ = self.tx.send(AgentEvent::ModelChanged {
                            model: self.cfg.model.clone(),
                            profile: self.cfg.active_provider.clone().or(self.cfg.active_profile.clone()),
                            base_url: self.cfg.base_url.clone(),
                        });
                        let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                            "Model set to {} ({})",
                            self.cfg.model, self.cfg.base_url
                        )));
                    }
                }
                UiCommand::UpdateConfig {
                    base_url,
                    api_key,
                    model,
                } => {
                    self.cfg.base_url = base_url.trim_end_matches('/').to_string();
                    self.cfg.api_key = api_key.trim().to_string();
                    self.cfg.model = model.trim().to_string();
                    let cfg_path = Config::default_config_path();
                    if let Err(e) = self.cfg.save_to(&cfg_path) {
                        let _ = self
                            .tx
                            .send(AgentEvent::Error(format!("failed saving config: {e}")));
                    } else {
                        let _ = self.tx.send(AgentEvent::ModelChanged {
                            model: self.cfg.model.clone(),
                            profile: self.cfg.active_profile.clone(),
                            base_url: self.cfg.base_url.clone(),
                        });
                        let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                            "Saved config to {}",
                            cfg_path.display()
                        )));
                    }
                }
                UiCommand::UpdateModelSettings {
                    base_url,
                    api_key,
                    model,
                    temperature,
                    top_p,
                    max_tokens,
                    reasoning_effort,
                    max_context_tokens,
                    compact_threshold_ratio,
                    max_steps_per_turn,
                    lazy_unload_turns,
                    auto_copy_on_select,
                    spill_threshold_chars,
                    searxng_url,
                    chrome_path,
                    input_cost_per_1m,
                    output_cost_per_1m,
                    cached_cost_per_1m,
                } => {
                    if !base_url.trim().is_empty() {
                        self.cfg.base_url = base_url.trim().trim_end_matches('/').to_string();
                    }
                    if !api_key.is_empty() {
                        self.cfg.api_key = api_key.trim().to_string();
                    }
                    if !model.trim().is_empty() {
                        self.cfg.model = model.trim().to_string();
                    }
                    self.cfg.temperature = temperature;
                    self.cfg.top_p = top_p;
                    self.cfg.max_tokens = max_tokens;
                    self.cfg.reasoning_effort = reasoning_effort.filter(|s| !s.trim().is_empty());
                    self.cfg.max_context_tokens = max_context_tokens.max(4_000);
                    self.cfg.compact_threshold_ratio = compact_threshold_ratio.clamp(0.3, 0.95);
                    self.cfg.max_steps_per_turn = max_steps_per_turn.clamp(1, 100);
                    self.cfg.lazy_unload_turns = lazy_unload_turns;
                    self.cfg.auto_copy_on_select = auto_copy_on_select;
                    self.cfg.spill_threshold_chars = spill_threshold_chars.max(400);
                    self.cfg.searxng_url = searxng_url
                        .map(|s| s.trim().trim_end_matches('/').to_string())
                        .filter(|s| !s.is_empty());
                    self.cfg.chrome_path = chrome_path
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty());
                    self.cfg.input_cost_per_1m = input_cost_per_1m.max(0.0);
                    self.cfg.output_cost_per_1m = output_cost_per_1m.max(0.0);
                    self.cfg.cached_cost_per_1m = cached_cost_per_1m.max(0.0);
                    let cfg_path = Config::default_config_path();
                    if let Err(e) = self.cfg.save_to(&cfg_path) {
                        let _ = self
                            .tx
                            .send(AgentEvent::Error(format!("failed saving settings: {e}")));
                    } else {
                        let _ = self.tx.send(AgentEvent::ModelChanged {
                            model: self.cfg.model.clone(),
                            profile: self.cfg.active_profile.clone(),
                            base_url: self.cfg.base_url.clone(),
                        });
                        let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                            "Settings saved (model={}, effort={}, temp={}, top_p={}, max_tokens={})",
                            self.cfg.model,
                            self.cfg.reasoning_effort.as_deref().unwrap_or("default"),
                            self.cfg.temperature.map(|v| format!("{v:.2}")).unwrap_or_else(|| "default".into()),
                            self.cfg.top_p.map(|v| format!("{v:.2}")).unwrap_or_else(|| "default".into()),
                            self.cfg.max_tokens.map(|v| v.to_string()).unwrap_or_else(|| "default".into()),
                        )));
                    }
                }
                UiCommand::ApprovalResponse { .. }
                | UiCommand::AskUserResponse { .. }
                | UiCommand::CancelTurn
                | UiCommand::SteerPrompt(_) => {}
            }
        }

        self.browser.shutdown().await;
    }

    fn emit_providers_loaded(&self) {
        let providers: Vec<ProviderSummary> = self
            .cfg
            .providers
            .iter()
            .map(|(name, p)| ProviderSummary {
                name: name.clone(),
                base_url: p.base_url.clone(),
                has_key: !p.resolved_api_key().is_empty(),
                default_model: p.default_model.clone(),
            })
            .collect();
        let _ = self.tx.send(AgentEvent::ProvidersLoaded {
            active: self.cfg.active_provider.clone(),
            providers,
            current_base_url: self.cfg.base_url.clone(),
            current_model: self.cfg.model.clone(),
        });
    }

    fn spawn_fetch_models(&self, provider: String, base_url: String, api_key: String) {
        let llm = self.llm.clone();
        let tx = self.tx.clone();
        tokio::spawn(async move {
            match llm.fetch_models(&base_url, &api_key).await {
                Ok(models) => {
                    let _ = tx.send(AgentEvent::ModelsFetched {
                        provider,
                        base_url,
                        models,
                        error: None,
                    });
                }
                Err(e) => {
                    let _ = tx.send(AgentEvent::ModelsFetched {
                        provider,
                        base_url,
                        models: Vec::new(),
                        error: Some(e.to_string()),
                    });
                }
            }
        });
    }

    fn emit_git_status(&self) {
        let cwd = self.cwd.clone();
        let tx = self.tx.clone();
        tokio::spawn(async move {
            let Some(repo) = find_git_repo(&cwd) else {
                let _ = tx.send(AgentEvent::GitStatusUpdated {
                    branch: None,
                    dirty_count: 0,
                });
                return;
            };
            let branch = std::process::Command::new("git")
                .args(["-C", &repo.to_string_lossy(), "rev-parse", "--abbrev-ref", "HEAD"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .filter(|s| !s.is_empty());
            let dirty_count = std::process::Command::new("git")
                .args(["-C", &repo.to_string_lossy(), "status", "--porcelain"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| {
                    String::from_utf8_lossy(&o.stdout)
                        .lines()
                        .filter(|l| !l.trim().is_empty())
                        .count()
                })
                .unwrap_or(0);
            let _ = tx.send(AgentEvent::GitStatusUpdated { branch, dirty_count });
        });
    }

    async fn reload_mcp(&mut self) {
        let mcp = McpManager::connect_all(&self.cfg.mcp_servers).await;
        self.mcp = mcp;
        self.registry = ToolRegistry::new(&self.mcp.tools);
        let _ = self
            .tx
            .send(AgentEvent::McpStatusUpdated(self.mcp.statuses.clone()));
        self.emit_context_update();
    }

    fn emit_bg_processes(&self) {
        let procs = self.procs.clone();
        let tx = self.tx.clone();
        tokio::spawn(async move {
            let list = procs.list().await;
            let snaps = list
                .into_iter()
                .map(|p| BgProcessSnapshot {
                    id: p.id,
                    command: p.command,
                    running: p.status.is_running(),
                    status_label: p.status.label(),
                    line_count: p.line_count,
                    started_at: p.started_at,
                })
                .collect();
            let _ = tx.send(AgentEvent::BgProcessesUpdated(snaps));
        });
    }

    fn emit_bg_logs(&self, id: String) {
        let procs = self.procs.clone();
        let tx = self.tx.clone();
        tokio::spawn(async move {
            if let Some((info, logs)) = procs.logs(&id, 500).await {
                let _ = tx.send(AgentEvent::BgProcessLogs {
                    id: info.id,
                    command: info.command,
                    status_label: info.status.label(),
                    logs,
                });
            }
        });
    }

    fn emit_context_update(&self) {
        let idx = self.registry.lazy_index_line(&self.skills);
        let bd = compute_token_breakdown(
            &self.registry.core_schemas(),
            &self.registry.loaded_lazy_schemas(),
            &idx,
            self.rules_pointer.as_deref(),
            &self.history,
            self.last_prompt_tokens,
        );
        let _ = self.tx.send(AgentEvent::ContextUpdated {
            breakdown: bd,
            usage: self.usage.clone(),
            active_tools: self.registry.list_items(),
            skills: summarize_skills(&self.skills),
        });
    }

    fn expand_file_mentions(&self, text: &str) -> (String, Vec<String>) {
        let mut attachments = Vec::new();
        let mut images = Vec::new();
        let mut seen_paths = std::collections::HashSet::new();
        for (clean, has_at) in extract_file_mention_candidates(text) {
            let expanded_path = resolve_path_with_tilde(&self.cwd, &clean);
            if !expanded_path.is_file() {
                continue;
            }
            let dedup_key = expanded_path
                .canonicalize()
                .unwrap_or_else(|_| expanded_path.clone());
            if let Some(mime) = image_mime_for_path(&expanded_path) {
                if !seen_paths.insert(dedup_key) {
                    continue;
                }
                match load_image_data_url(&expanded_path, mime) {
                    Ok((url, bytes_len)) => {
                        images.push(url);
                        let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                            "Attached image: {clean} ({} KB)",
                            (bytes_len + 1023) / 1024
                        )));
                    }
                    Err(e) => {
                        let _ = self.tx.send(AgentEvent::Error(format!(
                            "Failed attaching image {clean}: {e}"
                        )));
                    }
                }
            } else if has_at && seen_paths.insert(dedup_key) {
                if let Ok(content) = std::fs::read_to_string(&expanded_path) {
                    let (compact, _) = spill_or_truncate(
                        &content,
                        3000,
                        &self.session.id,
                        &format!("mention_{}", clean.replace('/', "_")),
                    );
                    attachments.push(format!("<file path=\"{clean}\">\n{compact}\n</file>"));
                }
            }
        }
        let expanded = if attachments.is_empty() {
            text.to_string()
        } else {
            format!("{text}\n\n{}", attachments.join("\n\n"))
        };
        (expanded, images)
    }

    async fn handle_user_turn(&mut self, raw_text: String) -> Result<()> {
        self.handle_user_turn_with_images(raw_text, Vec::new()).await
    }

    async fn handle_user_turn_with_images(
        &mut self,
        raw_text: String,
        extra_images: Vec<String>,
    ) -> Result<()> {
        if self.cfg.needs_setup() {
            anyhow::bail!("API key missing. Set OPENAI_API_KEY or configure ~/.config/fastness/config.toml");
        }

        let _ = self.tx.send(AgentEvent::TurnStarted);
        self.turn_number += 1;

        // Auto-unload stale lazy tools
        let pruned = self
            .registry
            .prune_unused(self.turn_number, self.cfg.lazy_unload_turns);
        if !pruned.is_empty() {
            let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                "Auto-unloaded unused lazy tools: {}",
                pruned.join(", ")
            )));
        }

        // Zero-token intent preload to avoid extra load_tools round-trips on Turn 1
        let _ = self.registry.preload_for_intent(&raw_text, self.turn_number);

        let (expanded, mut images) = self.expand_file_mentions(&raw_text);
        images.extend(extra_images);
        let preview: String = raw_text.chars().take(60).collect();
        self.undo.begin_turn(self.history.len(), &preview);
        let mut user_msg = Message::user(expanded);
        user_msg.images = images;
        let _ = self.session.append(&user_msg);
        self.history.push(user_msg);
        self.emit_context_update();

        // Auto-compact if nearing context window
        self.maybe_auto_compact().await;

        let max_steps = self.cfg.max_steps_per_turn;
        for _step in 0..max_steps {
            let idx = self.registry.lazy_index_line(&self.skills);
            let sys_prompt = build_system_prompt(&idx, self.rules_pointer.as_deref());
            // Keep system prompt static so switching modes does not invalidate prompt cache.
            let mode_msgs;
            let outgoing: &[Message] = if let Some(ref mode_name) = self.active_mode {
                if let Some(mode) = self.cfg.modes.get(mode_name) {
                    let mut m = self.history.clone();
                    let mut note = format!("[{} mode active", mode_name.to_uppercase());
                    if mode.read_only {
                        let plan_dir = Config::artifacts_dir().join(&self.session.id);
                        note.push_str(&format!(
                            ": read-only — do NOT modify project files or run mutating commands; artifacts dir {} is allowed; switch back via /agents build or Shift+Tab",
                            plan_dir.display()
                        ));
                    }
                    note.push(']');
                    if !mode.prompt.trim().is_empty() {
                        note.push('\n');
                        note.push_str(mode.prompt.trim());
                    }
                    if !mode.block_tools.is_empty() {
                        note.push_str(&format!(
                            "\nBlocked tools in this mode: {}",
                            mode.block_tools.join(", ")
                        ));
                    }
                    m.push(Message::user(note));
                    mode_msgs = m;
                    &mode_msgs
                } else {
                    &self.history
                }
            } else if self.plan_mode {
                let plan_dir = Config::artifacts_dir().join(&self.session.id);
                let mut m = self.history.clone();
                m.push(Message::user(format!(
                    "[PLAN mode active: read-only. Do NOT modify project files or run mutating commands; if asked, say you are in Plan mode and Shift+Tab switches to Build. You MAY save plan markdown via write_file to: {}/plan.md]",
                    plan_dir.display()
                )));
                mode_msgs = m;
                &mode_msgs
            } else {
                &self.history
            };
            let active_tools = self.registry.active_schemas();

            let stream_started = std::time::Instant::now();
            let tx_text = self.tx.clone();
            let tx_reason = self.tx.clone();
            let tx_tool = self.tx.clone();
            let stream_res = {
                let stream_fut = self.llm.stream_chat(
                    &self.cfg,
                    &sys_prompt,
                    outgoing,
                    &active_tools,
                    move |delta| {
                        let _ = tx_text.send(AgentEvent::StreamDelta(delta.to_string()));
                    },
                    move |rdelta| {
                        let _ = tx_reason.send(AgentEvent::ReasoningDelta(rdelta.to_string()));
                    },
                    move |name, args_len, args_preview| {
                        let _ = tx_tool.send(AgentEvent::ToolCallGenerating {
                            name: name.to_string(),
                            args_len,
                            args_preview: args_preview.to_string(),
                        });
                    },
                );
                tokio::pin!(stream_fut);
                loop {
                    tokio::select! {
                        res = &mut stream_fut => break res?,
                        Some(cmd) = self.rx.recv() => {
                            match cmd {
                                UiCommand::CancelTurn => {
                                    let _ = self.tx.send(AgentEvent::SystemNotice("Turn cancelled.".into()));
                                    return Ok(());
                                }
                                UiCommand::SteerPrompt(msg) => {
                                    self.pending_steer.push_back(msg);
                                    let _ = self.tx.send(AgentEvent::SystemNotice(
                                        "Message queued for next step (waiting for current work to finish).".into(),
                                    ));
                                }
                                UiCommand::TogglePlanMode => {
                                    self.active_mode = None;
                                    self.plan_mode = !self.plan_mode;
                                    self.emit_mode_changed();
                                }
                                UiCommand::ListArtifacts => {
                                    let dir = Config::artifacts_dir().join(&self.session.id);
                                    if dir.is_dir() {
                                        if let Ok(entries) = std::fs::read_dir(&dir) {
                                            for entry in entries.flatten() {
                                                let p = entry.path();
                                                if p.is_file() {
                                                    let title = p
                                                        .file_name()
                                                        .and_then(|s| s.to_str())
                                                        .unwrap_or("artifact")
                                                        .to_string();
                                                    let _ = self.tx.send(AgentEvent::ArtifactReady {
                                                        path: p.to_string_lossy().to_string(),
                                                        title,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                                UiCommand::ListProviders => {
                                    self.emit_providers_loaded();
                                }
                                UiCommand::ListBgProcesses => {
                                    self.emit_bg_processes();
                                }
                                UiCommand::GetBgLogs(id) => {
                                    self.emit_bg_logs(id);
                                }
                                UiCommand::KillBgProcess(id) => {
                                    let procs = self.procs.clone();
                                    let tx = self.tx.clone();
                                    tokio::spawn(async move {
                                        let _ = procs.kill(&id).await;
                                        let list = procs.list().await;
                                        let snaps = list
                                            .into_iter()
                                            .map(|p| BgProcessSnapshot {
                                                id: p.id,
                                                command: p.command,
                                                running: p.status.is_running(),
                                                status_label: p.status.label(),
                                                line_count: p.line_count,
                                                started_at: p.started_at,
                                            })
                                            .collect();
                                        let _ = tx.send(AgentEvent::BgProcessesUpdated(snaps));
                                    });
                                }
                                UiCommand::ClearBgProcesses => {
                                    let procs = self.procs.clone();
                                    let tx = self.tx.clone();
                                    tokio::spawn(async move {
                                        procs.clear_finished().await;
                                        let list = procs.list().await;
                                        let snaps = list
                                            .into_iter()
                                            .map(|p| BgProcessSnapshot {
                                                id: p.id,
                                                command: p.command,
                                                running: p.status.is_running(),
                                                status_label: p.status.label(),
                                                line_count: p.line_count,
                                                started_at: p.started_at,
                                            })
                                            .collect();
                                        let _ = tx.send(AgentEvent::BgProcessesUpdated(snaps));
                                    });
                                }
                                UiCommand::FetchModels {
                                    provider,
                                    base_url,
                                    api_key,
                                } => {
                                    let resolved_key = if !api_key.trim().is_empty() {
                                        api_key
                                    } else if let Some(p) = self.cfg.providers.get(&provider) {
                                        p.resolved_api_key()
                                    } else {
                                        self.cfg.api_key.clone()
                                    };
                                    self.spawn_fetch_models(provider, base_url, resolved_key);
                                }
                                UiCommand::SlashCommand(raw) => {
                                    let head = raw.split_whitespace().next().unwrap_or("");
                                    match head {
                                        "/diff" => {
                                            if let Some(repo) = find_git_repo(&self.cwd) {
                                                let cwd = self.cwd.clone();
                                                let tx = self.tx.clone();
                                                let cmd = if repo == cwd {
                                                    "git --no-pager diff".to_string()
                                                } else {
                                                    format!("git -C '{}' --no-pager diff", repo.display())
                                                };
                                                tokio::spawn(async move {
                                                    let args = serde_json::json!({ "command": cmd });
                                                    if let Ok((out, _)) = run_shell(&args, &cwd).await {
                                                        let files = parse_git_diff_files(&out);
                                                        if files.is_empty() {
                                                            let _ = tx.send(AgentEvent::SystemNotice(
                                                                "(working tree clean — no unstaged diff)".into(),
                                                            ));
                                                        } else {
                                                            let _ = tx.send(AgentEvent::DiffViewerReady {
                                                                repo_path: repo.to_string_lossy().to_string(),
                                                                files,
                                                            });
                                                        }
                                                    }
                                                });
                                            } else {
                                                let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                                                    "Not a git repository in {} (or its direct subfolders).",
                                                    self.cwd.display()
                                                )));
                                            }
                                        }
                                        "/status" => {
                                            if let Some(repo) = find_git_repo(&self.cwd) {
                                                let cwd = self.cwd.clone();
                                                let tx = self.tx.clone();
                                                let cmd = if repo == cwd {
                                                    "git --no-pager status --short".to_string()
                                                } else {
                                                    format!("git -C '{}' --no-pager status --short", repo.display())
                                                };
                                                tokio::spawn(async move {
                                                    let args = serde_json::json!({ "command": cmd });
                                                    if let Ok((out, ok)) = run_shell(&args, &cwd).await {
                                                        let body = if out.trim().is_empty() || out.contains("exit code: 0") {
                                                            "(clean working tree)".to_string()
                                                        } else {
                                                            out
                                                        };
                                                        let _ = tx.send(AgentEvent::ShellEscapeOutput {
                                                            command: cmd,
                                                            output: body,
                                                            success: ok,
                                                        });
                                                    }
                                                });
                                            } else {
                                                let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                                                    "Not a git repository in {} (or its direct subfolders).",
                                                    self.cwd.display()
                                                )));
                                            }
                                        }
                                        "/provider" | "/providers" | "/model" => {
                                            self.emit_providers_loaded();
                                            let prov_name = self
                                                .cfg
                                                .active_provider
                                                .clone()
                                                .unwrap_or_else(|| "default".to_string());
                                            self.spawn_fetch_models(
                                                prov_name,
                                                self.cfg.base_url.clone(),
                                                self.cfg.api_key.clone(),
                                            );
                                        }
                                        "/tools" => {
                                            let items = self.registry.list_items();
                                            let lines: Vec<String> = items
                                                .into_iter()
                                                .map(|t| {
                                                    let st = if t.active { "active" } else { "lazy" };
                                                    format!("  [{st:<6}] {} — {}", t.name, t.hint)
                                                })
                                                .collect();
                                            let _ = self.tx.send(AgentEvent::SystemNotice(lines.join("\n")));
                                        }
                                        "/skills" => {
                                            let names: Vec<String> =
                                                self.skills.iter().map(|s| s.name.clone()).collect();
                                            let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                                                "Skills ({}): {}",
                                                names.len(),
                                                names.join(", ")
                                            )));
                                        }
                                        "/mcp" => {
                                            if self.mcp.statuses.is_empty() {
                                                let _ = self.tx.send(AgentEvent::SystemNotice(
                                                    "No MCP servers configured.".into(),
                                                ));
                                            } else {
                                                let lines: Vec<String> = self
                                                    .mcp
                                                    .statuses
                                                    .iter()
                                                    .map(|s| format!("● {} ({}) — {} tools", s.name, s.transport, s.tool_count))
                                                    .collect();
                                                let _ = self.tx.send(AgentEvent::SystemNotice(lines.join("\n")));
                                            }
                                        }
                                        "/help" => {
                                            let _ = self.tx.send(AgentEvent::SystemNotice(
                                                "Available while streaming: /diff /status /model /provider /tools /skills /mcp /copy /artifact /settings /queue /inspector /think. Press Esc to stop before /undo /compact /new /clear /resume.".into(),
                                            ));
                                        }
                                        _ => {
                                            let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                                                "AI is still running — press Esc to stop before running {head}."
                                            )));
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            };

            // Update token usage & cost
            let stream_elapsed_ms = stream_started.elapsed().as_millis() as u64;
            if let (Some(pt), Some(ct)) = (stream_res.prompt_tokens, stream_res.completion_tokens) {
                let cached = stream_res.cached_tokens.unwrap_or(0);
                self.last_prompt_tokens = Some(pt as usize);
                self.usage.add(
                    pt,
                    ct,
                    cached,
                    self.cfg.input_cost_per_1m,
                    self.cfg.output_cost_per_1m,
                    self.cfg.cached_cost_per_1m,
                );
            }

            let assistant_msg = Message::assistant(
                stream_res.content.clone(),
                stream_res.reasoning.clone(),
                if stream_res.tool_calls.is_empty() {
                    None
                } else {
                    Some(stream_res.tool_calls.clone())
                },
            );
            let _ = self.session.append(&assistant_msg);
            self.history.push(assistant_msg);

            let _ = self.tx.send(AgentEvent::AssistantMessageComplete {
                content: stream_res.content,
                reasoning: stream_res.reasoning,
                prompt_tokens: stream_res.prompt_tokens,
                completion_tokens: stream_res.completion_tokens,
                cached_tokens: stream_res.cached_tokens,
                elapsed_ms: stream_elapsed_ms,
            });
            self.emit_context_update();

            if stream_res.tool_calls.is_empty() {
                // Auto-generate a concise session title on the first completed chat turn
                if self.session.title.is_none() {
                    if let Ok(title) = self.llm.generate_title(&self.cfg, &raw_text).await {
                        if !title.is_empty() {
                            let _ = self.session.set_title(title.clone(), &self.history);
                            let _ = self.tx.send(AgentEvent::SessionTitleUpdated(title));
                        }
                    }
                }
                // If user steered while the model finished answering, continue immediately with that message!
                self.drain_steer_commands();
                if let Some(steer_msg) = self.pop_and_record_steer() {
                    let _ = steer_msg;
                    continue;
                }
                return Ok(());
            }

            let mut pending_tool_images: Vec<(String, String)> = Vec::new();
            for tc in stream_res.tool_calls {
                let name = tc.function.name.clone();
                let args: Value = serde_json::from_str(&tc.function.arguments)
                    .unwrap_or_else(|_| Value::Object(Default::default()));
                let args_preview = format_tool_args_human(&name, &args);

                let _ = self.tx.send(AgentEvent::ToolStarted {
                    id: tc.id.clone(),
                    name: name.clone(),
                    args_preview,
                });

                let started = Instant::now();
                let pre_diff = if matches!(name.as_str(), "write_file" | "edit_file") {
                    ToolRegistry::build_diff_preview(&name, &args, &self.cwd)
                } else {
                    None
                };
                let (status, result_text, spilled_path) = if name == "read_file" {
                    if let Some(raw_path) = args.get("path").and_then(|v| v.as_str()) {
                        let p = resolve_path_with_tilde(&self.cwd, raw_path);
                        if let Some(mime) = image_mime_for_path(&p) {
                            match load_image_data_url(&p, mime) {
                                Ok((url, bytes_len)) => {
                                    let kb = (bytes_len + 1023) / 1024;
                                    let label = p.display().to_string();
                                    pending_tool_images.push((label.clone(), url));
                                    (
                                        ToolCardStatus::Done,
                                        format!("Loaded image {label} ({kb} KB, {mime}) for visual inspection."),
                                        None,
                                    )
                                }
                                Err(e) => (
                                    ToolCardStatus::Error,
                                    format!("Error loading image {}: {e}", p.display()),
                                    None,
                                ),
                            }
                        } else {
                            self.execute_tool(&tc.id, &name, &args).await
                        }
                    } else {
                        self.execute_tool(&tc.id, &name, &args).await
                    }
                } else {
                    self.execute_tool(&tc.id, &name, &args).await
                };
                let elapsed_ms = started.elapsed().as_millis() as u64;

                let card_body = match (&status, pre_diff) {
                    (ToolCardStatus::Done, Some(diff)) if !diff.trim().is_empty() => {
                        format!("{result_text}\n{diff}")
                    }
                    _ => result_text.clone(),
                };

                let _ = self.tx.send(AgentEvent::ToolFinished {
                    id: tc.id.clone(),
                    status,
                    output_preview: format_tool_output_preview(&card_body, 10, 110),
                    full_output: card_body,
                    spilled_path,
                    elapsed_ms,
                });

                let tool_msg = Message::tool(tc.id, name, result_text);
                let _ = self.session.append(&tool_msg);
                self.history.push(tool_msg);
                self.emit_context_update();
            }

            if !pending_tool_images.is_empty() {
                let labels: Vec<String> =
                    pending_tool_images.iter().map(|(l, _)| l.clone()).collect();
                let urls: Vec<String> = pending_tool_images.into_iter().map(|(_, u)| u).collect();
                let mut img_msg = Message::user(format!(
                    "[Image(s) loaded via read_file: {}]",
                    labels.join(", ")
                ));
                img_msg.images = urls;
                let _ = self.session.append(&img_msg);
                self.history.push(img_msg);
                self.emit_context_update();
            }

            // Inject any forced/steered user message gracefully right after current tool calls finish!
            self.drain_steer_commands();
            while self.pop_and_record_steer().is_some() {}
        }

        let _ = self.tx.send(AgentEvent::SystemNotice(format!(
            "Reached max steps per turn ({max_steps})."
        )));
        Ok(())
    }

    fn drain_steer_commands(&mut self) {
        while let Ok(cmd) = self.rx.try_recv() {
            if let UiCommand::SteerPrompt(msg) = cmd {
                self.pending_steer.push_back(msg);
            }
        }
    }

    fn pop_and_record_steer(&mut self) -> Option<String> {
        let msg = self.pending_steer.pop_front()?;
        let (expanded, images) = self.expand_file_mentions(&msg);
        let mut user_msg = Message::user(expanded);
        user_msg.images = images;
        let _ = self.session.append(&user_msg);
        self.history.push(user_msg);
        self.emit_context_update();
        Some(msg)
    }

    async fn wait_for_ask_user(&mut self, req: AskUserRequest) -> String {
        let target_id = req.id.clone();
        let _ = self.tx.send(AgentEvent::AskUserNeeded(req));
        while let Some(cmd) = self.rx.recv().await {
            match cmd {
                UiCommand::AskUserResponse { id, answer } if id == target_id => {
                    return answer;
                }
                UiCommand::CancelTurn => return "(user cancelled)".to_string(),
                _ => {}
            }
        }
        "(no answer)".to_string()
    }

    async fn wait_for_approval(&mut self, req: ApprovalRequest) -> ApprovalDecision {
        let target_id = req.id.clone();
        let _ = self.tx.send(AgentEvent::ApprovalNeeded(req));
        while let Some(cmd) = self.rx.recv().await {
            match cmd {
                UiCommand::ApprovalResponse { id, decision } if id == target_id => {
                    return decision;
                }
                UiCommand::CancelTurn => return ApprovalDecision::Deny,
                _ => {}
            }
        }
        ApprovalDecision::Deny
    }

    async fn execute_tool(
        &mut self,
        call_id: &str,
        name: &str,
        args: &Value,
    ) -> (ToolCardStatus, String, Option<String>) {
        // 1. Check dangerous command guard (forces confirmation even in --auto mode!)
        let danger_reason = if name == "shell" {
            args.get("command")
                .and_then(|v| v.as_str())
                .and_then(check_dangerous_command)
        } else {
            None
        };

        let is_readonly_shell = name == "shell"
            && args
                .get("command")
                .and_then(|v| v.as_str())
                .map(is_safe_readonly_command)
                .unwrap_or(false);

        let is_artifact_write = name == "write_file"
            && args
                .get("path")
                .and_then(|v| v.as_str())
                .map(|p| crate::tools::resolve_path(&self.cwd, p).starts_with(Config::artifacts_dir()))
                .unwrap_or(false);

        // Enforce block_tools and read_only for active custom mode (or PLAN mode)
        let active_custom_mode: Option<(String, ModeConfig)> = self
            .active_mode
            .as_deref()
            .and_then(|n| self.cfg.modes.get(n).cloned().map(|m| (n.to_string(), m)));

        if let Some((ref mode_name, ref mode)) = active_custom_mode {
            if mode.block_tools.iter().any(|t| t == name) {
                return (
                    ToolCardStatus::Denied,
                    format!(
                        "Blocked: tool '{name}' is disabled in mode '{mode_name}'. Tell the user they can switch back via /agents build or Shift+Tab."
                    ),
                    None,
                );
            }
        }

        let is_read_only_mode = active_custom_mode
            .as_ref()
            .map(|(_, m)| m.read_only)
            .unwrap_or(self.plan_mode);

        // Hard-block any mutating action while in a read-only mode (artifacts dir still allowed)
        if is_read_only_mode {
            let blocked_by_plan = (name == "write_file" && !is_artifact_write)
                || name == "edit_file"
                || name == "multi_edit"
                || name == "run_checks"
                || name == "shell_bg"
                || (name == "shell" && !is_readonly_shell);
            if blocked_by_plan {
                let mode_label = active_custom_mode
                    .as_ref()
                    .map(|(n, _)| n.to_uppercase())
                    .unwrap_or_else(|| "PLAN".to_string());
                let msg = if name == "write_file" {
                    let plan_dir = Config::artifacts_dir().join(&self.session.id);
                    format!(
                        "Blocked: currently in {mode_label} mode (read-only). Only writing plan files under {}/ (e.g. {}/plan.md) is allowed. Tell the user in their language that you are still in {mode_label} mode and cannot modify project files; they can press Shift+Tab or run /agents build to switch to Build mode.",
                        plan_dir.display(),
                        plan_dir.display()
                    )
                } else {
                    format!(
                        "Blocked: currently in {mode_label} mode (read-only). Tell the user in their language that you are still in {mode_label} mode and cannot modify anything; they can press Shift+Tab or run /agents build to switch to Build mode."
                    )
                };
                return (ToolCardStatus::Denied, msg, None);
            }
        }

        let needs_prompt = danger_reason.is_some()
            || (!self.auto_mode
                && !is_readonly_shell
                && !is_artifact_write
                && ToolRegistry::requires_approval(name)
                && !self.session_allowed.contains(name));

        if needs_prompt {
            let summary = describe_tool_action(name, args, &self.cwd);
            let diff_preview = ToolRegistry::build_diff_preview(name, args, &self.cwd);
            let decision = self
                .wait_for_approval(ApprovalRequest {
                    id: call_id.to_string(),
                    tool_name: name.to_string(),
                    summary,
                    diff_preview,
                    danger_reason,
                })
                .await;
            match decision {
                ApprovalDecision::Deny => {
                    return (
                        ToolCardStatus::Denied,
                        "User denied this tool execution.".to_string(),
                        None,
                    );
                }
                ApprovalDecision::AllowSession => {
                    self.session_allowed.insert(name.to_string());
                }
                ApprovalDecision::AllowOnce => {}
            }
        }

        self.registry.mark_used(name, self.turn_number);

        // 2. Dispatch
        let raw_result: Result<(String, bool)> = match name {
            "load_tools" => {
                let names: Vec<String> = args
                    .get("names")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let (loaded_tools, not_in_tools) = self.registry.load(&names, self.turn_number);
                let mut skill_bodies = Vec::new();
                let mut mcp_groups = Vec::new();
                let mut missing = Vec::new();
                for candidate in not_in_tools {
                    if let Some((srv, items)) = self.registry.expand_mcp_group(&candidate) {
                        mcp_groups.push(format!(
                            "MCP {srv} ({} tools — call load_tools([name]) to load schema): {}",
                            items.len(),
                            items.join(", ")
                        ));
                    } else if let Some(sk) = self.skills.iter_mut().find(|s| s.name == candidate) {
                        sk.loaded = true;
                        skill_bodies.push(format!("# Skill: {}\n{}", sk.name, sk.body));
                    } else {
                        missing.push(candidate);
                    }
                }
                let mut lines = Vec::new();
                if !loaded_tools.is_empty() {
                    lines.push(format!("Loaded tools: {}", loaded_tools.join(", ")));
                }
                if !mcp_groups.is_empty() {
                    lines.push(mcp_groups.join("\n"));
                }
                if !skill_bodies.is_empty() {
                    lines.push(skill_bodies.join("\n\n"));
                }
                if !missing.is_empty() {
                    lines.push(format!("Unknown: {}", missing.join(", ")));
                }
                Ok((lines.join("\n"), true))
            }
            "shell" => run_shell(args, &self.cwd).await.map(|(mut out, ok)| {
                let cmd = args.get("command").and_then(|v| v.as_str()).unwrap_or("");
                let bad_chars = out
                    .chars()
                    .take(2048)
                    .filter(|&c| c == '\0' || c == '\u{FFFD}')
                    .count();
                if bad_chars >= 4 {
                    out.push_str(
                        "\n[hint: output looks binary; use 'file' or 'strings' instead of dumping raw bytes]",
                    );
                }
                let looks_like_shell_edit = cmd.contains("sed -i")
                    || ((cmd.contains("python3") || cmd.contains("python "))
                        && (cmd.contains(".write(") || cmd.contains("write_text(") || cmd.contains(".replace(")));
                if looks_like_shell_edit {
                    out.push_str(
                        "\n[hint: prefer edit_file for file edits so diffs and /undo are tracked]",
                    );
                }
                (out, ok)
            }),
            "read_file" => read_file(args, &self.cwd).map(|s| (s, true)),
            "write_file" => {
                if let Some(p) = args.get("path").and_then(|v| v.as_str()) {
                    let full = crate::tools::resolve_path(&self.cwd, p);
                    self.undo.record(&full, "write_file");
                }
                let res = write_file(args, &self.cwd);
                if let Ok((_, ref written_path)) = res {
                    let art_root = Config::artifacts_dir();
                    if written_path.starts_with(&art_root) {
                        let title = written_path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("artifact")
                            .to_string();
                        let _ = self.tx.send(AgentEvent::ArtifactReady {
                            path: written_path.to_string_lossy().to_string(),
                            title,
                        });
                    }
                }
                res.map(|(msg, _)| (msg, true))
            }
            "edit_file" => {
                if let Some(p) = args.get("path").and_then(|v| v.as_str()) {
                    let full = crate::tools::resolve_path(&self.cwd, p);
                    self.undo.record(&full, "edit_file");
                }
                edit_file(args, &self.cwd).map(|(msg, _)| (msg, true))
            }
            "search_files" => search_files(args, &self.cwd).map(|s| (s, true)),
            "web_search" => web_search(args, self.cfg.searxng_url.as_deref())
                .await
                .map(|s| (s, true)),
            "web_fetch" => web_fetch(args).await.map(|s| (s, true)),
            "shell_bg" => {
                let cmd = args
                    .get("command")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if cmd.is_empty() {
                    Ok(("Error: missing 'command' argument.".into(), false))
                } else {
                    match self.procs.spawn(cmd, &self.cwd).await {
                        Ok(info) => {
                            self.emit_bg_processes();
                            Ok((
                                format!(
                                    "Started background process {} ({})\nUse bg_logs(id=\"{}\") to inspect output or /ps in TUI.",
                                    info.id, info.command, info.id
                                ),
                                true,
                            ))
                        }
                        Err(e) => Err(e),
                    }
                }
            }
            "bg_logs" => {
                let id = args.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let lines = args
                    .get("lines")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(100) as usize;
                match self.procs.logs(id, lines.clamp(1, 500)).await {
                    Some((info, logs)) => {
                        let body = if logs.is_empty() {
                            "(no output yet)".to_string()
                        } else {
                            logs
                        };
                        Ok((
                            format!("[{} · {} · {} lines]\n{body}", info.id, info.status.label(), info.line_count),
                            true,
                        ))
                    }
                    None => Ok((format!("Unknown background process id '{id}'."), false)),
                }
            }
            "bg_kill" => {
                let id = args.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let killed = self.procs.kill(id).await;
                self.emit_bg_processes();
                if killed {
                    Ok((format!("Sent kill signal to {id}."), true))
                } else {
                    Ok((format!("Process '{id}' not running or not found."), false))
                }
            }
            "ask_user" => {
                let question = args
                    .get("question")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Please choose an option:")
                    .to_string();
                let options: Vec<String> = args
                    .get("options")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let answer = self
                    .wait_for_ask_user(AskUserRequest {
                        id: call_id.to_string(),
                        question,
                        options,
                    })
                    .await;
                Ok((format!("User answered: {answer}"), true))
            }
            "browser_open" | "browser_click" | "browser_type" | "browser_eval" => {
                browser_dispatch(&self.browser, name, args)
                    .await
                    .map(|s| (s, true))
            }
            "outline_file" => outline_file(args, &self.cwd).map(|s| (s, true)),
            "multi_edit" => {
                if let Some(edits) = args.get("edits").and_then(|v| v.as_array()) {
                    let mut seen = HashSet::new();
                    for item in edits {
                        if let Some(p) = item.get("path").and_then(|v| v.as_str()) {
                            let full = crate::tools::resolve_path(&self.cwd, p);
                            if seen.insert(full.clone()) {
                                self.undo.record(&full, "multi_edit");
                            }
                        }
                    }
                }
                multi_edit(args, &self.cwd).map(|(msg, _)| (msg, true))
            }
            "list_dir" => list_dir(args, &self.cwd).map(|s| (s, true)),
            "run_checks" => run_checks(args, &self.cwd).await,
            "git_info" => git_info(args, &self.cwd).await.map(|s| (s, true)),
            "http_request" => http_request(args).await,
            "memory" => memory_note(args).map(|s| (s, true)),
            "todo" => {
                let items: Vec<TodoItem> = args
                    .get("items")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|it| {
                                let title = it.get("title").and_then(|v| v.as_str())?.to_string();
                                let status = it
                                    .get("status")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("pending")
                                    .to_string();
                                Some(TodoItem { title, status })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                self.todos = items.clone();
                let _ = self.tx.send(AgentEvent::TodosUpdated(items.clone()));
                let done = items.iter().filter(|t| t.status == "done").count();
                Ok((format!("Updated todo list ({done}/{} done).", items.len()), true))
            }
            "delegate_task" => {
                let task = args
                    .get("task")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if task.is_empty() {
                    Ok(("Error: missing `task` string.".into(), false))
                } else {
                    self.run_subagent(&task).await.map(|s| (s, true))
                }
            }
            other => {
                let mcp_ref = self.registry.entries.get(other).and_then(|e| e.mcp_ref.clone());
                if let Some((srv, remote)) = mcp_ref {
                    self.mcp.call(&srv, &remote, args.clone()).await.map(|s| (s, true))
                } else {
                    Err(anyhow::anyhow!(
                        "unknown or unloaded tool '{other}' — call load_tools first"
                    ))
                }
            }
        };

        match raw_result {
            Ok((text, ok)) => {
                if ok {
                    self.maybe_reload_modes_after_edit(name, args);
                }
                let (compact, spilled) = spill_or_truncate(
                    &text,
                    self.cfg.spill_threshold_chars,
                    &self.session.id,
                    call_id,
                );
                (
                    if ok {
                        ToolCardStatus::Done
                    } else {
                        ToolCardStatus::Error
                    },
                    compact,
                    spilled,
                )
            }
            Err(e) => (ToolCardStatus::Error, format!("Error: {e}"), None),
        }
    }

    fn emit_mode_changed(&self) {
        let _ = self.tx.send(AgentEvent::PlanModeChanged(self.plan_mode));
        let (name, color) = if let Some(ref custom) = self.active_mode {
            let color = self.cfg.modes.get(custom).and_then(|m| m.color.clone());
            (custom.clone(), color)
        } else if self.plan_mode {
            ("plan".to_string(), Some("reasoning".to_string()))
        } else {
            ("build".to_string(), Some("accent".to_string()))
        };
        let _ = self.tx.send(AgentEvent::ModeChanged { name, color });
    }

    fn maybe_reload_modes_after_edit(&mut self, tool_name: &str, args: &Value) {
        let cfg_path = Config::default_config_path();
        let touched = match tool_name {
            "write_file" | "edit_file" => args
                .get("path")
                .and_then(|v| v.as_str())
                .map(|p| crate::tools::resolve_path(&self.cwd, p) == cfg_path)
                .unwrap_or(false),
            "multi_edit" => args
                .get("edits")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter().any(|it| {
                        it.get("path")
                            .and_then(|v| v.as_str())
                            .map(|p| crate::tools::resolve_path(&self.cwd, p) == cfg_path)
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false),
            _ => false,
        };
        if !touched {
            return;
        }
        match Config::reload_modes_from_path(&cfg_path) {
            Ok(modes) => {
                if modes.len() != self.cfg.modes.len()
                    || modes.keys().ne(self.cfg.modes.keys())
                {
                    let names: Vec<String> = modes.keys().cloned().collect();
                    self.cfg.modes = modes;
                    let summary = if names.is_empty() {
                        "Reloaded config.toml (no custom modes).".to_string()
                    } else {
                        format!(
                            "Reloaded custom modes from config.toml: {} (switch via /agents <name>)",
                            names.join(", ")
                        )
                    };
                    let _ = self.tx.send(AgentEvent::SystemNotice(summary));
                } else {
                    self.cfg.modes = modes;
                }
            }
            Err(e) => {
                let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                    "Note: could not reload custom modes from config.toml: {e}"
                )));
            }
        }
    }

    async fn handle_agents_command(&mut self, arg: &[&str]) {
        let sub = arg.first().copied().unwrap_or("");
        match sub {
            "" | "list" => {
                let active = if let Some(ref m) = self.active_mode {
                    m.as_str()
                } else if self.plan_mode {
                    "plan"
                } else {
                    "build"
                };
                let mut lines = vec!["Modes:".to_string()];
                let mark_build = if active == "build" { "●" } else { "○" };
                let mark_plan = if active == "plan" { "●" } else { "○" };
                lines.push(format!("{mark_build} {:<16} [rw] Default build & edit mode", "build"));
                lines.push(format!("{mark_plan} {:<16} [ro] Read-only planning mode (artifacts allowed)", "plan"));
                for (name, cfg) in &self.cfg.modes {
                    let mark = if active == name { "●" } else { "○" };
                    let access = if cfg.read_only { "ro" } else { "rw" };
                    let desc = if cfg.description.trim().is_empty() {
                        "(custom mode)"
                    } else {
                        cfg.description.trim()
                    };
                    let mut extra = Vec::new();
                    if !cfg.preload_tools.is_empty() {
                        extra.push(format!("preload:{}", cfg.preload_tools.join(",")));
                    }
                    if !cfg.block_tools.is_empty() {
                        extra.push(format!("block:{}", cfg.block_tools.join(",")));
                    }
                    if let Some(ref c) = cfg.color {
                        extra.push(format!("color:{c}"));
                    }
                    let suffix = if extra.is_empty() {
                        String::new()
                    } else {
                        format!(" ({})", extra.join(" | "))
                    };
                    lines.push(format!("{mark} {:<16} [{access}] {desc}{suffix}", name));
                }
                lines.push(String::new());
                lines.push("Usage: /agents <name> | /agents new [desc] | /agents delete <name> | /agents reload".into());
                let _ = self.tx.send(AgentEvent::SystemNotice(lines.join("\n")));
            }
            "new" | "create" => {
                let desc = arg[1..].join(" ");
                let cfg_path = Config::default_config_path();
                let existing: Vec<String> = self.cfg.modes.keys().cloned().collect();
                let existing_str = if existing.is_empty() {
                    "none".to_string()
                } else {
                    existing.join(", ")
                };
                let user_idea = if desc.trim().is_empty() {
                    "The user wants to design a new custom mode collaboratively. Ask them what the mode should do first.".to_string()
                } else {
                    format!("User's initial idea: {desc}")
                };
                let prompt = format!(
                    "Help the user design and create a new custom fastness mode.\n\
                     {user_idea}\n\n\
                     Rules:\n\
                     - Chat concisely in the user's language (use `ask_user` if helpful) to confirm these fields:\n\
                       1. `name` (lowercase slug, not `build`/`plan`; existing custom modes: {existing_str})\n\
                       2. `description` (short summary)\n\
                       3. `prompt` (ephemeral instructions active while in this mode)\n\
                       4. `read_only` (true = blocks project edits/mutating shell like PLAN mode; false = rw)\n\
                       5. `preload_tools` (optional list of lazy tools to auto-load when entering the mode)\n\
                       6. `block_tools` (optional list of tools to disable in this mode)\n\
                       7. `color` (badge color: `accent`, `reasoning`, `ok`, `warn`, `danger`, `cyan`, `magenta`)\n\
                     - Once confirmed by the user, save the mode under `[modes.<name>]` in `{}`.\n\
                       Use `read_file` first if the config exists and `edit_file` (or `write_file` if it doesn't exist) so you preserve all existing config settings.\n\
                     - After saving, fastness auto-reloads modes from config.toml; remind the user they can switch with `/agents <name>`.\n\
                     - If currently in a read-only mode (like PLAN), chat to finalize the design first, then tell the user to switch to Build (Shift+Tab) to save it.",
                    cfg_path.display()
                );
                if let Err(e) = self.handle_user_turn(prompt).await {
                    let _ = self.tx.send(AgentEvent::Error(e.to_string()));
                }
                let _ = self.tx.send(AgentEvent::TurnFinished);
            }
            "delete" | "rm" | "remove" => {
                let Some(name) = arg.get(1).copied() else {
                    let _ = self.tx.send(AgentEvent::SystemNotice(
                        "Usage: /agents delete <mode-name>".into(),
                    ));
                    return;
                };
                if name == "build" || name == "plan" {
                    let _ = self.tx.send(AgentEvent::Error(
                        format!("Cannot delete built-in mode '{name}'."),
                    ));
                    return;
                }
                if self.cfg.modes.remove(name).is_none() {
                    let _ = self.tx.send(AgentEvent::Error(format!(
                        "Mode '{name}' not found. Run /agents to list modes."
                    )));
                    return;
                }
                let cfg_path = Config::default_config_path();
                if let Err(e) = self.cfg.save_to(&cfg_path) {
                    let _ = self.tx.send(AgentEvent::Error(format!("Failed saving config: {e}")));
                    return;
                }
                if self.active_mode.as_deref() == Some(name) {
                    self.active_mode = None;
                    self.plan_mode = false;
                    self.emit_mode_changed();
                }
                let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                    "Deleted mode '{name}' and saved {}.",
                    cfg_path.display()
                )));
            }
            "reload" => {
                let cfg_path = Config::default_config_path();
                match Config::reload_modes_from_path(&cfg_path) {
                    Ok(modes) => {
                        let count = modes.len();
                        self.cfg.modes = modes;
                        if let Some(ref cur) = self.active_mode {
                            if !self.cfg.modes.contains_key(cur) {
                                self.active_mode = None;
                                self.plan_mode = false;
                                self.emit_mode_changed();
                            }
                        }
                        let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                            "Reloaded {count} custom mode(s) from {}.",
                            cfg_path.display()
                        )));
                    }
                    Err(e) => {
                        let _ = self.tx.send(AgentEvent::Error(format!("reload failed: {e}")));
                    }
                }
            }
            target_mode => {
                let lower = target_mode.to_lowercase();
                if lower == "build" {
                    self.active_mode = None;
                    self.plan_mode = false;
                    self.emit_mode_changed();
                    let _ = self.tx.send(AgentEvent::SystemNotice("Switched to mode: build".into()));
                } else if lower == "plan" {
                    self.active_mode = None;
                    self.plan_mode = true;
                    self.emit_mode_changed();
                    let _ = self.tx.send(AgentEvent::SystemNotice(
                        "Switched to mode: plan (read-only)".into(),
                    ));
                } else if let Some(mode) = self.cfg.modes.get(target_mode).cloned() {
                    self.active_mode = Some(target_mode.to_string());
                    self.plan_mode = mode.read_only;
                    let mut loaded_note = String::new();
                    if !mode.preload_tools.is_empty() {
                        let (loaded, missing) =
                            self.registry.load(&mode.preload_tools, self.turn_number);
                        self.emit_context_update();
                        if !loaded.is_empty() {
                            loaded_note.push_str(&format!(" | preloaded: {}", loaded.join(", ")));
                        }
                        if !missing.is_empty() {
                            loaded_note.push_str(&format!(" | missing: {}", missing.join(", ")));
                        }
                    }
                    self.emit_mode_changed();
                    let access = if mode.read_only { "read-only" } else { "read-write" };
                    let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                        "Switched to mode: {target_mode} ({access}){loaded_note}"
                    )));
                } else {
                    let _ = self.tx.send(AgentEvent::Error(format!(
                        "Unknown mode '{target_mode}'. Run /agents to list modes or /agents new to create one."
                    )));
                }
            }
        }
    }

    async fn run_subagent(&self, task: &str) -> Result<String> {
        let sys = "You are a focused read-only sub-agent. Inspect workspace files using the provided tools and return a concise factual summary.";
        let allowed_names = ["read_file", "search_files", "outline_file", "list_dir"];
        let tools: Vec<_> = self
            .registry
            .entries
            .values()
            .filter(|e| allowed_names.contains(&e.schema.name.as_str()))
            .map(|e| e.schema.clone())
            .collect();
        let mut msgs = vec![Message::user(task.to_string())];
        for _ in 0..4 {
            let res = self
                .llm
                .stream_chat(&self.cfg, sys, &msgs, &tools, |_| {}, |_| {}, |_, _, _| {})
                .await?;
            if res.tool_calls.is_empty() {
                return Ok(if res.content.trim().is_empty() {
                    "(sub-agent returned empty response)".into()
                } else {
                    res.content
                });
            }
            msgs.push(Message::assistant(
                res.content,
                None,
                Some(res.tool_calls.clone()),
            ));
            for tc in res.tool_calls {
                let args: Value = serde_json::from_str(&tc.function.arguments)
                    .unwrap_or_else(|_| serde_json::json!({}));
                let out = match tc.function.name.as_str() {
                    "read_file" => read_file(&args, &self.cwd).unwrap_or_else(|e| format!("Error: {e}")),
                    "search_files" => search_files(&args, &self.cwd).unwrap_or_else(|e| format!("Error: {e}")),
                    "outline_file" => outline_file(&args, &self.cwd).unwrap_or_else(|e| format!("Error: {e}")),
                    "list_dir" => list_dir(&args, &self.cwd).unwrap_or_else(|e| format!("Error: {e}")),
                    other => format!("Error: tool '{other}' is not available to read-only sub-agent"),
                };
                let (compact, _) = spill_or_truncate(&out, 3000, &self.session.id, &format!("sub_{}", tc.id));
                msgs.push(Message::tool(tc.id, tc.function.name, compact));
            }
        }
        Ok("(sub-agent reached 4-step limit; summarize what you need more specifically)".into())
    }

    async fn maybe_auto_compact(&mut self) {
        let idx = self.registry.lazy_index_line(&self.skills);
        let bd = compute_token_breakdown(
            &self.registry.core_schemas(),
            &self.registry.loaded_lazy_schemas(),
            &idx,
            self.rules_pointer.as_deref(),
            &self.history,
            self.last_prompt_tokens,
        );
        let threshold =
            (self.cfg.max_context_tokens as f32 * self.cfg.compact_threshold_ratio) as usize;
        if bd.display_total() > threshold && self.history.len() > 6 {
            let _ = self.compact_history().await;
        }
    }

    async fn compact_history(&mut self) -> Result<String> {
        if self.history.len() <= 4 {
            return Ok("History too short to compact.".into());
        }
        let keep_recent = 4usize.min(self.history.len());
        let split_at = self.history.len() - keep_recent;
        let older = &self.history[..split_at];
        let mut transcript = String::new();
        for m in older {
            let role = match m.role {
                Role::User => "User",
                Role::Assistant => "Assistant",
                Role::Tool => "Tool",
                Role::System => "System",
            };
            transcript.push_str(&format!("{role}: {}\n", short_preview(&m.content, 400)));
        }
        let summary = self.llm.summarize(&self.cfg, &transcript).await?;
        let mut new_history = vec![Message::system(format!("Conversation summary:\n{summary}"))];
        new_history.extend(self.history[split_at..].iter().cloned());
        self.history = new_history;
        let _ = self.session.rewrite_all(&self.history);
        let unloaded = self.registry.unload_all_lazy();
        self.last_prompt_tokens = None;
        self.emit_context_update();
        Ok(format!(
            "Compacted history ({split_at} msgs summarized, {unloaded} lazy tools unloaded)."
        ))
    }

    async fn handle_slash(&mut self, raw: &str) {
        let mut parts = raw.trim().split_whitespace();
        let cmd = parts.next().unwrap_or("");
        let arg: Vec<&str> = parts.collect();

        match cmd {
            "/help" => {
                let help = "\
Commands:
  /help            Show this help
  /tools           List active & lazy tools
  /load <names>    Manually load lazy tool(s) or skill(s)
  /unload <names>  Unload lazy tool(s) (or `all`)
  /skills          List discovered skills
  /use <skill>     Load a skill into context
  /agents [cmd]    List/switch modes (`new`, `delete`, `reload`)
  /plan <task>     Create a plan artifact in temp (keeps repo clean)
  /artifact        Review artifacts (Open / Accept / Decline)
  /diff            Full-screen git diff viewer (0 LLM tokens)
  /status          Show git status --short (0 LLM tokens)
  /copy [code]     Copy last AI reply or code block to clipboard
  /ps              Background processes & live logs
  /image <p> [q]   Send an image to vision model (or use @file.png)
  /queue           Manage queued messages
  /find <text>     Search & jump in chat history
  /settings        Model settings (effort, temp, top_p, max_tokens)
  /undo            Rewind last chat turn & revert its file edits
  /compact         Summarize old turns & unload lazy tools
  /auto            Toggle ASK / AUTO mode
  /model [name]    Pick model (auto-fetch /models) or switch directly
  /provider        Choose/add provider & fetch /models
  /profile <name>  Switch named config profile
  /mcp             Show MCP server statuses
  /sessions        Pick a previous session to resume
  /resume [id]     Resume session (`latest` or ID, or open picker)
  /new / /clear    Start a fresh session
  !<cmd>           Quick shell escape (0 LLM tokens)
  @<path>          Attach file context with Tab autocomplete";
                let _ = self.tx.send(AgentEvent::SystemNotice(help.into()));
            }
            "/auto" => {
                self.auto_mode = !self.auto_mode;
                let _ = self.tx.send(AgentEvent::AutoModeChanged(self.auto_mode));
            }
            "/image" => {
                if let Some((path_tok, rest)) = arg.split_first() {
                    let prompt = if rest.is_empty() {
                        format!("@{path_tok} Describe this image.")
                    } else {
                        format!("@{path_tok} {}", rest.join(" "))
                    };
                    if let Err(e) = self.handle_user_turn(prompt).await {
                        let _ = self.tx.send(AgentEvent::Error(e.to_string()));
                    }
                    self.emit_git_status();
                    let _ = self.tx.send(AgentEvent::TurnFinished);
                } else {
                    let _ = self.tx.send(AgentEvent::SystemNotice(
                        "Usage: /image <path.png> [question] — or just mention @path.png in any message.".into(),
                    ));
                }
            }
            "/undo" => match self.undo.rewind_last_turn() {
                Ok(Some((hlen, preview, file_actions))) => {
                    let target = hlen.min(self.history.len());
                    self.history.truncate(target);
                    let _ = self.session.rewrite_all(&self.history);
                    self.last_prompt_tokens = None;
                    let _ = self.tx.send(AgentEvent::SessionLoaded {
                        session_id: self.session.id.clone(),
                        cwd: None,
                        messages: self.history.clone(),
                    });
                    self.emit_context_update();
                    let mut note = format!("Rewound turn: \"{preview}\"");
                    if file_actions.is_empty() {
                        note.push_str("\n(no file edits in that turn)");
                    } else {
                        for a in file_actions {
                            note.push_str(&format!("\n  - {a}"));
                        }
                    }
                    let _ = self.tx.send(AgentEvent::SystemNotice(note));
                }
                Ok(None) => {
                    if let Some(pos) = self.history.iter().rposition(|m| m.role == Role::User) {
                        let preview: String = self.history[pos]
                            .content
                            .chars()
                            .take(60)
                            .collect();
                        self.history.truncate(pos);
                        let _ = self.session.rewrite_all(&self.history);
                        self.last_prompt_tokens = None;
                        let _ = self.tx.send(AgentEvent::SessionLoaded {
                            session_id: self.session.id.clone(),
                            cwd: None,
                            messages: self.history.clone(),
                        });
                        self.emit_context_update();
                        let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                            "Rewound turn: \"{preview}\"\n(no recorded file checkpoints for this turn)"
                        )));
                    } else {
                        let _ = self
                            .tx
                            .send(AgentEvent::SystemNotice("Nothing to undo.".into()));
                    }
                }
                Err(e) => {
                    let _ = self.tx.send(AgentEvent::Error(format!("undo failed: {e}")));
                }
            },
            "/compact" => match self.compact_history().await {
                Ok(msg) => {
                    let _ = self.tx.send(AgentEvent::SystemNotice(msg));
                }
                Err(e) => {
                    let _ = self
                        .tx
                        .send(AgentEvent::Error(format!("compact failed: {e}")));
                }
            },
            "/tools" => {
                let mut lines = Vec::new();
                for item in self.registry.list_items() {
                    let mark = if item.active { "●" } else { "○" };
                    lines.push(format!("{mark} {:<24} [{}] {}", item.name, item.group, item.hint));
                }
                let _ = self.tx.send(AgentEvent::SystemNotice(lines.join("\n")));
            }
            "/load" => {
                let names: Vec<String> = arg.iter().map(|s| s.to_string()).collect();
                let (loaded, missing) = self.registry.load(&names, self.turn_number);
                self.emit_context_update();
                let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                    "Loaded: {:?} | Missing: {:?}",
                    loaded, missing
                )));
            }
            "/unload" => {
                if arg.first().copied() == Some("all") {
                    let n = self.registry.unload_all_lazy();
                    self.emit_context_update();
                    let _ = self
                        .tx
                        .send(AgentEvent::SystemNotice(format!("Unloaded {n} lazy tools.")));
                } else {
                    let names: Vec<String> = arg.iter().map(|s| s.to_string()).collect();
                    let unloaded = self.registry.unload(&names);
                    self.emit_context_update();
                    let _ = self
                        .tx
                        .send(AgentEvent::SystemNotice(format!("Unloaded: {:?}", unloaded)));
                }
            }
            "/agents" => {
                self.handle_agents_command(&arg).await;
            }
            "/plan" => {
                let task = arg.join(" ");
                let plan_dir = Config::artifacts_dir().join(&self.session.id);
                let _ = std::fs::create_dir_all(&plan_dir);
                let plan_path = plan_dir.join("plan.md");
                if task.trim().is_empty() {
                    let _ = self.tx.send(AgentEvent::SystemNotice(
                        "Usage: /plan <what you want to build or change>".into(),
                    ));
                } else {
                    let prompt = format!(
                        "Create a concise, detailed implementation plan for the task below.\n\
                         IMPORTANT: Save the plan to `{}` using write_file (OUTSIDE the project repo — do NOT create plan files in the repo, and do NOT modify project code yet).\n\
                         After saving the plan, tell the user to run /artifact to Open, Accept, or Decline.\n\n\
                         Task: {task}",
                        plan_path.display()
                    );
                    if let Err(e) = self.handle_user_turn(prompt).await {
                        let _ = self.tx.send(AgentEvent::Error(e.to_string()));
                    }
                    let _ = self.tx.send(AgentEvent::TurnFinished);
                }
            }
            "/use" => {
                if arg.is_empty() {
                    let _ = self.tx.send(AgentEvent::SystemNotice(
                        "Usage: /use <skill-name> (see /skills)".into(),
                    ));
                } else {
                    let name = arg[0];
                    if let Some(sk) = self.skills.iter_mut().find(|s| s.name == name) {
                        sk.loaded = true;
                        let body = format!("# Skill: {}\n{}", sk.name, sk.body);
                        let msg = Message::system(body);
                        let _ = self.session.append(&msg);
                        self.history.push(msg);
                        self.emit_context_update();
                        let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                            "Skill '{name}' loaded into active context."
                        )));
                    } else {
                        let _ = self.tx.send(AgentEvent::Error(format!(
                            "Skill '{name}' not found. Type /skills to list installed skills."
                        )));
                    }
                }
            }
            "/diff" => {
                let Some(repo) = find_git_repo(&self.cwd) else {
                    let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                        "Not a git repository in {} (or its direct subfolders).",
                        self.cwd.display()
                    )));
                    return;
                };
                let cmd = if repo == self.cwd {
                    "git --no-pager diff".to_string()
                } else {
                    format!("git -C '{}' --no-pager diff", repo.display())
                };
                let args = serde_json::json!({ "command": cmd });
                match run_shell(&args, &self.cwd).await {
                    Ok((out, _ok)) => {
                        let files = parse_git_diff_files(&out);
                        if files.is_empty() {
                            let _ = self.tx.send(AgentEvent::SystemNotice(
                                "(working tree clean — no unstaged diff)".to_string(),
                            ));
                        } else {
                            let _ = self.tx.send(AgentEvent::DiffViewerReady {
                                repo_path: repo.to_string_lossy().to_string(),
                                files,
                            });
                        }
                    }
                    Err(e) => {
                        let _ = self.tx.send(AgentEvent::Error(format!("git diff failed: {e}")));
                    }
                }
            }
            "/status" => {
                let Some(repo) = find_git_repo(&self.cwd) else {
                    let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                        "Not a git repository in {} (or its direct subfolders).",
                        self.cwd.display()
                    )));
                    return;
                };
                let cmd = if repo == self.cwd {
                    "git --no-pager status --short".to_string()
                } else {
                    format!("git -C '{}' --no-pager status --short", repo.display())
                };
                let args = serde_json::json!({ "command": cmd });
                match run_shell(&args, &self.cwd).await {
                    Ok((out, ok)) => {
                        let body = if out.trim().is_empty() || out.contains("exit code: 0") {
                            "(clean working tree)".to_string()
                        } else {
                            out
                        };
                        let _ = self.tx.send(AgentEvent::ShellEscapeOutput {
                            command: cmd,
                            output: body,
                            success: ok,
                        });
                    }
                    Err(e) => {
                        let _ = self.tx.send(AgentEvent::Error(format!("git status failed: {e}")));
                    }
                }
            }
            "/skills" => {
                if self.skills.is_empty() {
                    let _ = self.tx.send(AgentEvent::SystemNotice(
                        "No skills found in .fastness/skills/, .agents/skills/, ~/.config/fastness/skills/, or ~/.agents/skills/".into(),
                    ));
                } else {
                    let mut lines = vec![format!(
                        "Installed skills ({} total — use /load <name> to activate):",
                        self.skills.len()
                    )];
                    for s in &self.skills {
                        let mark = if s.loaded { "●" } else { "○" };
                        let desc = short_preview(&s.description, 68);
                        lines.push(format!("{mark} {:<24} — {desc}", s.name));
                    }
                    let _ = self.tx.send(AgentEvent::SystemNotice(lines.join("\n")));
                }
            }
            "/provider" | "/providers" => {
                self.emit_providers_loaded();
                let prov_name = self
                    .cfg
                    .active_provider
                    .clone()
                    .unwrap_or_else(|| "default".to_string());
                self.spawn_fetch_models(
                    prov_name,
                    self.cfg.base_url.clone(),
                    self.cfg.api_key.clone(),
                );
            }
            "/model" => {
                if let Some(m) = arg.first() {
                    self.cfg.model = (*m).to_string();
                    self.cfg.active_profile = None;
                    let _ = self.cfg.save_to(&Config::default_config_path());
                    let _ = self.tx.send(AgentEvent::ModelChanged {
                        model: self.cfg.model.clone(),
                        profile: self.cfg.active_provider.clone(),
                        base_url: self.cfg.base_url.clone(),
                    });
                    let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                        "Model set to {}",
                        self.cfg.model
                    )));
                } else {
                    self.emit_providers_loaded();
                    let prov_name = self
                        .cfg
                        .active_provider
                        .clone()
                        .unwrap_or_else(|| "default".to_string());
                    self.spawn_fetch_models(
                        prov_name,
                        self.cfg.base_url.clone(),
                        self.cfg.api_key.clone(),
                    );
                }
            }
            "/profile" => {
                if let Some(name) = arg.first() {
                    match self.cfg.apply_profile(name) {
                        Ok(()) => {
                            let _ = self.tx.send(AgentEvent::ModelChanged {
                                model: self.cfg.model.clone(),
                                profile: Some((*name).to_string()),
                                base_url: self.cfg.base_url.clone(),
                            });
                            let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                                "Switched to profile '{name}' ({})",
                                self.cfg.model
                            )));
                        }
                        Err(e) => {
                            let _ = self.tx.send(AgentEvent::Error(e.to_string()));
                        }
                    }
                } else if self.cfg.profiles.is_empty() {
                    let _ = self.tx.send(AgentEvent::SystemNotice(
                        "No profiles defined in config.toml ([profiles.<name>]).".into(),
                    ));
                } else {
                    let names: Vec<String> = self.cfg.profiles.keys().cloned().collect();
                    let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                        "Profiles: {}",
                        names.join(", ")
                    )));
                }
            }
            "/mcp" => {
                if self.mcp.statuses.is_empty() {
                    let _ = self.tx.send(AgentEvent::SystemNotice(
                        "No MCP servers configured ([mcp_servers.<name>] in config.toml).".into(),
                    ));
                } else {
                    let lines: Vec<String> = self
                        .mcp
                        .statuses
                        .iter()
                        .map(|s| match &s.error {
                            None => format!(
                                "● {} ({}) — {} lazy tools",
                                s.name, s.transport, s.tool_count
                            ),
                            Some(e) => format!("✗ {} ({}) — {}", s.name, s.transport, e),
                        })
                        .collect();
                    let _ = self.tx.send(AgentEvent::SystemNotice(lines.join("\n")));
                }
            }
            "/clear" | "/new" => {
                self.history.clear();
                self.last_prompt_tokens = None;
                self.undo.clear();
                self.registry.unload_all_lazy();
                if let Ok(store) = SessionStore::new_session_in(Some(self.cwd.clone())) {
                    self.session = store;
                }
                let _ = self.tx.send(AgentEvent::SessionCleared {
                    session_id: self.session.id.clone(),
                });
                self.emit_context_update();
            }
            "/resume" => {
                let target = arg.first().copied().unwrap_or("latest");
                match SessionStore::open_existing(target) {
                    Ok((store, msgs)) => {
                        let restored_cwd = store.cwd.clone().filter(|p| p.is_dir());
                        if let Some(ref new_cwd) = restored_cwd {
                            self.cwd = new_cwd.clone();
                            self.skills = discover_skills(&self.cwd);
                            self.rules_pointer = detect_project_rules_pointer(&self.cwd);
                        }
                        self.session = store;
                        self.history = msgs.clone();
                        self.last_prompt_tokens = None;
                        self.undo.clear();
                        let _ = self.tx.send(AgentEvent::SessionLoaded {
                            session_id: self.session.id.clone(),
                            cwd: restored_cwd.map(|p| p.to_string_lossy().to_string()),
                            messages: msgs,
                        });
                        self.emit_context_update();
                    }
                    Err(e) => {
                        let _ = self.tx.send(AgentEvent::Error(e.to_string()));
                    }
                }
            }
            _ => {
                if let Some(skill_name) = cmd.strip_prefix('/') {
                    if let Some(idx) = self.skills.iter().position(|s| s.name == skill_name) {
                        let already = self.skills[idx].loaded;
                        if !already {
                            self.skills[idx].loaded = true;
                            let body = format!(
                                "# Skill: {}\n{}",
                                self.skills[idx].name, self.skills[idx].body
                            );
                            let msg = Message::system(body);
                            let _ = self.session.append(&msg);
                            self.history.push(msg);
                            self.emit_context_update();
                        }
                        if arg.is_empty() {
                            let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                                "Skill '{skill_name}' {} — ready to use!",
                                if already { "already active" } else { "loaded" }
                            )));
                        } else {
                            let prompt = arg.join(" ");
                            if let Err(e) = self.handle_user_turn(prompt).await {
                                let _ = self.tx.send(AgentEvent::Error(e.to_string()));
                            }
                            let _ = self.tx.send(AgentEvent::TurnFinished);
                        }
                        return;
                    }
                }
                let _ = self.tx.send(AgentEvent::SystemNotice(format!(
                    "Unknown command '{cmd}'. Type /help."
                )));
            }
        }
    }
}

/// Format tool arguments into a concise, human-readable line (no raw JSON noise).
fn format_tool_args_human(name: &str, args: &Value) -> String {
    let s = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("");
    let raw = match name {
        "shell" => format!("$ {}", s("command")),
        "read_file" => {
            let path = s("path");
            let start = args.get("start_line").and_then(|v| v.as_u64());
            let end = args.get("end_line").and_then(|v| v.as_u64());
            match (start, end) {
                (Some(a), Some(b)) => format!("{path} (L{a}–{b})"),
                (Some(a), None) => format!("{path} (L{a}+)"),
                _ => path.to_string(),
            }
        }
        "write_file" => {
            let bytes = s("content").len();
            format!("{} ({bytes} bytes)", s("path"))
        }
        "edit_file" => format!("patch {}", s("path")),
        "search_files" => {
            let path = s("path");
            if path.is_empty() {
                format!("\"{}\"", s("query"))
            } else {
                format!("\"{}\" in {path}", s("query"))
            }
        }
        "web_search" => format!("\"{}\"", s("query")),
        "web_fetch" | "browser_open" => s("url").to_string(),
        "browser_click" => format!("click {}", s("selector")),
        "browser_type" => format!("type \"{}\" → {}", short_preview(s("text"), 24), s("selector")),
        "browser_eval" => short_preview(s("js"), 72),
        "load_tools" => args
            .get("names")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default(),
        _ => short_preview(&args.to_string(), 80),
    };
    short_preview(&raw, 96)
}

/// Preserve newlines for readable tool output previews inside tool cards.
fn format_tool_output_preview(text: &str, max_lines: usize, max_line_chars: usize) -> String {
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        return String::new();
    }
    let mut out: Vec<String> = lines
        .iter()
        .take(max_lines)
        .map(|l| {
            let t = l.trim_end();
            if t.chars().count() > max_line_chars {
                let mut s: String = t.chars().take(max_line_chars - 1).collect();
                s.push('…');
                s
            } else {
                t.to_string()
            }
        })
        .collect();
    let hidden = lines.len().saturating_sub(max_lines);
    if hidden > 0 {
        out.push(format!("… ({hidden} more lines)"));
    }
    out.join("\n")
}

fn extract_file_mention_candidates(text: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    let mut chars = text.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        let mut has_at = false;
        if c == '@' {
            has_at = true;
            chars.next();
        }
        let mut token = String::new();
        match chars.peek().copied() {
            Some(q @ ('"' | '\'')) => {
                chars.next();
                while let Some(ch) = chars.next() {
                    if ch == q {
                        break;
                    }
                    token.push(ch);
                }
            }
            Some(_) => {
                while let Some(&ch) = chars.peek() {
                    if ch == '\\' {
                        chars.next();
                        if let Some(escaped) = chars.next() {
                            token.push(escaped);
                        }
                    } else if ch.is_whitespace() {
                        break;
                    } else {
                        token.push(ch);
                        chars.next();
                    }
                }
            }
            None => {}
        }
        let clean = token.trim_end_matches(|c: char| matches!(c, ',' | ';' | ')' | ']' | '?' | '!'));
        if !clean.is_empty() {
            out.push((clean.to_string(), has_at));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_candidates_handles_quoted_paths_with_spaces() {
        let input = r#""/home/faiqsr/Pictures/Screenshots/Screenshot From 2026-12-31 03-56-27.png" itu gambar apa?"#;
        let candidates = extract_file_mention_candidates(input);
        assert_eq!(
            candidates[0],
            (
                "/home/faiqsr/Pictures/Screenshots/Screenshot From 2026-12-31 03-56-27.png"
                    .to_string(),
                false
            )
        );
    }

    #[test]
    fn extract_candidates_handles_at_quoted_and_escaped_paths() {
        let input = r#"@"dir with spaces/a.png" /tmp/my\ photo.jpg @src/main.rs,"#;
        let candidates = extract_file_mention_candidates(input);
        assert_eq!(
            candidates,
            vec![
                ("dir with spaces/a.png".to_string(), true),
                ("/tmp/my photo.jpg".to_string(), false),
                ("src/main.rs".to_string(), true),
            ]
        );
    }
}
