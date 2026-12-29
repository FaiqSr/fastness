pub mod markdown;
pub mod theme;

use crate::config::Config;
use crate::session::{SessionInfo, SessionStore};
use crate::tools::fs_extra::list_workspace_files;
use crate::types::{
    AgentEvent, ApprovalDecision, ApprovalRequest, AskUserRequest, McpServerStatus, Message,
    ProviderSummary, Role, SkillSummary, TokenBreakdown, ToolCard, ToolCardStatus, ToolListItem,
    UiCommand, UsageStats,
};
use crate::ui::markdown::render_markdown;
use crate::ui::theme::Theme;
use anyhow::Result;
use crossterm::event::{
    DisableMouseCapture, EnableMouseCapture, Event, EventStream, KeyCode, KeyEvent, KeyModifiers,
    KeyboardEnhancementFlags, MouseButton, MouseEventKind, PopKeyboardEnhancementFlags,
    PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use futures_util::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Gauge, List, ListItem, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use std::collections::{HashSet, VecDeque};
use std::io;
use std::path::PathBuf;
use std::time::Duration;
use tokio::sync::mpsc;

const PROVIDER_PRESETS: &[(&str, &str, &str)] = &[
    ("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    ("openai", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    ("deepseek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    ("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    (
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
    ),
    ("ollama", "http://localhost:11434/v1", ""),
    ("lmstudio", "http://localhost:1234/v1", ""),
    ("custom", "", ""),
];

#[derive(Debug, Clone, PartialEq, Eq)]
enum ProviderTab {
    Providers,
    Models,
    AddForm,
}

#[derive(Debug, Clone)]
struct ProviderModalState {
    tab: ProviderTab,
    active_provider: Option<String>,
    providers: Vec<ProviderSummary>,
    current_base_url: String,
    current_model: String,
    prov_idx: usize,
    models_provider: String,
    models_base_url: String,
    models: Vec<String>,
    models_loading: bool,
    models_error: Option<String>,
    model_filter: String,
    model_idx: usize,
    preset_idx: usize,
    add_field: usize,
    add_name: String,
    add_base_url: String,
    add_api_key: String,
    add_api_key_env: String,
}

impl ProviderModalState {
    fn filtered_models(&self) -> Vec<&str> {
        let q = self.model_filter.trim().to_lowercase();
        if q.is_empty() {
            self.models.iter().map(|s| s.as_str()).collect()
        } else {
            self.models
                .iter()
                .filter(|m| m.to_lowercase().contains(&q))
                .map(|s| s.as_str())
                .collect()
        }
    }

    fn apply_preset(&mut self) {
        let (name, url, env) = PROVIDER_PRESETS[self.preset_idx % PROVIDER_PRESETS.len()];
        if name != "custom" {
            self.add_name = name.to_string();
            self.add_base_url = url.to_string();
            self.add_api_key_env = env.to_string();
        }
    }
}

#[derive(Debug, Clone)]
enum ChatItem {
    User(String),
    Assistant {
        content: String,
        reasoning: Option<String>,
    },
    Tool(ToolCard),
    ShellEscape {
        command: String,
        output: String,
        success: bool,
    },
    Notice(String),
    Error(String),
}

const SLASH_COMMANDS: &[(&str, &str, bool)] = &[
    ("/help", "Show all commands & shortcuts", false),
    ("/tools", "List active & lazy tools", false),
    ("/load", "Load lazy tool(s) or skill(s)", true),
    ("/unload", "Unload lazy tool(s) or `all`", true),
    ("/skills", "List discovered skills", false),
    ("/use", "Load a skill into context", true),
    ("/plan", "Create a plan in temp (keeps repo clean)", true),
    ("/artifact", "Review artifacts (Open / Accept / Decline)", false),
    ("/diff", "Show colored git diff (0 LLM tokens)", false),
    ("/status", "Show git status --short (0 LLM tokens)", false),
    ("/queue", "Manage queued prompts (steer / delete)", false),
    ("/find", "Search & jump in chat history", true),
    ("/undo", "Revert last write_file / edit_file", false),
    ("/compact", "Summarize history & unload lazy tools", false),
    ("/auto", "Toggle ASK / AUTO mode", false),
    ("/model", "Pick model (auto-fetch /models) or pass name", false),
    ("/provider", "Choose/add provider & fetch /models", false),
    ("/profile", "Switch named config profile", true),
    ("/settings", "Model settings (effort, temp, top_p, max_tokens)", false),
    ("/mcp", "Show MCP server statuses", false),
    ("/sessions", "Pick a previous session to resume", false),
    ("/resume", "Resume latest session (or pass ID)", false),
    ("/inspector", "Toggle right Inspector panel", false),
    ("/think", "Expand / collapse reasoning blocks", false),
    ("/new", "Start a fresh session", false),
    ("/clear", "Clear chat & start a fresh session", false),
    ("/quit", "Exit fastness", false),
];

struct SetupState {
    base_url: String,
    api_key: String,
    model: String,
    field: usize, // 0=base_url, 1=api_key, 2=model
}

#[derive(Debug, Clone)]
struct SettingsState {
    model: String,
    reasoning_effort: String, // "" = default, or "low"|"medium"|"high"
    temperature: String,
    top_p: String,
    max_tokens: String,
    lazy_unload_turns: String,
    spill_threshold_chars: String,
    field: usize,
}

impl SettingsState {
    fn from_config(cfg: &Config) -> Self {
        Self {
            model: cfg.model.clone(),
            reasoning_effort: cfg.reasoning_effort.clone().unwrap_or_default(),
            temperature: cfg.temperature.map(|v| format!("{v:.2}")).unwrap_or_default(),
            top_p: cfg.top_p.map(|v| format!("{v:.2}")).unwrap_or_default(),
            max_tokens: cfg.max_tokens.map(|v| v.to_string()).unwrap_or_default(),
            lazy_unload_turns: cfg.lazy_unload_turns.to_string(),
            spill_threshold_chars: cfg.spill_threshold_chars.to_string(),
            field: 1,
        }
    }

    fn field_mut(&mut self, idx: usize) -> &mut String {
        match idx {
            0 => &mut self.model,
            1 => &mut self.reasoning_effort,
            2 => &mut self.temperature,
            3 => &mut self.top_p,
            4 => &mut self.max_tokens,
            5 => &mut self.lazy_unload_turns,
            _ => &mut self.spill_threshold_chars,
        }
    }
}

pub struct App {
    pub cwd: PathBuf,
    pub model: String,
    pub profile: Option<String>,
    pub base_url: String,
    pub max_context_tokens: usize,
    pub session_id: String,
    pub session_title: Option<String>,
    pub auto_mode: bool,
    pub plan_mode: bool,
    pub show_inspector: bool,
    pub expand_thinking: bool,
    pub expand_tools: bool,
    expanded_cards: HashSet<String>,
    card_hitboxes: Vec<(usize, usize, String)>, // (visual_start, visual_end, card_id)
    chat_rect: Rect,
    pub busy: bool,
    pub spinner_tick: usize,
    cursor_tick: usize,

    items: Vec<ChatItem>,
    cached_lines: Vec<Option<Vec<Line<'static>>>>,
    cached_expand_thinking: bool,
    cached_expand_tools: bool,
    cached_width: usize,
    stream_buf: String,
    reasoning_buf: String,
    generating_tool: Option<(String, usize)>,
    scroll_offset: u16,
    max_scroll: u16,
    auto_scroll: bool,

    input: String,
    cursor_pos: usize,
    input_history: Vec<String>,
    history_idx: Option<usize>,
    queued_prompts: VecDeque<String>,

    // @file autocomplete
    completions: Vec<String>,
    completion_idx: usize,

    // live / slash command popup
    slash_idx: usize,
    slash_dismissed: bool,

    // Inspector data
    breakdown: TokenBreakdown,
    usage: UsageStats,
    tools: Vec<ToolListItem>,
    skills: Vec<SkillSummary>,
    mcp_statuses: Vec<McpServerStatus>,

    // Overlays
    approval: Option<ApprovalRequest>,
    ask_user: Option<(AskUserRequest, usize, bool, String)>, // (req, selected_idx, typing_other, custom_text)
    setup: Option<SetupState>,
    settings_saved: SettingsState,
    settings_modal: Option<SettingsState>,
    provider_modal: Option<ProviderModalState>,
    sessions_picker: Option<(Vec<SessionInfo>, usize)>,
    queue_modal: Option<usize>,
    artifacts: Vec<(String, String)>, // (title, full_path)
    artifact_modal: Option<usize>,
    artifact_viewer: Option<(String, String, u16)>, // (title, content, scroll)

    cmd_tx: mpsc::UnboundedSender<UiCommand>,
    evt_rx: mpsc::UnboundedReceiver<AgentEvent>,
    should_quit: bool,
}

impl App {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cwd: PathBuf,
        cfg: &Config,
        session_id: String,
        initial_history: Vec<Message>,
        auto_mode: bool,
        cmd_tx: mpsc::UnboundedSender<UiCommand>,
        evt_rx: mpsc::UnboundedReceiver<AgentEvent>,
    ) -> Self {
        let mut items = Vec::new();
        for m in initial_history {
            match m.role {
                Role::User => items.push(ChatItem::User(m.content)),
                Role::Assistant => {
                    if !m.content.is_empty() || m.reasoning.is_some() {
                        items.push(ChatItem::Assistant {
                            content: m.content,
                            reasoning: m.reasoning,
                        });
                    }
                }
                _ => {}
            }
        }

        let setup = if cfg.needs_setup() {
            Some(SetupState {
                base_url: cfg.base_url.clone(),
                api_key: cfg.api_key.clone(),
                model: cfg.model.clone(),
                field: 1, // focus API key
            })
        } else {
            None
        };

        Self {
            cwd,
            model: cfg.model.clone(),
            profile: cfg.active_profile.clone(),
            base_url: cfg.base_url.clone(),
            max_context_tokens: cfg.max_context_tokens,
            session_id,
            session_title: None,
            auto_mode,
            plan_mode: false,
            show_inspector: true,
            expand_thinking: true,
            expand_tools: false,
            expanded_cards: HashSet::new(),
            card_hitboxes: Vec::new(),
            chat_rect: Rect::default(),
            busy: false,
            spinner_tick: 0,
            cursor_tick: 0,
            items,
            cached_lines: Vec::new(),
            cached_expand_thinking: true,
            cached_expand_tools: false,
            cached_width: 0,
            stream_buf: String::new(),
            reasoning_buf: String::new(),
            generating_tool: None,
            scroll_offset: 0,
            max_scroll: 0,
            auto_scroll: true,
            input: String::new(),
            cursor_pos: 0,
            input_history: Vec::new(),
            history_idx: None,
            queued_prompts: VecDeque::new(),
            completions: Vec::new(),
            completion_idx: 0,
            slash_idx: 0,
            slash_dismissed: false,
            breakdown: TokenBreakdown::default(),
            usage: UsageStats::default(),
            tools: Vec::new(),
            skills: Vec::new(),
            mcp_statuses: Vec::new(),
            approval: None,
            ask_user: None,
            setup,
            settings_saved: SettingsState::from_config(cfg),
            settings_modal: None,
            provider_modal: None,
            sessions_picker: None,
            queue_modal: None,
            artifacts: Vec::new(),
            artifact_modal: None,
            artifact_viewer: None,
            cmd_tx,
            evt_rx,
            should_quit: false,
        }
    }

    pub async fn run(&mut self) -> Result<()> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
        let _ = execute!(
            stdout,
            PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
        );
        let backend = CrosstermBackend::new(stdout);
        let mut terminal = Terminal::new(backend)?;

        // Restore terminal on panic
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let _ = disable_raw_mode();
            let _ = execute!(
                io::stdout(),
                PopKeyboardEnhancementFlags,
                DisableMouseCapture,
                LeaveAlternateScreen
            );
            default_hook(info);
        }));

        let mut events = EventStream::new();
        let mut tick = tokio::time::interval(Duration::from_millis(80));
        let mut needs_redraw = true;

        while !self.should_quit {
            if needs_redraw {
                terminal.draw(|f| self.render(f))?;
                needs_redraw = false;
            }

            tokio::select! {
                _ = tick.tick() => {
                    let prev_blink = (self.cursor_tick / 6) % 2;
                    self.cursor_tick = self.cursor_tick.wrapping_add(1);
                    let next_blink = (self.cursor_tick / 6) % 2;
                    if prev_blink != next_blink {
                        needs_redraw = true;
                    }
                    if self.busy {
                        self.spinner_tick = self.spinner_tick.wrapping_add(1);
                        needs_redraw = true;
                    }
                }
                Some(Ok(evt)) = events.next() => {
                    match evt {
                        Event::Key(key) => {
                            self.handle_key(key);
                            needs_redraw = true;
                        }
                        Event::Mouse(mouse) => match mouse.kind {
                            MouseEventKind::ScrollUp => {
                                if let Some((_list, idx)) = self.sessions_picker.as_mut() {
                                    *idx = idx.saturating_sub(1);
                                } else if let Some(pm) = self.provider_modal.as_mut() {
                                    match pm.tab {
                                        ProviderTab::Providers => pm.prov_idx = pm.prov_idx.saturating_sub(1),
                                        ProviderTab::Models => pm.model_idx = pm.model_idx.saturating_sub(1),
                                        ProviderTab::AddForm => {}
                                    }
                                } else {
                                    self.auto_scroll = false;
                                    self.scroll_offset = self.scroll_offset.saturating_sub(3);
                                }
                                needs_redraw = true;
                            }
                            MouseEventKind::ScrollDown => {
                                if let Some((list, idx)) = self.sessions_picker.as_mut() {
                                    if *idx + 1 < list.len() {
                                        *idx += 1;
                                    }
                                } else if let Some(pm) = self.provider_modal.as_mut() {
                                    match pm.tab {
                                        ProviderTab::Providers => {
                                            let max_i = pm.providers.len(); // +1 for "+ Add provider"
                                            if pm.prov_idx < max_i {
                                                pm.prov_idx += 1;
                                            }
                                        }
                                        ProviderTab::Models => {
                                            let len = pm.filtered_models().len();
                                            if pm.model_idx + 1 < len {
                                                pm.model_idx += 1;
                                            }
                                        }
                                        ProviderTab::AddForm => {}
                                    }
                                } else {
                                    self.scroll_offset =
                                        self.scroll_offset.saturating_add(3).min(self.max_scroll);
                                    if self.scroll_offset >= self.max_scroll {
                                        self.auto_scroll = true;
                                    }
                                }
                                needs_redraw = true;
                            }
                            MouseEventKind::Down(MouseButton::Left) => {
                                // Click top-right area of header bar to toggle sidebar
                                if mouse.row == 0 && mouse.column >= self.chat_rect.x + self.chat_rect.width.saturating_sub(14) {
                                    self.show_inspector = !self.show_inspector;
                                    needs_redraw = true;
                                    continue;
                                }
                                let r = self.chat_rect;
                                if mouse.column >= r.x
                                    && mouse.column < r.x + r.width
                                    && mouse.row > r.y
                                    && mouse.row < r.y + r.height.saturating_sub(1)
                                {
                                    let rel_y = (mouse.row - r.y - 1) as usize;
                                    let target_row = self.scroll_offset as usize + rel_y;
                                    if let Some((_, _, cid)) = self
                                        .card_hitboxes
                                        .iter()
                                        .find(|(s, e, _)| target_row >= *s && target_row < *e)
                                        .cloned()
                                    {
                                        if !self.expanded_cards.remove(&cid) {
                                            self.expanded_cards.insert(cid.clone());
                                        }
                                        // Invalidate only that card's cached lines
                                        if let Some((idx, _)) = self
                                            .items
                                            .iter()
                                            .enumerate()
                                            .find(|(_, it)| matches!(it, ChatItem::Tool(c) if c.id == cid))
                                        {
                                            if let Some(slot) = self.cached_lines.get_mut(idx) {
                                                *slot = None;
                                            }
                                        }
                                        needs_redraw = true;
                                    }
                                }
                            }
                            _ => {}
                        },
                        Event::Resize(_, _) => {
                            needs_redraw = true;
                        }
                        _ => {}
                    }
                }
                Some(agent_evt) = self.evt_rx.recv() => {
                    self.handle_agent_event(agent_evt);
                    // Drain any already-queued deltas/events so we redraw once per batch instead of lagging behind the server.
                    while let Ok(more) = self.evt_rx.try_recv() {
                        self.handle_agent_event(more);
                    }
                    needs_redraw = true;
                }
            }
        }

        disable_raw_mode()?;
        let _ = execute!(terminal.backend_mut(), PopKeyboardEnhancementFlags);
        execute!(
            terminal.backend_mut(),
            DisableMouseCapture,
            LeaveAlternateScreen
        )?;
        terminal.show_cursor()?;
        Ok(())
    }

    fn handle_agent_event(&mut self, evt: AgentEvent) {
        match evt {
            AgentEvent::TurnStarted => {
                self.busy = true;
                self.stream_buf.clear();
                self.reasoning_buf.clear();
                self.generating_tool = None;
                self.auto_scroll = true;
            }
            AgentEvent::StreamDelta(d) => {
                self.stream_buf.push_str(&d);
            }
            AgentEvent::ReasoningDelta(d) => {
                self.reasoning_buf.push_str(&d);
            }
            AgentEvent::ToolCallGenerating { name, args_len } => {
                self.generating_tool = Some((name, args_len));
            }
            AgentEvent::AssistantMessageComplete {
                content,
                reasoning,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                elapsed_ms,
            } => {
                self.stream_buf.clear();
                self.reasoning_buf.clear();
                self.generating_tool = None;
                if !content.is_empty() || reasoning.is_some() {
                    self.items.push(ChatItem::Assistant { content, reasoning });
                }
                if let (Some(pt), Some(ct)) = (prompt_tokens, completion_tokens) {
                    let cached = cached_tokens.unwrap_or(0);
                    let cache_part = if cached > 0 {
                        format!(" (cache {})", format_k(cached as usize))
                    } else {
                        String::new()
                    };
                    let tps_part = if elapsed_ms > 0 && ct > 0 {
                        let tps = ct as f64 / (elapsed_ms as f64 / 1000.0);
                        format!(" · {tps:.1} t/s")
                    } else {
                        String::new()
                    };
                    self.items.push(ChatItem::Notice(format!(
                        "↳ tokens: {} in{cache_part} · {} out{tps_part}",
                        format_k(pt as usize),
                        format_k(ct as usize),
                    )));
                }
            }
            AgentEvent::ToolStarted {
                id,
                name,
                args_preview,
            } => {
                self.items.push(ChatItem::Tool(ToolCard {
                    id,
                    name,
                    args_preview,
                    status: ToolCardStatus::Running,
                    output_preview: String::new(),
                    full_output: String::new(),
                    spilled_path: None,
                    elapsed_ms: 0,
                }));
            }
            AgentEvent::ToolFinished {
                id,
                status,
                output_preview,
                full_output,
                spilled_path,
                elapsed_ms,
                ..
            } => {
                if let Some((idx, ChatItem::Tool(card))) = self
                    .items
                    .iter_mut()
                    .enumerate()
                    .rev()
                    .find(|(_, it)| matches!(it, ChatItem::Tool(c) if c.id == id))
                {
                    card.status = status;
                    card.output_preview = output_preview;
                    card.full_output = full_output;
                    card.spilled_path = spilled_path;
                    card.elapsed_ms = elapsed_ms;
                    if let Some(slot) = self.cached_lines.get_mut(idx) {
                        *slot = None;
                    }
                }
            }
            AgentEvent::ApprovalNeeded(req) => {
                self.approval = Some(req);
            }
            AgentEvent::AskUserNeeded(req) => {
                self.ask_user = Some((req, 0, false, String::new()));
            }
            AgentEvent::ContextUpdated {
                breakdown,
                usage,
                active_tools,
                skills,
            } => {
                self.breakdown = breakdown;
                self.usage = usage;
                self.tools = active_tools;
                self.skills = skills;
            }
            AgentEvent::McpStatusUpdated(statuses) => {
                self.mcp_statuses = statuses;
            }
            AgentEvent::ArtifactReady { path, title } => {
                if !self.artifacts.iter().any(|(_, p)| p == &path) {
                    self.artifacts.push((title.clone(), path.clone()));
                }
                self.items.push(ChatItem::Notice(format!(
                    "Artifact ready: {title} — run /artifact to Open, Accept, or Decline"
                )));
            }
            AgentEvent::SystemNotice(msg) => {
                self.items.push(ChatItem::Notice(msg));
            }
            AgentEvent::Error(msg) => {
                self.items.push(ChatItem::Error(msg));
            }
            AgentEvent::TurnFinished => {
                self.busy = false;
                self.stream_buf.clear();
                self.reasoning_buf.clear();
                self.generating_tool = None;
                if let Some(next) = self.queued_prompts.pop_front() {
                    self.items.push(ChatItem::User(next.clone()));
                    self.auto_scroll = true;
                    let _ = self.cmd_tx.send(UiCommand::SendPrompt(next));
                }
            }
            AgentEvent::AutoModeChanged(v) => {
                self.auto_mode = v;
            }
            AgentEvent::PlanModeChanged(v) => {
                self.plan_mode = v;
            }
            AgentEvent::ModelChanged {
                model,
                profile,
                base_url,
            } => {
                self.model = model;
                self.profile = profile;
                self.base_url = base_url;
            }
            AgentEvent::ProvidersLoaded {
                active,
                providers,
                current_base_url,
                current_model,
            } => {
                let prov_name = active.clone().unwrap_or_else(|| "default".to_string());
                if let Some(pm) = self.provider_modal.as_mut() {
                    pm.active_provider = active;
                    pm.providers = providers;
                    pm.current_base_url = current_base_url;
                    pm.current_model = current_model;
                    pm.models_provider = prov_name;
                    pm.models_base_url = self.base_url.clone();
                    pm.models_loading = true;
                    pm.models_error = None;
                } else {
                    let selected = active
                        .as_ref()
                        .and_then(|a| providers.iter().position(|p| &p.name == a))
                        .unwrap_or(0);
                    self.provider_modal = Some(ProviderModalState {
                        tab: ProviderTab::Providers,
                        active_provider: active,
                        providers,
                        current_base_url: current_base_url.clone(),
                        current_model,
                        prov_idx: selected,
                        models_provider: prov_name,
                        models_base_url: current_base_url,
                        models: Vec::new(),
                        models_loading: true,
                        models_error: None,
                        model_filter: String::new(),
                        model_idx: 0,
                        preset_idx: 0,
                        add_field: 0,
                        add_name: "openrouter".to_string(),
                        add_base_url: "https://openrouter.ai/api/v1".to_string(),
                        add_api_key: String::new(),
                        add_api_key_env: "OPENROUTER_API_KEY".to_string(),
                    });
                }
            }
            AgentEvent::ModelsFetched {
                provider,
                base_url,
                models,
                error,
            } => {
                if let Some(pm) = self.provider_modal.as_mut() {
                    pm.models_provider = provider;
                    pm.models_base_url = base_url;
                    pm.models_loading = false;
                    pm.models_error = error;
                    pm.models = models;
                    pm.model_idx = pm
                        .models
                        .iter()
                        .position(|m| m == &pm.current_model)
                        .unwrap_or(0);
                }
            }
            AgentEvent::SessionLoaded {
                session_id,
                cwd,
                messages,
            } => {
                self.session_id = session_id;
                if let Some(ref new_cwd) = cwd {
                    self.cwd = PathBuf::from(new_cwd);
                }
                self.items.clear();
                self.cached_lines.clear();
                for m in messages {
                    match m.role {
                        Role::User => self.items.push(ChatItem::User(m.content)),
                        Role::Assistant => {
                            if !m.content.is_empty() || m.reasoning.is_some() {
                                self.items.push(ChatItem::Assistant {
                                    content: m.content,
                                    reasoning: m.reasoning,
                                });
                            }
                        }
                        _ => {}
                    }
                }
                let cwd_note = match cwd {
                    Some(c) => format!(" (cwd: {c})"),
                    None => String::new(),
                };
                self.items.push(ChatItem::Notice(format!(
                    "Resumed session {}{cwd_note}",
                    self.session_id
                )));
            }
            AgentEvent::SessionCleared { session_id } => {
                self.session_id = session_id;
                self.session_title = None;
                self.items.clear();
                self.cached_lines.clear();
                self.expanded_cards.clear();
                self.card_hitboxes.clear();
                self.artifacts.clear();
                self.queued_prompts.clear();
                self.stream_buf.clear();
                self.reasoning_buf.clear();
                self.generating_tool = None;
                self.scroll_offset = 0;
                self.max_scroll = 0;
                self.auto_scroll = true;
                self.items
                    .push(ChatItem::Notice(format!("Started fresh session {}", self.session_id)));
            }
            AgentEvent::SessionTitleUpdated(title) => {
                self.session_title = Some(title);
            }
            AgentEvent::ShellEscapeOutput {
                command,
                output,
                success,
            } => {
                self.items.push(ChatItem::ShellEscape {
                    command,
                    output,
                    success,
                });
            }
        }
    }

    fn handle_key(&mut self, key: KeyEvent) {
        self.cursor_tick = 0;
        // Global quit
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.should_quit = true;
            return;
        }

        // Toggle right Inspector sidebar (Ctrl+B, standard shortcut alongside Tab & /inspector)
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('b') {
            self.show_inspector = !self.show_inspector;
            return;
        }

        // Toggle thinking blocks
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('t') {
            self.expand_thinking = !self.expand_thinking;
            return;
        }

        // Toggle expand/collapse all tool call outputs
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('o') {
            self.expand_tools = !self.expand_tools;
            return;
        }

        // Steer (inject input or next queued prompt right after current tool/step finishes, without killing work)
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('f') {
            if self.busy {
                let text = std::mem::take(&mut self.input);
                let trimmed = text.trim().to_string();
                let target = if !trimmed.is_empty() {
                    self.input_history.push(trimmed.clone());
                    self.history_idx = None;
                    Some(trimmed)
                } else {
                    self.queued_prompts.pop_front()
                };
                if let Some(msg) = target {
                    self.items.push(ChatItem::User(msg.clone()));
                    self.items.push(ChatItem::Notice(
                        "Steer sent — will enter after current step/tool finishes.".into(),
                    ));
                    let _ = self.cmd_tx.send(UiCommand::SteerPrompt(msg));
                }
            }
            return;
        }

        // 1. Setup modal takes priority
        if self.setup.is_some() {
            self.handle_setup_key(key);
            return;
        }

        // 1b. /settings overlay
        if self.settings_modal.is_some() {
            self.handle_settings_key(key);
            return;
        }

        // 1c. /provider / /model overlay
        if self.provider_modal.is_some() {
            self.handle_provider_key(key);
            return;
        }

        // 2. Approval modal takes priority
        if self.approval.is_some() {
            self.handle_approval_key(key);
            return;
        }

        // 2b. Interactive ask_user dock
        if self.ask_user.is_some() {
            self.handle_ask_user_key(key);
            return;
        }

        // 3. Sessions picker overlay
        if self.sessions_picker.is_some() {
            self.handle_sessions_key(key);
            return;
        }

        // 3b. Queue manager overlay
        if self.queue_modal.is_some() {
            self.handle_queue_key(key);
            return;
        }

        // 3c. Artifact viewer / review modal
        if self.artifact_viewer.is_some() {
            self.handle_artifact_viewer_key(key);
            return;
        }
        if self.artifact_modal.is_some() {
            self.handle_artifact_modal_key(key);
            return;
        }

        // 4. @file autocomplete navigation
        if !self.completions.is_empty() {
            match key.code {
                KeyCode::Esc => {
                    self.completions.clear();
                    return;
                }
                KeyCode::Up => {
                    self.completion_idx = self.completion_idx.saturating_sub(1);
                    return;
                }
                KeyCode::Down => {
                    if self.completion_idx + 1 < self.completions.len() {
                        self.completion_idx += 1;
                    }
                    return;
                }
                KeyCode::Tab | KeyCode::Enter => {
                    if let Some(chosen) = self.completions.get(self.completion_idx).cloned() {
                        self.apply_mention_completion(&chosen);
                    }
                    self.completions.clear();
                    return;
                }
                _ => {}
            }
        }

        // 5. Live /use <skill> popup navigation
        let skill_matches = self.filtered_skill_commands();
        if !skill_matches.is_empty() {
            match key.code {
                KeyCode::Esc => {
                    self.slash_dismissed = true;
                    return;
                }
                KeyCode::Up => {
                    self.slash_idx = self.slash_idx.saturating_sub(1);
                    return;
                }
                KeyCode::Down => {
                    if self.slash_idx + 1 < skill_matches.len() {
                        self.slash_idx += 1;
                    }
                    return;
                }
                KeyCode::Tab => {
                    if let Some(sk) = skill_matches.get(self.slash_idx) {
                        self.input = format!("/use {}", sk.name);
                        self.cursor_pos = self.input.len();
                        self.slash_idx = 0;
                    }
                    return;
                }
                KeyCode::Enter if !key.modifiers.contains(KeyModifiers::ALT) => {
                    if let Some(sk) = skill_matches.get(self.slash_idx) {
                        self.input = format!("/use {}", sk.name);
                        self.cursor_pos = self.input.len();
                        self.slash_idx = 0;
                        self.submit_input();
                        return;
                    }
                }
                _ => {}
            }
        }

        // 6. Live / slash command popup navigation
        let slash_matches = self.filtered_slash_commands();
        if !slash_matches.is_empty() {
            match key.code {
                KeyCode::Esc => {
                    self.slash_dismissed = true;
                    return;
                }
                KeyCode::Up => {
                    self.slash_idx = self.slash_idx.saturating_sub(1);
                    return;
                }
                KeyCode::Down => {
                    if self.slash_idx + 1 < slash_matches.len() {
                        self.slash_idx += 1;
                    }
                    return;
                }
                KeyCode::Tab => {
                    if let Some((cmd, _, takes_arg)) = slash_matches.get(self.slash_idx) {
                        self.input = if *takes_arg {
                            format!("{cmd} ")
                        } else {
                            cmd.clone()
                        };
                        self.cursor_pos = self.input.len();
                        self.slash_idx = 0;
                    }
                    return;
                }
                KeyCode::Enter if !key.modifiers.contains(KeyModifiers::ALT) => {
                    if let Some((cmd, _, takes_arg)) = slash_matches.get(self.slash_idx) {
                        if *takes_arg {
                            self.input = format!("{cmd} ");
                            self.cursor_pos = self.input.len();
                            self.slash_idx = 0;
                        } else {
                            self.input = cmd.clone();
                            self.cursor_pos = self.input.len();
                            self.slash_idx = 0;
                            self.submit_input();
                        }
                        return;
                    }
                }
                _ => {}
            }
        }

        match key.code {
            KeyCode::BackTab => {
                let _ = self.cmd_tx.send(UiCommand::TogglePlanMode);
            }
            KeyCode::Esc => {
                if self.busy {
                    let _ = self.cmd_tx.send(UiCommand::CancelTurn);
                }
            }
            KeyCode::Tab => {
                if let Some(prefix) = self.current_at_mention_prefix() {
                    let matches = list_workspace_files(&self.cwd, &prefix, 10);
                    if matches.len() == 1 {
                        self.apply_mention_completion(&matches[0]);
                    } else if !matches.is_empty() {
                        self.completions = matches;
                        self.completion_idx = 0;
                    }
                } else {
                    self.show_inspector = !self.show_inspector;
                }
            }
            KeyCode::PageUp => {
                self.auto_scroll = false;
                self.scroll_offset = self.scroll_offset.saturating_sub(8);
            }
            KeyCode::PageDown => {
                self.scroll_offset =
                    self.scroll_offset.saturating_add(8).min(self.max_scroll);
                if self.scroll_offset >= self.max_scroll {
                    self.auto_scroll = true;
                }
            }
            KeyCode::Left => {
                if key.modifiers.contains(KeyModifiers::CONTROL) {
                    self.cursor_pos = self.prev_word_boundary();
                } else {
                    self.cursor_pos = self.prev_char_boundary();
                }
            }
            KeyCode::Right => {
                if key.modifiers.contains(KeyModifiers::CONTROL) {
                    self.cursor_pos = self.next_word_boundary();
                } else {
                    self.cursor_pos = self.next_char_boundary();
                }
            }
            KeyCode::Home => {
                self.cursor_pos = self.current_line_start();
            }
            KeyCode::End => {
                self.cursor_pos = self.current_line_end();
            }
            KeyCode::Char('a') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.cursor_pos = self.current_line_start();
            }
            KeyCode::Char('e') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.cursor_pos = self.current_line_end();
            }
            KeyCode::Char('w') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let start = self.prev_word_boundary();
                self.input.drain(start..self.cursor_pos);
                self.cursor_pos = start;
                self.slash_dismissed = false;
                self.slash_idx = 0;
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let start = self.current_line_start();
                self.input.drain(start..self.cursor_pos);
                self.cursor_pos = start;
                self.slash_dismissed = false;
                self.slash_idx = 0;
            }
            KeyCode::Char('k') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let end = self.current_line_end();
                self.input.drain(self.cursor_pos..end);
                self.slash_dismissed = false;
                self.slash_idx = 0;
            }
            KeyCode::Up => {
                if let Some(idx) = self.history_idx {
                    if idx > 0 {
                        self.history_idx = Some(idx - 1);
                        self.input = self.input_history[idx - 1].clone();
                        self.cursor_pos = self.input.len();
                    }
                } else if !self.input_history.is_empty() {
                    let idx = self.input_history.len() - 1;
                    self.history_idx = Some(idx);
                    self.input = self.input_history[idx].clone();
                    self.cursor_pos = self.input.len();
                }
            }
            KeyCode::Down => {
                if let Some(idx) = self.history_idx {
                    if idx + 1 < self.input_history.len() {
                        self.history_idx = Some(idx + 1);
                        self.input = self.input_history[idx + 1].clone();
                        self.cursor_pos = self.input.len();
                    } else {
                        self.history_idx = None;
                        self.input.clear();
                        self.cursor_pos = 0;
                    }
                }
            }
            KeyCode::Enter => {
                if key.modifiers.contains(KeyModifiers::SHIFT)
                    || key.modifiers.contains(KeyModifiers::ALT)
                {
                    self.input.insert(self.cursor_pos, '\n');
                    self.cursor_pos += 1;
                } else {
                    self.submit_input();
                }
            }
            KeyCode::Backspace => {
                if self.cursor_pos > 0 {
                    let prev = self.prev_char_boundary();
                    self.input.drain(prev..self.cursor_pos);
                    self.cursor_pos = prev;
                }
                self.slash_dismissed = false;
                self.slash_idx = 0;
            }
            KeyCode::Delete => {
                if self.cursor_pos < self.input.len() {
                    let next = self.next_char_boundary();
                    self.input.drain(self.cursor_pos..next);
                }
                self.slash_dismissed = false;
                self.slash_idx = 0;
            }
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.input.insert(self.cursor_pos, c);
                self.cursor_pos += c.len_utf8();
                self.slash_dismissed = false;
                self.slash_idx = 0;
            }
            _ => {}
        }
    }

    fn handle_setup_key(&mut self, key: KeyEvent) {
        let Some(state) = self.setup.as_mut() else {
            return;
        };
        match key.code {
            KeyCode::Esc => {
                self.setup = None;
            }
            KeyCode::Tab | KeyCode::Down => {
                state.field = (state.field + 1) % 3;
            }
            KeyCode::BackTab | KeyCode::Up => {
                state.field = (state.field + 2) % 3;
            }
            KeyCode::Enter => {
                let base_url = state.base_url.clone();
                let api_key = state.api_key.clone();
                let model = state.model.clone();
                self.setup = None;
                let _ = self.cmd_tx.send(UiCommand::UpdateConfig {
                    base_url,
                    api_key,
                    model,
                });
            }
            KeyCode::Backspace => match state.field {
                0 => {
                    state.base_url.pop();
                }
                1 => {
                    state.api_key.pop();
                }
                _ => {
                    state.model.pop();
                }
            },
            KeyCode::Char(c) => match state.field {
                0 => state.base_url.push(c),
                1 => state.api_key.push(c),
                _ => state.model.push(c),
            },
            _ => {}
        }
    }

    fn handle_settings_key(&mut self, key: KeyEvent) {
        const NUM_FIELDS: usize = 7;
        let Some(state) = self.settings_modal.as_mut() else {
            return;
        };
        match key.code {
            KeyCode::Esc => {
                self.settings_modal = None;
            }
            KeyCode::Tab | KeyCode::Down => {
                state.field = (state.field + 1) % NUM_FIELDS;
            }
            KeyCode::BackTab | KeyCode::Up => {
                state.field = (state.field + NUM_FIELDS - 1) % NUM_FIELDS;
            }
            KeyCode::Left | KeyCode::Right => {
                let forward = key.code == KeyCode::Right;
                match state.field {
                    1 => {
                        let choices = ["", "low", "medium", "high"];
                        let cur = choices
                            .iter()
                            .position(|c| *c == state.reasoning_effort.trim())
                            .unwrap_or(0);
                        let next = if forward {
                            (cur + 1) % choices.len()
                        } else {
                            (cur + choices.len() - 1) % choices.len()
                        };
                        state.reasoning_effort = choices[next].to_string();
                    }
                    2 => {
                        let cur = state.temperature.trim().parse::<f32>().unwrap_or(0.7);
                        let delta = if forward { 0.1 } else { -0.1 };
                        let next = (cur + delta).clamp(0.0, 2.0);
                        state.temperature = format!("{next:.2}");
                    }
                    3 => {
                        let cur = state.top_p.trim().parse::<f32>().unwrap_or(1.0);
                        let delta = if forward { 0.05 } else { -0.05 };
                        let next = (cur + delta).clamp(0.05, 1.0);
                        state.top_p = format!("{next:.2}");
                    }
                    5 => {
                        let cur = state.lazy_unload_turns.trim().parse::<i32>().unwrap_or(4);
                        let delta = if forward { 1 } else { -1 };
                        state.lazy_unload_turns = (cur + delta).clamp(0, 50).to_string();
                    }
                    _ => {}
                }
            }
            KeyCode::Backspace => {
                state.field_mut(state.field).pop();
            }
            KeyCode::Char(c) => {
                state.field_mut(state.field).push(c);
            }
            KeyCode::Enter => {
                let st = state.clone();
                self.settings_saved = st.clone();
                self.settings_modal = None;
                let temperature = st.temperature.trim().parse::<f32>().ok().map(|v| v.clamp(0.0, 2.0));
                let top_p = st.top_p.trim().parse::<f32>().ok().map(|v| v.clamp(0.0, 1.0));
                let max_tokens = st.max_tokens.trim().parse::<u32>().ok().filter(|v| *v > 0);
                let reasoning_effort = {
                    let s = st.reasoning_effort.trim().to_lowercase();
                    if s.is_empty() || s == "default" {
                        None
                    } else {
                        Some(s)
                    }
                };
                let lazy_unload_turns = st.lazy_unload_turns.trim().parse::<usize>().unwrap_or(4);
                let spill_threshold_chars = st
                    .spill_threshold_chars
                    .trim()
                    .parse::<usize>()
                    .unwrap_or(6000);
                let _ = self.cmd_tx.send(UiCommand::UpdateModelSettings {
                    model: st.model,
                    temperature,
                    top_p,
                    max_tokens,
                    reasoning_effort,
                    lazy_unload_turns,
                    spill_threshold_chars,
                });
            }
            _ => {}
        }
    }

    fn handle_ask_user_key(&mut self, key: KeyEvent) {
        let Some((req, idx, typing_other, custom)) = self.ask_user.as_mut() else {
            return;
        };
        let total = req.options.len() + 1; // last option = Other (custom answer)
        if *typing_other {
            match key.code {
                KeyCode::Esc => {
                    *typing_other = false;
                }
                KeyCode::Enter => {
                    let id = req.id.clone();
                    let answer = custom.trim().to_string();
                    self.ask_user = None;
                    let _ = self.cmd_tx.send(UiCommand::AskUserResponse {
                        id,
                        answer: if answer.is_empty() {
                            "(empty)".to_string()
                        } else {
                            answer
                        },
                    });
                }
                KeyCode::Backspace => {
                    custom.pop();
                }
                KeyCode::Char(c) => {
                    custom.push(c);
                }
                _ => {}
            }
            return;
        }

        match key.code {
            KeyCode::Esc => {
                let id = req.id.clone();
                self.ask_user = None;
                let _ = self.cmd_tx.send(UiCommand::AskUserResponse {
                    id,
                    answer: "(skipped)".to_string(),
                });
            }
            KeyCode::Up => {
                *idx = idx.saturating_sub(1);
            }
            KeyCode::Down => {
                if *idx + 1 < total {
                    *idx += 1;
                }
            }
            KeyCode::Enter => {
                if *idx == req.options.len() {
                    *typing_other = true;
                } else if let Some(chosen) = req.options.get(*idx).cloned() {
                    let id = req.id.clone();
                    self.ask_user = None;
                    let _ = self
                        .cmd_tx
                        .send(UiCommand::AskUserResponse { id, answer: chosen });
                }
            }
            KeyCode::Char(d) if d.is_ascii_digit() => {
                if let Some(num) = d.to_digit(10) {
                    let pick = num.saturating_sub(1) as usize;
                    if num >= 1 && pick < req.options.len() {
                        let id = req.id.clone();
                        let chosen = req.options[pick].clone();
                        self.ask_user = None;
                        let _ = self
                            .cmd_tx
                            .send(UiCommand::AskUserResponse { id, answer: chosen });
                    }
                }
            }
            _ => {}
        }
    }

    fn handle_approval_key(&mut self, key: KeyEvent) {
        let Some(req) = self.approval.as_ref() else {
            return;
        };
        let decision = match key.code {
            KeyCode::Char('y') | KeyCode::Char('Y') => Some(ApprovalDecision::AllowOnce),
            KeyCode::Char('a') | KeyCode::Char('A') => {
                if req.danger_reason.is_some() {
                    Some(ApprovalDecision::AllowOnce) // dangerous commands never auto-allow for session
                } else {
                    Some(ApprovalDecision::AllowSession)
                }
            }
            KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => Some(ApprovalDecision::Deny),
            _ => None,
        };
        if let Some(d) = decision {
            let id = req.id.clone();
            self.approval = None;
            let _ = self.cmd_tx.send(UiCommand::ApprovalResponse { id, decision: d });
        }
    }

    fn handle_artifact_modal_key(&mut self, key: KeyEvent) {
        let Some(idx) = self.artifact_modal.as_mut() else {
            return;
        };
        if self.artifacts.is_empty() {
            self.artifact_modal = None;
            return;
        }
        match key.code {
            KeyCode::Esc => {
                self.artifact_modal = None;
            }
            KeyCode::Up => {
                *idx = idx.saturating_sub(1);
            }
            KeyCode::Down => {
                if *idx + 1 < self.artifacts.len() {
                    *idx += 1;
                }
            }
            KeyCode::Char('o') | KeyCode::Char('O') | KeyCode::Enter => {
                let pick = (*idx).min(self.artifacts.len() - 1);
                let (title, path) = self.artifacts[pick].clone();
                match std::fs::read_to_string(&path) {
                    Ok(content) => {
                        self.artifact_modal = None;
                        self.artifact_viewer = Some((title, content, 0));
                    }
                    Err(e) => {
                        self.artifact_modal = None;
                        self.items.push(ChatItem::Error(format!(
                            "Failed opening artifact {path}: {e}"
                        )));
                    }
                }
            }
            KeyCode::Char('a') | KeyCode::Char('A') => {
                let pick = (*idx).min(self.artifacts.len() - 1);
                let (title, path) = self.artifacts[pick].clone();
                self.artifact_modal = None;
                if self.plan_mode {
                    self.plan_mode = false;
                    let _ = self.cmd_tx.send(UiCommand::TogglePlanMode);
                }
                let msg = format!("Plan approved ({title} at {path}). Proceed with implementation.");
                self.items.push(ChatItem::User(format!("Approved plan: {title}")));
                let _ = self.cmd_tx.send(UiCommand::SendPrompt(msg));
            }
            KeyCode::Char('d') | KeyCode::Char('D') => {
                let pick = (*idx).min(self.artifacts.len() - 1);
                let (title, path) = self.artifacts[pick].clone();
                self.artifact_modal = None;
                let msg = format!("Plan declined ({title} at {path}). Do NOT implement yet; wait for my feedback or revise the plan.");
                self.items.push(ChatItem::Notice(format!(
                    "Declined plan: {title}. Type your feedback below to revise."
                )));
                let _ = self.cmd_tx.send(UiCommand::SendPrompt(msg));
            }
            _ => {}
        }
    }

    fn handle_artifact_viewer_key(&mut self, key: KeyEvent) {
        let Some((title, _content, scroll)) = self.artifact_viewer.as_mut() else {
            return;
        };
        let title_owned = title.clone();
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => {
                self.artifact_viewer = None;
            }
            KeyCode::Up | KeyCode::Char('k') => {
                *scroll = scroll.saturating_sub(2);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                *scroll = scroll.saturating_add(2);
            }
            KeyCode::PageUp => {
                *scroll = scroll.saturating_sub(10);
            }
            KeyCode::PageDown => {
                *scroll = scroll.saturating_add(10);
            }
            KeyCode::Char('a') | KeyCode::Char('A') => {
                let path = self
                    .artifacts
                    .iter()
                    .find(|(t, _)| t == &title_owned)
                    .map(|(_, p)| p.clone())
                    .unwrap_or_default();
                self.artifact_viewer = None;
                if self.plan_mode {
                    self.plan_mode = false;
                    let _ = self.cmd_tx.send(UiCommand::TogglePlanMode);
                }
                let msg = format!(
                    "Plan approved ({title_owned} at {path}). Proceed with implementation."
                );
                self.items
                    .push(ChatItem::User(format!("Approved plan: {title_owned}")));
                let _ = self.cmd_tx.send(UiCommand::SendPrompt(msg));
            }
            KeyCode::Char('d') | KeyCode::Char('D') => {
                let path = self
                    .artifacts
                    .iter()
                    .find(|(t, _)| t == &title_owned)
                    .map(|(_, p)| p.clone())
                    .unwrap_or_default();
                self.artifact_viewer = None;
                let msg = format!(
                    "Plan declined ({title_owned} at {path}). Do NOT implement yet; wait for my feedback or revise the plan."
                );
                self.items.push(ChatItem::Notice(format!(
                    "Declined plan: {title_owned}. Type your feedback below to revise."
                )));
                let _ = self.cmd_tx.send(UiCommand::SendPrompt(msg));
            }
            _ => {}
        }
    }

    fn handle_queue_key(&mut self, key: KeyEvent) {
        let Some(idx) = self.queue_modal.as_mut() else {
            return;
        };
        if self.queued_prompts.is_empty() {
            self.queue_modal = None;
            return;
        }
        match key.code {
            KeyCode::Esc => {
                self.queue_modal = None;
            }
            KeyCode::Up => {
                *idx = idx.saturating_sub(1);
            }
            KeyCode::Down => {
                if *idx + 1 < self.queued_prompts.len() {
                    *idx += 1;
                }
            }
            KeyCode::Char('d') | KeyCode::Delete => {
                let remove_i = (*idx).min(self.queued_prompts.len().saturating_sub(1));
                self.queued_prompts.remove(remove_i);
                if self.queued_prompts.is_empty() {
                    self.queue_modal = None;
                } else {
                    *idx = remove_i.min(self.queued_prompts.len() - 1);
                }
            }
            KeyCode::Char('s') | KeyCode::Enter => {
                let pick_i = (*idx).min(self.queued_prompts.len().saturating_sub(1));
                if let Some(msg) = self.queued_prompts.remove(pick_i) {
                    self.items.push(ChatItem::User(msg.clone()));
                    if self.busy {
                        self.items.push(ChatItem::Notice(
                            "Steer sent — will enter after current step/tool finishes.".into(),
                        ));
                        let _ = self.cmd_tx.send(UiCommand::SteerPrompt(msg));
                    } else {
                        let _ = self.cmd_tx.send(UiCommand::SendPrompt(msg));
                    }
                }
                self.queue_modal = None;
            }
            _ => {}
        }
    }

    fn handle_provider_key(&mut self, key: KeyEvent) {
        let Some(pm) = self.provider_modal.as_mut() else {
            return;
        };
        match pm.tab {
            ProviderTab::Providers => {
                let total_rows = pm.providers.len() + 1; // last row = "+ Add provider"
                match key.code {
                    KeyCode::Esc => {
                        self.provider_modal = None;
                    }
                    KeyCode::Tab | KeyCode::Right => {
                        pm.tab = ProviderTab::Models;
                    }
                    KeyCode::Up => {
                        pm.prov_idx = pm.prov_idx.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if pm.prov_idx + 1 < total_rows {
                            pm.prov_idx += 1;
                        }
                    }
                    KeyCode::Char('a') => {
                        pm.tab = ProviderTab::AddForm;
                        pm.add_field = 0;
                    }
                    KeyCode::Enter => {
                        if pm.prov_idx == pm.providers.len() {
                            pm.tab = ProviderTab::AddForm;
                            pm.add_field = 0;
                        } else if let Some(p) = pm.providers.get(pm.prov_idx).cloned() {
                            pm.models.clear();
                            pm.models_loading = true;
                            pm.models_error = None;
                            pm.model_filter.clear();
                            pm.model_idx = 0;
                            pm.models_provider = p.name.clone();
                            pm.models_base_url = p.base_url.clone();
                            pm.tab = ProviderTab::Models;
                            let _ = self.cmd_tx.send(UiCommand::SelectProvider(p.name));
                        }
                    }
                    _ => {}
                }
            }
            ProviderTab::Models => match key.code {
                KeyCode::Esc => {
                    self.provider_modal = None;
                }
                KeyCode::Tab | KeyCode::Left => {
                    pm.tab = ProviderTab::Providers;
                }
                KeyCode::Up => {
                    pm.model_idx = pm.model_idx.saturating_sub(1);
                }
                KeyCode::Down => {
                    let len = pm.filtered_models().len();
                    if pm.model_idx + 1 < len {
                        pm.model_idx += 1;
                    }
                }
                KeyCode::Char('r') if pm.model_filter.is_empty() => {
                    pm.models_loading = true;
                    pm.models_error = None;
                    let _ = self.cmd_tx.send(UiCommand::FetchModels {
                        provider: pm.models_provider.clone(),
                        base_url: pm.models_base_url.clone(),
                        api_key: String::new(),
                    });
                }
                KeyCode::Char('r') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    pm.models_loading = true;
                    pm.models_error = None;
                    let _ = self.cmd_tx.send(UiCommand::FetchModels {
                        provider: pm.models_provider.clone(),
                        base_url: pm.models_base_url.clone(),
                        api_key: String::new(),
                    });
                }
                KeyCode::Backspace => {
                    pm.model_filter.pop();
                    pm.model_idx = 0;
                }
                KeyCode::Char(c)
                    if !key.modifiers.contains(KeyModifiers::CONTROL)
                        && !key.modifiers.contains(KeyModifiers::ALT) =>
                {
                    pm.model_filter.push(c);
                    pm.model_idx = 0;
                }
                KeyCode::Enter => {
                    let filtered = pm.filtered_models();
                    let chosen = filtered
                        .get(pm.model_idx)
                        .map(|s| (*s).to_string())
                        .or_else(|| {
                            let f = pm.model_filter.trim();
                            if f.is_empty() {
                                None
                            } else {
                                Some(f.to_string())
                            }
                        });
                    if let Some(model) = chosen {
                        let provider = if pm.active_provider.is_some()
                            || pm.providers.iter().any(|p| p.name == pm.models_provider)
                        {
                            Some(pm.models_provider.clone())
                        } else {
                            None
                        };
                        self.provider_modal = None;
                        let _ = self
                            .cmd_tx
                            .send(UiCommand::SelectModel { provider, model });
                    }
                }
                _ => {}
            },
            ProviderTab::AddForm => match key.code {
                KeyCode::Esc => {
                    pm.tab = ProviderTab::Providers;
                }
                KeyCode::Tab | KeyCode::Down => {
                    pm.add_field = (pm.add_field + 1) % 5;
                }
                KeyCode::BackTab | KeyCode::Up => {
                    pm.add_field = (pm.add_field + 4) % 5;
                }
                KeyCode::Left if pm.add_field == 0 => {
                    pm.preset_idx =
                        (pm.preset_idx + PROVIDER_PRESETS.len() - 1) % PROVIDER_PRESETS.len();
                    pm.apply_preset();
                }
                KeyCode::Right if pm.add_field == 0 => {
                    pm.preset_idx = (pm.preset_idx + 1) % PROVIDER_PRESETS.len();
                    pm.apply_preset();
                }
                KeyCode::Backspace => match pm.add_field {
                    1 => {
                        pm.add_name.pop();
                    }
                    2 => {
                        pm.add_base_url.pop();
                    }
                    3 => {
                        pm.add_api_key.pop();
                    }
                    4 => {
                        pm.add_api_key_env.pop();
                    }
                    _ => {}
                },
                KeyCode::Char(c)
                    if !key.modifiers.contains(KeyModifiers::CONTROL)
                        && !key.modifiers.contains(KeyModifiers::ALT) =>
                {
                    match pm.add_field {
                        1 => pm.add_name.push(c),
                        2 => pm.add_base_url.push(c),
                        3 => pm.add_api_key.push(c),
                        4 => pm.add_api_key_env.push(c),
                        _ => {}
                    }
                }
                KeyCode::Enter => {
                    let name = pm.add_name.trim().to_string();
                    let base_url = pm.add_base_url.trim().to_string();
                    if !name.is_empty() && !base_url.is_empty() {
                        let api_key = pm.add_api_key.trim().to_string();
                        let api_key_env = {
                            let e = pm.add_api_key_env.trim();
                            if e.is_empty() {
                                None
                            } else {
                                Some(e.to_string())
                            }
                        };
                        pm.models.clear();
                        pm.models_loading = true;
                        pm.models_error = None;
                        pm.model_filter.clear();
                        pm.model_idx = 0;
                        pm.models_provider = name.clone();
                        pm.models_base_url = base_url.clone();
                        pm.add_api_key.clear();
                        pm.tab = ProviderTab::Models;
                        let _ = self.cmd_tx.send(UiCommand::AddProvider {
                            name,
                            base_url,
                            api_key,
                            api_key_env,
                        });
                    }
                }
                _ => {}
            },
        }
    }

    fn handle_sessions_key(&mut self, key: KeyEvent) {
        let Some((list, idx)) = self.sessions_picker.as_mut() else {
            return;
        };
        match key.code {
            KeyCode::Esc => {
                self.sessions_picker = None;
            }
            KeyCode::Up => {
                *idx = idx.saturating_sub(1);
            }
            KeyCode::Down => {
                if *idx + 1 < list.len() {
                    *idx += 1;
                }
            }
            KeyCode::Enter => {
                let chosen = list.get(*idx).map(|s| s.id.clone());
                self.sessions_picker = None;
                if let Some(id) = chosen {
                    let _ = self.cmd_tx.send(UiCommand::LoadSession(id));
                }
            }
            _ => {}
        }
    }

    fn current_at_mention_prefix(&self) -> Option<String> {
        let last_word = self.input.split_whitespace().last()?;
        last_word.strip_prefix('@').map(|s| s.to_string())
    }

    fn prev_char_boundary(&self) -> usize {
        let pos = self.cursor_pos.min(self.input.len());
        self.input[..pos]
            .char_indices()
            .last()
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn next_char_boundary(&self) -> usize {
        let pos = self.cursor_pos.min(self.input.len());
        self.input[pos..]
            .chars()
            .next()
            .map(|c| pos + c.len_utf8())
            .unwrap_or(pos)
    }

    fn prev_word_boundary(&self) -> usize {
        let pos = self.cursor_pos.min(self.input.len());
        let before = &self.input[..pos];
        let trimmed = before.trim_end_matches(|c: char| c.is_whitespace());
        if trimmed.is_empty() {
            return 0;
        }
        trimmed
            .rfind(|c: char| c.is_whitespace())
            .map(|i| i + before[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1))
            .unwrap_or(0)
    }

    fn next_word_boundary(&self) -> usize {
        let pos = self.cursor_pos.min(self.input.len());
        let after = &self.input[pos..];
        let mut idx = 0usize;
        let mut chars = after.char_indices().peekable();
        while let Some((i, c)) = chars.peek().copied() {
            if !c.is_whitespace() {
                idx = i;
                break;
            }
            chars.next();
            idx = i + c.len_utf8();
        }
        for (i, c) in chars {
            if c.is_whitespace() {
                return pos + i;
            }
            idx = i + c.len_utf8();
        }
        pos + idx
    }

    fn current_line_start(&self) -> usize {
        let pos = self.cursor_pos.min(self.input.len());
        self.input[..pos].rfind('\n').map(|i| i + 1).unwrap_or(0)
    }

    fn current_line_end(&self) -> usize {
        let pos = self.cursor_pos.min(self.input.len());
        self.input[pos..]
            .find('\n')
            .map(|i| pos + i)
            .unwrap_or(self.input.len())
    }

    fn apply_mention_completion(&mut self, path: &str) {
        if let Some(pos) = self.input.rfind('@') {
            self.input.truncate(pos + 1);
            self.input.push_str(path);
            self.input.push(' ');
            self.cursor_pos = self.input.len();
        }
    }

    fn submit_input(&mut self) {
        let text = std::mem::take(&mut self.input);
        self.cursor_pos = 0;
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        self.input_history.push(trimmed.clone());
        self.history_idx = None;
        self.auto_scroll = true;

        if let Some(cmd) = trimmed.strip_prefix('!') {
            let _ = self.cmd_tx.send(UiCommand::RunShellEscape(cmd.trim().into()));
            return;
        }

        if trimmed == "/quit" || trimmed == "/exit" {
            self.should_quit = true;
            return;
        }
        if trimmed == "/inspector" {
            self.show_inspector = !self.show_inspector;
            return;
        }
        if trimmed == "/think" {
            self.expand_thinking = !self.expand_thinking;
            self.items.push(ChatItem::Notice(format!(
                "Reasoning blocks: {}",
                if self.expand_thinking { "expanded" } else { "collapsed" }
            )));
            return;
        }
        if trimmed == "/settings" {
            let mut st = self.settings_saved.clone();
            st.model = self.model.clone();
            self.settings_modal = Some(st);
            return;
        }
        if trimmed == "/artifact" {
            if self.artifacts.is_empty() {
                let _ = self.cmd_tx.send(UiCommand::ListArtifacts);
            } else {
                self.artifact_modal = Some(0);
            }
            return;
        }
        if trimmed == "/queue" {
            if self.queued_prompts.is_empty() {
                self.items
                    .push(ChatItem::Notice("Queue is empty.".into()));
            } else {
                self.queue_modal = Some(0);
            }
            return;
        }
        if let Some(query) = trimmed.strip_prefix("/find ") {
            let q = query.trim().to_lowercase();
            if q.is_empty() {
                return;
            }
            let mut row = 0usize;
            let mut hits = 0usize;
            let mut first_row: Option<usize> = None;
            for cached in self.cached_lines.iter().flatten() {
                for line in cached {
                    let plain: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
                    if plain.to_lowercase().contains(&q) {
                        hits += 1;
                        if first_row.is_none() {
                            first_row = Some(row);
                        }
                    }
                    row += 1;
                }
            }
            if let Some(target_row) = first_row {
                self.auto_scroll = false;
                self.scroll_offset = (target_row.saturating_sub(2) as u16).min(self.max_scroll);
                self.items.push(ChatItem::Notice(format!(
                    "Found {hits} matching line(s) for '{query}' (jumped to first match)."
                )));
            } else {
                self.items.push(ChatItem::Notice(format!(
                    "No matches for '{query}' in chat history."
                )));
            }
            return;
        }
        if trimmed == "/sessions" || trimmed == "/resume" {
            match SessionStore::list_sessions() {
                Ok(list) if !list.is_empty() => {
                    self.sessions_picker = Some((list, 0));
                }
                Ok(_) => {
                    self.items.push(ChatItem::Notice("No saved sessions yet.".into()));
                }
                Err(e) => {
                    self.items.push(ChatItem::Error(e.to_string()));
                }
            }
            return;
        }
        if trimmed.starts_with('/') {
            // Show `/plan ...` and `/<skill> ...` in chat as user bubbles
            if let Some((cmd_part, _rest)) = trimmed.split_once(' ') {
                let maybe_skill = cmd_part.trim_start_matches('/');
                if cmd_part == "/plan" || self.skills.iter().any(|s| s.name == maybe_skill) {
                    self.items.push(ChatItem::User(trimmed.clone()));
                }
            }
            let _ = self.cmd_tx.send(UiCommand::SlashCommand(trimmed));
            return;
        }

        if self.busy {
            self.queued_prompts.push_back(trimmed.clone());
            let pos = self.queued_prompts.len();
            self.items.push(ChatItem::Notice(format!(
                "Queued (#{pos}): {trimmed} (auto-sends after turn · Ctrl+F force send)"
            )));
            return;
        }

        self.items.push(ChatItem::User(trimmed.clone()));
        let _ = self.cmd_tx.send(UiCommand::SendPrompt(trimmed));
    }

    fn render(&mut self, f: &mut Frame) {
        let area = f.area();
        let approval_height = if let Some(req) = &self.approval {
            let mut h = 5u16; // borders + tool + target + options
            if req.danger_reason.is_some() {
                h += 2;
            }
            if let Some(diff) = &req.diff_preview {
                let dl = diff.lines().count().min(10) as u16;
                h += dl + 2;
            }
            h.min(area.height.saturating_sub(10).max(5))
        } else if let Some((req, _, _, _)) = &self.ask_user {
            (req.options.len() as u16 + 6).min(area.height.saturating_sub(10).max(6))
        } else {
            0
        };

        let input_height = self.input_box_height(area);
        let outer = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Min(6),
                Constraint::Length(approval_height),
                Constraint::Length(input_height),
            ])
            .split(area);

        self.render_header(f, outer[0]);

        // Body split with optional Inspector panel
        let show_panel = self.show_inspector && area.width >= 100;
        if show_panel {
            let body = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Min(50), Constraint::Length(34)])
                .split(outer[1]);
            self.render_chat(f, body[0]);
            self.render_inspector(f, body[1]);
        } else {
            self.render_chat(f, outer[1]);
        }

        // Inline approval or interactive ask_user dock directly above the input box
        if let Some(req) = &self.approval {
            self.render_approval_panel(f, outer[2], req.clone());
        } else if self.ask_user.is_some() {
            self.render_ask_user_panel(f, outer[2]);
        }

        self.render_input(f, outer[3]);

        // Autocomplete / live /use <skill> / live slash popup
        if !self.completions.is_empty() {
            self.render_completions(f, outer[3]);
        } else if !self.filtered_skill_commands().is_empty() {
            self.render_skill_menu(f, outer[3]);
        } else if !self.filtered_slash_commands().is_empty() {
            self.render_slash_menu(f, outer[3]);
        }

        // Other modals
        if self.setup.is_some() {
            self.render_setup_modal(f, area);
        } else if self.settings_modal.is_some() {
            self.render_settings_modal(f, area);
        } else if self.provider_modal.is_some() {
            self.render_provider_modal(f, area);
        } else if self.artifact_viewer.is_some() {
            self.render_artifact_viewer(f, area);
        } else if self.artifact_modal.is_some() {
            self.render_artifact_modal(f, area);
        } else if self.queue_modal.is_some() {
            self.render_queue_modal(f, area);
        } else if self.sessions_picker.is_some() {
            self.render_sessions_modal(f, area);
        }
    }

    fn render_header(&self, f: &mut Frame, area: Rect) {
        let spinner = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        let mode_badge = if self.auto_mode {
            Span::styled(" AUTO ", Style::default().fg(Color::Black).bg(Theme::WARN).add_modifier(Modifier::BOLD))
        } else {
            Span::styled(" ASK ", Style::default().fg(Color::Black).bg(Theme::OK).add_modifier(Modifier::BOLD))
        };
        let phase_badge = if self.plan_mode {
            Span::styled(" PLAN ", Style::default().fg(Color::Black).bg(Theme::REASONING).add_modifier(Modifier::BOLD))
        } else {
            Span::styled(" BUILD ", Style::default().fg(Color::Black).bg(Theme::ACCENT).add_modifier(Modifier::BOLD))
        };
        let model_label = match &self.profile {
            Some(p) => format!("{p} ({})", self.model),
            None => self.model.clone(),
        };
        let busy_span = if self.busy {
            Span::styled(
                format!(" {} ", spinner[self.spinner_tick % spinner.len()]),
                Style::default().fg(Theme::ACCENT),
            )
        } else {
            Span::raw(" ")
        };

        let init_tok = self.breakdown.initial_tokens();
        let total_tok = self.breakdown.display_total();
        let cost_str = if self.usage.cost_usd > 0.0 {
            format!(" | ${:.4}", self.usage.cost_usd)
        } else {
            String::new()
        };

        let session_label = match &self.session_title {
            Some(t) if !t.is_empty() => format!("{} ({t})", self.session_id),
            _ => self.session_id.clone(),
        };
        let sidebar_btn = if self.show_inspector {
            Span::styled(" [▶ hide]", Theme::accent_bold())
        } else {
            Span::styled(" [◀ info]", Theme::accent_bold())
        };
        let line = Line::from(vec![
            Span::styled(" fastness", Style::default().fg(Theme::ACCENT).add_modifier(Modifier::BOLD)),
            busy_span,
            Span::styled(format!("│ {model_label} │ "), Theme::muted()),
            mode_badge,
            Span::raw(" "),
            phase_badge,
            Span::styled(
                format!(
                    " │ init: ~{init_tok} tok │ ctx: {}/{}k{cost_str} │ #{session_label} │",
                    format_k(total_tok),
                    self.max_context_tokens / 1000,
                ),
                Theme::muted(),
            ),
            sidebar_btn,
        ]);

        let bar = Paragraph::new(line).style(Style::default().bg(Theme::BG_BAR));
        f.render_widget(bar, area);
    }

    fn render_chat(&mut self, f: &mut Frame, area: Rect) {
        self.chat_rect = area;
        let inner_width = area.width.saturating_sub(2).max(1) as usize;
        let inner_height = area.height.saturating_sub(2) as usize;

        if self.cached_expand_thinking != self.expand_thinking
            || self.cached_expand_tools != self.expand_tools
            || self.cached_width != inner_width
        {
            self.cached_lines.clear();
            self.cached_expand_thinking = self.expand_thinking;
            self.cached_expand_tools = self.expand_tools;
            self.cached_width = inner_width;
        }
        if self.cached_lines.len() > self.items.len() {
            self.cached_lines.truncate(self.items.len());
        } else if self.cached_lines.len() < self.items.len() {
            self.cached_lines.resize(self.items.len(), None);
        }

        // Welcome lines when empty
        let welcome_lines: Vec<Line<'static>> = if self.items.is_empty() && !self.busy {
            vec![
                Line::raw(""),
                Line::from(vec![
                    Span::styled("  Welcome to ", Theme::muted()),
                    Span::styled("fastness", Theme::accent_bold()),
                    Span::styled(" — ultra-minimal initial context agentic AI.", Theme::muted()),
                ]),
                Line::from(vec![Span::styled(
                    format!(
                        "  Initial payload: ~{} tokens (system + 4 core tools + lazy index). Type /help for commands.",
                        self.breakdown.initial_tokens()
                    ),
                    Theme::muted(),
                )]),
            ]
        } else {
            Vec::new()
        };

        for (i, item) in self.items.iter().enumerate() {
            if self.cached_lines[i].is_none() {
                let mut item_lines: Vec<Line<'static>> = Vec::new();
                match item {
                    ChatItem::User(text) => {
                        item_lines.push(Line::raw(""));
                        item_lines.push(Line::from(vec![
                            Span::styled("❯ ", Theme::accent_bold()),
                            Span::styled(
                                text.clone(),
                                Style::default()
                                    .fg(Color::White)
                                    .add_modifier(Modifier::BOLD),
                            ),
                        ]));
                    }
                    ChatItem::Assistant { content, reasoning } => {
                        if let Some(r) = reasoning {
                            if !r.trim().is_empty() {
                                if self.expand_thinking {
                                    item_lines.push(Line::from(Span::styled(
                                        "  ▾ thinking",
                                        Style::default()
                                            .fg(Theme::REASONING)
                                            .add_modifier(Modifier::ITALIC),
                                    )));
                                    for rl in r.lines() {
                                        item_lines.push(Line::from(Span::styled(
                                            format!("    {rl}"),
                                            Style::default().fg(Theme::REASONING),
                                        )));
                                    }
                                } else {
                                    let chars = r.chars().count();
                                    item_lines.push(Line::from(Span::styled(
                                        format!("  ▸ thinking ({chars} chars — Ctrl+T to expand)"),
                                        Style::default()
                                            .fg(Theme::REASONING)
                                            .add_modifier(Modifier::ITALIC),
                                    )));
                                }
                            }
                        }
                        item_lines.extend(render_markdown(content, "  "));
                    }
                    ChatItem::Tool(card) => {
                        let (icon, status_label, color) = match card.status {
                            ToolCardStatus::Running => ("◌", "running", Theme::WARN),
                            ToolCardStatus::Done => ("✓", "ok", Theme::OK),
                            ToolCardStatus::Error => ("✗", "error", Theme::DANGER),
                            ToolCardStatus::Denied => ("⊘", "denied", Theme::WARN),
                        };
                        let tool_label = match card.name.as_str() {
                            "shell" => "Shell",
                            "read_file" => "Read",
                            "write_file" => "Write",
                            "edit_file" => "Edit",
                            "search_files" => "Search",
                            "web_search" => "Web Search",
                            "web_fetch" => "Web Fetch",
                            "load_tools" => "Load",
                            "browser_open" => "Browser Open",
                            "browser_click" => "Browser Click",
                            "browser_type" => "Browser Type",
                            "browser_eval" => "Browser Eval",
                            "ask_user" => "Question",
                            other => other,
                        };
                        let elapsed = if card.elapsed_ms >= 1000 {
                            format!(" · {:.2}s", card.elapsed_ms as f64 / 1000.0)
                        } else if card.elapsed_ms > 0 {
                            format!(" · {}ms", card.elapsed_ms)
                        } else {
                            String::new()
                        };

                        let card_expanded =
                            self.expand_tools || self.expanded_cards.contains(&card.id);
                        if card.name == "read_file" && !card_expanded {
                            let bytes = card.full_output.len();
                            let lines_cnt = card.full_output.lines().count();
                            let meta = if lines_cnt > 0 {
                                format!(" [{status_label}{elapsed} · {lines_cnt} lines / {bytes}B — click]")
                            } else {
                                format!(" [{status_label}{elapsed}]")
                            };
                            item_lines.push(Line::from(vec![
                                Span::styled("  ▸ ", Theme::muted()),
                                Span::styled(
                                    format!("{icon} Read "),
                                    Style::default()
                                        .fg(color)
                                        .add_modifier(Modifier::BOLD),
                                ),
                                Span::styled(card.args_preview.clone(), Theme::text()),
                                Span::styled(meta, Theme::muted()),
                            ]));
                        } else {
                            let box_w = inner_width.saturating_sub(4).max(28);
                            let content_w = box_w.saturating_sub(4); // "│ " (2) + " │" (2)
                            let bstyle = Style::default().fg(Theme::BORDER).bg(Theme::BG_CARD);

                            let click_hint = if card.name == "read_file" {
                                " · click to collapse"
                            } else {
                                ""
                            };
                            let icon_part = format!(" {icon} {tool_label} ");
                            let meta_part = format!("[{status_label}{elapsed}{click_hint}] ");
                            let title_w = icon_part.chars().count() + meta_part.chars().count();
                            // Total width = "╭─" (2) + title_w + fill + "╮" (1) == box_w
                            let fill = box_w.saturating_sub(2 + title_w + 1);
                            item_lines.push(Line::from(vec![
                                Span::raw("  "),
                                Span::styled("╭─", bstyle),
                                Span::styled(
                                    icon_part,
                                    Style::default()
                                        .fg(color)
                                        .bg(Theme::BG_CARD)
                                        .add_modifier(Modifier::BOLD),
                                ),
                                Span::styled(
                                    meta_part,
                                    Style::default().fg(Theme::TEXT_MUTED).bg(Theme::BG_CARD),
                                ),
                                Span::styled(format!("{}╮", "─".repeat(fill)), bstyle),
                            ]));

                            let push_box_row =
                                |target: &mut Vec<Line<'static>>, text: &str, style: Style| {
                                    let clipped: String = if text.chars().count() > content_w {
                                        let mut s: String = text
                                            .chars()
                                            .take(content_w.saturating_sub(1))
                                            .collect();
                                        s.push('…');
                                        s
                                    } else {
                                        text.to_string()
                                    };
                                    let pad = content_w.saturating_sub(clipped.chars().count());
                                    let row_style = if style.bg.is_none() {
                                        style.bg(Theme::BG_CARD)
                                    } else {
                                        style
                                    };
                                    let pad_style = Style::default()
                                        .bg(row_style.bg.unwrap_or(Theme::BG_CARD));
                                    target.push(Line::from(vec![
                                        Span::raw("  "),
                                        Span::styled("│ ", bstyle),
                                        Span::styled(clipped, row_style),
                                        Span::styled(" ".repeat(pad), pad_style),
                                        Span::styled(" │", bstyle),
                                    ]));
                                };

                            if !card.args_preview.is_empty() {
                                push_box_row(
                                    &mut item_lines,
                                    &card.args_preview,
                                    Style::default()
                                        .fg(Color::White)
                                        .add_modifier(Modifier::BOLD),
                                );
                            }
                            let display_output = if card_expanded && !card.full_output.is_empty() {
                                card.full_output.as_str()
                            } else {
                                card.output_preview.as_str()
                            };
                            if !display_output.is_empty() {
                                item_lines.push(Line::from(vec![
                                    Span::raw("  "),
                                    Span::styled(
                                        format!("├{}┤", "─".repeat(box_w.saturating_sub(2))),
                                        bstyle,
                                    ),
                                ]));
                                for ol in display_output.lines() {
                                    let (line_text, st) =
                                        if !card_expanded && ol.starts_with('…') {
                                            (
                                                format!("{ol} — Ctrl+O to expand"),
                                                Style::default()
                                                    .fg(Theme::ACCENT)
                                                    .add_modifier(Modifier::ITALIC),
                                            )
                                        } else if ol.starts_with('+') && !ol.starts_with("+++") {
                                            (
                                                ol.to_string(),
                                                Style::default()
                                                    .fg(Theme::OK)
                                                    .bg(Color::Rgb(20, 42, 30)),
                                            )
                                        } else if ol.starts_with('-') && !ol.starts_with("---") {
                                            (
                                                ol.to_string(),
                                                Style::default()
                                                    .fg(Theme::DANGER)
                                                    .bg(Color::Rgb(46, 22, 26)),
                                            )
                                        } else if ol.starts_with("@@") {
                                            (ol.to_string(), Style::default().fg(Theme::ACCENT))
                                        } else {
                                            (ol.to_string(), Theme::muted())
                                        };
                                    push_box_row(&mut item_lines, &line_text, st);
                                }
                            }
                            if let Some(sp) = &card.spilled_path {
                                push_box_row(
                                    &mut item_lines,
                                    &format!("full output saved: {sp}"),
                                    Style::default().fg(Theme::WARN),
                                );
                            }

                            item_lines.push(Line::from(vec![
                                Span::raw("  "),
                                Span::styled(
                                    format!("╰{}╯", "─".repeat(box_w.saturating_sub(2))),
                                    bstyle,
                                ),
                            ]));
                        }
                    }
                    ChatItem::ShellEscape {
                        command,
                        output,
                        success,
                    } => {
                        let color = if *success { Theme::OK } else { Theme::DANGER };
                        item_lines.push(Line::raw(""));
                        item_lines.push(Line::from(vec![
                            Span::styled(
                                "! ",
                                Style::default().fg(color).add_modifier(Modifier::BOLD),
                            ),
                            Span::styled(command.clone(), Style::default().fg(Color::White)),
                        ]));
                        for ol in output.lines().take(60) {
                            let st = if ol.starts_with('+') && !ol.starts_with("+++") {
                                Style::default().fg(Theme::OK).bg(Color::Rgb(20, 42, 30))
                            } else if ol.starts_with('-') && !ol.starts_with("---") {
                                Style::default().fg(Theme::DANGER).bg(Color::Rgb(46, 22, 26))
                            } else if ol.starts_with("@@") {
                                Style::default().fg(Theme::ACCENT)
                            } else if ol.starts_with("diff ")
                                || ol.starts_with("+++ ")
                                || ol.starts_with("--- ")
                            {
                                Theme::text().add_modifier(Modifier::BOLD)
                            } else {
                                Theme::muted()
                            };
                            item_lines.push(Line::from(Span::styled(
                                format!("  {ol}"),
                                st,
                            )));
                        }
                    }
                    ChatItem::Notice(msg) => {
                        for ml in msg.lines() {
                            if let Some(rest) = ml
                                .strip_prefix("○ ")
                                .or_else(|| ml.strip_prefix("● "))
                                .or_else(|| ml.strip_prefix("✗ "))
                            {
                                let (icon, icon_color) = if ml.starts_with("● ") {
                                    ("●", Theme::OK)
                                } else if ml.starts_with("✗ ") {
                                    ("✗", Theme::DANGER)
                                } else {
                                    ("○", Theme::TEXT_MUTED)
                                };
                                let (name, desc) = if let Some((n, d)) = rest.split_once(" — ") {
                                    (n, Some(d))
                                } else {
                                    (rest, None)
                                };
                                let mut spans = vec![
                                    Span::styled(format!("  {icon} "), Style::default().fg(icon_color)),
                                    Span::styled(name.to_string(), Theme::text()),
                                ];
                                if let Some(d) = desc {
                                    spans.push(Span::styled(format!("  {d}"), Theme::muted()));
                                }
                                item_lines.push(Line::from(spans));
                            } else if ml.starts_with("↳ tokens:") {
                                item_lines.push(Line::from(Span::styled(
                                    format!("  {ml}"),
                                    Style::default()
                                        .fg(Theme::TEXT_MUTED)
                                        .add_modifier(Modifier::ITALIC),
                                )));
                            } else {
                                item_lines.push(Line::from(Span::styled(
                                    format!("  · {ml}"),
                                    Style::default().fg(Theme::ACCENT),
                                )));
                            }
                        }
                    }
                    ChatItem::Error(msg) => {
                        item_lines.push(Line::from(Span::styled(
                            format!("  ! {msg}"),
                            Theme::danger_bold(),
                        )));
                    }
                }
                let wrapped: Vec<Line<'static>> = if matches!(item, ChatItem::Tool(_)) {
                    // Tool cards are already pre-sized to exact `inner_width` box borders —
                    // never re-wrap them!
                    item_lines
                } else {
                    item_lines
                        .into_iter()
                        .flat_map(|l| wrap_line_styled(l, inner_width))
                        .collect()
                };
                self.cached_lines[i] = Some(wrapped);
            }
        }

        // Live streaming block (pre-wrapped only for the active message)
        let mut live_lines: Vec<Line<'static>> = Vec::new();
        if !self.reasoning_buf.is_empty() {
            if self.expand_thinking {
                live_lines.push(Line::from(Span::styled(
                    "  ▾ thinking…",
                    Style::default()
                        .fg(Theme::REASONING)
                        .add_modifier(Modifier::ITALIC),
                )));
                for rl in self.reasoning_buf.lines() {
                    let l = Line::from(Span::styled(
                        format!("    {rl}"),
                        Style::default().fg(Theme::REASONING),
                    ));
                    live_lines.extend(wrap_line_styled(l, inner_width));
                }
            } else if self.stream_buf.is_empty() {
                let l = Line::from(Span::styled(
                    format!(
                        "  ◌ thinking ({} chars — Ctrl+T to view live)…",
                        self.reasoning_buf.chars().count()
                    ),
                    Style::default()
                        .fg(Theme::REASONING)
                        .add_modifier(Modifier::ITALIC),
                ));
                live_lines.extend(wrap_line_styled(l, inner_width));
            }
        }
        if !self.stream_buf.is_empty() {
            for l in render_markdown(&self.stream_buf, "  ") {
                live_lines.extend(wrap_line_styled(l, inner_width));
            }
        }
        if let Some((tname, bytes)) = &self.generating_tool {
            let spinner = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
            let spin = spinner[self.spinner_tick % spinner.len()];
            let size_label = if *bytes >= 1000 {
                format!("{:.1}k bytes", *bytes as f64 / 1000.0)
            } else {
                format!("{bytes} bytes")
            };
            live_lines.push(Line::from(vec![
                Span::styled(format!("  {spin} "), Theme::warn_bold()),
                Span::styled(
                    format!("generating tool call: {tname}"),
                    Style::default()
                        .fg(Theme::WARN)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!(" ({size_label})…"), Theme::muted()),
            ]));
        }

        // O(num_items) total height calculation + click hitbox table — ZERO cloning of off-screen history!
        self.card_hitboxes.clear();
        let mut visual_lines = welcome_lines.len();
        for (i, cached) in self.cached_lines.iter().enumerate() {
            if let Some(ls) = cached {
                let start = visual_lines;
                visual_lines += ls.len();
                if let Some(ChatItem::Tool(card)) = self.items.get(i) {
                    self.card_hitboxes
                        .push((start, visual_lines, card.id.clone()));
                }
            }
        }
        visual_lines += live_lines.len();

        let max_scroll = visual_lines.saturating_sub(inner_height) as u16;
        self.max_scroll = max_scroll;
        if self.auto_scroll {
            self.scroll_offset = max_scroll;
        } else {
            self.scroll_offset = self.scroll_offset.min(max_scroll);
        }

        // True O(viewport_height) slice: ONLY copy the visible rows!
        let view_start = self.scroll_offset as usize;
        let view_end = view_start + inner_height;
        let mut visible: Vec<Line<'static>> = Vec::with_capacity(inner_height);
        let mut cursor = 0usize;

        let push_slice = |slice: &[Line<'static>], cur: &mut usize, vis: &mut Vec<Line<'static>>| {
            let seg_end = *cur + slice.len();
            if seg_end > view_start && *cur < view_end {
                let s = view_start.saturating_sub(*cur);
                let e = (view_end - *cur).min(slice.len());
                vis.extend_from_slice(&slice[s..e]);
            }
            *cur = seg_end;
        };

        if !welcome_lines.is_empty() {
            push_slice(&welcome_lines, &mut cursor, &mut visible);
        }
        for cached in &self.cached_lines {
            if cursor >= view_end {
                break;
            }
            if let Some(ls) = cached {
                push_slice(ls, &mut cursor, &mut visible);
            }
        }
        if cursor < view_end && !live_lines.is_empty() {
            push_slice(&live_lines, &mut cursor, &mut visible);
        }

        let title = if !self.auto_scroll && self.max_scroll > 0 {
            " Chat (scrolled — wheel/PgDn to bottom) "
        } else {
            " Chat "
        };
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Theme::border())
            .title(title);

        let para = Paragraph::new(visible).block(block);
        f.render_widget(para, area);
    }

    fn render_inspector(&self, f: &mut Frame, area: Rect) {
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(9),
                Constraint::Length(5),
                Constraint::Min(6),
                Constraint::Length(5),
            ])
            .split(area);

        // 1. Context Budget
        let bd = &self.breakdown;
        let total = bd.display_total();
        let ratio = (total as f64 / self.max_context_tokens.max(1) as f64).clamp(0.0, 1.0);
        let budget_lines = vec![
            Line::from(Span::styled(format!(" System     : ~{}", bd.system_tokens), Theme::text())),
            Line::from(Span::styled(format!(" Core Tools : ~{}", bd.core_tools_tokens), Theme::text())),
            Line::from(Span::styled(format!(" Lazy Index : ~{}", bd.lazy_index_tokens), Theme::muted())),
            Line::from(Span::styled(format!(" Lazy Loaded: ~{}", bd.loaded_lazy_tokens), Style::default().fg(Theme::WARN))),
            Line::from(Span::styled(format!(" History    : ~{}", bd.history_tokens), Theme::text())),
            Line::from(Span::styled(
                format!(" Init Total : ~{} tok", bd.initial_tokens()),
                Theme::ok_bold(),
            )),
        ];
        let budget_block = Block::default()
            .borders(Borders::ALL)
            .border_style(Theme::border())
            .title(" Context Budget ");
        let inner = budget_block.inner(chunks[0]);
        f.render_widget(budget_block, chunks[0]);
        let bsplit = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(5), Constraint::Length(1)])
            .split(inner);
        f.render_widget(Paragraph::new(budget_lines), bsplit[0]);
        let gauge = Gauge::default()
            .ratio(ratio)
            .gauge_style(Style::default().fg(if ratio > 0.75 { Theme::DANGER } else { Theme::ACCENT }).bg(Theme::BG_CODE));
        f.render_widget(gauge, bsplit[1]);

        // 2. Session Cost / Usage
        let usage_lines = vec![
            Line::from(Span::styled(format!(" In  : {} (cache {})", self.usage.prompt_tokens, self.usage.cached_tokens), Theme::text())),
            Line::from(Span::styled(format!(" Out : {}", self.usage.completion_tokens), Theme::text())),
            Line::from(Span::styled(format!(" Est : ${:.4}", self.usage.cost_usd), Theme::ok_bold())),
        ];
        f.render_widget(
            Paragraph::new(usage_lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border())
                    .title(" Usage & Cost "),
            ),
            chunks[1],
        );

        // 3. Tools & Skills
        let mut tool_items: Vec<ListItem> = self
            .tools
            .iter()
            .map(|t| {
                let (mark, style) = if t.active {
                    ("●", Style::default().fg(Theme::OK))
                } else {
                    ("○", Theme::muted())
                };
                ListItem::new(Line::from(vec![
                    Span::styled(format!(" {mark} "), style),
                    Span::styled(t.name.clone(), if t.active { Theme::text() } else { Theme::muted() }),
                ]))
            })
            .collect();
        for sk in &self.skills {
            let mark = if sk.loaded { "★" } else { "☆" };
            tool_items.push(ListItem::new(Line::from(vec![
                Span::styled(format!(" {mark} "), Style::default().fg(Theme::REASONING)),
                Span::styled(format!("skill:{}", sk.name), Theme::muted()),
            ])));
        }
        f.render_widget(
            List::new(tool_items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border())
                    .title(" Tools (Active/Lazy) "),
            ),
            chunks[2],
        );

        // 4. MCP Servers
        let mcp_items: Vec<ListItem> = if self.mcp_statuses.is_empty() {
            vec![ListItem::new(Span::styled(" (none configured)", Theme::muted()))]
        } else {
            self.mcp_statuses
                .iter()
                .map(|s| {
                    if s.error.is_some() {
                        ListItem::new(Line::from(Span::styled(
                            format!(" ✗ {} ({})", s.name, s.transport),
                            Style::default().fg(Theme::DANGER),
                        )))
                    } else {
                        ListItem::new(Line::from(Span::styled(
                            format!(" ● {} ({}: {}t)", s.name, s.transport, s.tool_count),
                            Style::default().fg(Theme::OK),
                        )))
                    }
                })
                .collect()
        };
        f.render_widget(
            List::new(mcp_items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border())
                    .title(" MCP Servers "),
            ),
            chunks[3],
        );
    }

    fn input_box_height(&self, area: Rect) -> u16 {
        let inner_w = area.width.saturating_sub(2).max(1) as usize;
        let (lines, _) = wrap_input_lines(&self.input, self.cursor_pos, inner_w, "|");
        let desired = (lines.len() as u16).saturating_add(2).max(4);
        let max_h = (area.height / 3).max(4).min(10);
        desired.min(max_h)
    }

    fn render_input(&self, f: &mut Frame, area: Rect) {
        let border_style = if self.busy {
            Theme::border()
        } else {
            Theme::border_focus()
        };
        let title = if self.busy {
            if self.queued_prompts.is_empty() {
                " Running… (Enter queues · Ctrl+F steer after step · Esc stop) ".to_string()
            } else {
                format!(
                    " Running… ({} queued · Ctrl+F steer after step · Esc stop) ",
                    self.queued_prompts.len()
                )
            }
        } else {
            " Message (!cmd for shell · @file to mention · /help) ".to_string()
        };
        let show_cursor = self.approval.is_none()
            && self.ask_user.is_none()
            && self.setup.is_none()
            && self.settings_modal.is_none()
            && self.provider_modal.is_none()
            && self.artifact_modal.is_none()
            && self.artifact_viewer.is_none()
            && self.queue_modal.is_none()
            && self.sessions_picker.is_none()
            && (self.cursor_tick / 6) % 2 == 0;
        let cursor_glyph = if show_cursor { "|" } else { " " };
        let inner_w = area.width.saturating_sub(2).max(1) as usize;
        let inner_h = area.height.saturating_sub(2).max(1) as usize;
        let (content, cursor_row) =
            wrap_input_lines(&self.input, self.cursor_pos, inner_w, cursor_glyph);
        let scroll_y = if cursor_row >= inner_h {
            cursor_row + 1 - inner_h
        } else {
            0
        };
        let p = Paragraph::new(content)
            .style(Theme::text())
            .scroll((scroll_y as u16, 0))
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(border_style)
                    .title(title),
            );
        f.render_widget(p, area);
    }

    fn filtered_slash_commands(&self) -> Vec<(String, String, bool)> {
        if self.slash_dismissed || !self.input.starts_with('/') || self.input.contains(' ') {
            return vec![];
        }
        let q = self.input.to_lowercase();
        let mut out: Vec<(String, String, bool)> = SLASH_COMMANDS
            .iter()
            .filter(|(cmd, _, _)| cmd.starts_with(&q))
            .map(|(cmd, desc, takes_arg)| ((*cmd).to_string(), (*desc).to_string(), *takes_arg))
            .collect();

        // Also expose installed skills directly as /<skill-name> when typing a prefix
        let skill_q = q.trim_start_matches('/');
        if !skill_q.is_empty() {
            for sk in &self.skills {
                let slash_name = format!("/{}", sk.name);
                if sk.name.to_lowercase().contains(skill_q)
                    && !out.iter().any(|(c, _, _)| c == &slash_name)
                {
                    let label = if sk.loaded {
                        "Skill (active)".to_string()
                    } else {
                        "Skill (load on demand)".to_string()
                    };
                    out.push((slash_name, label, false));
                }
            }
        }
        out
    }

    fn render_slash_menu(&self, f: &mut Frame, input_area: Rect) {
        let matches = self.filtered_slash_commands();
        let h = (matches.len() as u16 + 2).min(input_area.y.saturating_sub(1).max(3));
        let max_w = input_area.width.saturating_sub(4).min(64);
        let rect = Rect {
            x: input_area.x + 2,
            y: input_area.y.saturating_sub(h),
            width: max_w,
            height: h,
        };
        f.render_widget(Clear, rect);

        let selected = self.slash_idx.min(matches.len().saturating_sub(1));
        let scroll_start = selected.saturating_sub((h.saturating_sub(3)) as usize);
        let items: Vec<ListItem> = matches
            .iter()
            .enumerate()
            .skip(scroll_start)
            .map(|(i, (cmd, desc, takes_arg))| {
                let is_sel = i == selected;
                let suffix = if *takes_arg { " <arg>" } else { "" };
                let label = format!(" {:<20} ", format!("{cmd}{suffix}"));
                if is_sel {
                    ListItem::new(Line::from(vec![
                        Span::styled(
                            label,
                            Style::default()
                                .fg(Color::Black)
                                .bg(Theme::ACCENT)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("{desc} "),
                            Style::default().fg(Color::Black).bg(Theme::ACCENT),
                        ),
                    ]))
                } else {
                    let cmd_style = if desc.starts_with("Skill ") {
                        Style::default()
                            .fg(Theme::REASONING)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Theme::accent_bold()
                    };
                    ListItem::new(Line::from(vec![
                        Span::styled(label, cmd_style),
                        Span::styled(desc.clone(), Theme::muted()),
                    ]))
                }
            })
            .collect();

        f.render_widget(
            List::new(items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(" / Commands (↑↓ · Tab complete · Enter run · Esc close) "),
            ),
            rect,
        );
    }

    fn render_completions(&self, f: &mut Frame, input_area: Rect) {
        let h = (self.completions.len() as u16 + 2).min(10);
        let rect = Rect {
            x: input_area.x + 2,
            y: input_area.y.saturating_sub(h),
            width: input_area.width.min(60),
            height: h,
        };
        f.render_widget(Clear, rect);
        let items: Vec<ListItem> = self
            .completions
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let st = if i == self.completion_idx {
                    Style::default().fg(Color::Black).bg(Theme::ACCENT)
                } else {
                    Theme::text()
                };
                ListItem::new(Span::styled(format!(" {s} "), st))
            })
            .collect();
        f.render_widget(
            List::new(items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(" @file "),
            ),
            rect,
        );
    }

    fn render_ask_user_panel(&self, f: &mut Frame, rect: Rect) {
        let Some((req, selected, typing_other, custom)) = &self.ask_user else {
            return;
        };
        f.render_widget(Clear, rect);

        let mut lines = vec![
            Line::from(vec![
                Span::styled(" ? ", Theme::accent_bold()),
                Span::styled(
                    req.question.clone(),
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                ),
            ]),
            Line::raw(""),
        ];

        for (i, opt) in req.options.iter().enumerate() {
            let is_sel = i == *selected && !*typing_other;
            let prefix = if is_sel { " ▸ " } else { "   " };
            let st = if is_sel {
                Style::default()
                    .fg(Color::Black)
                    .bg(Theme::ACCENT)
                    .add_modifier(Modifier::BOLD)
            } else {
                Theme::text()
            };
            lines.push(Line::from(Span::styled(
                format!("{prefix}{}. {opt} ", i + 1),
                st,
            )));
        }

        let other_idx = req.options.len();
        let is_other_sel = *selected == other_idx;
        if *typing_other {
            lines.push(Line::from(vec![
                Span::styled(" ▸ Other: ", Theme::accent_bold()),
                Span::styled(format!("{custom}|"), Style::default().fg(Color::White)),
            ]));
        } else {
            let st = if is_other_sel {
                Style::default()
                    .fg(Color::Black)
                    .bg(Theme::ACCENT)
                    .add_modifier(Modifier::BOLD)
            } else {
                Theme::muted()
            };
            lines.push(Line::from(Span::styled(
                format!(" {} Other (type custom answer) ", if is_other_sel { "▸" } else { " " }),
                st,
            )));
        }

        lines.push(Line::raw(""));
        lines.push(Line::from(Span::styled(
            " [↑↓ / 1–9] Select   [Enter] Submit   [Esc] Skip ",
            Theme::muted(),
        )));

        f.render_widget(
            Paragraph::new(lines)
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Theme::border_focus())
                        .style(Style::default().bg(Theme::BG_CARD))
                        .title(" AI Question "),
                )
                .wrap(Wrap { trim: false }),
            rect,
        );
    }

    fn render_approval_panel(&self, f: &mut Frame, rect: Rect, req: ApprovalRequest) {
        f.render_widget(Clear, rect);

        let is_danger = req.danger_reason.is_some();
        let border_style = if is_danger {
            Theme::danger_bold()
        } else {
            Theme::warn_bold()
        };
        let title = if is_danger {
            " ⚠ DANGEROUS COMMAND — CONFIRMATION REQUIRED "
        } else {
            " Permission Required "
        };

        let mut lines = Vec::new();
        if let Some(reason) = req.danger_reason {
            lines.push(Line::from(Span::styled(
                format!(" DANGER: {reason}"),
                Theme::danger_bold(),
            )));
        }
        lines.push(Line::from(vec![
            Span::styled(" Tool : ", Theme::muted()),
            Span::styled(req.tool_name, Theme::accent_bold()),
            Span::styled("   Target: ", Theme::muted()),
            Span::styled(
                req.summary,
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));

        if let Some(diff) = req.diff_preview {
            for dl in diff.lines().take(10) {
                let st = if dl.starts_with('+') {
                    Style::default().fg(Theme::OK)
                } else if dl.starts_with('-') {
                    Style::default().fg(Theme::DANGER)
                } else {
                    Theme::muted()
                };
                lines.push(Line::from(Span::styled(format!(" {dl}"), st)));
            }
        }

        let opts = if is_danger {
            " [Y] Allow once   [N] Deny "
        } else {
            " [Y] Allow once   [A] Always this session   [N] Deny "
        };
        lines.push(Line::from(Span::styled(opts, Theme::warn_bold())));

        let panel = Paragraph::new(lines)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(border_style)
                    .style(Style::default().bg(Theme::BG_CARD))
                    .title(title),
            )
            .wrap(Wrap { trim: false });
        f.render_widget(panel, rect);
    }

    fn render_provider_modal(&self, f: &mut Frame, area: Rect) {
        let Some(pm) = &self.provider_modal else {
            return;
        };
        let rect = area;
        f.render_widget(Clear, rect);

        let tab_label = |label: &str, active: bool| {
            if active {
                Span::styled(
                    format!(" {label} "),
                    Style::default()
                        .fg(Color::Black)
                        .bg(Theme::ACCENT)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                Span::styled(format!(" {label} "), Theme::muted())
            }
        };

        let header = Line::from(vec![
            tab_label("Providers", pm.tab == ProviderTab::Providers),
            Span::raw(" "),
            tab_label("Models (/models)", pm.tab == ProviderTab::Models),
            Span::raw(" "),
            tab_label("+ Add", pm.tab == ProviderTab::AddForm),
        ]);

        let inner_h = rect.height.saturating_sub(6) as usize;
        let mut lines: Vec<Line<'static>> = vec![header, Line::raw("")];

        match pm.tab {
            ProviderTab::Providers => {
                if pm.providers.is_empty() {
                    lines.push(Line::from(Span::styled(
                        format!(
                            " Active: {}  ({})\n",
                            pm.current_model, pm.current_base_url
                        ),
                        Theme::muted(),
                    )));
                }
                for (i, p) in pm.providers.iter().enumerate() {
                    let sel = i == pm.prov_idx;
                    let is_active = pm.active_provider.as_deref() == Some(p.name.as_str());
                    let key_tag = if p.has_key { "key" } else { "no-key" };
                    let marker = if is_active { "●" } else { "○" };
                    let style = if sel {
                        Style::default()
                            .fg(Color::White)
                            .bg(Color::Rgb(42, 46, 66))
                            .add_modifier(Modifier::BOLD)
                    } else if is_active {
                        Theme::accent_bold()
                    } else {
                        Theme::text()
                    };
                    lines.push(Line::from(Span::styled(
                        format!(" {marker} {:<14} [{key_tag:<6}]  {}", p.name, p.base_url),
                        style,
                    )));
                }
                let add_sel = pm.prov_idx == pm.providers.len();
                lines.push(Line::from(Span::styled(
                    " + Add provider (OpenRouter / OpenAI / DeepSeek / Groq / Gemini / Ollama / Custom)",
                    if add_sel {
                        Style::default()
                            .fg(Color::White)
                            .bg(Color::Rgb(42, 46, 66))
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(Theme::ACCENT)
                    },
                )));
            }
            ProviderTab::Models => {
                let status = if pm.models_loading {
                    format!(" Fetching {}/models…", pm.models_base_url)
                } else if let Some(ref err) = pm.models_error {
                    format!(" Error fetching /models: {err}")
                } else {
                    format!(
                        " {} models from {}  |  filter: {}",
                        pm.filtered_models().len(),
                        pm.models_provider,
                        if pm.model_filter.is_empty() {
                            "(type to filter)"
                        } else {
                            pm.model_filter.as_str()
                        }
                    )
                };
                lines.push(Line::from(Span::styled(
                    status,
                    if pm.models_error.is_some() {
                        Style::default().fg(Theme::DANGER)
                    } else {
                        Theme::muted()
                    },
                )));

                let filtered = pm.filtered_models();
                let list_h = inner_h.saturating_sub(1).max(3);
                let scroll_start = if pm.model_idx >= list_h {
                    pm.model_idx + 1 - list_h
                } else {
                    0
                };
                for (offset, m) in filtered
                    .iter()
                    .skip(scroll_start)
                    .take(list_h)
                    .enumerate()
                {
                    let real_i = scroll_start + offset;
                    let sel = real_i == pm.model_idx;
                    let is_cur = *m == pm.current_model;
                    let prefix = if is_cur { "● " } else { "  " };
                    let style = if sel {
                        Style::default()
                            .fg(Color::White)
                            .bg(Color::Rgb(42, 46, 66))
                            .add_modifier(Modifier::BOLD)
                    } else if is_cur {
                        Theme::accent_bold()
                    } else {
                        Theme::text()
                    };
                    lines.push(Line::from(Span::styled(format!(" {prefix}{m}"), style)));
                }
                if !pm.models_loading && filtered.is_empty() {
                    if !pm.model_filter.trim().is_empty() {
                        lines.push(Line::from(Span::styled(
                            format!(" (press Enter to use custom model: {})", pm.model_filter.trim()),
                            Style::default().fg(Theme::ACCENT),
                        )));
                    } else {
                        lines.push(Line::from(Span::styled(
                            " (no models returned — press r to retry or type a model name)",
                            Theme::muted(),
                        )));
                    }
                }
            }
            ProviderTab::AddForm => {
                let (preset_name, _, _) = PROVIDER_PRESETS[pm.preset_idx % PROVIDER_PRESETS.len()];
                let masked_key = "•".repeat(pm.add_api_key.chars().count());
                let field_line = |idx: usize, label: &str, val: &str, hint: &str| {
                    let active = pm.add_field == idx;
                    let prefix = if active { "▸ " } else { "  " };
                    let st = if active {
                        Theme::accent_bold()
                    } else {
                        Theme::text()
                    };
                    Line::from(vec![
                        Span::styled(format!("{prefix}{label:<12}: "), st),
                        Span::styled(
                            format!("{val:<36}"),
                            if active {
                                Style::default()
                                    .fg(Color::White)
                                    .add_modifier(Modifier::BOLD)
                            } else {
                                Theme::muted()
                            },
                        ),
                        Span::styled(hint.to_string(), Theme::muted()),
                    ])
                };
                lines.push(field_line(0, "Preset", preset_name, "←/→"));
                lines.push(field_line(1, "Name", &pm.add_name, "e.g. groq"));
                lines.push(field_line(2, "Base URL", &pm.add_base_url, "OpenAI /v1"));
                lines.push(field_line(3, "API Key", &masked_key, "optional"));
                lines.push(field_line(4, "API Key Env", &pm.add_api_key_env, "e.g. GROQ_API_KEY"));
            }
        }

        let footer = match pm.tab {
            ProviderTab::Providers => {
                " [↑↓] Select  [Enter] Use & fetch /models  [a] Add  [Tab] Models  [Esc] Close"
            }
            ProviderTab::Models => {
                " [type] Filter  [↑↓] Scroll  [Enter] Use model  [r] Re-fetch  [Tab] Providers  [Esc] Close"
            }
            ProviderTab::AddForm => {
                " [↑↓/Tab] Field  [←→] Preset  [Enter] Save & fetch /models  [Esc] Back"
            }
        };

        let mut body = lines;
        while body.len() < rect.height.saturating_sub(3) as usize {
            body.push(Line::raw(""));
        }
        body.push(Line::from(Span::styled(footer, Theme::accent_bold())));

        f.render_widget(
            Paragraph::new(body).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .title(" Providers & Models "),
            ),
            rect,
        );
    }

    fn render_settings_modal(&self, f: &mut Frame, area: Rect) {
        let Some(state) = &self.settings_modal else {
            return;
        };
        let rect = area;
        f.render_widget(Clear, rect);

        let display_val = |v: &str| {
            if v.trim().is_empty() {
                "(default — omitted)".to_string()
            } else {
                v.to_string()
            }
        };

        let row = |idx: usize, label: &str, val: String, hint: &str| {
            let active = state.field == idx;
            let prefix = if active { "▸ " } else { "  " };
            let st = if active {
                Theme::accent_bold()
            } else {
                Theme::text()
            };
            Line::from(vec![
                Span::styled(format!("{prefix}{label:<18}: "), st),
                Span::styled(
                    format!("{val:<22}"),
                    if active {
                        Style::default().fg(Color::White).add_modifier(Modifier::BOLD)
                    } else {
                        Theme::muted()
                    },
                ),
                Span::styled(hint.to_string(), Theme::muted()),
            ])
        };

        let lines = vec![
            Line::from(Span::styled(
                " Model & generation parameters (saved to ~/.config/fastness/config.toml)",
                Theme::muted(),
            )),
            Line::raw(""),
            row(0, "Model", state.model.clone(), "type"),
            row(1, "Reasoning Effort", display_val(&state.reasoning_effort), "←/→ low|medium|high"),
            row(2, "Temperature", display_val(&state.temperature), "←/→ 0.0–2.0"),
            row(3, "Top P", display_val(&state.top_p), "←/→ 0.05–1.0"),
            row(4, "Max Tokens", display_val(&state.max_tokens), "type"),
            row(5, "Lazy Unload Turns", state.lazy_unload_turns.clone(), "←/→ 0=never"),
            row(6, "Spill Threshold", state.spill_threshold_chars.clone(), "chars"),
            Line::raw(""),
            Line::from(Span::styled(
                " [↑↓/Tab] Field   [←→] Adjust   [Enter] Save & apply   [Esc] Cancel",
                Theme::accent_bold(),
            )),
        ];

        f.render_widget(
            Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(" /settings — Model Settings "),
            ),
            rect,
        );
    }

    fn render_setup_modal(&self, f: &mut Frame, area: Rect) {
        let Some(state) = &self.setup else {
            return;
        };
        let rect = centered_rect(area, 64.min(area.width.saturating_sub(4)), 12);
        f.render_widget(Clear, rect);

        let masked_key = if state.api_key.is_empty() {
            "(empty — type or press Esc to use env/local)".to_string()
        } else {
            "•".repeat(state.api_key.len().min(36))
        };

        let row = |idx: usize, label: &str, val: String| {
            let active = state.field == idx;
            let prefix = if active { "▸ " } else { "  " };
            let st = if active { Theme::accent_bold() } else { Theme::text() };
            Line::from(vec![
                Span::styled(format!("{prefix}{label:<10}: "), st),
                Span::styled(val, if active { Style::default().fg(Color::White) } else { Theme::muted() }),
            ])
        };

        let lines = vec![
            Line::from(Span::styled(
                " Configure OpenAI-compatible API (saved to ~/.config/fastness/config.toml)",
                Theme::muted(),
            )),
            Line::raw(""),
            row(0, "Base URL", state.base_url.clone()),
            row(1, "API Key", masked_key),
            row(2, "Model", state.model.clone()),
            Line::raw(""),
            Line::from(Span::styled(
                " [Tab/↑↓] Switch field   [Enter] Save & continue   [Esc] Skip",
                Theme::accent_bold(),
            )),
        ];

        f.render_widget(
            Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(" fastness First-Run Setup "),
            ),
            rect,
        );
    }

    fn filtered_skill_commands(&self) -> Vec<&SkillSummary> {
        if self.slash_dismissed {
            return vec![];
        }
        let Some(rest) = self.input.strip_prefix("/use ") else {
            return vec![];
        };
        let q = rest.trim().to_lowercase();
        self.skills
            .iter()
            .filter(|s| q.is_empty() || s.name.to_lowercase().contains(&q))
            .take(15)
            .collect()
    }

    fn render_skill_menu(&self, f: &mut Frame, input_area: Rect) {
        let matches = self.filtered_skill_commands();
        let h = (matches.len() as u16 + 2).min(input_area.y.saturating_sub(1).max(3));
        let max_w = input_area.width.saturating_sub(4).min(56);
        let rect = Rect {
            x: input_area.x + 2,
            y: input_area.y.saturating_sub(h),
            width: max_w,
            height: h,
        };
        f.render_widget(Clear, rect);
        let selected = self.slash_idx.min(matches.len().saturating_sub(1));
        let scroll_start = selected.saturating_sub((h.saturating_sub(3)) as usize);
        let items: Vec<ListItem> = matches
            .iter()
            .enumerate()
            .skip(scroll_start)
            .map(|(i, sk)| {
                let mark = if sk.loaded { "●" } else { "○" };
                let label = format!(" {mark} {} ", sk.name);
                if i == selected {
                    ListItem::new(Span::styled(
                        label,
                        Style::default().fg(Color::Black).bg(Theme::ACCENT),
                    ))
                } else {
                    ListItem::new(Span::styled(label, Theme::text()))
                }
            })
            .collect();
        f.render_widget(
            List::new(items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(" /use <skill> (↑↓ · Tab/Enter load · Esc close) "),
            ),
            rect,
        );
    }

    fn render_artifact_modal(&self, f: &mut Frame, area: Rect) {
        let Some(selected) = self.artifact_modal else {
            return;
        };
        let rect = centered_rect(area, 76.min(area.width.saturating_sub(4)), 14);
        f.render_widget(Clear, rect);
        let items: Vec<ListItem> = self
            .artifacts
            .iter()
            .enumerate()
            .map(|(i, (title, path))| {
                let st = if i == selected {
                    Style::default().fg(Color::Black).bg(Theme::ACCENT)
                } else {
                    Theme::text()
                };
                ListItem::new(Span::styled(format!(" {title}  ({path}) "), st))
            })
            .collect();
        f.render_widget(
            List::new(items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(" /artifact — [O/Enter] Open  [A] Accept  [D] Decline  [Esc] Close "),
            ),
            rect,
        );
    }

    fn render_artifact_viewer(&self, f: &mut Frame, area: Rect) {
        let Some((title, content, scroll)) = &self.artifact_viewer else {
            return;
        };
        let rect = area;
        f.render_widget(Clear, rect);
        let rendered = render_markdown(content, " ");
        let p = Paragraph::new(rendered)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(format!(
                        " {title} — [↑↓/PgUp/Dn] Scroll  [A] Accept  [D] Decline  [Esc] Close "
                    )),
            )
            .wrap(Wrap { trim: false })
            .scroll((*scroll, 0));
        f.render_widget(p, rect);
    }

    fn render_queue_modal(&self, f: &mut Frame, area: Rect) {
        let Some(selected) = self.queue_modal else {
            return;
        };
        let rect = centered_rect(area, 72.min(area.width.saturating_sub(4)), 14);
        f.render_widget(Clear, rect);
        let items: Vec<ListItem> = self
            .queued_prompts
            .iter()
            .enumerate()
            .map(|(i, msg)| {
                let preview: String = msg.chars().take(58).collect();
                let st = if i == selected {
                    Style::default().fg(Color::Black).bg(Theme::ACCENT)
                } else {
                    Theme::text()
                };
                ListItem::new(Span::styled(format!(" #{:<2} {preview}", i + 1), st))
            })
            .collect();
        f.render_widget(
            List::new(items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(" Queue ([s/Enter] steer · [d/Del] remove · [Esc] close) "),
            ),
            rect,
        );
    }

    fn render_sessions_modal(&self, f: &mut Frame, area: Rect) {
        let Some((list, idx)) = &self.sessions_picker else {
            return;
        };
        let modal_h = 16.min(area.height.saturating_sub(4)).max(6);
        let rect = centered_rect(area, 76.min(area.width.saturating_sub(4)), modal_h);
        f.render_widget(Clear, rect);
        let inner_h = modal_h.saturating_sub(2) as usize;
        let selected = (*idx).min(list.len().saturating_sub(1));
        let scroll_start = selected.saturating_sub(inner_h.saturating_sub(1));

        let items: Vec<ListItem> = list
            .iter()
            .enumerate()
            .skip(scroll_start)
            .take(inner_h)
            .map(|(i, s)| {
                let st = if i == selected {
                    Style::default()
                        .fg(Color::Black)
                        .bg(Theme::ACCENT)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Theme::text()
                };
                let dir_tag = s
                    .cwd
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .map(|n| format!("[{n}] "))
                    .unwrap_or_default();
                let label = s
                    .title
                    .as_deref()
                    .filter(|t| !t.is_empty())
                    .unwrap_or(&s.preview);
                ListItem::new(Span::styled(
                    format!(
                        " {}  ({:>2})  {dir_tag}{label}",
                        s.id, s.message_count
                    ),
                    st,
                ))
            })
            .collect();
        f.render_widget(
            List::new(items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(format!(
                        " Sessions ({}/{}) — ↑↓/wheel · Enter resume · Esc close ",
                        selected + 1,
                        list.len()
                    )),
            ),
            rect,
        );
    }
}

fn centered_rect(area: Rect, w: u16, h: u16) -> Rect {
    Rect {
        x: area.x + area.width.saturating_sub(w) / 2,
        y: area.y + area.height.saturating_sub(h) / 2,
        width: w,
        height: h,
    }
}

fn format_k(tokens: usize) -> String {
    if tokens >= 1000 {
        format!("{:.1}k", tokens as f64 / 1000.0)
    } else {
        tokens.to_string()
    }
}

/// Pre-wrap a styled `Line` into visual rows of at most `max_width` columns,
/// preferring word boundaries so words never get chopped mid-word.
/// Preserves every `Span` style. Allows true O(viewport_height) chat rendering.
fn wrap_line_styled(line: Line<'static>, max_width: usize) -> Vec<Line<'static>> {
    if max_width == 0 || line.spans.is_empty() || line.width() <= max_width {
        return vec![line];
    }

    // Flatten into styled word/space tokens so wrapping always respects word boundaries.
    let mut tokens: Vec<(String, Style, usize, bool)> = Vec::new(); // (text, style, width, is_ws)
    for span in line.spans {
        let style = span.style;
        let mut buf = String::new();
        let mut buf_w = 0usize;
        let mut buf_ws = false;
        let mut first = true;

        for ch in span.content.chars() {
            let cw = char_col_width(ch);
            let is_ws = ch.is_whitespace();
            if first {
                buf_ws = is_ws;
                first = false;
            } else if is_ws != buf_ws {
                tokens.push((std::mem::take(&mut buf), style, buf_w, buf_ws));
                buf_w = 0;
                buf_ws = is_ws;
            }
            buf.push(ch);
            buf_w += cw;
        }
        if !buf.is_empty() {
            tokens.push((buf, style, buf_w, buf_ws));
        }
    }

    // Preserve hanging indent on continuation rows so wrapped lines stay aligned.
    let indent_w = {
        let mut w = 0usize;
        let mut idx = 0usize;
        while idx < tokens.len() && tokens[idx].3 {
            w += tokens[idx].2;
            idx += 1;
        }
        if let Some((tok, _, tw, false)) = tokens.get(idx) {
            let is_bullet = matches!(tok.as_str(), "•" | "·" | "-" | "*" | "▸" | "▾");
            let is_numbered = tok.len() >= 2
                && tok.ends_with('.')
                && tok[..tok.len() - 1].chars().all(|c| c.is_ascii_digit());
            if is_bullet || is_numbered {
                w += *tw;
                if let Some((_, _, spw, true)) = tokens.get(idx + 1) {
                    w += *spw;
                }
            }
        }
        w.min(max_width.saturating_div(3)).min(12)
    };
    let indent_str = if indent_w > 0 {
        Some(" ".repeat(indent_w))
    } else {
        None
    };

    let push_new_row =
        |rows: &mut Vec<Line<'static>>, cur_spans: &mut Vec<Span<'static>>, cur_w: &mut usize| {
            rows.push(Line::from(std::mem::take(cur_spans)));
            if let Some(ref pad) = indent_str {
                cur_spans.push(Span::raw(pad.clone()));
                *cur_w = indent_w;
            } else {
                *cur_w = 0;
            }
        };

    let mut rows: Vec<Line<'static>> = Vec::new();
    let mut cur_spans: Vec<Span<'static>> = Vec::new();
    let mut cur_w = 0usize;

    for (text, style, tw, is_ws) in tokens {
        // Drop leading spaces created by a line break so continuation lines align cleanly.
        if is_ws && !rows.is_empty() && cur_w == indent_w {
            continue;
        }
        if cur_w + tw <= max_width {
            cur_spans.push(Span::styled(text, style));
            cur_w += tw;
            continue;
        }
        if is_ws {
            // Drop wrapping whitespace cleanly at the line break.
            if !cur_spans.is_empty() {
                push_new_row(&mut rows, &mut cur_spans, &mut cur_w);
            }
            continue;
        }
        if cur_w > indent_w || (rows.is_empty() && cur_w > 0) {
            push_new_row(&mut rows, &mut cur_spans, &mut cur_w);
        }
        let avail = max_width.saturating_sub(cur_w).max(1);
        if tw <= avail {
            cur_spans.push(Span::styled(text, style));
            cur_w += tw;
        } else {
            // Single token wider than available width: hard-break by character.
            let mut chunk = String::new();
            let mut cw_sum = 0usize;
            for ch in text.chars() {
                let cw = char_col_width(ch);
                let line_avail = max_width.saturating_sub(cur_w).max(1);
                if cw_sum + cw > line_avail && cw_sum > 0 {
                    cur_spans.push(Span::styled(std::mem::take(&mut chunk), style));
                    push_new_row(&mut rows, &mut cur_spans, &mut cur_w);
                    cw_sum = 0;
                }
                chunk.push(ch);
                cw_sum += cw;
            }
            if !chunk.is_empty() {
                cur_spans.push(Span::styled(chunk, style));
                cur_w += cw_sum;
            }
        }
    }

    if !cur_spans.is_empty() || rows.is_empty() {
        rows.push(Line::from(cur_spans));
    }
    rows
}

/// Pre-wrap input text to `inner_width` and track the exact visual row containing the cursor.
fn wrap_input_lines(
    input: &str,
    cursor_pos: usize,
    inner_width: usize,
    cursor_glyph: &str,
) -> (Vec<Line<'static>>, usize) {
    let w = inner_width.max(1);
    let mut pos = cursor_pos.min(input.len());
    while pos > 0 && !input.is_char_boundary(pos) {
        pos -= 1;
    }

    let mut rows: Vec<Line<'static>> = Vec::new();
    let mut cur_spans: Vec<Span<'static>> = Vec::new();
    let mut cur_buf = String::new();
    let mut cur_w = 0usize;
    let mut cursor_row = 0usize;
    let mut cursor_placed = false;

    let flush_buf = |spans: &mut Vec<Span<'static>>, buf: &mut String| {
        if !buf.is_empty() {
            spans.push(Span::styled(std::mem::take(buf), Theme::text()));
        }
    };

    for (idx, ch) in input.char_indices() {
        if !cursor_placed && idx == pos {
            if cur_w + 1 > w && cur_w > 0 {
                flush_buf(&mut cur_spans, &mut cur_buf);
                rows.push(Line::from(std::mem::take(&mut cur_spans)));
                cur_w = 0;
            }
            flush_buf(&mut cur_spans, &mut cur_buf);
            cursor_row = rows.len();
            cur_spans.push(Span::styled(cursor_glyph.to_string(), Theme::accent_bold()));
            cur_w += 1;
            cursor_placed = true;
        }

        if ch == '\n' {
            flush_buf(&mut cur_spans, &mut cur_buf);
            rows.push(Line::from(std::mem::take(&mut cur_spans)));
            cur_w = 0;
            continue;
        }

        let cw = char_col_width(ch);
        if cur_w + cw > w && cur_w > 0 {
            flush_buf(&mut cur_spans, &mut cur_buf);
            rows.push(Line::from(std::mem::take(&mut cur_spans)));
            cur_w = 0;
        }
        cur_buf.push(ch);
        cur_w += cw;
    }

    if !cursor_placed {
        if cur_w + 1 > w && cur_w > 0 {
            flush_buf(&mut cur_spans, &mut cur_buf);
            rows.push(Line::from(std::mem::take(&mut cur_spans)));
        }
        flush_buf(&mut cur_spans, &mut cur_buf);
        cursor_row = rows.len();
        cur_spans.push(Span::styled(cursor_glyph.to_string(), Theme::accent_bold()));
    }

    flush_buf(&mut cur_spans, &mut cur_buf);
    rows.push(Line::from(cur_spans));

    (rows, cursor_row)
}

/// Approximate terminal column width (box-drawing, arrows, bullets, middle dot = 1 col; CJK/emoji = 2 cols).
fn char_col_width(ch: char) -> usize {
    if ch.is_ascii() {
        return 1;
    }
    let u = ch as u32;
    // Box Drawing, Block Elements, Geometric Shapes, Misc Symbols (✓, ▸, ▾, ○, ●), Dingbats, General Punctuation (·, …, –, —)
    if (0x2000..=0x27BF).contains(&u) || (0x2B00..=0x2BFF).contains(&u) || (0x00A0..=0x024F).contains(&u) {
        1
    } else {
        2
    }
}
