pub mod markdown;
pub mod theme;

use crate::config::Config;
use crate::session::{SessionInfo, SessionStore};
use crate::tools::fs_extra::list_workspace_files;
use crate::types::{TodoItem,
    AgentEvent, ApprovalDecision, ApprovalRequest, AskUserRequest, BgProcessSnapshot,
    DiffFileEntry, McpServerStatus, Message, ProviderSummary, Role, SkillSummary, TokenBreakdown,
    ToolCard, ToolCardStatus, ToolListItem, UiCommand, UsageStats,
};
use crate::ui::markdown::render_markdown;
use crate::ui::theme::Theme;
use anyhow::Result;
use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event,
    EventStream, KeyCode, KeyEvent, KeyModifiers, KeyboardEnhancementFlags, MouseButton,
    MouseEventKind, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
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
use ratatui::widgets::{
    Block, Borders, Clear, Gauge, List, ListItem, Paragraph, Scrollbar, ScrollbarOrientation,
    ScrollbarState, Wrap,
};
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffMode {
    Unified,
    Split,
}

#[derive(Debug, Clone)]
struct DiffViewerState {
    repo_path: String,
    files: Vec<DiffFileEntry>,
    file_idx: usize,
    scroll_y: u16,
    mode: DiffMode,
    focus_files: bool,
    files_rect: Rect,
    unified_btn: Rect,
    split_btn: Rect,
    // Render cache: prevents re-running syntect on every frame/scroll
    cached_lines: Vec<Line<'static>>,
    cached_file_idx: usize,
    cached_mode: DiffMode,
    cached_width: usize,
    // In-viewer `/` search
    search_active: bool,
    search_query: String,
    search_matches: Vec<usize>,
    search_idx: usize,
}

#[derive(Debug, Clone)]
struct McpModalState {
    selected: usize,
    adding: bool,
    field: usize, // 0=transport (stdio|http), 1=name, 2=cmd_or_url, 3=args
    transport_http: bool,
    name: String,
    target: String,
    args: String,
}

#[derive(Debug, Clone)]
struct PsModalState {
    selected: usize,
    logs_id: String,
    logs_command: String,
    logs_status: String,
    logs_text: String,
    log_scroll: u16,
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

fn mode_badge_color(name: &str, color: Option<&str>) -> Color {
    match color.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("accent") | Some("blue") => Theme::ACCENT,
        Some("reasoning") | Some("purple") | Some("magenta") => Theme::REASONING,
        Some("ok") | Some("green") => Theme::OK,
        Some("warn") | Some("yellow") | Some("amber") => Theme::WARN,
        Some("danger") | Some("err") | Some("red") => Theme::DANGER,
        Some("cyan") | Some("teal") => Color::Cyan,
        _ => match name {
            "plan" => Theme::REASONING,
            "build" => Theme::ACCENT,
            _ => Theme::OK,
        },
    }
}

// (command, arg_hint, description)
// If arg_hint is non-empty, pressing Tab inserts a trailing space; pressing Enter inserts space when required (`<...>`).
const SLASH_COMMANDS: &[(&str, &str, &str)] = &[
    ("/help", "", "Show all commands & shortcuts"),
    ("/tools", "", "List active & lazy tools"),
    ("/load", "<names>", "Load lazy tool(s) or skill(s)"),
    ("/unload", "<names|all>", "Unload lazy tool(s) or `all`"),
    ("/skills", "", "List discovered skills"),
    ("/use", "<skill>", "Load a skill into context"),
    ("/agents", "<new|delete|reload|name>", "List/switch modes or chat to create one"),
    ("/plan", "<task>", "Create a plan in temp (keeps repo clean)"),
    ("/open", "<path>", "Open file in full-screen viewer"),
    ("/artifact", "", "Review artifacts (Open / Accept / Decline)"),
    ("/diff", "", "Full-screen git diff viewer (0 LLM tokens)"),
    ("/status", "", "Show git status --short (0 LLM tokens)"),
    ("/copy", "[code]", "Copy last AI reply (or code block)"),
    ("/ps", "", "Background processes & live logs"),
    ("/image", "<path> [q]", "Attach & send image (or use @file.png)"),
    ("/queue", "", "Manage queued prompts (steer / delete)"),
    ("/find", "<text>", "Search & jump in chat history"),
    ("/undo", "", "Rewind last chat turn & revert its file edits"),
    ("/compact", "", "Summarize history & unload lazy tools"),
    ("/auto", "", "Toggle ASK / AUTO mode"),
    ("/model", "[name]", "Pick model (auto-fetch /models) or pass name"),
    ("/provider", "", "Choose/add provider & fetch /models"),
    ("/profile", "<name>", "Switch named config profile"),
    ("/settings", "", "Model settings (effort, temp, top_p, max_tokens)"),
    ("/mcp", "", "Show MCP server statuses"),
    ("/sessions", "", "Pick a previous session to resume"),
    ("/resume", "[id|latest]", "Resume latest session (or pass ID)"),
    ("/inspector", "", "Toggle right Inspector panel"),
    ("/think", "", "Expand / collapse reasoning blocks"),
    ("/new", "", "Start a fresh session"),
    ("/clear", "", "Clear chat & start a fresh session"),
    ("/quit", "", "Exit fastness"),
];

struct SetupState {
    base_url: String,
    api_key: String,
    model: String,
    field: usize, // 0=base_url, 1=api_key, 2=model
}

#[derive(Debug, Clone)]
struct SettingsState {
    base_url: String,
    api_key: String,
    model: String,
    reasoning_effort: String, // "" = default, or "low"|"medium"|"high"
    temperature: String,
    top_p: String,
    max_tokens: String,
    max_context_tokens: String,
    compact_threshold_ratio: String,
    max_steps_per_turn: String,
    lazy_unload_turns: String,
    auto_copy_on_select: bool,
    spill_threshold_chars: String,
    searxng_url: String,
    chrome_path: String,
    input_cost_per_1m: String,
    output_cost_per_1m: String,
    cached_cost_per_1m: String,
    field: usize,
}

impl SettingsState {
    fn from_config(cfg: &Config) -> Self {
        Self {
            base_url: cfg.base_url.clone(),
            api_key: cfg.api_key.clone(),
            model: cfg.model.clone(),
            reasoning_effort: cfg.reasoning_effort.clone().unwrap_or_default(),
            temperature: cfg.temperature.map(|v| format!("{v:.2}")).unwrap_or_default(),
            top_p: cfg.top_p.map(|v| format!("{v:.2}")).unwrap_or_default(),
            max_tokens: cfg.max_tokens.map(|v| v.to_string()).unwrap_or_default(),
            max_context_tokens: cfg.max_context_tokens.to_string(),
            compact_threshold_ratio: format!("{:.2}", cfg.compact_threshold_ratio),
            max_steps_per_turn: cfg.max_steps_per_turn.to_string(),
            lazy_unload_turns: cfg.lazy_unload_turns.to_string(),
            auto_copy_on_select: cfg.auto_copy_on_select,
            spill_threshold_chars: cfg.spill_threshold_chars.to_string(),
            searxng_url: cfg.searxng_url.clone().unwrap_or_default(),
            chrome_path: cfg.chrome_path.clone().unwrap_or_default(),
            input_cost_per_1m: format!("{}", cfg.input_cost_per_1m),
            output_cost_per_1m: format!("{}", cfg.output_cost_per_1m),
            cached_cost_per_1m: format!("{}", cfg.cached_cost_per_1m),
            field: 3,
        }
    }

    fn field_mut(&mut self, idx: usize) -> &mut String {
        match idx {
            0 => &mut self.base_url,
            1 => &mut self.api_key,
            2 => &mut self.model,
            3 => &mut self.reasoning_effort,
            4 => &mut self.temperature,
            5 => &mut self.top_p,
            6 => &mut self.max_tokens,
            7 => &mut self.max_context_tokens,
            8 => &mut self.compact_threshold_ratio,
            9 => &mut self.max_steps_per_turn,
            10 => &mut self.lazy_unload_turns,
            11 => &mut self.spill_threshold_chars,
            12 => &mut self.searxng_url,
            13 => &mut self.chrome_path,
            14 => &mut self.input_cost_per_1m,
            15 => &mut self.output_cost_per_1m,
            _ => &mut self.cached_cost_per_1m,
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
    pub active_mode_name: String,
    pub active_mode_color: Option<String>,
    pub custom_modes: Vec<(String, String, bool)>,
    pub show_inspector: bool,
    pub expand_thinking: bool,
    pub expand_tools: bool,
    expanded_cards: HashSet<String>,
    card_hitboxes: Vec<(usize, usize, String)>, // (visual_start, visual_end, card_id)
    chat_rect: Rect,
    // Chat text selection (terminal-like drag select + copy)
    sel_anchor: Option<(usize, usize)>, // (visual_row, col_in_chat)
    sel_cursor: Option<(usize, usize)>, // (visual_row, col_in_chat)
    sel_dragging: bool,
    sel_down_pos: Option<(u16, u16)>,
    last_chat_click: Option<(std::time::Instant, usize, usize)>,
    visible_chat_lines: Vec<Line<'static>>,
    visible_chat_start: usize,
    auto_copy_on_select: bool,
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
    generating_tool: Option<(String, usize, String)>,
    scroll_offset: u16,
    max_scroll: u16,
    auto_scroll: bool,

    input: String,
    cursor_pos: usize,
    pending_images: Vec<(String, String)>, // (label, data_url)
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
    todos: Vec<TodoItem>,

    // Overlays
    approval: Option<ApprovalRequest>,
    ask_user: Option<(AskUserRequest, usize, bool, String)>, // (req, selected_idx, typing_other, custom_text)
    setup: Option<SetupState>,
    settings_saved: SettingsState,
    settings_modal: Option<SettingsState>,
    provider_modal: Option<ProviderModalState>,
    sessions_picker: Option<(Vec<SessionInfo>, usize)>,
    session_rename: Option<(String, String)>, // (id, buffer)
    session_confirm_delete: Option<String>,   // session id awaiting second d / y
    git_branch: Option<String>,
    git_dirty: usize,
    git_badge_rect: Rect,
    queue_modal: Option<usize>,
    artifacts: Vec<(String, String)>, // (title, full_path)
    artifact_modal: Option<usize>,
    artifact_viewer: Option<(String, String, u16)>, // (title, content, scroll)
    artifact_search_active: bool,
    artifact_search_query: String,
    artifact_search_matches: Vec<usize>,
    artifact_search_idx: usize,
    diff_viewer: Option<DiffViewerState>,
    bg_processes: Vec<BgProcessSnapshot>,
    ps_modal: Option<PsModalState>,
    mcp_modal: Option<McpModalState>,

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
            active_mode_name: "build".to_string(),
            active_mode_color: None,
            custom_modes: cfg
                .modes
                .iter()
                .map(|(n, m)| (n.clone(), m.description.clone(), m.read_only))
                .collect(),
            show_inspector: true,
            expand_thinking: false,
            expand_tools: false,
            expanded_cards: HashSet::new(),
            card_hitboxes: Vec::new(),
            chat_rect: Rect::default(),
            sel_anchor: None,
            sel_cursor: None,
            sel_dragging: false,
            sel_down_pos: None,
            last_chat_click: None,
            visible_chat_lines: Vec::new(),
            visible_chat_start: 0,
            auto_copy_on_select: cfg.auto_copy_on_select,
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
            pending_images: Vec::new(),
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
            todos: Vec::new(),
            approval: None,
            ask_user: None,
            setup,
            settings_saved: SettingsState::from_config(cfg),
            settings_modal: None,
            provider_modal: None,
            sessions_picker: None,
            session_rename: None,
            session_confirm_delete: None,
            git_branch: None,
            git_dirty: 0,
            git_badge_rect: Rect::default(),
            queue_modal: None,
            artifacts: Vec::new(),
            artifact_modal: None,
            artifact_viewer: None,
            artifact_search_active: false,
            artifact_search_query: String::new(),
            artifact_search_matches: Vec::new(),
            artifact_search_idx: 0,
            diff_viewer: None,
            bg_processes: Vec::new(),
            ps_modal: None,
            mcp_modal: None,
            cmd_tx,
            evt_rx,
            should_quit: false,
        }
    }

    pub async fn run(&mut self) -> Result<()> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(
            stdout,
            EnterAlternateScreen,
            EnableMouseCapture,
            EnableBracketedPaste
        )?;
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
                DisableBracketedPaste,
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
                    let has_overlay = self.approval.is_some()
                        || self.ask_user.is_some()
                        || self.setup.is_some()
                        || self.settings_modal.is_some()
                        || self.provider_modal.is_some()
                        || self.diff_viewer.is_some()
                        || self.artifact_modal.is_some()
                        || self.artifact_viewer.is_some()
                        || self.queue_modal.is_some()
                        || self.sessions_picker.is_some();
                    if !has_overlay {
                        let prev_blink = (self.cursor_tick / 6) % 2;
                        self.cursor_tick = self.cursor_tick.wrapping_add(1);
                        let next_blink = (self.cursor_tick / 6) % 2;
                        if prev_blink != next_blink {
                            needs_redraw = true;
                        }
                    }
                    if self.busy {
                        self.spinner_tick = self.spinner_tick.wrapping_add(1);
                        if !has_overlay {
                            needs_redraw = true;
                        }
                    }
                }
                Some(Ok(evt)) = events.next() => {
                    match evt {
                        Event::Key(key) => {
                            self.handle_key(key);
                            needs_redraw = true;
                        }
                        Event::Paste(text) => {
                            self.handle_paste(&text);
                            needs_redraw = true;
                        }
                        Event::Mouse(mouse) => match mouse.kind {
                            MouseEventKind::ScrollUp => {
                                if let Some(dv) = self.diff_viewer.as_mut() {
                                    if mouse.column >= dv.files_rect.x {
                                        dv.file_idx = dv.file_idx.saturating_sub(1);
                                        dv.scroll_y = 0;
                                    } else {
                                        dv.scroll_y = dv.scroll_y.saturating_sub(3);
                                    }
                                } else if let Some((_list, idx)) = self.sessions_picker.as_mut() {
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
                                if let Some(dv) = self.diff_viewer.as_mut() {
                                    if mouse.column >= dv.files_rect.x {
                                        if dv.file_idx + 1 < dv.files.len() {
                                            dv.file_idx += 1;
                                            dv.scroll_y = 0;
                                        }
                                    } else {
                                        dv.scroll_y = dv.scroll_y.saturating_add(3);
                                    }
                                } else if let Some((list, idx)) = self.sessions_picker.as_mut() {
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
                                if let Some(dv) = self.diff_viewer.as_mut() {
                                    let in_rect = |r: Rect| {
                                        mouse.column >= r.x
                                            && mouse.column < r.x + r.width
                                            && mouse.row >= r.y
                                            && mouse.row < r.y + r.height
                                    };
                                    if in_rect(dv.unified_btn) {
                                        dv.mode = DiffMode::Unified;
                                    } else if in_rect(dv.split_btn) {
                                        dv.mode = DiffMode::Split;
                                    } else if mouse.column >= dv.files_rect.x
                                        && mouse.column < dv.files_rect.x + dv.files_rect.width
                                        && mouse.row > dv.files_rect.y
                                        && mouse.row < dv.files_rect.y + dv.files_rect.height.saturating_sub(1)
                                    {
                                        let inner_h = dv.files_rect.height.saturating_sub(2) as usize;
                                        let scroll_start = dv.file_idx.saturating_sub(inner_h.saturating_sub(1));
                                        let clicked = scroll_start + (mouse.row - dv.files_rect.y - 1) as usize;
                                        if clicked < dv.files.len() {
                                            dv.file_idx = clicked;
                                            dv.scroll_y = 0;
                                        }
                                    }
                                    needs_redraw = true;
                                    continue;
                                }
                                // Click git badge on header bar to open /diff
                                let gr = self.git_badge_rect;
                                if mouse.row == gr.y
                                    && gr.width > 0
                                    && mouse.column >= gr.x
                                    && mouse.column < gr.x + gr.width
                                {
                                    let _ = self.cmd_tx.send(UiCommand::SlashCommand("/diff".into()));
                                    needs_redraw = true;
                                    continue;
                                }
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
                                    let rel_x = mouse.column.saturating_sub(r.x + 1) as usize;
                                    let rel_y = (mouse.row - r.y - 1) as usize;
                                    let target_row = self.scroll_offset as usize + rel_y;
                                    let now = std::time::Instant::now();
                                    let is_double = self
                                        .last_chat_click
                                        .map(|(t, lr, lc)| {
                                            now.duration_since(t).as_millis() <= 400
                                                && lr == target_row
                                                && lc.abs_diff(rel_x) <= 1
                                        })
                                        .unwrap_or(false);
                                    self.last_chat_click = Some((now, target_row, rel_x));
                                    if is_double {
                                        if let Some((c1, c2)) = self.word_bounds_at(target_row, rel_x) {
                                            self.sel_anchor = Some((target_row, c1));
                                            self.sel_cursor = Some((target_row, c2));
                                            self.sel_dragging = false;
                                            self.sel_down_pos = None;
                                            if self.auto_copy_on_select {
                                                self.copy_selection_to_clipboard();
                                            }
                                        }
                                    } else {
                                        self.sel_anchor = Some((target_row, rel_x));
                                        self.sel_cursor = Some((target_row, rel_x));
                                        self.sel_dragging = true;
                                        self.sel_down_pos = Some((mouse.column, mouse.row));
                                    }
                                    needs_redraw = true;
                                }
                            }
                            MouseEventKind::Drag(MouseButton::Left) => {
                                if self.sel_dragging && self.has_no_fullscreen_modal() {
                                    let r = self.chat_rect;
                                    if r.width > 2 && r.height > 2 {
                                        if mouse.row <= r.y {
                                            self.auto_scroll = false;
                                            self.scroll_offset = self.scroll_offset.saturating_sub(1);
                                        } else if mouse.row >= r.y + r.height.saturating_sub(1) {
                                            self.scroll_offset = self.scroll_offset.saturating_add(1).min(self.max_scroll);
                                            if self.scroll_offset >= self.max_scroll {
                                                self.auto_scroll = true;
                                            }
                                        }
                                        let inner_max_x = r.x + r.width.saturating_sub(2);
                                        let inner_max_y = r.y + r.height.saturating_sub(2);
                                        let clamped_x = mouse.column.clamp(r.x + 1, inner_max_x);
                                        let clamped_y = mouse.row.clamp(r.y + 1, inner_max_y);
                                        let rel_x = clamped_x.saturating_sub(r.x + 1) as usize;
                                        let rel_y = clamped_y.saturating_sub(r.y + 1) as usize;
                                        let target_row = self.scroll_offset as usize + rel_y;
                                        self.sel_cursor = Some((target_row, rel_x));
                                        needs_redraw = true;
                                    }
                                }
                            }
                            MouseEventKind::Up(MouseButton::Left) => {
                                if self.sel_dragging {
                                    let dragged = self.sel_down_pos != Some((mouse.column, mouse.row))
                                        && self.sel_anchor != self.sel_cursor;
                                    self.sel_dragging = false;
                                    self.sel_down_pos = None;
                                    if dragged {
                                        if self.auto_copy_on_select {
                                            self.copy_selection_to_clipboard();
                                        }
                                    } else {
                                        // Plain click: clear selection and toggle tool card hitbox
                                        let click_row = self.sel_anchor.map(|(y, _)| y);
                                        self.clear_selection();
                                        if let Some(target_row) = click_row {
                                            if let Some((_, _, cid)) = self
                                                .card_hitboxes
                                                .iter()
                                                .find(|(s, e, _)| target_row >= *s && target_row < *e)
                                                .cloned()
                                            {
                                                if !self.expanded_cards.remove(&cid) {
                                                    self.expanded_cards.insert(cid.clone());
                                                }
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
                                            }
                                        }
                                    }
                                    needs_redraw = true;
                                }
                            }
                            MouseEventKind::Down(MouseButton::Right) => {
                                if self.has_selection() {
                                    self.copy_selection_to_clipboard();
                                    needs_redraw = true;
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
            DisableBracketedPaste,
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
            AgentEvent::ToolCallGenerating {
                name,
                args_len,
                args_preview,
            } => {
                self.generating_tool = Some((name, args_len, args_preview));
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
            AgentEvent::TodosUpdated(list) => {
                self.todos = list;
            }
            AgentEvent::ArtifactReady { path, title } => {
                if !self.artifacts.iter().any(|(_, p)| p == &path) {
                    self.artifacts.push((title.clone(), path.clone()));
                }
                self.items.push(ChatItem::Notice(format!(
                    "Artifact ready: {title} — run /artifact to Open, Accept, or Decline"
                )));
            }
            AgentEvent::DiffViewerReady { repo_path, files } => {
                self.diff_viewer = Some(DiffViewerState {
                    repo_path,
                    files,
                    file_idx: 0,
                    scroll_y: 0,
                    mode: DiffMode::Unified,
                    focus_files: false,
                    files_rect: Rect::default(),
                    unified_btn: Rect::default(),
                    split_btn: Rect::default(),
                    cached_lines: Vec::new(),
                    cached_file_idx: usize::MAX,
                    cached_mode: DiffMode::Unified,
                    cached_width: 0,
                    search_active: false,
                    search_query: String::new(),
                    search_matches: Vec::new(),
                    search_idx: 0,
                });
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
                    self.auto_scroll = true;
                    if next.starts_with('/') {
                        if let Some((cmd_part, _)) = next.split_once(' ') {
                            let maybe_skill = cmd_part.trim_start_matches('/');
                            if cmd_part == "/plan"
                                || (cmd_part == "/agents" && next.split_whitespace().nth(1) == Some("new"))
                                || self.skills.iter().any(|s| s.name == maybe_skill)
                            {
                                self.items.push(ChatItem::User(next.clone()));
                            }
                        }
                        let _ = self.cmd_tx.send(UiCommand::SlashCommand(next));
                    } else {
                        self.items.push(ChatItem::User(next.clone()));
                        let _ = self.cmd_tx.send(UiCommand::SendPrompt(next));
                    }
                }
            }
            AgentEvent::AutoModeChanged(v) => {
                self.auto_mode = v;
            }
            AgentEvent::PlanModeChanged(v) => {
                self.plan_mode = v;
                if self.active_mode_name == "build" || self.active_mode_name == "plan" {
                    self.active_mode_name = if v { "plan" } else { "build" }.to_string();
                    self.active_mode_color = None;
                }
            }
            AgentEvent::ModeChanged { name, color } => {
                self.active_mode_name = name;
                self.active_mode_color = color;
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
            AgentEvent::GitStatusUpdated {
                branch,
                dirty_count,
            } => {
                self.git_branch = branch;
                self.git_dirty = dirty_count;
            }
            AgentEvent::BgProcessesUpdated(list) => {
                self.bg_processes = list;
                if let Some(ps) = self.ps_modal.as_mut() {
                    if !self.bg_processes.is_empty() {
                        ps.selected = ps.selected.min(self.bg_processes.len() - 1);
                        let cur = &self.bg_processes[ps.selected];
                        if ps.logs_id != cur.id {
                            let id = cur.id.clone();
                            let _ = self.cmd_tx.send(UiCommand::GetBgLogs(id));
                        }
                    } else {
                        ps.selected = 0;
                        ps.logs_id.clear();
                        ps.logs_command.clear();
                        ps.logs_status.clear();
                        ps.logs_text.clear();
                    }
                }
            }
            AgentEvent::BgProcessLogs {
                id,
                command,
                status_label,
                logs,
            } => {
                if let Some(ps) = self.ps_modal.as_mut() {
                    ps.logs_id = id;
                    ps.logs_command = command;
                    ps.logs_status = status_label;
                    ps.logs_text = logs;
                }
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
        // Copy selected chat text (Ctrl+Shift+C always copies; Ctrl+C copies when text is selected)
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c') | KeyCode::Char('C'))
        {
            if key.modifiers.contains(KeyModifiers::SHIFT) {
                if self.has_selection() {
                    self.copy_selection_to_clipboard();
                }
                return;
            }
            if self.has_selection() {
                self.copy_selection_to_clipboard();
                return;
            }
            self.should_quit = true;
            return;
        }

        // Toggle right Inspector sidebar (Ctrl+B or /inspector)
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('b') {
            self.show_inspector = !self.show_inspector;
            return;
        }

        // Toggle thinking blocks
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('t') {
            self.expand_thinking = !self.expand_thinking;
            return;
        }

        // Paste image (or text) from clipboard via Ctrl+V
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('v') | KeyCode::Char('V'))
        {
            let imgs = paste_images_from_clipboard();
            if !imgs.is_empty() {
                for (name, mime, bytes) in imgs {
                    let kb = (bytes.len() + 1023) / 1024;
                    let b64 = base64_encode(&bytes);
                    let url = format!("data:{mime};base64,{b64}");
                    let label = format!("{name} ({kb} KB)");
                    self.pending_images.push((label, url));
                }
            } else if let Some(text) = paste_text_from_clipboard() {
                self.handle_paste(&text);
            }
            return;
        }

        // Open full-screen /resume session picker
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('h') {
            if self.sessions_picker.is_some() {
                self.sessions_picker = None;
            } else {
                match SessionStore::list_sessions() {
                    Ok(list) if !list.is_empty() => {
                        self.sessions_picker = Some((list, 0));
                    }
                    Ok(_) => {
                        self.items
                            .push(ChatItem::Notice("No saved sessions yet.".into()));
                    }
                    Err(e) => {
                        self.items.push(ChatItem::Error(e.to_string()));
                    }
                }
            }
            return;
        }

        // Toggle expand/collapse ALL AI process details (tools + thinking)
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('o') {
            let next = !self.expand_tools;
            self.expand_tools = next;
            self.expand_thinking = next;
            if !next {
                self.expanded_cards.clear();
            }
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

        // 1d. Full-screen /diff viewer
        if self.diff_viewer.is_some() {
            self.handle_diff_key(key);
            return;
        }

        // 1e. Full-screen /ps background process viewer
        if self.ps_modal.is_some() {
            self.handle_ps_key(key);
            return;
        }

        // 1f. Full-screen /mcp server manager
        if self.mcp_modal.is_some() {
            self.handle_mcp_key(key);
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
                    if let Some((cmd, arg_hint, _)) = slash_matches.get(self.slash_idx) {
                        self.input = if !arg_hint.is_empty() {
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
                    if let Some((cmd, arg_hint, _)) = slash_matches.get(self.slash_idx) {
                        let required_arg = arg_hint.starts_with('<');
                        if required_arg {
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
                if self.has_selection() {
                    self.clear_selection();
                } else if self.busy {
                    let _ = self.cmd_tx.send(UiCommand::CancelTurn);
                } else if !self.pending_images.is_empty() {
                    self.pending_images.clear();
                }
            }
            KeyCode::Char('x')
                if key.modifiers.contains(KeyModifiers::ALT) && !self.pending_images.is_empty() =>
            {
                self.pending_images.pop();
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
                self.refresh_at_completions();
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let start = self.current_line_start();
                self.input.drain(start..self.cursor_pos);
                self.cursor_pos = start;
                self.slash_dismissed = false;
                self.slash_idx = 0;
                self.refresh_at_completions();
            }
            KeyCode::Char('k') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let end = self.current_line_end();
                self.input.drain(self.cursor_pos..end);
                self.slash_dismissed = false;
                self.slash_idx = 0;
                self.refresh_at_completions();
            }
            KeyCode::Up => {
                if let Some(new_pos) = self.move_cursor_up() {
                    self.cursor_pos = new_pos;
                } else if let Some(idx) = self.history_idx {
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
                if let Some(new_pos) = self.move_cursor_down() {
                    self.cursor_pos = new_pos;
                } else if let Some(idx) = self.history_idx {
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
                self.refresh_at_completions();
            }
            KeyCode::Delete => {
                if self.cursor_pos < self.input.len() {
                    let next = self.next_char_boundary();
                    self.input.drain(self.cursor_pos..next);
                }
                self.slash_dismissed = false;
                self.slash_idx = 0;
                self.refresh_at_completions();
            }
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.input.insert(self.cursor_pos, c);
                self.cursor_pos += c.len_utf8();
                self.slash_dismissed = false;
                self.slash_idx = 0;
                self.refresh_at_completions();
            }
            _ => {}
        }
    }

    fn handle_paste(&mut self, text: &str) {
        if self.setup.is_some()
            || self.settings_modal.is_some()
            || self.provider_modal.is_some()
            || self.diff_viewer.is_some()
            || self.ps_modal.is_some()
            || self.mcp_modal.is_some()
            || self.approval.is_some()
            || self.ask_user.is_some()
            || self.sessions_picker.is_some()
            || self.queue_modal.is_some()
            || self.artifact_viewer.is_some()
            || self.artifact_modal.is_some()
        {
            return;
        }
        let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
        if normalized.is_empty() {
            return;
        }
        // If user dragged/pasted purely image file path(s) or file:// URI(s), attach them directly
        // into pending_images instead of pasting raw path text into the input box.
        if let Some(img_paths) = extract_pasted_image_paths(&normalized) {
            for p in img_paths {
                if let Some(mime) = image_mime_for_path(&p) {
                    if let Ok(bytes) = std::fs::read(&p) {
                        if !bytes.is_empty() && bytes.len() <= 10 * 1024 * 1024 {
                            let kb = (bytes.len() + 1023) / 1024;
                            let b64 = base64_encode(&bytes);
                            let url = format!("data:{mime};base64,{b64}");
                            let name = p
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("image")
                                .to_string();
                            self.pending_images.push((format!("{name} ({kb} KB)"), url));
                        }
                    }
                }
            }
            return;
        }
        let pos = self.cursor_pos.min(self.input.len());
        self.input.insert_str(pos, &normalized);
        self.cursor_pos = pos + normalized.len();
        self.slash_dismissed = false;
        self.slash_idx = 0;
        self.completions.clear();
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
        const NUM_FIELDS: usize = 18;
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
                    3 => {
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
                    4 => {
                        let cur = state.temperature.trim().parse::<f32>().unwrap_or(0.7);
                        let delta = if forward { 0.1 } else { -0.1 };
                        let next = (cur + delta).clamp(0.0, 2.0);
                        state.temperature = format!("{next:.2}");
                    }
                    5 => {
                        let cur = state.top_p.trim().parse::<f32>().unwrap_or(1.0);
                        let delta = if forward { 0.05 } else { -0.05 };
                        let next = (cur + delta).clamp(0.05, 1.0);
                        state.top_p = format!("{next:.2}");
                    }
                    7 => {
                        let cur = state.max_context_tokens.trim().parse::<i64>().unwrap_or(128_000);
                        let delta = if forward { 8_000 } else { -8_000 };
                        state.max_context_tokens = (cur + delta).clamp(4_000, 2_000_000).to_string();
                    }
                    8 => {
                        let cur = state.compact_threshold_ratio.trim().parse::<f32>().unwrap_or(0.75);
                        let delta = if forward { 0.05 } else { -0.05 };
                        state.compact_threshold_ratio = format!("{:.2}", (cur + delta).clamp(0.3, 0.95));
                    }
                    9 => {
                        let cur = state.max_steps_per_turn.trim().parse::<i32>().unwrap_or(25);
                        let delta = if forward { 1 } else { -1 };
                        state.max_steps_per_turn = (cur + delta).clamp(1, 100).to_string();
                    }
                    10 => {
                        let cur = state.lazy_unload_turns.trim().parse::<i32>().unwrap_or(4);
                        let delta = if forward { 1 } else { -1 };
                        state.lazy_unload_turns = (cur + delta).clamp(0, 50).to_string();
                    }
                    17 => {
                        state.auto_copy_on_select = !state.auto_copy_on_select;
                    }
                    _ => {}
                }
            }
            KeyCode::Backspace => {
                if state.field != 17 {
                    state.field_mut(state.field).pop();
                }
            }
            KeyCode::Char(' ') if state.field == 17 => {
                state.auto_copy_on_select = !state.auto_copy_on_select;
            }
            KeyCode::Char(c)
                if state.field != 17
                    && !key.modifiers.contains(KeyModifiers::CONTROL)
                    && !key.modifiers.contains(KeyModifiers::ALT) =>
            {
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
                let max_context_tokens = st.max_context_tokens.trim().parse::<usize>().unwrap_or(128_000).max(4_000);
                let compact_threshold_ratio = st.compact_threshold_ratio.trim().parse::<f32>().unwrap_or(0.75).clamp(0.3, 0.95);
                let max_steps_per_turn = st.max_steps_per_turn.trim().parse::<usize>().unwrap_or(25).clamp(1, 100);
                let lazy_unload_turns = st.lazy_unload_turns.trim().parse::<usize>().unwrap_or(4);
                let spill_threshold_chars = st
                    .spill_threshold_chars
                    .trim()
                    .parse::<usize>()
                    .unwrap_or(6000);
                let searxng_url = {
                    let s = st.searxng_url.trim();
                    if s.is_empty() { None } else { Some(s.to_string()) }
                };
                let chrome_path = {
                    let s = st.chrome_path.trim();
                    if s.is_empty() { None } else { Some(s.to_string()) }
                };
                let input_cost_per_1m = st.input_cost_per_1m.trim().parse::<f64>().unwrap_or(0.0).max(0.0);
                let output_cost_per_1m = st.output_cost_per_1m.trim().parse::<f64>().unwrap_or(0.0).max(0.0);
                let cached_cost_per_1m = st.cached_cost_per_1m.trim().parse::<f64>().unwrap_or(0.0).max(0.0);
                self.max_context_tokens = max_context_tokens;
                self.auto_copy_on_select = st.auto_copy_on_select;
                let _ = self.cmd_tx.send(UiCommand::UpdateModelSettings {
                    base_url: st.base_url,
                    api_key: st.api_key,
                    model: st.model,
                    temperature,
                    top_p,
                    max_tokens,
                    reasoning_effort,
                    max_context_tokens,
                    compact_threshold_ratio,
                    max_steps_per_turn,
                    lazy_unload_turns,
                    auto_copy_on_select: st.auto_copy_on_select,
                    spill_threshold_chars,
                    searxng_url,
                    chrome_path,
                    input_cost_per_1m,
                    output_cost_per_1m,
                    cached_cost_per_1m,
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
        let Some((title, content, scroll)) = self.artifact_viewer.as_mut() else {
            return;
        };
        if self.artifact_search_active {
            match key.code {
                KeyCode::Esc => {
                    self.artifact_search_active = false;
                }
                KeyCode::Enter => {
                    self.artifact_search_active = false;
                    let q = self.artifact_search_query.trim().to_lowercase();
                    self.artifact_search_matches.clear();
                    self.artifact_search_idx = 0;
                    if !q.is_empty() {
                        for (i, line) in content.lines().enumerate() {
                            if line.to_lowercase().contains(&q) {
                                self.artifact_search_matches.push(i);
                            }
                        }
                        if let Some(&first) = self.artifact_search_matches.first() {
                            *scroll = first.saturating_sub(2) as u16;
                        }
                    }
                }
                KeyCode::Backspace => {
                    self.artifact_search_query.pop();
                }
                KeyCode::Char(c)
                    if !key.modifiers.contains(KeyModifiers::CONTROL)
                        && !key.modifiers.contains(KeyModifiers::ALT) =>
                {
                    self.artifact_search_query.push(c);
                }
                _ => {}
            }
            return;
        }
        let title_owned = title.clone();
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => {
                self.artifact_viewer = None;
                self.artifact_search_active = false;
                self.artifact_search_matches.clear();
            }
            KeyCode::Char('/') => {
                self.artifact_search_active = true;
                self.artifact_search_query.clear();
            }
            KeyCode::Char('n') if !self.artifact_search_matches.is_empty() => {
                self.artifact_search_idx =
                    (self.artifact_search_idx + 1) % self.artifact_search_matches.len();
                *scroll = self.artifact_search_matches[self.artifact_search_idx].saturating_sub(2) as u16;
            }
            KeyCode::Char('N') if !self.artifact_search_matches.is_empty() => {
                let len = self.artifact_search_matches.len();
                self.artifact_search_idx = (self.artifact_search_idx + len - 1) % len;
                *scroll = self.artifact_search_matches[self.artifact_search_idx].saturating_sub(2) as u16;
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
        // 1. Inline rename prompt takes priority
        if let Some((sid, mut buf)) = self.session_rename.take() {
            match key.code {
                KeyCode::Esc => {
                    // Cancelled
                }
                KeyCode::Enter => {
                    let clean = buf.trim().to_string();
                    if let Some((list, _)) = self.sessions_picker.as_mut() {
                        if let Some(s) = list.iter_mut().find(|x| x.id == sid) {
                            s.title = if clean.is_empty() {
                                None
                            } else {
                                Some(clean.clone())
                            };
                        }
                    }
                    let _ = self
                        .cmd_tx
                        .send(UiCommand::RenameSession { id: sid, title: clean });
                }
                KeyCode::Backspace => {
                    buf.pop();
                    self.session_rename = Some((sid, buf));
                }
                KeyCode::Char(c)
                    if !key.modifiers.contains(KeyModifiers::CONTROL)
                        && !key.modifiers.contains(KeyModifiers::ALT) =>
                {
                    buf.push(c);
                    self.session_rename = Some((sid, buf));
                }
                _ => {
                    self.session_rename = Some((sid, buf));
                }
            }
            return;
        }

        // 2. Delete confirmation (d twice or y)
        if let Some(confirm_id) = self.session_confirm_delete.take() {
            match key.code {
                KeyCode::Char('d') | KeyCode::Char('D') | KeyCode::Char('y') | KeyCode::Char('Y') => {
                    let _ = self.cmd_tx.send(UiCommand::DeleteSession(confirm_id.clone()));
                    if let Some((list, idx)) = self.sessions_picker.as_mut() {
                        list.retain(|s| s.id != confirm_id);
                        if list.is_empty() {
                            self.sessions_picker = None;
                        } else if *idx >= list.len() {
                            *idx = list.len() - 1;
                        }
                    }
                }
                _ => {
                    // Any other key cancels delete confirmation
                }
            }
            return;
        }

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
            KeyCode::Char('r') | KeyCode::Char('R') => {
                if let Some(s) = list.get(*idx) {
                    let init = s.title.clone().unwrap_or_default();
                    self.session_rename = Some((s.id.clone(), init));
                }
            }
            KeyCode::Char('d') | KeyCode::Char('D') | KeyCode::Delete => {
                if let Some(s) = list.get(*idx) {
                    self.session_confirm_delete = Some(s.id.clone());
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
        let pos = self.cursor_pos.min(self.input.len());
        let before = &self.input[..pos];
        let token_start = before
            .rfind(|c: char| c.is_whitespace())
            .map(|i| i + before[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1))
            .unwrap_or(0);
        let token = &before[token_start..];
        token.strip_prefix('@').map(|s| s.to_string())
    }

    fn refresh_at_completions(&mut self) {
        if let Some(prefix) = self.current_at_mention_prefix() {
            let matches = list_workspace_files(&self.cwd, &prefix, 10);
            self.completions = matches;
            if self.completion_idx >= self.completions.len() {
                self.completion_idx = 0;
            }
        } else {
            self.completions.clear();
            self.completion_idx = 0;
        }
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

    fn move_cursor_up(&self) -> Option<usize> {
        let pos = self.cursor_pos.min(self.input.len());
        let line_start = self.current_line_start();
        if line_start == 0 {
            return None;
        }
        let col_chars = self.input[line_start..pos].chars().count();
        let prev_line_end = line_start - 1;
        let prev_line_start = self.input[..prev_line_end]
            .rfind('\n')
            .map(|i| i + 1)
            .unwrap_or(0);
        let offset = self.input[prev_line_start..prev_line_end]
            .char_indices()
            .nth(col_chars)
            .map(|(i, _)| i)
            .unwrap_or(prev_line_end - prev_line_start);
        Some(prev_line_start + offset)
    }

    fn move_cursor_down(&self) -> Option<usize> {
        let pos = self.cursor_pos.min(self.input.len());
        let line_start = self.current_line_start();
        let line_end = self.current_line_end();
        if line_end >= self.input.len() {
            return None;
        }
        let col_chars = self.input[line_start..pos].chars().count();
        let next_line_start = line_end + 1;
        let next_line_end = self.input[next_line_start..]
            .find('\n')
            .map(|i| next_line_start + i)
            .unwrap_or(self.input.len());
        let offset = self.input[next_line_start..next_line_end]
            .char_indices()
            .nth(col_chars)
            .map(|(i, _)| i)
            .unwrap_or(next_line_end - next_line_start);
        Some(next_line_start + offset)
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
        let pos = self.cursor_pos.min(self.input.len());
        let before = &self.input[..pos];
        let token_start = before
            .rfind(|c: char| c.is_whitespace())
            .map(|i| i + before[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1))
            .unwrap_or(0);
        if let Some(at_rel) = before[token_start..].find('@') {
            let replace_from = token_start + at_rel + 1;
            let inserted = format!("{path} ");
            self.input.replace_range(replace_from..pos, &inserted);
            self.cursor_pos = replace_from + inserted.len();
        }
    }

    fn submit_input(&mut self) {
        let text = std::mem::take(&mut self.input);
        self.cursor_pos = 0;
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() && self.pending_images.is_empty() {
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
        if trimmed == "/copy" || trimmed == "/copy code" {
            let code_only = trimmed == "/copy code";
            let last = self.items.iter().rev().find_map(|it| match it {
                ChatItem::Assistant { content, .. } if !content.trim().is_empty() => Some(content),
                _ => None,
            });
            let Some(text) = last else {
                self.items
                    .push(ChatItem::Notice("Nothing to copy yet.".into()));
                return;
            };
            let payload = if code_only {
                match extract_last_code_block(text) {
                    Some(code) => code,
                    None => {
                        self.items.push(ChatItem::Notice(
                            "No code block found in the last AI reply.".into(),
                        ));
                        return;
                    }
                }
            } else {
                text.clone()
            };
            let via = copy_to_clipboard(&payload);
            let label = if code_only { "code block" } else { "reply" };
            self.items.push(ChatItem::Notice(format!(
                "Copied last {label} ({} chars) via {via}.",
                payload.chars().count()
            )));
            return;
        }
        if trimmed == "/ps" {
            self.ps_modal = Some(PsModalState {
                selected: 0,
                logs_id: String::new(),
                logs_command: String::new(),
                logs_status: String::new(),
                logs_text: String::new(),
                log_scroll: 0,
            });
            let _ = self.cmd_tx.send(UiCommand::ListBgProcesses);
            return;
        }
        if trimmed == "/mcp" {
            self.mcp_modal = Some(McpModalState {
                selected: 0,
                adding: false,
                field: 0,
                transport_http: false,
                name: String::new(),
                target: String::new(),
                args: String::new(),
            });
            return;
        }
        if trimmed == "/settings" {
            let mut st = self.settings_saved.clone();
            st.model = self.model.clone();
            self.settings_modal = Some(st);
            return;
        }
        if trimmed == "/open" || trimmed.starts_with("/open ") {
            let arg = trimmed.strip_prefix("/open").unwrap_or("").trim();
            if arg.is_empty() {
                self.items
                    .push(ChatItem::Notice("Usage: /open <file_path>".into()));
                return;
            }
            let raw_path = if let Some(rest) = arg.strip_prefix("~/") {
                dirs::home_dir()
                    .map(|h| h.join(rest))
                    .unwrap_or_else(|| PathBuf::from(arg))
            } else {
                crate::tools::resolve_path(&self.cwd, arg)
            };
            if raw_path.is_dir() {
                match std::fs::read_dir(&raw_path) {
                    Ok(rd) => {
                        let mut names: Vec<String> = rd
                            .flatten()
                            .map(|e| {
                                let mut s = e.file_name().to_string_lossy().to_string();
                                if e.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                                    s.push('/');
                                }
                                s
                            })
                            .collect();
                        names.sort();
                        let body = if names.is_empty() {
                            "(empty directory)".to_string()
                        } else {
                            names.join("\n")
                        };
                        self.artifact_search_active = false;
                        self.artifact_search_query.clear();
                        self.artifact_search_matches.clear();
                        self.artifact_viewer =
                            Some((format!("{}", raw_path.display()), body, 0));
                    }
                    Err(e) => {
                        self.items
                            .push(ChatItem::Error(format!("Cannot open directory: {e}")));
                    }
                }
                return;
            }
            match std::fs::read(&raw_path) {
                Ok(bytes) => {
                    const MAX_OPEN_BYTES: usize = 512 * 1024;
                    let truncated = bytes.len() > MAX_OPEN_BYTES;
                    let slice = if truncated {
                        &bytes[..MAX_OPEN_BYTES]
                    } else {
                        &bytes[..]
                    };
                    let text = String::from_utf8_lossy(slice);
                    let clean_lines: Vec<String> = text.lines().map(sanitize_for_tui).collect();
                    let mut body = clean_lines.join("\n");
                    if truncated {
                        body.push_str("\n\n... (truncated at 512 KB) ...");
                    }
                    let ext = raw_path
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_lowercase();
                    let display_body = if ext == "md" || ext == "markdown" {
                        body
                    } else {
                        format!("```{ext}\n{body}\n```")
                    };
                    self.artifact_search_active = false;
                    self.artifact_search_query.clear();
                    self.artifact_search_matches.clear();
                    self.artifact_viewer =
                        Some((raw_path.display().to_string(), display_body, 0));
                }
                Err(e) => {
                    self.items.push(ChatItem::Error(format!(
                        "Cannot open {}: {e}",
                        raw_path.display()
                    )));
                }
            }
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
            let head = trimmed.split_whitespace().next().unwrap_or("");
            let is_instant = matches!(
                head,
                "/diff"
                    | "/status"
                    | "/help"
                    | "/tools"
                    | "/skills"
                    | "/mcp"
                    | "/provider"
                    | "/providers"
                    | "/model"
                    | "/auto"
            );
            if self.busy && !is_instant {
                self.queued_prompts.push_back(trimmed.clone());
                let pos = self.queued_prompts.len();
                self.items.push(ChatItem::Notice(format!(
                    "Queued (#{pos}): {trimmed} (auto-runs after current turn)"
                )));
                return;
            }
            // Show `/plan ...` and `/<skill> ...` in chat as user bubbles
            if let Some((cmd_part, _rest)) = trimmed.split_once(' ') {
                let maybe_skill = cmd_part.trim_start_matches('/');
                if cmd_part == "/plan"
                    || (cmd_part == "/agents" && trimmed.split_whitespace().nth(1) == Some("new"))
                    || self.skills.iter().any(|s| s.name == maybe_skill)
                {
                    self.items.push(ChatItem::User(trimmed.clone()));
                }
            }
            let _ = self.cmd_tx.send(UiCommand::SlashCommand(trimmed));
            return;
        }

        if self.busy {
            self.items.push(ChatItem::User(trimmed.clone()));
            self.items.push(ChatItem::Notice(
                "Sent — will enter right after current step/tool finishes.".into(),
            ));
            let _ = self.cmd_tx.send(UiCommand::SteerPrompt(trimmed));
            return;
        }

        if !self.pending_images.is_empty() {
            let imgs: Vec<String> = self
                .pending_images
                .drain(..)
                .map(|(_, url)| url)
                .collect();
            let count = imgs.len();
            let display = if trimmed.is_empty() {
                format!("[{count} pasted image(s)]")
            } else {
                format!("{trimmed} [{count} image(s)]")
            };
            self.items.push(ChatItem::User(display));
            let _ = self.cmd_tx.send(UiCommand::SendPromptWithImages {
                text: trimmed,
                images: imgs,
            });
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

        let images_height = if self.pending_images.is_empty() {
            0u16
        } else {
            1u16
        };
        let input_height = self.input_box_height(area);
        let outer = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Min(6),
                Constraint::Length(approval_height),
                Constraint::Length(images_height),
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

        if images_height > 0 {
            self.render_pending_images(f, outer[3]);
        }

        self.render_input(f, outer[4]);

        // Autocomplete / live /use <skill> / live slash popup
        if !self.completions.is_empty() {
            self.render_completions(f, outer[4]);
        } else if !self.filtered_skill_commands().is_empty() {
            self.render_skill_menu(f, outer[4]);
        } else if !self.filtered_slash_commands().is_empty() {
            self.render_slash_menu(f, outer[4]);
        }

        // Other modals
        if self.setup.is_some() {
            self.render_setup_modal(f, area);
        } else if self.settings_modal.is_some() {
            self.render_settings_modal(f, area);
        } else if self.provider_modal.is_some() {
            self.render_provider_modal(f, area);
        } else if self.diff_viewer.is_some() {
            self.render_diff_viewer(f, area);
        } else if self.ps_modal.is_some() {
            self.render_ps_modal(f, area);
        } else if self.mcp_modal.is_some() {
            self.render_mcp_modal(f, area);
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

    fn render_header(&mut self, f: &mut Frame, area: Rect) {
        let spinner = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        let mode_badge = if self.auto_mode {
            Span::styled(" AUTO ", Style::default().fg(Color::Black).bg(Theme::WARN).add_modifier(Modifier::BOLD))
        } else {
            Span::styled(" ASK ", Style::default().fg(Color::Black).bg(Theme::OK).add_modifier(Modifier::BOLD))
        };
        let badge_bg = mode_badge_color(&self.active_mode_name, self.active_mode_color.as_deref());
        let badge_text = format!(" {} ", self.active_mode_name.to_uppercase());
        let phase_badge = Span::styled(
            badge_text.clone(),
            Style::default()
                .fg(Color::Black)
                .bg(badge_bg)
                .add_modifier(Modifier::BOLD),
        );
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
        let git_text = self.git_branch.as_ref().map(|b| {
            if self.git_dirty > 0 {
                format!(" {b} · {}Δ ", self.git_dirty)
            } else {
                format!(" {b} ")
            }
        });
        let git_color = if self.git_dirty > 0 {
            Theme::WARN
        } else {
            Theme::OK
        };
        let prefix_str = format!(
            " fastness │ {model_label} │ {} {} │ init: ~{init_tok} tok │ ctx: {}/{}k{cost_str} │ #{session_label} │",
            if self.auto_mode { " AUTO " } else { " ASK " },
            badge_text,
            format_k(total_tok),
            self.max_context_tokens / 1000,
        );
        let mut spans = vec![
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
        ];
        self.git_badge_rect = Rect::default();
        if let Some(ref gt) = git_text {
            let x = area.x + prefix_str.chars().count() as u16;
            self.git_badge_rect = Rect {
                x,
                y: area.y,
                width: gt.chars().count() as u16,
                height: 1,
            };
            spans.push(Span::styled(
                gt.clone(),
                Style::default().fg(git_color).bg(Theme::BG_CARD),
            ));
            spans.push(Span::styled("│", Theme::muted()));
        }
        spans.push(sidebar_btn);
        let line = Line::from(spans);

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
                        if i > 0 {
                            item_lines.push(Line::raw(""));
                        }
                        let box_w = inner_width.saturating_sub(2).max(16);
                        let content_w = box_w.saturating_sub(6).max(1);
                        let bg = Color::Rgb(22, 28, 42);
                        let border_st = Style::default().fg(Color::Rgb(62, 78, 110)).bg(bg);
                        let text_st = Style::default()
                            .fg(Color::White)
                            .bg(bg)
                            .add_modifier(Modifier::BOLD);
                        let prefix_st = Theme::accent_bold().bg(bg);
                        item_lines.push(Line::from(vec![
                            Span::styled("  ", Style::default()),
                            Span::styled(
                                format!("╭{}╮", "─".repeat(box_w.saturating_sub(2))),
                                border_st,
                            ),
                        ]));
                        for (pi, paragraph) in text.split('\n').enumerate() {
                            let wrapped = wrap_line_styled(
                                Line::from(Span::styled(sanitize_for_tui(paragraph), text_st)),
                                content_w,
                            );
                            for (li, wl) in wrapped.into_iter().enumerate() {
                                let body: String =
                                    wl.spans.iter().map(|s| s.content.as_ref()).collect();
                                let body_w: usize = body.chars().map(char_col_width).sum();
                                let pad = content_w.saturating_sub(body_w);
                                let lead = if pi == 0 && li == 0 { "❯ " } else { "  " };
                                let lead_st = if pi == 0 && li == 0 { prefix_st } else { text_st };
                                item_lines.push(Line::from(vec![
                                    Span::styled("  ", Style::default()),
                                    Span::styled("│ ", border_st),
                                    Span::styled(lead, lead_st),
                                    Span::styled(body, text_st),
                                    Span::styled(" ".repeat(pad), text_st),
                                    Span::styled(" │", border_st),
                                ]));
                            }
                        }
                        item_lines.push(Line::from(vec![
                            Span::styled("  ", Style::default()),
                            Span::styled(
                                format!("╰{}╯", "─".repeat(box_w.saturating_sub(2))),
                                border_st,
                            ),
                        ]));
                        item_lines.push(Line::raw(""));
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
                        let tool_label = tool_display_label(&card.name);
                        let elapsed = if card.elapsed_ms >= 1000 {
                            format!(" · {:.2}s", card.elapsed_ms as f64 / 1000.0)
                        } else if card.elapsed_ms > 0 {
                            format!(" · {}ms", card.elapsed_ms)
                        } else {
                            String::new()
                        };

                        let card_expanded =
                            self.expand_tools || self.expanded_cards.contains(&card.id);
                        if !card_expanded {
                            let arg_short: String = card
                                .args_preview
                                .lines()
                                .next()
                                .unwrap_or("")
                                .chars()
                                .take(52)
                                .collect();
                            let extra = if card.name == "read_file" {
                                let lines_cnt = card.full_output.lines().count();
                                let bytes = card.full_output.len();
                                if lines_cnt > 0 {
                                    format!(" · {lines_cnt}L/{bytes}B")
                                } else {
                                    String::new()
                                }
                            } else {
                                String::new()
                            };
                            let meta = format!(" [{status_label}{elapsed}{extra} — Ctrl+O]");
                            item_lines.push(Line::from(vec![
                                Span::styled("  ▸ ", Theme::muted()),
                                Span::styled(
                                    format!("{icon} {tool_label} "),
                                    Style::default()
                                        .fg(color)
                                        .add_modifier(Modifier::BOLD),
                                ),
                                Span::styled(arg_short, Theme::text()),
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
                                    let safe = sanitize_for_tui(text);
                                    let mut col_w = 0usize;
                                    let mut clipped = String::new();
                                    let mut truncated = false;
                                    for ch in safe.chars() {
                                        let cw = char_col_width(ch);
                                        if col_w + cw > content_w {
                                            truncated = true;
                                            break;
                                        }
                                        clipped.push(ch);
                                        col_w += cw;
                                    }
                                    if truncated && !clipped.is_empty() {
                                        if let Some(last) = clipped.pop() {
                                            col_w = col_w.saturating_sub(char_col_width(last));
                                        }
                                        clipped.push('…');
                                        col_w += 1;
                                    }
                                    let pad = content_w.saturating_sub(col_w);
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
                                let is_diff_output = matches!(
                                    card.name.as_str(),
                                    "write_file" | "edit_file"
                                ) || display_output.starts_with("diff ")
                                    || display_output.starts_with("@@ ")
                                    || display_output.contains("\n@@ ");
                                for ol in display_output.lines() {
                                    let (line_text, st) =
                                        if !card_expanded && ol.starts_with('…') {
                                            (
                                                format!("{ol} — Ctrl+O to expand"),
                                                Style::default()
                                                    .fg(Theme::ACCENT)
                                                    .add_modifier(Modifier::ITALIC),
                                            )
                                        } else if is_diff_output
                                            && ol.starts_with('+')
                                            && !ol.starts_with("+++")
                                        {
                                            (
                                                ol.to_string(),
                                                Style::default()
                                                    .fg(Theme::OK)
                                                    .bg(Color::Rgb(20, 42, 30)),
                                            )
                                        } else if is_diff_output
                                            && ol.starts_with('-')
                                            && !ol.starts_with("---")
                                        {
                                            (
                                                ol.to_string(),
                                                Style::default()
                                                    .fg(Theme::DANGER)
                                                    .bg(Color::Rgb(46, 22, 26)),
                                            )
                                        } else if is_diff_output && ol.starts_with("@@") {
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
                        let is_diff_output = command.contains("git diff")
                            || output.starts_with("diff ")
                            || output.starts_with("@@ ")
                            || output.contains("\n@@ ");
                        for ol in output.lines().take(60) {
                            let st = if is_diff_output
                                && ol.starts_with('+')
                                && !ol.starts_with("+++")
                            {
                                Style::default().fg(Theme::OK).bg(Color::Rgb(20, 42, 30))
                            } else if is_diff_output
                                && ol.starts_with('-')
                                && !ol.starts_with("---")
                            {
                                Style::default().fg(Theme::DANGER).bg(Color::Rgb(46, 22, 26))
                            } else if is_diff_output && ol.starts_with("@@") {
                                Style::default().fg(Theme::ACCENT)
                            } else if is_diff_output
                                && (ol.starts_with("diff ")
                                    || ol.starts_with("+++ ")
                                    || ol.starts_with("--- "))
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
        if let Some((tname, bytes, preview)) = &self.generating_tool {
            let spinner = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
            let spin = spinner[self.spinner_tick % spinner.len()];
            let tool_label = tool_display_label(tname);
            let size_label = if *bytes >= 1000 {
                format!("{:.1}kB", *bytes as f64 / 1000.0)
            } else {
                format!("{bytes}B")
            };
            let (header_arg, body_preview) = format_partial_tool_preview(tname, preview);

            if !self.expand_tools {
                let arg_short: String = header_arg
                    .lines()
                    .next()
                    .unwrap_or("")
                    .chars()
                    .take(52)
                    .collect();
                let mut spans = vec![
                    Span::styled("  ▸ ", Theme::muted()),
                    Span::styled(
                        format!("{spin} {tool_label}"),
                        Style::default()
                            .fg(Theme::WARN)
                            .add_modifier(Modifier::BOLD),
                    ),
                ];
                if !arg_short.is_empty() {
                    spans.push(Span::raw(" "));
                    spans.push(Span::styled(arg_short, Theme::text()));
                }
                spans.push(Span::styled(
                    format!(" [streaming · {size_label}]"),
                    Theme::muted(),
                ));
                live_lines.push(Line::from(spans));
            } else {
                let box_w = inner_width.saturating_sub(4).max(28);
                let content_w = box_w.saturating_sub(4);
                let bstyle = Style::default().fg(Theme::BORDER).bg(Theme::BG_CARD);

                let icon_part = format!(" {spin} {tool_label} ");
                let meta_part = format!("[streaming · {size_label}] ");
                let title_w = icon_part.chars().count() + meta_part.chars().count();
                let fill = box_w.saturating_sub(2 + title_w + 1);
                live_lines.push(Line::from(vec![
                    Span::raw("  "),
                    Span::styled("╭─", bstyle),
                    Span::styled(
                        icon_part,
                        Style::default()
                            .fg(Theme::WARN)
                            .bg(Theme::BG_CARD)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        meta_part,
                        Style::default().fg(Theme::TEXT_MUTED).bg(Theme::BG_CARD),
                    ),
                    Span::styled(format!("{}╮", "─".repeat(fill)), bstyle),
                ]));

                let push_box_row = |target: &mut Vec<Line<'static>>, text: &str, style: Style| {
                    let (clipped, col_w) = clip_to_col_width(&sanitize_for_tui(text), content_w);
                    let pad = content_w.saturating_sub(col_w);
                    let row_style = if style.bg.is_none() {
                        style.bg(Theme::BG_CARD)
                    } else {
                        style
                    };
                    let pad_style = Style::default().bg(row_style.bg.unwrap_or(Theme::BG_CARD));
                    target.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled("│ ", bstyle),
                        Span::styled(clipped, row_style),
                        Span::styled(" ".repeat(pad), pad_style),
                        Span::styled(" │", bstyle),
                    ]));
                };

                if !header_arg.is_empty() {
                    push_box_row(
                        &mut live_lines,
                        &header_arg,
                        Style::default()
                            .fg(Color::White)
                            .add_modifier(Modifier::BOLD),
                    );
                }
                if let Some(body) = body_preview.as_deref().filter(|b| !b.is_empty()) {
                    if !header_arg.is_empty() {
                        live_lines.push(Line::from(vec![
                            Span::raw("  "),
                            Span::styled(
                                format!("├{}┤", "─".repeat(box_w.saturating_sub(2))),
                                bstyle,
                            ),
                        ]));
                    }
                    let tail_lines: Vec<&str> = body.lines().collect();
                    let start = tail_lines.len().saturating_sub(12);
                    let dim_style = Style::default().fg(Color::Rgb(145, 155, 175));
                    for raw in &tail_lines[start..] {
                        push_box_row(&mut live_lines, raw, dim_style);
                    }
                }
                live_lines.push(Line::from(vec![
                    Span::raw("  "),
                    Span::styled(
                        format!("╰{}╯", "─".repeat(box_w.saturating_sub(2))),
                        bstyle,
                    ),
                ]));
            }
        }

        // Build compact grouped runs when `!self.expand_tools` (folds thinking + tools + intermediate token lines into 1 summary line per run)
        enum RenderSeg<'a> {
            Cached(&'a [Line<'static>], Option<String>),
            Group(Line<'static>),
        }
        let mut segments: Vec<RenderSeg<'_>> = Vec::with_capacity(self.items.len());
        if !self.expand_tools {
            let mut idx = 0usize;
            let len = self.items.len();
            while idx < len {
                if is_groupable_item(&self.items, idx, &self.expanded_cards) {
                    let start = idx;
                    while idx < len && is_groupable_item(&self.items, idx, &self.expanded_cards) {
                        idx += 1;
                    }
                    if idx - start >= 2 {
                        segments.push(RenderSeg::Group(build_process_group_line(
                            &self.items[start..idx],
                            self.busy && idx == len,
                            self.spinner_tick,
                        )));
                        continue;
                    }
                    idx = start;
                }
                if let Some(ls) = self.cached_lines.get(idx).and_then(|o| o.as_deref()) {
                    let cid = match self.items.get(idx) {
                        Some(ChatItem::Tool(c)) => Some(c.id.clone()),
                        _ => None,
                    };
                    segments.push(RenderSeg::Cached(ls, cid));
                }
                idx += 1;
            }
        } else {
            for (i, cached) in self.cached_lines.iter().enumerate() {
                if let Some(ls) = cached.as_deref() {
                    let cid = match self.items.get(i) {
                        Some(ChatItem::Tool(c)) => Some(c.id.clone()),
                        _ => None,
                    };
                    segments.push(RenderSeg::Cached(ls, cid));
                }
            }
        }

        // O(num_segments) total height calculation + click hitbox table — ZERO cloning of off-screen history!
        self.card_hitboxes.clear();
        let mut visual_lines = welcome_lines.len();
        for seg in &segments {
            let start = visual_lines;
            match seg {
                RenderSeg::Cached(ls, cid) => {
                    visual_lines += ls.len();
                    if let Some(id) = cid {
                        self.card_hitboxes.push((start, visual_lines, id.clone()));
                    }
                }
                RenderSeg::Group(_) => {
                    visual_lines += 1;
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
        for seg in &segments {
            if cursor >= view_end {
                break;
            }
            match seg {
                RenderSeg::Cached(ls, _) => push_slice(ls, &mut cursor, &mut visible),
                RenderSeg::Group(gl) => {
                    if cursor >= view_start && cursor < view_end {
                        visible.push(gl.clone());
                    }
                    cursor += 1;
                }
            }
        }
        if cursor < view_end && !live_lines.is_empty() {
            push_slice(&live_lines, &mut cursor, &mut visible);
        }

        self.visible_chat_lines = visible.clone();
        self.visible_chat_start = view_start;

        if let Some(((r1, c1), (r2, c2))) = self.normalized_selection() {
            for (i, line) in visible.iter_mut().enumerate() {
                let abs_row = view_start + i;
                if abs_row < r1 || abs_row > r2 {
                    continue;
                }
                let start_col = if abs_row == r1 { c1 } else { 0 };
                let end_col = if abs_row == r2 { c2 } else { usize::MAX };
                if start_col < end_col {
                    *line = highlight_line_range(line, start_col, end_col);
                }
            }
        }

        let title = if self.has_selection() {
            " Chat (selected — Ctrl+Shift+C / Ctrl+C / right-click copy · Esc clear) "
        } else if !self.auto_scroll && self.max_scroll > 0 {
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

        if visual_lines > inner_height {
            let mut sb_state = ScrollbarState::new(visual_lines.saturating_sub(inner_height))
                .position(self.scroll_offset as usize);
            let sb = Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .thumb_symbol("▐")
                .track_symbol(Some("│"))
                .thumb_style(Style::default().fg(Color::Rgb(78, 92, 118)))
                .track_style(Style::default().fg(Color::Rgb(34, 40, 52)));
            f.render_stateful_widget(sb, area, &mut sb_state);
        }
    }

    fn has_no_fullscreen_modal(&self) -> bool {
        self.setup.is_none()
            && self.settings_modal.is_none()
            && self.provider_modal.is_none()
            && self.diff_viewer.is_none()
            && self.artifact_modal.is_none()
            && self.artifact_viewer.is_none()
            && self.queue_modal.is_none()
            && self.ps_modal.is_none()
            && self.mcp_modal.is_none()
            && self.sessions_picker.is_none()
    }

    fn has_selection(&self) -> bool {
        self.normalized_selection().is_some()
    }

    fn clear_selection(&mut self) {
        self.sel_anchor = None;
        self.sel_cursor = None;
        self.sel_dragging = false;
        self.sel_down_pos = None;
    }

    fn normalized_selection(&self) -> Option<((usize, usize), (usize, usize))> {
        let (a, b) = (self.sel_anchor?, self.sel_cursor?);
        if a == b {
            None
        } else if a < b {
            Some((a, b))
        } else {
            Some((b, a))
        }
    }

    fn word_bounds_at(&self, abs_row: usize, col: usize) -> Option<(usize, usize)> {
        let idx = abs_row.checked_sub(self.visible_chat_start)?;
        let line = self.visible_chat_lines.get(idx)?;
        word_col_bounds(line, col)
    }

    fn extract_selected_text(&self) -> Option<String> {
        let ((r1, c1), (r2, c2)) = self.normalized_selection()?;
        let mut out_lines: Vec<String> = Vec::new();
        let multi = r2 > r1;
        for abs_row in r1..=r2 {
            let Some(idx) = abs_row.checked_sub(self.visible_chat_start) else {
                continue;
            };
            let Some(line) = self.visible_chat_lines.get(idx) else {
                continue;
            };
            let start_col = if abs_row == r1 { c1 } else { 0 };
            let end_col = if abs_row == r2 { c2 } else { usize::MAX };
            let mut s = extract_line_range(line, start_col, end_col);
            if multi {
                s = s.trim_end().to_string();
            }
            out_lines.push(s);
        }
        let joined = out_lines.join("\n");
        if joined.is_empty() {
            None
        } else {
            Some(joined)
        }
    }

    fn copy_selection_to_clipboard(&mut self) {
        if let Some(text) = self.extract_selected_text() {
            let n = text.chars().count();
            let via = copy_to_clipboard(&text);
            self.items.push(ChatItem::Notice(format!(
                "Copied {n} chars to clipboard ({via})."
            )));
        }
    }

    fn render_inspector(&self, f: &mut Frame, area: Rect) {
        let todo_h = if self.todos.is_empty() {
            0
        } else {
            (self.todos.len() as u16 + 2).min(8)
        };
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(9),
                Constraint::Length(5),
                Constraint::Length(todo_h),
                Constraint::Min(6),
                Constraint::Length(5),
            ])
            .split(area);

        if todo_h > 0 {
            let max_w = chunks[2].width.saturating_sub(6) as usize;
            let todo_lines: Vec<Line> = self
                .todos
                .iter()
                .map(|t| {
                    let (icon, st) = match t.status.as_str() {
                        "done" => ("✓", Style::default().fg(Theme::OK)),
                        "in_progress" => ("▸", Theme::accent_bold()),
                        _ => ("○", Theme::muted()),
                    };
                    let title: String = if t.title.chars().count() > max_w {
                        let mut s: String = t.title.chars().take(max_w.saturating_sub(1)).collect();
                        s.push('…');
                        s
                    } else {
                        t.title.clone()
                    };
                    Line::from(vec![
                        Span::styled(format!(" {icon} "), st),
                        Span::styled(title, st),
                    ])
                })
                .collect();
            let done = self.todos.iter().filter(|t| t.status == "done").count();
            f.render_widget(
                Paragraph::new(todo_lines).block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Theme::border())
                        .title(format!(" Tasks ({done}/{}) ", self.todos.len())),
                ),
                chunks[2],
            );
        }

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
        let max_tool_w = chunks[3].width.saturating_sub(6) as usize;
        let clip_name = |name: &str| -> String {
            if name.chars().count() > max_tool_w {
                let mut s: String = name.chars().take(max_tool_w.saturating_sub(1)).collect();
                s.push('…');
                s
            } else {
                name.to_string()
            }
        };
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
                    Span::styled(clip_name(&t.name), if t.active { Theme::text() } else { Theme::muted() }),
                ]))
            })
            .collect();
        for sk in &self.skills {
            let mark = if sk.loaded { "★" } else { "☆" };
            tool_items.push(ListItem::new(Line::from(vec![
                Span::styled(format!(" {mark} "), Style::default().fg(Theme::REASONING)),
                Span::styled(clip_name(&format!("skill:{}", sk.name)), Theme::muted()),
            ])));
        }
        f.render_widget(
            List::new(tool_items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border())
                    .title(" Tools (Active/Lazy) "),
            ),
            chunks[3],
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
            chunks[4],
        );
    }

    fn input_box_height(&self, area: Rect) -> u16 {
        let inner_w = area.width.saturating_sub(2).max(1) as usize;
        let (lines, _) = wrap_input_lines(&self.input, self.cursor_pos, inner_w, "|");
        let desired = (lines.len() as u16).saturating_add(2).max(3);
        let max_h = (area.height / 3).max(3).min(10);
        desired.min(max_h)
    }

    fn render_pending_images(&self, f: &mut Frame, area: Rect) {
        let mut spans = vec![Span::styled(
            format!(" Attached ({}): ", self.pending_images.len()),
            Style::default()
                .fg(Theme::ACCENT)
                .add_modifier(Modifier::BOLD),
        )];
        for (i, (label, _)) in self.pending_images.iter().enumerate() {
            if i > 0 {
                spans.push(Span::raw(" "));
            }
            spans.push(Span::styled(
                format!("[{}] {label}", i + 1),
                Style::default()
                    .fg(Theme::TEXT)
                    .bg(Color::Rgb(42, 48, 62)),
            ));
        }
        spans.push(Span::styled(
            "  · Alt+X remove last · Esc clear",
            Theme::muted(),
        ));
        let p = Paragraph::new(Line::from(spans)).style(Style::default().bg(Color::Rgb(24, 28, 36)));
        f.render_widget(p, area);
    }

    fn render_input(&self, f: &mut Frame, area: Rect) {
        let border_style = if self.busy {
            Theme::border()
        } else {
            Theme::border_focus()
        };
        let title = if self.busy {
            if self.queued_prompts.is_empty() {
                " Running… (Enter steers after step · Esc stop) ".to_string()
            } else {
                format!(
                    " Running… (Enter steers · {} cmd queued · Esc stop) ",
                    self.queued_prompts.len()
                )
            }
        } else if !self.pending_images.is_empty() {
            format!(
                " Message [{} image(s) attached — Enter to send · Ctrl+V paste more] ",
                self.pending_images.len()
            )
        } else {
            " Message (!cmd for shell · @file to mention · /help) ".to_string()
        };
        let show_cursor = self.approval.is_none()
            && self.ask_user.is_none()
            && self.setup.is_none()
            && self.settings_modal.is_none()
            && self.provider_modal.is_none()
            && self.diff_viewer.is_none()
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

    /// Returns `(insert_text, arg_hint, description)` tuples for the live `/` popup.
    fn filtered_slash_commands(&self) -> Vec<(String, String, String)> {
        if self.slash_dismissed || !self.input.starts_with('/') {
            return vec![];
        }

        // Subcommand / argument completion once the user types a space (e.g. `/agents `)
        if let Some((cmd_raw, rest)) = self.input.split_once(' ') {
            let cmd = cmd_raw.to_lowercase();
            let arg_q = rest.trim_start().to_lowercase();
            // Stop showing suggestions once a second argument is started (except `/agents new` etc.)
            if arg_q.contains(' ') {
                return vec![];
            }
            let mut sub_out: Vec<(String, String, String)> = Vec::new();
            match cmd.as_str() {
                "/agents" => {
                    let mut candidates: Vec<(String, String, String)> = vec![
                        ("/agents list".into(), "".into(), "List all available modes".into()),
                        ("/agents new".into(), "[desc]".into(), "Chat with harness to create a new mode".into()),
                        ("/agents delete".into(), "<name>".into(), "Delete a custom mode".into()),
                        ("/agents reload".into(), "".into(), "Reload modes from config.toml".into()),
                        ("/agents build".into(), "".into(), "[rw] Default build & edit mode".into()),
                        ("/agents plan".into(), "".into(), "[ro] Read-only planning mode".into()),
                    ];
                    for (name, desc, ro) in &self.custom_modes {
                        let access = if *ro { "[ro]" } else { "[rw]" };
                        let d = if desc.trim().is_empty() {
                            format!("{access} Custom mode")
                        } else {
                            format!("{access} {}", desc.trim())
                        };
                        candidates.push((format!("/agents {name}"), "".into(), d));
                    }
                    for (ins, hint, desc) in candidates {
                        let sub_tok = ins.split_whitespace().nth(1).unwrap_or("").to_lowercase();
                        if arg_q.is_empty() || sub_tok.contains(&arg_q) {
                            sub_out.push((ins, hint, desc));
                        }
                    }
                }
                "/unload" => {
                    if arg_q.is_empty() || "all".contains(&arg_q) {
                        sub_out.push(("/unload all".into(), "".into(), "Unload all lazy tools".into()));
                    }
                    for t in &self.tools {
                        if t.active && t.group != "core" && (arg_q.is_empty() || t.name.to_lowercase().contains(&arg_q)) {
                            sub_out.push((format!("/unload {}", t.name), "".into(), t.hint.clone()));
                        }
                    }
                }
                "/load" => {
                    for t in &self.tools {
                        if !t.active && (arg_q.is_empty() || t.name.to_lowercase().contains(&arg_q)) {
                            sub_out.push((format!("/load {}", t.name), "".into(), t.hint.clone()));
                        }
                    }
                }
                "/use" => {
                    for sk in &self.skills {
                        if arg_q.is_empty() || sk.name.to_lowercase().contains(&arg_q) {
                            let label = if sk.loaded { "Skill (active)" } else { "Skill (load into context)" };
                            sub_out.push((format!("/use {}", sk.name), "".into(), label.into()));
                        }
                    }
                }
                "/copy" => {
                    if arg_q.is_empty() || "code".contains(&arg_q) {
                        sub_out.push(("/copy code".into(), "".into(), "Copy last fenced code block".into()));
                    }
                }
                "/resume" => {
                    if arg_q.is_empty() || "latest".contains(&arg_q) {
                        sub_out.push(("/resume latest".into(), "".into(), "Resume most recent session".into()));
                    }
                }
                _ => {}
            }
            return sub_out;
        }

        let q = self.input.to_lowercase();
        let mut out: Vec<(String, String, String)> = SLASH_COMMANDS
            .iter()
            .filter(|(cmd, _, _)| cmd.starts_with(&q))
            .map(|(cmd, arg_hint, desc)| ((*cmd).to_string(), (*arg_hint).to_string(), (*desc).to_string()))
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
                    out.push((slash_name, String::new(), label));
                }
            }
        }
        out
    }

    fn render_slash_menu(&self, f: &mut Frame, input_area: Rect) {
        let matches = self.filtered_slash_commands();
        let h = (matches.len() as u16 + 2).min(input_area.y.saturating_sub(1).max(3));
        let max_w = input_area.width.saturating_sub(4).min(88);
        let rect = Rect {
            x: input_area.x + 2,
            y: input_area.y.saturating_sub(h),
            width: max_w,
            height: h,
        };
        f.render_widget(Clear, rect);

        let selected = self.slash_idx.min(matches.len().saturating_sub(1));
        let scroll_start = selected.saturating_sub((h.saturating_sub(3)) as usize);
        let col_w = matches
            .iter()
            .map(|(cmd, arg_hint, _)| {
                if arg_hint.is_empty() {
                    cmd.chars().count()
                } else {
                    cmd.chars().count() + 1 + arg_hint.chars().count()
                }
            })
            .max()
            .unwrap_or(18)
            .clamp(18, 36);
        let items: Vec<ListItem> = matches
            .iter()
            .enumerate()
            .skip(scroll_start)
            .map(|(i, (cmd, arg_hint, desc))| {
                let is_sel = i == selected;
                let full_cmd = if arg_hint.is_empty() {
                    cmd.clone()
                } else {
                    format!("{cmd} {arg_hint}")
                };
                let label = format!(" {:<col_w$} ", full_cmd);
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
                    let pad = col_w.saturating_sub(full_cmd.chars().count());
                    let mut spans = vec![Span::styled(format!(" {cmd}"), cmd_style)];
                    if !arg_hint.is_empty() {
                        spans.push(Span::styled(
                            format!(" {arg_hint}"),
                            Style::default().fg(Theme::WARN),
                        ));
                    }
                    spans.push(Span::raw(" ".repeat(pad + 1)));
                    spans.push(Span::styled(desc.clone(), Theme::muted()));
                    ListItem::new(Line::from(spans))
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
                    .title(" @file — [↑↓] Select  [Tab/Enter] Insert  [Esc] Close "),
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
            Span::styled("   Aksi: ", Theme::muted()),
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
        let masked_key = if state.api_key.is_empty() {
            "(empty — env/local)".to_string()
        } else if state.field == 1 {
            format!("{} ({} chars)", "•".repeat(state.api_key.chars().count().min(18)), state.api_key.chars().count())
        } else {
            "•".repeat(state.api_key.chars().count().min(20))
        };

        let section = |title: &str| {
            Line::from(Span::styled(
                format!(" ── {title} ──"),
                Style::default()
                    .fg(Theme::ACCENT)
                    .add_modifier(Modifier::BOLD),
            ))
        };

        let row = |idx: usize, label: &str, val: String, hint: &str| {
            let active = state.field == idx;
            let prefix = if active { " ▸ " } else { "   " };
            let st = if active {
                Theme::accent_bold()
            } else {
                Theme::text()
            };
            Line::from(vec![
                Span::styled(format!("{prefix}{label:<20}: "), st),
                Span::styled(
                    format!("{val:<34}"),
                    if active {
                        Style::default().fg(Color::White).add_modifier(Modifier::BOLD)
                    } else {
                        Theme::muted()
                    },
                ),
                Span::styled(hint.to_string(), Theme::muted()),
            ])
        };

        let all_lines = vec![
            Line::from(Span::styled(
                " All fastness settings (saved to ~/.config/fastness/config.toml)",
                Theme::muted(),
            )),
            Line::raw(""),
            section("Provider & Model"),
            row(0, "Base URL", state.base_url.clone(), "OpenAI /v1 URL"),
            row(1, "API Key", masked_key, "type (masked)"),
            row(2, "Model", state.model.clone(), "type (or /model)"),
            Line::raw(""),
            section("Generation"),
            row(3, "Reasoning Effort", display_val(&state.reasoning_effort), "←/→ low|medium|high"),
            row(4, "Temperature", display_val(&state.temperature), "←/→ 0.0–2.0"),
            row(5, "Top P", display_val(&state.top_p), "←/→ 0.05–1.0"),
            row(6, "Max Tokens", display_val(&state.max_tokens), "type (blank=default)"),
            Line::raw(""),
            section("Context & Agent"),
            row(7, "Max Context Tokens", state.max_context_tokens.clone(), "←/→ ±8000"),
            row(8, "Compact Threshold", state.compact_threshold_ratio.clone(), "←/→ 0.30–0.95"),
            row(9, "Max Steps / Turn", state.max_steps_per_turn.clone(), "←/→ 1–100"),
            row(10, "Lazy Unload Turns", state.lazy_unload_turns.clone(), "←/→ 0=never"),
            row(11, "Spill Threshold", state.spill_threshold_chars.clone(), "chars"),
            Line::raw(""),
            section("Web, Browser & Cost"),
            row(12, "SearXNG URL", display_val(&state.searxng_url), "optional self-hosted"),
            row(13, "Chrome Path", display_val(&state.chrome_path), "optional auto-detect"),
            row(14, "Input Cost / 1M ($)", state.input_cost_per_1m.clone(), "USD"),
            row(15, "Output Cost / 1M ($)", state.output_cost_per_1m.clone(), "USD"),
            row(16, "Cached Cost / 1M ($)", state.cached_cost_per_1m.clone(), "USD"),
            row(
                17,
                "Auto-Copy on Select",
                if state.auto_copy_on_select { "on".into() } else { "off".into() },
                "←/→ or Space",
            ),
            Line::raw(""),
            Line::from(Span::styled(
                " [↑↓/Tab] Field   [←→] Adjust   [Enter] Save & apply   [Esc] Cancel",
                Theme::accent_bold(),
            )),
        ];

        // Scroll cleanly if terminal height is shorter than all sections
        let inner_h = rect.height.saturating_sub(2) as usize;
        let focus_line = match state.field {
            0..=2 => 3 + state.field,
            3..=6 => 8 + (state.field - 3),
            7..=11 => 14 + (state.field - 7),
            _ => 21 + (state.field - 12),
        };
        let scroll_y = if focus_line + 2 >= inner_h {
            (focus_line + 2).saturating_sub(inner_h) as u16
        } else {
            0
        };

        f.render_widget(
            Paragraph::new(all_lines)
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Theme::border_focus())
                        .style(Style::default().bg(Theme::BG_MODAL))
                        .title(" /settings — Configuration "),
                )
                .scroll((scroll_y, 0)),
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

    fn handle_diff_key(&mut self, key: KeyEvent) {
        let Some(dv) = self.diff_viewer.as_mut() else {
            return;
        };
        if dv.search_active {
            match key.code {
                KeyCode::Esc => {
                    dv.search_active = false;
                }
                KeyCode::Enter => {
                    dv.search_active = false;
                    let q = dv.search_query.trim().to_lowercase();
                    dv.search_matches.clear();
                    dv.search_idx = 0;
                    if !q.is_empty() {
                        for (i, line) in dv.cached_lines.iter().enumerate() {
                            let plain: String =
                                line.spans.iter().map(|s| s.content.as_ref()).collect();
                            if plain.to_lowercase().contains(&q) {
                                dv.search_matches.push(i);
                            }
                        }
                        if let Some(&first) = dv.search_matches.first() {
                            dv.scroll_y = first.saturating_sub(2) as u16;
                        }
                    }
                }
                KeyCode::Backspace => {
                    dv.search_query.pop();
                }
                KeyCode::Char(c)
                    if !key.modifiers.contains(KeyModifiers::CONTROL)
                        && !key.modifiers.contains(KeyModifiers::ALT) =>
                {
                    dv.search_query.push(c);
                }
                _ => {}
            }
            return;
        }
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => {
                self.diff_viewer = None;
            }
            KeyCode::Char('/') => {
                dv.search_active = true;
                dv.search_query.clear();
            }
            KeyCode::Char('n') if !dv.search_matches.is_empty() => {
                dv.search_idx = (dv.search_idx + 1) % dv.search_matches.len();
                dv.scroll_y = dv.search_matches[dv.search_idx].saturating_sub(2) as u16;
            }
            KeyCode::Char('N') if !dv.search_matches.is_empty() => {
                let len = dv.search_matches.len();
                dv.search_idx = (dv.search_idx + len - 1) % len;
                dv.scroll_y = dv.search_matches[dv.search_idx].saturating_sub(2) as u16;
            }
            KeyCode::Char('m') | KeyCode::Char('v') => {
                dv.mode = match dv.mode {
                    DiffMode::Unified => DiffMode::Split,
                    DiffMode::Split => DiffMode::Unified,
                };
            }
            KeyCode::Char('r') => {
                let _ = self.cmd_tx.send(UiCommand::SlashCommand("/diff".into()));
            }
            KeyCode::Up => {
                if dv.focus_files {
                    if dv.file_idx > 0 {
                        dv.file_idx -= 1;
                        dv.scroll_y = 0;
                    }
                } else {
                    dv.scroll_y = dv.scroll_y.saturating_sub(2);
                }
            }
            KeyCode::Down => {
                if dv.focus_files {
                    if dv.file_idx + 1 < dv.files.len() {
                        dv.file_idx += 1;
                        dv.scroll_y = 0;
                    }
                } else {
                    dv.scroll_y = dv.scroll_y.saturating_add(2);
                }
            }
            KeyCode::Tab | KeyCode::BackTab => {
                dv.focus_files = !dv.focus_files;
            }
            KeyCode::PageUp => {
                dv.scroll_y = dv.scroll_y.saturating_sub(14);
            }
            KeyCode::PageDown => {
                dv.scroll_y = dv.scroll_y.saturating_add(14);
            }
            KeyCode::Char('j') | KeyCode::Right | KeyCode::Char(']') => {
                if dv.file_idx + 1 < dv.files.len() {
                    dv.file_idx += 1;
                    dv.scroll_y = 0;
                }
            }
            KeyCode::Char('k') | KeyCode::Left | KeyCode::Char('[') => {
                if dv.file_idx > 0 {
                    dv.file_idx -= 1;
                    dv.scroll_y = 0;
                }
            }
            _ => {}
        }
    }

    fn handle_mcp_key(&mut self, key: KeyEvent) {
        let Some(ms) = self.mcp_modal.as_mut() else {
            return;
        };
        if ms.adding {
            match key.code {
                KeyCode::Esc => {
                    ms.adding = false;
                }
                KeyCode::Tab | KeyCode::Down => {
                    let max_f = if ms.transport_http { 3 } else { 4 };
                    ms.field = (ms.field + 1) % max_f;
                }
                KeyCode::BackTab | KeyCode::Up => {
                    let max_f = if ms.transport_http { 3 } else { 4 };
                    ms.field = (ms.field + max_f - 1) % max_f;
                }
                KeyCode::Left | KeyCode::Right if ms.field == 0 => {
                    ms.transport_http = !ms.transport_http;
                }
                KeyCode::Backspace => match ms.field {
                    1 => { ms.name.pop(); }
                    2 => { ms.target.pop(); }
                    3 => { ms.args.pop(); }
                    _ => {}
                },
                KeyCode::Char(c)
                    if !key.modifiers.contains(KeyModifiers::CONTROL)
                        && !key.modifiers.contains(KeyModifiers::ALT) =>
                {
                    match ms.field {
                        1 => ms.name.push(c),
                        2 => ms.target.push(c),
                        3 => ms.args.push(c),
                        _ => {}
                    }
                }
                KeyCode::Enter => {
                    let name = ms.name.trim().to_string();
                    let target = ms.target.trim().to_string();
                    if !name.is_empty() && !target.is_empty() {
                        let (command, args, url) = if ms.transport_http {
                            (None, Vec::new(), Some(target))
                        } else {
                            let arg_list: Vec<String> = ms
                                .args
                                .split_whitespace()
                                .map(|s| s.to_string())
                                .collect();
                            (Some(target), arg_list, None)
                        };
                        ms.adding = false;
                        ms.name.clear();
                        ms.target.clear();
                        ms.args.clear();
                        let _ = self.cmd_tx.send(UiCommand::AddMcpServer {
                            name,
                            command,
                            args,
                            url,
                        });
                    }
                }
                _ => {}
            }
            return;
        }
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => {
                self.mcp_modal = None;
            }
            KeyCode::Up => {
                ms.selected = ms.selected.saturating_sub(1);
            }
            KeyCode::Down => {
                if ms.selected + 1 < self.mcp_statuses.len() {
                    ms.selected += 1;
                }
            }
            KeyCode::Char('a') | KeyCode::Char('A') => {
                ms.adding = true;
                ms.field = 0;
            }
            KeyCode::Char('x') | KeyCode::Char('X') | KeyCode::Enter => {
                if let Some(s) = self.mcp_statuses.get(ms.selected) {
                    if s.error.is_some() {
                        let _ = self.cmd_tx.send(UiCommand::ConnectMcpServer(s.name.clone()));
                    } else {
                        let _ = self.cmd_tx.send(UiCommand::DisconnectMcpServer(s.name.clone()));
                    }
                }
            }
            KeyCode::Char('d') | KeyCode::Delete => {
                if let Some(s) = self.mcp_statuses.get(ms.selected) {
                    let _ = self.cmd_tx.send(UiCommand::RemoveMcpServer(s.name.clone()));
                }
            }
            KeyCode::Char('r') | KeyCode::Char('R') => {
                let _ = self.cmd_tx.send(UiCommand::ReloadMcpServers);
            }
            _ => {}
        }
    }

    fn render_mcp_modal(&self, f: &mut Frame, area: Rect) {
        let Some(ms) = &self.mcp_modal else {
            return;
        };
        f.render_widget(Clear, area);
        let mut lines: Vec<Line<'static>> = vec![
            Line::from(Span::styled(
                " MCP Servers (saved to ~/.config/fastness/config.toml · CLI: `fastness mcp add/list/remove`)",
                Theme::muted(),
            )),
            Line::raw(""),
        ];
        if ms.adding {
            let transport_label = if ms.transport_http {
                "http (Streamable HTTP/SSE)"
            } else {
                "stdio (local command)"
            };
            let row = |idx: usize, label: &str, val: &str, hint: &str| {
                let active = ms.field == idx;
                Line::from(vec![
                    Span::styled(
                        if active { " ▸ " } else { "   " },
                        if active { Theme::accent_bold() } else { Theme::text() },
                    ),
                    Span::styled(format!("{label:<14}: "), if active { Theme::accent_bold() } else { Theme::text() }),
                    Span::styled(
                        format!("{val:<38}"),
                        if active {
                            Style::default().fg(Color::White).add_modifier(Modifier::BOLD)
                        } else {
                            Theme::muted()
                        },
                    ),
                    Span::styled(hint.to_string(), Theme::muted()),
                ])
            };
            lines.push(row(0, "Transport", transport_label, "←/→ toggle"));
            lines.push(row(1, "Name", &ms.name, "e.g. filesystem"));
            lines.push(row(
                2,
                if ms.transport_http { "URL" } else { "Command" },
                &ms.target,
                if ms.transport_http { "https://..." } else { "e.g. npx" },
            ));
            if !ms.transport_http {
                lines.push(row(
                    3,
                    "Args",
                    &ms.args,
                    "e.g. -y @modelcontextprotocol/server-filesystem .",
                ));
            }
            lines.push(Line::raw(""));
            lines.push(Line::from(Span::styled(
                " [↑↓/Tab] Field   [←→] Transport   [Enter] Add & connect   [Esc] Back",
                Theme::accent_bold(),
            )));
        } else {
            if self.mcp_statuses.is_empty() {
                lines.push(Line::from(Span::styled(
                    " (no MCP servers configured — press `a` to add one)",
                    Theme::muted(),
                )));
            } else {
                for (i, s) in self.mcp_statuses.iter().enumerate() {
                    let sel = i == ms.selected;
                    let (icon, color, detail) = match &s.error {
                        None => ("●", Theme::OK, format!("{} lazy tools", s.tool_count)),
                        Some(e) if e == "disconnected" => ("○", Theme::TEXT_MUTED, "disconnected".to_string()),
                        Some(e) => ("✗", Theme::DANGER, e.clone()),
                    };
                    let bg = if sel { Color::Rgb(42, 46, 66) } else { Theme::BG_MODAL };
                    lines.push(Line::from(vec![
                        Span::styled(format!(" {icon} "), Style::default().fg(color).bg(bg)),
                        Span::styled(
                            format!("{:<16} ", s.name),
                            Style::default().fg(Color::White).bg(bg).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(format!("[{:<6}] ", s.transport), Style::default().fg(Theme::TEXT_MUTED).bg(bg)),
                        Span::styled(detail, Style::default().fg(color).bg(bg)),
                    ]));
                }
            }
            lines.push(Line::raw(""));
            lines.push(Line::from(Span::styled(
                " [↑↓] Select   [a] Add   [x/Enter] Disconnect/Connect   [d] Remove   [r] Reconnect all   [Esc] Close",
                Theme::accent_bold(),
            )));
        }
        f.render_widget(
            Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(" /mcp — MCP Servers "),
            ),
            area,
        );
    }

    fn handle_ps_key(&mut self, key: KeyEvent) {
        let Some(ps) = self.ps_modal.as_mut() else {
            return;
        };
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => {
                self.ps_modal = None;
            }
            KeyCode::Up => {
                if ps.selected > 0 {
                    ps.selected -= 1;
                    ps.log_scroll = 0;
                    if let Some(p) = self.bg_processes.get(ps.selected) {
                        let _ = self.cmd_tx.send(UiCommand::GetBgLogs(p.id.clone()));
                    }
                }
            }
            KeyCode::Down => {
                if ps.selected + 1 < self.bg_processes.len() {
                    ps.selected += 1;
                    ps.log_scroll = 0;
                    if let Some(p) = self.bg_processes.get(ps.selected) {
                        let _ = self.cmd_tx.send(UiCommand::GetBgLogs(p.id.clone()));
                    }
                }
            }
            KeyCode::PageUp | KeyCode::Char('k') => {
                ps.log_scroll = ps.log_scroll.saturating_sub(5);
            }
            KeyCode::PageDown | KeyCode::Char('j') => {
                ps.log_scroll = ps.log_scroll.saturating_add(5);
            }
            KeyCode::Char('r') | KeyCode::Enter => {
                let _ = self.cmd_tx.send(UiCommand::ListBgProcesses);
                if let Some(p) = self.bg_processes.get(ps.selected) {
                    let _ = self.cmd_tx.send(UiCommand::GetBgLogs(p.id.clone()));
                }
            }
            KeyCode::Char('x') | KeyCode::Char('d') => {
                if let Some(p) = self.bg_processes.get(ps.selected) {
                    let _ = self.cmd_tx.send(UiCommand::KillBgProcess(p.id.clone()));
                }
            }
            KeyCode::Char('c') => {
                let _ = self.cmd_tx.send(UiCommand::ClearBgProcesses);
            }
            _ => {}
        }
    }

    fn render_ps_modal(&self, f: &mut Frame, area: Rect) {
        let Some(ps) = &self.ps_modal else {
            return;
        };
        f.render_widget(Clear, area);
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(1), Constraint::Min(3)])
            .split(area);

        let running = self.bg_processes.iter().filter(|p| p.running).count();
        let top = Line::from(Span::styled(
            format!(
                " Background Processes ({running} running / {} total)   [↑↓] Select  [j/k] Scroll  [r] Refresh  [x] Kill  [c] Clear done  [Esc] Close",
                self.bg_processes.len()
            ),
            Style::default().fg(Theme::TEXT).bg(Theme::BG_BAR),
        ));
        f.render_widget(Paragraph::new(top), rows[0]);

        let body = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(38), Constraint::Percentage(62)])
            .split(rows[1]);

        let list_items: Vec<ListItem> = if self.bg_processes.is_empty() {
            vec![ListItem::new(Span::styled(
                " (no background processes — AI can start one via shell_bg)",
                Theme::muted(),
            ))]
        } else {
            self.bg_processes
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let sel = i == ps.selected;
                    let dot = if p.running { "●" } else { "○" };
                    let color = if p.running {
                        Theme::OK
                    } else if p.status_label == "killed" {
                        Theme::DANGER
                    } else {
                        Theme::TEXT_MUTED
                    };
                    let bg = if sel {
                        Color::Rgb(42, 46, 66)
                    } else {
                        Theme::BG_MODAL
                    };
                    ListItem::new(Line::from(vec![
                        Span::styled(format!(" {dot} {} ", p.id), Style::default().fg(color).bg(bg)),
                        Span::styled(
                            format!("[{}] {} ", p.status_label, p.started_at),
                            Style::default().fg(Theme::TEXT_MUTED).bg(bg),
                        ),
                        Span::styled(
                            p.command.chars().take(40).collect::<String>(),
                            Style::default().fg(Theme::TEXT).bg(bg),
                        ),
                    ]))
                })
                .collect()
        };
        f.render_widget(
            List::new(list_items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(" Processes "),
            ),
            body[0],
        );

        let log_title = if ps.logs_id.is_empty() {
            " Live Logs ".to_string()
        } else {
            format!(" {} [{}] — {} ", ps.logs_id, ps.logs_status, ps.logs_command)
        };
        let log_lines: Vec<Line<'static>> = if ps.logs_text.is_empty() {
            vec![Line::from(Span::styled(" (no output yet)", Theme::muted()))]
        } else {
            ps.logs_text
                .lines()
                .map(|l| {
                    let st = if l.starts_with("[stderr]") {
                        Style::default().fg(Theme::DANGER)
                    } else {
                        Theme::text()
                    };
                    Line::from(Span::styled(format!(" {}", sanitize_for_tui(l)), st))
                })
                .collect()
        };
        let total_logs = log_lines.len();
        let inner_h = body[1].height.saturating_sub(2) as usize;
        let max_scroll = total_logs.saturating_sub(inner_h) as u16;
        let cur_scroll = ps.log_scroll.min(max_scroll);
        f.render_widget(
            Paragraph::new(log_lines)
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Theme::border())
                        .style(Style::default().bg(Theme::BG_MODAL))
                        .title(log_title),
                )
                .scroll((cur_scroll, 0)),
            body[1],
        );
        if total_logs > inner_h {
            let mut sb_state = ScrollbarState::new(total_logs.saturating_sub(inner_h))
                .position(cur_scroll as usize);
            let sb = Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .thumb_symbol("▐")
                .track_symbol(Some("│"))
                .thumb_style(Style::default().fg(Color::Rgb(78, 92, 118)))
                .track_style(Style::default().fg(Color::Rgb(34, 40, 52)));
            f.render_stateful_widget(sb, body[1], &mut sb_state);
        }
    }

    fn render_diff_viewer(&mut self, f: &mut Frame, area: Rect) {
        let Some(dv) = self.diff_viewer.as_mut() else {
            return;
        };
        f.render_widget(Clear, area);

        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(1), Constraint::Min(3)])
            .split(area);

        // Top bar with mode toggles on the RIGHT
        let top = rows[0];
        let repo_label = std::path::Path::new(&dv.repo_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&dv.repo_path);
        let unified_label = " Unified ";
        let split_label = " Split ";
        let btn_total = (unified_label.len() + 1 + split_label.len() + 1) as u16;
        let btn_x = top.x + top.width.saturating_sub(btn_total);
        dv.unified_btn = Rect {
            x: btn_x,
            y: top.y,
            width: unified_label.len() as u16,
            height: 1,
        };
        dv.split_btn = Rect {
            x: btn_x + unified_label.len() as u16 + 1,
            y: top.y,
            width: split_label.len() as u16,
            height: 1,
        };

        let left_text = format!(
            " Diff — {repo_label} ({} files)   [↑↓] Scroll  [j/k] File  [m] Mode  [r] Refresh  [Esc] Close",
            dv.files.len()
        );
        let left_w = btn_x.saturating_sub(top.x) as usize;
        let left_clipped: String = left_text.chars().take(left_w).collect();
        let gap = left_w.saturating_sub(left_clipped.chars().count());

        let active_pill = Style::default()
            .fg(Color::Black)
            .bg(Theme::ACCENT)
            .add_modifier(Modifier::BOLD);
        let inactive_pill = Style::default()
            .fg(Theme::TEXT_MUTED)
            .bg(Theme::BG_CARD);

        let top_line = Line::from(vec![
            Span::styled(
                format!("{left_clipped}{}", " ".repeat(gap)),
                Style::default().fg(Theme::TEXT).bg(Theme::BG_BAR),
            ),
            Span::styled(
                unified_label,
                if dv.mode == DiffMode::Unified {
                    active_pill
                } else {
                    inactive_pill
                },
            ),
            Span::styled(" ", Style::default().bg(Theme::BG_BAR)),
            Span::styled(
                split_label,
                if dv.mode == DiffMode::Split {
                    active_pill
                } else {
                    inactive_pill
                },
            ),
            Span::styled(" ", Style::default().bg(Theme::BG_BAR)),
        ]);
        f.render_widget(Paragraph::new(top_line), top);

        // Body: LEFT = diff view, RIGHT = file picker list
        let body = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(36), Constraint::Length(34.min(area.width / 3).max(22))])
            .split(rows[1]);
        let diff_rect = body[0];
        let files_rect = body[1];
        dv.files_rect = files_rect;

        // Render left diff pane
        let selected = dv.file_idx.min(dv.files.len().saturating_sub(1));
        let cur_file = dv.files.get(selected);
        let diff_title = if dv.search_active {
            format!(" /{}|  [Enter] Jump  [Esc] Cancel ", dv.search_query)
        } else if !dv.search_matches.is_empty() {
            format!(
                " {}  [match {}/{} — n/N] ",
                cur_file.map(|f| f.path.as_str()).unwrap_or("Diff"),
                dv.search_idx + 1,
                dv.search_matches.len()
            )
        } else {
            match cur_file {
                Some(fe) => format!(" {}  (+{} / -{})  [/] Search ", fe.path, fe.added, fe.removed),
                None => " Diff ".to_string(),
            }
        };
        let inner_w = diff_rect.width.saturating_sub(2) as usize;
        let inner_diff_h = diff_rect.height.saturating_sub(2) as usize;
        // Rebuild highlighted diff cache ONLY when file, mode, or width actually changes
        if dv.cached_file_idx != selected
            || dv.cached_mode != dv.mode
            || dv.cached_width != inner_w
        {
            dv.cached_lines = match cur_file {
                Some(fe) => match dv.mode {
                    DiffMode::Unified => render_diff_unified(&fe.diff_text, &fe.path),
                    DiffMode::Split => render_diff_split(&fe.diff_text, &fe.path, inner_w),
                },
                None => vec![Line::from(Span::styled(" (no diff)", Theme::muted()))],
            };
            dv.cached_file_idx = selected;
            dv.cached_mode = dv.mode;
            dv.cached_width = inner_w;
        }
        let total_diff_lines = dv.cached_lines.len();
        let max_scroll = total_diff_lines.saturating_sub(inner_diff_h) as u16;
        dv.scroll_y = dv.scroll_y.min(max_scroll);
        // True O(viewport_height) slice for huge diffs!
        let start = dv.scroll_y as usize;
        let end = (start + inner_diff_h).min(total_diff_lines);
        let visible_diff: Vec<Line<'static>> = dv.cached_lines[start..end].to_vec();

        let diff_border = if dv.focus_files {
            Theme::border()
        } else {
            Theme::border_focus()
        };
        let files_border = if dv.focus_files {
            Theme::border_focus()
        } else {
            Theme::border()
        };
        f.render_widget(
            Paragraph::new(visible_diff).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(diff_border)
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(diff_title),
            ),
            diff_rect,
        );
        if total_diff_lines > inner_diff_h {
            let mut sb_state = ScrollbarState::new(total_diff_lines.saturating_sub(inner_diff_h))
                .position(dv.scroll_y as usize);
            let sb = Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .thumb_symbol("▐")
                .track_symbol(Some("│"))
                .thumb_style(Style::default().fg(Color::Rgb(78, 92, 118)))
                .track_style(Style::default().fg(Color::Rgb(34, 40, 52)));
            f.render_stateful_widget(sb, diff_rect, &mut sb_state);
        }

        // Render right file list pane
        let inner_h = files_rect.height.saturating_sub(2) as usize;
        let scroll_start = selected.saturating_sub(inner_h.saturating_sub(1));
        let file_items: Vec<ListItem> = dv
            .files
            .iter()
            .enumerate()
            .skip(scroll_start)
            .take(inner_h)
            .map(|(i, fe)| {
                let is_sel = i == selected;
                let counts = format!("+{}/-{}", fe.added, fe.removed);
                let avail = files_rect
                    .width
                    .saturating_sub(4 + counts.len() as u16) as usize;
                let short_path = if fe.path.chars().count() > avail {
                    let tail: String = fe
                        .path
                        .chars()
                        .rev()
                        .take(avail.saturating_sub(1))
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect();
                    format!("…{tail}")
                } else {
                    fe.path.clone()
                };
                let pad = avail.saturating_sub(short_path.chars().count());
                let bg = if is_sel {
                    Color::Rgb(42, 46, 66)
                } else {
                    Theme::BG_MODAL
                };
                let name_style = if is_sel {
                    Style::default()
                        .fg(Color::White)
                        .bg(bg)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(Theme::TEXT).bg(bg)
                };
                ListItem::new(Line::from(vec![
                    Span::styled(format!(" {short_path}{} ", " ".repeat(pad)), name_style),
                    Span::styled(
                        format!("{counts} "),
                        Style::default().fg(Theme::OK).bg(bg),
                    ),
                ]))
            })
            .collect();
        f.render_widget(
            List::new(file_items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(files_border)
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(format!(" Files ({}) ", dv.files.len())),
            ),
            files_rect,
        );
    }

    fn render_artifact_viewer(&self, f: &mut Frame, area: Rect) {
        let Some((title, content, scroll)) = &self.artifact_viewer else {
            return;
        };
        let rect = area;
        f.render_widget(Clear, rect);
        let rendered = render_markdown(content, " ");
        let total_lines = rendered.len();
        let inner_h = rect.height.saturating_sub(2) as usize;
        let actions_hint = if self.artifact_modal.is_some() {
            "[A] Accept  [D] Decline  [Esc] Close"
        } else {
            "[Esc] Close"
        };
        let title_str = if self.artifact_search_active {
            format!(" {title} — /{}|  [Enter] Jump  [Esc] Cancel ", self.artifact_search_query)
        } else if !self.artifact_search_matches.is_empty() {
            format!(
                " {title} — [match {}/{} — n/N]  {actions_hint} ",
                self.artifact_search_idx + 1,
                self.artifact_search_matches.len()
            )
        } else {
            format!(" {title} — [↑↓/PgUp/Dn] Scroll  [/] Search  {actions_hint} ")
        };
        let p = Paragraph::new(rendered)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Theme::border_focus())
                    .style(Style::default().bg(Theme::BG_MODAL))
                    .title(title_str),
            )
            .wrap(Wrap { trim: false })
            .scroll((*scroll, 0));
        f.render_widget(p, rect);
        if total_lines > inner_h {
            let mut sb_state = ScrollbarState::new(total_lines.saturating_sub(inner_h))
                .position(*scroll as usize);
            let sb = Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .thumb_symbol("▐")
                .track_symbol(Some("│"))
                .thumb_style(Style::default().fg(Color::Rgb(78, 92, 118)))
                .track_style(Style::default().fg(Color::Rgb(34, 40, 52)));
            f.render_stateful_widget(sb, rect, &mut sb_state);
        }
    }

    fn render_queue_modal(&self, f: &mut Frame, area: Rect) {
        let Some(selected) = self.queue_modal else {
            return;
        };
        let rect = area;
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
        let rect = area;
        f.render_widget(Clear, rect);
        let inner_h = rect.height.saturating_sub(2) as usize;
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
                let label = if let Some((ref rid, ref buf)) = self.session_rename {
                    if s.id == *rid {
                        format!("{buf}|")
                    } else {
                        s.title
                            .as_deref()
                            .filter(|t| !t.is_empty())
                            .unwrap_or(&s.preview)
                            .to_string()
                    }
                } else {
                    s.title
                        .as_deref()
                        .filter(|t| !t.is_empty())
                        .unwrap_or(&s.preview)
                        .to_string()
                };
                let warn_suffix = if self.session_confirm_delete.as_deref() == Some(s.id.as_str()) {
                    "   [press d/y to DELETE, Esc cancel]"
                } else {
                    ""
                };
                ListItem::new(Span::styled(
                    format!(
                        " {}  ({:>2})  {dir_tag}{label}{warn_suffix}",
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

fn extract_last_code_block(md: &str) -> Option<String> {
    let mut in_block = false;
    let mut cur: Vec<&str> = Vec::new();
    let mut last: Option<String> = None;
    for line in md.lines() {
        if line.trim_start().starts_with("```") {
            if in_block {
                last = Some(cur.join("\n"));
                cur.clear();
                in_block = false;
            } else {
                in_block = true;
            }
        } else if in_block {
            cur.push(line);
        }
    }
    last
}

fn highlight_line_range(line: &Line<'static>, start_col: usize, end_col: usize) -> Line<'static> {
    let sel_style = Style::default()
        .bg(Color::Rgb(58, 92, 148))
        .fg(Color::Rgb(245, 248, 255));
    let mut out_spans: Vec<Span<'static>> = Vec::new();
    let mut col = 0usize;
    for span in &line.spans {
        let mut buf = String::new();
        let mut buf_sel = false;
        let mut started = false;
        for ch in span.content.chars() {
            let cw = char_col_width(ch);
            let in_sel = col >= start_col && col < end_col;
            if started && in_sel != buf_sel {
                let st = if buf_sel { sel_style } else { span.style };
                out_spans.push(Span::styled(std::mem::take(&mut buf), st));
            }
            buf_sel = in_sel;
            started = true;
            buf.push(ch);
            col += cw;
        }
        if !buf.is_empty() {
            let st = if buf_sel { sel_style } else { span.style };
            out_spans.push(Span::styled(buf, st));
        }
    }
    Line::from(out_spans)
}

fn extract_line_range(line: &Line<'static>, start_col: usize, end_col: usize) -> String {
    let mut out = String::new();
    let mut col = 0usize;
    for span in &line.spans {
        for ch in span.content.chars() {
            let cw = char_col_width(ch);
            if col >= end_col {
                return out;
            }
            if col >= start_col {
                out.push(ch);
            }
            col += cw;
        }
    }
    out
}

fn word_col_bounds(line: &Line<'static>, target_col: usize) -> Option<(usize, usize)> {
    let mut cells: Vec<(usize, usize, char)> = Vec::new();
    let mut col = 0usize;
    for span in &line.spans {
        for ch in span.content.chars() {
            let cw = char_col_width(ch);
            cells.push((col, col + cw, ch));
            col += cw;
        }
    }
    if cells.is_empty() {
        return None;
    }
    let idx = cells
        .iter()
        .position(|(s, e, _)| target_col >= *s && target_col < *e)?;
    let is_word = |c: char| c.is_alphanumeric() || c == '_' || c == '-' || c == '.';
    let target_is_word = is_word(cells[idx].2);
    let target_is_ws = cells[idx].2.is_whitespace();
    let same_class = |c: char| {
        if target_is_ws {
            c.is_whitespace()
        } else if target_is_word {
            is_word(c)
        } else {
            !c.is_whitespace() && !is_word(c)
        }
    };
    let mut left = idx;
    while left > 0 && same_class(cells[left - 1].2) {
        left -= 1;
    }
    let mut right = idx;
    while right + 1 < cells.len() && same_class(cells[right + 1].2) {
        right += 1;
    }
    Some((cells[left].0, cells[right].1))
}

fn copy_to_clipboard(text: &str) -> &'static str {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let candidates: &[(&str, &[&str])] = &[
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["--clipboard", "--input"]),
    ];
    for (bin, args) in candidates {
        if let Ok(mut child) = Command::new(bin)
            .args(*args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if child.wait().map(|s| s.success()).unwrap_or(false) {
                return bin;
            }
        }
    }
    // OSC 52 fallback (works in Ghostty, Kitty, Alacritty, WezTerm, tmux, SSH)
    let b64 = base64_encode(text.as_bytes());
    let mut out = io::stdout();
    let _ = write!(out, "\x1b]52;c;{b64}\x07");
    let _ = out.flush();
    "OSC52"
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

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn unescape_shell_path(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                out.push(next);
                continue;
            }
        }
        out.push(c);
    }
    out
}

fn parse_single_image_path_token(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let decoded = if let Some(rest) = trimmed.strip_prefix("file://") {
        percent_decode(rest)
    } else if (trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2)
        || (trimmed.starts_with('\'') && trimmed.ends_with('\'') && trimmed.len() >= 2)
    {
        trimmed[1..trimmed.len() - 1].to_string()
    } else {
        unescape_shell_path(trimmed)
    };
    let expanded = if let Some(rest) = decoded.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            PathBuf::from(home).join(rest)
        } else {
            PathBuf::from(&decoded)
        }
    } else {
        PathBuf::from(&decoded)
    };
    if image_mime_for_path(&expanded).is_some() && expanded.is_file() {
        Some(expanded)
    } else {
        None
    }
}

fn extract_pasted_image_paths(text: &str) -> Option<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let p = parse_single_image_path_token(trimmed)?;
        paths.push(p);
    }
    if paths.is_empty() {
        None
    } else {
        Some(paths)
    }
}

fn load_clipboard_images_from_uri_list(raw: &str, max_bytes: usize) -> Vec<(String, &'static str, Vec<u8>)> {
    let mut out = Vec::new();
    if let Some(paths) = extract_pasted_image_paths(raw) {
        for p in paths {
            if let Some(mime) = image_mime_for_path(&p) {
                if let Ok(bytes) = std::fs::read(&p) {
                    if !bytes.is_empty() && bytes.len() <= max_bytes {
                        let name = p
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("image")
                            .to_string();
                        out.push((name, mime, bytes));
                    }
                }
            }
        }
    }
    out
}

fn paste_images_from_clipboard() -> Vec<(String, &'static str, Vec<u8>)> {
    use std::process::{Command, Stdio};

    const MAX_BYTES: usize = 10 * 1024 * 1024;
    let mimes = ["image/png", "image/jpeg", "image/webp"];

    // 1. Wayland: wl-paste
    if let Ok(types_out) = Command::new("wl-paste")
        .arg("--list-types")
        .stderr(Stdio::null())
        .output()
    {
        if types_out.status.success() {
            let list = String::from_utf8_lossy(&types_out.stdout);
            for mime in mimes {
                if list.lines().any(|l| l.trim() == mime) {
                    if let Ok(img) = Command::new("wl-paste")
                        .args(["--type", mime])
                        .stderr(Stdio::null())
                        .output()
                    {
                        if img.status.success()
                            && !img.stdout.is_empty()
                            && img.stdout.len() <= MAX_BYTES
                        {
                            return vec![("pasted".to_string(), mime, img.stdout)];
                        }
                    }
                }
            }
            if list.lines().any(|l| l.trim() == "text/uri-list") {
                if let Ok(uris) = Command::new("wl-paste")
                    .args(["--type", "text/uri-list"])
                    .stderr(Stdio::null())
                    .output()
                {
                    if uris.status.success() {
                        let raw = String::from_utf8_lossy(&uris.stdout);
                        let imgs = load_clipboard_images_from_uri_list(&raw, MAX_BYTES);
                        if !imgs.is_empty() {
                            return imgs;
                        }
                    }
                }
            }
        }
    }

    // 2. X11: xclip
    if let Ok(types_out) = Command::new("xclip")
        .args(["-selection", "clipboard", "-t", "TARGETS", "-o"])
        .stderr(Stdio::null())
        .output()
    {
        if types_out.status.success() {
            let list = String::from_utf8_lossy(&types_out.stdout);
            for mime in mimes {
                if list.lines().any(|l| l.trim() == mime) {
                    if let Ok(img) = Command::new("xclip")
                        .args(["-selection", "clipboard", "-t", mime, "-o"])
                        .stderr(Stdio::null())
                        .output()
                    {
                        if img.status.success()
                            && !img.stdout.is_empty()
                            && img.stdout.len() <= MAX_BYTES
                        {
                            return vec![("pasted".to_string(), mime, img.stdout)];
                        }
                    }
                }
            }
            if list.lines().any(|l| l.trim() == "text/uri-list") {
                if let Ok(uris) = Command::new("xclip")
                    .args(["-selection", "clipboard", "-t", "text/uri-list", "-o"])
                    .stderr(Stdio::null())
                    .output()
                {
                    if uris.status.success() {
                        let raw = String::from_utf8_lossy(&uris.stdout);
                        let imgs = load_clipboard_images_from_uri_list(&raw, MAX_BYTES);
                        if !imgs.is_empty() {
                            return imgs;
                        }
                    }
                }
            }
        }
    }

    Vec::new()
}

fn paste_text_from_clipboard() -> Option<String> {
    use std::process::{Command, Stdio};

    for (bin, args) in [
        ("wl-paste", &["--no-newline"][..]),
        ("xclip", &["-selection", "clipboard", "-o"][..]),
        ("xsel", &["--clipboard", "--output"][..]),
    ] {
        if let Ok(out) = Command::new(bin)
            .args(args)
            .stderr(Stdio::null())
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).to_string();
                if !s.is_empty() {
                    return Some(s);
                }
            }
        }
    }
    None
}

fn base64_encode(input: &[u8]) -> String {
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

fn parse_hunk_start(line: &str) -> Option<(usize, usize)> {
    // Parse "@@ -old_start[,len] +new_start[,len] @@"
    let rest = line.strip_prefix("@@ ")?;
    let mut parts = rest.split_whitespace();
    let old_part = parts.next()?.strip_prefix('-')?;
    let new_part = parts.next()?.strip_prefix('+')?;
    let old_start = old_part.split(',').next()?.parse::<usize>().ok()?;
    let new_start = new_part.split(',').next()?.parse::<usize>().ok()?;
    Some((old_start, new_start))
}

fn make_highlighter<'a>(
    path: &str,
) -> (
    &'static syntect::parsing::SyntaxSet,
    syntect::easy::HighlightLines<'a>,
) {
    use std::sync::OnceLock;
    use syntect::easy::HighlightLines;
    use syntect::highlighting::ThemeSet;
    use syntect::parsing::SyntaxSet;

    static SS: OnceLock<SyntaxSet> = OnceLock::new();
    static TS: OnceLock<ThemeSet> = OnceLock::new();
    let ss = SS.get_or_init(SyntaxSet::load_defaults_newlines);
    let ts = TS.get_or_init(ThemeSet::load_defaults);
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    let syntax = ss
        .find_syntax_by_extension(ext)
        .unwrap_or_else(|| ss.find_syntax_plain_text());
    let theme = &ts.themes["base16-ocean.dark"];
    (ss, HighlightLines::new(syntax, theme))
}

fn hl_spans_with(
    hl: &mut syntect::easy::HighlightLines<'_>,
    ss: &syntect::parsing::SyntaxSet,
    code: &str,
    bg: Option<Color>,
    fallback_fg: Color,
    use_hl: bool,
) -> Vec<Span<'static>> {
    if !use_hl {
        let mut style = Style::default().fg(fallback_fg);
        if let Some(b) = bg {
            style = style.bg(b);
        }
        return vec![Span::styled(code.to_string(), style)];
    }
    if let Ok(ranges) = hl.highlight_line(code, ss) {
        ranges
            .into_iter()
            .map(|(st, text)| {
                let mut style = Style::default().fg(Color::Rgb(
                    st.foreground.r,
                    st.foreground.g,
                    st.foreground.b,
                ));
                if let Some(b) = bg {
                    style = style.bg(b);
                }
                Span::styled(text.to_string(), style)
            })
            .collect()
    } else {
        let mut style = Style::default().fg(fallback_fg);
        if let Some(b) = bg {
            style = style.bg(b);
        }
        vec![Span::styled(code.to_string(), style)]
    }
}

fn render_diff_unified(diff_text: &str, path: &str) -> Vec<Line<'static>> {
    let line_count = diff_text.lines().count();
    let use_hl = line_count <= 1500;
    let (ss, mut hl) = make_highlighter(path);
    let mut old_ln = 0usize;
    let mut new_ln = 0usize;
    let mut out = Vec::with_capacity(line_count);
    for l in diff_text.lines() {
        if l.starts_with("+++") || l.starts_with("---") || l.starts_with("diff ") || l.starts_with("index ") {
            out.push(Line::from(Span::styled(format!(" {l}"), Theme::muted())));
        } else if l.starts_with("@@") {
            if let Some((o, n)) = parse_hunk_start(l) {
                old_ln = o;
                new_ln = n;
            }
            out.push(Line::from(Span::styled(
                format!(" {l}"),
                Style::default()
                    .fg(Theme::ACCENT)
                    .add_modifier(Modifier::BOLD),
            )));
        } else if let Some(code) = l.strip_prefix('+') {
            let bg = Color::Rgb(22, 46, 32);
            let mut spans = vec![Span::styled(
                format!("     {:>4} + ", new_ln),
                Style::default().fg(Theme::OK).bg(bg),
            )];
            spans.extend(hl_spans_with(&mut hl, ss, code, Some(bg), Theme::OK, use_hl));
            new_ln += 1;
            out.push(Line::from(spans));
        } else if let Some(code) = l.strip_prefix('-') {
            let bg = Color::Rgb(54, 24, 28);
            let mut spans = vec![Span::styled(
                format!(" {:>4}     - ", old_ln),
                Style::default().fg(Theme::DANGER).bg(bg),
            )];
            spans.extend(hl_spans_with(&mut hl, ss, code, Some(bg), Theme::DANGER, use_hl));
            old_ln += 1;
            out.push(Line::from(spans));
        } else {
            let code = l.strip_prefix(' ').unwrap_or(l);
            let mut spans = vec![Span::styled(
                format!(" {:>4} {:>4}   ", old_ln, new_ln),
                Theme::muted(),
            )];
            spans.extend(hl_spans_with(&mut hl, ss, code, None, Theme::TEXT, use_hl));
            old_ln += 1;
            new_ln += 1;
            out.push(Line::from(spans));
        }
    }
    out
}

fn render_diff_split(diff_text: &str, path: &str, inner_width: usize) -> Vec<Line<'static>> {
    let line_count = diff_text.lines().count();
    let use_hl = line_count <= 1500;
    let (ss, mut hl_old) = make_highlighter(path);
    let (_, mut hl_new) = make_highlighter(path);
    let half = inner_width.saturating_sub(3) / 2;
    let code_w = half.saturating_sub(6).max(8);
    let fit_code = |s: &str| -> String {
        let truncated: String = s.chars().take(code_w).collect();
        let pad = code_w.saturating_sub(truncated.chars().count());
        format!("{truncated}{}", " ".repeat(pad))
    };

    let mut out: Vec<Line<'static>> = Vec::with_capacity(line_count);
    let mut del_buf: Vec<(usize, &str)> = Vec::new();
    let mut add_buf: Vec<(usize, &str)> = Vec::new();
    let mut old_ln = 0usize;
    let mut new_ln = 0usize;

    let flush_pair = |out: &mut Vec<Line<'static>>,
                      del: &mut Vec<(usize, &str)>,
                      add: &mut Vec<(usize, &str)>,
                      hl_old: &mut syntect::easy::HighlightLines<'_>,
                      hl_new: &mut syntect::easy::HighlightLines<'_>| {
        let max_len = del.len().max(add.len());
        for i in 0..max_len {
            let mut spans = Vec::new();
            if let Some((ln, txt)) = del.get(i) {
                let bg = Color::Rgb(54, 24, 28);
                spans.push(Span::styled(
                    format!(" {:>4} ", ln),
                    Style::default().fg(Theme::DANGER).bg(bg),
                ));
                spans.extend(hl_spans_with(hl_old, ss, &fit_code(txt), Some(bg), Theme::DANGER, use_hl));
            } else {
                spans.push(Span::styled(
                    format!(" {:>4} {}", "", fit_code("")),
                    Style::default().bg(Theme::BG_CODE),
                ));
            }
            spans.push(Span::styled(" │ ", Theme::muted()));
            if let Some((ln, txt)) = add.get(i) {
                let bg = Color::Rgb(22, 46, 32);
                spans.push(Span::styled(
                    format!("{:>4} ", ln),
                    Style::default().fg(Theme::OK).bg(bg),
                ));
                spans.extend(hl_spans_with(hl_new, ss, &fit_code(txt), Some(bg), Theme::OK, use_hl));
            } else {
                spans.push(Span::styled(
                    format!("{:>4} {}", "", fit_code("")),
                    Style::default().bg(Theme::BG_CODE),
                ));
            }
            out.push(Line::from(spans));
        }
        del.clear();
        add.clear();
    };

    for l in diff_text.lines() {
        if l.starts_with("diff ") || l.starts_with("index ") || l.starts_with("---") || l.starts_with("+++") {
            flush_pair(&mut out, &mut del_buf, &mut add_buf, &mut hl_old, &mut hl_new);
            out.push(Line::from(Span::styled(format!(" {l}"), Theme::muted())));
        } else if l.starts_with("@@") {
            flush_pair(&mut out, &mut del_buf, &mut add_buf, &mut hl_old, &mut hl_new);
            if let Some((o, n)) = parse_hunk_start(l) {
                old_ln = o;
                new_ln = n;
            }
            out.push(Line::from(Span::styled(
                format!(" {l}"),
                Style::default()
                    .fg(Theme::ACCENT)
                    .add_modifier(Modifier::BOLD),
            )));
        } else if let Some(rest) = l.strip_prefix('-') {
            del_buf.push((old_ln, rest));
            old_ln += 1;
        } else if let Some(rest) = l.strip_prefix('+') {
            add_buf.push((new_ln, rest));
            new_ln += 1;
        } else {
            flush_pair(&mut out, &mut del_buf, &mut add_buf, &mut hl_old, &mut hl_new);
            let ctx = l.strip_prefix(' ').unwrap_or(l);
            let fitted = fit_code(ctx);
            let mut spans = vec![Span::styled(format!(" {:>4} ", old_ln), Theme::muted())];
            let left_hl = hl_spans_with(&mut hl_old, ss, &fitted, None, Theme::TEXT, use_hl);
            spans.extend(left_hl.clone());
            spans.push(Span::styled(" │ ", Theme::muted()));
            spans.push(Span::styled(format!("{:>4} ", new_ln), Theme::muted()));
            spans.extend(left_hl);
            old_ln += 1;
            new_ln += 1;
            out.push(Line::from(spans));
        }
    }
    flush_pair(&mut out, &mut del_buf, &mut add_buf, &mut hl_old, &mut hl_new);
    out
}

fn is_groupable_item(items: &[ChatItem], idx: usize, expanded_cards: &HashSet<String>) -> bool {
    match &items[idx] {
        ChatItem::Tool(card) => !expanded_cards.contains(&card.id),
        ChatItem::Assistant { content, reasoning } => {
            content.trim().is_empty() && reasoning.as_deref().map(|r| !r.trim().is_empty()).unwrap_or(false)
        }
        ChatItem::Notice(msg) if msg.starts_with("↳ tokens:") => {
            // Fold token lines that belong to intermediate tool/thinking steps
            let prev_is_process = idx > 0
                && match &items[idx - 1] {
                    ChatItem::Tool(_) => true,
                    ChatItem::Assistant { content, .. } => content.trim().is_empty(),
                    _ => false,
                };
            let next_is_tool = items[idx + 1..]
                .iter()
                .take_while(|it| !matches!(it, ChatItem::User(_)))
                .any(|it| matches!(it, ChatItem::Tool(_)));
            prev_is_process || next_is_tool
        }
        _ => false,
    }
}

fn build_process_group_line(slice: &[ChatItem], tail_busy: bool, spinner_tick: usize) -> Line<'static> {
    let mut shell_n = 0usize;
    let mut read_n = 0usize;
    let mut edit_n = 0usize;
    let mut search_n = 0usize;
    let mut web_n = 0usize;
    let mut other_n = 0usize;
    let mut think_n = 0usize;
    let mut running = tail_busy;
    let mut errors = 0usize;
    let mut total_ms = 0u64;

    for it in slice {
        match it {
            ChatItem::Tool(c) => {
                total_ms += c.elapsed_ms;
                match c.status {
                    ToolCardStatus::Running => running = true,
                    ToolCardStatus::Error | ToolCardStatus::Denied => errors += 1,
                    ToolCardStatus::Done => {}
                }
                match c.name.as_str() {
                    "shell" | "shell_bg" | "bg_logs" | "bg_kill" => shell_n += 1,
                    "read_file" => read_n += 1,
                    "write_file" | "edit_file" => edit_n += 1,
                    "search_files" => search_n += 1,
                    "web_search" | "web_fetch" | "browser_open" | "browser_click" | "browser_type" | "browser_eval" => web_n += 1,
                    _ => other_n += 1,
                }
            }
            ChatItem::Assistant { .. } => think_n += 1,
            _ => {}
        }
    }

    let mut parts: Vec<String> = Vec::new();
    if shell_n > 0 {
        parts.push(format!("{shell_n} shell"));
    }
    if read_n > 0 {
        parts.push(format!("{read_n} read"));
    }
    if edit_n > 0 {
        parts.push(format!("{edit_n} edit"));
    }
    if search_n > 0 {
        parts.push(format!("{search_n} search"));
    }
    if web_n > 0 {
        parts.push(format!("{web_n} web"));
    }
    if other_n > 0 {
        parts.push(format!("{other_n} tool"));
    }
    if think_n > 0 {
        parts.push(format!("{think_n} thinking"));
    }
    if errors > 0 {
        parts.push(format!("{errors} err"));
    }
    let summary = parts.join(" · ");
    let elapsed = if total_ms >= 1000 {
        format!(" · {:.2}s", total_ms as f64 / 1000.0)
    } else if total_ms > 0 {
        format!(" · {total_ms}ms")
    } else {
        String::new()
    };

    let spinner = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    let (icon, color, verb) = if running {
        (spinner[spinner_tick % spinner.len()], Theme::WARN, "Working… ")
    } else if errors > 0 {
        ("⚠", Theme::WARN, "Ran ")
    } else {
        ("✓", Theme::OK, "Ran ")
    };

    Line::from(vec![
        Span::styled("  ▸ ", Theme::muted()),
        Span::styled(
            format!("{icon} {verb}"),
            Style::default().fg(color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(summary, Theme::text()),
        Span::styled(format!("{elapsed} — Ctrl+O to expand"), Theme::muted()),
    ])
}

/// Strip ANSI escape codes, control chars, carriage returns, and binary replacement bytes
/// so raw binary output (e.g. `head /usr/bin/...`) can never corrupt the ratatui terminal buffer.
fn sanitize_for_tui(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            // Skip ANSI CSI (`ESC [ ... final`) or OSC (`ESC ] ... BEL`) sequences
            match chars.peek() {
                Some('[') => {
                    chars.next();
                    while let Some(c) = chars.next() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                    }
                }
                _ => {}
            }
            continue;
        }
        if ch == '\t' {
            out.push_str("  ");
        } else if ch == '\u{FFFD}' {
            out.push('.');
        } else if ch.is_control() {
            // Drop \r, \x00..\x1f, \x7f, C1 controls
            continue;
        } else {
            out.push(ch);
        }
    }
    out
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

fn clip_to_col_width(text: &str, max_w: usize) -> (String, usize) {
    let mut col_w = 0usize;
    let mut clipped = String::new();
    let mut truncated = false;
    for ch in text.chars() {
        let cw = char_col_width(ch);
        if col_w + cw > max_w {
            truncated = true;
            break;
        }
        clipped.push(ch);
        col_w += cw;
    }
    if truncated && !clipped.is_empty() {
        if let Some(last) = clipped.pop() {
            col_w = col_w.saturating_sub(char_col_width(last));
        }
        clipped.push('…');
        col_w += 1;
    }
    (clipped, col_w)
}

fn tool_display_label(name: &str) -> &str {
    match name {
        "shell" => "Shell",
        "read_file" => "Read",
        "write_file" => "Write",
        "edit_file" => "Edit",
        "multi_edit" => "Multi Edit",
        "search_files" => "Search",
        "list_dir" => "List Dir",
        "outline_file" => "Outline",
        "web_search" => "Web Search",
        "web_fetch" => "Web Fetch",
        "load_tools" => "Load",
        "browser_open" => "Browser Open",
        "browser_click" => "Browser Click",
        "browser_type" => "Browser Type",
        "browser_eval" => "Browser Eval",
        "ask_user" => "Question",
        other => other,
    }
}

/// Find the byte index right after `"key" : ` in a (possibly truncated) JSON object.
fn find_partial_json_value_start<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let mut search = json;
    while let Some(pos) = search.find(&needle) {
        let after_key = &search[pos + needle.len()..];
        let trimmed = after_key.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            return Some(after_colon.trim_start());
        }
        search = after_key;
    }
    None
}

/// Decode a JSON string literal starting after its opening `"`, tolerating truncation.
fn decode_partial_json_str(rest: &str) -> String {
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => break,
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('/') => out.push('/'),
                Some('b') => out.push('\u{0008}'),
                Some('f') => out.push('\u{000C}'),
                Some('u') => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        if let Some(h) = chars.next() {
                            hex.push(h);
                        } else {
                            return out;
                        }
                    }
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(c) = char::from_u32(code) {
                            out.push(c);
                        }
                    }
                }
                None => break,
                Some(other) => out.push(other),
            },
            other => out.push(other),
        }
    }
    out
}

fn extract_partial_json_string(json: &str, key: &str) -> Option<String> {
    let val = find_partial_json_value_start(json, key)?;
    let rest = val.strip_prefix('"')?;
    Some(decode_partial_json_str(rest))
}

fn extract_partial_json_u64(json: &str, key: &str) -> Option<u64> {
    let val = find_partial_json_value_start(json, key)?;
    let digits: String = val.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

fn extract_partial_json_string_array(json: &str, key: &str) -> Vec<String> {
    let Some(val) = find_partial_json_value_start(json, key) else {
        return Vec::new();
    };
    let Some(mut rest) = val.strip_prefix('[') else {
        return Vec::new();
    };
    let mut items = Vec::new();
    loop {
        rest = rest.trim_start();
        if rest.starts_with(']') || rest.is_empty() {
            break;
        }
        if let Some(after_q) = rest.strip_prefix('"') {
            items.push(decode_partial_json_str(after_q));
            // Advance past closing quote if present
            let mut escaped = false;
            let mut end_idx = after_q.len();
            for (i, c) in after_q.char_indices() {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    end_idx = i + 1;
                    break;
                }
            }
            rest = after_q[end_idx..].trim_start();
            if let Some(after_comma) = rest.strip_prefix(',') {
                rest = after_comma;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    items
}

/// Format streaming (possibly incomplete) tool-call JSON arguments into
/// `(header_line, optional_multiline_body)` without exposing raw JSON syntax.
fn format_partial_tool_preview(name: &str, partial: &str) -> (String, Option<String>) {
    let trimmed = partial.trim();
    if trimmed.is_empty() || trimmed == "{" {
        return (String::new(), None);
    }

    let split_header_body = |prefix: &str, text: String| -> (String, Option<String>) {
        if let Some((first, rest)) = text.split_once('\n') {
            let body = if rest.trim().is_empty() {
                None
            } else {
                Some(rest.to_string())
            };
            (format!("{prefix}{first}"), body)
        } else {
            (format!("{prefix}{text}"), None)
        }
    };

    match name {
        "shell" => {
            if let Some(cmd) = extract_partial_json_string(trimmed, "command") {
                split_header_body("$ ", cmd)
            } else {
                (String::new(), None)
            }
        }
        "read_file" | "outline_file" | "list_dir" => {
            if let Some(path) = extract_partial_json_string(trimmed, "path") {
                let start = extract_partial_json_u64(trimmed, "start_line");
                let end = extract_partial_json_u64(trimmed, "end_line");
                let label = match (start, end) {
                    (Some(a), Some(b)) => format!("{path} (L{a}–{b})"),
                    (Some(a), None) => format!("{path} (L{a}+)"),
                    _ => path,
                };
                (label, None)
            } else {
                (String::new(), None)
            }
        }
        "write_file" => {
            let path = extract_partial_json_string(trimmed, "path").unwrap_or_default();
            let body = extract_partial_json_string(trimmed, "content")
                .filter(|c| !c.is_empty())
                .or_else(|| {
                    // For >1200B streaming writes, `path` and `"content":"` have scrolled off.
                    if path.is_empty() && !trimmed.starts_with('{') {
                        let decoded = decode_partial_json_str(trimmed);
                        if decoded.trim().is_empty() {
                            None
                        } else {
                            Some(decoded)
                        }
                    } else {
                        None
                    }
                });
            (path, body)
        }
        "edit_file" | "multi_edit" => {
            let path = extract_partial_json_string(trimmed, "path")
                .map(|p| format!("patch {p}"))
                .unwrap_or_default();
            let body = extract_partial_json_string(trimmed, "new_string")
                .or_else(|| extract_partial_json_string(trimmed, "new_text"))
                .or_else(|| extract_partial_json_string(trimmed, "replacement"))
                .filter(|b| !b.is_empty());
            (path, body)
        }
        "search_files" => {
            let query = extract_partial_json_string(trimmed, "query").unwrap_or_default();
            let path = extract_partial_json_string(trimmed, "path").unwrap_or_default();
            if query.is_empty() {
                (path, None)
            } else if path.is_empty() {
                (format!("\"{query}\""), None)
            } else {
                (format!("\"{query}\" in {path}"), None)
            }
        }
        "web_search" => {
            if let Some(q) = extract_partial_json_string(trimmed, "query") {
                (format!("\"{q}\""), None)
            } else {
                (String::new(), None)
            }
        }
        "web_fetch" | "browser_open" => (
            extract_partial_json_string(trimmed, "url").unwrap_or_default(),
            None,
        ),
        "browser_click" => (
            extract_partial_json_string(trimmed, "selector")
                .map(|s| format!("click {s}"))
                .unwrap_or_default(),
            None,
        ),
        "browser_type" => {
            let text = extract_partial_json_string(trimmed, "text").unwrap_or_default();
            let sel = extract_partial_json_string(trimmed, "selector").unwrap_or_default();
            match (text.is_empty(), sel.is_empty()) {
                (false, false) => (format!("type \"{text}\" → {sel}"), None),
                (false, true) => (format!("type \"{text}\""), None),
                (true, false) => (format!("type → {sel}"), None),
                (true, true) => (String::new(), None),
            }
        }
        "browser_eval" => {
            if let Some(js) = extract_partial_json_string(trimmed, "js") {
                split_header_body("", js)
            } else {
                (String::new(), None)
            }
        }
        "load_tools" => {
            let names = extract_partial_json_string_array(trimmed, "names");
            (names.join(", "), None)
        }
        _ => {
            // Best-effort: pull the first string value without showing raw JSON braces/keys.
            if let Some(colon) = trimmed.find(':') {
                let after = trimmed[colon + 1..].trim_start();
                if let Some(rest) = after.strip_prefix('"') {
                    let val = decode_partial_json_str(rest);
                    return split_header_body("", val);
                }
            }
            (String::new(), None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_shell_command_hides_raw_json() {
        let raw = r#"{"command":"head -30 src/app/api/admin/overview/route.ts; echo ===; head -2"#;
        let (header, body) = format_partial_tool_preview("shell", raw);
        assert_eq!(
            header,
            "$ head -30 src/app/api/admin/overview/route.ts; echo ===; head -2"
        );
        assert!(body.is_none());
    }

    #[test]
    fn partial_shell_multiline_splits_header_and_body() {
        let raw = r#"{"command":"echo line1\necho line2\necho line3"#;
        let (header, body) = format_partial_tool_preview("shell", raw);
        assert_eq!(header, "$ echo line1");
        assert_eq!(body.as_deref(), Some("echo line2\necho line3"));
    }

    #[test]
    fn partial_read_file_with_line_range() {
        let raw = r#"{"path":"src/main.rs","start_line":10,"end_line":40"#;
        let (header, body) = format_partial_tool_preview("read_file", raw);
        assert_eq!(header, "src/main.rs (L10–40)");
        assert!(body.is_none());
    }

    #[test]
    fn partial_write_file_extracts_path_and_content() {
        let raw = r#"{"path":"foo.rs","content":"fn main() {\n    println!(\"hi\");"#;
        let (header, body) = format_partial_tool_preview("write_file", raw);
        assert_eq!(header, "foo.rs");
        assert_eq!(body.as_deref(), Some("fn main() {\n    println!(\"hi\");"));
    }

    #[test]
    fn partial_load_tools_array() {
        let raw = r#"{"names":["edit_file","search_files"#;
        let (header, body) = format_partial_tool_preview("load_tools", raw);
        assert_eq!(header, "edit_file, search_files");
        assert!(body.is_none());
    }

    #[test]
    fn handle_paste_normalizes_newlines_without_submitting() {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let (_evt_tx, evt_rx) = mpsc::unbounded_channel();
        let cfg = Config::default();
        let mut app = App::new(
            PathBuf::from("."),
            &cfg,
            "test-session".into(),
            Vec::new(),
            false,
            cmd_tx,
            evt_rx,
        );
        app.setup = None;
        app.handle_paste("line 1\r\nline 2\rline 3\nline 4");
        assert_eq!(app.input, "line 1\nline 2\nline 3\nline 4");
        assert_eq!(app.cursor_pos, app.input.len());
        assert!(cmd_rx.try_recv().is_err(), "paste must not submit any command");
    }

    #[test]
    fn percent_decode_handles_spaces() {
        assert_eq!(
            percent_decode("/home/user/Screenshot%20From%202026.png"),
            "/home/user/Screenshot From 2026.png"
        );
    }

    #[test]
    fn handle_paste_attaches_existing_image_uri_to_pending_images() {
        let dir = std::env::temp_dir().join("fastness_paste_img_test");
        let _ = std::fs::create_dir_all(&dir);
        let img_path = dir.join("test image.png");
        std::fs::write(&img_path, b"\x89PNG\r\n\x1a\nfake").unwrap();

        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let (_evt_tx, evt_rx) = mpsc::unbounded_channel();
        let cfg = Config::default();
        let mut app = App::new(
            PathBuf::from("."),
            &cfg,
            "test-session".into(),
            Vec::new(),
            false,
            cmd_tx,
            evt_rx,
        );
        app.setup = None;
        let uri = format!("file://{}", img_path.to_string_lossy().replace(' ', "%20"));
        app.handle_paste(&uri);

        assert!(app.input.is_empty(), "image URI should attach, not paste as text");
        assert_eq!(app.pending_images.len(), 1);
        assert!(app.pending_images[0].0.contains("test image.png"));
        assert!(app.pending_images[0].1.starts_with("data:image/png;base64,"));
        assert!(cmd_rx.try_recv().is_err());

        let _ = std::fs::remove_file(&img_path);
        let _ = std::fs::remove_dir(&dir);
    }
}
