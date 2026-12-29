pub mod markdown;
pub mod theme;

use crate::config::Config;
use crate::session::{SessionInfo, SessionStore};
use crate::tools::fs_extra::list_workspace_files;
use crate::types::{
    AgentEvent, ApprovalDecision, ApprovalRequest, McpServerStatus, Message, Role, SkillSummary,
    TokenBreakdown, ToolCard, ToolCardStatus, ToolListItem, UiCommand, UsageStats,
};
use crate::ui::markdown::render_markdown;
use crate::ui::theme::Theme;
use anyhow::Result;
use crossterm::event::{
    DisableMouseCapture, EnableMouseCapture, Event, EventStream, KeyCode, KeyEvent, KeyModifiers,
    KeyboardEnhancementFlags, MouseEventKind, PopKeyboardEnhancementFlags,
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
use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;
use std::time::Duration;
use tokio::sync::mpsc;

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
    ("/undo", "Revert last write_file / edit_file", false),
    ("/compact", "Summarize history & unload lazy tools", false),
    ("/auto", "Toggle ASK / AUTO mode", false),
    ("/model", "Switch model name", true),
    ("/profile", "Switch named config profile", true),
    ("/mcp", "Show MCP server statuses", false),
    ("/sessions", "Pick a previous session to resume", false),
    ("/inspector", "Toggle right Inspector panel", false),
    ("/think", "Expand / collapse reasoning blocks", false),
    ("/clear", "Start a fresh session", false),
    ("/quit", "Exit fastness", false),
];

struct SetupState {
    base_url: String,
    api_key: String,
    model: String,
    field: usize, // 0=base_url, 1=api_key, 2=model
}

pub struct App {
    pub cwd: PathBuf,
    pub model: String,
    pub profile: Option<String>,
    pub base_url: String,
    pub max_context_tokens: usize,
    pub session_id: String,
    pub auto_mode: bool,
    pub show_inspector: bool,
    pub expand_thinking: bool,
    pub busy: bool,
    pub spinner_tick: usize,
    cursor_tick: usize,

    items: Vec<ChatItem>,
    cached_lines: Vec<Option<Vec<Line<'static>>>>,
    cached_expand_thinking: bool,
    cached_width: usize,
    stream_buf: String,
    reasoning_buf: String,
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
    setup: Option<SetupState>,
    sessions_picker: Option<(Vec<SessionInfo>, usize)>,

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
            auto_mode,
            show_inspector: true,
            expand_thinking: false,
            busy: false,
            spinner_tick: 0,
            cursor_tick: 0,
            items,
            cached_lines: Vec::new(),
            cached_expand_thinking: false,
            cached_width: 0,
            stream_buf: String::new(),
            reasoning_buf: String::new(),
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
            setup,
            sessions_picker: None,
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
                                self.auto_scroll = false;
                                self.scroll_offset = self.scroll_offset.saturating_sub(3);
                                needs_redraw = true;
                            }
                            MouseEventKind::ScrollDown => {
                                self.scroll_offset =
                                    self.scroll_offset.saturating_add(3).min(self.max_scroll);
                                if self.scroll_offset >= self.max_scroll {
                                    self.auto_scroll = true;
                                }
                                needs_redraw = true;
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
                self.auto_scroll = true;
            }
            AgentEvent::StreamDelta(d) => {
                self.stream_buf.push_str(&d);
            }
            AgentEvent::ReasoningDelta(d) => {
                self.reasoning_buf.push_str(&d);
            }
            AgentEvent::AssistantMessageComplete { content, reasoning } => {
                self.stream_buf.clear();
                self.reasoning_buf.clear();
                if !content.is_empty() || reasoning.is_some() {
                    self.items.push(ChatItem::Assistant { content, reasoning });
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
                    spilled_path: None,
                    elapsed_ms: 0,
                }));
            }
            AgentEvent::ToolFinished {
                id,
                status,
                output_preview,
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
                if let Some(next) = self.queued_prompts.pop_front() {
                    self.items.push(ChatItem::User(next.clone()));
                    self.auto_scroll = true;
                    let _ = self.cmd_tx.send(UiCommand::SendPrompt(next));
                }
            }
            AgentEvent::AutoModeChanged(v) => {
                self.auto_mode = v;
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
            AgentEvent::SessionLoaded {
                session_id,
                messages,
            } => {
                self.session_id = session_id;
                self.items.clear();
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
                self.items
                    .push(ChatItem::Notice(format!("Resumed session {}", self.session_id)));
            }
            AgentEvent::SessionCleared { session_id } => {
                self.session_id = session_id;
                self.items.clear();
                self.items
                    .push(ChatItem::Notice(format!("Started fresh session {}", self.session_id)));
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

        // Toggle thinking blocks
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('t') {
            self.expand_thinking = !self.expand_thinking;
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

        // 2. Approval modal takes priority
        if self.approval.is_some() {
            self.handle_approval_key(key);
            return;
        }

        // 3. Sessions picker overlay
        if self.sessions_picker.is_some() {
            self.handle_sessions_key(key);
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

        // 5. Live / slash command popup navigation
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
                    if let Some(&(cmd, _, takes_arg)) = slash_matches.get(self.slash_idx) {
                        self.input = if takes_arg {
                            format!("{cmd} ")
                        } else {
                            cmd.to_string()
                        };
                        self.cursor_pos = self.input.len();
                        self.slash_idx = 0;
                    }
                    return;
                }
                KeyCode::Enter if !key.modifiers.contains(KeyModifiers::ALT) => {
                    if let Some(&(cmd, _, takes_arg)) = slash_matches.get(self.slash_idx) {
                        if takes_arg {
                            self.input = format!("{cmd} ");
                            self.cursor_pos = self.input.len();
                            self.slash_idx = 0;
                        } else {
                            self.input = cmd.to_string();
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
        if trimmed == "/sessions" {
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
        let approval_height = self
            .approval
            .as_ref()
            .map(|req| {
                let mut h = 5u16; // borders + tool + target + options
                if req.danger_reason.is_some() {
                    h += 2;
                }
                if let Some(diff) = &req.diff_preview {
                    let dl = diff.lines().count().min(10) as u16;
                    h += dl + 2;
                }
                h.min(area.height.saturating_sub(10).max(5))
            })
            .unwrap_or(0);

        let outer = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Min(6),
                Constraint::Length(approval_height),
                Constraint::Length(4),
                Constraint::Length(1),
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

        // Inline approval dock directly above the input box (not a centered modal)
        if let Some(req) = &self.approval {
            self.render_approval_panel(f, outer[2], req.clone());
        }

        self.render_input(f, outer[3]);
        self.render_footer(f, outer[4]);

        // Autocomplete / live slash popup
        if !self.completions.is_empty() {
            self.render_completions(f, outer[3]);
        } else if !self.filtered_slash_commands().is_empty() {
            self.render_slash_menu(f, outer[3]);
        }

        // Other modals
        if self.setup.is_some() {
            self.render_setup_modal(f, area);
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

        let line = Line::from(vec![
            Span::styled(" fastness", Style::default().fg(Theme::ACCENT).add_modifier(Modifier::BOLD)),
            busy_span,
            Span::styled(format!("│ {model_label} │ "), Theme::muted()),
            mode_badge,
            Span::styled(
                format!(
                    " │ init: ~{init_tok} tok │ ctx: {}/{}k{cost_str} │ #{}",
                    format_k(total_tok),
                    self.max_context_tokens / 1000,
                    self.session_id
                ),
                Theme::muted(),
            ),
        ]);

        let bar = Paragraph::new(line).style(Style::default().bg(Theme::BG_BAR));
        f.render_widget(bar, area);
    }

    fn render_chat(&mut self, f: &mut Frame, area: Rect) {
        let inner_width = area.width.saturating_sub(2).max(1) as usize;
        let inner_height = area.height.saturating_sub(2) as usize;

        if self.cached_expand_thinking != self.expand_thinking || self.cached_width != inner_width {
            self.cached_lines.clear();
            self.cached_expand_thinking = self.expand_thinking;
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
                        let (icon, color) = match card.status {
                            ToolCardStatus::Running => ("◌", Theme::WARN),
                            ToolCardStatus::Done => ("✓", Theme::OK),
                            ToolCardStatus::Error => ("✗", Theme::DANGER),
                            ToolCardStatus::Denied => ("⊘", Theme::WARN),
                        };
                        let elapsed = if card.elapsed_ms > 0 {
                            format!(" {}ms", card.elapsed_ms)
                        } else {
                            String::new()
                        };
                        item_lines.push(Line::from(vec![
                            Span::styled(
                                format!("  {icon} "),
                                Style::default().fg(color).add_modifier(Modifier::BOLD),
                            ),
                            Span::styled(
                                card.name.clone(),
                                Style::default()
                                    .fg(color)
                                    .bg(Theme::BG_CARD)
                                    .add_modifier(Modifier::BOLD),
                            ),
                            Span::styled(
                                format!(" {}{elapsed}", card.args_preview),
                                Style::default().fg(Theme::TEXT_MUTED).bg(Theme::BG_CARD),
                            ),
                        ]));
                        if !card.output_preview.is_empty() {
                            item_lines.push(Line::from(Span::styled(
                                format!("    {}", card.output_preview),
                                Theme::muted(),
                            )));
                        }
                        if let Some(sp) = &card.spilled_path {
                            item_lines.push(Line::from(Span::styled(
                                format!("    ↳ full output spilled: {sp}"),
                                Style::default().fg(Theme::WARN),
                            )));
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
                        for ol in output.lines().take(20) {
                            item_lines.push(Line::from(Span::styled(
                                format!("  {ol}"),
                                Theme::muted(),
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
                let wrapped: Vec<Line<'static>> = item_lines
                    .into_iter()
                    .flat_map(|l| wrap_line_styled(l, inner_width))
                    .collect();
                self.cached_lines[i] = Some(wrapped);
            }
        }

        // Live streaming block (pre-wrapped only for the active message)
        let mut live_lines: Vec<Line<'static>> = Vec::new();
        if !self.reasoning_buf.is_empty() && self.stream_buf.is_empty() {
            let l = Line::from(Span::styled(
                format!("  ◌ thinking ({} chars)...", self.reasoning_buf.chars().count()),
                Style::default()
                    .fg(Theme::REASONING)
                    .add_modifier(Modifier::ITALIC),
            ));
            live_lines.extend(wrap_line_styled(l, inner_width));
        }
        if !self.stream_buf.is_empty() {
            for l in render_markdown(&self.stream_buf, "  ") {
                live_lines.extend(wrap_line_styled(l, inner_width));
            }
        }

        // O(num_items) total height calculation — ZERO cloning of off-screen history!
        let mut visual_lines = welcome_lines.len();
        for cached in &self.cached_lines {
            if let Some(ls) = cached {
                visual_lines += ls.len();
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
            && self.setup.is_none()
            && self.sessions_picker.is_none()
            && (self.cursor_tick / 6) % 2 == 0;
        let pos = self.cursor_pos.min(self.input.len());
        let before = &self.input[..pos];
        let after = &self.input[pos..];
        let cursor_glyph = if show_cursor { "|" } else { " " };
        let combined = format!("{before}{cursor_glyph}{after}");
        let mut content: Vec<Line<'static>> = Vec::new();
        let mut char_cursor = 0usize;
        let marker_byte = pos;
        for raw_line in combined.split('\n') {
            let line_start = char_cursor;
            let line_end = line_start + raw_line.len();
            if marker_byte >= line_start && marker_byte <= line_end {
                let rel = marker_byte - line_start;
                let left = raw_line[..rel].to_string();
                let glyph_end = rel + cursor_glyph.len();
                let right = if glyph_end <= raw_line.len() {
                    raw_line[glyph_end..].to_string()
                } else {
                    String::new()
                };
                let mut spans = Vec::new();
                if !left.is_empty() {
                    spans.push(Span::styled(left, Theme::text()));
                }
                spans.push(Span::styled(cursor_glyph.to_string(), Theme::accent_bold()));
                if !right.is_empty() {
                    spans.push(Span::styled(right, Theme::text()));
                }
                content.push(Line::from(spans));
            } else {
                content.push(Line::from(Span::styled(raw_line.to_string(), Theme::text())));
            }
            char_cursor = line_end + 1;
        }
        let p = Paragraph::new(content)
            .style(Theme::text())
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(border_style)
                    .title(title),
            )
            .wrap(Wrap { trim: false });
        f.render_widget(p, area);
    }

    fn render_footer(&self, f: &mut Frame, area: Rect) {
        let line = Line::from(vec![
            Span::styled(" Enter", Theme::accent_bold()),
            Span::styled(" send · ", Theme::muted()),
            Span::styled("Shift+Enter", Theme::accent_bold()),
            Span::styled(" newline · ", Theme::muted()),
            Span::styled("Tab", Theme::accent_bold()),
            Span::styled(" @complete/inspector · ", Theme::muted()),
            Span::styled("Ctrl+T", Theme::accent_bold()),
            Span::styled(" thinking · ", Theme::muted()),
            Span::styled("Ctrl+F", Theme::accent_bold()),
            Span::styled(" force · ", Theme::muted()),
            Span::styled("PgUp/Dn", Theme::accent_bold()),
            Span::styled(" scroll · ", Theme::muted()),
            Span::styled("Ctrl+C", Theme::accent_bold()),
            Span::styled(" quit", Theme::muted()),
        ]);
        f.render_widget(Paragraph::new(line).style(Style::default().bg(Theme::BG_BAR)), area);
    }

    fn filtered_slash_commands(&self) -> Vec<(&'static str, &'static str, bool)> {
        if self.slash_dismissed || !self.input.starts_with('/') || self.input.contains(' ') {
            return vec![];
        }
        let q = self.input.to_lowercase();
        SLASH_COMMANDS
            .iter()
            .copied()
            .filter(|(cmd, _, _)| cmd.starts_with(&q))
            .collect()
    }

    fn render_slash_menu(&self, f: &mut Frame, input_area: Rect) {
        let matches = self.filtered_slash_commands();
        let h = (matches.len() as u16 + 2).min(12);
        let max_w = input_area.width.saturating_sub(4).min(62);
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
                let label = format!(" {:<18} ", format!("{cmd}{suffix}"));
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
                    ListItem::new(Line::from(vec![
                        Span::styled(label, Theme::accent_bold()),
                        Span::styled((*desc).to_string(), Theme::muted()),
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

    fn render_sessions_modal(&self, f: &mut Frame, area: Rect) {
        let Some((list, idx)) = &self.sessions_picker else {
            return;
        };
        let rect = centered_rect(area, 72.min(area.width.saturating_sub(4)), 14);
        f.render_widget(Clear, rect);
        let items: Vec<ListItem> = list
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let st = if i == *idx {
                    Style::default().fg(Color::Black).bg(Theme::ACCENT)
                } else {
                    Theme::text()
                };
                ListItem::new(Span::styled(
                    format!(
                        " {}  ({:>2} msgs)  {}",
                        s.id, s.message_count, s.preview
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
                    .title(" Sessions (Enter to resume · Esc to close) "),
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
            let cw = if ch.is_ascii() { 1 } else { 2 };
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

    let mut rows: Vec<Line<'static>> = Vec::new();
    let mut cur_spans: Vec<Span<'static>> = Vec::new();
    let mut cur_w = 0usize;

    for (text, style, tw, is_ws) in tokens {
        if cur_w + tw <= max_width {
            cur_spans.push(Span::styled(text, style));
            cur_w += tw;
            continue;
        }
        if is_ws {
            // Drop wrapping whitespace cleanly at the line break.
            if !cur_spans.is_empty() {
                rows.push(Line::from(std::mem::take(&mut cur_spans)));
                cur_w = 0;
            }
            continue;
        }
        if cur_w > 0 {
            rows.push(Line::from(std::mem::take(&mut cur_spans)));
            cur_w = 0;
        }
        if tw <= max_width {
            cur_spans.push(Span::styled(text, style));
            cur_w = tw;
        } else {
            // Single token wider than the viewport: hard-break by character.
            let mut chunk = String::new();
            let mut cw_sum = 0usize;
            for ch in text.chars() {
                let cw = if ch.is_ascii() { 1 } else { 2 };
                if cw_sum + cw > max_width && cw_sum > 0 {
                    cur_spans.push(Span::styled(std::mem::take(&mut chunk), style));
                    rows.push(Line::from(std::mem::take(&mut cur_spans)));
                    cw_sum = 0;
                }
                chunk.push(ch);
                cw_sum += cw;
            }
            if !chunk.is_empty() {
                cur_spans.push(Span::styled(chunk, style));
                cur_w = cw_sum;
            }
        }
    }

    if !cur_spans.is_empty() || rows.is_empty() {
        rows.push(Line::from(cur_spans));
    }
    rows
}
