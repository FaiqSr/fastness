use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "default_tool_type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

fn default_tool_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    #[serde(default)]
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    #[serde(default = "Utc::now")]
    pub timestamp: DateTime<Utc>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            images: Vec::new(),
            timestamp: Utc::now(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            images: Vec::new(),
            timestamp: Utc::now(),
        }
    }

    pub fn assistant(
        content: impl Into<String>,
        reasoning: Option<String>,
        tool_calls: Option<Vec<ToolCall>>,
    ) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            reasoning,
            tool_calls,
            tool_call_id: None,
            name: None,
            images: Vec::new(),
            timestamp: Utc::now(),
        }
    }

    pub fn tool(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            reasoning: None,
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            name: Some(name.into()),
            images: Vec::new(),
            timestamp: Utc::now(),
        }
    }

    /// Convert to OpenAI chat completions message JSON without extra metadata fields.
    pub fn to_api_json(&self) -> Value {
        let mut obj = serde_json::Map::new();
        let role_str = match self.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        obj.insert("role".into(), Value::String(role_str.into()));
        if self.role == Role::User && !self.images.is_empty() {
            let mut parts: Vec<Value> = Vec::with_capacity(self.images.len() + 1);
            parts.push(serde_json::json!({
                "type": "text",
                "text": self.content,
            }));
            for data_url in &self.images {
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": { "url": data_url },
                }));
            }
            obj.insert("content".into(), Value::Array(parts));
        } else {
            obj.insert("content".into(), Value::String(self.content.clone()));
        }
        if let Some(calls) = &self.tool_calls {
            if !calls.is_empty() {
                obj.insert(
                    "tool_calls".into(),
                    serde_json::to_value(calls).unwrap_or(Value::Array(vec![])),
                );
            }
        }
        if let Some(id) = &self.tool_call_id {
            obj.insert("tool_call_id".into(), Value::String(id.clone()));
        }
        if let Some(name) = &self.name {
            obj.insert("name".into(), Value::String(name.clone()));
        }
        Value::Object(obj)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSchema {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

impl ToolSchema {
    pub fn to_openai_json(&self) -> Value {
        serde_json::json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct TokenBreakdown {
    pub system_tokens: usize,
    pub core_tools_tokens: usize,
    pub lazy_index_tokens: usize,
    pub loaded_lazy_tokens: usize,
    pub history_tokens: usize,
    pub actual_prompt_tokens: Option<usize>,
}

impl TokenBreakdown {
    pub fn initial_tokens(&self) -> usize {
        self.system_tokens + self.core_tools_tokens + self.lazy_index_tokens
    }

    pub fn estimated_total(&self) -> usize {
        self.initial_tokens() + self.loaded_lazy_tokens + self.history_tokens
    }

    pub fn display_total(&self) -> usize {
        self.actual_prompt_tokens.unwrap_or_else(|| self.estimated_total())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UsageStats {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub cost_usd: f64,
}

impl UsageStats {
    pub fn add(
        &mut self,
        prompt: u64,
        completion: u64,
        cached: u64,
        in_cost: f64,
        out_cost: f64,
        cached_cost: f64,
    ) {
        let uncached = prompt.saturating_sub(cached);
        self.prompt_tokens += prompt;
        self.completion_tokens += completion;
        self.cached_tokens += cached;
        self.cost_usd += (uncached as f64 / 1_000_000.0) * in_cost
            + (cached as f64 / 1_000_000.0) * cached_cost
            + (completion as f64 / 1_000_000.0) * out_cost;
    }
}

#[derive(Debug, Clone)]
pub enum ApprovalDecision {
    AllowOnce,
    AllowSession,
    Deny,
}

#[derive(Debug, Clone)]
pub struct ApprovalRequest {
    pub id: String,
    pub tool_name: String,
    pub summary: String,
    pub diff_preview: Option<String>,
    pub danger_reason: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AskUserRequest {
    pub id: String,
    pub question: String,
    pub options: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ToolCard {
    pub id: String,
    pub name: String,
    pub args_preview: String,
    pub status: ToolCardStatus,
    pub output_preview: String,
    pub full_output: String,
    pub spilled_path: Option<String>,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolCardStatus {
    Running,
    Done,
    Error,
    Denied,
}

#[derive(Debug, Clone)]
pub struct McpServerStatus {
    pub name: String,
    pub transport: String,
    pub tool_count: usize,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ToolListItem {
    pub name: String,
    pub hint: String,
    pub group: String, // "core", "lazy", "browser", "mcp:<name>"
    pub active: bool,
}

#[derive(Debug, Clone)]
pub struct SkillSummary {
    pub name: String,
    pub loaded: bool,
}

#[derive(Debug, Clone)]
pub struct BgProcessSnapshot {
    pub id: String,
    pub command: String,
    pub status_label: String,
    pub running: bool,
    pub line_count: usize,
    pub started_at: String,
}

#[derive(Debug, Clone)]
pub struct DiffFileEntry {
    pub path: String,
    pub added: usize,
    pub removed: usize,
    pub diff_text: String,
}

#[derive(Debug, Clone)]
pub struct ProviderSummary {
    pub name: String,
    pub base_url: String,
    pub has_key: bool,
    #[allow(dead_code)]
    pub default_model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TodoItem {
    pub title: String,
    pub status: String, // "pending" | "in_progress" | "done"
}

#[derive(Debug, Clone)]
pub enum AgentEvent {
    TurnStarted,
    StreamDelta(String),
    ReasoningDelta(String),
    ToolCallGenerating {
        name: String,
        args_len: usize,
        args_preview: String,
    },
    AssistantMessageComplete {
        content: String,
        reasoning: Option<String>,
        prompt_tokens: Option<u64>,
        completion_tokens: Option<u64>,
        cached_tokens: Option<u64>,
        elapsed_ms: u64,
    },
    ToolStarted {
        id: String,
        name: String,
        args_preview: String,
    },
    ToolFinished {
        id: String,
        status: ToolCardStatus,
        output_preview: String,
        full_output: String,
        spilled_path: Option<String>,
        elapsed_ms: u64,
    },
    ApprovalNeeded(ApprovalRequest),
    AskUserNeeded(AskUserRequest),
    ContextUpdated {
        breakdown: TokenBreakdown,
        usage: UsageStats,
        active_tools: Vec<ToolListItem>,
        skills: Vec<SkillSummary>,
    },
    McpStatusUpdated(Vec<McpServerStatus>),
    TodosUpdated(Vec<TodoItem>),
    ArtifactReady {
        path: String,
        title: String,
    },
    DiffViewerReady {
        repo_path: String,
        files: Vec<DiffFileEntry>,
    },
    SystemNotice(String),
    Error(String),
    TurnFinished,
    AutoModeChanged(bool),
    PlanModeChanged(bool),
    ModeChanged {
        name: String,
        color: Option<String>,
    },
    ModelChanged {
        model: String,
        profile: Option<String>,
        base_url: String,
    },
    ProvidersLoaded {
        active: Option<String>,
        providers: Vec<ProviderSummary>,
        current_base_url: String,
        current_model: String,
    },
    ModelsFetched {
        provider: String,
        base_url: String,
        models: Vec<String>,
        error: Option<String>,
    },
    SessionLoaded {
        session_id: String,
        cwd: Option<String>,
        messages: Vec<Message>,
    },
    SessionCleared {
        session_id: String,
    },
    SessionTitleUpdated(String),
    GitStatusUpdated {
        branch: Option<String>,
        dirty_count: usize,
    },
    BgProcessesUpdated(Vec<BgProcessSnapshot>),
    BgProcessLogs {
        id: String,
        command: String,
        status_label: String,
        logs: String,
    },
    ShellEscapeOutput {
        command: String,
        output: String,
        success: bool,
    },
}

#[derive(Debug, Clone)]
pub enum UiCommand {
    SendPrompt(String),
    SendPromptWithImages {
        text: String,
        images: Vec<String>,
    },
    /// Inject a user message right after the current tool/step finishes (soft interrupt / steer).
    SteerPrompt(String),
    RunShellEscape(String),
    SlashCommand(String),
    ApprovalResponse {
        id: String,
        decision: ApprovalDecision,
    },
    AskUserResponse {
        id: String,
        answer: String,
    },
    CancelTurn,
    TogglePlanMode,
    LoadSession(String),
    RenameSession {
        id: String,
        title: String,
    },
    DeleteSession(String),
    ListArtifacts,
    ListBgProcesses,
    GetBgLogs(String),
    KillBgProcess(String),
    ClearBgProcesses,
    AddMcpServer {
        name: String,
        command: Option<String>,
        args: Vec<String>,
        url: Option<String>,
    },
    RemoveMcpServer(String),
    DisconnectMcpServer(String),
    ConnectMcpServer(String),
    ReloadMcpServers,
    #[allow(dead_code)]
    ListProviders,
    SelectProvider(String),
    FetchModels {
        provider: String,
        base_url: String,
        api_key: String,
    },
    AddProvider {
        name: String,
        base_url: String,
        api_key: String,
        api_key_env: Option<String>,
    },
    SelectModel {
        provider: Option<String>,
        model: String,
    },
    UpdateConfig {
        base_url: String,
        api_key: String,
        model: String,
    },
    UpdateModelSettings {
        base_url: String,
        api_key: String,
        model: String,
        temperature: Option<f32>,
        top_p: Option<f32>,
        max_tokens: Option<u32>,
        reasoning_effort: Option<String>,
        max_context_tokens: usize,
        compact_threshold_ratio: f32,
        max_steps_per_turn: usize,
        lazy_unload_turns: usize,
        auto_copy_on_select: bool,
        spill_threshold_chars: usize,
        searxng_url: Option<String>,
        chrome_path: Option<String>,
        input_cost_per_1m: f64,
        output_cost_per_1m: f64,
        cached_cost_per_1m: f64,
    },
}
