pub mod browser;
pub mod core;
pub mod fs_extra;
pub mod web;

use crate::mcp::McpToolMeta;
use crate::skills::SkillEntry;
use crate::types::{ToolListItem, ToolSchema};
use serde_json::{json, Value};
use similar::{ChangeTag, TextDiff};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct ToolEntry {
    pub schema: ToolSchema,
    pub hint: String,
    pub group: String, // "core", "lazy", "browser", "mcp:<server>"
    pub is_core: bool,
    pub loaded: bool,
    pub last_used_turn: Option<usize>,
    pub mcp_ref: Option<(String, String)>, // (server, remote_name)
}

pub struct ToolRegistry {
    pub entries: BTreeMap<String, ToolEntry>,
}

impl ToolRegistry {
    pub fn new(mcp_tools: &[McpToolMeta]) -> Self {
        let mut entries = BTreeMap::new();

        // === CORE TOOLS (always loaded, ultra-compact schemas) ===
        let core_list = vec![
            (
                ToolSchema {
                    name: "shell".into(),
                    description: "Run shell command in workspace.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "command": { "type": "string" },
                            "timeout_sec": { "type": "integer" }
                        },
                        "required": ["command"]
                    }),
                },
                "run command",
            ),
            (
                ToolSchema {
                    name: "read_file".into(),
                    description: "Read file text (optional 1-based line range).".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "start_line": { "type": "integer" },
                            "end_line": { "type": "integer" }
                        },
                        "required": ["path"]
                    }),
                },
                "read file",
            ),
            (
                ToolSchema {
                    name: "write_file".into(),
                    description: "Create or overwrite file.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "content": { "type": "string" }
                        },
                        "required": ["path", "content"]
                    }),
                },
                "write file",
            ),
            (
                ToolSchema {
                    name: "load_tools".into(),
                    description: "Load lazy tools or skills by name.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "names": {
                                "type": "array",
                                "items": { "type": "string" }
                            }
                        },
                        "required": ["names"]
                    }),
                },
                "load lazy",
            ),
        ];

        for (schema, hint) in core_list {
            entries.insert(
                schema.name.clone(),
                ToolEntry {
                    schema,
                    hint: hint.into(),
                    group: "core".into(),
                    is_core: true,
                    loaded: true,
                    last_used_turn: None,
                    mcp_ref: None,
                },
            );
        }

        // === LAZY BUILT-IN TOOLS (indexed only until load_tools is called) ===
        let lazy_list = vec![
            (
                ToolSchema {
                    name: "edit_file".into(),
                    description: "Replace exact unique target text in a file.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "target": { "type": "string" },
                            "replacement": { "type": "string" }
                        },
                        "required": ["path", "target", "replacement"]
                    }),
                },
                "patch",
                "lazy",
            ),
            (
                ToolSchema {
                    name: "search_files".into(),
                    description: "Search files (.gitignore-aware) by regex text or filename substring.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "query": { "type": "string" },
                            "path": { "type": "string" },
                            "files_only": { "type": "boolean" }
                        },
                        "required": ["query"]
                    }),
                },
                "grep/glob",
                "lazy",
            ),
            (
                ToolSchema {
                    name: "web_search".into(),
                    description: "Search the web (DuckDuckGo / SearXNG). Returns ranked titles, URLs, snippets.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "query": { "type": "string" },
                            "max_results": { "type": "integer" }
                        },
                        "required": ["query"]
                    }),
                },
                "search",
                "lazy",
            ),
            (
                ToolSchema {
                    name: "web_fetch".into(),
                    description: "Fetch a URL and extract clean readable text.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "url": { "type": "string" }
                        },
                        "required": ["url"]
                    }),
                },
                "fetch url",
                "lazy",
            ),
            (
                ToolSchema {
                    name: "browser_open".into(),
                    description: "Open URL in headless Chromium/Brave (CDP). Returns title, text, and interactive elements.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "url": { "type": "string" }
                        },
                        "required": ["url"]
                    }),
                },
                "open url",
                "browser",
            ),
            (
                ToolSchema {
                    name: "browser_click".into(),
                    description: "Click a CSS selector in the active headless browser page.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "selector": { "type": "string" }
                        },
                        "required": ["selector"]
                    }),
                },
                "click sel",
                "browser",
            ),
            (
                ToolSchema {
                    name: "browser_type".into(),
                    description: "Type text into a CSS selector in the active headless browser page.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "selector": { "type": "string" },
                            "text": { "type": "string" }
                        },
                        "required": ["selector", "text"]
                    }),
                },
                "type sel",
                "browser",
            ),
            (
                ToolSchema {
                    name: "browser_eval".into(),
                    description: "Evaluate JavaScript expression in the active headless browser page.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "js": { "type": "string" }
                        },
                        "required": ["js"]
                    }),
                },
                "eval js",
                "browser",
            ),
            (
                ToolSchema {
                    name: "shell_bg".into(),
                    description: "Start a long-running command in the background (dev server, watcher). Returns process id.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "command": { "type": "string" }
                        },
                        "required": ["command"]
                    }),
                },
                "bg proc",
                "lazy",
            ),
            (
                ToolSchema {
                    name: "bg_logs".into(),
                    description: "Read recent stdout/stderr log lines from a background process id.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "id": { "type": "string" },
                            "lines": { "type": "integer" }
                        },
                        "required": ["id"]
                    }),
                },
                "bg logs",
                "lazy",
            ),
            (
                ToolSchema {
                    name: "bg_kill".into(),
                    description: "Stop/kill a running background process by id.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "id": { "type": "string" }
                        },
                        "required": ["id"]
                    }),
                },
                "bg kill",
                "lazy",
            ),
            (
                ToolSchema {
                    name: "ask_user".into(),
                    description: "Ask the user an interactive multiple-choice question in the terminal UI.".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "question": { "type": "string" },
                            "options": {
                                "type": "array",
                                "items": { "type": "string" }
                            }
                        },
                        "required": ["question", "options"]
                    }),
                },
                "ask user",
                "lazy",
            ),
        ];

        for (schema, hint, group) in lazy_list {
            entries.insert(
                schema.name.clone(),
                ToolEntry {
                    schema,
                    hint: hint.into(),
                    group: group.into(),
                    is_core: false,
                    loaded: false,
                    last_used_turn: None,
                    mcp_ref: None,
                },
            );
        }

        // === LAZY MCP TOOLS ===
        for m in mcp_tools {
            entries.insert(
                m.full_name.clone(),
                ToolEntry {
                    schema: m.schema.clone(),
                    hint: if m.hint.is_empty() {
                        m.remote_name.clone()
                    } else {
                        m.hint.clone()
                    },
                    group: format!("mcp:{}", m.server_name),
                    is_core: false,
                    loaded: false,
                    last_used_turn: None,
                    mcp_ref: Some((m.server_name.clone(), m.remote_name.clone())),
                },
            );
        }

        Self { entries }
    }

    pub fn core_schemas(&self) -> Vec<ToolSchema> {
        self.entries
            .values()
            .filter(|e| e.is_core)
            .map(|e| e.schema.clone())
            .collect()
    }

    pub fn loaded_lazy_schemas(&self) -> Vec<ToolSchema> {
        self.entries
            .values()
            .filter(|e| !e.is_core && e.loaded)
            .map(|e| e.schema.clone())
            .collect()
    }

    /// Stable prefix ordering for provider prompt caching: core tools first, then loaded lazy tools.
    pub fn active_schemas(&self) -> Vec<ToolSchema> {
        let mut out = self.core_schemas();
        out.extend(self.loaded_lazy_schemas());
        out
    }

    /// Compact 1-line index of unloaded lazy/MCP tools and skills.
    pub fn lazy_index_line(&self, skills: &[SkillEntry]) -> String {
        let lazy_tools: Vec<String> = self
            .entries
            .values()
            .filter(|e| !e.is_core && !e.loaded)
            .map(|e| format!("{}({})", e.schema.name, e.hint))
            .collect();
        let mut parts = Vec::new();
        if !lazy_tools.is_empty() {
            parts.push(format!("Lazy: {}", lazy_tools.join(", ")));
        }
        let unloaded_skills: Vec<&SkillEntry> = skills.iter().filter(|s| !s.loaded).collect();
        if !unloaded_skills.is_empty() {
            const MAX_INDEX_SKILLS: usize = 12;
            let shown: Vec<String> = unloaded_skills
                .iter()
                .take(MAX_INDEX_SKILLS)
                .map(|s| s.name.clone())
                .collect();
            let extra = unloaded_skills.len().saturating_sub(MAX_INDEX_SKILLS);
            if extra > 0 {
                parts.push(format!("Skills: {} (+{} more)", shown.join(", "), extra));
            } else {
                parts.push(format!("Skills: {}", shown.join(", ")));
            }
        }
        parts.join(" | ")
    }

    pub fn load(&mut self, names: &[String], current_turn: usize) -> (Vec<String>, Vec<String>) {
        let mut loaded = Vec::new();
        let mut missing = Vec::new();
        for name in names {
            if let Some(entry) = self.entries.get_mut(name) {
                entry.loaded = true;
                entry.last_used_turn = Some(current_turn);
                loaded.push(name.clone());
            } else {
                missing.push(name.clone());
            }
        }
        (loaded, missing)
    }

    pub fn unload(&mut self, names: &[String]) -> Vec<String> {
        let mut unloaded = Vec::new();
        for name in names {
            if let Some(entry) = self.entries.get_mut(name) {
                if !entry.is_core && entry.loaded {
                    entry.loaded = false;
                    unloaded.push(name.clone());
                }
            }
        }
        unloaded
    }

    pub fn unload_all_lazy(&mut self) -> usize {
        let mut count = 0;
        for entry in self.entries.values_mut() {
            if !entry.is_core && entry.loaded {
                entry.loaded = false;
                count += 1;
            }
        }
        count
    }

    pub fn mark_used(&mut self, name: &str, turn: usize) {
        if let Some(entry) = self.entries.get_mut(name) {
            if !entry.is_core {
                entry.last_used_turn = Some(turn);
            }
        }
    }

    /// Auto-unload lazy tools unused for >= `ttl_turns`.
    pub fn prune_unused(&mut self, current_turn: usize, ttl_turns: usize) -> Vec<String> {
        if ttl_turns == 0 {
            return vec![];
        }
        let mut pruned = Vec::new();
        for (name, entry) in self.entries.iter_mut() {
            if !entry.is_core && entry.loaded {
                if let Some(last) = entry.last_used_turn {
                    if current_turn.saturating_sub(last) >= ttl_turns {
                        entry.loaded = false;
                        pruned.push(name.clone());
                    }
                }
            }
        }
        pruned
    }

    pub fn list_items(&self) -> Vec<ToolListItem> {
        let mut items: Vec<ToolListItem> = self
            .entries
            .values()
            .map(|e| ToolListItem {
                name: e.schema.name.clone(),
                hint: e.hint.clone(),
                group: e.group.clone(),
                active: e.loaded,
            })
            .collect();
        items.sort_by(|a, b| {
            let rank = |g: &str| match g {
                "core" => 0,
                "lazy" => 1,
                "browser" => 2,
                _ => 3,
            };
            rank(&a.group).cmp(&rank(&b.group)).then(a.name.cmp(&b.name))
        });
        items
    }

    pub fn requires_approval(name: &str) -> bool {
        matches!(name, "shell" | "shell_bg" | "write_file" | "edit_file")
    }

    pub fn build_diff_preview(name: &str, args: &Value, cwd: &Path) -> Option<String> {
        match name {
            "write_file" => {
                let p = args.get("path")?.as_str()?;
                let new_content = args.get("content")?.as_str()?;
                let full_path = resolve_path(cwd, p);
                let old_content = std::fs::read_to_string(&full_path).unwrap_or_default();
                Some(format_unified_diff(&old_content, new_content, 40))
            }
            "edit_file" => {
                let p = args.get("path")?.as_str()?;
                let target = args.get("target")?.as_str()?;
                let replacement = args.get("replacement")?.as_str()?;
                let full_path = resolve_path(cwd, p);
                let old_content = std::fs::read_to_string(&full_path).ok()?;
                if !old_content.contains(target) {
                    return Some(format!("(target not found in {p})"));
                }
                let new_content = old_content.replacen(target, replacement, 1);
                Some(format_unified_diff(&old_content, &new_content, 40))
            }
            _ => None,
        }
    }
}

pub fn resolve_path(cwd: &Path, raw: &str) -> std::path::PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        cwd.join(p)
    }
}

fn format_unified_diff(old: &str, new: &str, max_lines: usize) -> String {
    let diff = TextDiff::from_lines(old, new);
    let mut lines = Vec::new();
    for change in diff.iter_all_changes() {
        let sign = match change.tag() {
            ChangeTag::Delete => "-",
            ChangeTag::Insert => "+",
            ChangeTag::Equal => " ",
        };
        let s = change.to_string();
        let trimmed = s.trim_end_matches('\n');
        // Show changes and brief context
        if change.tag() != ChangeTag::Equal || lines.len() < 3 {
            lines.push(format!("{sign}{trimmed}"));
        }
        if lines.len() >= max_lines {
            lines.push("... (diff truncated)".into());
            break;
        }
    }
    if lines.is_empty() {
        "(no changes)".into()
    } else {
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{compute_token_breakdown};

    #[test]
    fn initial_context_is_ultra_minimal() {
        let reg = ToolRegistry::new(&[]);
        let idx = reg.lazy_index_line(&[]);
        let bd = compute_token_breakdown(
            &reg.core_schemas(),
            &reg.loaded_lazy_schemas(),
            &idx,
            None,
            &[],
            None,
        );
        // Must stay comfortably under 700 tokens!
        assert!(
            bd.initial_tokens() < 700,
            "initial tokens too high: {}",
            bd.initial_tokens()
        );
    }

    #[test]
    fn lazy_load_and_auto_unload() {
        let mut reg = ToolRegistry::new(&[]);
        assert_eq!(reg.active_schemas().len(), 4);
        let (loaded, missing) = reg.load(&["web_search".into(), "nope".into()], 1);
        assert_eq!(loaded, vec!["web_search"]);
        assert_eq!(missing, vec!["nope"]);
        assert_eq!(reg.active_schemas().len(), 5);

        // Not pruned after 2 turns with ttl 4
        assert!(reg.prune_unused(3, 4).is_empty());
        // Pruned after 4 turns
        let pruned = reg.prune_unused(5, 4);
        assert_eq!(pruned, vec!["web_search"]);
        assert_eq!(reg.active_schemas().len(), 4);
    }
}
