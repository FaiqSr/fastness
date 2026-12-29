use crate::config::Config;
use crate::types::{Message, TokenBreakdown, ToolSchema};
use std::path::Path;

/// Ultra-compact static system prompt (kept byte-for-byte stable for prefix caching).
pub const STATIC_SYSTEM_PROMPT: &str = "\
You are fastness, a concise terminal agentic AI.
Use tools to verify facts and act. Call load_tools([names]) before using any lazy tool or skill.
Keep answers direct and grounded in tool output. Never fabricate files or results.";

/// Fast zero-dependency token estimate (~4 chars/token + minor JSON overhead).
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    (text.chars().count() + 3) / 4
}

/// Detect project instruction file (`FASTNESS.md` or `AGENTS.md`) as a 1-line lazy pointer.
pub fn detect_project_rules_pointer(cwd: &Path) -> Option<String> {
    for name in ["FASTNESS.md", "AGENTS.md"] {
        let p = cwd.join(name);
        if p.is_file() {
            return Some(format!("Rules: {name} (read_file on demand)"));
        }
    }
    None
}

/// Build the full system prompt: stable static prefix first (cache-friendly),
/// then the terse dynamic 1-line lazy index.
pub fn build_system_prompt(lazy_index_line: &str, rules_pointer: Option<&str>) -> String {
    let mut parts = Vec::with_capacity(3);
    parts.push(STATIC_SYSTEM_PROMPT.to_string());
    if let Some(rp) = rules_pointer {
        parts.push(rp.to_string());
    }
    if !lazy_index_line.is_empty() {
        parts.push(lazy_index_line.to_string());
    }
    parts.join("\n")
}

/// Compute detailed token breakdown for the Inspector panel & compaction checks.
pub fn compute_token_breakdown(
    core_schemas: &[ToolSchema],
    loaded_lazy_schemas: &[ToolSchema],
    lazy_index_line: &str,
    rules_pointer: Option<&str>,
    history: &[Message],
    actual_prompt_tokens: Option<usize>,
) -> TokenBreakdown {
    let system_tokens = estimate_tokens(STATIC_SYSTEM_PROMPT)
        + rules_pointer.map(estimate_tokens).unwrap_or(0);
    let lazy_index_tokens = estimate_tokens(lazy_index_line);

    let core_tools_tokens = core_schemas
        .iter()
        .map(|s| estimate_tokens(&serde_json::to_string(&s.to_openai_json()).unwrap_or_default()))
        .sum();

    let loaded_lazy_tokens = loaded_lazy_schemas
        .iter()
        .map(|s| estimate_tokens(&serde_json::to_string(&s.to_openai_json()).unwrap_or_default()))
        .sum();

    let history_tokens = history
        .iter()
        .map(|m| {
            let calls_len = m
                .tool_calls
                .as_ref()
                .map(|cs| serde_json::to_string(cs).unwrap_or_default())
                .unwrap_or_default();
            4 + estimate_tokens(&m.content) + estimate_tokens(&calls_len)
        })
        .sum();

    TokenBreakdown {
        system_tokens,
        core_tools_tokens,
        lazy_index_tokens,
        loaded_lazy_tokens,
        history_tokens,
        actual_prompt_tokens,
    }
}

/// Apply spill-to-disk when tool output exceeds `threshold_chars`.
/// Returns `(returned_text, optional_spill_path)`.
pub fn spill_or_truncate(
    output: &str,
    threshold_chars: usize,
    session_id: &str,
    call_id: &str,
) -> (String, Option<String>) {
    let total_chars = output.chars().count();
    if total_chars <= threshold_chars || threshold_chars < 400 {
        return (output.to_string(), None);
    }

    let spill_dir = Config::spills_dir().join(session_id);
    let safe_id: String = call_id
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
        .take(48)
        .collect();
    let file_name = if safe_id.is_empty() {
        "output.txt".to_string()
    } else {
        format!("{safe_id}.txt")
    };
    let spill_path = spill_dir.join(file_name);

    let saved_path = if std::fs::create_dir_all(&spill_dir).is_ok()
        && std::fs::write(&spill_path, output).is_ok()
    {
        Some(spill_path.to_string_lossy().to_string())
    } else {
        None
    };

    let head_chars = (threshold_chars * 65) / 100;
    let tail_chars = threshold_chars.saturating_sub(head_chars + 200);

    let head: String = output.chars().take(head_chars).collect();
    let tail: String = output
        .chars()
        .skip(total_chars.saturating_sub(tail_chars))
        .collect();
    let omitted = total_chars.saturating_sub(head_chars + tail_chars);

    let notice = match &saved_path {
        Some(p) => format!(
            "\n\n... [{omitted} chars omitted; full output saved to {p} — use read_file with start_line/end_line] ...\n\n"
        ),
        None => format!("\n\n... [{omitted} chars omitted] ...\n\n"),
    };

    (format!("{head}{notice}{tail}"), saved_path)
}

/// Produce a short single-line preview for tool call cards.
pub fn short_preview(text: &str, max_chars: usize) -> String {
    let single = text.replace(['\n', '\r'], " ").trim().to_string();
    let count = single.chars().count();
    if count <= max_chars {
        single
    } else {
        let mut s: String = single.chars().take(max_chars.saturating_sub(1)).collect();
        s.push('…');
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spill_preserves_head_and_tail() {
        let big = format!("{}MIDDLE{}", "A".repeat(4000), "Z".repeat(4000));
        let (out, _path) = spill_or_truncate(&big, 2000, "test-sess", "call_1");
        assert!(out.starts_with("AAAA"));
        assert!(out.ends_with("ZZZZ"));
        assert!(out.contains("chars omitted"));
    }

    #[test]
    fn short_output_not_spilled() {
        let (out, path) = spill_or_truncate("hello world", 1000, "test-sess", "call_2");
        assert_eq!(out, "hello world");
        assert!(path.is_none());
    }
}
