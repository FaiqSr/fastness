use crate::config::Config;
use crate::agent::find_git_repo;
use crate::tools::fs_extra::apply_edit;
use crate::tools::resolve_path;
use anyhow::{Context, Result};
use ignore::WalkBuilder;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;
use tokio::process::Command;
use tokio::task::JoinSet;

/// Extract a compact symbol/section outline with 1-based line numbers (zero-dependency).
pub fn outline_file(args: &Value, cwd: &Path) -> Result<String> {
    let raw_path = args
        .get("path")
        .and_then(|v| v.as_str())
        .context("missing `path` string")?;
    let path = resolve_path(cwd, raw_path);
    let content = std::fs::read_to_string(&path)
        .with_context(|| format!("failed reading {}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();

    let patterns: &[&str] = match ext.as_str() {
        "rs" => &[
            r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+\w+",
            r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|type|mod)\s+\w+",
            r"^\s*impl(?:<[^>]*>)?\s+[\w:<>]+",
        ],
        "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" => &[
            r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+\w+",
            r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+\w+",
            r"^\s*(?:export\s+)?(?:interface|type|enum)\s+\w+",
            r"^\s*(?:export\s+)?const\s+\w+\s*=\s*(?:async\s+)?\([^)]*\)\s*=>",
        ],
        "py" => &[r"^\s*(?:async\s+)?def\s+\w+", r"^\s*class\s+\w+"],
        "go" => &[
            r"^\s*func\s+(?:\([^)]*\)\s*)?\w+",
            r"^\s*type\s+\w+\s+(?:struct|interface)",
        ],
        "md" | "markdown" => &[r"^#{1,4}\s+.+"],
        "html" | "htm" => &[r"(?i)<(?:section|header|main|footer|nav|h[1-3])\b[^>]*>"],
        "css" | "scss" => &[r"^\s*(?:@media|@keyframes|[.#][a-zA-Z_-][\w-]*\s*\{)"],
        _ => &[
            r"^\s*(?:pub\s+)?(?:async\s+)?(?:fn|def|func|function|class|struct|enum|trait|interface)\s+\w+",
            r"^#{1,3}\s+.+",
        ],
    };

    let regexes: Vec<Regex> = patterns.iter().filter_map(|p| Regex::new(p).ok()).collect();
    let total = content.lines().count();
    let mut hits = Vec::new();
    const MAX_HITS: usize = 120;

    for (idx, line) in content.lines().enumerate() {
        if regexes.iter().any(|re| re.is_match(line)) {
            let trimmed: String = line.trim().chars().take(100).collect();
            hits.push(format!("{:>4}: {trimmed}", idx + 1));
            if hits.len() >= MAX_HITS {
                hits.push("... (outline truncated)".into());
                break;
            }
        }
    }

    if hits.is_empty() {
        Ok(format!(
            "{} ({total} lines) — no symbols matched",
            path.display()
        ))
    } else {
        Ok(format!(
            "{} ({total} lines)\n{}",
            path.display(),
            hits.join("\n")
        ))
    }
}

/// Apply multiple edits (across one or more files) atomically per file in a single tool call.
pub fn multi_edit(args: &Value, cwd: &Path) -> Result<(String, Vec<std::path::PathBuf>)> {
    let edits = args
        .get("edits")
        .and_then(|v| v.as_array())
        .context("missing `edits` array")?;
    if edits.is_empty() {
        anyhow::bail!("`edits` array is empty");
    }

    // Group edits by resolved path so multi-hunk edits to the same file compose cleanly.
    let mut staged: BTreeMap<std::path::PathBuf, String> = BTreeMap::new();
    let mut touched = Vec::new();
    let mut summary = Vec::new();

    for (i, item) in edits.iter().enumerate() {
        let raw_path = item
            .get("path")
            .and_then(|v| v.as_str())
            .with_context(|| format!("edits[{i}]: missing `path`"))?;
        let target = item.get("target").and_then(|v| v.as_str());
        let replacement = item
            .get("replacement")
            .and_then(|v| v.as_str())
            .with_context(|| format!("edits[{i}]: missing `replacement`"))?;
        let start_line = item
            .get("start_line")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let end_line = item
            .get("end_line")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);

        let path = resolve_path(cwd, raw_path);
        let current = if let Some(buf) = staged.get(&path) {
            buf.clone()
        } else {
            std::fs::read_to_string(&path)
                .with_context(|| format!("edits[{i}]: failed reading {}", path.display()))?
        };
        let disp = path.display().to_string();
        let next = apply_edit(&current, target, replacement, start_line, end_line, &disp)
            .with_context(|| format!("edits[{i}]"))?;
        staged.insert(path.clone(), next);
        if !touched.contains(&path) {
            touched.push(path);
        }
        summary.push(format!("✓ {raw_path}"));
    }

    for (path, content) in staged {
        std::fs::write(&path, content)
            .with_context(|| format!("failed writing {}", path.display()))?;
    }
    Ok((
        format!("Applied {} edit(s) across {} file(s):\n{}", edits.len(), touched.len(), summary.join("\n")),
        touched,
    ))
}

/// `.gitignore`-aware workspace directory tree with bounded depth and entry count.
pub fn list_dir(args: &Value, cwd: &Path) -> Result<String> {
    let root = args
        .get("path")
        .and_then(|v| v.as_str())
        .map(|p| resolve_path(cwd, p))
        .unwrap_or_else(|| cwd.to_path_buf());
    let max_depth = args
        .get("max_depth")
        .and_then(|v| v.as_u64())
        .unwrap_or(3)
        .clamp(1, 8) as usize;
    let max_entries = 200usize;

    let mut entries = Vec::new();
    let walker = WalkBuilder::new(&root)
        .hidden(false)
        .git_ignore(true)
        .max_depth(Some(max_depth))
        .filter_entry(|e| e.file_name() != ".git" && e.file_name() != "target" && e.file_name() != "node_modules")
        .build();

    for entry in walker.flatten() {
        if entry.path() == root {
            continue;
        }
        let rel = entry
            .path()
            .strip_prefix(&root)
            .unwrap_or(entry.path())
            .to_string_lossy()
            .to_string();
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        entries.push(if is_dir { format!("{rel}/") } else { rel });
        if entries.len() >= max_entries {
            break;
        }
    }
    entries.sort();
    let truncated = entries.len() >= max_entries;
    let mut out = entries.join("\n");
    if out.is_empty() {
        out = "(empty directory)".into();
    } else if truncated {
        out.push_str(&format!("\n... (capped at {max_entries} entries)"));
    }
    Ok(out)
}

/// Run multiple independent non-interactive shell commands concurrently with compact output.
pub async fn run_checks(args: &Value, cwd: &Path) -> Result<(String, bool)> {
    let raw = args
        .get("commands")
        .and_then(|v| v.as_array())
        .context("missing `commands` array")?;
    if raw.is_empty() {
        anyhow::bail!("`commands` array is empty");
    }

    let mut specs: Vec<(String, String)> = Vec::new();
    for (i, item) in raw.iter().take(8).enumerate() {
        if let Some(s) = item.as_str() {
            specs.push((s.chars().take(36).collect(), s.to_string()));
        } else if let Some(cmd) = item.get("command").and_then(|v| v.as_str()) {
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .map(String::from)
                .unwrap_or_else(|| format!("check_{}", i + 1));
            specs.push((name, cmd.to_string()));
        }
    }
    if specs.is_empty() {
        anyhow::bail!("no valid commands found in `commands`");
    }

    let mut set = JoinSet::new();
    for (idx, (name, cmd)) in specs.into_iter().enumerate() {
        let dir = cwd.to_path_buf();
        set.spawn(async move {
            let res = tokio::time::timeout(
                Duration::from_secs(60),
                Command::new("sh")
                    .arg("-c")
                    .arg(&cmd)
                    .current_dir(&dir)
                    .env("CI", "1")
                    .output(),
            )
            .await;
            match res {
                Ok(Ok(out)) => {
                    let ok = out.status.success();
                    let code = out.status.code().unwrap_or(-1);
                    let mut body = String::from_utf8_lossy(&out.stdout).to_string();
                    let err = String::from_utf8_lossy(&out.stderr);
                    if !err.is_empty() {
                        if !body.is_empty() && !body.ends_with('\n') {
                            body.push('\n');
                        }
                        body.push_str(&err);
                    }
                    (idx, name, ok, code, body)
                }
                Ok(Err(e)) => (idx, name, false, -1, format!("spawn error: {e}")),
                Err(_) => (idx, name, false, -1, "timed out after 60s".into()),
            }
        });
    }

    let mut results = Vec::new();
    while let Some(res) = set.join_next().await {
        if let Ok(item) = res {
            results.push(item);
        }
    }
    results.sort_by_key(|r| r.0);

    let all_ok = results.iter().all(|r| r.2);
    let mut lines = Vec::new();
    for (_idx, name, ok, code, body) in results {
        if ok {
            lines.push(format!("PASS  {name}"));
        } else {
            let snippet: String = body.lines().take(25).collect::<Vec<_>>().join("\n");
            lines.push(format!("FAIL  {name} (exit {code})\n{snippet}"));
        }
    }
    Ok((lines.join("\n"), all_ok))
}

/// Structured read-only git inspection (status / diff / log).
pub async fn git_info(args: &Value, cwd: &Path) -> Result<String> {
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("status");
    let repo = find_git_repo(cwd).unwrap_or_else(|| cwd.to_path_buf());
    let git_args: Vec<&str> = match action {
        "status" => vec!["status", "--short", "--branch"],
        "diff" => vec!["--no-pager", "diff", "--stat"],
        "diff_full" => vec!["--no-pager", "diff"],
        "log" => vec!["--no-pager", "log", "--oneline", "-15"],
        other => anyhow::bail!("unsupported git_info action '{other}' (use status, diff, diff_full, log)"),
    };
    let out = Command::new("git")
        .arg("-C")
        .arg(&repo)
        .args(&git_args)
        .output()
        .await
        .context("failed running git")?;
    let mut text = String::from_utf8_lossy(&out.stdout).to_string();
    let err = String::from_utf8_lossy(&out.stderr);
    if !err.is_empty() {
        text.push_str(&err);
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        Ok("(clean / no output)".into())
    } else {
        Ok(trimmed.to_string())
    }
}

/// Perform an HTTP request without shell/curl escaping headaches.
pub async fn http_request(args: &Value) -> Result<(String, bool)> {
    let method_str = args
        .get("method")
        .and_then(|v| v.as_str())
        .unwrap_or("GET")
        .to_uppercase();
    let url = args
        .get("url")
        .and_then(|v| v.as_str())
        .context("missing `url` string")?;
    let method = reqwest::Method::from_bytes(method_str.as_bytes())
        .with_context(|| format!("invalid HTTP method '{method_str}'"))?;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let mut req = client.request(method, url);

    if let Some(headers) = args.get("headers").and_then(|v| v.as_object()) {
        for (k, v) in headers {
            if let Some(val) = v.as_str() {
                req = req.header(k, val);
            }
        }
    }
    if let Some(body) = args.get("body") {
        if let Some(s) = body.as_str() {
            req = req.body(s.to_string());
        } else {
            req = req.json(body);
        }
    }

    let resp = req.send().await.context("HTTP request failed")?;
    let status = resp.status();
    let ok = status.is_success();
    let text = resp.text().await.unwrap_or_default();
    let preview: String = text.chars().take(6000).collect();
    let suffix = if text.chars().count() > 6000 {
        "\n... (body truncated at 6000 chars)"
    } else {
        ""
    };
    Ok((format!("HTTP {}\n{preview}{suffix}", status), ok))
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct MemoryStore {
    notes: BTreeMap<String, String>,
}

fn memory_path() -> std::path::PathBuf {
    Config::data_dir().join("memory.json")
}

/// Persistent cross-session note store (`action`: `"save"` | `"get"` | `"list"` | `"delete"`).
pub fn memory_note(args: &Value) -> Result<String> {
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("list");
    let path = memory_path();
    let mut store: MemoryStore = std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();

    match action {
        "save" => {
            let key = args
                .get("key")
                .and_then(|v| v.as_str())
                .context("missing `key`")?
                .trim()
                .to_string();
            let value = args
                .get("value")
                .and_then(|v| v.as_str())
                .context("missing `value`")?
                .to_string();
            store.notes.insert(key.clone(), value);
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            std::fs::write(&path, serde_json::to_string_pretty(&store)?)?;
            Ok(format!("Saved memory '{key}'."))
        }
        "get" => {
            let key = args.get("key").and_then(|v| v.as_str()).unwrap_or("");
            Ok(store
                .notes
                .get(key)
                .cloned()
                .unwrap_or_else(|| format!("(no memory for '{key}')")))
        }
        "delete" => {
            let key = args.get("key").and_then(|v| v.as_str()).unwrap_or("");
            if store.notes.remove(key).is_some() {
                let _ = std::fs::write(&path, serde_json::to_string_pretty(&store)?);
                Ok(format!("Deleted memory '{key}'."))
            } else {
                Ok(format!("(no memory for '{key}')"))
            }
        }
        _ => {
            if store.notes.is_empty() {
                Ok("(no saved memories)".into())
            } else {
                let lines: Vec<String> = store
                    .notes
                    .iter()
                    .map(|(k, v)| {
                        let short: String = v.chars().take(80).collect();
                        format!("- {k}: {short}")
                    })
                    .collect();
                Ok(lines.join("\n"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn outline_extracts_rust_symbols() {
        let dir = std::env::temp_dir().join(format!("fastness_out_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("demo.rs");
        std::fs::write(&f, "pub struct Foo {}\n\nimpl Foo {\n    pub fn bar() {}\n}\n").unwrap();
        let out = outline_file(&json!({"path": "demo.rs"}), &dir).unwrap();
        assert!(out.contains("1: pub struct Foo"));
        assert!(out.contains("4: pub fn bar"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_edit_composes_same_file_and_list_dir_works() {
        let dir = std::env::temp_dir().join(format!("fastness_me_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("a.txt");
        std::fs::write(&f, "one\ntwo\nthree\n").unwrap();
        let (msg, touched) = multi_edit(
            &json!({
                "edits": [
                    {"path": "a.txt", "target": "one", "replacement": "1"},
                    {"path": "a.txt", "start_line": 3, "end_line": 3, "replacement": "3"}
                ]
            }),
            &dir,
        )
        .unwrap();
        assert!(msg.contains("2 edit(s)"));
        assert_eq!(touched.len(), 1);
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "1\ntwo\n3\n");

        let tree = list_dir(&json!({"max_depth": 2}), &dir).unwrap();
        assert!(tree.contains("a.txt"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
