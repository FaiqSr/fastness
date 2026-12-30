use crate::tools::resolve_path;
use anyhow::{Context, Result};
use ignore::WalkBuilder;
use regex::Regex;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Apply either a unique `target` replacement (optionally scoped to 1-based inclusive
/// `start_line..=end_line`) or a direct line-range replacement (`start_line` + `end_line`, no `target`).
pub fn apply_edit(
    content: &str,
    target: Option<&str>,
    replacement: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
    display_path: &str,
) -> Result<String> {
    let lines: Vec<&str> = content.split_inclusive('\n').collect();
    let total_lines = lines.len();

    let range_bounds = match (start_line, end_line) {
        (Some(s), Some(e)) => {
            if s == 0 || e < s {
                anyhow::bail!("invalid line range {s}..={e} (must be 1-based with end_line >= start_line)");
            }
            if s > total_lines.max(1) {
                anyhow::bail!("start_line {s} exceeds file length ({total_lines} lines) in {display_path}");
            }
            let e_clamped = e.min(total_lines);
            let start_byte: usize = lines[..s - 1].iter().map(|l| l.len()).sum();
            let end_byte: usize = lines[..e_clamped].iter().map(|l| l.len()).sum();
            Some((start_byte, end_byte, s, e_clamped))
        }
        (Some(_), None) | (None, Some(_)) => {
            anyhow::bail!("provide both `start_line` and `end_line` when specifying a line range");
        }
        (None, None) => None,
    };

    match (target, range_bounds) {
        (Some(t), Some((sb, eb, s, e))) => {
            let slice = &content[sb..eb];
            let count = slice.matches(t).count();
            if count == 0 {
                anyhow::bail!("target text not found in lines {s}..={e} of {display_path}");
            }
            if count > 1 {
                anyhow::bail!(
                    "target text matched {count} locations in lines {s}..={e} of {display_path}; narrow the range or add context"
                );
            }
            let replaced = slice.replacen(t, replacement, 1);
            Ok(format!("{}{}{}", &content[..sb], replaced, &content[eb..]))
        }
        (Some(t), None) => {
            let count = content.matches(t).count();
            if count == 0 {
                anyhow::bail!("target text not found in {display_path}");
            }
            if count > 1 {
                anyhow::bail!(
                    "target text matched {count} locations in {display_path}; provide more context or start_line/end_line"
                );
            }
            Ok(content.replacen(t, replacement, 1))
        }
        (None, Some((sb, eb, _s, e))) => {
            let had_trailing_nl = e > 0 && lines[e - 1].ends_with('\n');
            let mut rep = replacement.to_string();
            if had_trailing_nl && !rep.is_empty() && !rep.ends_with('\n') {
                rep.push('\n');
            }
            Ok(format!("{}{}{}", &content[..sb], rep, &content[eb..]))
        }
        (None, None) => {
            anyhow::bail!("edit_file requires either `target` or both `start_line` and `end_line`");
        }
    }
}

pub fn edit_file(args: &Value, cwd: &Path) -> Result<(String, PathBuf)> {
    let raw_path = args
        .get("path")
        .and_then(|v| v.as_str())
        .context("missing `path` string")?;
    let target = args.get("target").and_then(|v| v.as_str());
    let replacement = args
        .get("replacement")
        .and_then(|v| v.as_str())
        .context("missing `replacement` string")?;
    let start_line = args
        .get("start_line")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    let end_line = args
        .get("end_line")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);

    let path = resolve_path(cwd, raw_path);
    let content = std::fs::read_to_string(&path)
        .with_context(|| format!("failed reading {}", path.display()))?;

    let disp = path.display().to_string();
    let updated = apply_edit(&content, target, replacement, start_line, end_line, &disp)?;
    std::fs::write(&path, updated)
        .with_context(|| format!("failed writing {}", path.display()))?;
    Ok((format!("Updated {}", path.display()), path))
}

/// Fast `.gitignore`-aware file/content search.
pub fn search_files(args: &Value, cwd: &Path) -> Result<String> {
    let query = args
        .get("query")
        .and_then(|v| v.as_str())
        .context("missing `query` string")?;
    let files_only = args
        .get("files_only")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let search_root = args
        .get("path")
        .and_then(|v| v.as_str())
        .map(|p| resolve_path(cwd, p))
        .unwrap_or_else(|| cwd.to_path_buf());

    let re = Regex::new(query).unwrap_or_else(|_| Regex::new(&regex::escape(query)).unwrap());
    let mut results = Vec::new();
    let max_hits = 80;

    let walker = WalkBuilder::new(&search_root)
        .hidden(false)
        .git_ignore(true)
        .filter_entry(|e| e.file_name() != ".git" && e.file_name() != "target")
        .build();

    for entry in walker.flatten() {
        if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }
        let path = entry.path();
        let rel = path
            .strip_prefix(cwd)
            .unwrap_or(path)
            .to_string_lossy()
            .to_string();

        if files_only {
            if rel.to_lowercase().contains(&query.to_lowercase()) || re.is_match(&rel) {
                results.push(rel);
            }
        } else if let Ok(text) = std::fs::read_to_string(path) {
            for (idx, line) in text.lines().enumerate() {
                if re.is_match(line) {
                    let preview: String = line.trim().chars().take(120).collect();
                    results.push(format!("{rel}:{}: {preview}", idx + 1));
                    if results.len() >= max_hits {
                        break;
                    }
                }
            }
        }

        if results.len() >= max_hits {
            break;
        }
    }

    if results.is_empty() {
        Ok(format!("No matches for '{query}'"))
    } else {
        Ok(results.join("\n"))
    }
}

/// Fast `.gitignore`-aware file path list for `@file` autocomplete in the TUI.
pub fn list_workspace_files(cwd: &Path, prefix: &str, max_items: usize) -> Vec<String> {
    let pref = prefix.trim().to_lowercase();
    let mut out = Vec::new();
    let walker = WalkBuilder::new(cwd)
        .hidden(false)
        .git_ignore(true)
        .filter_entry(|e| e.file_name() != ".git" && e.file_name() != "target")
        .build();

    for entry in walker.flatten() {
        if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }
        let rel = entry
            .path()
            .strip_prefix(cwd)
            .unwrap_or(entry.path())
            .to_string_lossy()
            .to_string();
        if pref.is_empty() || rel.to_lowercase().contains(&pref) {
            out.push(rel);
            if out.len() >= max_items {
                break;
            }
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_file_unique_and_ambiguous() {
        let dir = std::env::temp_dir().join(format!("fastness_edit_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("sample.txt");
        std::fs::write(&f, "alpha\nbeta\nbeta\n").unwrap();

        let dup = edit_file(
            &serde_json::json!({"path": "sample.txt", "target": "beta", "replacement": "B"}),
            &dir,
        );
        assert!(dup.is_err());

        let ok = edit_file(
            &serde_json::json!({"path": "sample.txt", "target": "alpha", "replacement": "A"}),
            &dir,
        );
        assert!(ok.is_ok());
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "A\nbeta\nbeta\n");

        // Disambiguate duplicate target via line range
        let scoped = edit_file(
            &serde_json::json!({
                "path": "sample.txt",
                "target": "beta",
                "replacement": "B2",
                "start_line": 2,
                "end_line": 2
            }),
            &dir,
        );
        assert!(scoped.is_ok());
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "A\nB2\nbeta\n");

        // Direct line-range replace without rewriting target text
        let by_line = edit_file(
            &serde_json::json!({
                "path": "sample.txt",
                "start_line": 2,
                "end_line": 3,
                "replacement": "gamma\ndelta"
            }),
            &dir,
        );
        assert!(by_line.is_ok());
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "A\ngamma\ndelta\n");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
