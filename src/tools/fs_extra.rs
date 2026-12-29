use crate::tools::resolve_path;
use anyhow::{Context, Result};
use ignore::WalkBuilder;
use regex::Regex;
use serde_json::Value;
use std::path::{Path, PathBuf};

pub fn edit_file(args: &Value, cwd: &Path) -> Result<(String, PathBuf)> {
    let raw_path = args
        .get("path")
        .and_then(|v| v.as_str())
        .context("missing `path` string")?;
    let target = args
        .get("target")
        .and_then(|v| v.as_str())
        .context("missing `target` string")?;
    let replacement = args
        .get("replacement")
        .and_then(|v| v.as_str())
        .context("missing `replacement` string")?;

    let path = resolve_path(cwd, raw_path);
    let content = std::fs::read_to_string(&path)
        .with_context(|| format!("failed reading {}", path.display()))?;

    let count = content.matches(target).count();
    if count == 0 {
        anyhow::bail!("target text not found in {}", path.display());
    }
    if count > 1 {
        anyhow::bail!(
            "target text matched {count} locations in {}; provide more context to make it unique",
            path.display()
        );
    }
    let updated = content.replacen(target, replacement, 1);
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

        let _ = std::fs::remove_dir_all(&dir);
    }
}
