use crate::tools::resolve_path;
use anyhow::{Context, Result};
use serde_json::Value;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

pub async fn run_shell(args: &Value, cwd: &Path) -> Result<(String, bool)> {
    let command = args
        .get("command")
        .and_then(|v| v.as_str())
        .context("missing `command` string")?;
    let timeout_sec = args
        .get("timeout_sec")
        .and_then(|v| v.as_u64())
        .unwrap_or(30)
        .clamp(1, 300);

    let mut cmd = tokio::process::Command::new("sh");
    cmd.arg("-c")
        .arg(command)
        .current_dir(cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let output = tokio::time::timeout(Duration::from_secs(timeout_sec), cmd.output())
        .await
        .with_context(|| format!("command timed out after {timeout_sec}s"))??;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut combined = String::new();
    if !stdout.is_empty() {
        combined.push_str(&stdout);
    }
    if !stderr.is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str("[stderr]\n");
        combined.push_str(&stderr);
    }
    if combined.trim().is_empty() {
        combined = format!("(exit code: {})", output.status.code().unwrap_or(-1));
    }
    Ok((combined, output.status.success()))
}

pub fn read_file(args: &Value, cwd: &Path) -> Result<String> {
    let raw_path = args
        .get("path")
        .and_then(|v| v.as_str())
        .context("missing `path` string")?;
    let path = resolve_path(cwd, raw_path);
    let content = std::fs::read_to_string(&path)
        .with_context(|| format!("failed reading {}", path.display()))?;

    let lines: Vec<&str> = content.lines().collect();
    let total = lines.len();
    let start = args
        .get("start_line")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .max(1) as usize;
    let end = args
        .get("end_line")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(total)
        .min(total);

    if start > total && total > 0 {
        return Ok(format!(
            "(start_line {start} exceeds file length {total} lines)"
        ));
    }

    let mut out = String::new();
    if total == 0 {
        return Ok("(empty file)".to_string());
    }
    for (idx, line) in lines[start - 1..end].iter().enumerate() {
        out.push_str(&format!("{:>4} | {line}\n", start + idx));
    }
    Ok(out)
}

pub fn write_file(args: &Value, cwd: &Path) -> Result<(String, std::path::PathBuf)> {
    let raw_path = args
        .get("path")
        .and_then(|v| v.as_str())
        .context("missing `path` string")?;
    let content = args
        .get("content")
        .and_then(|v| v.as_str())
        .context("missing `content` string")?;
    let path = resolve_path(cwd, raw_path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, content)
        .with_context(|| format!("failed writing {}", path.display()))?;
    let bytes = content.len();
    let lines = content.lines().count();
    Ok((
        format!("Wrote {} ({bytes} bytes, {lines} lines)", path.display()),
        path,
    ))
}
