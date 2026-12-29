use anyhow::{Context, Result};
use chrono::Local;
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::Mutex;

const MAX_LOG_LINES: usize = 1000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BgStatus {
    Running,
    Exited(i32),
    Killed,
}

impl BgStatus {
    pub fn is_running(&self) -> bool {
        matches!(self, BgStatus::Running)
    }

    pub fn label(&self) -> String {
        match self {
            BgStatus::Running => "running".to_string(),
            BgStatus::Exited(code) => format!("exit {code}"),
            BgStatus::Killed => "killed".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BgProcessInfo {
    pub id: String,
    pub command: String,
    pub status: BgStatus,
    pub started_at: String,
    pub line_count: usize,
}

struct ManagedProcess {
    id: String,
    command: String,
    status: BgStatus,
    started_at: String,
    logs: VecDeque<String>,
    kill_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

#[derive(Clone, Default)]
pub struct ProcessManager {
    inner: Arc<Mutex<BTreeMap<String, ManagedProcess>>>,
    next_num: Arc<std::sync::atomic::AtomicUsize>,
}

impl ProcessManager {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(BTreeMap::new())),
            next_num: Arc::new(std::sync::atomic::AtomicUsize::new(1)),
        }
    }

    pub async fn spawn(&self, command: &str, cwd: &Path) -> Result<BgProcessInfo> {
        let num = self
            .next_num
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id = format!("bg-{num}");
        let started_at = Local::now().format("%H:%M:%S").to_string();

        let mut child = Command::new("sh")
            .arg("-c")
            .arg(command)
            .current_dir(cwd)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("failed spawning background command: {command}"))?;

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let (kill_tx, mut kill_rx) = tokio::sync::oneshot::channel::<()>();

        let info = BgProcessInfo {
            id: id.clone(),
            command: command.to_string(),
            status: BgStatus::Running,
            started_at: started_at.clone(),
            line_count: 0,
        };

        {
            let mut map = self.inner.lock().await;
            map.insert(
                id.clone(),
                ManagedProcess {
                    id: id.clone(),
                    command: command.to_string(),
                    status: BgStatus::Running,
                    started_at,
                    logs: VecDeque::new(),
                    kill_tx: Some(kill_tx),
                },
            );
        }

        // Capture stdout in memory ring buffer (zero SSD wear)
        if let Some(out) = stdout {
            let inner = self.inner.clone();
            let pid = id.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(out).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let mut map = inner.lock().await;
                    if let Some(p) = map.get_mut(&pid) {
                        if p.logs.len() >= MAX_LOG_LINES {
                            p.logs.pop_front();
                        }
                        p.logs.push_back(line);
                    } else {
                        break;
                    }
                }
            });
        }

        // Capture stderr in memory ring buffer
        if let Some(err) = stderr {
            let inner = self.inner.clone();
            let pid = id.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(err).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let mut map = inner.lock().await;
                    if let Some(p) = map.get_mut(&pid) {
                        if p.logs.len() >= MAX_LOG_LINES {
                            p.logs.pop_front();
                        }
                        p.logs.push_back(format!("[stderr] {line}"));
                    } else {
                        break;
                    }
                }
            });
        }

        // Supervise exit or kill signal
        let inner = self.inner.clone();
        let pid = id.clone();
        tokio::spawn(async move {
            tokio::select! {
                _ = &mut kill_rx => {
                    let _ = child.kill().await;
                    let mut map = inner.lock().await;
                    if let Some(p) = map.get_mut(&pid) {
                        p.status = BgStatus::Killed;
                        p.kill_tx = None;
                    }
                }
                res = child.wait() => {
                    let code = res.ok().and_then(|s| s.code()).unwrap_or(-1);
                    let mut map = inner.lock().await;
                    if let Some(p) = map.get_mut(&pid) {
                        if p.status.is_running() {
                            p.status = BgStatus::Exited(code);
                        }
                        p.kill_tx = None;
                    }
                }
            }
        });

        Ok(info)
    }

    pub async fn list(&self) -> Vec<BgProcessInfo> {
        let map = self.inner.lock().await;
        map.values()
            .map(|p| BgProcessInfo {
                id: p.id.clone(),
                command: p.command.clone(),
                status: p.status.clone(),
                started_at: p.started_at.clone(),
                line_count: p.logs.len(),
            })
            .collect()
    }

    pub async fn logs(&self, id: &str, max_lines: usize) -> Option<(BgProcessInfo, String)> {
        let map = self.inner.lock().await;
        let p = map.get(id)?;
        let info = BgProcessInfo {
            id: p.id.clone(),
            command: p.command.clone(),
            status: p.status.clone(),
            started_at: p.started_at.clone(),
            line_count: p.logs.len(),
        };
        let skip = p.logs.len().saturating_sub(max_lines);
        let text = p
            .logs
            .iter()
            .skip(skip)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        Some((info, text))
    }

    pub async fn kill(&self, id: &str) -> bool {
        let tx = {
            let mut map = self.inner.lock().await;
            let Some(p) = map.get_mut(id) else {
                return false;
            };
            p.kill_tx.take()
        };
        if let Some(kill_tx) = tx {
            let _ = kill_tx.send(());
            true
        } else {
            false
        }
    }

    pub async fn clear_finished(&self) {
        let mut map = self.inner.lock().await;
        map.retain(|_, p| p.status.is_running());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn spawn_logs_and_exit() {
        let mgr = ProcessManager::new();
        let dir = std::env::temp_dir();
        let info = mgr.spawn("echo hello-bg && echo err-bg >&2", &dir).await.unwrap();
        assert!(info.id.starts_with("bg-"));
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        let (after, logs) = mgr.logs(&info.id, 50).await.unwrap();
        assert_eq!(after.status, BgStatus::Exited(0));
        assert!(logs.contains("hello-bg"));
        assert!(logs.contains("err-bg"));
    }
}
