use crate::config::Config;
use crate::types::Message;
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct SessionInfo {
    pub id: String,
    pub path: PathBuf,
    pub updated_at: DateTime<Utc>,
    pub message_count: usize,
    pub preview: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SessionLine {
    msg: Message,
}

pub struct SessionStore {
    pub id: String,
    pub path: PathBuf,
}

impl SessionStore {
    pub fn new_session() -> Result<Self> {
        let dir = Config::sessions_dir();
        std::fs::create_dir_all(&dir)?;
        let id = Uuid::new_v4().to_string()[..8].to_string();
        let path = dir.join(format!("{id}.jsonl"));
        Ok(Self { id, path })
    }

    pub fn open_existing(id_or_latest: &str) -> Result<(Self, Vec<Message>)> {
        let target_id = if id_or_latest == "latest" {
            let list = Self::list_sessions()?;
            list.into_iter()
                .next()
                .context("no previous sessions found")?
                .id
        } else {
            id_or_latest.to_string()
        };

        let path = Config::sessions_dir().join(format!("{target_id}.jsonl"));
        if !path.exists() {
            anyhow::bail!("session '{target_id}' not found at {}", path.display());
        }

        let file = std::fs::File::open(&path)?;
        let reader = BufReader::new(file);
        let mut messages = Vec::new();
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(entry) = serde_json::from_str::<SessionLine>(&line) {
                messages.push(entry.msg);
            } else if let Ok(msg) = serde_json::from_str::<Message>(&line) {
                messages.push(msg);
            }
        }

        Ok((Self { id: target_id, path }, messages))
    }

    pub fn append(&self, msg: &Message) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        let line = serde_json::to_string(&SessionLine { msg: msg.clone() })?;
        writeln!(file, "{line}")?;
        Ok(())
    }

    pub fn rewrite_all(&self, messages: &[Message]) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::File::create(&self.path)?;
        for msg in messages {
            let line = serde_json::to_string(&SessionLine { msg: msg.clone() })?;
            writeln!(file, "{line}")?;
        }
        Ok(())
    }

    pub fn list_sessions() -> Result<Vec<SessionInfo>> {
        let dir = Config::sessions_dir();
        if !dir.exists() {
            return Ok(vec![]);
        }
        let mut items = Vec::new();
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("jsonl") {
                continue;
            }
            let id = match path.file_stem().and_then(|s| s.to_str()) {
                Some(s) => s.to_string(),
                None => continue,
            };
            let meta = entry.metadata()?;
            let updated_at: DateTime<Utc> = meta
                .modified()
                .map(DateTime::from)
                .unwrap_or_else(|_| Utc::now());

            let file = match std::fs::File::open(&path) {
                Ok(f) => f,
                Err(_) => continue,
            };
            let mut count = 0;
            let mut preview = String::new();
            for line in BufReader::new(file).lines().flatten() {
                if line.trim().is_empty() {
                    continue;
                }
                count += 1;
                if preview.is_empty() {
                    if let Ok(sl) = serde_json::from_str::<SessionLine>(&line) {
                        if sl.msg.role == crate::types::Role::User {
                            preview = crate::context::short_preview(&sl.msg.content, 48);
                        }
                    }
                }
            }
            items.push(SessionInfo {
                id,
                path,
                updated_at,
                message_count: count,
                preview,
            });
        }
        items.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        Ok(items)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jsonl_round_trip() {
        let tmp_dir = std::env::temp_dir().join(format!("fastness_sess_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let path = tmp_dir.join("abc.jsonl");
        let store = SessionStore {
            id: "abc".into(),
            path: path.clone(),
        };
        store.append(&Message::user("halo")).unwrap();
        store.append(&Message::assistant("hai!", None, None)).unwrap();

        let content = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 2);
        let parsed: SessionLine = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(parsed.msg.content, "halo");

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
