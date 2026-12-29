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
    pub title: Option<String>,
    pub cwd: Option<PathBuf>,
    pub updated_at: DateTime<Utc>,
    pub message_count: usize,
    pub preview: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SessionMeta {
    cwd: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    title: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum SessionRecord {
    Meta { meta: SessionMeta },
    Msg { msg: Message },
}

pub struct SessionStore {
    pub id: String,
    pub path: PathBuf,
    pub cwd: Option<PathBuf>,
    pub title: Option<String>,
}

impl SessionStore {
    pub fn new_session_in(cwd: Option<PathBuf>) -> Result<Self> {
        let dir = Config::sessions_dir();
        std::fs::create_dir_all(&dir)?;
        let id = Uuid::new_v4().to_string()[..8].to_string();
        let path = dir.join(format!("{id}.jsonl"));
        Ok(Self {
            id,
            path,
            cwd,
            title: None,
        })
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
        let mut cwd: Option<PathBuf> = None;
        let mut title: Option<String> = None;
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(rec) = serde_json::from_str::<SessionRecord>(&line) {
                match rec {
                    SessionRecord::Meta { meta } => {
                        let p = PathBuf::from(&meta.cwd);
                        if !meta.cwd.is_empty() {
                            cwd = Some(p);
                        }
                        if meta.title.is_some() {
                            title = meta.title;
                        }
                    }
                    SessionRecord::Msg { msg } => messages.push(msg),
                }
            } else if let Ok(msg) = serde_json::from_str::<Message>(&line) {
                messages.push(msg);
            }
        }

        Ok((
            Self {
                id: target_id,
                path,
                cwd,
                title,
            },
            messages,
        ))
    }

    fn ensure_meta_header(&self) -> Result<()> {
        if self.path.exists() {
            return Ok(());
        }
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if let Some(cwd) = &self.cwd {
            let mut file = std::fs::File::create(&self.path)?;
            let meta = SessionRecord::Meta {
                meta: SessionMeta {
                    cwd: cwd.to_string_lossy().to_string(),
                    title: self.title.clone(),
                },
            };
            writeln!(file, "{}", serde_json::to_string(&meta)?)?;
        }
        Ok(())
    }

    pub fn set_title(&mut self, title: String, messages: &[Message]) -> Result<()> {
        self.title = Some(title);
        self.rewrite_all(messages)
    }

    pub fn append(&self, msg: &Message) -> Result<()> {
        self.ensure_meta_header()?;
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        let line = serde_json::to_string(&SessionRecord::Msg { msg: msg.clone() })?;
        writeln!(file, "{line}")?;
        Ok(())
    }

    pub fn rewrite_all(&self, messages: &[Message]) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::File::create(&self.path)?;
        if let Some(cwd) = &self.cwd {
            let meta = SessionRecord::Meta {
                meta: SessionMeta {
                    cwd: cwd.to_string_lossy().to_string(),
                    title: self.title.clone(),
                },
            };
            writeln!(file, "{}", serde_json::to_string(&meta)?)?;
        }
        for msg in messages {
            let line = serde_json::to_string(&SessionRecord::Msg { msg: msg.clone() })?;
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
            let mut cwd: Option<PathBuf> = None;
            let mut title: Option<String> = None;
            for line in BufReader::new(file).lines().flatten() {
                if line.trim().is_empty() {
                    continue;
                }
                if let Ok(rec) = serde_json::from_str::<SessionRecord>(&line) {
                    match rec {
                        SessionRecord::Meta { meta } => {
                            if !meta.cwd.is_empty() {
                                cwd = Some(PathBuf::from(meta.cwd));
                            }
                            if meta.title.is_some() {
                                title = meta.title;
                            }
                        }
                        SessionRecord::Msg { msg } => {
                            count += 1;
                            if preview.is_empty() && msg.role == crate::types::Role::User {
                                preview = crate::context::short_preview(&msg.content, 44);
                            }
                        }
                    }
                }
            }
            items.push(SessionInfo {
                id,
                title,
                cwd,
                updated_at,
                message_count: count,
                preview,
            });
        }
        items.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        Ok(items)
    }

    pub fn rename_session(id: &str, new_title: &str) -> Result<()> {
        let (mut store, msgs) = Self::open_existing(id)?;
        let clean = new_title.trim().chars().take(60).collect::<String>();
        store.title = if clean.is_empty() { None } else { Some(clean) };
        store.rewrite_all(&msgs)
    }

    pub fn delete_session(id: &str) -> Result<()> {
        let path = Config::sessions_dir().join(format!("{id}.jsonl"));
        if path.exists() {
            std::fs::remove_file(&path)?;
        }
        Ok(())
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
            cwd: Some(tmp_dir.clone()),
            title: None,
        };
        store.append(&Message::user("halo")).unwrap();
        store.append(&Message::assistant("hai!", None, None)).unwrap();

        let content = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        // Line 0 = meta (cwd), Line 1 = user msg, Line 2 = assistant msg
        assert_eq!(lines.len(), 3);
        let parsed: SessionRecord = serde_json::from_str(lines[1]).unwrap();
        match parsed {
            SessionRecord::Msg { msg } => assert_eq!(msg.content, "halo"),
            _ => panic!("expected message"),
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
