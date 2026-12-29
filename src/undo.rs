use anyhow::Result;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct FileCheckpoint {
    pub path: PathBuf,
    /// `None` means the file did not exist before the edit (undo deletes it).
    pub previous_content: Option<String>,
    pub tool_name: String,
}

#[derive(Debug, Clone)]
pub struct TurnCheckpoint {
    pub history_len: usize,
    pub user_preview: String,
    pub files: Vec<FileCheckpoint>,
}

#[derive(Debug, Default)]
pub struct UndoStack {
    turns: Vec<TurnCheckpoint>,
    entries: Vec<FileCheckpoint>,
    max_entries: usize,
}

impl UndoStack {
    pub fn new(max_entries: usize) -> Self {
        Self {
            turns: Vec::new(),
            entries: Vec::new(),
            max_entries,
        }
    }

    pub fn clear(&mut self) {
        self.turns.clear();
        self.entries.clear();
    }

    pub fn begin_turn(&mut self, history_len: usize, user_preview: &str) {
        self.turns.push(TurnCheckpoint {
            history_len,
            user_preview: user_preview.to_string(),
            files: Vec::new(),
        });
        if self.turns.len() > self.max_entries {
            self.turns.remove(0);
        }
    }

    pub fn record(&mut self, path: &Path, tool_name: &str) {
        let previous_content = if path.exists() {
            std::fs::read_to_string(path).ok()
        } else {
            None
        };
        let cp = FileCheckpoint {
            path: path.to_path_buf(),
            previous_content,
            tool_name: tool_name.to_string(),
        };
        if let Some(turn) = self.turns.last_mut() {
            turn.files.push(cp);
        } else {
            self.entries.push(cp);
            if self.entries.len() > self.max_entries {
                self.entries.remove(0);
            }
        }
    }

    /// Rewind the most recent turn, reverting all file edits recorded during it in reverse order.
    pub fn rewind_last_turn(&mut self) -> Result<Option<(usize, String, Vec<String>)>> {
        let Some(turn) = self.turns.pop() else {
            return Ok(None);
        };
        let mut actions = Vec::new();
        for cp in turn.files.into_iter().rev() {
            let msg = apply_checkpoint(cp)?;
            actions.push(msg);
        }
        Ok(Some((turn.history_len, turn.user_preview, actions)))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn undo_last(&mut self) -> Result<Option<String>> {
        let Some(cp) = self.entries.pop() else {
            return Ok(None);
        };
        Ok(Some(apply_checkpoint(cp)?))
    }
}

fn apply_checkpoint(cp: FileCheckpoint) -> Result<String> {
    match cp.previous_content {
        Some(content) => {
            if let Some(parent) = cp.path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&cp.path, content)?;
            Ok(format!(
                "Restored {} (reverted {})",
                cp.path.display(),
                cp.tool_name
            ))
        }
        None => {
            if cp.path.exists() {
                std::fs::remove_file(&cp.path)?;
            }
            Ok(format!(
                "Removed {} (reverted {})",
                cp.path.display(),
                cp.tool_name
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_restores_and_removes() {
        let dir = std::env::temp_dir().join(format!("fastness_undo_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("test.txt");

        let mut stack = UndoStack::new(10);
        stack.record(&f, "write_file");
        std::fs::write(&f, "v1").unwrap();

        stack.record(&f, "edit_file");
        std::fs::write(&f, "v2").unwrap();

        let msg1 = stack.undo_last().unwrap().unwrap();
        assert!(msg1.contains("Restored"));
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "v1");

        let msg2 = stack.undo_last().unwrap().unwrap();
        assert!(msg2.contains("Removed"));
        assert!(!f.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rewind_last_turn_reverts_all_files_in_reverse() {
        let dir = std::env::temp_dir().join(format!("fastness_rewind_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let f1 = dir.join("a.txt");
        let f2 = dir.join("b.txt");
        std::fs::write(&f1, "orig").unwrap();

        let mut stack = UndoStack::new(10);
        stack.begin_turn(0, "first turn");
        stack.record(&f1, "edit_file");
        std::fs::write(&f1, "v1").unwrap();
        stack.record(&f2, "write_file");
        std::fs::write(&f2, "new").unwrap();
        stack.record(&f1, "edit_file");
        std::fs::write(&f1, "v2").unwrap();

        let (hlen, preview, actions) = stack.rewind_last_turn().unwrap().unwrap();
        assert_eq!(hlen, 0);
        assert_eq!(preview, "first turn");
        assert_eq!(actions.len(), 3);
        assert_eq!(std::fs::read_to_string(&f1).unwrap(), "orig");
        assert!(!f2.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
