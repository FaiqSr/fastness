use anyhow::Result;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct FileCheckpoint {
    pub path: PathBuf,
    /// `None` means the file did not exist before the edit (undo deletes it).
    pub previous_content: Option<String>,
    pub tool_name: String,
}

#[derive(Debug, Default)]
pub struct UndoStack {
    entries: Vec<FileCheckpoint>,
    max_entries: usize,
}

impl UndoStack {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries,
        }
    }

    pub fn record(&mut self, path: &Path, tool_name: &str) {
        let previous_content = if path.exists() {
            std::fs::read_to_string(path).ok()
        } else {
            None
        };
        self.entries.push(FileCheckpoint {
            path: path.to_path_buf(),
            previous_content,
            tool_name: tool_name.to_string(),
        });
        if self.entries.len() > self.max_entries {
            self.entries.remove(0);
        }
    }

    pub fn undo_last(&mut self) -> Result<Option<String>> {
        let Some(cp) = self.entries.pop() else {
            return Ok(None);
        };
        match cp.previous_content {
            Some(content) => {
                if let Some(parent) = cp.path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&cp.path, content)?;
                Ok(Some(format!(
                    "Restored {} (reverted {})",
                    cp.path.display(),
                    cp.tool_name
                )))
            }
            None => {
                if cp.path.exists() {
                    std::fs::remove_file(&cp.path)?;
                }
                Ok(Some(format!(
                    "Removed {} (reverted {})",
                    cp.path.display(),
                    cp.tool_name
                )))
            }
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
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
}
