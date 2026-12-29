use crate::types::SkillSummary;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct SkillEntry {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    pub body: String,
    pub loaded: bool,
    pub is_local: bool,
}

/// Scans standard skill directories (workspace-local first, then user-global):
/// - `<cwd>/.fastness/skills`
/// - `<cwd>/.agents/skills`
/// - `~/.config/fastness/skills`
/// - `~/.agents/skills`
/// Supports both flat `*.md` files and nested `<skill>/SKILL.md` directories.
/// Deduplicates by skill name so local overrides global.
pub fn discover_skills(cwd: &Path) -> Vec<SkillEntry> {
    let mut dirs_to_scan: Vec<(PathBuf, bool)> = Vec::new();
    dirs_to_scan.push((cwd.join(".fastness").join("skills"), true));
    dirs_to_scan.push((cwd.join(".agents").join("skills"), true));
    if let Some(cfg) = dirs::config_dir() {
        dirs_to_scan.push((cfg.join("fastness").join("skills"), false));
    }
    if let Some(home) = dirs::home_dir() {
        dirs_to_scan.push((home.join(".agents").join("skills"), false));
    }

    let mut seen = HashSet::new();
    let mut out = Vec::new();

    for (dir, is_local) in dirs_to_scan {
        if !dir.is_dir() {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();

        for path in paths {
            let (skill_file, fallback_name) = if path.is_file()
                && path.extension().and_then(|s| s.to_str()) == Some("md")
            {
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("skill")
                    .to_string();
                (path, stem)
            } else if path.is_dir() {
                let candidate = path.join("SKILL.md");
                if candidate.is_file() {
                    let dir_name = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("skill")
                        .to_string();
                    (candidate, dir_name)
                } else {
                    continue;
                }
            } else {
                continue;
            };

            let Ok(raw) = std::fs::read_to_string(&skill_file) else {
                continue;
            };
            let (name, description, body) = parse_frontmatter(&raw, &fallback_name);
            if !seen.insert(name.clone()) {
                continue;
            }
            out.push(SkillEntry {
                name,
                description,
                path: skill_file,
                body,
                loaded: false,
                is_local,
            });
        }
    }
    out
}

pub fn summarize_skills(skills: &[SkillEntry]) -> Vec<SkillSummary> {
    skills
        .iter()
        .map(|s| SkillSummary {
            name: s.name.clone(),
            description: s.description.clone(),
            path: s.path.to_string_lossy().to_string(),
            loaded: s.loaded,
        })
        .collect()
}

fn parse_frontmatter(raw: &str, fallback_name: &str) -> (String, String, String) {
    let trimmed = raw.trim_start();
    if let Some(rest) = trimmed.strip_prefix("---") {
        if let Some(end_idx) = rest.find("\n---") {
            let fm = &rest[..end_idx];
            let body = rest[end_idx + 4..].trim().to_string();
            let mut name = fallback_name.to_string();
            let mut desc = String::new();
            let fm_lines: Vec<&str> = fm.lines().collect();
            let mut i = 0;
            while i < fm_lines.len() {
                let line = fm_lines[i];
                if let Some((k, v)) = line.split_once(':') {
                    let key = k.trim().to_lowercase();
                    let raw_val = v.trim();
                    let val = if matches!(raw_val, "|" | ">" | "|-" | ">-" | "|+" | ">+") {
                        // Collect indented YAML block scalar lines
                        let mut parts = Vec::new();
                        let mut j = i + 1;
                        while j < fm_lines.len() {
                            let next = fm_lines[j];
                            if next.starts_with(' ') || next.starts_with('\t') {
                                let t = next.trim();
                                if !t.is_empty() {
                                    parts.push(t);
                                }
                                j += 1;
                            } else {
                                break;
                            }
                        }
                        i = j.saturating_sub(1);
                        parts.join(" ")
                    } else {
                        raw_val.trim_matches('"').trim_matches('\'').to_string()
                    };
                    if key == "name" && !val.is_empty() {
                        name = val;
                    } else if key == "description" && !val.is_empty() {
                        desc = val;
                    }
                }
                i += 1;
            }
            return (name, desc, body);
        }
    }
    let first_line = raw
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim()
        .trim_start_matches('#')
        .trim()
        .chars()
        .take(60)
        .collect();
    (fallback_name.to_string(), first_line, raw.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_nested_skill_md_in_agents_dir() {
        let dir = std::env::temp_dir().join(format!("fastness_sk_{}", uuid::Uuid::new_v4()));
        let nested = dir.join(".agents").join("skills").join("demo-skill");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(
            nested.join("SKILL.md"),
            "---\nname: demo-skill\ndescription: A demo skill\n---\n# Body\nDo demo.",
        )
        .unwrap();

        let skills = discover_skills(&dir);
        let found = skills.iter().find(|s| s.name == "demo-skill").unwrap();
        assert!(found.is_local);
        assert_eq!(found.description, "A demo skill");
        assert!(found.body.contains("Do demo."));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
