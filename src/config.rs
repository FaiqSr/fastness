use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub default_model: Option<String>,
}

impl ProviderConfig {
    pub fn resolved_api_key(&self) -> String {
        if !self.api_key.trim().is_empty() {
            return self.api_key.clone();
        }
        if let Some(env_name) = &self.api_key_env {
            if let Ok(v) = std::env::var(env_name) {
                if !v.trim().is_empty() {
                    return v;
                }
            }
        }
        String::new()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    pub base_url: Option<String>,
    pub api_key_env: Option<String>,
    pub api_key: Option<String>,
    pub model: String,
    #[serde(default = "default_max_context")]
    pub max_context_tokens: usize,
    #[serde(default)]
    pub input_cost_per_1m: f64,
    #[serde(default)]
    pub output_cost_per_1m: f64,
    #[serde(default)]
    pub cached_cost_per_1m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    /// Local stdio transport command
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Remote Streamable HTTP / SSE transport URL
    pub url: Option<String>,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModeConfig {
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub read_only: bool,
    #[serde(default)]
    pub preload_tools: Vec<String>,
    #[serde(default)]
    pub block_tools: Vec<String>,
    #[serde(default)]
    pub color: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    #[serde(default = "default_base_url")]
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default)]
    pub active_profile: Option<String>,
    #[serde(default)]
    pub active_provider: Option<String>,
    #[serde(default = "default_max_context")]
    pub max_context_tokens: usize,
    #[serde(default = "default_compact_ratio")]
    pub compact_threshold_ratio: f32,
    #[serde(default = "default_lazy_unload_turns")]
    pub lazy_unload_turns: usize,
    #[serde(default)]
    pub auto_copy_on_select: bool,
    #[serde(default = "default_spill_threshold")]
    pub spill_threshold_chars: usize,
    #[serde(default = "default_max_steps")]
    pub max_steps_per_turn: usize,
    #[serde(default)]
    pub searxng_url: Option<String>,
    #[serde(default)]
    pub chrome_path: Option<String>,
    #[serde(default)]
    pub input_cost_per_1m: f64,
    #[serde(default)]
    pub output_cost_per_1m: f64,
    #[serde(default)]
    pub cached_cost_per_1m: f64,
    /// Optional model generation settings (omitted from API request when None)
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub profiles: BTreeMap<String, ModelProfile>,
    #[serde(default)]
    pub providers: BTreeMap<String, ProviderConfig>,
    #[serde(default)]
    pub mcp_servers: BTreeMap<String, McpServerConfig>,
    #[serde(default)]
    pub modes: BTreeMap<String, ModeConfig>,
}

fn default_base_url() -> String {
    "https://openrouter.ai/api/v1".to_string()
}

fn default_model() -> String {
    "openai/gpt-4o-mini".to_string()
}

fn default_max_context() -> usize {
    128_000
}

fn default_compact_ratio() -> f32 {
    0.75
}

fn default_lazy_unload_turns() -> usize {
    4
}

fn default_spill_threshold() -> usize {
    6_000
}

fn default_max_steps() -> usize {
    25
}

impl Default for Config {
    fn default() -> Self {
        Self {
            base_url: default_base_url(),
            api_key: String::new(),
            model: default_model(),
            active_profile: None,
            active_provider: None,
            max_context_tokens: default_max_context(),
            compact_threshold_ratio: default_compact_ratio(),
            lazy_unload_turns: default_lazy_unload_turns(),
            auto_copy_on_select: false,
            spill_threshold_chars: default_spill_threshold(),
            max_steps_per_turn: default_max_steps(),
            searxng_url: None,
            chrome_path: None,
            input_cost_per_1m: 0.0,
            output_cost_per_1m: 0.0,
            cached_cost_per_1m: 0.0,
            temperature: None,
            top_p: None,
            max_tokens: None,
            reasoning_effort: None,
            profiles: BTreeMap::new(),
            providers: BTreeMap::new(),
            mcp_servers: BTreeMap::new(),
            modes: BTreeMap::new(),
        }
    }
}

impl Config {
    pub fn default_config_path() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("fastness")
            .join("config.toml")
    }

    pub fn data_dir() -> PathBuf {
        dirs::data_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("fastness")
    }

    pub fn sessions_dir() -> PathBuf {
        Self::data_dir().join("sessions")
    }

    pub fn spills_dir() -> PathBuf {
        Self::data_dir().join("spills")
    }

    pub fn artifacts_dir() -> PathBuf {
        Self::data_dir().join("artifacts")
    }

    pub fn load(
        config_path: Option<&Path>,
        cli_model: Option<&str>,
        cli_base_url: Option<&str>,
    ) -> Result<Self> {
        let path = config_path
            .map(PathBuf::from)
            .unwrap_or_else(Self::default_config_path);

        let mut cfg = if path.exists() {
            let raw = std::fs::read_to_string(&path)
                .with_context(|| format!("failed reading config at {}", path.display()))?;
            toml::from_str::<Config>(&raw)
                .with_context(|| format!("failed parsing TOML config at {}", path.display()))?
        } else {
            Config::default()
        };

        // Environment variable overrides
        if let Ok(key) = std::env::var("OPENAI_API_KEY") {
            if !key.trim().is_empty() {
                cfg.api_key = key;
            }
        }
        if let Ok(url) = std::env::var("OPENAI_BASE_URL") {
            if !url.trim().is_empty() {
                cfg.base_url = url.trim_end_matches('/').to_string();
            }
        }
        if let Ok(model) = std::env::var("FASTNESS_MODEL") {
            if !model.trim().is_empty() {
                cfg.model = model;
            }
        }
        if let Ok(sx) = std::env::var("FASTNESS_SEARXNG_URL") {
            if !sx.trim().is_empty() {
                cfg.searxng_url = Some(sx.trim_end_matches('/').to_string());
            }
        }
        if let Ok(cp) = std::env::var("FASTNESS_CHROME_PATH") {
            if !cp.trim().is_empty() {
                cfg.chrome_path = Some(cp);
            }
        }

        // Apply active provider / profile if configured
        if let Some(prov_name) = cfg.active_provider.clone() {
            let _ = cfg.apply_provider(&prov_name);
        }
        if let Some(prof_name) = cfg.active_profile.clone() {
            let _ = cfg.apply_profile(&prof_name);
        }

        // CLI overrides take highest precedence
        if let Some(url) = cli_base_url {
            cfg.base_url = url.trim_end_matches('/').to_string();
        }
        if let Some(model) = cli_model {
            cfg.model = model.to_string();
        }

        Ok(cfg)
    }

    pub fn apply_provider(&mut self, name: &str) -> Result<()> {
        let prov = self
            .providers
            .get(name)
            .cloned()
            .with_context(|| format!("unknown provider '{name}'"))?;
        self.base_url = prov.base_url.trim_end_matches('/').to_string();
        let key = prov.resolved_api_key();
        if !key.is_empty() || self.base_url.contains("localhost") || self.base_url.contains("127.0.0.1") {
            self.api_key = key;
        }
        if let Some(m) = prov.default_model {
            if !m.trim().is_empty() {
                self.model = m;
            }
        }
        self.active_provider = Some(name.to_string());
        self.active_profile = None;
        Ok(())
    }

    pub fn apply_profile(&mut self, name: &str) -> Result<()> {
        let prof = self
            .profiles
            .get(name)
            .cloned()
            .with_context(|| format!("unknown profile '{name}'"))?;
        self.model = prof.model;
        if let Some(url) = prof.base_url {
            self.base_url = url.trim_end_matches('/').to_string();
        }
        if let Some(key) = prof.api_key {
            if !key.is_empty() {
                self.api_key = key;
            }
        } else if let Some(env_name) = prof.api_key_env {
            if let Ok(val) = std::env::var(&env_name) {
                self.api_key = val;
            }
        }
        self.max_context_tokens = prof.max_context_tokens;
        self.input_cost_per_1m = prof.input_cost_per_1m;
        self.output_cost_per_1m = prof.output_cost_per_1m;
        self.cached_cost_per_1m = prof.cached_cost_per_1m;
        self.active_profile = Some(name.to_string());
        Ok(())
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let raw = toml::to_string_pretty(self)?;
        std::fs::write(path, raw)?;
        Ok(())
    }

    pub fn reload_modes_from_path(path: &Path) -> Result<BTreeMap<String, ModeConfig>> {
        if !path.exists() {
            return Ok(BTreeMap::new());
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed reading config at {}", path.display()))?;
        let parsed: Config = toml::from_str(&raw)
            .with_context(|| format!("failed parsing TOML config at {}", path.display()))?;
        Ok(parsed.modes)
    }

    pub fn needs_setup(&self) -> bool {
        // Allow localhost / ollama / lm-studio without an API key
        let is_local = self.base_url.contains("localhost") || self.base_url.contains("127.0.0.1");
        self.api_key.trim().is_empty() && !is_local
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_config_with_mcp_and_profiles() {
        let raw = r#"
base_url = "https://openrouter.ai/api/v1"
model = "openai/gpt-4o-mini"
lazy_unload_turns = 3

[profiles.fast]
model = "openai/gpt-4o-mini"
input_cost_per_1m = 0.15
output_cost_per_1m = 0.60

[mcp_servers.fs]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]

[mcp_servers.remote]
url = "http://localhost:8080/mcp"
headers = { Authorization = "Bearer test" }
"#;
        let cfg: Config = toml::from_str(raw).unwrap();
        assert_eq!(cfg.lazy_unload_turns, 3);
        assert!(cfg.profiles.contains_key("fast"));
        assert_eq!(cfg.mcp_servers.len(), 2);
        assert_eq!(cfg.mcp_servers["fs"].command.as_deref(), Some("npx"));
        assert_eq!(
            cfg.mcp_servers["remote"].url.as_deref(),
            Some("http://localhost:8080/mcp")
        );
    }

    #[test]
    fn parse_config_with_modes() {
        let raw = r#"
[modes.review]
description = "Strict read-only code reviewer"
prompt = "Review diffs for bugs and security issues."
read_only = true
preload_tools = ["git_info", "search_files"]
block_tools = ["write_file", "edit_file"]
color = "warn"
"#;
        let cfg: Config = toml::from_str(raw).unwrap();
        assert_eq!(cfg.modes.len(), 1);
        let m = &cfg.modes["review"];
        assert_eq!(m.description, "Strict read-only code reviewer");
        assert!(m.read_only);
        assert_eq!(m.preload_tools, vec!["git_info", "search_files"]);
        assert_eq!(m.block_tools, vec!["write_file", "edit_file"]);
        assert_eq!(m.color.as_deref(), Some("warn"));

        let roundtrip: Config = toml::from_str(&toml::to_string_pretty(&cfg).unwrap()).unwrap();
        assert_eq!(roundtrip.modes["review"].description, m.description);
    }
}
