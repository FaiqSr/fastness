use crate::config::McpServerConfig;
use crate::types::{McpServerStatus, ToolSchema};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::Mutex;

#[derive(Debug, Clone)]
pub struct McpToolMeta {
    pub server_name: String,
    pub remote_name: String,
    pub full_name: String,
    pub hint: String,
    pub schema: ToolSchema,
}

enum Transport {
    Stdio {
        _child: Child,
        stdin: ChildStdin,
        stdout: BufReader<ChildStdout>,
    },
    Http {
        client: reqwest::Client,
        url: String,
        headers: BTreeMap<String, String>,
        session_id: Option<String>,
    },
}

struct McpConnection {
    name: String,
    transport_label: String,
    transport: Transport,
    next_id: AtomicU64,
}

impl McpConnection {
    async fn connect(name: &str, cfg: &McpServerConfig) -> Result<Self> {
        let mut conn = if let Some(url) = &cfg.url {
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(20))
                .build()?;
            Self {
                name: name.to_string(),
                transport_label: "http".to_string(),
                transport: Transport::Http {
                    client,
                    url: url.clone(),
                    headers: cfg.headers.clone(),
                    session_id: None,
                },
                next_id: AtomicU64::new(1),
            }
        } else if let Some(cmd) = &cfg.command {
            let mut command = tokio::process::Command::new(cmd);
            command
                .args(&cfg.args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            for (k, v) in &cfg.env {
                command.env(k, v);
            }
            let mut child = command
                .spawn()
                .with_context(|| format!("failed spawning MCP server '{name}' ({cmd})"))?;
            let stdin = child.stdin.take().context("missing stdin")?;
            let stdout = child.stdout.take().context("missing stdout")?;
            Self {
                name: name.to_string(),
                transport_label: "stdio".to_string(),
                transport: Transport::Stdio {
                    _child: child,
                    stdin,
                    stdout: BufReader::new(stdout),
                },
                next_id: AtomicU64::new(1),
            }
        } else {
            anyhow::bail!("MCP server '{name}' needs either `command` (stdio) or `url` (http)");
        };

        // Handshake
        let _ = conn
            .request(
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": { "name": "fastness", "version": env!("CARGO_PKG_VERSION") }
                }),
            )
            .await?;

        let _ = conn.notify("notifications/initialized", json!({})).await;
        Ok(conn)
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });

        match &mut self.transport {
            Transport::Stdio { stdin, stdout, .. } => {
                let mut line = serde_json::to_string(&payload)?;
                line.push('\n');
                stdin.write_all(line.as_bytes()).await?;
                stdin.flush().await?;

                let mut resp_line = String::new();
                let n = tokio::time::timeout(
                    Duration::from_secs(20),
                    stdout.read_line(&mut resp_line),
                )
                .await
                .with_context(|| format!("MCP '{method}' timed out"))??;
                if n == 0 {
                    anyhow::bail!("MCP server '{}' closed stdout", self.name);
                }
                let val: Value = serde_json::from_str(resp_line.trim())
                    .context("invalid JSON-RPC response from stdio MCP")?;
                if let Some(err) = val.get("error") {
                    anyhow::bail!("MCP error: {err}");
                }
                Ok(val.get("result").cloned().unwrap_or(Value::Null))
            }
            Transport::Http {
                client,
                url,
                headers,
                session_id,
            } => {
                let mut req = client
                    .post(url.as_str())
                    .header("Content-Type", "application/json")
                    .header("Accept", "application/json, text/event-stream")
                    .json(&payload);
                for (k, v) in headers.iter() {
                    req = req.header(k.as_str(), v.as_str());
                }
                if let Some(sid) = session_id.as_deref() {
                    req = req.header("Mcp-Session-Id", sid);
                }
                let resp = req.send().await?;
                if let Some(sid) = resp
                    .headers()
                    .get("mcp-session-id")
                    .and_then(|v| v.to_str().ok())
                {
                    *session_id = Some(sid.to_string());
                }
                let content_type = resp
                    .headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let status = resp.status();
                let body = resp.text().await?;
                if !status.is_success() {
                    anyhow::bail!("MCP HTTP {status}: {body}");
                }

                let json_str = if content_type.contains("text/event-stream") {
                    body.lines()
                        .filter_map(|l| l.strip_prefix("data:"))
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty() && *s != "[DONE]")
                        .last()
                        .unwrap_or("{}")
                        .to_string()
                } else {
                    body
                };
                let val: Value = serde_json::from_str(&json_str)
                    .context("invalid JSON-RPC response from HTTP MCP")?;
                if let Some(err) = val.get("error") {
                    anyhow::bail!("MCP error: {err}");
                }
                Ok(val.get("result").cloned().unwrap_or(Value::Null))
            }
        }
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        match &mut self.transport {
            Transport::Stdio { stdin, .. } => {
                let mut line = serde_json::to_string(&payload)?;
                line.push('\n');
                stdin.write_all(line.as_bytes()).await?;
                stdin.flush().await?;
                Ok(())
            }
            Transport::Http {
                client,
                url,
                headers,
                session_id,
            } => {
                let mut req = client
                    .post(url.as_str())
                    .header("Content-Type", "application/json")
                    .json(&payload);
                for (k, v) in headers.iter() {
                    req = req.header(k.as_str(), v.as_str());
                }
                if let Some(sid) = session_id.as_deref() {
                    req = req.header("Mcp-Session-Id", sid);
                }
                let _ = req.send().await;
                Ok(())
            }
        }
    }

    async fn list_tools(&mut self) -> Result<Vec<McpToolMeta>> {
        let res = self.request("tools/list", json!({})).await?;
        let arr = res
            .get("tools")
            .and_then(|t| t.as_array())
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::new();
        for item in arr {
            let Some(remote_name) = item.get("name").and_then(|x| x.as_str()) else {
                continue;
            };
            let description = item
                .get("description")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let hint: String = description.lines().next().unwrap_or("").chars().take(48).collect();
            let parameters = item
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            let full_name = format!("mcp__{}__{}", self.name, remote_name);
            out.push(McpToolMeta {
                server_name: self.name.clone(),
                remote_name: remote_name.to_string(),
                full_name: full_name.clone(),
                hint,
                schema: ToolSchema {
                    name: full_name,
                    description,
                    parameters,
                },
            });
        }
        Ok(out)
    }

    async fn call_tool(&mut self, remote_name: &str, args: Value) -> Result<String> {
        let res = self
            .request(
                "tools/call",
                json!({
                    "name": remote_name,
                    "arguments": args,
                }),
            )
            .await?;

        if let Some(content) = res.get("content").and_then(|c| c.as_array()) {
            let mut parts = Vec::new();
            for item in content {
                if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    parts.push(t.to_string());
                } else {
                    parts.push(item.to_string());
                }
            }
            return Ok(parts.join("\n"));
        }
        Ok(serde_json::to_string_pretty(&res).unwrap_or_default())
    }
}

#[derive(Default)]
pub struct McpManager {
    connections: BTreeMap<String, Arc<Mutex<McpConnection>>>,
    pub statuses: Vec<McpServerStatus>,
    pub tools: Vec<McpToolMeta>,
}

impl McpManager {
    pub fn disconnect(&mut self, name: &str) -> bool {
        let had_conn = self.connections.remove(name).is_some();
        self.tools.retain(|t| t.server_name != name);
        let mut found_status = false;
        for s in &mut self.statuses {
            if s.name == name {
                s.tool_count = 0;
                s.error = Some("disconnected".to_string());
                found_status = true;
            }
        }
        had_conn || found_status
    }

    pub async fn connect_one(&mut self, name: &str, cfg: &McpServerConfig) {
        self.connections.remove(name);
        self.tools.retain(|t| t.server_name != name);
        self.statuses.retain(|s| s.name != name);

        let transport_label = if cfg.url.is_some() { "http" } else { "stdio" };
        let connect_res = tokio::time::timeout(
            Duration::from_secs(12),
            McpConnection::connect(name, cfg),
        )
        .await;

        match connect_res {
            Ok(Ok(mut conn)) => match conn.list_tools().await {
                Ok(tools) => {
                    let count = tools.len();
                    let label = conn.transport_label.clone();
                    self.tools.extend(tools);
                    self.statuses.push(McpServerStatus {
                        name: name.to_string(),
                        transport: label,
                        tool_count: count,
                        error: None,
                    });
                    self.connections
                        .insert(name.to_string(), Arc::new(Mutex::new(conn)));
                }
                Err(e) => {
                    self.statuses.push(McpServerStatus {
                        name: name.to_string(),
                        transport: transport_label.to_string(),
                        tool_count: 0,
                        error: Some(format!("tools/list: {e}")),
                    });
                }
            },
            Ok(Err(e)) => {
                self.statuses.push(McpServerStatus {
                    name: name.to_string(),
                    transport: transport_label.to_string(),
                    tool_count: 0,
                    error: Some(e.to_string()),
                });
            }
            Err(_) => {
                self.statuses.push(McpServerStatus {
                    name: name.to_string(),
                    transport: transport_label.to_string(),
                    tool_count: 0,
                    error: Some("connection timed out".to_string()),
                });
            }
        }
        self.statuses.sort_by(|a, b| a.name.cmp(&b.name));
    }

    pub async fn connect_all(servers: &BTreeMap<String, McpServerConfig>) -> Self {
        let mut mgr = Self::default();
        for (name, cfg) in servers {
            let transport_label = if cfg.url.is_some() { "http" } else { "stdio" };
            let connect_res = tokio::time::timeout(
                Duration::from_secs(12),
                McpConnection::connect(name, cfg),
            )
            .await;

            match connect_res {
                Ok(Ok(mut conn)) => match conn.list_tools().await {
                    Ok(tools) => {
                        let count = tools.len();
                        let label = conn.transport_label.clone();
                        mgr.tools.extend(tools);
                        mgr.statuses.push(McpServerStatus {
                            name: name.clone(),
                            transport: label,
                            tool_count: count,
                            error: None,
                        });
                        mgr.connections
                            .insert(name.clone(), Arc::new(Mutex::new(conn)));
                    }
                    Err(e) => {
                        mgr.statuses.push(McpServerStatus {
                            name: name.clone(),
                            transport: transport_label.to_string(),
                            tool_count: 0,
                            error: Some(format!("tools/list: {e}")),
                        });
                    }
                },
                Ok(Err(e)) => {
                    mgr.statuses.push(McpServerStatus {
                        name: name.clone(),
                        transport: transport_label.to_string(),
                        tool_count: 0,
                        error: Some(e.to_string()),
                    });
                }
                Err(_) => {
                    mgr.statuses.push(McpServerStatus {
                        name: name.clone(),
                        transport: transport_label.to_string(),
                        tool_count: 0,
                        error: Some("connection timed out".to_string()),
                    });
                }
            }
        }
        mgr
    }

    pub async fn call(&self, server_name: &str, remote_name: &str, args: Value) -> Result<String> {
        let conn = self
            .connections
            .get(server_name)
            .with_context(|| format!("MCP server '{server_name}' not connected"))?
            .clone();
        let mut guard = conn.lock().await;
        guard.call_tool(remote_name, args).await
    }
}
