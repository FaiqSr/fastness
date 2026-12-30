use crate::config::Config;
use crate::types::{Message, ToolCall, ToolCallFunction, ToolSchema};
use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Duration;

#[derive(Debug, Default)]
pub struct StreamTurnResult {
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
}

#[derive(Clone)]
pub struct LlmClient {
    http: reqwest::Client,
}

impl LlmClient {
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_secs(120))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { http }
    }

    /// Fetch available model IDs from an OpenAI-compatible `{base_url}/models` endpoint.
    pub async fn fetch_models(&self, base_url: &str, api_key: &str) -> Result<Vec<String>> {
        let base = base_url.trim_end_matches('/');
        let url = format!("{base}/models");
        let mut req = self.http.get(&url).timeout(Duration::from_secs(12));
        if !api_key.trim().is_empty() {
            req = req.bearer_auth(api_key.trim());
        }
        let resp = req
            .send()
            .await
            .with_context(|| format!("failed requesting {url}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            anyhow::bail!("HTTP {status}: {}", text.chars().take(200).collect::<String>());
        }
        let v: Value = serde_json::from_str(&text)
            .with_context(|| format!("invalid JSON from {url}"))?;
        let mut ids: Vec<String> = Vec::new();
        if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(|x| x.as_str()) {
                    if !id.trim().is_empty() {
                        ids.push(id.to_string());
                    }
                }
            }
        } else if let Some(arr) = v.get("models").and_then(|d| d.as_array()) {
            for item in arr {
                if let Some(id) = item
                    .get("id")
                    .or_else(|| item.get("name"))
                    .and_then(|x| x.as_str())
                {
                    if !id.trim().is_empty() {
                        ids.push(id.to_string());
                    }
                }
            }
        }
        ids.sort();
        ids.dedup();
        Ok(ids)
    }

    pub async fn stream_chat<F, G, H>(
        &self,
        cfg: &Config,
        system_prompt: &str,
        history: &[Message],
        active_tools: &[ToolSchema],
        mut on_text_delta: F,
        mut on_reasoning_delta: G,
        mut on_tool_delta: H,
    ) -> Result<StreamTurnResult>
    where
        F: FnMut(&str),
        G: FnMut(&str),
        H: FnMut(&str, usize, &str),
    {
        let mut messages = Vec::with_capacity(history.len() + 1);
        messages.push(json!({
            "role": "system",
            "content": system_prompt,
        }));
        for msg in history {
            messages.push(msg.to_api_json());
        }

        let mut body = json!({
            "model": cfg.model,
            "messages": messages,
            "stream": true,
            "stream_options": { "include_usage": true },
        });
        if let Some(t) = cfg.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(tp) = cfg.top_p {
            body["top_p"] = json!(tp);
        }
        if let Some(mt) = cfg.max_tokens {
            body["max_tokens"] = json!(mt);
        }
        if let Some(effort) = cfg.reasoning_effort.as_deref() {
            if !effort.trim().is_empty() {
                body["reasoning_effort"] = json!(effort.trim());
            }
        }

        if !active_tools.is_empty() {
            let tools_json: Vec<Value> = active_tools.iter().map(|t| t.to_openai_json()).collect();
            body["tools"] = Value::Array(tools_json);
            body["tool_choice"] = Value::String("auto".into());
        }

        let endpoint = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
        let mut req = self.http.post(&endpoint).json(&body);
        if !cfg.api_key.trim().is_empty() {
            req = req.bearer_auth(cfg.api_key.trim());
        }

        let mut resp = req
            .send()
            .await
            .with_context(|| format!("failed connecting to {endpoint}"))?;

        // Retry once without `stream_options` if a provider rejects it (HTTP 400/422)
        if matches!(resp.status().as_u16(), 400 | 422) {
            body.as_object_mut().map(|m| m.remove("stream_options"));
            let mut retry_req = self.http.post(&endpoint).json(&body);
            if !cfg.api_key.trim().is_empty() {
                retry_req = retry_req.bearer_auth(cfg.api_key.trim());
            }
            resp = retry_req
                .send()
                .await
                .with_context(|| format!("failed connecting to {endpoint}"))?;
        }

        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            anyhow::bail!("LLM API error {status}: {err_body}");
        }

        let mut result = StreamTurnResult::default();
        let mut reasoning_buf = String::new();
        let mut in_think_tag = false;
        let mut tag_carry = String::new();
        let mut tool_acc: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut line_buf = String::new();

        let mut stream = resp.bytes_stream();
        'stream: while let Some(chunk) = stream.next().await {
            let bytes = chunk.map_err(|e| anyhow::anyhow!("error reading SSE stream: {e}"))?;
            let text = String::from_utf8_lossy(&bytes);
            line_buf.push_str(&text);

            while let Some(pos) = line_buf.find('\n') {
                let raw_line = line_buf[..pos].trim_end_matches('\r').to_string();
                line_buf.drain(..=pos);

                let Some(data) = raw_line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    break 'stream;
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else {
                    continue;
                };

                // Usage stats (if included in stream)
                if let Some(usage) = v.get("usage").and_then(|u| u.as_object()) {
                    if let Some(pt) = usage.get("prompt_tokens").and_then(|x| x.as_u64()) {
                        result.prompt_tokens = Some(pt);
                    }
                    if let Some(ct) = usage.get("completion_tokens").and_then(|x| x.as_u64()) {
                        result.completion_tokens = Some(ct);
                    }
                    if let Some(cached) = usage
                        .get("prompt_tokens_details")
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(|x| x.as_u64())
                    {
                        result.cached_tokens = Some(cached);
                    }
                }

                let Some(choice) = v
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                else {
                    continue;
                };
                let Some(delta) = choice.get("delta") else {
                    continue;
                };

                // Native reasoning fields (DeepSeek-R1, OpenRouter, etc.)
                for key in ["reasoning_content", "reasoning"] {
                    if let Some(r) = delta.get(key).and_then(|x| x.as_str()) {
                        if !r.is_empty() {
                            reasoning_buf.push_str(r);
                            on_reasoning_delta(r);
                        }
                    }
                }

                // Text content (also splits inline <think>...</think>)
                if let Some(c) = delta.get("content").and_then(|x| x.as_str()) {
                    if !c.is_empty() {
                        tag_carry.push_str(c);
                        drain_think_tags(
                            &mut tag_carry,
                            &mut in_think_tag,
                            &mut result.content,
                            &mut reasoning_buf,
                            &mut on_text_delta,
                            &mut on_reasoning_delta,
                            false,
                        );
                    }
                }

                // Streamed tool_calls
                if let Some(tcs) = delta.get("tool_calls").and_then(|x| x.as_array()) {
                    for tc in tcs {
                        let idx = tc.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                        let entry = tool_acc
                            .entry(idx)
                            .or_insert_with(|| (String::new(), String::new(), String::new()));
                        if let Some(id) = tc.get("id").and_then(|x| x.as_str()) {
                            if !id.is_empty() {
                                entry.0 = id.to_string();
                            }
                        }
                        if let Some(func) = tc.get("function") {
                            if let Some(name) = func.get("name").and_then(|x| x.as_str()) {
                                entry.1.push_str(name);
                            }
                            if let Some(args) = func.get("arguments").and_then(|x| x.as_str()) {
                                entry.2.push_str(args);
                            }
                        }
                        if !entry.1.is_empty() {
                            let tail = if entry.2.len() > 1200 {
                                let mut s = entry.2.len() - 1200;
                                while s < entry.2.len() && !entry.2.is_char_boundary(s) {
                                    s += 1;
                                }
                                &entry.2[s..]
                            } else {
                                &entry.2
                            };
                            on_tool_delta(&entry.1, entry.2.len(), tail);
                        }
                    }
                }
            }
        }

        // Flush any remaining buffered characters from tag parser
        if !tag_carry.is_empty() {
            drain_think_tags(
                &mut tag_carry,
                &mut in_think_tag,
                &mut result.content,
                &mut reasoning_buf,
                &mut on_text_delta,
                &mut on_reasoning_delta,
                true,
            );
        }

        if !reasoning_buf.is_empty() {
            result.reasoning = Some(reasoning_buf);
        }

        for (i, (id, name, args)) in tool_acc {
            if name.is_empty() {
                continue;
            }
            let call_id = if id.is_empty() {
                format!("call_{i}")
            } else {
                id
            };
            result.tool_calls.push(ToolCall {
                id: call_id,
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name,
                    arguments: if args.trim().is_empty() {
                        "{}".to_string()
                    } else {
                        args
                    },
                },
            });
        }

        Ok(result)
    }

    pub async fn generate_title(&self, cfg: &Config, first_user_msg: &str) -> Result<String> {
        let prompt: String = first_user_msg.chars().take(400).collect();
        let body = json!({
            "model": cfg.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Generate a very short 3-5 word title for this chat in the same language as the user. Output only the title, no quotes, no punctuation at the end."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": 256,
            "stream": false
        });
        let endpoint = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
        let mut req = self.http.post(&endpoint).json(&body);
        if !cfg.api_key.trim().is_empty() {
            req = req.bearer_auth(cfg.api_key.trim());
        }
        let resp = req.send().await?;
        if !resp.status().is_success() {
            anyhow::bail!("title generation failed: {}", resp.status());
        }
        let val: Value = resp.json().await?;
        let raw_content = val["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("");
        // Strip inline <think>...</think> blocks if present on reasoning models
        let stripped = if let Some(end) = raw_content.find("</think>") {
            &raw_content[end + "</think>".len()..]
        } else {
            raw_content
        };
        let raw = stripped
            .lines()
            .map(|l| l.trim())
            .find(|l| !l.is_empty())
            .unwrap_or("")
            .trim_matches('"')
            .trim_matches('\'')
            .trim_end_matches('.')
            .to_string();
        let clean: String = raw.chars().take(48).collect();
        Ok(clean)
    }

    pub async fn summarize(&self, cfg: &Config, transcript: &str) -> Result<String> {
        let body = json!({
            "model": cfg.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Summarize the conversation below into concise bullet points preserving key facts, decisions, file paths, errors, and open tasks. Output only the summary."
                },
                {
                    "role": "user",
                    "content": transcript
                }
            ],
            "stream": false
        });
        let endpoint = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
        let mut req = self.http.post(&endpoint).json(&body);
        if !cfg.api_key.trim().is_empty() {
            req = req.bearer_auth(cfg.api_key.trim());
        }
        let resp = req.send().await?;
        let status = resp.status();
        let val: Value = resp.json().await?;
        if !status.is_success() {
            anyhow::bail!("summarize failed {status}: {val}");
        }
        let text = val["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .trim()
            .to_string();
        Ok(text)
    }
}

fn drain_think_tags<F, G>(
    buf: &mut String,
    in_think: &mut bool,
    content_out: &mut String,
    reasoning_out: &mut String,
    on_text: &mut F,
    on_reasoning: &mut G,
    flush: bool,
) where
    F: FnMut(&str),
    G: FnMut(&str),
{
    loop {
        if *in_think {
            if let Some(pos) = buf.find("</think>") {
                let piece = buf[..pos].to_string();
                buf.drain(..pos + "</think>".len());
                *in_think = false;
                if !piece.is_empty() {
                    reasoning_out.push_str(&piece);
                    on_reasoning(&piece);
                }
            } else if flush {
                let piece = std::mem::take(buf);
                reasoning_out.push_str(&piece);
                on_reasoning(&piece);
                break;
            } else {
                let keep = "</think>".len() - 1;
                if buf.len() > keep {
                    let mut cut = buf.len() - keep;
                    while !buf.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    let piece = buf[..cut].to_string();
                    buf.drain(..cut);
                    reasoning_out.push_str(&piece);
                    on_reasoning(&piece);
                }
                break;
            }
        } else if let Some(pos) = buf.find("<think>") {
            let piece = buf[..pos].to_string();
            buf.drain(..pos + "<think>".len());
            *in_think = true;
            if !piece.is_empty() {
                content_out.push_str(&piece);
                on_text(&piece);
            }
        } else if flush {
            let piece = std::mem::take(buf);
            content_out.push_str(&piece);
            on_text(&piece);
            break;
        } else {
            let keep = "<think>".len() - 1;
            if buf.len() > keep {
                let mut cut = buf.len() - keep;
                while !buf.is_char_boundary(cut) {
                    cut -= 1;
                }
                let piece = buf[..cut].to_string();
                buf.drain(..cut);
                content_out.push_str(&piece);
                on_text(&piece);
            }
            break;
        }
    }
}
