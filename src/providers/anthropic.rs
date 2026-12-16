//! Native Anthropic Messages API provider over Keep-Alive PQ-TLS:
//! - Vision base64 JPEG blocks
//! - Native `tool_use` / `tool_result`
//! - Ephemeral prompt caching on system prompt & tools for faster repeat turns.

use crate::providers::{ModelTurn, ResolvedBackend, ToolResultMsg, TurnFrame, VisionModelSession};
use crate::tools::{SYSTEM_PROMPT, ToolCall, anthropic_tools, extract_fallback_tool_calls};
use crate::transport::HttpClient;
use base64::Engine;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

const MAX_HISTORY_MSGS: usize = 20;

pub struct AnthropicSession {
    resolved: ResolvedBackend,
    client: HttpClient,
    messages: Vec<Value>,
}

impl AnthropicSession {
    pub fn new(resolved: ResolvedBackend, local_only: bool) -> Self {
        Self {
            resolved,
            client: HttpClient::new(local_only),
            messages: Vec::new(),
        }
    }

    fn strip_older_images(&mut self) {
        let mut seen = false;
        for msg in self.messages.iter_mut().rev() {
            let Some(blocks) = msg.get_mut("content").and_then(Value::as_array_mut) else {
                continue;
            };
            let has_img = blocks.iter().any(|b| b["type"] == "image");
            if !has_img {
                continue;
            }
            if !seen {
                seen = true;
            } else {
                blocks.retain(|b| b["type"] != "image");
                blocks.push(json!({"type": "text", "text": "[earlier screen frame omitted]"}));
            }
        }
        if self.messages.len() > MAX_HISTORY_MSGS {
            let drop_n = self.messages.len() - MAX_HISTORY_MSGS;
            self.messages.drain(..drop_n);
            // Anthropic requires conversation to start with a user message.
            while self
                .messages
                .first()
                .is_some_and(|m| m["role"].as_str() != Some("user"))
            {
                self.messages.remove(0);
            }
        }
    }
}

impl VisionModelSession for AnthropicSession {
    fn label(&self) -> &str {
        &self.resolved.label
    }

    fn step(
        &mut self,
        user_text: Option<&str>,
        frame: Option<&TurnFrame>,
        tool_results: &[ToolResultMsg],
        on_token: &mut dyn FnMut(&str),
    ) -> Result<ModelTurn, String> {
        let mut content: Vec<Value> = Vec::new();
        for tr in tool_results {
            content.push(json!({
                "type": "tool_result",
                "tool_use_id": tr.id,
                "content": tr.output.to_string(),
            }));
        }
        if let Some(f) = frame {
            let b64 = base64::engine::general_purpose::STANDARD.encode(&f.jpeg);
            content.push(json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": b64,
                }
            }));
        }
        let mut txt = String::new();
        if let Some(t) = user_text {
            txt.push_str(t);
        }
        if let Some(f) = frame {
            if !txt.is_empty() {
                txt.push_str("\n\n");
            }
            txt.push_str(&format!("Current screen ({}x{} JPEG).", f.width, f.height));
            if let Some(act) = &f.activity_log {
                txt.push('\n');
                txt.push_str(act);
            }
            if let Some(g) = &f.grounding_text {
                txt.push('\n');
                txt.push_str(g);
            }
        }
        if !txt.is_empty() {
            content.push(json!({"type": "text", "text": txt}));
        }
        if !content.is_empty() {
            self.messages.push(json!({"role": "user", "content": content}));
        }

        self.strip_older_images();

        let body = json!({
            "model": self.resolved.model,
            "max_tokens": 640,
            "temperature": 0.1,
            "system": [{
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"}
            }],
            "tools": anthropic_tools(),
            "messages": self.messages,
        });

        let api_key = self
            .resolved
            .api_key
            .as_deref()
            .ok_or("ANTHROPIC_API_KEY missing")?;
        let headers = [
            ("x-api-key", api_key),
            ("anthropic-version", "2023-06-01"),
        ];

        let t0 = Instant::now();
        let (status, raw) = self.client.post_json(
            &self.resolved.endpoint,
            &headers,
            &body.to_string(),
            Duration::from_secs(45),
        )?;
        let latency_ms = t0.elapsed().as_millis();
        if !(200..300).contains(&status) {
            return Err(format!(
                "HTTP {status} from {}: {}",
                self.resolved.label,
                raw.chars().take(320).collect::<String>()
            ));
        }

        let parsed: Value =
            serde_json::from_str(&raw).map_err(|e| format!("bad JSON from Anthropic: {e}"))?;
        let blocks = parsed["content"].as_array().cloned().unwrap_or_default();

        let mut text_parts = Vec::new();
        let mut tool_calls = Vec::new();
        for b in &blocks {
            match b["type"].as_str().unwrap_or("") {
                "text" => {
                    if let Some(s) = b["text"].as_str() {
                        text_parts.push(s.to_string());
                    }
                }
                "tool_use" => {
                    let id = b["id"].as_str().unwrap_or("tu").to_string();
                    let name = b["name"].as_str().unwrap_or("").to_string();
                    let args = b["input"].clone();
                    if !name.is_empty() {
                        tool_calls.push(ToolCall { id, name, args });
                    }
                }
                _ => {}
            }
        }

        let text = text_parts.join("\n");
        if !text.is_empty() {
            on_token(&text);
        }
        if tool_calls.is_empty() && !text.is_empty() {
            tool_calls = extract_fallback_tool_calls(&text);
        }

        self.messages
            .push(json!({"role": "assistant", "content": blocks}));

        Ok(ModelTurn {
            text,
            tool_calls,
            latency_ms,
        })
    }
}
