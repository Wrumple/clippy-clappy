//! Universal OpenAI-compatible Chat Completions session over Keep-Alive PQ-TLS / loopback HTTP.
//!
//! Works with:
//! - Ollama (`/v1/chat/completions`)
//! - llama.cpp / `llama-server`
//! - LM Studio
//! - vLLM / SGLang
//! - OpenAI (`gpt-5.4`, `gpt-5.4-mini`, `gpt-4.1`, etc.)
//! - OpenRouter
//! - Any `--endpoint`
//!
//! Automatically falls back to prompt-based JSON tool extraction if a local server returns 400
//! on the `tools` parameter or emits plain-text JSON tool blocks.

use crate::providers::{ModelTurn, ResolvedBackend, ToolResultMsg, TurnFrame, VisionModelSession};
use crate::tools::{
    LOCAL_FALLBACK_HINT, SYSTEM_PROMPT, ToolCall, extract_fallback_tool_calls, openai_tools,
};
use crate::transport::HttpClient;
use base64::Engine;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

const MAX_HISTORY_MSGS: usize = 22;

pub struct OpenAiCompatSession {
    resolved: ResolvedBackend,
    client: HttpClient,
    messages: Vec<Value>,
    send_tools_param: bool,
}

impl OpenAiCompatSession {
    pub fn new(resolved: ResolvedBackend, local_only: bool) -> Self {
        let sys = if resolved.is_local {
            format!("{SYSTEM_PROMPT}\n{LOCAL_FALLBACK_HINT}")
        } else {
            SYSTEM_PROMPT.to_string()
        };
        Self {
            resolved,
            client: HttpClient::new(local_only),
            messages: vec![json!({"role": "system", "content": sys})],
            send_tools_param: true,
        }
    }

    fn trim_history(&mut self) {
        if self.messages.len() <= MAX_HISTORY_MSGS {
            return;
        }
        // Keep system message [0] + latest messages; strip old base64 images from older turns to keep
        // KV-cache and local VRAM fast.
        let keep_from = self.messages.len().saturating_sub(MAX_HISTORY_MSGS - 1);
        let mut trimmed = Vec::with_capacity(MAX_HISTORY_MSGS);
        trimmed.push(self.messages[0].clone());
        trimmed.extend(self.messages[keep_from..].iter().cloned());
        self.messages = trimmed;
    }

    fn strip_older_images(&mut self) {
        // Keep only the single newest image in conversation history so local VLMs stay blazing fast!
        let mut seen_image = false;
        for msg in self.messages.iter_mut().rev() {
            let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) else {
                continue;
            };
            let has_img = parts.iter().any(|p| p["type"] == "image_url");
            if !has_img {
                continue;
            }
            if !seen_image {
                seen_image = true;
            } else {
                parts.retain(|p| p["type"] != "image_url");
                parts.push(json!({"type": "text", "text": "[earlier screen frame omitted]"}));
            }
        }
    }

    fn build_request_body(&self) -> Value {
        let mut body = json!({
            "model": self.resolved.model,
            "messages": self.messages,
            "temperature": 0.1,
            "max_tokens": 512,
        });
        if self.send_tools_param {
            body["tools"] = openai_tools();
            body["tool_choice"] = json!("auto");
        }
        body
    }
}

impl VisionModelSession for OpenAiCompatSession {
    fn label(&self) -> &str {
        &self.resolved.label
    }

    fn step(
        &mut self,
        user_text: Option<&str>,
        frame: Option<&TurnFrame>,
        tool_results: &[ToolResultMsg],
    ) -> Result<ModelTurn, String> {
        for tr in tool_results {
            if self.send_tools_param && !tr.id.starts_with("fallback-") {
                self.messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tr.id,
                    "name": tr.name,
                    "content": tr.output.to_string(),
                }));
            } else {
                self.messages.push(json!({
                    "role": "user",
                    "content": format!("Tool `{}` result: {}", tr.name, tr.output),
                }));
            }
        }

        if user_text.is_some() || frame.is_some() {
            let mut parts: Vec<Value> = Vec::new();
            let mut text_block = String::new();
            if let Some(t) = user_text {
                text_block.push_str(t);
            }
            if let Some(f) = frame {
                if !text_block.is_empty() {
                    text_block.push_str("\n\n");
                }
                text_block.push_str(&format!("Current screen ({}x{} JPEG).", f.width, f.height));
                if let Some(g) = &f.grounding_text {
                    text_block.push('\n');
                    text_block.push_str(g);
                }
            }
            if !text_block.is_empty() {
                parts.push(json!({"type": "text", "text": text_block}));
            }
            if let Some(f) = frame {
                let b64 = base64::engine::general_purpose::STANDARD.encode(&f.jpeg);
                parts.push(json!({
                    "type": "image_url",
                    "image_url": {
                        "url": format!("data:image/jpeg;base64,{b64}"),
                        "detail": "high"
                    }
                }));
            }
            self.messages.push(json!({"role": "user", "content": parts}));
        }

        self.trim_history();
        self.strip_older_images();

        let mut headers: Vec<(&str, String)> = Vec::new();
        if let Some(key) = &self.resolved.api_key {
            headers.push(("Authorization", format!("Bearer {key}")));
        }
        if self.resolved.endpoint.contains("openrouter.ai") {
            headers.push(("HTTP-Referer", "https://github.com/tutlouise/clippy-clappy".into()));
            headers.push(("X-Title", "Clippy Clappy".into()));
        }
        let hdr_refs: Vec<(&str, &str)> = headers.iter().map(|(k, v)| (*k, v.as_str())).collect();

        let t0 = Instant::now();
        let timeout = if self.resolved.is_local {
            Duration::from_secs(90)
        } else {
            Duration::from_secs(45)
        };
        let mut resp = self.client.post_json(
            &self.resolved.endpoint,
            &hdr_refs,
            &self.build_request_body().to_string(),
            timeout,
        )?;

        // If a local server rejects `tools` with 400/422, seamlessly retry in prompt-JSON mode.
        if (resp.0 == 400 || resp.0 == 422) && self.send_tools_param && self.resolved.is_local {
            self.send_tools_param = false;
            resp = self.client.post_json(
                &self.resolved.endpoint,
                &hdr_refs,
                &self.build_request_body().to_string(),
                timeout,
            )?;
        }

        let latency_ms = t0.elapsed().as_millis();
        if !(200..300).contains(&resp.0) {
            return Err(format!(
                "HTTP {} from {}: {}",
                resp.0,
                self.resolved.label,
                resp.1.chars().take(320).collect::<String>()
            ));
        }

        let parsed: Value =
            serde_json::from_str(&resp.1).map_err(|e| format!("bad JSON from model: {e}"))?;
        let msg = parsed["choices"][0]["message"].clone();
        if msg.is_null() {
            return Err(format!(
                "missing choices[0].message in response: {}",
                resp.1.chars().take(240).collect::<String>()
            ));
        }

        let text = match &msg["content"] {
            Value::String(s) => s.clone(),
            Value::Array(arr) => arr
                .iter()
                .filter_map(|p| p["text"].as_str())
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };

        let mut tool_calls = Vec::new();
        if let Some(arr) = msg["tool_calls"].as_array() {
            for (i, tc) in arr.iter().enumerate() {
                let id = tc["id"]
                    .as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call-{i}"));
                let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                let args = match &tc["function"]["arguments"] {
                    Value::String(s) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
                    other => other.clone(),
                };
                if !name.is_empty() {
                    tool_calls.push(ToolCall { id, name, args });
                }
            }
        }

        // Local VLM fallback: extract JSON / <tool_call> blocks when native tool_calls is empty.
        if tool_calls.is_empty() && !text.is_empty() {
            tool_calls = extract_fallback_tool_calls(&text);
        }

        self.messages.push(msg);

        Ok(ModelTurn {
            text,
            tool_calls,
            latency_ms,
        })
    }
}
