//! Universal OpenAI-compatible Chat Completions session over Keep-Alive PQ-TLS / loopback HTTP
//! with real-time SSE streaming (`stream: true`).
//!
//! Works with Ollama, llama.cpp (`llama-server`), LM Studio, vLLM, SGLang, OpenAI, OpenRouter,
//! and any custom `--endpoint`. Automatically falls back to non-SSE JSON or prompt-based JSON
//! tool extraction for local VLMs without native function-calling templates.

use crate::providers::{ModelTurn, ResolvedBackend, ToolResultMsg, TurnFrame, VisionModelSession};
use crate::tools::{
    LOCAL_FALLBACK_HINT, SYSTEM_PROMPT, ToolCall, extract_fallback_tool_calls, openai_tools,
};
use crate::transport::HttpClient;
use base64::Engine;
use serde_json::{Value, json};
use std::collections::BTreeMap;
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
        let keep_from = self.messages.len().saturating_sub(MAX_HISTORY_MSGS - 1);
        let mut trimmed = Vec::with_capacity(MAX_HISTORY_MSGS);
        trimmed.push(self.messages[0].clone());
        trimmed.extend(self.messages[keep_from..].iter().cloned());
        self.messages = trimmed;
    }

    fn strip_older_images(&mut self) {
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

    fn build_request_body(&self, stream: bool) -> Value {
        let mut body = json!({
            "model": self.resolved.model,
            "messages": self.messages,
            "temperature": 0.1,
            "max_tokens": 512,
            "stream": stream,
        });
        if self.send_tools_param {
            body["tools"] = openai_tools();
            body["tool_choice"] = json!("auto");
        }
        body
    }
}

#[derive(Default)]
struct StreamToolAccum {
    id: String,
    name: String,
    arguments: String,
}

fn apply_sse_delta(
    payload: &str,
    streamed_text: &mut String,
    streamed_tools: &mut BTreeMap<usize, StreamToolAccum>,
    on_token: &mut dyn FnMut(&str),
) {
    let Ok(v) = serde_json::from_str::<Value>(payload) else {
        return;
    };
    let delta = &v["choices"][0]["delta"];
    if let Some(s) = delta["content"].as_str()
        && !s.is_empty()
    {
        streamed_text.push_str(s);
        on_token(s);
    }
    if let Some(tcs) = delta["tool_calls"].as_array() {
        for tc in tcs {
            let idx = tc["index"].as_u64().unwrap_or(0) as usize;
            let entry = streamed_tools.entry(idx).or_default();
            if let Some(id) = tc["id"].as_str() {
                entry.id.push_str(id);
            }
            if let Some(n) = tc["function"]["name"].as_str() {
                entry.name.push_str(n);
            }
            if let Some(a) = tc["function"]["arguments"].as_str() {
                entry.arguments.push_str(a);
            }
        }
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
        on_token: &mut dyn FnMut(&str),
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
                if let Some(act) = &f.activity_log {
                    text_block.push('\n');
                    text_block.push_str(act);
                }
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

        let mut streamed_text = String::new();
        let mut streamed_tools: BTreeMap<usize, StreamToolAccum> = BTreeMap::new();

        let mut sse_res = {
            let mut on_data = |payload: &str| {
                apply_sse_delta(payload, &mut streamed_text, &mut streamed_tools, on_token);
            };
            self.client.post_json_sse(
                &self.resolved.endpoint,
                &hdr_refs,
                &self.build_request_body(true).to_string(),
                timeout,
                &mut on_data,
            )?
        };

        // If a local server rejects `tools` with 400/422, retry seamlessly in prompt-JSON mode.
        if (sse_res.0 == 400 || sse_res.0 == 422) && self.send_tools_param && self.resolved.is_local {
            self.send_tools_param = false;
            streamed_text.clear();
            streamed_tools.clear();
            let mut on_data = |payload: &str| {
                apply_sse_delta(payload, &mut streamed_text, &mut streamed_tools, on_token);
            };
            sse_res = self.client.post_json_sse(
                &self.resolved.endpoint,
                &hdr_refs,
                &self.build_request_body(true).to_string(),
                timeout,
                &mut on_data,
            )?;
        }

        let latency_ms = t0.elapsed().as_millis();
        if !(200..300).contains(&sse_res.0) {
            return Err(format!(
                "HTTP {} from {}: {}",
                sse_res.0,
                self.resolved.label,
                sse_res
                    .1
                    .unwrap_or_default()
                    .chars()
                    .take(320)
                    .collect::<String>()
            ));
        }

        // Case 1: Server returned a non-SSE full JSON body.
        if let Some(raw_json) = sse_res.1 {
            let parsed: Value =
                serde_json::from_str(&raw_json).map_err(|e| format!("bad JSON from model: {e}"))?;
            let msg = parsed["choices"][0]["message"].clone();
            if msg.is_null() {
                return Err(format!(
                    "missing choices[0].message in response: {}",
                    raw_json.chars().take(240).collect::<String>()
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
            if !text.is_empty() {
                on_token(&text);
            }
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
            if tool_calls.is_empty() && !text.is_empty() {
                tool_calls = extract_fallback_tool_calls(&text);
            }
            self.messages.push(msg);
            return Ok(ModelTurn {
                text,
                tool_calls,
                latency_ms,
            });
        }

        // Case 2: Reassemble streamed SSE response + tool calls.
        let mut tool_calls = Vec::new();
        let mut msg_tool_calls = Vec::new();
        for (idx, acc) in streamed_tools {
            if acc.name.is_empty() {
                continue;
            }
            let id = if acc.id.is_empty() {
                format!("call-{idx}")
            } else {
                acc.id
            };
            let args: Value = serde_json::from_str(&acc.arguments).unwrap_or_else(|_| json!({}));
            msg_tool_calls.push(json!({
                "id": id,
                "type": "function",
                "function": {
                    "name": acc.name,
                    "arguments": acc.arguments,
                }
            }));
            tool_calls.push(ToolCall {
                id,
                name: acc.name,
                args,
            });
        }

        if tool_calls.is_empty() && !streamed_text.is_empty() {
            tool_calls = extract_fallback_tool_calls(&streamed_text);
        }

        let mut assistant_msg = json!({
            "role": "assistant",
            "content": streamed_text,
        });
        if !msg_tool_calls.is_empty() {
            assistant_msg["tool_calls"] = Value::Array(msg_tool_calls);
        }
        self.messages.push(assistant_msg);

        Ok(ModelTurn {
            text: streamed_text,
            tool_calls,
            latency_ms,
        })
    }
}
