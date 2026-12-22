//! Native Anthropic Messages API provider over Keep-Alive PQ-TLS:
//! - Vision base64 JPEG blocks
//! - Native `tool_use` / `tool_result`
//! - Ephemeral prompt caching on system prompt & tools for faster repeat turns.

use crate::providers::{
    ModelTurn, PlanSlot, ResolvedBackend, ToolResultMsg, TurnFrame, VisionModelSession,
    clean_planner_reply,
};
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
    pending_feedback: Vec<String>,
}

fn is_tool_result_user_msg(msg: &Value) -> bool {
    msg["role"].as_str() == Some("user")
        && msg["content"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|b| b["type"].as_str() == Some("tool_result")))
}

impl AnthropicSession {
    pub fn new(resolved: ResolvedBackend, local_only: bool) -> Self {
        Self {
            resolved,
            client: HttpClient::new(local_only),
            messages: Vec::new(),
            pending_feedback: Vec::new(),
        }
    }

    fn close_dangling_tool_use(&mut self) {
        if let Some(last) = self.messages.last_mut()
            && last["role"].as_str() == Some("assistant")
            && let Some(blocks) = last.get_mut("content").and_then(Value::as_array_mut)
            && blocks.iter().any(|b| b["type"].as_str() == Some("tool_use"))
        {
            blocks.retain(|b| b["type"].as_str() != Some("tool_use"));
            if blocks.is_empty() {
                self.messages.pop();
            }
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
            // Anthropic requires conversation to start with a non-tool_result user message.
            while self.messages.first().is_some_and(|m| {
                m["role"].as_str() != Some("user") || is_tool_result_user_msg(m)
            }) {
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
        let saved_messages = self.messages.clone();

        if user_text.is_some() && tool_results.is_empty() {
            self.close_dangling_tool_use();
        }

        let mut content: Vec<Value> = Vec::new();
        for tr in tool_results {
            if tr.id.starts_with("fallback-") {
                content.push(json!({
                    "type": "text",
                    "text": format!("Tool `{}` result: {}", tr.name, tr.output),
                }));
            } else {
                content.push(json!({
                    "type": "tool_result",
                    "tool_use_id": tr.id,
                    "content": tr.output.to_string(),
                }));
            }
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
        if !self.pending_feedback.is_empty() {
            if !txt.is_empty() {
                txt.push_str("\n\n");
            }
            txt.push_str("Note: ");
            txt.push_str(&self.pending_feedback.join("\n"));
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
            if let Some(last) = self.messages.last_mut()
                && last["role"].as_str() == Some("user")
                && let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut)
            {
                arr.extend(content);
            } else {
                self.messages.push(json!({"role": "user", "content": content}));
            }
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

        let api_key = match self.resolved.api_key.as_deref() {
            Some(k) => k,
            None => {
                self.messages = saved_messages;
                return Err("ANTHROPIC_API_KEY missing".into());
            }
        };
        let headers = [
            ("x-api-key", api_key),
            ("anthropic-version", "2023-06-01"),
        ];

        let t0 = Instant::now();
        let (status, raw) = match self.client.post_json(
            &self.resolved.endpoint,
            &headers,
            &body.to_string(),
            Duration::from_secs(45),
        ) {
            Ok(r) => r,
            Err(e) => {
                self.messages = saved_messages;
                return Err(e);
            }
        };
        let latency_ms = t0.elapsed().as_millis();
        if !(200..300).contains(&status) {
            self.messages = saved_messages;
            return Err(format!(
                "HTTP {status} from {}: {}",
                self.resolved.label,
                raw.chars().take(320).collect::<String>()
            ));
        }

        let parsed: Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(e) => {
                self.messages = saved_messages;
                return Err(format!("bad JSON from Anthropic: {e}"));
            }
        };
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

        self.pending_feedback.clear();
        self.messages
            .push(json!({"role": "assistant", "content": blocks}));

        Ok(ModelTurn {
            text,
            tool_calls,
            latency_ms,
        })
    }

    fn push_feedback(&mut self, note: &str) {
        if !note.trim().is_empty() {
            self.pending_feedback.push(note.to_string());
        }
    }

    fn plans(&self) -> bool {
        true
    }

    fn plan(&self, messages: &[(&str, &str)], grammar: &str) -> Option<Result<String, String>> {
        self.plan_in(messages, grammar, PlanSlot::Main)
    }

    fn plan_in(
        &self,
        messages: &[(&str, &str)],
        _grammar: &str,
        slot: PlanSlot,
    ) -> Option<Result<String, String>> {
        let Some(api_key) = self.resolved.api_key.as_deref() else {
            return Some(Err("ANTHROPIC_API_KEY missing".into()));
        };
        let mut system_blocks: Vec<Value> = Vec::new();
        let mut chat_msgs: Vec<Value> = Vec::new();
        for &(role, text) in messages {
            if role == "system" {
                system_blocks.push(json!({
                    "type": "text",
                    "text": text,
                    "cache_control": {"type": "ephemeral"}
                }));
            } else {
                chat_msgs.push(json!({
                    "role": role,
                    "content": [{"type": "text", "text": text}]
                }));
            }
        }
        // Cache the worked few-shot prefix (everything before the final user query) on repeat turns.
        let cache_idx = chat_msgs.len().saturating_sub(2);
        if chat_msgs.len() >= 3
            && let Some(prev) = chat_msgs.get_mut(cache_idx)
            && let Some(arr) = prev["content"].as_array_mut()
            && let Some(block) = arr.last_mut()
        {
            block["cache_control"] = json!({"type": "ephemeral"});
        }
        let max_tokens = match slot {
            PlanSlot::Check => 12,
            PlanSlot::Split => 180,
            PlanSlot::Main => 260,
        };
        let body = json!({
            "model": self.resolved.model,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "system": system_blocks,
            "messages": chat_msgs,
        });
        let headers = [
            ("x-api-key", api_key),
            ("anthropic-version", "2023-06-01"),
        ];
        let res = self.client.post_json(
            &self.resolved.endpoint,
            &headers,
            &body.to_string(),
            Duration::from_secs(30),
        );
        Some(res.and_then(|(status, raw)| {
            if !(200..300).contains(&status) {
                return Err(format!(
                    "HTTP {status} from {}: {}",
                    self.resolved.label,
                    raw.chars().take(240).collect::<String>()
                ));
            }
            let parsed: Value =
                serde_json::from_str(&raw).map_err(|e| format!("bad JSON from Anthropic: {e}"))?;
            let text = parsed["content"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|b| b["text"].as_str())
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .unwrap_or_default();
            Ok(clean_planner_reply(&text))
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_skips_orphaned_tool_result_and_closes_dangling_tool_use() {
        let mut s = AnthropicSession::new(
            ResolvedBackend {
                kind: crate::config::BackendKind::Anthropic,
                label: "Claude (test)".into(),
                endpoint: "https://api.anthropic.com/v1/messages".into(),
                model: "claude-test".into(),
                api_key: Some("sk-ant".into()),
                is_local: false,
            },
            false,
        );
        for i in 0..15 {
            s.messages.push(json!({"role": "user", "content": [{"type": "text", "text": format!("u{i}")}]}));
            s.messages.push(json!({"role": "assistant", "content": [{"type": "tool_use", "id": format!("t{i}"), "name": "run_actions", "input": {}}]}));
            s.messages.push(json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": format!("t{i}"), "content": "{}"}]}));
            s.messages.push(json!({"role": "assistant", "content": [{"type": "text", "text": "ok"}]}));
        }
        s.strip_older_images();
        assert!(!s.messages.is_empty());
        assert_eq!(s.messages[0]["role"], "user");
        assert!(!is_tool_result_user_msg(&s.messages[0]));

        s.messages.push(json!({"role": "assistant", "content": [{"type": "tool_use", "id": "tu-done", "name": "done", "input": {}}]}));
        s.close_dangling_tool_use();
        assert_eq!(s.messages.last().unwrap()["content"][0]["type"], "text");
    }
}
