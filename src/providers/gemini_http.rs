//! Fast Google Gemini HTTP `generateContent` provider over Keep-Alive PQ-TLS:
//! - Sub-second turns on `gemini-3.8-flash` / `gemini-2.5-flash` with zero WebSocket setup
//! - Works seamlessly with `--no-voice`, `--once`, and hybrid UIA/OCR grounding.

use crate::providers::{
    ModelTurn, PlanSlot, ResolvedBackend, ToolResultMsg, TurnFrame, VisionModelSession,
    clean_planner_reply,
};
use crate::tools::{
    SYSTEM_PROMPT, ToolCall, extract_fallback_tool_calls, gemini_function_declarations,
};
use crate::transport::HttpClient;
use base64::Engine;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

const MAX_CONTENTS: usize = 18;

pub struct GeminiHttpSession {
    resolved: ResolvedBackend,
    client: HttpClient,
    contents: Vec<Value>,
    pending_feedback: Vec<String>,
}

fn is_function_response_turn(turn: &Value) -> bool {
    turn["parts"]
        .as_array()
        .is_some_and(|arr| arr.iter().any(|p| p.get("functionResponse").is_some()))
}

impl GeminiHttpSession {
    pub fn new(resolved: ResolvedBackend, local_only: bool) -> Self {
        Self {
            resolved,
            client: HttpClient::new(local_only),
            contents: Vec::new(),
            pending_feedback: Vec::new(),
        }
    }

    fn close_dangling_function_call(&mut self) {
        if let Some(last) = self.contents.last_mut()
            && last["role"].as_str() == Some("model")
            && let Some(parts) = last.get_mut("parts").and_then(Value::as_array_mut)
            && parts.iter().any(|p| p.get("functionCall").is_some())
        {
            parts.retain(|p| p.get("functionCall").is_none());
            if parts.is_empty() {
                self.contents.pop();
            }
        }
    }

    fn strip_older_images(&mut self) {
        let mut seen = false;
        for turn in self.contents.iter_mut().rev() {
            let Some(parts) = turn.get_mut("parts").and_then(Value::as_array_mut) else {
                continue;
            };
            let has_img = parts.iter().any(|p| p.get("inlineData").is_some());
            if !has_img {
                continue;
            }
            if !seen {
                seen = true;
            } else {
                parts.retain(|p| p.get("inlineData").is_none());
                parts.push(json!({"text": "[earlier screen frame omitted]"}));
            }
        }
        if self.contents.len() > MAX_CONTENTS {
            let drop_n = self.contents.len() - MAX_CONTENTS;
            self.contents.drain(..drop_n);
            while self.contents.first().is_some_and(|t| {
                t["role"].as_str() != Some("user") || is_function_response_turn(t)
            }) {
                self.contents.remove(0);
            }
        }
    }
}

impl VisionModelSession for GeminiHttpSession {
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
        let saved_contents = self.contents.clone();

        if user_text.is_some() && tool_results.is_empty() {
            self.close_dangling_function_call();
        }

        let mut parts: Vec<Value> = Vec::new();
        for tr in tool_results {
            if tr.id.starts_with("fallback-") {
                parts.push(json!({
                    "text": format!("Tool `{}` result: {}", tr.name, tr.output),
                }));
            } else {
                parts.push(json!({
                    "functionResponse": {
                        "name": tr.name,
                        "response": tr.output,
                    }
                }));
            }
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
            parts.push(json!({"text": txt}));
        }
        if let Some(f) = frame {
            let b64 = base64::engine::general_purpose::STANDARD.encode(&f.jpeg);
            parts.push(json!({
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": b64,
                }
            }));
        }
        if !parts.is_empty() {
            if let Some(last) = self.contents.last_mut()
                && last["role"].as_str() == Some("user")
                && let Some(arr) = last.get_mut("parts").and_then(Value::as_array_mut)
            {
                arr.extend(parts);
            } else {
                self.contents.push(json!({"role": "user", "parts": parts}));
            }
        }

        self.strip_older_images();

        let mut gen_cfg = json!({
            "temperature": 0.1,
            "maxOutputTokens": 640,
            "thinkingConfig": {"thinkingBudget": 0}
        });
        let make_body = |gc: &Value| {
            json!({
                "systemInstruction": {
                    "parts": [{"text": SYSTEM_PROMPT}]
                },
                "tools": [{
                    "functionDeclarations": gemini_function_declarations()
                }],
                "generationConfig": gc,
                "contents": self.contents,
            })
        };

        let api_key = match self.resolved.api_key.as_deref() {
            Some(k) => k,
            None => {
                self.contents = saved_contents;
                return Err("GEMINI_API_KEY missing".into());
            }
        };
        let url = format!("{}?key={api_key}", self.resolved.endpoint);

        let t0 = Instant::now();
        let mut resp = match self.client.post_json(
            &url,
            &[],
            &make_body(&gen_cfg).to_string(),
            Duration::from_secs(45),
        ) {
            Ok(r) => r,
            Err(e) => {
                self.contents = saved_contents;
                return Err(e);
            }
        };
        // Older Gemini models that do not support thinkingConfig return 400; retry without it.
        if resp.0 == 400 && resp.1.contains("thinkingConfig") {
            if let Some(m) = gen_cfg.as_object_mut() {
                m.remove("thinkingConfig");
            }
            resp = match self.client.post_json(
                &url,
                &[],
                &make_body(&gen_cfg).to_string(),
                Duration::from_secs(45),
            ) {
                Ok(r) => r,
                Err(e) => {
                    self.contents = saved_contents;
                    return Err(e);
                }
            };
        }
        let (status, raw) = resp;
        let latency_ms = t0.elapsed().as_millis();
        if !(200..300).contains(&status) {
            self.contents = saved_contents;
            return Err(format!(
                "HTTP {status} from {}: {}",
                self.resolved.label,
                raw.chars().take(320).collect::<String>()
            ));
        }

        let parsed: Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(e) => {
                self.contents = saved_contents;
                return Err(format!("bad JSON from Gemini: {e}"));
            }
        };
        let content = parsed["candidates"][0]["content"].clone();
        let resp_parts = content["parts"].as_array().cloned().unwrap_or_default();

        let mut text_parts = Vec::new();
        let mut tool_calls = Vec::new();
        for (i, p) in resp_parts.iter().enumerate() {
            if let Some(t) = p["text"].as_str() {
                text_parts.push(t.to_string());
            }
            if let Some(fc) = p.get("functionCall") {
                let name = fc["name"].as_str().unwrap_or("").to_string();
                let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                if !name.is_empty() {
                    tool_calls.push(ToolCall {
                        id: format!("gcall-{i}"),
                        name,
                        args,
                    });
                }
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
        if !content.is_null() {
            self.contents.push(content);
        }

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
            return Some(Err("GEMINI_API_KEY missing".into()));
        };
        let mut sys_parts: Vec<Value> = Vec::new();
        let mut contents: Vec<Value> = Vec::new();
        for &(role, text) in messages {
            if role == "system" {
                sys_parts.push(json!({"text": text}));
            } else {
                let g_role = if role == "assistant" { "model" } else { "user" };
                contents.push(json!({"role": g_role, "parts": [{"text": text}]}));
            }
        }
        let max_tokens = match slot {
            PlanSlot::Check => 12,
            PlanSlot::Split => 180,
            PlanSlot::Main => 260,
        };
        let mut gen_cfg = json!({
            "temperature": 0.0,
            "maxOutputTokens": max_tokens,
            "thinkingConfig": {"thinkingBudget": 0}
        });
        let make_body = |gc: &Value| {
            let mut b = json!({
                "generationConfig": gc,
                "contents": contents,
            });
            if !sys_parts.is_empty() {
                b["systemInstruction"] = json!({"parts": sys_parts});
            }
            b
        };
        let url = format!("{}?key={api_key}", self.resolved.endpoint);
        let mut resp = match self
            .client
            .post_json(&url, &[], &make_body(&gen_cfg).to_string(), Duration::from_secs(30))
        {
            Ok(r) => r,
            Err(e) => return Some(Err(e)),
        };
        if resp.0 == 400 && resp.1.contains("thinkingConfig") {
            if let Some(m) = gen_cfg.as_object_mut() {
                m.remove("thinkingConfig");
            }
            resp = match self
                .client
                .post_json(&url, &[], &make_body(&gen_cfg).to_string(), Duration::from_secs(30))
            {
                Ok(r) => r,
                Err(e) => return Some(Err(e)),
            };
        }
        let (status, raw) = resp;
        if !(200..300).contains(&status) {
            return Some(Err(format!(
                "HTTP {status} from {}: {}",
                self.resolved.label,
                raw.chars().take(240).collect::<String>()
            )));
        }
        let parsed: Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(e) => return Some(Err(format!("bad JSON from Gemini: {e}"))),
        };
        let text = parsed["candidates"][0]["content"]["parts"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|p| p["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();
        Some(Ok(clean_planner_reply(&text)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_skips_orphaned_function_response_and_closes_dangling_call() {
        let mut s = GeminiHttpSession::new(
            ResolvedBackend {
                kind: crate::config::BackendKind::Gemini,
                label: "Gemini (test)".into(),
                endpoint: "https://generativelanguage.googleapis.com/v1beta/models/g:generateContent".into(),
                model: "g".into(),
                api_key: Some("k".into()),
                is_local: false,
            },
            false,
        );
        for i in 0..15 {
            s.contents.push(json!({"role": "user", "parts": [{"text": format!("u{i}")}]}));
            s.contents.push(json!({"role": "model", "parts": [{"functionCall": {"name": "run_actions", "args": {}}}]}));
            s.contents.push(json!({"role": "user", "parts": [{"functionResponse": {"name": "run_actions", "response": {}}}]}));
            s.contents.push(json!({"role": "model", "parts": [{"text": "ok"}]}));
        }
        s.strip_older_images();
        assert!(!s.contents.is_empty());
        assert_eq!(s.contents[0]["role"], "user");
        assert!(!is_function_response_turn(&s.contents[0]));

        s.contents.push(json!({"role": "model", "parts": [{"functionCall": {"name": "done", "args": {}}}]}));
        s.close_dangling_function_call();
        assert!(s.contents.last().unwrap()["parts"][0].get("text").is_some());
    }
}
