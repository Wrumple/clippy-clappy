//! Fast Google Gemini HTTP `generateContent` provider over Keep-Alive PQ-TLS:
//! - Sub-second turns on `gemini-3.8-flash` / `gemini-2.5-flash` with zero WebSocket setup
//! - Works seamlessly with `--no-voice`, `--once`, and hybrid UIA/OCR grounding.

use crate::providers::{ModelTurn, ResolvedBackend, ToolResultMsg, TurnFrame, VisionModelSession};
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
}

impl GeminiHttpSession {
    pub fn new(resolved: ResolvedBackend, local_only: bool) -> Self {
        Self {
            resolved,
            client: HttpClient::new(local_only),
            contents: Vec::new(),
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
        let mut parts: Vec<Value> = Vec::new();
        for tr in tool_results {
            parts.push(json!({
                "functionResponse": {
                    "name": tr.name,
                    "response": tr.output,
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
            self.contents.push(json!({"role": "user", "parts": parts}));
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

        let api_key = self
            .resolved
            .api_key
            .as_deref()
            .ok_or("GEMINI_API_KEY missing")?;
        let url = format!("{}?key={api_key}", self.resolved.endpoint);

        let t0 = Instant::now();
        let mut resp = self.client.post_json(
            &url,
            &[],
            &make_body(&gen_cfg).to_string(),
            Duration::from_secs(45),
        )?;
        // Older Gemini models that do not support thinkingConfig return 400; retry without it.
        if resp.0 == 400 && resp.1.contains("thinkingConfig") {
            if let Some(m) = gen_cfg.as_object_mut() {
                m.remove("thinkingConfig");
            }
            resp = self.client.post_json(
                &url,
                &[],
                &make_body(&gen_cfg).to_string(),
                Duration::from_secs(45),
            )?;
        }
        let (status, raw) = resp;
        let latency_ms = t0.elapsed().as_millis();
        if !(200..300).contains(&status) {
            return Err(format!(
                "HTTP {status} from {}: {}",
                self.resolved.label,
                raw.chars().take(320).collect::<String>()
            ));
        }

        let parsed: Value =
            serde_json::from_str(&raw).map_err(|e| format!("bad JSON from Gemini: {e}"))?;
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

        if !content.is_null() {
            self.contents.push(content);
        }

        Ok(ModelTurn {
            text,
            tool_calls,
            latency_ms,
        })
    }
}
