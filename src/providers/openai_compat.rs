//! Universal OpenAI-compatible Chat Completions session over Keep-Alive PQ-TLS / loopback HTTP
//! with real-time SSE streaming (`stream: true`).
//!
//! Works with Ollama, llama.cpp (`llama-server`), LM Studio, vLLM, SGLang, OpenAI, OpenRouter,
//! and any custom `--endpoint`. Automatically falls back to non-SSE JSON or prompt-based JSON
//! tool extraction for local VLMs without native function-calling templates.

use crate::providers::{
    ModelTurn, PlanSlot, ResolvedBackend, ToolResultMsg, TurnFrame, VisionModelSession,
    clean_planner_reply, gui_owl, probe_local_slot_count,
};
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
    pending_feedback: Vec<String>,
    slot_count: std::sync::OnceLock<u32>,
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
            pending_feedback: Vec::new(),
            slot_count: std::sync::OnceLock::new(),
        }
    }

    fn slot_count(&self) -> u32 {
        if !self.resolved.is_local {
            return 0;
        }
        *self
            .slot_count
            .get_or_init(|| probe_local_slot_count(&self.resolved.endpoint, true))
    }

    /// Close any trailing unanswered `assistant(tool_calls)` before starting a fresh user task
    /// (e.g. after `done` or takeover pause), so strict OpenAI/OpenRouter/vLLM servers never 400.
    fn close_dangling_tool_calls(&mut self) {
        if let Some(last) = self.messages.last_mut()
            && last["role"].as_str() == Some("assistant")
            && last.get("tool_calls").and_then(Value::as_array).is_some_and(|a| !a.is_empty())
        {
            if let Some(obj) = last.as_object_mut() {
                obj.remove("tool_calls");
            }
            let empty_content = last["content"]
                .as_str()
                .map(|s| s.trim().is_empty())
                .unwrap_or(last["content"].is_null());
            if empty_content {
                self.messages.pop();
            }
        }
    }

    fn trim_history(&mut self) {
        if self.messages.len() <= MAX_HISTORY_MSGS {
            return;
        }
        let mut keep_from = self.messages.len().saturating_sub(MAX_HISTORY_MSGS - 1);
        // Always start retained history on a clean `user` message (never an orphaned `tool` or `assistant` turn).
        while keep_from < self.messages.len()
            && self.messages[keep_from]["role"].as_str() != Some("user")
        {
            keep_from += 1;
        }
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
        let saved_messages = self.messages.clone();

        if user_text.is_some() && tool_results.is_empty() {
            self.close_dangling_tool_calls();
        }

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

        let feedback_note = if self.pending_feedback.is_empty() {
            None
        } else {
            Some(self.pending_feedback.join("\n"))
        };

        if user_text.is_some() || frame.is_some() || feedback_note.is_some() {
            let mut parts: Vec<Value> = Vec::new();
            let mut text_block = String::new();
            if let Some(t) = user_text {
                text_block.push_str(t);
            }
            if let Some(fb) = &feedback_note {
                if !text_block.is_empty() {
                    text_block.push_str("\n\n");
                }
                text_block.push_str("Note: ");
                text_block.push_str(fb);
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
            headers.push(("HTTP-Referer", "https://github.com/Wrumple/clippy-clappy".into()));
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
            match self.client.post_json_sse(
                &self.resolved.endpoint,
                &hdr_refs,
                &self.build_request_body(true).to_string(),
                timeout,
                &mut on_data,
            ) {
                Ok(r) => r,
                Err(e) => {
                    self.messages = saved_messages;
                    return Err(e);
                }
            }
        };

        // If a local server rejects `tools` with 400/422, retry seamlessly in prompt-JSON mode.
        if (sse_res.0 == 400 || sse_res.0 == 422) && self.send_tools_param && self.resolved.is_local {
            self.send_tools_param = false;
            streamed_text.clear();
            streamed_tools.clear();
            let mut on_data = |payload: &str| {
                apply_sse_delta(payload, &mut streamed_text, &mut streamed_tools, on_token);
            };
            sse_res = match self.client.post_json_sse(
                &self.resolved.endpoint,
                &hdr_refs,
                &self.build_request_body(true).to_string(),
                timeout,
                &mut on_data,
            ) {
                Ok(r) => r,
                Err(e) => {
                    self.messages = saved_messages;
                    return Err(e);
                }
            };
        }

        let latency_ms = t0.elapsed().as_millis();
        if !(200..300).contains(&sse_res.0) {
            self.messages = saved_messages;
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
            let parsed: Value = match serde_json::from_str(&raw_json) {
                Ok(v) => v,
                Err(e) => {
                    self.messages = saved_messages;
                    return Err(format!("bad JSON from model: {e}"));
                }
            };
            let msg = parsed["choices"][0]["message"].clone();
            if msg.is_null() {
                self.messages = saved_messages;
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
            self.pending_feedback.clear();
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
        self.pending_feedback.clear();
        self.messages.push(assistant_msg);

        Ok(ModelTurn {
            text: streamed_text,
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
        !self.resolved.is_local
            || gui_owl::supports_planner(&self.resolved.model)
            || self.uses_short_prompt()
    }

    fn uses_short_prompt(&self) -> bool {
        let m = self.resolved.model.to_ascii_lowercase();
        let l = self.resolved.label.to_ascii_lowercase();
        m.contains("clappy") || l.contains("clappy") || l.contains("lora:")
    }

    fn plan(&self, messages: &[(&str, &str)], grammar: &str) -> Option<Result<String, String>> {
        self.plan_in(messages, grammar, PlanSlot::Main)
    }

    fn plan_in(
        &self,
        messages: &[(&str, &str)],
        grammar: &str,
        slot: PlanSlot,
    ) -> Option<Result<String, String>> {
        if !self.plans() {
            return None;
        }
        let msgs: Vec<Value> = messages
            .iter()
            .map(|(role, text)| json!({"role": role, "content": text}))
            .collect();
        let max_tokens = match slot {
            PlanSlot::Check => 12,
            PlanSlot::Split => 180,
            PlanSlot::Main => 260,
        };
        let mut body = json!({
            "model": self.resolved.model,
            "messages": msgs,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": false,
        });
        if self.resolved.is_local {
            body["grammar"] = json!(grammar);
            body["cache_prompt"] = json!(true);
            if let Some(id) = slot.clamp(self.slot_count()) {
                body["id_slot"] = json!(id);
            }
            if gui_owl::is_thinking_family(&self.resolved.model) {
                body["chat_template_kwargs"] = json!({"enable_thinking": false});
                body["reasoning_budget"] = json!(0);
            }
        }
        let mut headers: Vec<(&str, String)> = Vec::new();
        if let Some(key) = &self.resolved.api_key {
            headers.push(("Authorization", format!("Bearer {key}")));
        }
        if self.resolved.endpoint.contains("openrouter.ai") {
            headers.push(("HTTP-Referer", "https://github.com/Wrumple/clippy-clappy".into()));
            headers.push(("X-Title", "Clippy Clappy".into()));
        }
        let hdr_refs: Vec<(&str, &str)> = headers.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let timeout = if self.resolved.is_local {
            Duration::from_secs(45)
        } else {
            Duration::from_secs(30)
        };
        let res = self
            .client
            .post_json(&self.resolved.endpoint, &hdr_refs, &body.to_string(), timeout);
        Some(res.and_then(|(status, raw)| {
            if !(200..300).contains(&status) {
                return Err(format!(
                    "HTTP {status} from {}: {}",
                    self.resolved.label,
                    raw.chars().take(240).collect::<String>()
                ));
            }
            let parsed: Value =
                serde_json::from_str(&raw).map_err(|e| format!("bad JSON from model: {e}"))?;
            let content = parsed["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("");
            Ok(clean_planner_reply(content))
        }))
    }

    fn warmup_cache(&self) {
        if !self.resolved.is_local || !self.plans() {
            return;
        }
        let mut msgs: Vec<Value> = crate::planner::preamble_for(self.uses_short_prompt())
            .into_iter()
            .map(|(r, t)| json!({"role": r, "content": t}))
            .collect();
        msgs.push(json!({"role": "user", "content": "ok"}));
        let mut body = json!({
            "model": self.resolved.model,
            "messages": msgs,
            "temperature": 0.0,
            "max_tokens": 1,
            "cache_prompt": true,
            "stream": false,
        });
        if let Some(id) = PlanSlot::Main.clamp(self.slot_count()) {
            body["id_slot"] = json!(id);
        }
        if gui_owl::is_thinking_family(&self.resolved.model) {
            body["chat_template_kwargs"] = json!({"enable_thinking": false});
            body["reasoning_budget"] = json!(0);
        }
        let _ = self.client.post_json(
            &self.resolved.endpoint,
            &[],
            &body.to_string(),
            Duration::from_secs(20),
        );
    }

    fn yes(&self, jpeg: &[u8], question: &str) -> Option<f32> {
        if !self.resolved.is_local {
            return None;
        }
        let b64 = base64::engine::general_purpose::STANDARD.encode(jpeg);
        let mut body = json!({
            "model": self.resolved.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": format!("data:image/jpeg;base64,{b64}")}},
                    {"type": "text", "text": question}
                ]
            }],
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": true,
            "top_logprobs": 12,
            "cache_prompt": true,
            "id_slot": 0,
            "stream": false,
        });
        if gui_owl::is_thinking_family(&self.resolved.model) {
            body["chat_template_kwargs"] = json!({"enable_thinking": false});
            body["reasoning_budget"] = json!(0);
        }
        let (status, raw) = self
            .client
            .post_json(&self.resolved.endpoint, &[], &body.to_string(), Duration::from_secs(20))
            .ok()?;
        if !(200..300).contains(&status) {
            return None;
        }
        let parsed: Value = serde_json::from_str(&raw).ok()?;
        let choice = &parsed["choices"][0];
        let (mut yes, mut no) = (0.0f64, 0.0f64);
        for t in choice["logprobs"]["content"][0]["top_logprobs"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let p = t["logprob"].as_f64().unwrap_or(-99.0).exp();
            match t["token"].as_str().unwrap_or("").trim().to_ascii_lowercase().as_str() {
                "yes" => yes += p,
                "no" => no += p,
                _ => {}
            }
        }
        if yes + no > 0.0 {
            return Some((yes / (yes + no)) as f32);
        }
        let said = choice["message"]["content"].as_str()?.trim().to_ascii_lowercase();
        if said.starts_with("yes") {
            Some(1.0)
        } else {
            said.starts_with("no").then_some(0.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_session() -> OpenAiCompatSession {
        OpenAiCompatSession::new(
            ResolvedBackend {
                kind: crate::config::BackendKind::OpenAi,
                label: "OpenAI (test)".into(),
                endpoint: "https://api.openai.com/v1/chat/completions".into(),
                model: "gpt-test".into(),
                api_key: Some("sk-test".into()),
                is_local: false,
            },
            false,
        )
    }

    #[test]
    fn trim_history_never_starts_with_orphaned_tool_or_assistant() {
        let mut s = dummy_session();
        for i in 0..12 {
            s.messages.push(json!({"role": "user", "content": format!("u{i}")}));
            s.messages.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": format!("c{i}"), "type": "function", "function": {"name": "run_actions", "arguments": "{}"}}]
            }));
            s.messages.push(json!({"role": "tool", "tool_call_id": format!("c{i}"), "name": "run_actions", "content": "{}"}));
        }
        s.trim_history();
        assert_eq!(s.messages[0]["role"], "system");
        assert_eq!(s.messages[1]["role"], "user");
    }

    #[test]
    fn dangling_tool_calls_cleaned_before_next_task() {
        let mut s = dummy_session();
        s.messages.push(json!({"role": "user", "content": "task 1"}));
        s.messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "done", "arguments": "{}"}}]
        }));
        s.close_dangling_tool_calls();
        assert_eq!(s.messages.last().unwrap()["role"], "user");
    }
}
