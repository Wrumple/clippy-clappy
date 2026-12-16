//! Shared tool schemas (OpenAI / Ollama / llama.cpp / Anthropic / Gemini), execution dispatcher,
//! and fallback JSON/XML tool-call extractor so ANY local or cloud VLM can drive the desktop.

use crate::actions::{self, ActionHooks};
use crate::capture::Rect;
use crate::config::Speed;
use crate::ground;
use crate::overlay::{OverlayHandle, Shape, StatusMode, parse_color};
use crate::takeover::TakeoverHandle;
use serde_json::{Value, json};
use std::time::Duration;

pub const SYSTEM_PROMPT: &str = "\
You are Clippy Clappy, an ultra-fast, local-first desktop assistant.\n\
You see live frames of the user's active screen (with private/vault windows blacked out) and optional UIA/OCR target coordinates.\n\
\n\
RULES FOR SPEED & ACCURACY:\n\
1. Coordinates are normalized 0..1000 on the active monitor: (0,0) top-left, (1000,1000) bottom-right.\n\
2. Prefer `click_text` whenever a target has a visible label — it uses instant UIA Invoke (~10 ms, zero mouse movement) or exact UIA/OCR pixels.\n\
3. Batch related micro-actions into ONE `run_actions` call using `wait_for` between windows/dialogs (e.g. open_app + wait_for + click_text + type + keys \"enter\") to finish multi-step tasks in one round trip.\n\
4. Call `read_screen_ui` only when you need fresh coordinates for tiny/unlisted elements.\n\
5. Use `annotate` when the user asks you to point out or explain something without clicking.\n\
6. Never try to interact with blacked-out private/password/vault regions.\n\
7. If an action reports paused or killed by user takeover, stop immediately.\n\
8. Keep replies brief and direct. Call `done` once the user's request is finished.\n";

pub const LOCAL_FALLBACK_HINT: &str = "\
If native tool calling is unavailable, output one or more JSON blocks in this exact shape:\n\
```json\n\
{\"tool\": \"run_actions\", \"args\": {\"actions\": [{\"kind\": \"click_text\", \"text\": \"Settings\"}]}}\n\
```\n";

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub args: Value,
}

#[derive(Clone, Debug)]
pub struct ToolOutcome {
    pub result: Value,
    pub finished: bool,
    pub final_summary: Option<String>,
    pub mutated_screen: bool,
}

fn action_item_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "kind": {
                "type": "string",
                "enum": [
                    "click", "double_click", "right_click", "click_text",
                    "move", "drag", "scroll", "type", "keys", "wait", "wait_for", "focus", "open_app"
                ]
            },
            "x": {"type": "integer", "description": "0..1000 normalized X"},
            "y": {"type": "integer", "description": "0..1000 normalized Y"},
            "from_x": {"type": "integer"},
            "from_y": {"type": "integer"},
            "to_x": {"type": "integer"},
            "to_y": {"type": "integer"},
            "dx": {"type": "integer"},
            "dy": {"type": "integer", "description": "Wheel notches (+ up, - down)"},
            "button": {"type": "string", "enum": ["left", "right", "middle"]},
            "count": {"type": "integer"},
            "normalized": {"type": "boolean"},
            "text": {"type": "string"},
            "combo": {"type": "string", "description": "e.g. ctrl+c, enter, alt+tab"},
            "ms": {"type": "integer"},
            "timeout_ms": {"type": "integer", "description": "Max wait for wait_for (default 4000)"},
            "window": {"type": "string"},
            "target": {"type": "string"}
        },
        "required": ["kind"]
    })
}

fn canonical_specs() -> Vec<(&'static str, &'static str, Value)> {
    vec![
        (
            "run_actions",
            "Execute a fast ordered batch of desktop actions (click, click_text, double_click, right_click, move, drag, scroll, type, keys, wait, focus, open_app).",
            json!({
                "type": "object",
                "properties": {
                    "actions": {
                        "type": "array",
                        "items": action_item_schema()
                    }
                },
                "required": ["actions"]
            }),
        ),
        (
            "read_screen_ui",
            "Read visible windows and clickable UIA/OCR elements with 0..1000 normalized coordinates.",
            json!({
                "type": "object",
                "properties": {
                    "window": {"type": "string", "description": "Optional window title/process filter, or foreground"},
                    "max_elements": {"type": "integer", "description": "Max elements to return (default 45)"}
                }
            }),
        ),
        (
            "annotate",
            "Draw a click-through box, circle, or arrow on the live overlay without touching mouse or keyboard.",
            json!({
                "type": "object",
                "properties": {
                    "shape": {"type": "string", "enum": ["box", "circle", "arrow"]},
                    "x": {"type": "integer", "description": "0..1000 left (box) or center (circle)"},
                    "y": {"type": "integer", "description": "0..1000 top (box) or center (circle)"},
                    "w": {"type": "integer", "description": "0..1000 box width"},
                    "h": {"type": "integer", "description": "0..1000 box height"},
                    "radius": {"type": "integer", "description": "Circle radius in pixels"},
                    "from_x": {"type": "integer"},
                    "from_y": {"type": "integer"},
                    "to_x": {"type": "integer"},
                    "to_y": {"type": "integer"},
                    "label": {"type": "string"},
                    "color": {"type": "string", "enum": ["cyan", "green", "amber", "red", "purple", "white"]},
                    "ttl_ms": {"type": "integer"}
                },
                "required": ["shape"]
            }),
        ),
        (
            "clear_overlay",
            "Clear all drawn annotations from the screen overlay.",
            json!({"type": "object", "properties": {}}),
        ),
        (
            "done",
            "Signal that the user's request is complete and provide a short summary.",
            json!({
                "type": "object",
                "properties": {
                    "summary": {"type": "string"}
                },
                "required": ["summary"]
            }),
        ),
    ]
}

/// Tool schema array in OpenAI / Ollama / llama.cpp / LM Studio / OpenRouter format.
pub fn openai_tools() -> Value {
    let items: Vec<Value> = canonical_specs()
        .into_iter()
        .map(|(name, desc, params)| {
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": params,
                }
            })
        })
        .collect();
    Value::Array(items)
}

/// Tool schema array in Anthropic Messages API format.
pub fn anthropic_tools() -> Value {
    let items: Vec<Value> = canonical_specs()
        .into_iter()
        .map(|(name, desc, params)| {
            json!({
                "name": name,
                "description": desc,
                "input_schema": params,
            })
        })
        .collect();
    Value::Array(items)
}

/// Tool schema array in Gemini `functionDeclarations` format.
pub fn gemini_function_declarations() -> Value {
    let items: Vec<Value> = canonical_specs()
        .into_iter()
        .map(|(name, desc, params)| {
            json!({
                "name": name,
                "description": desc,
                "parameters": params,
            })
        })
        .collect();
    Value::Array(items)
}

struct OverlayHooks {
    overlay: OverlayHandle,
}

impl ActionHooks for OverlayHooks {
    fn before_point(&mut self, x: i32, y: i32, label: &str) {
        self.overlay.set_status(StatusMode::Acting, label);
        self.overlay.click_ripple(x, y, label);
    }

    fn before_drag(&mut self, from: (i32, i32), to: (i32, i32)) {
        self.overlay.set_status(StatusMode::Acting, "Drag");
        self.overlay.annotate(
            Shape::Arrow {
                from,
                to,
                label: Some("Drag".into()),
                rgb: parse_color(Some("green")),
            },
            Duration::from_millis(1200),
        );
    }

    fn status(&mut self, text: &str) {
        self.overlay.set_status(StatusMode::Acting, text);
    }
}

/// Execute any tool call cleanly against the desktop, returning structured JSON for the model.
#[allow(clippy::too_many_arguments)]
pub fn execute_tool(
    name: &str,
    args: &Value,
    monitor: Rect,
    speed: Speed,
    takeover: &TakeoverHandle,
    overlay: &OverlayHandle,
    extra_private: &[String],
    dry_run: bool,
) -> ToolOutcome {
    match name {
        "run_actions" => {
            let acts = match args
                .get("actions")
                .ok_or_else(|| "missing actions".to_string())
                .and_then(actions::parse_actions)
            {
                Ok(a) => a,
                Err(e) => {
                    return ToolOutcome {
                        result: json!({"ok": false, "error": e}),
                        finished: false,
                        final_summary: None,
                        mutated_screen: false,
                    };
                }
            };
            let mut hooks = OverlayHooks {
                overlay: overlay.clone(),
            };
            let outcome = actions::run_batch(
                &acts,
                monitor,
                speed,
                takeover,
                extra_private,
                dry_run,
                &mut hooks,
            );
            let ok = outcome.stopped.is_none();
            if takeover.is_killed() {
                overlay.set_status(StatusMode::Stopped, "Killed");
            } else if takeover.is_paused() {
                overlay.set_status(
                    StatusMode::Paused,
                    takeover.reason().unwrap_or_else(|| "User takeover".into()),
                );
            } else {
                overlay.set_status(StatusMode::Listening, "");
            }
            ToolOutcome {
                result: json!({
                    "ok": ok,
                    "completed": outcome.completed,
                    "total": outcome.total,
                    "stopped": outcome.stopped,
                    "log": outcome.log,
                }),
                finished: false,
                final_summary: None,
                mutated_screen: outcome.completed > 0 && !dry_run,
            }
        }
        "read_screen_ui" => {
            let window = args.get("window").and_then(Value::as_str);
            let max_el = args
                .get("max_elements")
                .and_then(Value::as_u64)
                .unwrap_or(45)
                .clamp(5, 120) as usize;
            let data = ground::read_screen_ui(window, monitor, max_el, extra_private);
            ToolOutcome {
                result: data,
                finished: false,
                final_summary: None,
                mutated_screen: false,
            }
        }
        "annotate" => {
            let shape_name = args
                .get("shape")
                .and_then(Value::as_str)
                .unwrap_or("box")
                .to_ascii_lowercase();
            let rgb = parse_color(args.get("color").and_then(Value::as_str));
            let label = args.get("label").and_then(Value::as_str).map(str::to_string);
            let ttl = Duration::from_millis(
                args.get("ttl_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(5000)
                    .clamp(500, 30_000),
            );
            let norm = args.get("normalized").and_then(Value::as_bool).unwrap_or(true);
            let shape = match shape_name.as_str() {
                "circle" => {
                    let x = args.get("x").and_then(Value::as_i64).unwrap_or(500) as i32;
                    let y = args.get("y").and_then(Value::as_i64).unwrap_or(500) as i32;
                    let (cx, cy) = actions::resolve_point(x, y, norm, monitor);
                    let radius = args.get("radius").and_then(Value::as_i64).unwrap_or(42) as i32;
                    Shape::Circle {
                        cx,
                        cy,
                        radius: radius.clamp(12, 300),
                        label,
                        rgb,
                    }
                }
                "arrow" => {
                    let fx = args.get("from_x").and_then(Value::as_i64).unwrap_or(300) as i32;
                    let fy = args.get("from_y").and_then(Value::as_i64).unwrap_or(300) as i32;
                    let tx = args.get("to_x").and_then(Value::as_i64).unwrap_or(500) as i32;
                    let ty = args.get("to_y").and_then(Value::as_i64).unwrap_or(500) as i32;
                    Shape::Arrow {
                        from: actions::resolve_point(fx, fy, norm, monitor),
                        to: actions::resolve_point(tx, ty, norm, monitor),
                        label,
                        rgb,
                    }
                }
                _ => {
                    let x = args.get("x").and_then(Value::as_i64).unwrap_or(400) as i32;
                    let y = args.get("y").and_then(Value::as_i64).unwrap_or(400) as i32;
                    let w = args.get("w").and_then(Value::as_i64).unwrap_or(140) as i32;
                    let h = args.get("h").and_then(Value::as_i64).unwrap_or(70) as i32;
                    let (l, t) = actions::resolve_point(x, y, norm, monitor);
                    let (r, b) = actions::resolve_point(x + w, y + h, norm, monitor);
                    Shape::Box {
                        rect: Rect::new(l, t, r.max(l + 16), b.max(t + 16)),
                        label,
                        rgb,
                    }
                }
            };
            overlay.annotate(shape, ttl);
            ToolOutcome {
                result: json!({"ok": true, "shape": shape_name}),
                finished: false,
                final_summary: None,
                mutated_screen: false,
            }
        }
        "clear_overlay" => {
            overlay.clear();
            ToolOutcome {
                result: json!({"ok": true}),
                finished: false,
                final_summary: None,
                mutated_screen: false,
            }
        }
        "done" => {
            let summary = args
                .get("summary")
                .and_then(Value::as_str)
                .unwrap_or("Done")
                .to_string();
            overlay.set_caption(&summary);
            ToolOutcome {
                result: json!({"ok": true, "done": true}),
                finished: true,
                final_summary: Some(summary),
                mutated_screen: false,
            }
        }
        other => ToolOutcome {
            result: json!({"ok": false, "error": format!("unknown tool {other:?}")}),
            finished: false,
            final_summary: None,
            mutated_screen: false,
        },
    }
}

/// Extract tool calls embedded in plain text (`<tool_call>{...}</tool_call>`, ```json ... ```, or
/// raw JSON objects) so local models without native tool-call chat templates still work seamlessly.
pub fn extract_fallback_tool_calls(text: &str) -> Vec<ToolCall> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut seq = 0usize;

    while i < bytes.len() {
        if bytes[i] != b'{' {
            i += 1;
            continue;
        }
        let mut depth = 0i32;
        let mut in_str = false;
        let mut escape = false;
        let mut end = None;
        for (j, &b) in bytes.iter().enumerate().skip(i) {
            if in_str {
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    in_str = false;
                }
                continue;
            }
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(j);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(j) = end else {
            i += 1;
            continue;
        };
        let slice = &text[i..=j];
        if let Ok(val) = serde_json::from_str::<Value>(slice)
            && let Some(call) = value_to_tool_call(&val, seq)
        {
            seq += 1;
            out.push(call);
        }
        i = j + 1;
    }
    out
}

fn value_to_tool_call(val: &Value, seq: usize) -> Option<ToolCall> {
    let name = val
        .get("tool")
        .or_else(|| val.get("name"))
        .and_then(Value::as_str)?;
    if !matches!(
        name,
        "run_actions" | "read_screen_ui" | "annotate" | "clear_overlay" | "done"
    ) {
        return None;
    }
    let args = val
        .get("args")
        .or_else(|| val.get("arguments"))
        .or_else(|| val.get("input"))
        .cloned()
        .unwrap_or_else(|| json!({}));
    Some(ToolCall {
        id: format!("fallback-{seq}"),
        name: name.to_string(),
        args,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_xml_fenced_and_raw_tool_calls() {
        let s = r#"Sure, clicking now.
<tool_call>{"name": "run_actions", "arguments": {"actions": [{"kind": "click_text", "text": "Save"}]}}</tool_call>
```json
{"tool": "done", "args": {"summary": "Saved"}}
```"#;
        let calls = extract_fallback_tool_calls(s);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "run_actions");
        assert_eq!(calls[1].name, "done");
        assert_eq!(calls[1].args["summary"], "Saved");
    }

    #[test]
    fn ignores_non_tool_json() {
        let s = r#"Here is data: {"hello": "world", "nested": {"x": 1}}"#;
        assert!(extract_fallback_tool_calls(s).is_empty());
    }

    #[test]
    fn extracts_tool_call_after_unbalanced_brace() {
        let s = r#"Note {unclosed brace in prose before call:
{"tool": "done", "args": {"summary": "Recovered"}}"#;
        let calls = extract_fallback_tool_calls(s);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "done");
        assert_eq!(calls[0].args["summary"], "Recovered");
    }

    #[test]
    fn schemas_all_have_five_tools() {
        assert_eq!(openai_tools().as_array().unwrap().len(), 5);
        assert_eq!(anthropic_tools().as_array().unwrap().len(), 5);
        assert_eq!(gemini_function_declarations().as_array().unwrap().len(), 5);
    }
}
