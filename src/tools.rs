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
5. Use `annotate` or `draw_canvas` when the user asks you to draw on screen, put text/callouts on screen, draw stick figures, sketch a workflow/flowchart, or visually point out steps without clicking.\n\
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
            "Draw a click-through box, circle, arrow, floating text, numbered callout, stick figure, workflow diagram, or custom vector polyline on the live Skydive overlay without touching mouse or keyboard.",
            json!({
                "type": "object",
                "properties": {
                    "shape": {"type": "string", "enum": ["box", "circle", "arrow", "text", "callout", "stick_figure", "workflow", "polyline"]},
                    "x": {"type": "integer", "description": "0..1000 left (box) or center (circle/text/stick_figure)"},
                    "y": {"type": "integer", "description": "0..1000 top (box) or center (circle/text/stick_figure)"},
                    "w": {"type": "integer", "description": "0..1000 width"},
                    "h": {"type": "integer", "description": "0..1000 height"},
                    "radius": {"type": "integer", "description": "Circle radius in pixels"},
                    "from_x": {"type": "integer"},
                    "from_y": {"type": "integer"},
                    "to_x": {"type": "integer"},
                    "to_y": {"type": "integer"},
                    "text": {"type": "string", "description": "On-screen text, callout message, or workflow title"},
                    "label": {"type": "string"},
                    "pose": {"type": "string", "description": "Stick figure pose: standing, waving, running, celebrating, pointing, thinking, dancing, sword"},
                    "number": {"type": "integer", "description": "Optional step badge number (1..9) for callout"},
                    "size_px": {"type": "integer", "description": "Font size in logical px for text (default 26)"},
                    "card": {"type": "boolean", "description": "Draw frosted card behind text (default true)"},
                    "steps": {"type": "array", "items": {"type": "string"}, "description": "Ordered step labels for workflow diagram"},
                    "strokes": {"type": "array", "description": "Array of polylines [[x,y],...] in 0..1000 normalized coords for custom vector drawing"},
                    "color": {"type": "string", "enum": ["cyan", "green", "amber", "red", "purple", "white"]},
                    "ttl_ms": {"type": "integer"}
                },
                "required": ["shape"]
            }),
        ),
        (
            "draw_canvas",
            "Skydive batch screen-canvas tool: draw multiple stick figures, floating text cards, numbered UI callouts, workflow flowcharts, boxes, circles, arrows, and arbitrary vector polylines in ONE instant call.",
            json!({
                "type": "object",
                "properties": {
                    "clear_first": {"type": "boolean", "description": "Clear existing drawings before rendering (default false)"},
                    "ttl_ms": {"type": "integer", "description": "How long to keep canvas visible in ms (default 15000)"},
                    "items": {
                        "type": "array",
                        "description": "Ordered list of shapes (each uses the same schema as `annotate`)",
                        "items": {"type": "object"}
                    }
                },
                "required": ["items"]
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
            let ttl = Duration::from_millis(
                args.get("ttl_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(10_000)
                    .clamp(500, 60_000),
            );
            match build_overlay_shape(args, monitor) {
                Some(shape) => {
                    overlay.annotate(shape, ttl);
                    ToolOutcome {
                        result: json!({"ok": true, "shape": shape_name}),
                        finished: false,
                        final_summary: None,
                        mutated_screen: false,
                    }
                }
                None => ToolOutcome {
                    result: json!({"ok": false, "error": format!("invalid {shape_name} arguments")}),
                    finished: false,
                    final_summary: None,
                    mutated_screen: false,
                },
            }
        }
        "draw_canvas" => {
            let clear_first = args.get("clear_first").and_then(Value::as_bool).unwrap_or(false);
            let ttl = Duration::from_millis(
                args.get("ttl_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(15_000)
                    .clamp(500, 60_000),
            );
            if clear_first {
                overlay.clear();
            }
            let items = args.get("items").and_then(Value::as_array);
            let mut drawn = 0usize;
            if let Some(arr) = items {
                for item in arr.iter().take(24) {
                    if let Some(sh) = build_overlay_shape(item, monitor) {
                        overlay.annotate(sh, ttl);
                        drawn += 1;
                    }
                }
            }
            ToolOutcome {
                result: json!({"ok": drawn > 0, "drawn": drawn}),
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

/// Build one `overlay::Shape` from a JSON tool spec (`annotate` or an item of `draw_canvas`).
pub fn build_overlay_shape(args: &Value, monitor: Rect) -> Option<Shape> {
    let shape_name = args
        .get("shape")
        .and_then(Value::as_str)
        .unwrap_or("box")
        .to_ascii_lowercase();
    let rgb = parse_color(args.get("color").and_then(Value::as_str));
    let label = args.get("label").and_then(Value::as_str).map(str::to_string);
    let norm = args.get("normalized").and_then(Value::as_bool).unwrap_or(true);
    Some(match shape_name.as_str() {
        "circle" => {
            let x = args.get("x").and_then(Value::as_i64).unwrap_or(500) as i32;
            let y = args.get("y").and_then(Value::as_i64).unwrap_or(500) as i32;
            let (cx, cy) = actions::resolve_point(x, y, norm, monitor);
            let radius = args.get("radius").and_then(Value::as_i64).unwrap_or(42) as i32;
            Shape::Circle { cx, cy, radius: radius.clamp(12, 300), label, rgb }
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
        "text" => {
            let text = args
                .get("text")
                .or_else(|| args.get("label"))
                .and_then(Value::as_str)?
                .trim();
            if text.is_empty() {
                return None;
            }
            let x = args.get("x").and_then(Value::as_i64).unwrap_or(500) as i32;
            let y = args.get("y").and_then(Value::as_i64).unwrap_or(200) as i32;
            let (px, py) = actions::resolve_point(x, y, norm, monitor);
            let size_px = args.get("size_px").and_then(Value::as_f64).unwrap_or(26.0) as f32;
            let card = args.get("card").and_then(Value::as_bool).unwrap_or(true);
            Shape::Text {
                text: text.chars().take(200).collect(),
                x: px,
                y: py,
                size_px: size_px.clamp(14.0, 84.0),
                rgb,
                card,
            }
        }
        "callout" => {
            let text = args
                .get("text")
                .or_else(|| args.get("label"))
                .and_then(Value::as_str)?
                .trim();
            if text.is_empty() {
                return None;
            }
            let tx = args.get("to_x").or_else(|| args.get("x")).and_then(Value::as_i64).unwrap_or(500) as i32;
            let ty = args.get("to_y").or_else(|| args.get("y")).and_then(Value::as_i64).unwrap_or(500) as i32;
            let (ax, ay) = actions::resolve_point(tx, ty, norm, monitor);
            let anchor = Rect::new(ax - 36, ay - 18, ax + 36, ay + 18);
            let from = if let (Some(fx), Some(fy)) = (args.get("from_x").and_then(Value::as_i64), args.get("from_y").and_then(Value::as_i64)) {
                actions::resolve_point(fx as i32, fy as i32, norm, monitor)
            } else {
                let off_x = if ax > monitor.l + monitor.w() / 2 { -170 } else { 170 };
                let off_y = if ay > monitor.t + monitor.h() / 2 { -90 } else { 90 };
                (ax + off_x, ay + off_y)
            };
            let number = args.get("number").and_then(Value::as_u64).map(|n| n.clamp(1, 99) as u32);
            Shape::Callout {
                anchor,
                from,
                text: text.chars().take(80).collect(),
                number,
                rgb,
            }
        }
        "stick_figure" | "stickman" => {
            let pose = args.get("pose").or_else(|| args.get("text")).and_then(Value::as_str).unwrap_or("standing");
            let sketch = crate::draw::stick_figure_sketch(pose, rgb);
            let scene = crate::draw::Scene { size: sketch.size, items: vec![sketch] };
            let x = args.get("x").and_then(Value::as_i64).unwrap_or(500) as i32;
            let y = args.get("y").and_then(Value::as_i64).unwrap_or(500) as i32;
            let w = args.get("w").and_then(Value::as_i64).unwrap_or(180) as i32;
            let h = args.get("h").and_then(Value::as_i64).unwrap_or(280) as i32;
            let (cx, cy) = actions::resolve_point(x, y, norm, monitor);
            let (pw, ph) = if norm {
                ((monitor.w() as f32 * w as f32 / 1000.0) as i32, (monitor.h() as f32 * h as f32 / 1000.0) as i32)
            } else {
                (w, h)
            };
            let area = Rect::new(cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2);
            let (k, at) = scene.fit(area, 0.9);
            Shape::Drawing { scene: std::sync::Arc::new(scene), k, at }
        }
        "workflow" | "flowchart" => {
            let steps: Vec<String> = args
                .get("steps")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(|s| s.trim().chars().take(44).collect::<String>())
                        .filter(|s| !s.is_empty())
                        .take(8)
                        .collect()
                })
                .unwrap_or_default();
            if steps.is_empty() {
                return None;
            }
            let title = args
                .get("text")
                .or_else(|| args.get("label"))
                .and_then(Value::as_str)
                .unwrap_or("Workflow")
                .chars()
                .take(60)
                .collect();
            let area = if let (Some(x), Some(y), Some(w), Some(h)) = (
                args.get("x").and_then(Value::as_i64),
                args.get("y").and_then(Value::as_i64),
                args.get("w").and_then(Value::as_i64),
                args.get("h").and_then(Value::as_i64),
            ) {
                let (l, t) = actions::resolve_point(x as i32, y as i32, norm, monitor);
                let (r, b) = actions::resolve_point((x + w) as i32, (y + h) as i32, norm, monitor);
                Rect::new(l, t, r.max(l + 240), b.max(t + 160))
            } else {
                monitor
            };
            Shape::Workflow { title, steps, area, rgb }
        }
        "polyline" | "stroke" | "strokes" => {
            let raw_strokes = args.get("strokes").and_then(Value::as_array)?;
            let width = args.get("width").and_then(Value::as_f64).unwrap_or(4.0) as f32;
            let mut strokes = Vec::new();
            for st in raw_strokes.iter().take(32) {
                let Some(arr) = st.as_array() else { continue };
                let pts: Vec<(i32, i32)> = arr
                    .iter()
                    .filter_map(|p| {
                        let pair = p.as_array()?;
                        let x = pair.first()?.as_i64()? as i32;
                        let y = pair.get(1)?.as_i64()? as i32;
                        Some(actions::resolve_point(x, y, norm, monitor))
                    })
                    .collect();
                if pts.len() >= 2 {
                    strokes.push((pts, rgb, width));
                }
            }
            if strokes.is_empty() {
                return None;
            }
            Shape::Polyline { strokes, label }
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
    })
}

fn value_to_tool_call(val: &Value, seq: usize) -> Option<ToolCall> {
    let name = val
        .get("tool")
        .or_else(|| val.get("name"))
        .and_then(Value::as_str)?;
    if !matches!(
        name,
        "run_actions" | "read_screen_ui" | "annotate" | "draw_canvas" | "clear_overlay" | "done"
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
    fn schemas_all_have_six_tools_including_skydive_canvas() {
        assert_eq!(openai_tools().as_array().unwrap().len(), 6);
        assert_eq!(anthropic_tools().as_array().unwrap().len(), 6);
        assert_eq!(gemini_function_declarations().as_array().unwrap().len(), 6);
        let mon = Rect::new(0, 0, 1920, 1080);
        assert!(matches!(
            build_overlay_shape(&json!({"shape": "text", "text": "Hello Skydive", "x": 500, "y": 150}), mon),
            Some(Shape::Text { .. })
        ));
        assert!(matches!(
            build_overlay_shape(&json!({"shape": "stick_figure", "pose": "waving", "x": 300, "y": 500}), mon),
            Some(Shape::Drawing { .. })
        ));
        assert!(matches!(
            build_overlay_shape(&json!({"shape": "workflow", "text": "Checkout", "steps": ["Cart", "Ship", "Pay"]}), mon),
            Some(Shape::Workflow { .. })
        ));
        assert!(matches!(
            build_overlay_shape(&json!({"shape": "callout", "text": "Click here", "number": 1, "to_x": 600, "to_y": 400}), mon),
            Some(Shape::Callout { .. })
        ));
        assert!(matches!(
            build_overlay_shape(&json!({"shape": "polyline", "strokes": [[[100, 100], [500, 500]]]}), mon),
            Some(Shape::Polyline { .. })
        ));
    }
}
