//! One thing done to the program under test, in a form that is kept, done again, and read by a
//! person.

use super::see::{called, short};
use crate::controls::Kind;
use serde_json::{Value, json};

/// A control, by what it is called: it has to be found again in another run.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    /// The title of its window, for the reader.
    pub window: String,
    pub kind: Kind,
    pub name: String,
    pub id: String,
    /// Which of several with the same name.
    pub nth: usize,
}

impl Target {
    pub fn called(&self) -> String {
        called(self.kind, &self.name, &self.id)
    }
}

/// What has to be so at this point of the steps.
#[derive(Clone, Debug, PartialEq)]
pub enum Expect {
    Text(String),
    NoText(String),
    Window(String),
    NoWindow(String),
    Holds(Target, String),
    /// The same after a restart: a setting that is kept.
    Kept(Target, String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Press(Target),
    /// Two presses as a person's double click makes them.
    Twice(Target),
    Type(Target, String),
    /// Pick the n-th choice of a drop-down.
    Pick(Target, usize),
    Esc,
    /// Make the window as small as it lets itself be made.
    Small,
    /// Save under the name offered, in the hunt's own folder; or cancel.
    File(bool),
    /// Close it as a person does, and start it again with the settings it kept.
    Restart,
    Expect(Expect),
}

fn target_json(t: &Target) -> Value {
    json!({"window": t.window, "kind": t.kind.label(), "name": t.name, "id": t.id, "nth": t.nth})
}

fn target_from(v: &Value) -> Option<Target> {
    let text = |k: &str| v[k].as_str().unwrap_or_default().to_string();
    Some(Target { window: text("window"), kind: Kind::named(v["kind"].as_str()?)?, name: text("name"), id: text("id"), nth: v["nth"].as_u64().unwrap_or(0) as usize })
}

impl Step {
    pub fn to_json(&self) -> Value {
        match self {
            Step::Press(t) => json!({"do": "press", "on": target_json(t)}),
            Step::Twice(t) => json!({"do": "press twice", "on": target_json(t)}),
            Step::Type(t, s) => json!({"do": "type", "on": target_json(t), "text": s}),
            Step::Pick(t, n) => json!({"do": "pick", "on": target_json(t), "choice": n}),
            Step::Esc => json!({"do": "esc"}),
            Step::Small => json!({"do": "small"}),
            Step::File(save) => json!({"do": "file", "save": save}),
            Step::Restart => json!({"do": "restart"}),
            Step::Expect(e) => match e {
                Expect::Text(s) => json!({"do": "expect", "text": s}),
                Expect::NoText(s) => json!({"do": "expect", "no text": s}),
                Expect::Window(s) => json!({"do": "expect", "window": s}),
                Expect::NoWindow(s) => json!({"do": "expect", "no window": s}),
                Expect::Holds(t, s) => json!({"do": "expect", "on": target_json(t), "holds": s}),
                Expect::Kept(t, s) => json!({"do": "expect", "on": target_json(t), "kept": s}),
            },
        }
    }

    pub fn from_json(v: &Value) -> Option<Self> {
        let on = || target_from(&v["on"]);
        let text = |k: &str| v[k].as_str().map(str::to_string);
        Some(match v["do"].as_str()? {
            "press" => Step::Press(on()?),
            "press twice" => Step::Twice(on()?),
            "type" => Step::Type(on()?, text("text")?),
            "pick" => Step::Pick(on()?, v["choice"].as_u64()? as usize),
            "esc" => Step::Esc,
            "small" => Step::Small,
            "file" => Step::File(v["save"].as_bool()?),
            "restart" => Step::Restart,
            "expect" => Step::Expect(if let Some(s) = text("text") {
                Expect::Text(s)
            } else if let Some(s) = text("no text") {
                Expect::NoText(s)
            } else if let Some(s) = text("window") {
                Expect::Window(s)
            } else if let Some(s) = text("no window") {
                Expect::NoWindow(s)
            } else if let Some(s) = text("kept") {
                Expect::Kept(on()?, s)
            } else {
                Expect::Holds(on()?, text("holds")?)
            }),
            _ => return None,
        })
    }

    /// As a person would do it.
    pub fn words(&self) -> String {
        match self {
            Step::Press(t) => format!("Press {}.", t.called()),
            Step::Twice(t) => format!("Double-click {}.", t.called()),
            Step::Type(t, s) if s.is_empty() => format!("Empty {}.", t.called()),
            Step::Type(t, s) if s.chars().count() > 80 => format!("Put {} characters (\"{}\") in {}.", s.chars().count(), short(s, 12), t.called()),
            Step::Type(t, s) => format!("Put \"{s}\" in {}.", t.called()),
            Step::Pick(t, n) => format!("Pick choice {} of {}.", n + 1, t.called()),
            Step::Esc => "Press Esc.".into(),
            Step::Small => "Drag the window as small as it goes.".into(),
            Step::File(true) => "Save under the name offered.".into(),
            Step::File(false) => "Cancel the file window.".into(),
            Step::Restart => "Close the program and start it again.".into(),
            Step::Expect(e) => match e {
                Expect::Text(s) => format!("The window has to say \"{s}\"."),
                Expect::NoText(s) => format!("The window must not say \"{s}\"."),
                Expect::Window(s) => format!("A window \"{s}\" has to be open."),
                Expect::NoWindow(s) => format!("No window \"{s}\" may be open."),
                Expect::Holds(t, s) => format!("{} has to hold \"{}\".", t.called(), short(s, 60)),
                Expect::Kept(t, s) => format!("{} still has to hold \"{}\".", t.called(), short(s, 60)),
            },
        }
    }

    pub fn target(&self) -> Option<&Target> {
        match self {
            Step::Press(t) | Step::Twice(t) | Step::Type(t, _) | Step::Pick(t, _) => Some(t),
            _ => None,
        }
    }
}

pub fn list_json(steps: &[Step]) -> Value {
    Value::Array(steps.iter().map(Step::to_json).collect())
}

pub fn list_from(v: &Value) -> Option<Vec<Step>> {
    v.as_array()?.iter().map(Step::from_json).collect()
}

/// Fewer steps that still show the same: parts are left out, halves first and then smaller ones,
/// for as long as `shows` says yes and at most `tries` times. It answers with the steps it took.
pub fn fewer<E>(steps: Vec<Step>, tries: usize, mut shows: impl FnMut(&[Step]) -> Result<Option<Vec<Step>>, E>) -> Result<Vec<Step>, E> {
    let (mut best, mut left) = (steps, tries);
    let mut size = best.len().saturating_sub(1).div_ceil(2);
    while size > 0 {
        let mut from = 0;
        // The last step is the one it shows at.
        while from + 1 < best.len() {
            if left == 0 {
                return Ok(best);
            }
            left -= 1;
            let to = (from + size).min(best.len() - 1);
            let less: Vec<Step> = best[..from].iter().chain(&best[to..]).cloned().collect();
            match shows(&less)? {
                Some(took) => best = took,
                None => from = to,
            }
        }
        size = if size == 1 { 0 } else { size.div_ceil(2) };
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_come_back_from_the_file_as_they_went_in() {
        let t = Target { window: "W".into(), kind: Kind::Check, name: "Dark \"mode\"".into(), id: "dark".into(), nth: 2 };
        let all = vec![
            Step::Press(t.clone()),
            Step::Twice(t.clone()),
            Step::Type(t.clone(), "a\nb 😀".into()),
            Step::Pick(t.clone(), 1),
            Step::Esc,
            Step::Small,
            Step::File(true),
            Step::File(false),
            Step::Restart,
            Step::Expect(Expect::Text("x".into())),
            Step::Expect(Expect::NoText("x".into())),
            Step::Expect(Expect::Window("x".into())),
            Step::Expect(Expect::NoWindow("x".into())),
            Step::Expect(Expect::Holds(t.clone(), "1".into())),
            Step::Expect(Expect::Kept(t, "1".into())),
        ];
        let text = list_json(&all).to_string();
        assert_eq!(list_from(&serde_json::from_str(&text).unwrap()), Some(all));
    }

    #[test]
    fn steps_that_do_not_matter_are_left_out() {
        let press = |n: &str| Step::Press(Target { window: "W".into(), kind: Kind::Button, name: n.into(), id: String::new(), nth: 0 });
        let all: Vec<Step> = (0..28).map(|i| press(&i.to_string())).collect();
        let mut asked = 0;
        let mut needs = |need: Vec<Step>, tries| {
            asked = 0;
            fewer::<()>(all.clone(), tries, |s| {
                asked += 1;
                Ok(need.iter().all(|n| s.contains(n)).then(|| s.to_vec()))
            })
            .unwrap()
        };
        assert_eq!(needs(vec![press("5"), press("27")], 100), [press("5"), press("27")]);
        assert_eq!(needs(all.clone(), 100), all, "every step matters");
        assert_eq!(needs(vec![press("5"), press("27")], 0), all);
        needs(all.clone(), 7);
        assert_eq!(asked, 7);
        assert_eq!(fewer::<()>(Vec::new(), 9, |_| Ok(None)), Ok(Vec::new()));
        assert_eq!(fewer(all.clone(), 9, |_| Err("stop")), Err("stop"));
    }
}
