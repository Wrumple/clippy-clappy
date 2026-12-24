//! What Claude is asked during a hunt. It never decides that something is a bug by itself: it
//! names controls to leave alone, says what a screen promises (checked by doing it), points at
//! words on a screen (checked by finding them again), and throws out finds that are meant to be so.

use super::see::{Seen, called, short};
use super::step::{Expect, Step, Target};
use crate::controls::Kind;
use crate::providers::claude_cli::ClaudeCliSession;
use serde_json::Value;
use std::sync::mpsc::{Receiver, channel};

pub struct Judge {
    claude: ClaudeCliSession,
    model: Option<String>,
    /// What the program is, as its owner says it.
    about: String,
    pub asked: u32,
    pub failed: u32,
}

/// The JSON in an answer, whatever stands around it.
fn json_in(said: &str) -> Option<Value> {
    let from = said.find(['[', '{'])?;
    let to = said.rfind([']', '}'])?;
    serde_json::from_str(said.get(from..=to)?).ok()
}

/// A control Claude names: "Save", "SaveButton" or "#SaveButton", among those known.
pub fn target_named(name: &str, known: &[Target], typed_into: bool) -> Option<Target> {
    let want = name.trim().trim_start_matches('#').to_lowercase();
    if want.is_empty() {
        return None;
    }
    let fits = |t: &&Target| typed_into == (t.kind == Kind::Text);
    let hit = |test: &dyn Fn(&Target) -> bool| known.iter().filter(fits).find(|t| test(t)).cloned();
    hit(&|t| t.name.to_lowercase() == want)
        .or_else(|| hit(&|t| t.id.to_lowercase() == want))
        .or_else(|| hit(&|t| want.len() > 3 && t.name.to_lowercase().starts_with(&want)))
}

/// A check Claude wrote, over controls that are there. `None`: it names one that is not.
pub fn check_from(v: &Value, known: &[Target]) -> Option<(String, Vec<Step>)> {
    let mut steps = Vec::new();
    for s in v["steps"].as_array()? {
        let (what, on) = s.as_object()?.iter().next()?;
        steps.push(match what.as_str() {
            "press" => Step::Press(target_named(on.as_str()?, known, false)?),
            "double_click" => Step::Twice(target_named(on.as_str()?, known, false)?),
            "type" => Step::Type(target_named(on[0].as_str()?, known, true)?, on[1].as_str()?.to_string()),
            "esc" => Step::Esc,
            "restart" => Step::Restart,
            _ => return None,
        });
    }
    let (what, of) = v["expect"].as_object()?.iter().next()?;
    let text = || of.as_str().filter(|s| !s.trim().is_empty()).map(str::to_string);
    steps.push(Step::Expect(match what.as_str() {
        "text" => Expect::Text(text()?),
        "no_text" => Expect::NoText(text()?),
        "window" => Expect::Window(text()?),
        "no_window" => Expect::NoWindow(text()?),
        "holds" => {
            let name = of[0].as_str()?;
            Expect::Holds(target_named(name, known, true).or_else(|| target_named(name, known, false))?, of[1].as_str()?.to_string())
        }
        _ => return None,
    }));
    (steps.len() > 1).then(|| (v["why"].as_str().unwrap_or_default().to_string(), steps))
}

/// Something on a screen that Claude says is wrong.
#[derive(Clone, Debug)]
pub struct Doubt {
    pub quote: String,
    pub expected: String,
    pub why: String,
}

impl Judge {
    pub fn new(model: Option<&str>, name: &str, about: &str) -> Self {
        let about = if about.trim().is_empty() { format!("The program is called {name}.") } else { format!("The program is called {name}. {about}") };
        Self { claude: ClaudeCliSession::new(model), model: model.map(str::to_string), about, asked: 0, failed: 0 }
    }

    fn ask(&mut self, question: &str) -> Option<Value> {
        self.asked += 1;
        let said = self.claude.judge(&format!("{}\n\n{question}", self.about), None);
        let out = said.as_ref().ok().and_then(|s| json_in(s));
        if out.is_none() {
            self.failed += 1;
            eprintln!("[hunt] Claude gave no usable answer: {}", short(&said.unwrap_or_else(|e| e), 160));
        }
        out
    }

    /// Which of these controls a tester should leave alone, and why. `None`: it could not say.
    pub fn leave_alone(&mut self, seen: &Seen, which: &[usize]) -> Option<Vec<(usize, String)>> {
        let list: Vec<String> = which
            .iter()
            .enumerate()
            .map(|(n, &i)| {
                let t = &seen.things[i];
                let help = seen.live(i).map(|c| c.help()).unwrap_or_default();
                format!("{n}: {}{}{}", called(t.kind, &t.name, &t.id), if t.id.is_empty() { String::new() } else { format!(" #{}", t.id) }, if help.is_empty() { String::new() } else { format!(" (tooltip: {})", short(&help, 100)) })
            })
            .collect();
        let said = self.ask(&format!(
            "A tester is about to press every control of a test copy of it, one by one, with nobody watching. This is its window now:\n<window>\n{}</window>\n\nThe controls:\n{}\n\n\
             Which must the tester leave alone, because one press could: spend money; delete or change something outside the test copy; send or publish something to other people; \
             change Windows or other programs (settings, services, firewall, drivers), ask for administrator permission, or restart the PC; open a web page or start another program; \
             sign in or out; use a microphone, a camera or the clipboard; move hardware. A button that first opens another window of this same program is fine. Saving to a file is fine.\n\
             Answer: [{{\"n\": 3, \"why\": \"opens the web browser\"}}], or [] when all are fine.",
            seen.tree(),
            list.join("\n")
        ))?;
        let all = said.as_array()?;
        Some(all.iter().filter_map(|v| Some((*which.get(v["n"].as_u64()? as usize)?, v["why"].as_str().unwrap_or("Claude said to leave it").to_string()))).collect())
    }

    /// What is plainly wrong in what a step led to. Asked beside the testing, which goes on:
    /// the answer comes through the channel.
    pub fn doubts(&mut self, step: &str, before: &str, tree: &str) -> Receiver<Vec<Doubt>> {
        self.asked += 1;
        let question = format!(
            "{}\n\nA tester did this: {step}\n\nThe window before:\n<window>\n{before}</window>\n\nThe window after:\n<window>\n{tree}</window>\n\n\
             Does the window after say something that is plainly false, contradicts itself or what was done, or is a spelling or grammar mistake its author would correct? \
             Judge only by what is listed. Measurements that vary, taste, missing features and layout are not it. Most windows have nothing wrong: answer [] then.\n\
             Answer at most two: [{{\"quote\": \"the exact wrong words from the window after\", \"expected\": \"what it should say or be\", \"why\": \"the proof, from the lists above\"}}]",
            self.about
        );
        let one = |v: &Value| {
            let text = |k: &str| v[k].as_str().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            Some(Doubt { quote: text("quote")?, expected: text("expected")?, why: text("why")? })
        };
        let (tx, rx) = channel();
        let model = self.model.clone();
        std::thread::spawn(move || {
            let said = ClaudeCliSession::new(model.as_deref()).judge(&question, None);
            let all = said.ok().and_then(|s| json_in(&s)).and_then(|v| v.as_array().map(|a| a.iter().filter_map(one).take(2).collect()));
            let _ = tx.send(all.unwrap_or_default());
        });
        rx
    }

    /// Checks written from what the screens say, over the controls that may be used.
    pub fn checks(&mut self, screens: &str, known: &[Target], done: &[String], readme: &str, leads: &[String]) -> Vec<(String, Vec<Step>)> {
        let said = self.ask(&format!(
            "These are its windows, as a tester found them:\n{screens}\n\n{}{}Write up to 8 checks of what the program promises: what its labels, messages and rules say will happen. \
             Aim where bugs hide: limits (the smallest and largest value allowed, one past them), the same thing added twice, cancel after a change, wrong input and then right input, what is shown after an action, a setting after a restart. \
             Each starts from a fresh start of the program with its main window open, and uses only controls listed above by their exact name or #id. \
             The expected result must follow from what the program itself says, not from what you would like, and must not depend on the network, the time or this PC.\n{}\
             Answer: [{{\"why\": \"the promise it checks\", \"steps\": [{{\"press\": \"Settings\"}}, {{\"type\": [\"Name\", \"Bob\"]}}, {{\"double_click\": \"Add\"}}, {{\"esc\": true}}, {{\"restart\": true}}], \"expect\": {{\"text\": \"words that must show\"}}}}]\n\
             expect is one of: {{\"text\": \"...\"}}, {{\"no_text\": \"...\"}}, {{\"window\": \"title\"}}, {{\"no_window\": \"title\"}}, {{\"holds\": [\"control\", \"value, or on/off for a check box\"]}}.",
            if readme.is_empty() { String::new() } else { format!("From its README:\n<readme>\n{readme}\n</readme>\n\n") },
            if leads.is_empty() { String::new() } else { format!("Whoever read its code says these go wrong. Check them first, each with what should happen instead:\n- {}\n\n", leads.join("\n- ")) },
            if done.is_empty() { String::new() } else { format!("Already checked, write others:\n{}\n", done.join("\n")) }
        ));
        said.and_then(|v| v.as_array().map(|a| a.iter().filter_map(|v| check_from(v, known)).take(8).collect())).unwrap_or_default()
    }

    /// Whether words that were wrong are right now, though some of them are still there: "+67" that
    /// became "+67 pts". `None`: no answer.
    pub fn is_put_right(&mut self, report: &str, window: &str) -> Option<(bool, String)> {
        let v = self.ask(&format!(
            "This was reported about it:\n<report>\n{report}\n</report>\n\nA programmer changed it. The window after the same steps now:\n<window>\n{window}</window>\n\n\
             Is what was reported put right? Words quoted in the report may still be part of better ones. Not put right: it says the same as before, or it now says something wrong or less.\n\
             Answer: {{\"right\": true, \"why\": \"one sentence\"}}"
        ))?;
        Some((v["right"].as_bool()?, v["why"].as_str().unwrap_or_default().to_string()))
    }

    /// Whether a find is a bug its author would fix. `None`: no answer; the find stands as it is.
    pub fn is_a_bug(&mut self, report: &str) -> Option<(bool, String)> {
        let v = self.ask(&format!(
            "An automatic tester reports this, seen twice from a fresh start:\n<report>\n{report}\n</report>\n\n\
             Would its author call this a bug and fix it? Not a bug: it is meant to work so, the tester misread the window, the tester's expectation does not follow from what the program says, \
             or it only happens to a tester (no person could do it). Be strict: a wrong report costs more than a missed one.\n\
             Answer: {{\"bug\": true, \"why\": \"one sentence\"}}"
        ))?;
        Some((v["bug"].as_bool()?, v["why"].as_str().unwrap_or_default().to_string()))
    }
}

/// The words are on the screen, spacing aside.
pub fn says(seen: &Seen, quote: &str) -> bool {
    let flat = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    let want = flat(quote);
    want.len() > 1 && (seen.labels.iter().any(|l| flat(&l.text).contains(&want)) || seen.things.iter().any(|t| flat(&t.name).contains(&want) || t.value.as_ref().is_some_and(|v| flat(v).contains(&want))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn known() -> Vec<Target> {
        let t = |kind, name: &str, id: &str| Target { window: "W".into(), kind, name: name.into(), id: id.into(), nth: 0 };
        vec![t(Kind::Button, "Add", "AddButton"), t(Kind::Text, "", "Rate"), t(Kind::Check, "dropbox.exe · running", "")]
    }

    #[test]
    fn the_answer_is_found_in_what_stands_around_it() {
        assert_eq!(json_in("Here you go:\n```json\n[{\"n\": 1}]\n```"), Some(json!([{"n": 1}])));
        assert_eq!(json_in("none"), None);
        assert_eq!(json_in("] ["), None);
    }

    #[test]
    fn a_check_uses_only_controls_that_are_there() {
        let v = json!({"why": "the limit", "steps": [{"type": ["#Rate", "127"]}, {"press": "add"}, {"press": "dropbox.exe"}], "expect": {"text": "128"}});
        let (why, steps) = check_from(&v, &known()).unwrap();
        assert_eq!((why.as_str(), steps.len()), ("the limit", 4));
        let gone = json!({"steps": [{"press": "Delete everything"}], "expect": {"text": "x"}});
        assert!(check_from(&gone, &known()).is_none());
        let button_as_box = json!({"steps": [{"type": ["Add", "x"]}], "expect": {"text": "x"}});
        assert!(check_from(&button_as_box, &known()).is_none());
        assert!(check_from(&json!({"steps": [], "expect": {"text": "x"}}), &known()).is_none(), "nothing done, nothing checked");
    }
}
