//! Clippy Clappy: a model-agnostic, local-first desktop copilot for Windows.

pub mod actions;
pub mod agent_inspect;
pub mod apps;
pub mod camera;
pub mod capture;
pub mod composer;
pub mod config;
pub mod controls;
pub mod draw;
pub mod ears;
pub mod engine;
pub mod files;
pub mod gate;
pub mod ground;
pub mod hear;
pub mod history;
pub mod hunt;
pub mod ink;
pub mod local_server;
pub mod marks;
pub mod overlay;
pub mod overview;
pub mod planner;
pub mod playbook;
pub mod privacy;
pub mod providers;
pub mod reflex;
pub mod rl;
pub mod rpc;
pub mod som;
pub mod takeover;
pub mod tools;
pub mod transport;
pub mod voice;
pub mod watcher;
pub mod wincmd;

#[cfg(test)]
mod tests {
    type Reader = fn(&str);

    /// A window that has whatever it is asked for.
    struct Any;
    impl crate::wincmd::Ui for Any {
        fn find(&self, _: &str, _: crate::controls::Role) -> crate::wincmd::Hit {
            crate::wincmd::Hit::Exact
        }
        fn is_window(&self, _: &str) -> bool {
            true
        }
        fn has_dropdowns(&self) -> bool {
            true
        }
    }

    /// A release build ends at a panic, and with it the command bar and the ears. So whatever
    /// is said, typed, or answered by a model has to come out of its reader as an answer.
    #[test]
    fn no_sentence_ends_the_program() {
        const BEGIN: &[&str] = &[
            "", "open ", "open up the ", "type ", "type \"", "click ", "click on the ", "double click ", "press ", "hit ctrl+", "play ", "search for ", "look up ", "watch ",
            "switch to ", "focus ", "close ", "call me ", "label me as ", "put ", "draw a ", "draw me ", "find ", "find my ", "open notepad and type ", "open youtube and search for ",
            "set ", "turn on ", "what time is it in ", "scroll ", "wait ", "say ", "http://", "tell me when i ", "hey clippy ", "pick ", "rename ", "delete ",
        ];
        const MIDDLE: &[&str] = &[
            "", " ", "a", "Zoë Kovačić", "日本語のなまえです", "😀😀😀", "e\u{301}e\u{301}e\u{301}e\u{301}", "İstanbul ıI", "ẞßſK", "\u{0}\u{1}", "\u{202e}abc\u{feff}", "\"", "\"\"", "\u{201c}Zoë\u{201d}", "''",
            "99999999999999999999999", "-0", "1e999", "50%", "{\"a\":[", "[[[[", "<tool_call>", "</tool_call><tool_call>{", "(1,", "%%é%", "\\\\?\\C:\\é", "a/b/../é", "://é:99999/é?#", "[::1", " and ", ", ", " then ",
        ];
        const END: &[&str] = &["", " please", " for me", " over my head", " on youtube", " and press enter", " in the é field", " to Ünïcode", "!?.", " and then é", "\n", " é"];
        let mut said: Vec<String> = Vec::new();
        for b in BEGIN {
            for m in MIDDLE {
                said.extend(END.iter().map(|e| format!("{b}{m}{e}")));
            }
        }
        said.push("é".repeat(5_000));
        said.push("[".repeat(20_000));
        said.push("{\"a\":".repeat(20_000));
        let readers: &[(&str, Reader)] = &[
            ("camera", |s| { let _ = crate::camera::parse(s); }),
            ("camera plan", |s| { let _ = (crate::camera::plan_from(s), crate::camera::hand_in(s), crate::camera::point_in(s)); }),
            ("draw", |s| { let _ = (crate::draw::parse(s), crate::draw::half_typed(s), crate::draw::with_article(s)); }),
            ("files", |s| { let _ = crate::files::parse(s); }),
            ("wrappers", |s| { let _ = (crate::reflex::strip_conversational_wrappers(s), crate::reflex::is_stop(s), crate::reflex::clock_answer(s), crate::reflex::settings_task(s)); }),
            ("intent", |s| { let _ = (crate::reflex::classify_intent(s), crate::reflex::aimed_at(s), crate::reflex::try_direct_click_target(s)); }),
            ("open", |s| { let _ = (crate::reflex::open_request(s), crate::reflex::try_match(s), crate::reflex::is_safe_http_url(s), crate::reflex::is_allowlisted_app_target(s)); }),
            ("keys", |s| { let _ = (crate::actions::spoken_combo(s), crate::actions::is_valid_key_combo(s)); }),
            ("gate", |s| { let _ = (crate::gate::requires_confirmation(s), crate::playbook::is_secret(s), crate::hunt::see::risky(s)); }),
            ("names", |s| { let _ = (crate::controls::name_score(s, "Zoë é"), crate::controls::name_score("é", s), crate::apps::match_score(s, "Zoë é"), crate::hear::sound(s)); }),
            ("window", |s| { let _ = (crate::wincmd::plausible(s), crate::wincmd::names_a_field(s), crate::wincmd::next_step(s, None, &Any)); }),
            ("planner", |s| { let _ = (crate::planner::parse(s), crate::planner::not_asked_for(s, "é")); }),
            ("tool calls", |s| { let _ = (crate::tools::extract_fallback_tool_calls(s), crate::providers::gui_owl::parse_gui_owl_tool_calls(s), crate::providers::gui_owl::parse_owl_to_actions(s)); }),
            ("replies", |s| { let _ = (crate::providers::gui_owl::extract_action_hint(s), crate::providers::clean_planner_reply(s), crate::voice::clean_for_speech(s)); }),
            ("addresses", |s| { let _ = (crate::transport::parse_url(s).is_ok(), crate::providers::normalize_chat_endpoint(s)); }),
        ];
        let mut bad = Vec::new();
        for (name, read) in readers {
            let t = std::time::Instant::now();
            for s in &said {
                if std::panic::catch_unwind(|| read(s)).is_err() {
                    bad.push(format!("{name}: {:?}", s.chars().take(80).collect::<String>()));
                }
            }
            println!("{name}: {} ms", t.elapsed().as_millis());
        }
        assert!(bad.is_empty(), "{} panics:\n{}", bad.len(), bad.iter().take(40).cloned().collect::<Vec<_>>().join("\n"));
    }
}
