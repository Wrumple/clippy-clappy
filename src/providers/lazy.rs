//! A model that is loaded only when a command needs one.
//!
//! The model takes seconds to load, and most commands (open, type, find, draw, mark) never use
//! it: loading it before the first command was read made "open notepad" take ten seconds.
//! [`LazySession`] stands in for the real session from the start. [`VisionModelSession::prepare`]
//! starts the load beside the caller, [`VisionModelSession::ensure`] waits for it.

use crate::config::RunConfig;
use crate::engine;
use crate::ground::UiElement;
use crate::local_server::{self, ManagedLlamaServer};
use crate::providers::{
    self, ModelTurn, PlanSlot, ResolvedBackend, ToolResultMsg, TurnFrame, UiaPick, VisionModelSession,
};
use std::thread::JoinHandle;

struct Booted {
    resolved: ResolvedBackend,
    server: Option<ManagedLlamaServer>,
}

// SAFETY: the server is a child process and a job handle, both plain kernel handles any thread
// may use or close; it is moved whole from the thread that started it to the one that keeps it.
unsafe impl Send for Booted {}

type Boot = Box<dyn Fn(&RunConfig) -> Result<Booted, String> + Send + Sync>;

pub struct LazySession {
    cfg: RunConfig,
    inner: Option<Box<dyn VisionModelSession>>,
    resolved: Option<ResolvedBackend>,
    _server: Option<ManagedLlamaServer>,
    booting: Option<JoinHandle<Result<Booted, String>>>,
    /// Notes given before there was a session to give them to.
    notes: Vec<String>,
    /// Tests count the loads here; the real one is [`engine::resolve_or_boot_backend`].
    boot: std::sync::Arc<Boot>,
}

impl LazySession {
    pub fn new(cfg: RunConfig) -> Self {
        Self::with_boot(
            cfg,
            Box::new(|cfg| {
                engine::resolve_or_boot_backend(cfg)
                    .map(|(resolved, server)| Booted { resolved, server })
            }),
        )
    }

    fn with_boot(cfg: RunConfig, boot: Boot) -> Self {
        Self {
            cfg,
            inner: None,
            resolved: None,
            _server: None,
            booting: None,
            notes: Vec::new(),
            boot: std::sync::Arc::new(boot),
        }
    }

    /// The model in use, once one is.
    pub fn resolved(&self) -> Option<&ResolvedBackend> {
        self.resolved.as_ref()
    }

    /// The server this session talked to has gone (a game took the card, `--server-stop`).
    fn server_gone(&self) -> bool {
        let Some(r) = &self.resolved else { return false };
        r.is_local
            && r.endpoint.contains(&format!(":{}/", local_server::DEFAULT_LOCAL_PORT))
            && !local_server::health_ok(local_server::DEFAULT_LOCAL_PORT)
    }

    fn forget(&mut self) {
        self.inner = None;
        self.resolved = None;
        self._server = None;
    }

    fn session(&mut self) -> Result<&mut Box<dyn VisionModelSession>, String> {
        self.ensure()?;
        self.inner.as_mut().ok_or_else(|| local_server::NO_MODEL.to_string())
    }
}

impl VisionModelSession for LazySession {
    fn label(&self) -> &str {
        self.inner.as_ref().map_or("Ready", |s| s.label())
    }

    fn loaded(&self) -> bool {
        self.inner.is_some()
    }

    fn prepare(&mut self) {
        if self.inner.is_some() || self.booting.is_some() {
            return;
        }
        let (cfg, boot) = (self.cfg.clone(), self.boot.clone());
        self.booting = std::thread::Builder::new()
            .name("clappy-model".into())
            .spawn(move || boot(&cfg))
            .ok();
    }

    fn ensure(&mut self) -> Result<(), String> {
        if self.inner.is_some() {
            if !self.server_gone() {
                return Ok(());
            }
            self.forget();
        }
        self.prepare();
        let Some(job) = self.booting.take() else {
            return Err(local_server::NO_MODEL.into());
        };
        let booted = job
            .join()
            .map_err(|_| local_server::NO_MODEL.to_string())?
            .map_err(|e| {
                eprintln!("[model] {e}");
                local_server::NO_MODEL.to_string()
            })?;
        let mut session = providers::open_http_session(&booted.resolved, self.cfg.local_only)?;
        for note in self.notes.drain(..) {
            session.push_feedback(&note);
        }
        self.inner = Some(session);
        self.resolved = Some(booted.resolved);
        self._server = booted.server;
        Ok(())
    }

    fn step(
        &mut self,
        user_text: Option<&str>,
        frame: Option<&TurnFrame>,
        tool_results: &[ToolResultMsg],
        on_token: &mut dyn FnMut(&str),
    ) -> Result<ModelTurn, String> {
        self.session()?.step(user_text, frame, tool_results, on_token)
    }

    fn refine_click_crop(&self, crop_jpeg: &[u8], action_hint: &str) -> Option<(i32, i32, u128)> {
        self.inner.as_ref()?.refine_click_crop(crop_jpeg, action_hint)
    }

    fn yes(&self, jpeg: &[u8], question: &str) -> Option<f32> {
        self.inner.as_ref()?.yes(jpeg, question)
    }

    fn plan(&self, messages: &[(&str, &str)], grammar: &str) -> Option<Result<String, String>> {
        self.inner.as_ref()?.plan(messages, grammar)
    }

    fn plan_in(
        &self,
        messages: &[(&str, &str)],
        grammar: &str,
        slot: PlanSlot,
    ) -> Option<Result<String, String>> {
        self.inner.as_ref()?.plan_in(messages, grammar, slot)
    }

    fn plans(&self) -> bool {
        self.inner.as_ref().is_some_and(|s| s.plans())
    }

    fn uses_short_prompt(&self) -> bool {
        self.cfg.short_prompt
            || self.cfg.lora.is_some()
            || self.inner.as_ref().is_some_and(|s| s.uses_short_prompt())
    }

    fn warmup_cache(&self) {
        if let Some(s) = &self.inner {
            s.warmup_cache();
        }
    }

    fn push_feedback(&mut self, note: &str) {
        match self.inner.as_mut() {
            Some(s) => s.push_feedback(note),
            None => self.notes.push(note.to_string()),
        }
    }

    fn requires_frame(&self) -> bool {
        self.inner.as_ref().is_some_and(|s| s.requires_frame())
    }

    fn pick_uia_action(&self, prompt: &str, win_title: &str, elements: &[UiElement]) -> Option<(UiaPick, u128)> {
        self.inner.as_ref()?.pick_uia_action(prompt, win_title, elements)
    }

    fn think(&mut self, system: &str, user: &str, max_tokens: u32) -> Result<(String, u128), String> {
        self.session()?.think(system, user, max_tokens)
    }

    fn read_image(&mut self, frame: &TurnFrame, question: &str, max_tokens: u32) -> Result<(String, u128), String> {
        self.session()?.read_image(frame, question, max_tokens)
    }

    fn chat_reply(
        &mut self,
        prompt: &str,
        frame: Option<&TurnFrame>,
        on_token: &mut dyn FnMut(&str),
    ) -> Result<(String, u128), String> {
        self.session()?.chat_reply(prompt, frame, on_token)
    }

    fn tldr_reply(&mut self, snapshot_prompt: &str, on_token: &mut dyn FnMut(&str)) -> Result<(String, u128), String> {
        self.session()?.tldr_reply(snapshot_prompt, on_token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BackendKind;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn counted(answer: Result<(), String>) -> (LazySession, Arc<AtomicUsize>) {
        let loads = Arc::new(AtomicUsize::new(0));
        let seen = loads.clone();
        let boot: Boot = Box::new(move |_| {
            seen.fetch_add(1, Ordering::SeqCst);
            answer.clone().map(|()| Booted {
                resolved: ResolvedBackend {
                    kind: BackendKind::Local,
                    label: "stand-in".into(),
                    endpoint: "http://127.0.0.1:1/v1/chat/completions".into(),
                    model: "gui-owl".into(),
                    api_key: None,
                    is_local: true,
                },
                server: None,
            })
        });
        (LazySession::with_boot(RunConfig::default(), boot), loads)
    }

    #[test]
    fn nothing_is_loaded_until_a_command_needs_the_model_and_then_once() {
        let (mut s, loads) = counted(Ok(()));
        s.push_feedback("a note");
        assert!(!s.loaded() && !s.requires_frame());
        assert_eq!(loads.load(Ordering::SeqCst), 0);
        s.prepare();
        s.prepare();
        s.ensure().unwrap();
        s.ensure().unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(s.loaded() && s.requires_frame(), "the real session answers now");
        assert_eq!(s.label(), "stand-in");
    }

    #[test]
    fn a_load_that_failed_is_tried_again_at_the_next_command() {
        let (mut s, loads) = counted(Err("no files".into()));
        assert_eq!(s.ensure().unwrap_err(), local_server::NO_MODEL);
        assert_eq!(s.ensure().unwrap_err(), local_server::NO_MODEL);
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert!(!s.loaded());
    }
}
