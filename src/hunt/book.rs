//! What a hunt knows, kept on disk: the screens and how to get to them, what has been tried, the
//! bugs and what became of them. A hunt that is stopped goes on from here.

use super::check::{Found, Rule};
use super::fix::numbered;
use super::see::{Seen, alike};
use super::step::{Step, list_from, list_json};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::path::Path;

/// Why the title bar's own buttons and the arrows of a scroll bar are left alone: nothing to report.
pub const FRAME: &str = "part of the window's frame";

/// A screen of the program: one window with one set of controls.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Screen {
    pub title: String,
    pub window: String,
    pub keys: BTreeSet<String>,
    /// From a fresh start to here.
    pub route: Vec<Step>,
    /// The way it was first reached, where `route` is a shorter one that is still a guess.
    pub first: Option<Vec<Step>>,
    /// What there is to try, and what of it was.
    pub todo: BTreeSet<String>,
    pub tried: BTreeSet<String>,
    /// What was listed here once and was not to be had again.
    pub missed: BTreeSet<String>,
    /// Controls left alone, and why.
    pub held: BTreeMap<String, String>,
    /// Claude has been asked what to leave alone, for these controls.
    pub vetted: BTreeSet<String>,
    /// Buttons that change something and stay here ([`super::see::pairs`]).
    pub stays: BTreeSet<String>,
    /// Controls that did something when they were pressed.
    pub alive: BTreeSet<String>,
    /// Steps from here that led to another screen.
    pub ways: Vec<(Vec<Step>, usize)>,
    /// How often the route did not lead here.
    pub lost: u32,
    /// How often the hunt stood here with things left that were not to be had.
    pub idle: u32,
    /// How often the hunt set out for this screen since something new was tried there.
    pub chased: u32,
    /// As it was first seen, for whoever reads about it.
    pub tree: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Seen once; it did not come again from a fresh start.
    Once,
    /// Seen again from a fresh start.
    Proven,
    /// Claude read the report and says it is meant to be so.
    Meant,
    /// An agent has it.
    Sent,
    /// The steps were done again on the fixed build, and it is gone.
    Fixed,
    /// The agent's tries did not hold.
    GivenUp,
    /// The agent says it is no bug.
    Disputed,
}

impl State {
    const ALL: [(State, &'static str); 7] = [
        (State::Once, "seen once"),
        (State::Proven, "proven"),
        (State::Meant, "meant to be so"),
        (State::Sent, "with an agent"),
        (State::Fixed, "fixed"),
        (State::GivenUp, "not fixed"),
        (State::Disputed, "disputed by the agent"),
    ];
    pub fn name(self) -> &'static str {
        Self::ALL.iter().find(|s| s.0 == self).map_or("", |s| s.1)
    }
    fn named(name: &str) -> Option<Self> {
        Self::ALL.iter().find(|s| s.1 == name).map(|s| s.0)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bug {
    pub n: usize,
    pub rule: Rule,
    pub about: String,
    pub title: String,
    pub expected: String,
    pub seen: String,
    pub trace: String,
    pub steps: Vec<Step>,
    pub state: State,
    /// How often it was seen.
    pub times: u32,
    /// Prompts sent for it.
    pub sent: u32,
    /// What Claude, the agent or the replay said last.
    pub note: String,
    pub commit: String,
    /// The build it was first seen in.
    pub build: usize,
}

impl Bug {
    pub fn new(n: usize, rule: Rule, about: String) -> Self {
        Self {
            n,
            rule,
            about,
            title: String::new(),
            expected: String::new(),
            seen: String::new(),
            trace: String::new(),
            steps: Vec::new(),
            state: State::Once,
            times: 1,
            sent: 0,
            note: String::new(),
            commit: String::new(),
            build: 0,
        }
    }

    pub fn key(&self) -> String {
        format!("{}|{}", self.rule.name(), self.about)
    }

    pub fn report(&self) -> String {
        let mut out = format!("# {}. {}\n\n{} · {}\n\n## Steps\n{}\n## Expected\n{}\n\n## Seen\n{}\n", self.n, self.title, self.rule.name(), self.state.name(), numbered(&self.steps), self.expected, self.seen);
        if !self.trace.is_empty() {
            out.push_str(&format!("\n## Trace\n```\n{}\n```\n", self.trace));
        }
        if !self.note.is_empty() {
            out.push_str(&format!("\n## Since\n{}\n", self.note));
        }
        out
    }
}

fn is_message(s: &Screen) -> bool {
    s.keys.iter().any(|k| k.starts_with("says|"))
}

/// A control that belongs to one view: a check box or a row may be one more of a growing list.
fn is_own(key: &str) -> bool {
    use crate::controls::Kind;
    let kind = key.split('|').next().and_then(Kind::named);
    matches!(kind, Some(Kind::Button | Kind::Text | Kind::Combo | Kind::Radio | Kind::Tab | Kind::Link))
}

/// Numbers a report is made of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub starts: u64,
    pub steps: u64,
    pub replays: u64,
    pub prompts: u64,
    pub checks: u64,
    pub seconds: u64,
    pub passes: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Book {
    pub screens: Vec<Screen>,
    pub bugs: Vec<Bug>,
    /// Places that change by themselves.
    pub restless: HashSet<String>,
    pub counts: Counts,
    pub build: usize,
    /// Checks Claude wrote that were done, in words.
    pub checked: Vec<String>,
    /// Other bugs the agents said they saw in the code.
    pub leads: Vec<String>,
    /// How far this pass is, for the next hunt to go on from: screens whose settings were tried,
    /// rounds of checks, leads the checks were written with, the build it is on.
    pub settled: usize,
    pub rounds: usize,
    pub leads_checked: usize,
    pub pass_build: usize,
}

impl Book {
    /// The screen this is, or a new one that `route` leads to. Whether it is new.
    pub fn place(&mut self, seen: &Seen, route: &[Step]) -> (usize, bool) {
        let (window, keys) = (seen.window_key(), seen.keys());
        let best = (0..self.screens.len())
            .filter(|&i| self.screens[i].window == window)
            // One window with a bar of buttons down its side shows many screens: a few controls
            // of its own make a view another one, however much of the bar is the same.
            .filter(|&i| keys.difference(&self.screens[i].keys).filter(|k| is_own(k)).count() < 3)
            .map(|i| (i, alike(&self.screens[i].keys, &keys)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|(_, a)| *a >= 0.7);
        if let Some((i, _)) = best {
            let s = &mut self.screens[i];
            if route.len() < s.route.len() || s.lost > 0 {
                s.route = route.to_vec();
                s.first = None;
                s.lost = 0;
            }
            return (i, false);
        }
        self.screens.push(Screen { title: seen.title().to_string(), window, keys, route: route.to_vec(), tree: seen.tree(), ..Screen::default() });
        (self.screens.len() - 1, true)
    }

    /// A way to a screen through another one, where it is shorter than the one that was taken.
    pub fn short_cut(&mut self, to: usize, from: usize, steps: &[Step]) {
        let way: Vec<Step> = self.screens[from].route.iter().chain(steps).cloned().collect();
        let s = &mut self.screens[to];
        if s.first.is_none() && way.len() < s.route.len() {
            s.first = Some(std::mem::replace(&mut s.route, way));
        }
    }

    /// The route did not lead to the screen: the way it was first reached is next.
    pub fn lose(&mut self, screen: usize) {
        let s = &mut self.screens[screen];
        match s.first.clone() {
            Some(first) if first != s.route => s.route = first,
            _ => s.lost += 1,
        }
    }

    /// Steps from one screen that were to lead to another led to `to` (or out of the program).
    pub fn led_to(&mut self, from: usize, steps: &[Step], to: Option<usize>) {
        let ways = &mut self.screens[from].ways;
        ways.retain(|(s, _)| s != steps);
        if let Some(to) = to.filter(|t| *t != from)
            && !ways.iter().any(|(_, t)| *t == to)
        {
            ways.push((steps.to_vec(), to));
        }
    }

    /// The hunt sets out for a screen; a walk from the start weighs more than a step from beside
    /// it. When that was done often and nothing new was tried there, what is left is given up, and
    /// this says how much. Only a new try there clears the count: passing by says nothing.
    pub fn set_out(&mut self, screen: usize, weight: u32) -> usize {
        self.screens[screen].chased += weight;
        if self.screens[screen].chased <= 12 {
            return 0;
        }
        let rest: Vec<String> = self.screens[screen].todo.iter().filter(|id| !self.done(screen, id)).cloned().collect();
        let s = &mut self.screens[screen];
        s.chased = 0;
        let all = rest.len();
        s.missed.extend(rest);
        all
    }

    /// Nothing that is listed here is to be had now. After the third time what is left is given
    /// up: it was there in another state (a control that is greyed out since, a list that was
    /// longer), or in the build before.
    pub fn stand_idle(&mut self, screen: usize) {
        let rest: Vec<String> = self.screens[screen].todo.iter().filter(|id| !self.done(screen, id)).cloned().collect();
        let s = &mut self.screens[screen];
        if !rest.is_empty() {
            s.idle += 1;
            if s.idle >= 3 {
                s.missed.extend(rest);
                s.idle = 0;
            }
        }
    }

    pub fn left(&self, screen: usize) -> usize {
        self.screens[screen].todo.iter().filter(|id| !self.done(screen, id)).count()
    }

    /// It was tried here, or in another state of the same window. Not so for the rows of a list
    /// and the buttons of a message: those are other ones each time.
    pub fn done(&self, screen: usize, id: &str) -> bool {
        let s = &self.screens[screen];
        let shared = || !id.starts_with("press|row") && !is_message(s) && self.screens.iter().any(|o| o.window == s.window && !is_message(o) && o.tried.contains(id));
        s.tried.contains(id) || s.missed.contains(id) || shared()
    }

    /// The first step of the shortest way from a screen to one where something is left to try.
    pub fn way_to_work(&self, from: usize) -> Option<(Vec<Step>, usize)> {
        let mut first: BTreeMap<usize, Vec<Step>> = BTreeMap::new();
        let mut queue = VecDeque::from([from]);
        let mut known = BTreeSet::from([from]);
        while let Some(at) = queue.pop_front() {
            for (steps, to) in &self.screens[at].ways {
                if known.insert(*to) {
                    let start = first.get(&at).unwrap_or(steps).clone();
                    if self.left(*to) > 0 {
                        return Some((start, *to));
                    }
                    first.insert(*to, start);
                    queue.push_back(*to);
                }
            }
        }
        None
    }

    /// The nearest screen from a fresh start with something left to try that can still be reached.
    pub fn next_screen(&self) -> Option<usize> {
        (0..self.screens.len()).filter(|&i| self.left(i) > 0 && self.screens[i].lost < 3).min_by_key(|&i| (self.screens[i].lost, self.screens[i].route.len()))
    }

    /// Everything is to be tried again: another build came.
    pub fn new_pass(&mut self) {
        self.counts.passes += 1;
        (self.settled, self.rounds, self.pass_build) = (0, 0, self.build);
        for s in &mut self.screens {
            s.tried.clear();
            s.missed.clear();
            (s.lost, s.idle, s.chased) = (0, 0, 0);
        }
    }

    pub fn known(&self, f: &Found) -> Option<usize> {
        self.bugs.iter().position(|b| b.key() == f.key())
    }

    /// A rule that found this many things in a window which did not come again is wrong about
    /// that window.
    pub fn cries_wolf(&self, f: &Found) -> bool {
        let window = |about: &str| about.split('|').take(2).collect::<Vec<_>>().join("|");
        self.bugs.iter().filter(|b| b.state == State::Once && b.rule == f.rule && window(&b.about) == window(&f.about)).count() >= 4
    }

    /// The next bug for an agent: proven, the worst first.
    pub fn next_bug(&self) -> Option<usize> {
        (0..self.bugs.len()).filter(|&i| self.bugs[i].state == State::Proven).min_by_key(|&i| (self.bugs[i].rule, self.bugs[i].n))
    }

    pub fn to_json(&self) -> Value {
        let set = |s: &BTreeSet<String>| json!(s);
        let screens: Vec<Value> = self
            .screens
            .iter()
            .map(|s| {
                let ways: Vec<Value> = s.ways.iter().map(|(steps, to)| json!({"steps": list_json(steps), "to": to})).collect();
                json!({"title": s.title, "window": s.window, "keys": set(&s.keys), "route": list_json(&s.route), "todo": set(&s.todo), "tried": set(&s.tried), "missed": set(&s.missed), "held": s.held,
                    "vetted": set(&s.vetted), "stays": set(&s.stays), "alive": set(&s.alive), "ways": ways, "first": s.first.as_ref().map(|r| list_json(r)), "lost": s.lost, "idle": s.idle, "chased": s.chased, "tree": s.tree})
            })
            .collect();
        let bugs: Vec<Value> = self
            .bugs
            .iter()
            .map(|b| {
                json!({"n": b.n, "rule": b.rule.name(), "about": b.about, "title": b.title, "expected": b.expected, "seen": b.seen, "trace": b.trace, "steps": list_json(&b.steps),
                    "state": b.state.name(), "times": b.times, "sent": b.sent, "note": b.note, "commit": b.commit, "build": b.build})
            })
            .collect();
        let c = &self.counts;
        json!({"build": self.build, "counts": {"starts": c.starts, "steps": c.steps, "replays": c.replays, "prompts": c.prompts, "checks": c.checks, "seconds": c.seconds, "passes": c.passes},
            "bugs": bugs, "screens": screens, "restless": self.restless.iter().collect::<BTreeSet<_>>(), "checked": self.checked, "leads": self.leads,
            "settled": self.settled, "rounds": self.rounds, "leads_checked": self.leads_checked, "pass_build": self.pass_build})
    }

    pub fn from_json(v: &Value) -> Option<Self> {
        let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
        let texts = |v: &Value| v.as_array().map(|a| a.iter().map(&text).collect::<Vec<_>>()).unwrap_or_default();
        let set = |v: &Value| texts(v).into_iter().collect::<BTreeSet<_>>();
        let n = |v: &Value| v.as_u64().unwrap_or(0);
        let screens = v["screens"].as_array()?.iter().map(|s| {
            Some(Screen {
                title: text(&s["title"]),
                window: text(&s["window"]),
                keys: set(&s["keys"]),
                route: list_from(&s["route"])?,
                first: list_from(&s["first"]),
                todo: set(&s["todo"]),
                tried: set(&s["tried"]),
                missed: set(&s["missed"]),
                held: s["held"].as_object()?.iter().map(|(k, v)| (k.clone(), text(v))).collect(),
                vetted: set(&s["vetted"]),
                stays: set(&s["stays"]),
                alive: set(&s["alive"]),
                ways: s["ways"].as_array()?.iter().map(|w| Some((list_from(&w["steps"])?, n(&w["to"]) as usize))).collect::<Option<_>>()?,
                lost: n(&s["lost"]) as u32,
                idle: n(&s["idle"]) as u32,
                chased: n(&s["chased"]) as u32,
                tree: text(&s["tree"]),
            })
        });
        let bugs = v["bugs"].as_array()?.iter().map(|b| {
            Some(Bug {
                n: n(&b["n"]) as usize,
                rule: Rule::named(b["rule"].as_str()?)?,
                about: text(&b["about"]),
                title: text(&b["title"]),
                expected: text(&b["expected"]),
                seen: text(&b["seen"]),
                trace: text(&b["trace"]),
                steps: list_from(&b["steps"])?,
                state: State::named(b["state"].as_str()?)?,
                times: n(&b["times"]) as u32,
                sent: n(&b["sent"]) as u32,
                note: text(&b["note"]),
                commit: text(&b["commit"]),
                build: n(&b["build"]) as usize,
            })
        });
        let c = &v["counts"];
        Some(Self {
            screens: screens.collect::<Option<_>>()?,
            bugs: bugs.collect::<Option<_>>()?,
            restless: texts(&v["restless"]).into_iter().collect(),
            counts: Counts { starts: n(&c["starts"]), steps: n(&c["steps"]), replays: n(&c["replays"]), prompts: n(&c["prompts"]), checks: n(&c["checks"]), seconds: n(&c["seconds"]), passes: n(&c["passes"]) },
            build: n(&v["build"]) as usize,
            checked: texts(&v["checked"]),
            leads: texts(&v["leads"]),
            settled: n(&v["settled"]) as usize,
            rounds: n(&v["rounds"]) as usize,
            leads_checked: n(&v["leads_checked"]) as usize,
            pass_build: n(&v["pass_build"]) as usize,
        })
    }

    /// What is on disk, or nothing yet.
    pub fn load(dir: &Path) -> Self {
        let text = std::fs::read_to_string(dir.join("state.json")).unwrap_or_default();
        serde_json::from_str(&text).ok().and_then(|v| Self::from_json(&v)).unwrap_or_default()
    }

    /// Bugs that were with an agent when the last hunt ended wait for one again, but for `kept`,
    /// whose answer is here.
    pub fn take_back(&mut self, kept: Option<usize>) {
        for (_, b) in self.bugs.iter_mut().enumerate().filter(|(i, b)| b.state == State::Sent && Some(*i) != kept) {
            b.state = State::Proven;
        }
    }

    /// Whole or not at all: a hunt can be ended at any moment.
    pub fn save(&self, dir: &Path) {
        let (new, at) = (dir.join("state.new"), dir.join("state.json"));
        if std::fs::write(&new, self.to_json().to_string()).is_ok() {
            let _ = std::fs::rename(new, at);
        }
    }

    pub fn count(&self, state: State) -> usize {
        self.bugs.iter().filter(|b| b.state == state).count()
    }

    /// Things tried, things there are, and things that were not to be had again. What several
    /// states of a window share counts once.
    pub fn tally(&self) -> (usize, usize, usize) {
        let mut all: BTreeMap<(String, &String), bool> = BTreeMap::new();
        let mut missed: BTreeSet<(String, &String)> = BTreeSet::new();
        for (i, s) in self.screens.iter().enumerate() {
            for id in &s.todo {
                let own = id.starts_with("press|row") || is_message(s);
                let key = (if own { i.to_string() } else { s.window.clone() }, id);
                *all.entry(key.clone()).or_default() |= s.tried.contains(id);
                if s.missed.contains(id) {
                    missed.insert(key);
                }
            }
        }
        missed.retain(|k| !all[k]);
        (all.values().filter(|t| **t).count(), all.len(), missed.len())
    }

    pub fn summary(&self, name: &str, branch: Option<&str>) -> String {
        let c = &self.counts;
        let (tried, todo, missed) = self.tally();
        let held: BTreeSet<&String> = self.screens.iter().flat_map(|s| s.held.iter()).filter(|h| h.1 != FRAME).map(|h| h.0).collect();
        let mut out = format!(
            "# Hunt: {name}\n\n{} screens, {} steps in {} starts, {} min. {} of {todo} things tried in this pass, {} controls left alone.\n\
             {} bugs: {} fixed, {} proven and open, {} not fixed, {} meant to be so, {} disputed, {} seen once. {} prompts sent, {} replays.\n",
            self.screens.len(),
            c.steps,
            c.starts,
            c.seconds / 60,
            tried,
            held.len(),
            self.bugs.len(),
            self.count(State::Fixed),
            self.count(State::Proven) + self.count(State::Sent),
            self.count(State::GivenUp),
            self.count(State::Meant),
            self.count(State::Disputed),
            self.count(State::Once),
            c.prompts,
            c.replays
        );
        if missed > 0 {
            out.push_str(&format!("{missed} things could not be reached a second time and were not tried.\n"));
        }
        if let Some(b) = branch.filter(|_| self.count(State::Fixed) > 0) {
            out.push_str(&format!("The fixes are on the branch {b}.\n"));
        }
        let mut bugs: Vec<&Bug> = self.bugs.iter().collect();
        bugs.sort_by_key(|b| (b.rule, b.n));
        if !bugs.is_empty() {
            out.push_str("\n| Bug | Rule | State | Fix |\n|---|---|---|---|\n");
            for b in bugs {
                out.push_str(&format!("| {}. {} | {} | {} | {} |\n", b.n, b.title.replace('|', "/"), b.rule.name(), b.state.name(), b.commit));
            }
        }
        if !self.leads.is_empty() {
            out.push_str("\nAlso named by the agents, not shown by the hunt unless it stands above:\n");
            out.extend(self.leads.iter().map(|l| format!("- {l}\n")));
        }
        out.push_str("\n| Screen | Tried | Left alone |\n|---|---|---|\n");
        for (i, s) in self.screens.iter().enumerate() {
            let held: Vec<String> = s.held.iter().filter(|h| h.1 != FRAME).map(|(k, why)| format!("{} ({why})", k.split('|').rfind(|p| !p.is_empty()).unwrap_or(k).replace('|', "/"))).collect();
            out.push_str(&format!("| {} | {} of {} | {} |\n", s.title.replace('|', "/"), s.todo.len() - self.left(i) - s.missed.difference(&s.tried).count(), s.todo.len(), held.join(", ")));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::see::tests::{screen, thing};
    use super::*;
    use crate::controls::Kind;

    fn book() -> Book {
        let mut b = Book::default();
        let one = screen("Main", vec![thing(Kind::Button, "Settings", (0, 0))]);
        let two = screen("Settings", vec![thing(Kind::Check, "Dark", (0, 0))]);
        let press = Step::Press(one.target(0));
        assert_eq!(b.place(&one, &[]), (0, true));
        assert_eq!(b.place(&two, std::slice::from_ref(&press)), (1, true));
        b.screens[0].ways.push((vec![press], 1));
        b.screens[1].todo = BTreeSet::from(["a".into(), "b".into()]);
        b
    }

    #[test]
    fn it_goes_to_where_something_is_left_and_stops_when_nothing_is() {
        let mut b = book();
        assert_eq!((b.left(0), b.left(1)), (0, 2));
        assert_eq!(b.way_to_work(0).map(|w| (w.0.len(), w.1)), Some((1, 1)));
        assert_eq!(b.next_screen(), Some(1));
        b.screens[1].tried = b.screens[1].todo.clone();
        assert_eq!((b.way_to_work(0), b.next_screen()), (None, None));
        b.new_pass();
        assert_eq!(b.next_screen(), Some(1), "a new build is tried again");
        b.screens[1].lost = 3;
        assert_eq!(b.next_screen(), None, "a screen that can't be reached is not waited for");
    }

    #[test]
    fn what_is_gone_is_given_up_though_the_way_there_is_found_each_time() {
        let mut b = book();
        let there = screen("Settings", vec![thing(Kind::Check, "Dark", (0, 0))]);
        for visit in 0..3 {
            assert_eq!(b.next_screen(), Some(1), "visit {visit}");
            assert_eq!(b.place(&there, &[Step::Esc, Step::Esc]), (1, false));
            b.stand_idle(1);
        }
        assert_eq!((b.next_screen(), b.left(1), b.screens[1].missed.len()), (None, 0, 2));
    }

    #[test]
    fn a_way_that_leads_elsewhere_now_is_not_walked_in_circles() {
        let mut b = book();
        let (way, again) = (b.way_to_work(0).unwrap().0, Step::Esc);
        b.screens.push(Screen { window: "other".into(), ..Screen::default() });
        b.led_to(0, &way, Some(2));
        assert_eq!(b.way_to_work(0), None, "it leads to the third screen, where nothing is left");
        b.led_to(0, &way, Some(0));
        assert!(b.screens[0].ways.is_empty(), "it leads nowhere");
        b.led_to(0, std::slice::from_ref(&again), Some(1));
        assert_eq!(b.way_to_work(0), Some((vec![again], 1)));
    }

    #[test]
    fn a_screen_that_is_only_passed_by_is_given_up() {
        let mut b = book();
        let mut walks = 0;
        while b.next_screen() == Some(1) && walks < 50 {
            walks += 1;
            if b.set_out(1, 3) == 0 {
                // It ends elsewhere, but came by: that puts the route right and clears the count of misses.
                b.lose(1);
                b.screens[1].lost = 0;
                // The hunt runs in short pieces.
                b = Book::from_json(&b.to_json()).unwrap();
            }
        }
        assert_eq!((walks, b.left(1), b.screens[1].missed.len()), (5, 0, 2));
    }

    #[test]
    fn views_of_one_window_are_screens_of_their_own_and_share_its_bar() {
        let bar = ["Library", "Search", "Players", "Teams", "Compare", "Report", "Settings", "About", "Heatmap", "Tendencies", "Add folder", "Match one", "Match two", "Match three"];
        let view = |own: &[(Kind, &str)]| {
            let all = bar.iter().map(|n| (Kind::Button, *n)).chain(own.iter().copied()).map(|(k, n)| thing(k, n, (0, 0))).collect();
            screen("App", all)
        };
        let mut b = Book::default();
        assert_eq!(b.place(&view(&[]), &[]), (0, true));
        assert_eq!(b.place(&view(&[(Kind::Button, "Undo")]), &[]), (0, false), "one more button is the same view");
        assert_eq!(b.place(&view(&[(Kind::Check, "a.exe"), (Kind::Check, "b.exe"), (Kind::Check, "c.exe")]), &[]), (0, false), "a list grew");
        assert_eq!(b.place(&view(&[(Kind::Text, "Trade window"), (Kind::Button, "Import folder"), (Kind::Button, "Import zip")]), &[]), (1, true));
        b.screens[0].tried = BTreeSet::from(["press|button||search".into(), "press|row 1|".into()]);
        b.screens[1].todo = BTreeSet::from(["press|button||search".into(), "press|row 1|".into(), "press|button||import zip".into()]);
        assert_eq!(b.left(1), 2, "the bar was tried; the rows are other rows");
        b.screens[1].missed.insert("press|button||import zip".into());
        assert_eq!((b.left(1), b.left(0)), (1, 0));
        b.screens[1].keys.insert("says|gone".into());
        assert_eq!(b.left(1), 2, "a message is answered each time");
        b.screens[1].keys.remove("says|gone");
        b.screens[0].todo = b.screens[0].tried.clone();
        assert_eq!(b.tally(), (2, 4, 1), "the search button once, a row of each view, and one out of reach");
    }

    #[test]
    fn a_long_way_is_cut_short_and_a_wrong_guess_is_taken_back() {
        let mut b = book();
        let long = vec![Step::Esc; 20];
        b.screens[1].route = long.clone();
        b.short_cut(1, 0, &[Step::Esc]);
        assert_eq!((b.screens[1].route.len(), b.screens[1].first.as_ref()), (1, Some(&long)));
        b.lose(1);
        assert_eq!((&b.screens[1].route, b.screens[1].lost), (&long, 0));
        b.short_cut(1, 0, &[Step::Esc]);
        assert_eq!(b.screens[1].route, long, "the same guess is not made twice");
        b.lose(1);
        assert_eq!(b.screens[1].lost, 1);
    }

    #[test]
    fn a_stopped_hunt_goes_on_with_what_it_knew() {
        let mut b = book();
        b.leads.push("press Add twice: it is there twice".into());
        (b.settled, b.rounds, b.leads_checked, b.pass_build) = (1, 2, 1, 3);
        b.short_cut(1, 0, &[]);
        let mut bug = Bug::new(1, Rule::Dead, "main|go".into());
        bug.steps = vec![Step::Esc];
        bug.state = State::Sent;
        b.bugs.push(bug);
        b.restless.insert("text|#clock".into());
        b.counts.steps = 7;
        let dir = std::env::temp_dir().join(format!("clappy-hunt-book-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        b.save(&dir);
        let mut back = Book::load(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        back.take_back(Some(0));
        assert_eq!(back.bugs[0].state, State::Sent, "its answer is here");
        back.take_back(None);
        assert_eq!(back.bugs[0].state, State::Proven, "its agent went with the hunt");
        b.bugs[0].state = State::Proven;
        assert_eq!(back, b);
    }

    #[test]
    fn the_same_find_is_the_same_bug_and_the_worst_goes_first() {
        let mut b = Book::default();
        for (n, rule) in [(1, Rule::Nameless), (2, Rule::Crash), (3, Rule::Dead)] {
            let mut bug = Bug::new(n, rule, format!("x{n}"));
            bug.state = State::Proven;
            b.bugs.push(bug);
        }
        assert_eq!(b.next_bug(), Some(1));
        let find = |about: &str| Found { rule: Rule::OutOfReach, about: about.into(), title: String::new(), expected: String::new(), seen: String::new() };
        for n in 0..4 {
            assert!(!b.cries_wolf(&find("app|win|button||z")), "{n}");
            b.bugs.push(Bug::new(9, Rule::OutOfReach, format!("app|win|button||{n}")));
        }
        assert!(b.cries_wolf(&find("app|win|button||z")) && !b.cries_wolf(&find("other|win|button||z")));
        b.bugs.truncate(3);
        let again = Found { rule: Rule::Dead, about: "x3".into(), title: "other words".into(), expected: String::new(), seen: String::new() };
        assert_eq!(b.known(&again), Some(2));
    }
}
