//! The overview agent of a program that runs Clippy Clappy over `--rpc` (Siege Vault's), spoken to
//! through Clippy: "ask the overview how the tests are doing".
//!
//! Three rules hold here:
//! - **The words are the user's.** What goes to the overview is their sentence, less the "tell the
//!   overview to" in front of it. No model writes or changes a word of it, and nothing read off a
//!   window can get into it.
//! - **Never the local model.** A sentence is known to be the overview's by its own words, or by
//!   Claude's yes ([`Judge`]). Without Claude there is no link, and a link that fails says so: the
//!   sentence is not carried out as a command instead.
//! - **The host says who.** Clippy knows no agent and no chat: it hands over words and shows the
//!   answer the host sends back.

use crate::reflex;
use std::time::{Duration, Instant};

/// A new sentence can belong to the last answer for this long.
const FRESH: Duration = Duration::from_secs(180);
/// "What should I tell it?" waits this long for the sentence.
const WAITS: Duration = Duration::from_secs(60);

pub const NEEDS_CLAUDE: &str = "The overview needs Claude: Claude Code isn't on this PC.";
pub const NO_LINK: &str = "The overview is reached from Siege Vault: Click to Do, or Talk.";
pub const WHAT: &str = "What should I tell it?";
pub const STILL: &str = "The overview is still at it. Its answer comes in its chat.";
pub const NO_ANSWER: &str = "Siege Vault didn't take it. Try again.";

/// Words for the overview. `project`: as it was said ("the content overview"), or empty.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Say {
    pub project: String,
    pub words: String,
}

struct Word {
    start: usize,
    /// In small letters, without the marks around it.
    low: String,
    /// A comma, a colon or a full stop comes right after it.
    stop: bool,
}

fn words_of(text: &str) -> Vec<Word> {
    let mut out = Vec::new();
    let mut at = 0;
    for part in text.split_whitespace() {
        let start = at + text[at..].find(part).unwrap_or(0);
        let end = start + part.len();
        at = end;
        let low = part.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase().replace('\u{2019}', "'");
        out.push(Word { start, low, stop: part.ends_with([',', ':', '.', '!', '?', ';']) });
    }
    out
}

/// In front of what is meant, and no part of it.
const LEAD: &[&[&str]] = &[
    &["i", "want", "you", "to"], &["i", "need", "you", "to"], &["i'd", "like", "you", "to"], &["can", "you"], &["could", "you"],
    &["would", "you"], &["will", "you"], &["go", "and"], &["hey"], &["hi"], &["ok"], &["okay"], &["please"], &["clippy"], &["clappy"], &["um"],
    &["uh"], &["so"], &["and"], &["then"], &["now"], &["just"], &["also"], &["yeah"], &["well"], &["quickly"], &[""],
];
const VERBS: &[&[&str]] = &[
    &["say", "to"], &["talk", "to"], &["speak", "to"], &["check", "with"], &["pass", "on", "to"], &["ask"], &["tell"], &["message"], &["remind"], &["let"],
];
/// Not a project's name: "tell me the overview", "ask for an overview".
const NO_NAME: &[&str] = &[
    "me", "us", "him", "her", "them", "it", "about", "an", "a", "the", "this", "that", "of", "for", "to", "in", "on", "with", "and", "or", "if", "how",
    "what", "is", "are", "give", "write", "make", "show", "short", "quick", "brief", "general",
];
/// What an agent does and a page headed "Overview" doesn't.
const DOES: &[&str] = &["say", "said", "saying", "think", "know", "want", "need", "doing", "done", "up", "report", "busy", "working", "waiting", "answer"];
const NAME_WORDS: usize = 4;

fn starts(all: &[Word], at: usize, with: &[&str]) -> bool {
    all.len() >= at + with.len() && with.iter().zip(&all[at..]).all(|(w, have)| have.low == *w)
}

/// The overview named at `at`, with an article and a project's name before it: (its name as said, the
/// first word after it).
fn named(all: &[Word], at: usize) -> Option<(String, usize)> {
    let first = at + usize::from(all.get(at).is_some_and(|w| ["the", "my", "our", "your"].contains(&w.low.as_str())));
    for i in first..all.len().min(first + NAME_WORDS + 1) {
        let after = match all[i].low.as_str() {
            "overview" => i + 1,
            "over" if all.get(i + 1).is_some_and(|w| w.low == "view") => i + 2,
            low if NO_NAME.contains(&low) || low.is_empty() || all[i].stop => return None,
            _ => continue,
        };
        let name: Vec<&str> = all[first..i].iter().map(|w| w.low.as_str()).collect();
        let after = after + usize::from(all.get(after).is_some_and(|w| w.low == "agent") && !all[after - 1].stop);
        return Some((name.join(" "), after));
    }
    None
}

/// What is said to the overview, when the sentence says itself that it is for it.
pub fn addressed(prompt: &str) -> Option<Say> {
    let text = prompt.trim();
    let all = words_of(text);
    let mut at = 0;
    let mut called = false;
    while let Some(lead) = LEAD.iter().find(|l| starts(&all, at, l)) {
        called |= ["hey", "hi", "ok", "okay"].contains(&lead[0]);
        at += lead.len();
    }
    let rest = |from: usize| all.get(from).map_or("", |w| text[w.start..].trim()).to_string();

    if let Some(verb) = VERBS.iter().find(|v| starts(&all, at, v)) {
        let (project, mut after) = named(&all, at + verb.len())?;
        if verb[0] == "let" {
            if !starts(&all, after, &["know"]) {
                return None;
            }
            after += 1;
        }
        if all.get(after).is_some_and(|w| w.low == "to" || w.low == "that") {
            after += 1;
        }
        return Some(Say { project, words: rest(after) });
    }
    // "Overview, how are the tests?", "hey overview what's going on"
    if let Some((project, after)) = named(&all, at)
        && project.is_empty()
        && (called || all[after - 1].stop)
        && after < all.len()
    {
        return Some(Say { project, words: rest(after) });
    }
    // "What does the overview say about the tests?"
    if ["what", "what's", "whats", "how", "how's", "hows", "is", "has", "does", "did"].contains(&all.get(at)?.low.as_str()) {
        for i in at + 1..all.len().min(at + 4) {
            if ["the", "my", "our"].contains(&all[i].low.as_str())
                && let Some((project, after)) = named(&all, i)
                && all[after..].iter().take(2).any(|w| DOES.contains(&w.low.as_str()))
            {
                return Some(Say { project, words: rest(at) });
            }
        }
    }
    None
}

/// It speaks of an overview somewhere: whether it means the agent is Claude's to say.
fn mentions(prompt: &str) -> bool {
    let all = words_of(prompt);
    (0..all.len()).any(|i| ["the", "my", "our"].contains(&all[i].low.as_str()) && named(&all, i).is_some())
}

/// Claude's yes or no; `None`: it could not be asked.
pub type Judge<'a> = &'a mut dyn FnMut(&[(&str, &str)]) -> Option<bool>;

const JUDGE: &str = "Someone talks to Clippy, an assistant that operates their Windows PC: it opens apps, clicks, types, moves \
windows, finds files, plays music. Clippy also passes messages to their \"overview agent\", the manager of their coding agents: it \
knows what each of them is doing, reads the project's files, answers questions about the project, and starts, stops and instructs \
agents. Its last answer is below, if they have just talked. Is the new sentence for the overview agent? Yes: a question or a word \
about its answer, the agents, the project or its plans, or something it could see to itself, also when only the talk so far says \
what is meant. No: something to do, find or explain on this PC's screen or in its apps, windows, files, sound or settings. Answer yes \
or no.";

/// What Clippy keeps of the talk with the overview. Off until the host says it has one.
#[derive(Default)]
pub struct Link {
    pub on: bool,
    /// The last answer: when, whose, what it said.
    last: Option<(Instant, String, String)>,
    /// "What should I tell it?" was asked: when, of which project's.
    asked: Option<(Instant, String)>,
}

impl Link {
    /// `prompt` as words for the overview, or `None`: a command like any other.
    pub fn takes(&mut self, prompt: &str, now: Instant, judge: Judge) -> Option<Say> {
        let asked = self.asked.take().filter(|(at, _)| now.saturating_duration_since(*at) < WAITS);
        if let Some(say) = addressed(prompt) {
            return Some(say);
        }
        if !self.on || prompt.trim().is_empty() || !matches!(reflex::plan(prompt), Ok(None)) {
            return None;
        }
        if let Some((_, project)) = asked {
            return Some(Say { project, words: prompt.trim().into() });
        }
        let last = self.last.as_ref().filter(|(at, _, _)| now.saturating_duration_since(*at) < FRESH);
        if last.is_none() && !mentions(prompt) {
            return None;
        }
        let said = last.map_or("(nothing yet)", |(_, _, text)| text.as_str());
        let question = format!("The overview agent's last answer:\n{}\n\nThe new sentence:\n{}", tail(said, 1200), prompt.trim());
        let project = last.map_or(String::new(), |(_, p, _)| p.clone());
        (judge(&[("system", JUDGE), ("user", &question)]) == Some(true)).then(|| Say { project, words: prompt.trim().into() })
    }

    pub fn asks_what(&mut self, project: &str, now: Instant) {
        self.asked = Some((now, project.into()));
    }

    pub fn answered(&mut self, project: &str, text: &str, now: Instant) {
        self.last = Some((now, project.into(), text.into()));
    }
}

fn tail(text: &str, most: usize) -> &str {
    let n = text.chars().count();
    text.char_indices().nth(n.saturating_sub(most)).map_or("", |(i, _)| &text[i..])
}

/// What of `text` is new after `shown`: the answer grows at its end. `None`: it was put another way,
/// and is shown whole when it is done.
pub fn grown<'a>(shown: &str, text: &'a str) -> Option<&'a str> {
    text.strip_prefix(shown)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn say(p: &str) -> Option<(String, String)> {
        addressed(p).map(|s| (s.project, s.words))
    }

    #[test]
    fn a_sentence_for_the_overview_is_known_by_its_words() {
        for (said, project, words) in [
            ("ask the overview how the tests are doing", "", "how the tests are doing"),
            ("Ask the overview if the tests passed.", "", "if the tests passed."),
            ("tell the overview to hold the merge until I'm back", "", "hold the merge until I'm back"),
            ("Tell the overview agent that I'm going to bed", "", "I'm going to bed"),
            ("hey Clippy, can you ask the overview what's left?", "", "what's left?"),
            ("tell the Content overview to open the pull request", "content", "open the pull request"),
            ("ask my siege vault overview agent, is it done", "siege vault", "is it done"),
            ("ask overview what Zoë's agent did", "", "what Zoë's agent did"),
            ("tell the over view I said yes", "", "I said yes"),
            ("let the overview know the PC is free", "", "the PC is free"),
            ("say to the overview: stop the recorder", "", "stop the recorder"),
            ("Overview, how are the tests?", "", "how are the tests?"),
            ("hey overview what's going on", "", "what's going on"),
            ("what does the overview say about the tests?", "", "what does the overview say about the tests?"),
            ("what's the content overview doing", "content", "what's the content overview doing"),
            ("ask the overview", "", ""),
            ("Talk to the overview.", "", ""),
        ] {
            assert_eq!(say(said), Some((project.into(), words.into())), "{said}");
        }
    }

    #[test]
    fn an_overview_that_is_no_agent_is_left_alone() {
        for said in [
            "give me an overview of this page", "tell me the overview", "open the overview tab", "click overview", "overview of this document",
            "type ask the overview in the name field", "what does this overview show", "ask for an overview", "tell me how the overview works",
            "let the overview play", "open edge", "", "the overview", "how is the weather", "write the overview", "overview",
        ] {
            assert_eq!(say(said), None, "{said}");
        }
    }

    #[test]
    fn a_follow_up_is_claudes_to_know_and_nobody_elses() {
        let t0 = Instant::now();
        let mut link = Link { on: true, ..Link::default() };
        let mut never = |_: &[(&str, &str)]| -> Option<bool> { panic!("nobody is asked") };
        assert_eq!(link.takes("and the other one?", t0, &mut never), None, "nothing was said yet");
        link.answered("content", "The recorder is done.", t0);
        assert_eq!(link.takes("open edge", t0, &mut never), None, "a plain command is one");
        let mut seen = String::new();
        let mut yes = |m: &[(&str, &str)]| {
            seen = m.iter().map(|(_, t)| *t).collect::<Vec<_>>().join("\n");
            Some(true)
        };
        let got = link.takes("and the other one?", t0, &mut yes).unwrap();
        assert_eq!((got.project.as_str(), got.words.as_str()), ("content", "and the other one?"), "word for word");
        assert!(seen.contains("The recorder is done.") && seen.contains("and the other one?"));
        // no, or no answer: a command like any other
        assert_eq!(link.takes("and the other one?", t0, &mut |_| Some(false)), None);
        assert_eq!(link.takes("and the other one?", t0, &mut |_| None), None);
        assert_eq!(link.takes("and the other one?", t0 + FRESH, &mut never), None, "too long ago");
        // off: nobody is asked, and what is plainly the overview's still is (so that it can be said)
        link.on = false;
        assert_eq!(link.takes("and the other one?", t0, &mut never), None);
        assert!(link.takes("ask the overview what's up", t0, &mut never).is_some());
    }

    #[test]
    fn what_should_i_tell_it_takes_the_next_sentence() {
        let t0 = Instant::now();
        let mut never = |_: &[(&str, &str)]| -> Option<bool> { panic!("nobody is asked") };
        let mut link = Link { on: true, ..Link::default() };
        link.asks_what("content", t0);
        let got = link.takes("hold the merge", t0, &mut never).unwrap();
        assert_eq!((got.project.as_str(), got.words.as_str()), ("content", "hold the merge"));
        assert_eq!(link.takes("hold the merge", t0, &mut never), None, "one sentence, not the ones after it");
        link.asks_what("", t0);
        assert_eq!(link.takes("hold the merge", t0 + WAITS, &mut never), None);
        link.asks_what("", t0);
        assert_eq!(link.takes("open edge", t0, &mut never), None);
    }

    #[test]
    fn an_answer_is_shown_as_it_grows() {
        assert_eq!(grown("", "The te"), Some("The te"));
        assert_eq!(grown("The te", "The tests"), Some("sts"));
        assert_eq!(grown("The te", "All of"), None);
        assert_eq!(tail("abcdé", 2), "dé");
    }
}
