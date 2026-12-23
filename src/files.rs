//! "Find the doc that has X in it": asks Windows Search (the index behind the Start menu and
//! File Explorer search), which answers from file contents and names in about 0.1 s. Nothing
//! is read from disk here and nothing leaves the PC.

use windows::Win32::System::Com::{
    CLSCTX_ALL, CLSIDFromProgID, CoCreateInstance, DISPATCH_FLAGS, DISPATCH_METHOD,
    DISPATCH_PROPERTYGET, DISPPARAMS, EXCEPINFO, IDispatch,
};
use windows::Win32::System::Variant::VARIANT;
use windows::core::{BSTR, GUID, HSTRING, PCWSTR};

/// What the user asked to find.
#[derive(Clone, Debug, PartialEq)]
pub struct Ask {
    /// Words the file should hold, as said.
    pub terms: String,
    /// File extensions the kind of file narrows to (empty = any file).
    pub extensions: &'static [&'static str],
    /// Look at file names only ("find my budget spreadsheet").
    pub name_only: bool,
    /// Open the best match instead of showing it in its folder.
    pub open: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Found {
    pub path: String,
}

impl Found {
    pub fn name(&self) -> &str {
        self.path.rsplit('\\').next().unwrap_or(&self.path)
    }

    /// The folder, shortened to what follows the user's own folder.
    pub fn folder(&self) -> String {
        let dir = self.path.rsplit_once('\\').map_or("", |(d, _)| d);
        let home = std::env::var("USERPROFILE").unwrap_or_default();
        match dir.strip_prefix(&home) {
            Some(rest) if !home.is_empty() => rest.trim_start_matches('\\').to_string(),
            _ => dir.to_string(),
        }
    }
}

const WORD: &[&str] = &["docx", "doc", "rtf", "odt"];
const SHEET: &[&str] = &["xlsx", "xls", "xlsm", "csv", "ods"];
const SLIDES: &[&str] = &["pptx", "ppt", "odp"];
const PDF: &[&str] = &["pdf"];
const TEXT: &[&str] = &["txt", "md", "log"];
const IMAGE: &[&str] = &["png", "jpg", "jpeg", "gif", "webp", "bmp", "heic"];
/// What "doc" covers when no kind is named, and what may be opened without a look first.
const DOCUMENTS: &[&str] = &[
    "docx", "doc", "rtf", "odt", "pdf", "txt", "md", "xlsx", "xls", "xlsm", "csv", "ods", "pptx",
    "ppt", "odp", "log", "json", "xml", "html", "htm", "epub", "tex", "kicad_sch", "kicad_pcb",
];

/// The kinds of file a request can name, longest wording first.
const KINDS: &[(&str, &[&str], bool)] = &[
    ("word documents", WORD, false),
    ("word document", WORD, false),
    ("word docs", WORD, false),
    ("word doc", WORD, false),
    ("word files", WORD, false),
    ("word file", WORD, false),
    ("excel files", SHEET, false),
    ("excel file", SHEET, false),
    ("excel sheets", SHEET, false),
    ("excel sheet", SHEET, false),
    ("spreadsheets", SHEET, false),
    ("spreadsheet", SHEET, false),
    ("powerpoints", SLIDES, false),
    ("powerpoint", SLIDES, false),
    ("presentations", SLIDES, false),
    ("presentation", SLIDES, false),
    ("slide deck", SLIDES, false),
    ("slides", SLIDES, false),
    ("pdf files", PDF, false),
    ("pdf file", PDF, false),
    ("pdfs", PDF, false),
    ("pdf", PDF, false),
    ("text files", TEXT, false),
    ("text file", TEXT, false),
    ("notes", TEXT, false),
    ("note", TEXT, false),
    ("pictures", IMAGE, true),
    ("picture", IMAGE, true),
    ("photos", IMAGE, true),
    ("photo", IMAGE, true),
    ("images", IMAGE, true),
    ("image", IMAGE, true),
    ("screenshots", IMAGE, true),
    ("screenshot", IMAGE, true),
    ("documents", &[], false),
    ("document", &[], false),
    ("docs", &[], false),
    ("doc", &[], false),
    ("files", &[], false),
    ("file", &[], false),
    ("papers", &[], false),
    ("paper", &[], false),
];

fn strip_prefix_any<'a>(s: &'a str, list: &[&str]) -> Option<&'a str> {
    list.iter().find_map(|p| s.strip_prefix(p))
}

fn strip_suffix_any<'a>(s: &'a str, list: &[&str]) -> Option<&'a str> {
    list.iter().find_map(|p| s.strip_suffix(p))
}

fn unquote(s: &str) -> &str {
    let t = s.trim();
    for q in ['"', '\'', '\u{201c}', '\u{201d}'] {
        if t.len() >= 2 * q.len_utf8() && t.starts_with(q) && (t.ends_with(q) || t.ends_with('\u{201d}')) {
            let end = t.char_indices().next_back().map_or(t.len(), |(i, _)| i);
            return t[q.len_utf8()..end].trim();
        }
    }
    t
}

/// Read a request for a file by what is in it or what it is called. `None` for everything
/// else: the wording has to name a kind of file ("doc", "pdf", "file" ...) or the user's
/// files as a whole, so "find cats on youtube" stays a web search.
pub fn parse(prompt: &str) -> Option<Ask> {
    let clean = crate::reflex::strip_conversational_wrappers(prompt);
    let low = clean.trim().trim_end_matches(['.', '!', '?']).trim().to_ascii_lowercase();
    if low.len() > 200 {
        return None;
    }
    const FILES: &[&str] = &[
        "my files", "my documents", "my docs", "my pc", "my computer", "this pc", "this computer",
        "the pc", "the computer", "all my files", "all files", "my drive", "my stuff",
    ];

    // "search my files for X", "look through my documents for X"
    if let Some(rest) = strip_prefix_any(&low, &["search ", "look through ", "look in ", "check ", "search through "])
        && let Some(rest) = strip_prefix_any(rest, FILES)
        && let Some(terms) = strip_prefix_any(rest, &[" for ", " to find "])
    {
        return ask(terms, &[], false, false);
    }

    let (verb_open, rest) = if let Some(r) = strip_prefix_any(&low, &["open up ", "open ", "pull up ", "bring up "]) {
        (true, r)
    } else {
        let r = strip_prefix_any(
            &low,
            &[
                "find me ", "find ", "search for ", "look for ", "locate ", "show me ", "show ",
                "where is ", "where's ", "where are ", "where did i put ", "where did i save ",
                "which ", "what ", "get me ", "get ", "i need ", "i'm looking for ", "im looking for ",
            ],
        )?;
        (false, r)
    };

    // "find X in my files"
    for tail in FILES {
        for joint in [" in ", " on ", " anywhere in ", " anywhere on ", " somewhere in ", " somewhere on "] {
            if let Some(terms) = rest.strip_suffix(tail).and_then(|r| r.strip_suffix(joint)) {
                return ask(terms, &[], false, verb_open);
            }
        }
    }

    let rest = strip_prefix_any(rest, &["the ", "my ", "a ", "an ", "any ", "all the ", "all my ", "all ", "that ", "every "])
        .unwrap_or(rest);
    for (kind, extensions, names_only) in KINDS {
        // "<kind> that has X in it", "<kind> about X", "<kind> called X"
        if let Some(after) = rest.strip_prefix(kind).filter(|a| a.starts_with(' ')) {
            let after = after.trim_start();
            let after = strip_prefix_any(after, &["that ", "which ", "where it ", "where i "]).unwrap_or(after);
            const HOLDS: &[&str] = &[
                "has ", "have ", "having ", "with ", "contains ", "contain ", "containing ",
                "mentions ", "mention ", "mentioning ", "says ", "say ", "saying ", "talks about ",
                "talk about ", "is about ", "are about ", "about ", "on ", "includes ", "include ",
                "including ", "wrote about ", "i wrote about ", "i wrote on ", "for ", "regarding ",
                "from ",
            ];
            const NAMED: &[&str] = &["named ", "called ", "titled ", "is named ", "is called ", "name is "];
            if let Some(terms) = strip_prefix_any(after, NAMED) {
                return ask(terms, extensions, true, verb_open);
            }
            if let Some(terms) = strip_prefix_any(after, HOLDS) {
                let terms = strip_prefix_any(terms, &["the words ", "the word ", "the text ", "the phrase "]).unwrap_or(terms);
                let name_tail = strip_suffix_any(terms, &[" in its name", " in the name", " in the title", " in the file name", " in the filename", " in their name"]);
                let terms = name_tail.unwrap_or(terms);
                let terms = strip_suffix_any(terms, &[" in it", " in them", " inside it", " inside", " in the text", " written in it", " somewhere in it"]).unwrap_or(terms);
                return ask(terms, extensions, *names_only || name_tail.is_some(), verb_open);
            }
        }
    }
    for (kind, extensions, _) in KINDS {
        // "find my budget spreadsheet", "open the lease pdf": the words name the file.
        if let Some(terms) = rest.strip_suffix(kind).filter(|t| t.ends_with(' '))
            && !extensions.is_empty()
        {
            return ask(terms, extensions, true, verb_open);
        }
    }
    None
}

fn ask(terms: &str, extensions: &'static [&'static str], name_only: bool, open: bool) -> Option<Ask> {
    let terms = unquote(terms.trim().trim_end_matches(['.', '!', '?']));
    let cleaned: String = terms
        .chars()
        .map(|c| if c.is_alphanumeric() || matches!(c, ' ' | '-' | '_' | '.' | '@' | '#' | '&' | '+') { c } else { ' ' })
        .collect();
    let cleaned = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    (cleaned.chars().filter(|c| c.is_alphanumeric()).count() >= 2).then_some(Ask {
        terms: cleaned,
        extensions,
        name_only,
        open,
    })
}

/// Late-bound COM call (`obj.name(args)`), the way a script would make it.
fn invoke(obj: &IDispatch, name: &str, flags: DISPATCH_FLAGS, args: &[VARIANT]) -> windows::core::Result<VARIANT> {
    unsafe {
        let wide = HSTRING::from(name);
        let names = [PCWSTR(wide.as_ptr())];
        let mut id = 0i32;
        obj.GetIDsOfNames(&GUID::zeroed(), names.as_ptr(), 1, 0x0400, &mut id)?;
        // COM takes the arguments last to first.
        let mut reversed: Vec<VARIANT> = args.iter().rev().cloned().collect();
        let params = DISPPARAMS {
            rgvarg: reversed.as_mut_ptr(),
            cArgs: reversed.len() as u32,
            ..Default::default()
        };
        let mut out = VARIANT::default();
        let mut why = EXCEPINFO::default();
        // What went wrong inside the object is in `why`; the call itself says only "exception".
        obj.Invoke(id, &GUID::zeroed(), 0x0400, flags, &params, Some(&mut out), Some(&mut why), None)
            .map_err(|e| if why.scode < 0 { windows::core::Error::from(windows::core::HRESULT(why.scode)) } else { e })?;
        Ok(out)
    }
}

/// The open link to Windows Search. Opening one takes ~180 ms, a query on it ~100 ms, so it
/// is kept for the next request. (An apartment object reached through COM's own proxy: any
/// thread of this process may call it.)
struct Link(IDispatch);
unsafe impl Send for Link {}
static LINK: std::sync::Mutex<Option<Link>> = std::sync::Mutex::new(None);

/// What a query comes back with while the Windows Search service does not run.
const SEARCH_OFF: windows::core::HRESULT = windows::core::HRESULT(0x8004_1820_u32 as i32);

fn fail(what: &str, e: windows::core::Error) -> String {
    let msg = e.message();
    if msg.trim().is_empty() { what.to_string() } else { format!("{what}: {}", msg.trim()) }
}

fn connect() -> Result<IDispatch, String> {
    unsafe {
        let clsid = CLSIDFromProgID(windows::core::w!("ADODB.Connection"))
            .map_err(|e| fail("Windows Search is not available", e))?;
        let conn: IDispatch = CoCreateInstance(&clsid, None, CLSCTX_ALL)
            .map_err(|e| fail("Windows Search is not available", e))?;
        invoke(
            &conn,
            "Open",
            DISPATCH_METHOD,
            &[VARIANT::from("Provider=Search.CollatorDSO;Extended Properties='Application=Windows';")],
        )
        .map_err(|e| fail("Windows Search is not running", e))?;
        Ok(conn)
    }
}

/// Run one query against the index and return the first column of every row.
fn query(sql: &str) -> Result<Vec<String>, String> {
    let mut link = LINK.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(Link(conn)) = link.as_ref()
        && let Ok(rows) = query_on(conn, sql)
    {
        return Ok(rows);
    }
    // No link yet, or the kept one went stale (the search service restarted).
    let conn = connect()?;
    let rows = query_on(&conn, sql);
    *link = rows.is_ok().then_some(Link(conn));
    rows
}

fn query_on(conn: &IDispatch, sql: &str) -> Result<Vec<String>, String> {
    {
        let rows = invoke(conn, "Execute", DISPATCH_METHOD, &[VARIANT::from(sql)])
            .map_err(|e| if e.code() == SEARCH_OFF { "Windows Search is turned off".into() } else { fail("Windows Search refused the query", e) });
        rows.and_then(|rows| {
            let rs = IDispatch::try_from(&rows).map_err(|e| fail("Windows Search gave no result set", e))?;
            let at_end = invoke(&rs, "EOF", DISPATCH_PROPERTYGET, &[])
                .ok()
                .and_then(|v| bool::try_from(&v).ok())
                .unwrap_or(true);
            if at_end {
                return Ok(Vec::new());
            }
            // GetString(adClipString, all rows, column delimiter, row delimiter, null text)
            let text = invoke(
                &rs,
                "GetString",
                DISPATCH_METHOD,
                &[VARIANT::from(2i32), VARIANT::from(-1i32), VARIANT::from("\t"), VARIANT::from("\n"), VARIANT::from("")],
            )
            .map_err(|e| fail("Windows Search could not be read", e))?;
            let text = BSTR::try_from(&text).map(|b| b.to_string()).unwrap_or_default();
            Ok(text
                .lines()
                .filter_map(|l| l.split('\t').next())
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .map(str::to_string)
                .collect())
        })
    }
}

fn sql_for(ask: &Ask, all_words: bool) -> String {
    let like: String = ask.terms.replace('\'', "''").replace('[', "[[]").replace('%', "[%]").replace('_', "[_]");
    let phrase = ask.terms.replace(['\'', '"'], " ");
    let contains = if all_words {
        phrase.split_whitespace().map(|w| format!("\"{w}\"")).collect::<Vec<_>>().join(" AND ")
    } else {
        format!("\"{phrase}\"")
    };
    let name = if all_words {
        like.split_whitespace().map(|w| format!("System.FileName LIKE '%{w}%'")).collect::<Vec<_>>().join(" AND ")
    } else {
        format!("System.FileName LIKE '%{like}%'")
    };
    let wanted = if ask.name_only {
        format!("({name})")
    } else {
        format!("(CONTAINS(System.Search.Contents, '{contains}') OR ({name}))")
    };
    let kinds = if ask.extensions.is_empty() {
        String::new()
    } else {
        let list = ask.extensions.iter().map(|e| format!("System.FileExtension = '.{e}'")).collect::<Vec<_>>().join(" OR ");
        format!(" AND ({list})")
    };
    format!(
        "SELECT TOP 80 System.ItemPathDisplay FROM SystemIndex WHERE SCOPE='file:' \
         AND System.ItemType <> 'Directory' AND {wanted}{kinds} \
         ORDER BY System.Search.Rank DESC, System.DateModified DESC"
    )
}

fn extension(path: &str) -> String {
    let name = path.rsplit('\\').next().unwrap_or(path);
    name.rsplit_once('.').map_or(String::new(), |(_, e)| e.to_ascii_lowercase())
}

/// The index also covers program folders, caches and source trees: a document a person
/// wrote goes ahead of a matching line in a build log.
fn weight(path: &str, ask: &Ask) -> i32 {
    let low = path.to_ascii_lowercase();
    let mut w = 0;
    if DOCUMENTS.contains(&extension(path).as_str()) {
        w += 4;
    }
    if ["docx", "doc", "pdf", "xlsx", "pptx", "odt", "rtf"].contains(&extension(path).as_str()) {
        w += 3;
    }
    if ["\\documents\\", "\\desktop\\", "\\downloads\\", "\\onedrive"].iter().any(|d| low.contains(d)) {
        w += 2;
    }
    if [
        "\\appdata\\", "\\node_modules\\", "\\.git\\", "\\target\\", "\\build\\", "\\dist\\", "\\__pycache__\\",
        "\\.cargo\\", "\\.venv\\", "\\site-packages\\", "\\programdata\\", "\\windows\\", "\\program files",
        "\\.claude\\", "\\cache\\", "\\.cache\\", "\\$recycle.bin\\",
    ]
    .iter()
    .any(|d| low.contains(d))
    {
        w -= 8;
    }
    let name = low.rsplit('\\').next().unwrap_or("");
    if name.contains(&ask.terms.to_ascii_lowercase()) {
        w += 3;
    }
    w
}

/// Files that hold or are named after the asked words, best first (at most `max`).
pub fn search(ask: &Ask, max: usize) -> Result<Vec<Found>, String> {
    let mut paths = query(&sql_for(ask, false))?;
    if paths.is_empty() && ask.terms.contains(' ') {
        // Not as one phrase: every word, anywhere in the file.
        paths = query(&sql_for(ask, true))?;
    }
    let mut ranked: Vec<(i32, usize, String)> =
        paths.into_iter().enumerate().map(|(i, p)| (weight(&p, ask), i, p)).collect();
    // Stable on the index's own order (rank, then newest) within one weight.
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked.dedup_by(|a, b| a.2.eq_ignore_ascii_case(&b.2));
    Ok(ranked.into_iter().take(max).map(|(_, _, path)| Found { path }).collect())
}

/// True for a file that opens in a viewer or editor (never a program, script or shortcut).
pub fn opens_safely(path: &str) -> bool {
    let ext = extension(path);
    DOCUMENTS.contains(&ext.as_str()) || IMAGE.contains(&ext.as_str())
}

/// Show the file selected in its folder.
pub fn reveal(path: &str) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    if path.contains(['"', '\0']) {
        return Err("odd file name".into());
    }
    std::process::Command::new("explorer.exe")
        .raw_arg(format!("/select,\"{path}\""))
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("could not open the folder: {e}"))
}

/// The lines to show and the sentence to say for a result.
pub fn describe(ask: &Ask, found: &[Found]) -> (String, String) {
    let Some(top) = found.first() else {
        let line = format!("No file with {:?}", ask.terms);
        return (line.clone(), line);
    };
    let list = found
        .iter()
        .map(|f| if f.folder().is_empty() { f.name().to_string() } else { format!("{}  ({})", f.name(), f.folder()) })
        .collect::<Vec<_>>()
        .join("\n");
    let said = if found.len() == 1 {
        format!("Found {}", top.name())
    } else {
        format!("Found {} files. Top one: {}", found.len(), top.name())
    };
    (list, said)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn got(prompt: &str) -> Option<(String, bool, bool, bool)> {
        parse(prompt).map(|a| (a.terms, !a.extensions.is_empty(), a.name_only, a.open))
    }

    fn any(terms: &str) -> Option<(String, bool, bool, bool)> {
        Some((terms.to_string(), false, false, false))
    }

    #[test]
    fn requests_for_a_file_by_what_is_in_it() {
        assert_eq!(got("find the doc that has invoice in it"), any("invoice"));
        assert_eq!(got("find a document containing quarterly report"), any("quarterly report"));
        assert_eq!(got("Find the file with \"galvo board\" in it."), any("galvo board"));
        assert_eq!(got("which file mentions telnyx"), any("telnyx"));
        assert_eq!(got("search my files for robot laser"), any("robot laser"));
        assert_eq!(got("find polymarket in my documents"), any("polymarket"));
        assert_eq!(got("can you find the doc about the weather bot?"), any("the weather bot"));
        assert_eq!(got("where is the file that says hello world"), any("hello world"));
        assert_eq!(got("find the pdf that mentions warranty"), Some(("warranty".into(), true, false, false)));
        assert_eq!(got("find my budget spreadsheet"), Some(("budget".into(), true, true, false)));
        assert_eq!(got("find the doc called meeting notes"), Some(("meeting notes".into(), false, true, false)));
        assert_eq!(got("find files with lease in the name"), Some(("lease".into(), false, true, false)));
        assert_eq!(got("open the doc that has invoice in it"), Some(("invoice".into(), false, false, true)));
        assert_eq!(got("open the lease pdf"), Some(("lease".into(), true, true, true)));
    }

    #[test]
    fn other_requests_are_left_alone() {
        for prompt in [
            "find cats on youtube",
            "find a good pizza place",
            "open notepad",
            "open my documents folder",
            "open file explorer",
            "search for rust tutorials",
            "what is the weather",
            "which is better, tea or coffee",
            "find the file menu",
            "show me my downloads",
            "open the doc",
            "find the doc that has x in it", // one letter is not a search
        ] {
            assert_eq!(parse(prompt), None, "{prompt}");
        }
    }

    #[test]
    fn the_query_escapes_what_was_said() {
        let a = Ask { terms: "o'brien 50%".into(), extensions: PDF, name_only: false, open: false };
        let sql = sql_for(&a, false);
        assert!(sql.contains("'\"o brien 50%\"'"), "{sql}");
        assert!(sql.contains("LIKE '%o''brien 50[%]%'"), "{sql}");
        assert!(sql.contains("System.FileExtension = '.pdf'"), "{sql}");
        assert!(sql_for(&a, true).contains("\"o\" AND \"brien\" AND \"50%\""));
    }

    #[test]
    fn documents_rank_above_caches() {
        let a = Ask { terms: "invoice".into(), extensions: &[], name_only: false, open: false };
        assert!(weight(r"C:\Users\me\Documents\invoice march.pdf", &a) > weight(r"C:\Users\me\AppData\Local\app\log.txt", &a));
        assert!(opens_safely(r"C:\x\a.PDF") && !opens_safely(r"C:\x\a.exe") && !opens_safely(r"C:\x\a.lnk"));
    }
}
