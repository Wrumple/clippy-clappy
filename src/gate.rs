//! Safety gate for buttons that pay or delete for good, and for unapproved apps.
//!
//! Knows both across multiple languages (stripping zero-width and combining characters, folding
//! fullwidth/accented/Cyrillic/Greek look-alikes). A button that pays is never pressed: that press
//! is the person's own. One that deletes for good is asked about in a topmost Win32 prompt (400 ms
//! anti-accidental-click delay, No by default, auto-declines on lock or fullscreen game).

use crate::takeover::TakeoverHandle;
use std::time::{Duration, Instant};

const SPEND_PHRASES: &[&str] = &[
    "place your order",
    "place order",
    "buy now",
    "buy it now",
    "buy for",
    "pay now",
    "pay with",
    "pay and",
    "confirm purchase",
    "confirm and pay",
    "confirm order",
    "confirm payment",
    "complete purchase",
    "complete order",
    "complete payment",
    "submit order",
    "submit payment",
    "order now",
    "place bid",
    "send payment",
    "send money",
    "purchase now",
    "donate now",
    "subscribe and pay",
    "start free trial",
    "comprar ahora",
    "jetzt kaufen",
    "zahlungspflichtig bestellen",
    "acheter maintenant",
    "acquista ora",
    "place your bid",
    "submit bid",
    "confirm bid",
    "confirm and buy",
    "confirm donation",
    "confirm subscription",
    "start subscription",
    "confirm transfer",
    "transfer now",
    "swipe to pay",
    "slide to pay",
];

const DELETE_PHRASES: &[&str] = &[
    "permanently delete",
    "permanently erase",
    "delete permanently",
    "erase permanently",
    "delete account",
    "delete my account",
    "delete everything",
    "erase everything",
    "erase all",
    "factory reset",
    "format disk",
    "delete forever",
    "empty recycle bin",
    "format drive",
];

const SPEND_EXACT: &[&str] = &["pay", "buy", "purchase", "donate", "order", "bid"];
/// A button that begins with one of these does it ("Pay invoice", "Buy ticket", "Donate monthly"),
/// unless the next word says that it only leads to something to read or choose.
const SPEND_FIRST: &[&str] = &["pay", "buy", "purchase", "donate"];
const ONLY_ABOUT: &[&str] = &["again", "later", "history", "method", "methods", "option", "options", "guide", "info", "information", "details", "orders", "from", "or"];
const SPEND_AMOUNT_VERBS: &[&str] = &["pay", "buy", "purchase", "donate", "send", "bid"];

fn is_invisible_or_combining(ch: char) -> bool {
    let u = ch as u32;
    matches!(
        u,
        0x00AD // soft hyphen
        | 0x034F // combining grapheme joiner
        | 0x061C // arabic letter mark
        | 0x180E
        | 0x200B..=0x200F // ZWSP, ZWNJ, ZWJ, LRM, RLM
        | 0x202A..=0x202E // bidi overrides
        | 0x2060..=0x206F // word joiner, invisible operators
        | 0xFE00..=0xFE0F // variation selectors
        | 0xFEFF // BOM / ZWNBSP
        | 0x0300..=0x036F // combining diacritical marks
    )
}

fn fold_char(ch: char) -> char {
    // Fullwidth ASCII letters/digits (`Ａ-Ｚ`, `ａ-ｚ`, `０-９`).
    let u = ch as u32;
    if (0xFF10..=0xFF19).contains(&u) {
        return char::from_u32(u - 0xFF10 + '0' as u32).unwrap_or(ch);
    }
    if (0xFF21..=0xFF3A).contains(&u) {
        return char::from_u32(u - 0xFF21 + 'a' as u32).unwrap_or(ch);
    }
    if (0xFF41..=0xFF5A).contains(&u) {
        return char::from_u32(u - 0xFF41 + 'a' as u32).unwrap_or(ch);
    }
    match ch {
        // Cyrillic & Greek look-alikes + common Latin diacritics
        'а' | 'А' | 'α' | 'Α' | 'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => 'a',
        'е' | 'Е' | 'ε' | 'Ε' | 'è' | 'é' | 'ê' | 'ë' | 'È' | 'É' | 'Ê' | 'Ë' => 'e',
        'о' | 'О' | 'ο' | 'Ο' | 'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' => 'o',
        'р' | 'Р' | 'ρ' | 'Ρ' => 'p',
        'с' | 'С' | 'ç' | 'Ç' => 'c',
        'х' | 'Х' | 'χ' | 'Χ' => 'x',
        'у' | 'У' | 'ý' | 'ÿ' | 'Ý' => 'y',
        'і' | 'І' | 'ì' | 'í' | 'î' | 'ï' | 'Ì' | 'Í' | 'Î' | 'Ï' => 'i',
        'ù' | 'ú' | 'û' | 'ü' | 'Ù' | 'Ú' | 'Û' | 'Ü' => 'u',
        'ñ' | 'Ñ' => 'n',
        '&' => ' ',
        other => other.to_ascii_lowercase(),
    }
}

fn normalize_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch == '\0' || is_invisible_or_combining(ch) {
            continue;
        }
        let folded = fold_char(ch);
        if folded.is_ascii_alphanumeric() {
            out.push(folded);
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

fn contains_word_phrase(haystack: &str, phrase: &str) -> bool {
    if haystack == phrase {
        return true;
    }
    let hb = haystack.as_bytes();
    let pb = phrase.as_bytes();
    if pb.len() > hb.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(phrase) {
        let idx = start + rel;
        let left_ok = idx == 0 || hb[idx - 1] == b' ';
        let end = idx + pb.len();
        let right_ok = end == hb.len() || hb[end] == b' ';
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Returns true if a control's visible label represents a spending or irreversible destructive press.
pub fn requires_confirmation(label: &str) -> bool {
    let n = normalize_label(label);
    DELETE_PHRASES.iter().any(|p| contains_word_phrase(&n, p)) || pays(label)
}

/// Returns true if a press on a control with this label spends money.
pub fn pays(label: &str) -> bool {
    let n = normalize_label(label);
    if n.is_empty() {
        return false;
    }
    if SPEND_EXACT.contains(&n.as_str()) {
        return true;
    }
    if SPEND_PHRASES.iter().any(|p| contains_word_phrase(&n, p)) {
        return true;
    }
    let mut first = n.split_whitespace();
    if first.next().is_some_and(|w| SPEND_FIRST.contains(&w)) && first.next().is_some_and(|w| !ONLY_ABOUT.contains(&w)) && first.count() <= 4 {
        return true;
    }
    // Catch `"Pay $50"`, `"Buy $19.99"`, `"Donate 10 USD"`, `"Pay €20"` anywhere in the label.
    let words: Vec<&str> = n.split_whitespace().collect();
    for pair in words.windows(2) {
        if SPEND_AMOUNT_VERBS.contains(&pair[0])
            && pair[1].chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

/// Whether a press on this label is asked about first; Err, with what the task ends with, for one
/// that pays.
fn asks_first(label: &str) -> Result<bool, String> {
    if pays(label) {
        let label: String = label.trim().chars().filter(|&c| c != '\0').take(80).collect();
        return Err(format!("\"{label}\" pays, so that press is yours. Everything before it is done."));
    }
    Ok(requires_confirmation(label))
}

/// A button that pays is never pressed here, whoever answers what: a Yes in a box on this screen
/// could be another program's click. One that deletes for good is asked about in a native Win32
/// Yes/No dialog (temporarily disarming mouse takeover while they click), which auto-declines if
/// locked or a fullscreen game is active.
pub fn confirm_high_stakes(
    label: &str,
    window_title: &str,
    takeover: &TakeoverHandle,
) -> Result<(), String> {
    if !asks_first(label)? {
        return Ok(());
    }
    prompt_user_confirm("press", label, window_title, takeover)
}

/// Always prompt the user before launching an unallowlisted executable or shell target.
pub fn confirm_untrusted_launch(target: &str, takeover: &TakeoverHandle) -> Result<(), String> {
    prompt_user_confirm("launch", target, "Windows Shell", takeover)
}

fn prompt_user_confirm(
    verb: &str,
    subject: &str,
    context: &str,
    takeover: &TakeoverHandle,
) -> Result<(), String> {
    if crate::capture::is_session_locked() || crate::capture::is_fullscreen_game() {
        return Err(format!(
            "refused high-stakes {verb} {subject:?} while locked/in game"
        ));
    }
    let clean_sub: String = subject.chars().filter(|&c| c != '\0').take(160).collect();
    let clean_ctx: String = context.chars().filter(|&c| c != '\0').take(120).collect();
    takeover.set_armed(false);
    let shown_at = Instant::now();
    let msg: Vec<u16> = format!(
        "Clippy Clappy wants to {verb}:\n\n\"{clean_sub}\"\n\nin: {clean_ctx}\n\nAllow this action?\0"
    )
    .encode_utf16()
    .collect();
    let cap: Vec<u16> = "Clippy Clappy · Confirm\0".encode_utf16().collect();
    use windows::Win32::UI::WindowsAndMessaging::{
        IDYES, MB_DEFBUTTON2, MB_ICONWARNING, MB_SYSTEMMODAL, MB_TOPMOST, MB_YESNO, MessageBoxW,
    };
    use windows::core::PCWSTR;
    let ans = unsafe {
        MessageBoxW(
            None,
            PCWSTR(msg.as_ptr()),
            PCWSTR(cap.as_ptr()),
            MB_YESNO | MB_DEFBUTTON2 | MB_ICONWARNING | MB_TOPMOST | MB_SYSTEMMODAL,
        )
    };
    let elapsed = shown_at.elapsed();
    takeover.set_armed(true);
    // Reject accidental instant keypresses (< 400 ms) or killed/locked post-modal states.
    if takeover.is_killed()
        || crate::capture::is_session_locked()
        || crate::capture::is_fullscreen_game()
    {
        return Err(format!("aborted high-stakes {verb} {clean_sub:?}"));
    }
    if ans == IDYES && elapsed >= Duration::from_millis(400) {
        Ok(())
    } else {
        Err(format!("user declined high-stakes {verb} {clean_sub:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_press_in_other_words_is_asked_about_too() {
        for label in [
            "Delete permanently", "Delete account", "Erase everything", "Factory reset", "Pay invoice", "Pay in full", "Buy ticket", "Buy with 1-Click", "Purchase license",
            "Donate monthly", "Place your bid", "Submit bid", "Confirm and buy", "Confirm transfer", "Slide to pay",
        ] {
            assert!(requires_confirmation(label), "{label}");
        }
        for label in ["Buy again", "Pay later options", "Purchase history", "Delete", "Order history", "Order by name", "Payment", "Buyer protection", "Pay or cancel", "Reset filters"] {
            assert!(!requires_confirmation(label), "{label}");
        }
        assert!(!requires_confirmation("Buy a used laptop from people near you today"), "a headline, no button");
    }

    #[test]
    fn a_button_that_pays_is_never_pressed_and_asks_nobody() {
        for label in ["Place your order", "Buy Now ($24.99)", "Pay", "Раy", "Place your bid", "Start free trial"] {
            assert!(pays(label), "{label}");
            assert!(asks_first(label).unwrap_err().contains("that press is yours"), "{label}");
        }
        for label in ["Delete permanently", "Factory reset", "Add to cart", "Payment methods"] {
            assert!(!pays(label), "{label}");
        }
        assert_eq!(asks_first("Delete permanently"), Ok(true));
        assert_eq!(asks_first("Add to cart"), Ok(false));
    }

    #[test]
    fn spend_and_lookalike_labels_require_confirmation() {
        assert!(requires_confirmation("Place your order"));
        assert!(requires_confirmation("Buy Now ($24.99)"));
        assert!(requires_confirmation("Раy")); // Cyrillic Р and а
        assert!(requires_confirmation("P\u{200B}ay")); // Zero-width space
        assert!(requires_confirmation("P\u{00AD}ay")); // Soft hyphen
        assert!(requires_confirmation("Pa\u{0301}y")); // Combining acute accent
        assert!(requires_confirmation("Pây")); // Precomposed accent
        assert!(requires_confirmation("Ｂｕｙ Ｎｏｗ")); // Fullwidth
        assert!(requires_confirmation("Pay $50"));
        assert!(requires_confirmation("Buy $19.99"));
        assert!(requires_confirmation("1-Click Buy Now"));
        assert!(requires_confirmation("Yes, Permanently Delete"));
        assert!(!requires_confirmation("Add to Cart"));
        assert!(!requires_confirmation("Payment methods"));
        assert!(!requires_confirmation("Search"));
    }
}
