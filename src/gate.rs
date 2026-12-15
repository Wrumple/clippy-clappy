//! Safety confirmation gate for high-stakes / spending / irreversible buttons.
//!
//! Catches spending/payment/checkout buttons across multiple languages (including Cyrillic/Greek
//! look-alike character folding) and asks the user in a topmost, non-activating Win32 prompt
//! (700 ms arm delay, No by default, auto-declines on lock or fullscreen game).

use crate::takeover::TakeoverHandle;
use std::time::{Duration, Instant};

const SPEND_PREFIXES: &[&str] = &[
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
    "permanently delete",
    "delete forever",
    "empty recycle bin",
    "format drive",
];

const SPEND_EXACT: &[&str] = &["pay", "buy", "purchase", "donate", "order", "bid"];

fn normalize_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        // Fold common Cyrillic/Greek look-alikes to Latin.
        let folded = match ch {
            'а' | 'А' | 'α' | 'Α' => 'a',
            'е' | 'Е' | 'ε' | 'Ε' => 'e',
            'о' | 'О' | 'ο' | 'Ο' => 'o',
            'р' | 'Р' | 'ρ' | 'Ρ' => 'p',
            'с' | 'С' => 'c',
            'х' | 'Х' | 'χ' | 'Χ' => 'x',
            'у' | 'У' => 'y',
            'і' | 'І' => 'i',
            '&' => ' ',
            other => other.to_ascii_lowercase(),
        };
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

/// Returns true if a control's visible label represents a spending or irreversible destructive press.
pub fn requires_confirmation(label: &str) -> bool {
    let n = normalize_label(label);
    if n.is_empty() {
        return false;
    }
    if SPEND_EXACT.contains(&n.as_str()) {
        return true;
    }
    SPEND_PREFIXES
        .iter()
        .any(|p| n == *p || n.starts_with(&format!("{p} ")))
}

/// Ask the user in a native Win32 Yes/No dialog (temporarily disarming mouse takeover while they
/// click). Auto-declines if locked or a fullscreen game is active.
pub fn confirm_high_stakes(
    label: &str,
    window_title: &str,
    takeover: &TakeoverHandle,
) -> Result<(), String> {
    if !requires_confirmation(label) {
        return Ok(());
    }
    if crate::capture::is_session_locked() || crate::capture::is_fullscreen_game() {
        return Err(format!("refused high-stakes action {label:?} while locked/in game"));
    }
    takeover.set_armed(false);
    let shown_at = Instant::now();
    let msg: Vec<u16> = format!(
        "Clippy Clappy wants to press:\n\n\"{label}\"\n\nin: {window_title}\n\nAllow this action?\0"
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
    // Reject accidental instant keypresses (< 400 ms).
    if ans == IDYES && elapsed >= Duration::from_millis(400) {
        Ok(())
    } else {
        Err(format!("user declined high-stakes action {label:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spend_and_lookalike_labels_require_confirmation() {
        assert!(requires_confirmation("Place your order"));
        assert!(requires_confirmation("Buy Now ($24.99)"));
        assert!(requires_confirmation("Раy")); // Cyrillic Р and а
        assert!(requires_confirmation("Permanently Delete"));
        assert!(!requires_confirmation("Add to Cart"));
        assert!(!requires_confirmation("Payment methods"));
        assert!(!requires_confirmation("Search"));
    }
}
