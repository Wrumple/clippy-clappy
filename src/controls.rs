//! The controls of the window in front, read in one UI Automation call, plus the few things
//! a spoken command needs from them: find one by name, read or flip its state, bring it on
//! screen. Password fields are never listed.

use crate::capture::Rect;
use crate::ground;
use crate::privacy::pid_of;
use windows::Win32::Foundation::{HWND, LPARAM};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::UI::Accessibility::*;
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GA_ROOTOWNER, GWL_STYLE, GetAncestor, GetWindowLongW, IsIconic, IsWindowVisible,
    WS_CAPTION,
};
use windows::core::{BOOL, Interface};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Text,
    Check,
    Radio,
    Combo,
    ListItem,
    Tab,
    MenuItem,
    Button,
    Link,
    TreeItem,
    List,
    Group,
}

/// What a command wants a control for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Takes typed text.
    Text,
    /// Has an on/off state.
    Check,
    /// One of several options: list item, radio button, tab, tree item, menu item.
    Choice,
    /// Holds options: drop-down, list, group.
    Container,
    /// Leads somewhere inside the app: menu, tab, tree item.
    Nav,
    /// Anything a click acts on.
    Click,
}

impl Kind {
    pub fn is(self, role: Role) -> bool {
        match role {
            Role::Text => self == Kind::Text,
            Role::Check => self == Kind::Check,
            Role::Choice => matches!(
                self,
                Kind::ListItem | Kind::Radio | Kind::Tab | Kind::TreeItem | Kind::MenuItem
            ),
            Role::Container => matches!(self, Kind::Combo | Kind::List | Kind::Group),
            Role::Nav => matches!(self, Kind::MenuItem | Kind::Tab | Kind::TreeItem),
            Role::Click => !matches!(self, Kind::List | Kind::Group),
        }
    }

    /// Space or Enter typed here presses the control instead of entering text.
    pub fn eats_typing(self) -> bool {
        matches!(self, Kind::Button | Kind::Check | Kind::Radio | Kind::Link | Kind::Tab)
    }

    pub fn label(self) -> &'static str {
        match self {
            Kind::Text => "text field",
            Kind::Check => "check box",
            Kind::Radio => "radio button",
            Kind::Combo => "drop-down",
            Kind::ListItem => "list item",
            Kind::Tab => "tab",
            Kind::MenuItem => "menu item",
            Kind::Button => "button",
            Kind::Link => "link",
            Kind::TreeItem => "tree item",
            Kind::List => "list",
            Kind::Group => "group",
        }
    }
}

#[allow(non_upper_case_globals)]
fn kind_of(ctype: UIA_CONTROLTYPE_ID) -> Option<Kind> {
    Some(match ctype {
        UIA_EditControlTypeId | UIA_DocumentControlTypeId => Kind::Text,
        UIA_CheckBoxControlTypeId => Kind::Check,
        UIA_RadioButtonControlTypeId => Kind::Radio,
        UIA_ComboBoxControlTypeId => Kind::Combo,
        UIA_ListItemControlTypeId | UIA_DataItemControlTypeId => Kind::ListItem,
        UIA_TabItemControlTypeId => Kind::Tab,
        UIA_MenuItemControlTypeId => Kind::MenuItem,
        UIA_ButtonControlTypeId | UIA_SplitButtonControlTypeId => Kind::Button,
        UIA_HyperlinkControlTypeId => Kind::Link,
        UIA_TreeItemControlTypeId => Kind::TreeItem,
        UIA_ListControlTypeId => Kind::List,
        UIA_GroupControlTypeId => Kind::Group,
        _ => return None,
    })
}

#[derive(Clone)]
pub struct Control {
    pub name: String,
    pub kind: Kind,
    /// Physical screen pixels.
    pub rect: Rect,
    /// On screen with a real size (a closed menu's items are listed but not visible).
    pub visible: bool,
    pub enabled: bool,
    el: IUIAutomationElement,
}

impl Control {
    pub fn center(&self) -> (i32, i32) {
        ((self.rect.l + self.rect.r) / 2, (self.rect.t + self.rect.b) / 2)
    }

    pub fn area(&self) -> i64 {
        i64::from(self.rect.w().max(0)) * i64::from(self.rect.h().max(0))
    }

    /// Read position and visibility again (after a scroll, or once a menu has opened).
    pub fn refresh(&mut self) {
        unsafe {
            if let Ok(rc) = self.el.CurrentBoundingRectangle() {
                self.rect = Rect { l: rc.left, t: rc.top, r: rc.right, b: rc.bottom };
            }
            let off = self.el.CurrentIsOffscreen().map(|b| b.as_bool()).unwrap_or(true);
            self.visible = !off && self.rect.w() > 2 && self.rect.h() > 2;
        }
    }

    /// What sits under the control's centre is the control itself or the menu or list that
    /// holds it. Settles the cases where a toolkit calls a shown item "off screen" (WinForms:
    /// the last item of an open menu).
    pub fn is_under_its_center(&self) -> bool {
        if self.rect.w() <= 2 || self.rect.h() <= 2 {
            return false;
        }
        let (x, y) = self.center();
        unsafe {
            let Some(uia) = automation() else { return false };
            let Ok(at) = uia.ElementFromPoint(windows::Win32::Foundation::POINT { x, y }) else {
                return false;
            };
            if at.CurrentProcessId().ok() != self.el.CurrentProcessId().ok() {
                return false;
            }
            let ctype = at.CurrentControlType().unwrap_or_default();
            let name = at.CurrentName().map(|b| b.to_string()).unwrap_or_default();
            if kind_of(ctype) == Some(self.kind) && name.trim() == self.name {
                return true;
            }
            // The holder answers for its rows when they are not hit-testable themselves.
            #[allow(non_upper_case_globals)]
            let holder = matches!(
                ctype,
                UIA_MenuControlTypeId | UIA_ListControlTypeId | UIA_TreeControlTypeId | UIA_DataGridControlTypeId
            );
            let Ok(rc) = at.CurrentBoundingRectangle() else { return false };
            holder
                && rc.left <= self.rect.l
                && rc.top <= self.rect.t
                && rc.right >= self.rect.r
                && rc.bottom >= self.rect.b
        }
    }

    fn pattern<T: Interface>(&self, id: UIA_PATTERN_ID) -> Option<T> {
        unsafe { self.el.GetCurrentPattern(id).ok()?.cast::<T>().ok() }
    }

    /// On/off state of a check box, switch or radio button.
    pub fn checked(&self) -> Option<bool> {
        unsafe {
            if let Some(t) = self.pattern::<IUIAutomationTogglePattern>(UIA_TogglePatternId) {
                return t.CurrentToggleState().ok().map(|s| s == ToggleState_On);
            }
            let s = self.pattern::<IUIAutomationSelectionItemPattern>(UIA_SelectionItemPatternId)?;
            s.CurrentIsSelected().ok().map(|b| b.as_bool())
        }
    }

    pub fn can_toggle(&self) -> bool {
        self.pattern::<IUIAutomationTogglePattern>(UIA_TogglePatternId).is_some()
    }

    pub fn toggle(&self) -> bool {
        self.pattern::<IUIAutomationTogglePattern>(UIA_TogglePatternId)
            .is_some_and(|t| unsafe { t.Toggle() }.is_ok())
    }

    pub fn select(&self) -> bool {
        self.pattern::<IUIAutomationSelectionItemPattern>(UIA_SelectionItemPatternId)
            .is_some_and(|s| unsafe { s.Select() }.is_ok())
    }

    pub fn scroll_into_view(&self) -> bool {
        self.pattern::<IUIAutomationScrollItemPattern>(UIA_ScrollItemPatternId)
            .is_some_and(|s| unsafe { s.ScrollIntoView() }.is_ok())
    }

    /// Open a drop-down or menu without the mouse.
    pub fn expand(&self) -> bool {
        self.pattern::<IUIAutomationExpandCollapsePattern>(UIA_ExpandCollapsePatternId)
            .is_some_and(|e| unsafe { e.Expand() }.is_ok())
    }

    pub fn has_focus(&self) -> bool {
        unsafe { self.el.CurrentHasKeyboardFocus() }.map(|b| b.as_bool()).unwrap_or(false)
    }

    pub fn focus(&self) -> bool {
        unsafe { self.el.SetFocus() }.is_ok()
    }

    /// False for text that can only be read (a web page's document, a read-only box).
    pub fn editable(&self) -> bool {
        match self.pattern::<IUIAutomationValuePattern>(UIA_ValuePatternId) {
            Some(v) => !unsafe { v.CurrentIsReadOnly() }.map(|b| b.as_bool()).unwrap_or(false),
            None => true,
        }
    }
}

/// Lowercase, without accelerator marks, trailing colons or dots, single-spaced.
pub fn normalize_name(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .filter(|c| *c != '&')
        .map(|c| if c.is_whitespace() { ' ' } else { c.to_ascii_lowercase() })
        .collect();
    let t = cleaned.trim().trim_end_matches([':', '.', '\u{2026}', '*']).trim();
    t.split(' ').filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

/// How well a spoken name fits a control's name: 100 the same, 85 the name starts with it
/// ("zoom in" for "Zoom in Ctrl+Plus"), 70 every spoken word is a word of the name, 0 no fit.
/// Never a fit inside a word ("art" is not "Start").
pub fn name_score(query: &str, name: &str) -> u32 {
    let (q, n) = (normalize_name(query), normalize_name(name));
    if q.is_empty() || n.is_empty() {
        return 0;
    }
    if q == n {
        return 100;
    }
    let words = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_string)
            .collect()
    };
    let (qw, nw) = (words(&q), words(&n));
    if qw.is_empty() {
        return 0;
    }
    if qw == nw {
        return 100;
    }
    if nw.len() > qw.len() && nw[..qw.len()] == qw[..] {
        return 85;
    }
    if qw.iter().all(|w| nw.contains(w)) {
        return 70;
    }
    0
}

pub struct Snapshot {
    pub controls: Vec<Control>,
    pub title: String,
    pub process: String,
}

impl Snapshot {
    /// The control that best answers to `query` in `role`: best name fit, then what is on
    /// screen, then the more specific kind of control.
    pub fn best(&self, query: &str, role: Role) -> Option<(&Control, u32)> {
        let rank = |c: &Control| -> u32 {
            match (role, c.kind) {
                (Role::Click, Kind::Button | Kind::Link) => 3,
                (Role::Click, Kind::Text | Kind::Combo) => 1,
                (Role::Choice, Kind::ListItem | Kind::Radio) => 3,
                _ => 2,
            }
        };
        self.controls
            .iter()
            .filter(|c| c.kind.is(role) || (role == Role::Check && c.kind == Kind::Button))
            .filter_map(|c| {
                let s = name_score(query, &c.name);
                (s >= 70).then_some((c, s))
            })
            // A button counts as a switch only when it has an on/off state (asked last: it
            // is a call into the other app).
            .filter(|(c, _)| c.kind.is(role) || c.can_toggle())
            .max_by_key(|(c, s)| (*s, c.visible, c.enabled, rank(c)))
    }

    /// Where text goes when no field is named and the keyboard is not in one: the window's
    /// only editor, or the one that dwarfs the others (a document next to a search box).
    pub fn main_editor(&self) -> Option<&Control> {
        let mut editors = self.editors();
        editors.sort_by_key(|c| std::cmp::Reverse(c.area()));
        match editors.as_slice() {
            [only] => Some(only),
            [big, next, ..] if big.area() >= 3 * next.area() => Some(big),
            _ => None,
        }
    }

    /// Text controls a user could type into right now.
    pub fn editors(&self) -> Vec<&Control> {
        self.controls
            .iter()
            .filter(|c| c.kind == Kind::Text && c.visible && c.enabled && c.editable())
            .collect()
    }
}

fn automation() -> Option<IUIAutomation> {
    unsafe {
        let uia: IUIAutomation =
            CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok()?;
        if let Ok(u3) = uia.cast::<IUIAutomation3>() {
            let _ = u3.SetAutoSetFocus(false);
        }
        Some(uia)
    }
}

/// Visible top-level windows of one process, front to back: the app window and whatever it
/// has popped up over itself (an open menu, a drop-down list, a dialog).
fn windows_of(pid: u32, main: isize) -> Vec<HWND> {
    struct Find {
        pid: u32,
        main: isize,
        out: Vec<isize>,
    }
    unsafe extern "system" fn visit(h: HWND, lp: LPARAM) -> BOOL {
        let f = unsafe { &mut *(lp.0 as *mut Find) };
        if unsafe { IsWindowVisible(h) }.as_bool()
            && !unsafe { IsIconic(h) }.as_bool()
            && pid_of(h) == f.pid
        {
            // The app's other main windows (a second terminal, another document) are not
            // part of this one: only what it owns, and captionless pop-ups.
            let owner = unsafe { GetAncestor(h, GA_ROOTOWNER) };
            let style = unsafe { GetWindowLongW(h, GWL_STYLE) } as u32;
            let captioned = style & WS_CAPTION.0 == WS_CAPTION.0;
            if h.0 as isize == f.main || owner.0 as isize == f.main || !captioned {
                f.out.push(h.0 as isize);
            }
        }
        BOOL::from(f.out.len() < 8)
    }
    let mut f = Find { pid, main, out: Vec::new() };
    unsafe {
        let _ = EnumWindows(Some(visit), LPARAM(&mut f as *mut Find as isize));
    }
    f.out.into_iter().map(|h| HWND(h as *mut _)).collect()
}

/// Read the controls of the window in front. `None` when that window is private, or one
/// whose toolkit does not describe its controls (Qt): the caller falls back to the screen.
pub fn snapshot(extra_private: &[String]) -> Option<Snapshot> {
    const MAX_ELEMENTS: i32 = 1500;
    let fg = ground::resolve_window("foreground", extra_private)?;
    if ground::is_qt_class(&fg.class) {
        return None;
    }
    let uia = automation()?;
    let mut controls: Vec<Control> = Vec::new();
    unsafe {
        let cache = uia.CreateCacheRequest().ok()?;
        for prop in [
            UIA_NamePropertyId,
            UIA_ControlTypePropertyId,
            UIA_BoundingRectanglePropertyId,
            UIA_IsOffscreenPropertyId,
            UIA_IsPasswordPropertyId,
            UIA_IsEnabledPropertyId,
        ] {
            let _ = cache.AddProperty(prop);
        }
        // Only the kinds listed in `kind_of`: asking for everything also hauls every line of
        // text and every pane across (a terminal, a long page).
        let mut wanted: Option<IUIAutomationCondition> = None;
        for ctype in [
            UIA_EditControlTypeId,
            UIA_DocumentControlTypeId,
            UIA_CheckBoxControlTypeId,
            UIA_RadioButtonControlTypeId,
            UIA_ComboBoxControlTypeId,
            UIA_ListItemControlTypeId,
            UIA_DataItemControlTypeId,
            UIA_TabItemControlTypeId,
            UIA_MenuItemControlTypeId,
            UIA_ButtonControlTypeId,
            UIA_SplitButtonControlTypeId,
            UIA_HyperlinkControlTypeId,
            UIA_TreeItemControlTypeId,
            UIA_ListControlTypeId,
            UIA_GroupControlTypeId,
        ] {
            let one = uia
                .CreatePropertyCondition(UIA_ControlTypePropertyId, &windows::Win32::System::Variant::VARIANT::from(ctype.0))
                .ok()?;
            wanted = Some(match wanted {
                Some(rest) => uia.CreateOrCondition(&rest, &one).ok()?,
                None => one,
            });
        }
        let everything = wanted?;
        let mut roots = windows_of(fg.pid, fg.hwnd);
        if !roots.iter().any(|h| h.0 as isize == fg.hwnd) {
            roots.push(fg.h());
        }
        for root in roots {
            let Ok(top) = uia.ElementFromHandle(root) else { continue };
            let Ok(found) = top.FindAllBuildCache(TreeScope_Descendants, &everything, &cache)
            else {
                continue;
            };
            let n = found.Length().unwrap_or(0).min(MAX_ELEMENTS);
            for i in 0..n {
                let Ok(el) = found.GetElement(i) else { continue };
                if el.CachedIsPassword().map_or(true, |b| b.as_bool()) {
                    continue;
                }
                let Some(kind) = el.CachedControlType().ok().and_then(kind_of) else {
                    continue;
                };
                let name = el.CachedName().map(|b| b.to_string()).unwrap_or_default();
                let name = name.trim().to_string();
                // An unnamed text box is still somewhere to type; anything else needs a name.
                if name.len() > 120 || (name.is_empty() && kind != Kind::Text) {
                    continue;
                }
                let rc = el.CachedBoundingRectangle().unwrap_or_default();
                let rect = Rect { l: rc.left, t: rc.top, r: rc.right, b: rc.bottom };
                let off = el.CachedIsOffscreen().map(|b| b.as_bool()).unwrap_or(false);
                let visible = !off && rect.w() > 2 && rect.h() > 2;
                let enabled = el.CachedIsEnabled().map(|b| b.as_bool()).unwrap_or(true);
                if controls
                    .iter()
                    .any(|c| c.kind == kind && c.name == name && c.rect == rect && c.visible == visible)
                {
                    continue;
                }
                controls.push(Control { name, kind, rect, visible, enabled, el });
            }
        }
    }
    Some(Snapshot { controls, title: fg.title, process: fg.process })
}

/// Kind and name of the control holding the keyboard (`None` for a kind not listed here:
/// a canvas, a terminal, a game).
pub fn focused() -> Option<(Kind, String)> {
    unsafe {
        let el = automation()?.GetFocusedElement().ok()?;
        if el.CurrentIsPassword().map_or(true, |b| b.as_bool()) {
            return Some((Kind::Text, String::new()));
        }
        let kind = kind_of(el.CurrentControlType().ok()?)?;
        let name = el.CurrentName().map(|b| b.to_string()).unwrap_or_default();
        Some((kind, name.trim().to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `cargo test --lib snapshot_cost -- --ignored --nocapture` with the window to measure
    /// in front: how long reading its controls takes.
    #[test]
    #[ignore]
    fn snapshot_cost() {
        crate::capture::process_setup();
        std::thread::sleep(std::time::Duration::from_secs(
            std::env::var("SNAPSHOT_DELAY").ok().and_then(|s| s.parse().ok()).unwrap_or(0),
        ));
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let snap = snapshot(&[]);
            let ms = t.elapsed().as_millis();
            match snap {
                Some(s) => println!("{} controls in {ms} ms ({} / {})", s.controls.len(), s.process, s.title.chars().take(40).collect::<String>()),
                None => {
                    let fg = ground::resolve_window("foreground", &[]);
                    println!(
                        "no snapshot in {ms} ms ({:?})",
                        fg.map(|w| (w.process, w.class, w.title.chars().take(30).collect::<String>()))
                    );
                }
            }
        }
    }

    #[test]
    fn names_match_on_whole_words_only() {
        assert_eq!(name_score("remember me", "Remember me"), 100);
        assert_eq!(name_score("color", "Color:"), 100);
        assert_eq!(name_score("save", "&Save"), 100);
        assert_eq!(name_score("zoom in", "Zoom in  Ctrl+Plus"), 85);
        assert_eq!(name_score("dark", "Dark mode"), 85);
        assert_eq!(name_score("mode", "Dark mode"), 70);
        assert_eq!(name_score("art", "Start"), 0);
        assert_eq!(name_score("save as", "Save"), 0);
        assert_eq!(name_score("", "Save"), 0);
    }
}
