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
    pub const ALL: [Kind; 12] = [
        Kind::Text,
        Kind::Check,
        Kind::Radio,
        Kind::Combo,
        Kind::ListItem,
        Kind::Tab,
        Kind::MenuItem,
        Kind::Button,
        Kind::Link,
        Kind::TreeItem,
        Kind::List,
        Kind::Group,
    ];

    /// The kind [`Kind::label`] names.
    pub fn named(label: &str) -> Option<Kind> {
        Self::ALL.into_iter().find(|k| k.label() == label)
    }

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
        UIA_EditControlTypeId | UIA_DocumentControlTypeId | UIA_SpinnerControlTypeId => Kind::Text,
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
    /// What a text box or drop-down holds, when it was read ([`Read::state`]). A link or a list
    /// item: the words that stand with it (its price, its date).
    pub value: Option<String>,
    /// A switch or box: on. An option, row or tab: picked. Only with [`Read::state`].
    pub on: Option<bool>,
    /// Has an on/off state of its own (a switch drawn as a button too). With [`Read::state`].
    pub toggles: bool,
    /// The name its program knows it by ("SaveButton"). Only with [`Read::whole`].
    pub id: String,
    /// The window it was read in.
    top: isize,
    el: IUIAutomationElement,
}

/// Words that come right after a link or a list item and stand under it or in its line are
/// about it: the price of a product, the date of a mail.
fn stands_with(c: &Control, text: &windows::Win32::Foundation::RECT) -> bool {
    let (r, h) = (c.rect, c.rect.h().max(12));
    let under = (text.left - r.l).abs() <= h && (-4..=h).contains(&(text.top - r.b));
    let in_line = text.top < r.b && text.bottom > r.t && (0..=h * 12).contains(&(text.left - r.r + 4));
    matches!(c.kind, Kind::Link | Kind::ListItem) && c.visible && (under || in_line)
}

/// Carries a UI Automation object to another thread of the same multithreaded apartment.
struct Far<T>(T);
// SAFETY: every thread that touches it has entered the MTA ([`crate::capture::ComMtaGuard`] or
// `process_setup`), where UI Automation's client objects may be called from any thread.
unsafe impl<T> Send for Far<T> {}

/// Runs a call into another app that may not come back until a dialog it opened is closed
/// (a button's Invoke): waited for a moment, then taken as done.
fn bounded(what: impl FnOnce() -> bool + Send + 'static) -> bool {
    let (tx, rx) = std::sync::mpsc::channel();
    let started = std::thread::Builder::new().name("clappy-press".into()).spawn(move || {
        let _com = crate::capture::ComMtaGuard::enter();
        let _ = tx.send(what());
    });
    started.is_ok() && rx.recv_timeout(std::time::Duration::from_millis(700)).unwrap_or(true)
}

impl Control {
    /// The kinds of the elements it sits in, the nearest first.
    fn holders(&self) -> Vec<(UIA_CONTROLTYPE_ID, IUIAutomationElement)> {
        let mut out = Vec::new();
        unsafe {
            let Some(walker) = automation().and_then(|u| u.ControlViewWalker().ok()) else { return out };
            let mut at = self.el.clone();
            while out.len() < 24
                && let Ok(up) = walker.GetParentElement(&at)
            {
                let kind = up.CurrentControlType().unwrap_or_default();
                out.push((kind, up.clone()));
                if kind == UIA_WindowControlTypeId {
                    break;
                }
                at = up;
            }
        }
        out
    }

    /// Part of a window's frame or of another control (a title bar's X, the arrows of a scroll
    /// bar, the arrow of a drop-down): nobody gave it a name of its own.
    pub fn is_fitting(&self) -> bool {
        #[allow(non_upper_case_globals)]
        self.holders().first().is_some_and(|(k, _)| {
            matches!(
                *k,
                UIA_TitleBarControlTypeId
                    | UIA_ScrollBarControlTypeId
                    | UIA_SpinnerControlTypeId
                    | UIA_ComboBoxControlTypeId
                    | UIA_SliderControlTypeId
                    | UIA_ThumbControlTypeId
            )
        })
    }

    /// Something it sits in can be scrolled, so what is out of sight can be brought into it.
    pub fn can_be_scrolled_to(&self) -> bool {
        self.holders().iter().any(|(_, up)| unsafe {
            up.GetCurrentPattern(UIA_ScrollPatternId).ok().and_then(|p| p.cast::<IUIAutomationScrollPattern>().ok()).is_some_and(|p| {
                p.CurrentVerticallyScrollable().is_ok_and(|b| b.as_bool()) || p.CurrentHorizontallyScrollable().is_ok_and(|b| b.as_bool())
            })
        })
    }

    /// The words that show when the pointer rests on it.
    pub fn help(&self) -> String {
        unsafe { self.el.CurrentHelpText() }.map(|b| b.to_string()).unwrap_or_default()
    }

    /// The X in the corner of its window: it ends the window, whatever a page calls "Close".
    pub fn closes_window(&self) -> bool {
        let mut w = windows::Win32::Foundation::RECT::default();
        self.kind == Kind::Button
            && self.name.to_ascii_lowercase().starts_with("close")
            && unsafe { windows::Win32::UI::WindowsAndMessaging::GetWindowRect(HWND(self.top as *mut _), &mut w) }.is_ok()
            && (w.right - self.rect.r).abs() < 24
            && (self.rect.t - w.top).abs() < 24
    }

    pub fn center(&self) -> (i32, i32) {
        ((self.rect.l + self.rect.r) / 2, (self.rect.t + self.rect.b) / 2)
    }

    pub fn area(&self) -> i64 {
        i64::from(self.rect.w().max(0)) * i64::from(self.rect.h().max(0))
    }

    /// Invoke, as a screen reader's "activate": no pointer, and the window may be covered.
    pub fn invoke(&self) -> bool {
        let Some(p) = self.pattern::<IUIAutomationInvokePattern>(UIA_InvokePatternId) else { return false };
        let far = Far(p);
        bounded(move || {
            let far = far;
            unsafe { far.0.Invoke() }.is_ok()
        })
    }

    /// The control's own default action ("Press", "Double Click"), for toolkits with no Invoke.
    pub fn default_action(&self) -> bool {
        let Some(p) = self.pattern::<IUIAutomationLegacyIAccessiblePattern>(UIA_LegacyIAccessiblePatternId) else {
            return false;
        };
        if unsafe { p.CurrentDefaultAction() }.map_or(true, |a| a.is_empty()) {
            return false;
        }
        let far = Far(p);
        bounded(move || {
            let far = far;
            unsafe { far.0.DoDefaultAction() }.is_ok()
        })
    }

    /// Picked, and seen to be: some old lists answer yes to `Select` and stay as they were.
    fn picked(&self) -> bool {
        if !self.select() {
            return false;
        }
        let end = std::time::Instant::now() + std::time::Duration::from_millis(150);
        loop {
            match self.checked() {
                Some(true) | None => return true,
                Some(false) if std::time::Instant::now() >= end => return false,
                _ => std::thread::sleep(std::time::Duration::from_millis(5)),
            }
        }
    }

    /// A click handed to the control's window as a message: the pointer stays where it is and the
    /// window may be covered. For old toolkits, which take it like any other.
    pub fn post_click(&self, top: isize, count: u32) -> bool {
        use windows::Win32::Foundation::{POINT, WPARAM};
        use windows::Win32::Graphics::Gdi::ScreenToClient;
        use windows::Win32::UI::WindowsAndMessaging::{
            CWP_SKIPDISABLED, CWP_SKIPINVISIBLE, CWP_SKIPTRANSPARENT, ChildWindowFromPointEx, PostMessageW,
            WM_LBUTTONDBLCLK, WM_LBUTTONDOWN, WM_LBUTTONUP,
        };
        if !self.visible {
            return false;
        }
        let (x, y) = self.center();
        let client = |h: HWND| {
            let mut p = POINT { x, y };
            let _ = unsafe { ScreenToClient(h, &mut p) };
            p
        };
        let mut h = unsafe { self.el.CurrentNativeWindowHandle() }.unwrap_or_default();
        if h.0.is_null() {
            h = HWND(top as *mut _);
            for _ in 0..32 {
                let c = unsafe { ChildWindowFromPointEx(h, client(h), CWP_SKIPINVISIBLE | CWP_SKIPDISABLED | CWP_SKIPTRANSPARENT) };
                if c.0.is_null() || c == h {
                    break;
                }
                h = c;
            }
        }
        // Only the classic controls: a browser or a modern app draws its own and drops these.
        let class = ground::window_class(h).to_ascii_lowercase();
        if !["listbox", "button", "listview", "treeview", "tabcontrol", "combo"].iter().any(|c| class.contains(c)) {
            return false;
        }
        let p = client(h);
        let at = LPARAM((((p.y as u32 & 0xFFFF) << 16) | (p.x as u32 & 0xFFFF)) as i32 as isize);
        (0..count.clamp(1, 2)).all(|i| unsafe {
            let down = if i == 0 { WM_LBUTTONDOWN } else { WM_LBUTTONDBLCLK };
            PostMessageW(Some(h), down, WPARAM(1), at).is_ok() && PostMessageW(Some(h), WM_LBUTTONUP, WPARAM(0), at).is_ok()
        })
    }

    /// The choices of a classic drop-down, asked of the drop-down itself (closed as it is).
    pub fn combo_items(&self) -> Option<Vec<String>> {
        const CB_GETCOUNT: u32 = 0x0146;
        const CB_GETLBTEXT: u32 = 0x0148;
        const CB_GETLBTEXTLEN: u32 = 0x0149;
        let h = self.combo_window()?;
        let n = ground::ask_window(h, CB_GETCOUNT, 0, 0)?.min(200);
        (0..n)
            .map(|i| {
                let len = ground::ask_window(h, CB_GETLBTEXTLEN, i, 0)?.min(400);
                let mut buf = vec![0u16; len + 2];
                ground::ask_window(h, CB_GETLBTEXT, i, buf.as_mut_ptr() as isize)?;
                let end = buf.iter().position(|&c| c == 0).unwrap_or(0);
                Some(String::from_utf16_lossy(&buf[..end]))
            })
            .collect()
    }

    /// Pick choice `i` of a classic drop-down, telling its window as a person's pick does.
    pub fn combo_pick(&self, i: usize) -> bool {
        use windows::Win32::Foundation::WPARAM;
        use windows::Win32::UI::WindowsAndMessaging::{GetDlgCtrlID, GetParent, PostMessageW, WM_COMMAND};
        const CB_SETCURSEL: u32 = 0x014E;
        const CBN_SELCHANGE: u32 = 1;
        let Some(h) = self.combo_window() else { return false };
        if ground::ask_window(h, CB_SETCURSEL, i, 0) != Some(i) {
            return false;
        }
        unsafe {
            let id = GetDlgCtrlID(h) as u32 & 0xFFFF;
            GetParent(h).is_ok_and(|p| {
                PostMessageW(Some(p), WM_COMMAND, WPARAM(((CBN_SELCHANGE << 16) | id) as usize), LPARAM(h.0 as isize)).is_ok()
            })
        }
    }

    fn combo_window(&self) -> Option<HWND> {
        let h = unsafe { self.el.CurrentNativeWindowHandle() }.ok()?;
        (!h.0.is_null() && ground::window_class(h).to_ascii_lowercase().contains("combobox")).then_some(h)
    }

    /// Press it the way its kind is pressed, without the pointer. False: it offers no way to.
    pub fn press(&self) -> bool {
        match self.kind {
            Kind::Check => self.toggle() || self.invoke() || self.default_action(),
            Kind::Combo => self.expand() || self.invoke() || self.default_action(),
            Kind::MenuItem => (self.expandable() && self.expand()) || self.invoke() || self.default_action(),
            Kind::ListItem | Kind::Tab | Kind::Radio | Kind::TreeItem => {
                self.picked() || (self.checked().is_none() && (self.invoke() || self.default_action()))
            }
            _ => self.invoke() || self.toggle() || self.expand() || self.default_action(),
        }
    }

    /// Open a row: what a double click does.
    pub fn open(&self) -> bool {
        match self.kind {
            Kind::ListItem | Kind::TreeItem => {
                let done = self.invoke() || {
                    self.select();
                    self.default_action()
                };
                done || self.select()
            }
            _ => self.press(),
        }
    }

    /// Opens onto something (a menu with items), and is not open yet.
    pub fn expandable(&self) -> bool {
        self.pattern::<IUIAutomationExpandCollapsePattern>(UIA_ExpandCollapsePatternId).is_some_and(|e| {
            unsafe { e.CurrentExpandCollapseState() }
                .is_ok_and(|s| s == ExpandCollapseState_Collapsed || s == ExpandCollapseState_PartiallyExpanded)
        })
    }

    pub fn collapse(&self) -> bool {
        self.pattern::<IUIAutomationExpandCollapsePattern>(UIA_ExpandCollapsePatternId)
            .is_some_and(|e| unsafe { e.Collapse() }.is_ok())
    }

    /// The text it holds now.
    pub fn text(&self) -> Option<String> {
        let v = self.pattern::<IUIAutomationValuePattern>(UIA_ValuePatternId)?;
        unsafe { v.CurrentValue() }.ok().map(|b| b.to_string())
    }

    /// Put `text` in it without the keyboard. True only when it reads back as asked.
    pub fn set_text(&self, text: &str) -> bool {
        if !self.editable() {
            return false;
        }
        let holds = |ms: u64| {
            // The app takes it when it gets to it: a busy one, a moment later.
            let end = std::time::Instant::now() + std::time::Duration::from_millis(ms);
            loop {
                if self.text().is_some_and(|now| now.split_whitespace().eq(text.split_whitespace())) {
                    return true;
                }
                if std::time::Instant::now() >= end {
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        };
        if let Some(v) = self.pattern::<IUIAutomationValuePattern>(UIA_ValuePatternId) {
            let (far, want) = (Far(v), text.to_string());
            if bounded(move || {
                let far = far;
                unsafe { far.0.SetValue(&windows::core::BSTR::from(want.as_str())) }.is_ok()
            }) && holds(if ground::window_class(HWND(self.top as *mut _)).starts_with("Chrome_WidgetWin") { 1_500 } else { 120 })
            {
                return true;
            }
        }
        // Some classic edit boxes say yes and keep what they had: put in as a paste would.
        self.edit_window().is_some_and(|h| ground::replace_text_in_edit(h, text)) && holds(400)
    }

    /// The control's own window, when it is a classic edit box.
    fn edit_window(&self) -> Option<HWND> {
        let h = unsafe { self.el.CurrentNativeWindowHandle() }.ok()?;
        (!h.0.is_null() && ground::window_class(h).to_ascii_lowercase().contains("edit")).then_some(h)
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
    pub hwnd: isize,
    /// Short text on the window that is no control: totals, messages. With [`Read::state`].
    pub texts: Vec<String>,
    /// The page's own headings, the first ones.
    pub headings: Vec<String>,
    /// Every text it shows, however long, with the program's name for it. With [`Read::whole`].
    pub labels: Vec<Label>,
}

/// A text on a window that is no control.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Label {
    pub text: String,
    pub id: String,
    pub rect: Rect,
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
        // The newer object: the older one has no SetAutoSetFocus, and without that every press
        // first tries to bring the window to the front (2 s each on one that can't come).
        let uia: IUIAutomation = CoCreateInstance(&CUIAutomation8, None, CLSCTX_INPROC_SERVER)
            .or_else(|_| CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER))
            .ok()?;
        if let Ok(u2) = uia.cast::<IUIAutomation2>() {
            let _ = u2.SetAutoSetFocus(false);
            let _ = u2.SetConnectionTimeout(2_500);
            let _ = u2.SetTransactionTimeout(4_000);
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

/// Which window to read, and how much of it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Read {
    /// This window, wherever it is; `None` = the one in front.
    pub window: Option<isize>,
    /// Each control's value and on/off state too.
    pub state: bool,
    /// All there is, for testing a program rather than using it ([`crate::hunt`]): controls with
    /// no name, their ids, long texts, and a window that has no title.
    pub whole: bool,
}

/// Read the controls of the window in front. `None` when that window is private, or one
/// whose toolkit does not describe its controls (Qt): the caller falls back to the screen.
pub fn snapshot(extra_private: &[String]) -> Option<Snapshot> {
    read(Read::default(), extra_private)
}

/// [`snapshot`] of a given window, with the controls' states when asked.
pub fn read(what: Read, extra_private: &[String]) -> Option<Snapshot> {
    const MAX_ELEMENTS: i32 = 1500;
    let t0 = std::time::Instant::now();
    let fg = match what.window {
        Some(h) if what.whole => ground::window_info(h, extra_private)?,
        Some(h) => ground::list_all_windows(extra_private).into_iter().find(|w| w.hwnd == h)?,
        None => ground::resolve_window("foreground", extra_private)?,
    };
    if ground::is_qt_class(&fg.class) {
        return None;
    }
    let find_ms = t0.elapsed().as_millis();
    let uia = automation()?;
    let mut controls: Vec<Control> = Vec::new();
    // with how many controls came before it
    let mut texts: Vec<(String, windows::Win32::Foundation::RECT, usize)> = Vec::new();
    let mut headings: Vec<String> = Vec::new();
    let mut labels: Vec<Label> = Vec::new();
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
        if what.whole {
            let _ = cache.AddProperty(UIA_AutomationIdPropertyId);
        }
        if what.state {
            for prop in [
                UIA_ValueValuePropertyId,
                UIA_ToggleToggleStatePropertyId,
                UIA_SelectionItemIsSelectedPropertyId,
                UIA_HeadingLevelPropertyId,
            ] {
                let _ = cache.AddProperty(prop);
            }
        }
        // Only the kinds listed in `kind_of`: asking for everything also hauls every line of
        // text and every pane across (a terminal, a long page).
        let mut wanted: Option<IUIAutomationCondition> = None;
        for ctype in [
            UIA_EditControlTypeId,
            UIA_DocumentControlTypeId,
            UIA_SpinnerControlTypeId,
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
        if what.state {
            let text = uia
                .CreatePropertyCondition(UIA_ControlTypePropertyId, &windows::Win32::System::Variant::VARIANT::from(UIA_TextControlTypeId.0))
                .ok()?;
            wanted = Some(uia.CreateOrCondition(&wanted?, &text).ok()?);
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
                let ctype = el.CachedControlType().unwrap_or_default();
                let id = if what.whole { el.CachedAutomationId().map(|b| b.to_string()).unwrap_or_default() } else { String::new() };
                if ctype == UIA_TextControlTypeId {
                    let shown = !el.CachedIsOffscreen().map(|b| b.as_bool()).unwrap_or(true);
                    let text = el.CachedName().map(|b| b.to_string()).unwrap_or_default().trim().to_string();
                    if what.whole && shown && !text.is_empty() && labels.len() < 400 {
                        let rc = el.CachedBoundingRectangle().unwrap_or_default();
                        let rect = Rect { l: rc.left, t: rc.top, r: rc.right, b: rc.bottom };
                        labels.push(Label { text: text.chars().take(500).collect(), id, rect });
                    }
                    if shown && texts.len() < 80 && (2..=60).contains(&text.chars().count()) {
                        let level = el.GetCachedPropertyValueEx(UIA_HeadingLevelPropertyId, true).ok();
                        let heading = level.and_then(|v| i32::try_from(&v).ok()).is_some_and(|l| l > HeadingLevel_None.0);
                        if heading && headings.len() < 3 && !headings.contains(&text) {
                            headings.push(text.clone());
                        }
                        texts.push((text, el.CachedBoundingRectangle().unwrap_or_default(), controls.len()));
                    }
                    continue;
                }
                let Some(kind) = kind_of(ctype) else {
                    continue;
                };
                let name = el.CachedName().map(|b| b.to_string()).unwrap_or_default();
                let name = name.trim().to_string();
                // An unnamed text box is still somewhere to type; anything else needs a name.
                if !what.whole && (name.len() > 120 || (name.is_empty() && kind != Kind::Text)) {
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
                let (mut value, mut on, mut toggles) = (None, None, false);
                if what.state {
                    // `true`: a control without the pattern answers nothing, not a default.
                    let prop = |id| el.GetCachedPropertyValueEx(id, true).ok();
                    if let Some(t) = prop(UIA_ToggleToggleStatePropertyId).and_then(|v| i32::try_from(&v).ok()) {
                        toggles = true;
                        on = Some(t == ToggleState_On.0);
                    } else if let Some(s) = prop(UIA_SelectionItemIsSelectedPropertyId).and_then(|v| bool::try_from(&v).ok()) {
                        on = Some(s);
                    }
                    if matches!(kind, Kind::Text | Kind::Combo) {
                        value = prop(UIA_ValueValuePropertyId)
                            .and_then(|v| windows::core::BSTR::try_from(&v).ok())
                            .map(|b| b.to_string());
                    }
                }
                controls.push(Control { name, kind, rect, visible, enabled, value, on, toggles, id, top: fg.hwnd, el });
            }
        }
    }
    if std::env::var_os("CLIPPY_CLAPPY_DEBUG").is_some() {
        eprintln!("[controls] window found in {find_ms} ms, read in {} ms", t0.elapsed().as_millis() - find_ms);
    }
    // WinForms calls items of an open menu hidden: in line under one that shows, they show.
    let mut shown: Vec<Rect> =
        controls.iter().filter(|c| c.kind == Kind::MenuItem && c.visible).map(|c| c.rect).collect();
    for c in controls.iter_mut().filter(|c| c.kind == Kind::MenuItem && !c.visible && c.rect.h() > 2 && c.rect.w() > 2) {
        c.visible = shown.iter().any(|r| r.l == c.rect.l && r.r == c.rect.r && (r.b - c.rect.t).abs() < r.h());
        if c.visible {
            shown.push(c.rect);
        }
    }
    // The words on a button or a link are its name, said once already.
    let on_a_control = |r: &windows::Win32::Foundation::RECT| {
        let (x, y) = ((r.left + r.right) / 2, (r.top + r.bottom) / 2);
        controls.iter().any(|c| {
            !matches!(c.kind, Kind::List | Kind::Group | Kind::Text)
                && c.visible
                && (c.rect.l..=c.rect.r).contains(&x)
                && (c.rect.t..=c.rect.b).contains(&y)
        })
    };
    let mut words: Vec<String> = Vec::new();
    let mut beside: Vec<(usize, String)> = Vec::new();
    for (t, r, before) in texts {
        if on_a_control(&r) || headings.contains(&t) {
            continue;
        }
        let owner = before.checked_sub(1).filter(|&i| stands_with(&controls[i], &r) && beside.iter().filter(|b| b.0 == i).count() < 2);
        match owner {
            Some(i) => beside.push((i, t)),
            None if !words.contains(&t) => words.push(t),
            None => {}
        }
    }
    for (i, t) in beside {
        let held = &mut controls[i].value;
        *held = Some(held.take().map_or(t.clone(), |v| format!("{v}, {t}")));
    }
    Some(Snapshot { controls, title: fg.title, process: fg.process, hwnd: fg.hwnd, texts: words, headings, labels })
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
