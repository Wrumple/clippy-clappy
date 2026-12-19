"""Keeps the tests out of the owner's Notepad session.

Notepad reopens its last session when it starts: every tab, unsaved text included. A test
that says "open notepad" and then types would type into the owner's own tab. So before any
test runs, Notepad is started here once. The session windows that come back are minimized,
fingerprinted and never typed into or closed by a test. Every later "open notepad" gets a
new window with one empty tab, the only kind a test may use.
"""

import ctypes
import ctypes.wintypes as wt
import hashlib
import subprocess
import time

user32 = ctypes.windll.user32
user32.SendMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, ctypes.c_void_p]
user32.SendMessageW.restype = ctypes.c_ssize_t
user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.IsWindow.argtypes = [wt.HWND]
user32.IsIconic.argtypes = [wt.HWND]
user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]

WM_CLOSE, WM_GETTEXT, WM_GETTEXTLENGTH = 0x0010, 0x000D, 0x000E
SW_SHOWNOACTIVATE, SW_SHOWMINNOACTIVE = 4, 7


def _class(hwnd):
    buf = ctypes.create_unicode_buffer(128)
    user32.GetClassNameW(hwnd, buf, 128)
    return buf.value


def _title(hwnd):
    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def is_notepad(hwnd):
    return _class(hwnd) == "Notepad"


def notepad_windows():
    out = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd) and is_notepad(hwnd):
            out.append(hwnd)
        return True

    user32.EnumWindows(cb, 0)
    return out


def child_text(hwnd):
    """Text of the edit control (the active tab) inside a Notepad window."""
    found = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(child, _):
        if _class(child).lower().startswith(("richedit", "edit")):
            n = user32.SendMessageW(child, WM_GETTEXTLENGTH, 0, None)
            buf = ctypes.create_unicode_buffer(n + 2)
            user32.SendMessageW(child, WM_GETTEXT, n + 1, ctypes.cast(buf, ctypes.c_void_p))
            found.append(buf.value)
        return True

    user32.EnumChildWindows(hwnd, cb, 0)
    return "\n".join(found)


_uia = None


def _automation():
    global _uia
    if _uia is None:
        import comtypes.client
        comtypes.client.GetModule("UIAutomationCore.dll")
        from comtypes.gen import UIAutomationClient as U
        _uia = (comtypes.client.CreateObject(U.CUIAutomation, interface=U.IUIAutomation), U)
    return _uia


def tab_count(hwnd):
    """Tabs in a Notepad window, or -1 when they cannot be counted."""
    try:
        uia, U = _automation()
        el = uia.ElementFromHandle(hwnd)
        cond = uia.CreatePropertyCondition(U.UIA_ControlTypePropertyId, U.UIA_TabItemControlTypeId)
        return el.FindAll(U.TreeScope_Descendants, cond).Length
    except Exception:
        return -1


def focus_is_menu():
    """True while the keyboard focus sits on a menu, menu bar or menu item."""
    try:
        uia, U = _automation()
        kind = uia.GetFocusedElement().CurrentControlType
        return kind in (U.UIA_MenuItemControlTypeId, U.UIA_MenuControlTypeId,
                        U.UIA_MenuBarControlTypeId)
    except Exception:
        return False


def press_button(hwnd, name):
    """Press a named button (a save prompt's "Don't save" / "Cancel") inside a window."""
    try:
        uia, U = _automation()
        el = uia.ElementFromHandle(hwnd)
        cond = uia.CreateAndCondition(
            uia.CreatePropertyCondition(U.UIA_ControlTypePropertyId, U.UIA_ButtonControlTypeId),
            uia.CreatePropertyCondition(U.UIA_NamePropertyId, name))
        btn = el.FindFirst(U.TreeScope_Descendants, cond)
        if not btn:
            return False
        pat = btn.GetCurrentPattern(U.UIA_InvokePatternId)
        pat.QueryInterface(U.IUIAutomationInvokePattern).Invoke()
        return True
    except Exception:
        return False


def _gone(hwnd, seconds):
    end = time.time() + seconds
    while time.time() < end:
        if not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd):
            return True
        time.sleep(0.1)
    return False


class Guard:
    def __init__(self):
        self.started = False
        wins = notepad_windows()
        if not wins:
            subprocess.Popen(["notepad.exe"])
            end = time.time() + 10
            while time.time() < end and not wins:
                time.sleep(0.2)
                wins = notepad_windows()
            time.sleep(1.5)  # a restored session can come back as several windows
            wins = notepad_windows()
            self.started = True
        self.was_iconic = {h: bool(user32.IsIconic(h)) for h in wins}
        for h in wins:
            user32.ShowWindow(h, SW_SHOWMINNOACTIVE)
        time.sleep(0.4)
        self.protected = {h: self._print(h) for h in wins}

    @staticmethod
    def _print(hwnd):
        text = child_text(hwnd)
        return _title(hwnd), len(text), hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()

    def owns(self, hwnd):
        return hwnd in self.protected

    def check(self):
        """'' while the owner's windows are untouched, else what changed. A window a test
        brought up is minimized again."""
        bad = []
        for h, was in self.protected.items():
            if not user32.IsWindow(h):
                bad.append(f"window {was[0]!r} was closed")
                continue
            if not user32.IsIconic(h):
                user32.ShowWindow(h, SW_SHOWMINNOACTIVE)
            now = self._print(h)
            if now != was:
                bad.append(f"window {was[0]!r} changed ({was[1]} -> {now[1]} chars)")
        return "; ".join(bad)

    def scratch_problem(self, hwnd):
        """'' when a test may type into this window: new, one tab, empty."""
        if self.owns(hwnd):
            return "this is the owner's Notepad window"
        if not is_notepad(hwnd):
            return "not a Notepad window"
        if tab_count(hwnd) != 1:
            return "window does not have exactly one tab"
        if child_text(hwnd).strip():
            return "window already has text"
        return ""

    def close_scratch(self, hwnd):
        """Close a window a test opened, discarding what the test typed."""
        if self.owns(hwnd) or not user32.IsWindow(hwnd):
            return not self.owns(hwnd)
        if not is_notepad(hwnd):
            user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
            return _gone(hwnd, 2)
        end = time.time() + 2
        while tab_count(hwnd) != 1:  # a closing menu hides the tab strip for a moment
            if time.time() > end:
                print(f"  left open: Notepad window {_title(hwnd)!r} does not have exactly one tab")
                return False
            time.sleep(0.2)
        user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
        if _gone(hwnd, 1.5):
            return True
        end = time.time() + 4
        while time.time() < end:  # the save prompt takes a moment to appear
            if press_button(hwnd, "Don't save") and _gone(hwnd, 2):
                return True
            time.sleep(0.2)
        print(f"  left open: Notepad window {_title(hwnd)!r} did not close")
        return False

    def finish(self):
        """Close leftover test windows, then put the owner's windows back as they were."""
        for h in notepad_windows():
            if not self.owns(h):
                self.close_scratch(h)
        changed = self.check()
        if changed:
            print(f"OWNER NOTEPAD TOUCHED, left open for a look: {changed}")
            return changed
        if not self.started:
            for h, iconic in self.was_iconic.items():
                if not iconic and user32.IsWindow(h):
                    user32.ShowWindow(h, SW_SHOWNOACTIVATE)
            return ""
        if any(not self.owns(h) for h in notepad_windows()):
            return ""  # closing the session window now would raise save prompts
        for h in self.protected:
            # The last window closes without a prompt: Notepad keeps the session for next time.
            user32.PostMessageW(h, WM_CLOSE, 0, 0)
            if not _gone(h, 3):
                press_button(h, "Cancel")
                print(f"  left open: Notepad session window {_title(h)!r} asked to save")
        return ""
