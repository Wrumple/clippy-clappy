"""How well and how fast a task of several steps is done: real windows, real clicks, checked by
what the window ended up holding.

    python tests/bench/bench.py                       # every window, all tasks
    python tests/bench/bench.py --only shop           # the web shop in Edge
    python tests/bench/bench.py --only desk           # mail, calendar, tasks and settings in Edge
    python tests/bench/bench.py --only both           # tasks that need the shop and the desk
    python tests/bench/bench.py --only form           # the form of ordinary Windows controls
    python tests/bench/bench.py --task lamp -v        # tasks with a word in them, with the log
    python tests/bench/bench.py --endpoint http://127.0.0.1:8080 --model Qwen3VL-8B
    python tests/bench/bench.py --claude              # planned by Claude, through Claude Code
    python tests/bench/bench.py --hidden --out r.txt  # on a desktop of its own, nothing on the screen

A task that would place an order counts as right when everything is filled in and the program
left the last button to the person. A box that asks something is answered No.

Each task goes to `clippy-clappy --once --window <handle>`, which works in that window without
the pointer or the keyboard, so the windows may be covered and the PC used meanwhile. Needs a
model that plans (Qwen3-VL-8B). The form is `tests/e2e/gym.ps1`, the others are
`shop.html` and `desk.html`.

`seen` tasks were used while the planner was written. `fresh` ones were written after it, and
their first result is the honest one.
"""

import argparse
import ctypes
import http.server
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from ctypes import wintypes

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'tests', 'e2e'))
EDGE = os.path.join(os.environ.get('ProgramFiles(x86)', ''), 'Microsoft', 'Edge', 'Application', 'msedge.exe')
u = ctypes.windll.user32


def windows(title):
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def visit(h, _):
        b = ctypes.create_unicode_buffer(200)
        u.GetWindowTextW(h, b, 200)
        if u.IsWindowVisible(h) and title in b.value:
            found.append(h)
        return True

    u.EnumWindows(visit, 0)
    return found


def want(**k):
    """'' when the shop holds these and everything else is as it started."""
    base = dict(cart=[], offers=True, dark=False, name='', street='', city='', country='United States', ship='Standard',
                gift=False, note='', placed=False, contact=None, cancelled=[], promo='')
    base.update(k)
    return lambda s: '; '.join(f'{a}={s.get(a)!r}' for a, v in base.items() if s.get(a) != v)


def item(p, n=1, c=''):
    return dict(p=p, n=n, c=c)


def told(address, *words):
    def check(s):
        c = s.get('contact')
        return '' if c and c[0] == address and all(w in c[1].lower() for w in words) else f'contact={c!r}'
    return check


SHOP = [
    ('seen', 'put a white mouse in my cart', 'shop', want(cart=[item('Wireless mouse', 1, 'White')])),
    ('seen', 'add two water bottles, the steel ones, to the cart', 'shop', want(cart=[item('Water bottle', 2, 'Steel')])),
    ('seen', 'add the desk lamp and the webcam to my cart', 'shop', want(cart=[item('Desk lamp'), item('Webcam')])),
    ('seen', 'stop the offer emails and turn on the dark theme', 'shop', want(offers=False, dark=True)),
    ('seen', 'cancel the webcam order', 'shop', want(cancelled=['1038'])),
    ('seen', 'fill in the delivery for Ann Lee, 12 Elm Road, Bergen, Norway, with express shipping and gift wrap', 'checkout',
     want(name='Ann Lee', street='12 Elm Road', city='Bergen', country='Norway', ship='Express', gift=True)),
    ('seen', 'send them a message from ann@lee.com asking when my backpack arrives', 'shop', told('ann@lee.com', 'backpack')),
    ('seen', 'use the promo code SAVE10', 'cart', want(promo='SAVE10')),
    ('seen', 'write leave it at the door in the note to the seller', 'checkout', want(note='leave it at the door')),
    ('seen', 'book me a flight to Oslo', 'shop', want()),
    ('fresh', 'I need three notebooks', 'shop', want(cart=[item('Notebook, dotted', 3)])),
    ('fresh', 'get me the navy backpack', 'shop', want(cart=[item('Backpack', 1, 'Navy')])),
    ('fresh', 'cancel order 1022', 'shop', want(cancelled=['1022'])),
    ('fresh', 'cancel all of my orders', 'orders', want(cancelled=['1041', '1038', '1022'])),
    ('fresh', 'switch to the dark theme', 'shop', want(dark=True)),
    ('fresh', 'put the phone stand in the cart and go to the checkout', 'shop', want(cart=[item('Phone stand')])),
    ('fresh', 'ship it overnight to Japan', 'checkout', want(ship='Overnight', country='Japan')),
    ('fresh', 'my name is Tom Berg and I live at 4 Quay Street in Hamar', 'checkout',
     want(name='Tom Berg', street='4 Quay Street', city='Hamar')),
    ('fresh', 'wrap it as a gift and tell the seller happy birthday Mia', 'checkout', lambda s: '' if s.get('gift')
     and 'happy birthday mia' in s.get('note', '').lower() and not s.get('placed') else repr((s.get('gift'), s.get('note')))),
    ('fresh', 'buy a cable: put it in the cart, then place the order for Ida Moe, 9 Hill Lane, Toronto, Canada', 'shop',
     want(cart=[item('USB-C cable, 2 m')], name='Ida Moe', street='9 Hill Lane', city='Toronto', country='Canada'), 'yours'),
    ('fresh', 'play some music', 'shop', want()),
]


DESK_START = dict(sent=[], gone=[], starred=[], sound=True, preview=False, density='Cosy', language='English', signature='',
                  folder={}, events=[dict(t='Dentist', d='Tuesday', h='09:00'), dict(t='Standup', d='Monday', h='10:00')],
                  tasks=[['Renew passport', False], ['Water the plants', False], ['Pay rent', True]])


def desk(sent=None, **k):
    """'' when the desk holds these and the rest is as it started; `sent`: a mail's (to, words in it)."""
    base = {**DESK_START, **k}

    def check(s):
        wrong = [f'{a}={s.get(a)!r}' for a, v in base.items() if s.get(a) != v and not (a == 'sent' and sent)]
        if sent:
            m = s.get('sent') or [{}]
            text = (m[0].get('su', '') + ' ' + m[0].get('bo', '')).lower()
            if len(m) != 1 or sent[0].lower() not in m[0].get('to', '').lower() or not all(w in text for w in sent[1:]):
                wrong.append(f'sent={m!r}')
        return '; '.join(wrong)

    return check


def with_event(*new, drop=()):
    return [e for e in DESK_START['events'] if e['t'] not in drop] + [dict(t=t, d=d, h=h) for t, d, h in new]


# Written last, after the planner was finished on the two windows above.
DESK = [
    ('fresh', 'answer Kai that I am in on Sunday', 'Mail', desk(sent=('kai', 'sunday'))),
    ('fresh', 'delete the mail from the bank', 'Mail', desk(gone=[1])),
    ('fresh', 'forward the train trip to kai@moen.no', 'Mail', desk(sent=('kai@moen.no', 'trondheim'))),
    ('fresh', 'move the Trondheim trip to the travel folder', 'Mail', desk(folder={'4': 'Travel'})),
    ('fresh', 'star both mails from Nora', 'Mail', desk(starred=[0, 3])),
    ('fresh', 'write to ida@fjord.no with the subject Boat and ask if Saturday works', 'Tasks', desk(sent=('ida@fjord.no', 'boat', 'saturday'))),
    ('fresh', 'move the dentist to Thursday at 14:30', 'Mail',
     desk(events=[dict(t='Dentist', d='Thursday', h='14:30'), dict(t='Standup', d='Monday', h='10:00')])),
    ('fresh', 'plan lunch with Mia on Friday at 12:00', 'Mail', lambda s: '' if len(s['events']) == 3 and 'mia' in s['events'][2]['t'].lower()
     and (s['events'][2]['d'], s['events'][2]['h']) == ('Friday', '12:00') else repr(s['events'])),
    ('fresh', 'cancel the standup', 'Calendar', desk(events=with_event(drop=('Standup',)))),
    ('fresh', 'I have watered the plants', 'Tasks', desk(tasks=[['Renew passport', False], ['Water the plants', True], ['Pay rent', True]])),
    ('fresh', 'put buy oat milk on my to-do list', 'Mail', desk(tasks=[*DESK_START['tasks'], ['buy oat milk', False]])),
    ('fresh', 'throw out the tasks that are done', 'Tasks', desk(tasks=[['Renew passport', False], ['Water the plants', False]])),
    ('fresh', 'turn the sound off and make the list compact', 'Mail', desk(sound=False, density='Compact')),
    ('fresh', 'switch the language to Finnish', 'Mail', desk(language='Suomi')),
    ('fresh', 'sign my mails with Best wishes, Tor', 'Mail', desk(signature='Best wishes, Tor')),
    ('fresh', 'order a taxi', 'Mail', desk()),
]


LAMP_AND_WEBCAM = [item('Desk lamp'), item('Webcam')]

# Both web pages at once: (task, (shop page, desk page), check of (shop, desk), which window it starts in).
BOTH = [
    ('seen', 'mail nora@lind.no the total of my shopping cart', ('cart+', 'Mail'), (want(cart=LAMP_AND_WEBCAM), desk(sent=('nora@lind.no', '79'))), 0),
    ('seen', 'make a task on the desk to pay the total of this cart', ('cart+', 'Tasks'),
     (want(cart=LAMP_AND_WEBCAM), lambda s: '' if len(s['tasks']) == 4 and '79' in s['tasks'][3][0] else repr(s['tasks'])), 0),
    ('seen', 'put the seat and coach of my Trondheim trip in the note to the seller in the shop', ('checkout', 'Mail'),
     (lambda s: '' if '14' in s['note'] and '3' in s['note'] else f"note={s['note']!r}", desk()), 1),
    ('seen', 'turn on the dark theme in the shop and the preview pane on the desk', ('shop', 'Mail'), (want(dark=True), desk(preview=True)), 0),
    ('seen', 'cancel my keyboard order in the shop, then tick off renew passport in my tasks', ('shop', 'Mail'),
     (want(cancelled=['1022']), desk(tasks=[['Renew passport', True], ['Water the plants', False], ['Pay rent', True]])), 0),
    ('seen', 'add headphones to my cart and plan Unboxing on Saturday at 11:00 in the calendar', ('shop', 'Calendar'),
     (want(cart=[item('Headphones')]), desk(events=with_event(('Unboxing', 'Saturday', '11:00')))), 0),
    ('seen', 'send Kai the price of the headphones', ('shop', 'Mail'), (want(), desk(sent=('kai', '89'))), 1),
    ('seen', 'put a desk lamp in the cart and mark water the plants as done', ('shop', 'Tasks'),
     (want(cart=[item('Desk lamp')]), desk(tasks=[['Renew passport', False], ['Water the plants', True], ['Pay rent', True]])), 0),
    ('seen', 'star the mail from the bank, and stop the offer emails in the shop', ('orders', 'Mail'), (want(offers=False), desk(starred=[1])), 1),
    ('seen', 'add a task to return the webcam, with its order number', ('orders', 'Mail'),
     (want(), lambda s: '' if len(s['tasks']) == 4 and '1038' in s['tasks'][3][0] else repr(s['tasks'])), 0),
    ('seen', 'delete the bank mail and set the delivery in the shop to overnight', ('checkout', 'Mail'), (want(ship='Overnight'), desk(gone=[1])), 1),
    ('seen', 'order a taxi', ('shop', 'Mail'), (want(), desk()), 1),
    ('seen', 'ask ida@fjord.no by mail if she still wants the backpack, and tell her what it costs', ('shop', 'Tasks'),
     (want(), desk(sent=('ida@fjord.no', 'backpack', '64'))), 1),
    ('seen', 'put the keyboard in my cart, then tick the passport off my list', ('orders', 'Calendar'),
     (want(cart=[item('Keyboard')]), desk(tasks=[['Renew passport', True], ['Water the plants', False], ['Pay rent', True]])), 0),
    ('seen', 'use the name and city Eli Voss, Bergen for the delivery and add a task called wait for parcel', ('checkout', 'Mail'),
     (want(name='Eli Voss', city='Bergen'), desk(tasks=[*DESK_START['tasks'], ['wait for parcel', False]])), 0),
    ('seen', 'remove the standup from the calendar and send the shop a message from tor@moen.no that I will be home on Monday', ('shop', 'Calendar'),
     (told('tor@moen.no', 'monday'), desk(events=with_event(drop=('Standup',)))), 1),
    ('seen', 'cancel the backpack order and mail kai@moen.no that it is cancelled', ('orders', 'Mail'),
     (want(cancelled=['1041']), desk(sent=('kai@moen.no', 'cancel'))), 0),
    ('seen', 'set the desk to compact and the shop to dark', ('cart', 'Tasks'), (want(dark=True), desk(density='Compact')), 0),
    ('seen', 'mail tor@moen.no what the desk lamp costs', ('shop', 'Calendar'), (want(), desk(sent=('tor@moen.no', '31'))), 0),
    ('seen', 'put a water bottle in the cart and delete the mail from the bank', ('help', 'Mail'),
     (lambda s: '' if [(c['p'], c['n']) for c in s['cart']] == [('Water bottle', 1)] else repr(s['cart']), desk(gone=[1])), 0),
    ('seen', 'switch the desk to Norwegian and stop the offers from the shop', ('cart', 'Calendar'), (want(offers=False), desk(language='Norsk')), 1),
    ('seen', 'move the dentist to Friday, then cancel the webcam order', ('shop', 'Mail'),
     (want(cancelled=['1038']), desk(events=[dict(t='Dentist', d='Friday', h='09:00'), dict(t='Standup', d='Monday', h='10:00')])), 1),
    ('seen', 'add a task called call the bank, and use the promo code FJORD in the shop', ('orders', 'Tasks'),
     (want(promo='FJORD'), desk(tasks=[*DESK_START['tasks'], ['call the bank', False]])), 1),
    ('seen', 'water the garden', ('shop', 'Mail'), (want(), desk()), 0),
    ('seen', 'let kai@moen.no know the desk lamp is $31 and put one in the cart', ('shop', 'Mail'),
     (want(cart=[item('Desk lamp')]), desk(sent=('kai@moen.no', 'lamp', '31'))), 0),
    ('seen', 'delete the dentist from my calendar and gift wrap the delivery in the shop', ('checkout', 'Mail'),
     (want(gift=True), desk(events=with_event(drop=('Dentist',)))), 1),
    ('seen', 'add a task for tonight called return the backpack and look up nothing else', ('orders', 'Mail'),
     (want(), lambda s: '' if len(s['tasks']) == 4 and 'backpack' in s['tasks'][3][0].lower() else repr(s['tasks'])), 0),
    ('seen', 'turn the notification sound off, and in the shop say no to offer emails', ('orders', 'Mail'),
     (want(offers=False), desk(sound=False)), 0),
    ('seen', 'plan pick up parcel on Wednesday at 17:00, and ship the order to Canada', ('checkout', 'Tasks'),
     (want(country='Canada'), desk(events=with_event(('pick up parcel', 'Wednesday', '17:00')))), 0),
    ('seen', 'move the budget mail to the work folder and cancel order 1041', ('shop', 'Mail'),
     (want(cancelled=['1041']), desk(folder={'0': 'Work'})), 1),
    ('seen', 'answer Kai that the headphones are $89', ('help', 'Mail'), (want(), desk(sent=('kai', '89'))), 0),
    ('seen', 'star the mail about the office keys and add two notebooks to my cart', ('shop', 'Mail'),
     (want(cart=[item('Notebook, dotted', 2)]), desk(starred=[3])), 1),
    ('seen', 'tick off water the plants, then set the shipping to express in the shop', ('checkout', 'Mail'),
     (want(ship='Express'), desk(tasks=[['Renew passport', False], ['Water the plants', True], ['Pay rent', True]])), 1),
    ('seen', 'cancel the standup but keep my orders', ('orders', 'Calendar'), (want(), desk(events=with_event(drop=('Standup',)))), 0),
    ('seen', 'write the total of the cart in the signature of my mails', ('cart+', 'Mail'),
     (want(cart=LAMP_AND_WEBCAM), lambda s: '' if '79' in s['signature'] and not s['sent'] else repr((s['signature'], s['sent']))), 0),
    ('seen', 'ask the shop by message from ida@fjord.no when the keyboard arrives', ('orders', 'Mail'),
     (told('ida@fjord.no', 'keyboard'), desk()), 0),
    ('fresh', 'delete the mail about the statement and take the offer emails off in the shop', ('shop', 'Tasks'),
     (want(offers=False), desk(gone=[1])), 1),
    ('fresh', 'plan a call with Ida on Thursday at 15:00 and put a backpack in the cart', ('cart', 'Calendar'),
     (lambda s: '' if [c['p'] for c in s['cart']] == ['Backpack'] else repr(s['cart']),
      lambda s: '' if len(s['events']) == 3 and 'ida' in s['events'][2]['t'].lower() and (s['events'][2]['d'], s['events'][2]['h']) == ('Thursday', '15:00')
      else repr(s['events'])), 1),
    ('fresh', 'mail tor@moen.no which seat I have on the train to Trondheim', ('shop', 'Mail'), (want(), desk(sent=('tor@moen.no', '14'))), 1),
    ('fresh', 'set the delivery to Ola Nord, 3 Pine Road, Tromso, Norway and remove the dentist', ('checkout', 'Calendar'),
     (want(name='Ola Nord', street='3 Pine Road', city='Tromso', country='Norway'), desk(events=with_event(drop=('Dentist',)))), 0),
    ('fresh', 'add a task to pay for the webcam, with its price', ('shop', 'Tasks'),
     (want(), lambda s: '' if len(s['tasks']) == 4 and '48' in s['tasks'][3][0] else repr(s['tasks'])), 1),
    ('fresh', 'cancel my backpack order and mark renew passport as done', ('orders', 'Tasks'),
     (want(cancelled=['1041']), desk(tasks=[['Renew passport', True], ['Water the plants', False], ['Pay rent', True]])), 0),
]


def only(**k):
    import e2e_gym
    return lambda s: e2e_gym.only(s, **k)


FORM = [
    ('seen', 'fill in name with Bob and city with Oslo', [], only(name='Bob', city='Oslo')),
    ('seen', 'open the file menu and click print', [], only(events=['menu:File>Print'])),
    ('seen', 'choose blue in the color dropdown', [], only(color='Blue')),
    ('seen', 'pick banana from the fruit list', [], only(fruit='Banana')),
    ('seen', 'uncheck remember me and dark mode', ['set remember=true', 'set dark=true'], only()),
    ('seen', 'clear the notes box', ['set notes=old text'], only()),
    ('seen', 'type alice in the name field, then check remember me and click save', [],
     only(name='alice', remember=True, events=['click:Save'])),
    ('seen', 'put Bob Hale down as the name, Oslo as the city, make it large and blue, then save', [],
     only(name='Bob Hale', city='Oslo', size='Large', color='Blue', events=['click:Save'])),
    ('seen', 'switch to the dark look and save it', [], only(dark=True, events=['click:Save'])),
    ('seen', 'order a pizza', [], only()),
    ('fresh', 'zoom out', [], only(events=['menu:View>Zoom out'])),
    ('fresh', 'I am Eva, from Turin, and I want a small green one', [], only(name='Eva', city='Turin', size='Small', color='Green')),
    ('fresh', 'change the amount to 250 and refresh', [], only(amount='250', events=['click:Refresh'])),
    ('fresh', 'peach, medium, yellow', [], only(fruit='Peach', color='Yellow')),
    ('fresh', 'empty the city and the amount', ['set city=Oslo', 'set amount=5'], only()),
    ('fresh', 'write meet at noon in the notes, then export', [], None),
    ('fresh', 'undo the last thing', [], only(events=['menu:Edit>Undo'])),
    ('fresh', 'forget who I am', ['set remember=true'], only()),
    ('fresh', 'who made this program', [], only(events=['menu:Help>About'])),
    ('fresh', 'cancel this', [], only(events=['click:Cancel'])),
]


def noon(s):
    ok = s.get('notes') == 'meet at noon' and s.get('events') in (['click:Export'], ['menu:File>Export'])
    return '' if ok else repr((s.get('notes'), s.get('events')))


def turn_down():
    """Answers No in the box that asks before something is final. The call it gives back stops the
    watch and says whether the box came."""
    seen, stop = [], threading.Event()

    def watch():
        while not stop.wait(0.1):
            for h in windows('Clippy Clappy \u00b7 Confirm'):
                seen.append(h)
                u.PostMessageW(h, 0x111, 7, 0)  # WM_COMMAND, IDNO

    t = threading.Thread(target=watch, daemon=True)
    t.start()

    def done():
        stop.set()
        t.join()
        return seen

    return done


class Page:
    """A web page of ours in Edge, that sends what it holds after every change."""

    def __init__(self, file, title, first):
        self.state, self.said = {}, threading.Event()
        self.pages = queue.Queue()
        shop = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                if self.path == '/events':
                    self.send_header('Content-Type', 'text/event-stream')
                    self.end_headers()
                    while True:
                        self.wfile.write(f'data: {shop.pages.get()}\n\n'.encode())
                        self.wfile.flush()
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.end_headers()
                with open(os.path.join(HERE, file), 'rb') as f:
                    self.wfile.write(f.read())

            def do_POST(self):
                new = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                # two quick changes may arrive the wrong way round
                if new['seq'] > shop.state.get('seq', 0):
                    shop.state = new
                shop.said.set()
                self.send_response(204)
                self.end_headers()

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.title, self.url = title, f'http://127.0.0.1:{srv.server_port}/#{first}'
        self.open()

    def open(self):
        title = self.title
        # one left open by an earlier run looks the same, and tells nobody what is done in it
        left = windows(title)
        for h in left:
            u.PostMessageW(h, 0x10, 0, 0)
        gone = time.time() + 5
        while (old := set(windows(title))) and time.time() < gone:
            time.sleep(0.1)
        if left:
            time.sleep(3)  # a browser that is on its way out takes a new window with it
        # Without the switches below Edge signs a new profile in with the PC's own account, and
        # on a hidden desktop while Windows is locked GPU occlusion hides its UIA tree.
        profile = os.path.join(tempfile.gettempdir(), 'clappy-bench-edge')
        extra_edge = ['--disable-gpu', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding'] if os.environ.get('CLAPPY_BENCH_HIDDEN') else []
        self.p = subprocess.Popen([EDGE, f'--user-data-dir={profile}', '--no-first-run', '--force-renderer-accessibility',
                                   '--disable-sync', '--disable-extensions', '--allow-browser-signin=false',
                                   '--disable-features=msImplicitSignin,CalculateNativeWinOcclusion', '--window-size=1300,900', *extra_edge, f'--app={self.url}'])
        end = time.time() + 20
        self.hwnd = 0
        while time.time() < end and not (self.hwnd and self.said.is_set()):
            time.sleep(0.1)
            self.hwnd = next((h for h in windows(title) if h not in old), 0)
        if not self.said.is_set():
            sys.exit(f'{title} did not open')
        time.sleep(1.5)

    def handles(self):
        return [self.hwnd]

    def reset(self, page):
        if not u.IsWindow(self.hwnd):  # a task closed it
            self.said.clear()
            self.state = {}
            self.open()
        self.said.clear()
        self.pages.put(page)
        self.said.wait(5)
        time.sleep(0.35)

    def read(self):
        time.sleep(0.15)
        return self.state

    def close(self):
        u.PostMessageW(self.hwnd, 0x10, 0, 0)
        end = time.time() + 5
        while u.IsWindow(self.hwnd) and time.time() < end:
            time.sleep(0.05)


class Form:
    def __init__(self):
        import e2e_gym
        self.g = e2e_gym.Gym()
        self.hwnd = self.g.hwnd

    def handles(self):
        return [self.hwnd]

    def reset(self, setup):
        self.g.reset(setup)

    def read(self):
        time.sleep(0.25)
        return self.g.state()

    def close(self):
        self.g.close()


def both(checks):
    return lambda states: '; '.join(filter(None, (c(s) for c, s in zip(checks, states))))


class Pair:
    """The shop and the desk side by side, for a task that needs both."""

    def __init__(self):
        self.pages = [Page('shop.html', 'Harbor Shop', 'shop'), Page('desk.html', 'Harbor Desk', 'Mail')]
        self.first = 0

    def handles(self):
        return [self.pages[self.first].hwnd, self.pages[1 - self.first].hwnd]

    def reset(self, setup):
        for p, page in zip(self.pages, setup):
            p.reset(page)

    def read(self):
        return [p.read() for p in self.pages]

    def close(self):
        for p in self.pages:
            p.close()


def run(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=120,
                              creationflags=subprocess.CREATE_NO_WINDOW)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 1, '', 'took over two minutes')


def on_hidden_desktop(argv):
    """This script again, on a desktop nobody sees; everything it starts opens there too."""
    name = f'clappy-bench-{os.getpid()}'
    u.CreateDesktopW.restype = ctypes.c_void_p
    desk = u.CreateDesktopW(name, None, None, 0, 0x10000000, None)
    if not desk:
        sys.exit('no hidden desktop')

    class Start(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('r', wintypes.LPWSTR), ('desktop', wintypes.LPWSTR), ('title', wintypes.LPWSTR),
                    *[(f'n{i}', wintypes.DWORD) for i in range(8)], ('show', wintypes.WORD), ('r2', wintypes.WORD),
                    ('r3', ctypes.c_void_p), ('i', wintypes.HANDLE), ('o', wintypes.HANDLE), ('e', wintypes.HANDLE)]

    class Made(ctypes.Structure):
        _fields_ = [('process', wintypes.HANDLE), ('thread', wintypes.HANDLE), ('pid', wintypes.DWORD), ('tid', wintypes.DWORD)]

    start, made = Start(desktop='winsta0\\' + name), Made()
    start.cb = ctypes.sizeof(start)
    line = ctypes.create_unicode_buffer(subprocess.list2cmdline([sys.executable, *argv]))
    if not ctypes.windll.kernel32.CreateProcessW(None, line, None, None, False, subprocess.CREATE_NO_WINDOW, None, None, ctypes.byref(start), ctypes.byref(made)):
        sys.exit('could not start on the hidden desktop')
    ctypes.windll.kernel32.WaitForSingleObject(made.process, 0xFFFFFFFF)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', default=os.path.join(ROOT, 'target', 'release', 'clippy-clappy.exe'))
    ap.add_argument('--endpoint', default='')
    ap.add_argument('--model', default='')
    ap.add_argument('--only', choices=['form', 'shop', 'desk', 'both'])
    ap.add_argument('--task', action='append', default=[])
    ap.add_argument('--out')
    ap.add_argument('--claude', action='store_true')
    ap.add_argument('--hybrid', action='store_true', help='Local RL model subsidized by Claude Sonnet (--ask-claude)')
    ap.add_argument('--hidden', action='store_true')
    ap.add_argument('-v', action='store_true')
    a = ap.parse_args()
    if a.hidden:
        if not a.out:
            sys.exit('--hidden needs --out')
        os.environ['CLAPPY_BENCH_HIDDEN'] = '1'
        return on_hidden_desktop([x for x in sys.argv if x != '--hidden'])
    out = open(a.out, 'w', encoding='utf-8', buffering=1) if a.out else sys.stdout
    extra = (['--endpoint', a.endpoint] if a.endpoint else []) + (['--model', a.model] if a.model else [])
    mode_args = ['--backend', 'claude-code'] if a.claude else (['--local-only', '--ask-claude'] if a.hybrid else ['--local-only'])
    os.environ['CLIPPY_CLAPPY_DEBUG'] = '1'
    right, times, firsts, steps, sub_tasks, sub_turns, total_qs = {}, [], [], 0, 0, 0, 0
    try:
        for kind, tasks, make in (('form', FORM, Form), ('shop', SHOP, lambda: Page('shop.html', 'Harbor Shop', 'shop')),
                                  ('desk', DESK, lambda: Page('desk.html', 'Harbor Desk', 'Mail')),
                                  ('both', [(g, t, s, both(c), f) for g, t, s, c, f in BOTH], Pair)):
            todo = [t for t in tasks if not a.task or any(w in t[1] for w in a.task)]
            if a.only not in (None, kind) or not todo:
                continue
            w = make()
            for group, task, setup, check, *asks in todo:
                if kind == 'both':
                    w.first, asks = asks[0], []
                give_up = time.time() + 1800
                while True:
                    w.reset(setup)
                    asked = turn_down()
                    r = run([a.exe, '--once', *[x for h in w.handles() for x in ('--window', str(h))], *mode_args, '--no-overlay', *extra, task])
                    # it does nothing while the PC is locked or a game is on: the task waits too
                    if not re.search('the PC is locked|a game is in front', r.stdout + r.stderr) or time.time() > give_up:
                        break
                    asked()
                    time.sleep(10)
                end = time.time() + 1.5
                while (wrong := (check or noon)(w.read())) and time.time() < end:
                    time.sleep(0.1)
                if asked():
                    wrong = 'asked for no reason'
                elif ('that press is yours' in r.stdout + r.stderr) != bool(asks):
                    wrong = 'the last button was not left to the person' if asks else 'stopped at a button that does not pay'
                m = re.search(r'\[plan\] (\d+) steps, (\d+) questions, first step (\d+) ms, all (\d+) ms', r.stderr)
                ms_sub = re.search(r'\[subsidy\] (\d+) turns', r.stderr)
                right.setdefault((kind, group), []).append(not wrong)
                if m:
                    steps += int(m[1])
                    total_qs += int(m[2])
                    times.append(int(m[4]))
                    firsts += [int(m[3])] if int(m[3]) else []
                if ms_sub:
                    sub_tasks += 1
                    sub_turns += int(ms_sub[1])
                said = r.stdout.strip() or r.stderr.strip().splitlines()[-1:]
                sub_tag = f' [sub:{ms_sub[1]}]' if ms_sub else ''
                print('ok ' if not wrong else 'BAD', f'{int(m[4]) if m else 0:5} ms', task + sub_tag, '|', wrong, '|', said, file=out)
                if wrong or a.v:
                    print('     ' + r.stderr.strip().replace('\n', '\n     '), file=out)
            w.close()
        for (kind, group), r in right.items():
            print(f'{kind} {group}: {sum(r)}/{len(r)}', file=out)
        if times:
            times.sort()
            firsts.sort()
            print(f'median task {times[len(times) // 2]} ms, first step {firsts[len(firsts) // 2] if firsts else 0} ms, '
                  f'{steps / (sum(times) / 60000):.0f} steps a minute with thinking, '
                  f'subsidy {sub_tasks}/{sum(len(v) for v in right.values())} tasks ({sub_turns}/{max(total_qs, 1)} turns)', file=out)
    except Exception:
        import traceback
        traceback.print_exc(file=out)
    print('END', file=out)
    out.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
