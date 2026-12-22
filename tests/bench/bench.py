"""How well and how fast a task of several steps is done: real windows, real clicks, checked by
what the window ended up holding.

    python tests/bench/bench.py                       # all three windows, all tasks
    python tests/bench/bench.py --only shop           # the web shop in Edge
    python tests/bench/bench.py --only desk           # mail, calendar, tasks and settings in Edge
    python tests/bench/bench.py --only form           # the form of ordinary Windows controls
    python tests/bench/bench.py --task lamp -v        # tasks with a word in them, with the log
    python tests/bench/bench.py --endpoint http://127.0.0.1:8080 --model Qwen3VL-8B

A task that would place an order counts as right when everything is filled in and the program
asked before pressing it: the answer here is always No.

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
     want(cart=[item('USB-C cable, 2 m')], name='Ida Moe', street='9 Hill Lane', city='Toronto', country='Canada'), 'asks'),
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
    """Answers No in the box that asks before money is spent. The call it gives back stops the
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
        profile = os.path.join(tempfile.gettempdir(), 'clappy-bench-edge')
        self.p = subprocess.Popen([EDGE, f'--user-data-dir={profile}', '--no-first-run', '--force-renderer-accessibility',
                                   '--disable-sync', '--window-size=1300,900', f'--app=http://127.0.0.1:{srv.server_port}/#{first}'])
        end = time.time() + 20
        self.hwnd = 0
        while time.time() < end and not (self.hwnd and self.said.is_set()):
            time.sleep(0.1)
            self.hwnd = next(iter(windows(title)), 0)
        time.sleep(1.5)

    def reset(self, page):
        self.said.clear()
        self.pages.put(page)
        self.said.wait(5)
        time.sleep(0.35)

    def read(self):
        time.sleep(0.15)
        return self.state

    def close(self):
        u.PostMessageW(self.hwnd, 0x10, 0, 0)


class Form:
    def __init__(self):
        import e2e_gym
        self.g = e2e_gym.Gym()
        self.hwnd = self.g.hwnd

    def reset(self, setup):
        self.g.reset(setup)

    def read(self):
        time.sleep(0.25)
        return self.g.state()

    def close(self):
        self.g.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', default=os.path.join(ROOT, 'target', 'release', 'clippy-clappy.exe'))
    ap.add_argument('--endpoint', default='')
    ap.add_argument('--model', default='')
    ap.add_argument('--only', choices=['form', 'shop', 'desk'])
    ap.add_argument('--task', action='append', default=[])
    ap.add_argument('--out')
    ap.add_argument('-v', action='store_true')
    a = ap.parse_args()
    out = open(a.out, 'w', encoding='utf-8', buffering=1) if a.out else sys.stdout
    extra = (['--endpoint', a.endpoint] if a.endpoint else []) + (['--model', a.model] if a.model else [])
    os.environ['CLIPPY_CLAPPY_DEBUG'] = '1'
    right, times, firsts, steps = {}, [], [], 0
    try:
        for kind, tasks, make in (('form', FORM, Form), ('shop', SHOP, lambda: Page('shop.html', 'Harbor Shop', 'shop')),
                                  ('desk', DESK, lambda: Page('desk.html', 'Harbor Desk', 'Mail'))):
            todo = [t for t in tasks if not a.task or any(w in t[1] for w in a.task)]
            if a.only not in (None, kind) or not todo:
                continue
            w = make()
            for group, task, setup, check, *asks in todo:
                w.reset(setup)
                asked = turn_down()
                r = subprocess.run([a.exe, '--once', '--window', str(w.hwnd), '--local-only', '--no-overlay', *extra, task],
                                   capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
                end = time.time() + 1.5
                while (wrong := (check or noon)(w.read())) and time.time() < end:
                    time.sleep(0.1)
                if bool(asked()) != bool(asks):
                    wrong = 'was not asked before it was final' if asks else 'asked for no reason'
                m = re.search(r'\[plan\] (\d+) steps, \d+ questions, first step (\d+) ms, all (\d+) ms', r.stderr)
                right.setdefault((kind, group), []).append(not wrong)
                if m:
                    steps += int(m[1])
                    times.append(int(m[3]))
                    firsts += [int(m[2])] if int(m[2]) else []
                said = r.stdout.strip() or r.stderr.strip().splitlines()[-1:]
                print('ok ' if not wrong else 'BAD', f'{int(m[3]) if m else 0:5} ms', task, '|', wrong, '|', said, file=out)
                if wrong or a.v:
                    print('     ' + r.stderr.strip().replace('\n', '\n     '), file=out)
            w.close()
        for (kind, group), r in right.items():
            print(f'{kind} {group}: {sum(r)}/{len(r)}', file=out)
        if times:
            times.sort()
            firsts.sort()
            print(f'median task {times[len(times) // 2]} ms, first step {firsts[len(firsts) // 2] if firsts else 0} ms, '
                  f'{steps / (sum(times) / 60000):.0f} steps a minute with thinking', file=out)
    except Exception:
        import traceback
        traceback.print_exc(file=out)
    print('END', file=out)
    out.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
