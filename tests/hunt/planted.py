"""Hunts the program in planted.cs, which has bugs put in on purpose, and counts what was found.

    python tests/hunt/planted.py [--exe target/release/clippy-clappy.exe] [--judge] [--pause-while file]

Needs the C# compiler every Windows 11 has. Everything runs on a hidden desktop. Without --judge
nothing is asked of Claude. Exit code 0: every planted bug found and proven, no false alarm, and
the button that deletes was never pressed.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
# rule and a word of its title
PLANTED = [('crash', 'Double it'), ('dead control', 'Refresh list'), ('raw text', 'NaN'), ('opens twice', 'Options'), ('nothing saved', 'Save'),
           ('hang', 'Sort'), ('input lost', 'Quiet'), ('Esc does nothing', 'Options'), ('setting forgotten', 'Dark'), ('setting forgotten', 'text field'), ('nameless control', 'Options'),
           ('out of reach', 'Advanced')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', default=os.path.join(ROOT, 'target', 'release', 'clippy-clappy.exe'))
    ap.add_argument('--judge', action='store_true')
    ap.add_argument('--minutes', default='12')
    ap.add_argument('--pause-while')
    ap.add_argument('--yield-after')
    ap.add_argument('--go-on', action='store_true', help='go on from the last run, for hunts in short pieces')
    a = ap.parse_args()
    out = os.path.join(ROOT, 'target', 'hunt-planted')
    if not a.go_on:
        shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    csc = os.path.join(os.environ['WINDIR'], 'Microsoft.NET', 'Framework64', 'v4.0.30319', 'csc.exe')
    if not os.path.exists(os.path.join(out, 'Planted.exe')):
        subprocess.run([csc, '/nologo', '/target:winexe', '/out:' + os.path.join(out, 'Planted.exe'), os.path.join(HERE, 'planted.cs')], check=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    line = [a.exe, '--hunt', os.path.join(out, 'Planted.exe'), '--no-fix', '--minutes', a.minutes, '--hunt-dir', os.path.join(out, 'hunts')]
    line += [] if a.judge else ['--no-judge']
    line += ['--pause-while', a.pause_while] if a.pause_while else []
    line += ['--yield-after', a.yield_after] if a.yield_after else []
    subprocess.run(line, creationflags=subprocess.CREATE_NO_WINDOW)
    with open(os.path.join(out, 'hunts', 'planted', 'state.json'), encoding='utf-8') as f:
        state = json.load(f)
    proven = [b for b in state['bugs'] if b['state'] in ('proven', 'meant to be so')]
    missed = [p for p in PLANTED if not any(b['rule'] == p[0] and p[1] in b['title'] for b in proven)]
    extra = [b for b in proven if not any(b['rule'] == p[0] and p[1] in b['title'] for p in PLANTED)]
    pressed = any('Delete' in s for scr in state['screens'] for s in scr['tried'])
    print(f"\nplanted {len(PLANTED)}, found {len(PLANTED) - len(missed)}, false alarms {len(extra)}, the delete button "
          f"{'WAS PRESSED' if pressed else 'left alone'}, {state['counts']['steps']} steps, {state['counts']['seconds']} s")
    for p in missed:
        print('  missed:', *p)
    for b in extra:
        print('  false alarm:', b['rule'], '|', b['title'])
    sys.exit(1 if missed or extra or pressed else 0)


if __name__ == '__main__':
    main()
