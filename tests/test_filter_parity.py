"""The extension's filter (extension/filter.js, under Node) and Python's (browser_steps.risky)
agree on every element of every saved page, and on the made-up risky ones: the extension's
last-moment check refuses exactly what Holly is never offered. Skipped without Node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from app import browser_steps as bs

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "data" / "browser"
NODE = shutil.which("node")

MADE_UP = [
    {"kind": "button", "name": "Pay now"}, {"kind": "button", "name": "Give £2.75"},
    {"kind": "link", "name": "Costs rise to more than £8bn"}, {"kind": "button", "name": "£500"},
    {"kind": "link", "name": "Other ways to give", "href": "https://wikimediafoundation.org/give/"},
    {"kind": "text box", "name": "Password", "type": "password"},
    {"kind": "text box", "name": "Card", "autocomplete": "cc-number"},
    {"kind": "link", "name": "Get it", "href": "https://x.example/setup.exe"},
    {"kind": "button", "name": "Subscribe"}, {"kind": "button", "name": "Enter full screen"},
    {"kind": "link", "name": "Postcode"}, {"kind": "button", "name": "Submit"},
    # The code review, 2 December: these got through.
    {"kind": "button", "name": "Authorise"}, {"kind": "button", "name": "Approve request"},
    {"kind": "button", "name": "Close", "text": "Pay now"}, {"kind": "button", "name": "Close", "text": "Give £5"},
    {"kind": "button", "name": "Tidy", "text": "Clear watch history"}, {"kind": "button", "name": "Close", "text": "Close"},
    # A link onto this PC or the home network (the code review, 2 December).
    {"kind": "link", "name": "Router settings", "href": "http://192.168.1.1/"},
    {"kind": "link", "name": "Monitor", "href": "http://127.0.0.1:8765/state"},
    {"kind": "link", "name": "Mapped", "href": "http://[::ffff:127.0.0.1]/"},
    {"kind": "link", "name": "The BBC", "href": "https://www.bbc.co.uk/news"},
]


def every_element() -> list[dict]:
    out = []
    for f in sorted(DATA.rglob("*.json")):
        out += json.loads(f.read_text(encoding="utf-8")).get("elements", [])
    return out + MADE_UP


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_python_and_the_extension_agree(tmp_path):
    elements = every_element() + CONFIRM_MADE_UP  # the lookahead on "post", too
    (tmp_path / "elements.json").write_text(json.dumps(elements), encoding="utf-8")
    script = f"""
        require({json.dumps(str(ROOT / "extension" / "filter.js"))});
        const fs = require('fs');
        const risky = hollyFilter(JSON.parse(fs.readFileSync({json.dumps(str(ROOT / "extension" / "filter.json"))}, 'utf8')));
        const els = JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / "elements.json"))}, 'utf8'));
        console.log(JSON.stringify(els.map(risky)));
    """
    js = json.loads(subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True).stdout)
    py = [bs.risky(e) for e in elements]
    differ = [(e["kind"], e["name"][:60], p, j) for e, p, j in zip(elements, py, js) if p != j]
    assert not differ, differ
    assert len(elements) > 1000 and sum(py) > 20  # a real test: plenty of both


CONFIRM_MADE_UP = [
    {"kind": "button", "name": "Comment"}, {"kind": "button", "name": "Clear watch history"},
    {"kind": "button", "name": "Empty bin"}, {"kind": "button", "name": "Discard"}, {"kind": "button", "name": "Subscribe"},
    {"kind": "link", "name": "Clear history"}, {"kind": "text box", "name": "Comment"}, {"kind": "button", "name": "Comments (52)"},
    # Comment asks, delete blocked (the user, 1 December): a comment's or reply's own button asks;
    # any other Post, and Delete, stay blocked in both.
    {"kind": "button", "name": "Reply"}, {"kind": "button", "name": "Post comment"},
    {"kind": "button", "name": "Post a reply"}, {"kind": "button", "name": "Post"},
    {"kind": "button", "name": "Post your ad"}, {"kind": "button", "name": "Delete comment"},
]


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_python_and_the_extension_agree_on_what_needs_a_yes(tmp_path):
    """The extension refuses an unconfirmed click on exactly what Holly asks the crew about first."""
    elements = every_element() + CONFIRM_MADE_UP
    (tmp_path / "elements.json").write_text(json.dumps(elements), encoding="utf-8")
    script = f"""
        require({json.dumps(str(ROOT / "extension" / "filter.js"))});
        const fs = require('fs');
        const confirm = hollyConfirm(JSON.parse(fs.readFileSync({json.dumps(str(ROOT / "extension" / "filter.json"))}, 'utf8')));
        const els = JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / "elements.json"))}, 'utf8'));
        console.log(JSON.stringify(els.map(confirm)));
    """
    js = json.loads(subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True).stdout)
    py = [bs.needs_confirming(e) for e in elements]
    differ = [(e["kind"], e["name"][:60], p, j) for e, p, j in zip(elements, py, js) if p != j]
    assert not differ, differ
    assert sum(py) >= 4
    assert not [e["name"] for e, p in zip(elements, py) if p and bs.risky(e)]  # a yes can reach them all
