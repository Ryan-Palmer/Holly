"""page.js's state() under Node, on a stand-in page: words typed into the page count as unsaved only
in a box Holly typed into, or the one the crew have the cursor in. A box the page's own scripts
filled in isn't anyone's typing (the code review, 1 December). Skipped without Node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NODE = shutil.which("node")

HARNESS = r"""
const fs = require('fs');
const mk = (tag, attrs, props) => ({
  tagName: tag, attrs: {...attrs}, isContentEditable: false, innerText: '', name: '',
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
  hasAttribute(k) { return k in this.attrs; },
  setAttribute(k, v) { this.attrs[k] = String(v); },
  removeAttribute(k) { delete this.attrs[k]; },
  querySelector() { return null; },
  ...props,
});
const prefilled = mk('INPUT', {type: 'text', 'aria-label': 'Your name'}, {value: 'Jo', defaultValue: ''});
const comment = mk('TEXTAREA', {'aria-label': 'Add a comment'}, {value: 'what a song', defaultValue: ''});
const search = mk('INPUT', {type: 'search', 'aria-label': 'Search'}, {value: 'fish pie', defaultValue: ''});
const els = [prefilled, comment, search];
globalThis.HTMLElement = class {};
globalThis.document = {querySelectorAll: () => els, activeElement: null, getElementById: () => null,
                       scrollingElement: {scrollHeight: 3000}, documentElement: {scrollHeight: 3000}};
globalThis.window = {scrollY: 700};
globalThis.innerHeight = 900;
window.innerHeight = 900;
eval(fs.readFileSync(process.argv[2], 'utf8'));
const out = {};
out.nobody = holly.state();
comment.setAttribute('data-holly-typed', '1');
out.holly = holly.state();
comment.removeAttribute('data-holly-typed');
document.activeElement = prefilled;
out.focused = holly.state();
document.activeElement = search;
out.search = holly.state();
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_unsaved_is_only_typing_not_what_the_page_filled_in(tmp_path):
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    out = subprocess.run([NODE, str(harness), str(ROOT / "extension" / "page.js")], capture_output=True, text=True,
                         timeout=30)
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["nobody"] == {"y": 700, "height": 3000, "viewport": 900, "unsaved": False}  # filled in by the page
    assert got["holly"]["unsaved"]  # a box he typed into
    assert got["focused"]["unsaved"]  # the crew's cursor in a box with words in it
    assert not got["search"]["unsaved"]  # a search box isn't work to lose


def test_typing_marks_the_box():
    page = (ROOT / "extension" / "page.js").read_text(encoding="utf-8")
    typing = page[page.index("    type(n, words, enter) {"):page.index("el.focus();", page.index("    type(n, words, enter) {"))]
    assert "data-holly-typed" in typing


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_an_input_buttons_value_and_a_button_called_a_link():
    """The code review, 2 December: <input type=submit value="Pay now" aria-label="Close"> went by
    as "Close" (its value unread), and <button role=link> as a link, past the checks for buttons."""
    page = (ROOT / "extension" / "page.js").read_text(encoding="utf-8")
    funcs = page[page.index("  const nameOf = "):page.index("  // The page and every shadow root")]
    script = r"""
const mk = (tag, attrs, props) => ({tagName: tag, attrs, innerText: '', value: '', isContentEditable: false,
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }, querySelector() { return null; }, ...props});
globalThis.document = {getElementById: () => null};
""" + funcs + r"""
const pay = mk('INPUT', {type: 'submit', 'aria-label': 'Close'}, {type: 'submit', value: 'Pay now'});
const btn = mk('BUTTON', {role: 'link'}, {innerText: 'Give £5'});
const img = mk('INPUT', {type: 'image', alt: 'Pay now', 'aria-label': 'Close'}, {type: 'image'});
const pic = mk('BUTTON', {'aria-label': 'Close'}, {querySelector: () => ({alt: 'Pay now'})});
console.log(JSON.stringify([nameOf(pay), textOf(pay, nameOf(pay)), kindOf(pay), kindOf(btn),
                            textOf(img, nameOf(img)), textOf(pic, nameOf(pic))]));
"""
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == ["Close", {"text": "Pay now"}, "button", "button",
                                      {"text": "Pay now"}, {"text": "Pay now"}]  # and image buttons (review 2)
