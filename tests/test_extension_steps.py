"""The extension's own steps (extension/background.js), under Node with Chrome stood in: waiting for a
page that redraws itself in place after a search, and full screen when the player's button can't be
seen. Both found live on 30 November. Skipped without Node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NODE = shutil.which("node")

HARNESS = r"""
const vm = require('vm');
const fs = require('fs');
const scenario = process.argv[3];
const realTimeout = setTimeout;
const noop = () => {};
const listener = {addListener: noop};
const tab = {id: 7, url: 'https://www.youtube.com/', status: 'complete', windowId: 1, groupId: -1};
const calls = [];
let fullscreen = false;
let pageItems = [];
// page.js's functions, as they'd answer in the tab
const page = {
  describe: n => pageItems.find(e => e.n === n) || {n, kind: 'button', name: 'x'},
  type: () => { realTimeout(() => { tab.url = 'https://www.youtube.com/results?search_query=gn'; calls.push('moved'); }, 300); return true; },
  click: () => true,
  videoMiddle: () => ({x: 400, y: 300}),
  read: () => pageItems,
  where: () => ({x: 780, y: 520}),
  media: () => (scenario === 'audible' ? {found: true, playing: false, fullscreen} : {found: true, playing: true, fullscreen}),
  state: () => ({y: 700, height: 3000, viewport: 900, unsaved: true}),
};
page.click = () => { calls.push('clicked'); return true; };
const chrome = {
  storage: {local: {get: async () => ({})}, session: {get: async () => ({tabId: 7}), set: async () => {}, remove: async () => {}},
            onChanged: listener},
  alarms: {create: noop, onAlarm: listener},
  runtime: {onStartup: listener, onInstalled: listener, onMessage: listener, getURL: s => s},
  action: {setBadgeText: noop, setBadgeBackgroundColor: noop},
  tabs: {get: async () => ({...tab, audible: scenario === 'audible'}),
         update: async (id, how) => { if (how.active) calls.push('active ' + id); return {...tab}; },
         query: async () => [{id: 9, index: 2, title: 'Time Team', url: 'https://www.youtube.com/watch?v=1', windowId: 1},
                             {id: 7, index: 0, title: 'News', url: 'https://news.example/', windowId: 1},
                             {id: 8, index: 1, title: 'Mail', url: 'https://mail.example/', windowId: 1}]},
  windows: {get: async () => ({focused: scenario !== 'behind'}),
            update: async (id, how) => { if (how.focused) calls.push('focused'); }},
  scripting: {executeScript: async ({files, args}) => {
    if (scenario === 'hung') return new Promise(() => {});  // a page that never answers
    if (files) return [];
    const [name, a] = args;
    try { return [{result: {ok: true, value: await page[name](...a)}}]; }
    catch (e) { return [{result: {ok: false, error: String(e.message || e)}}]; }
  }},
  debugger: {
    attach: async () => calls.push('attach'),
    detach: async () => calls.push('detach'),
    sendCommand: async (target, method, params) => {
      calls.push(method + (params.type ? ':' + params.type : '') + (params.userGesture ? ':gesture' : ''));
      if (method === 'Input.dispatchMouseEvent' && params.type === 'mousePressed' && (scenario === 'button' || scenario === 'behind')) fullscreen = true;
      if (method === 'Runtime.evaluate' && params.userGesture && scenario !== 'stubborn') fullscreen = true;
      return {};
    },
  },
};
// The real filter (filter.js, filter.json), as the extension loads it.
const dir = require('path').dirname(process.argv[2]);
const filterJson = JSON.parse(fs.readFileSync(dir + '/filter.json', 'utf8'));
const ctx = vm.createContext({chrome, WebSocket: class { constructor() { this.readyState = 0; } close() {} },
  importScripts: noop, console, fetch: async () => ({json: async () => filterJson}),
  setTimeout: (f, ms) => realTimeout(f, Math.min(ms, 50)), clearTimeout, setInterval: noop, clearInterval: noop,
  URL, JSON, Promise, Error, String, Math, Date, Object, Array, RegExp, Boolean});
vm.runInContext(fs.readFileSync(dir + '/filter.js', 'utf8'), ctx);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
const OPS = vm.runInContext('OPS', ctx);
(async () => {
  let out = {};
  if (scenario === 'search') {
    pageItems = [{n: 3, kind: 'search box', name: 'Search'}];
    await OPS.type({n: 3, words: 'Gamers Nexus', enter: true});
    calls.push('returned');
    pageItems = [];
  } else if (scenario === 'unconfirmed' || scenario === 'confirmed') {
    pageItems = [{n: 4, kind: 'button', name: 'Clear watch history'}];
    try { await OPS.click({n: 4, confirmed: scenario === 'confirmed'}); } catch (e) { out.error = String(e.message || e); }
  } else if (scenario === 'state' || scenario === 'blank') {
    if (scenario === 'blank') tab.url = 'about:blank';
    out.state = await OPS.state();
  } else if (scenario === 'tabs') {
    tab.groupId = 3;
    out.tabs = await OPS.tabs();
    await OPS.switchTab({index: 2});
  } else if (scenario === 'hung') {
    try { await OPS.read(); } catch (e) { out.error = String(e.message || e); }
  } else if (scenario === 'audible') {
    out.media = await OPS.media();
  } else {
    if (scenario === 'button' || scenario === 'behind') pageItems = [{n: 5, kind: 'button', name: 'Full screen (f)'}];
    try { out.how = await OPS.fullscreen(); } catch (e) { out.error = String(e.message || e); }
  }
  out.calls = calls;
  out.fullscreen = fullscreen;
  console.log(JSON.stringify(out));
  process.exit(0);
})();
"""


def run(tmp_path, scenario: str) -> dict:
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    out = subprocess.run([NODE, str(harness), str(ROOT / "extension" / "background.js"), scenario],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_after_a_search_it_waits_for_the_results_page(tmp_path):
    """YouTube's search redraws the page in place: the tab never stops being "complete". It's done
    only once the address has changed, so the next read is the results, not the home page."""
    got = run(tmp_path, "search")
    assert got["calls"].index("moved") < got["calls"].index("returned")


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_no_full_screen_button_seen_the_player_goes_full_screen_itself(tmp_path):
    """YouTube's button can't be seen while the mouse is over the player (its title moves): the
    player's box is put full screen from the page, with the gesture the debugger lends."""
    got = run(tmp_path, "nobutton")
    assert got["fullscreen"] and got["how"] == {"box": True}
    assert "Runtime.evaluate:gesture" in got["calls"] and got["calls"][-1] == "detach"


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_the_players_own_button_comes_first(tmp_path):
    got = run(tmp_path, "button")
    assert got["fullscreen"] and got["how"]["button"] == "Full screen (f)" and "box" not in got["how"]
    assert "Input.dispatchMouseEvent:mousePressed" in got["calls"]
    assert not any(c.startswith("Runtime.evaluate") for c in got["calls"])


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_when_nothing_works_it_says_so(tmp_path):
    got = run(tmp_path, "stubborn")
    assert not got["fullscreen"] and "wouldn't go full screen" in got["error"]
    assert got["calls"][-1] == "detach"


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_something_hard_to_undo_isnt_pressed_unconfirmed(tmp_path):
    """The extension's own check, on the real filter: clearing history needs the crew's yes (1 December)."""
    got = run(tmp_path, "unconfirmed")
    assert "hard to undo" in got["error"] and "clicked" not in got["calls"]
    got = run(tmp_path, "confirmed")
    assert "error" not in got and "clicked" in got["calls"]


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_the_pages_state_and_a_blank_tabs(tmp_path):
    assert run(tmp_path, "state")["state"] == {"y": 700, "height": 3000, "viewport": 900, "unsaved": True}
    # A blank tab can't be scripted: nothing typed, so closing it isn't held up.
    assert run(tmp_path, "blank")["state"] == {"y": 0, "height": 0, "viewport": 0, "unsaved": False}


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_a_paused_video_in_a_tab_still_making_sound(tmp_path):
    """Chrome's sound icon stays a moment after a pause: still told as playing (hush and the rest go by
    that), with the page's own word that it saw the video paused."""
    m = run(tmp_path, "audible")["media"]
    assert m["playing"] and m["audible"] and m["seen"]



@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_his_window_is_brought_to_the_front_before_the_click(tmp_path):
    """Started with the snooker open from last time, and the monitor's page just opened in front,
    a real click on iPlayer's full screen button did nothing, five times (5 December). His window
    is focused first, as opening a page does, and a window that wasn't is noted."""
    got = run(tmp_path, "behind")
    assert got["fullscreen"] and got["how"]["unfocused"] is True
    assert got["calls"].index("focused") < got["calls"].index("Input.dispatchMouseEvent:mousePressed")
    assert "unfocused" not in run(tmp_path, "button")["how"]


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_his_tabs_in_order_and_going_to_one(tmp_path):
    """"Close this tab and press play on YouTube": he had no way to go to his YouTube tab (5 December).
    His group's tabs are listed in Chrome's order, his own marked, and one can be made his."""
    got = run(tmp_path, "tabs")
    assert [t["title"] for t in got["tabs"]] == ["News", "Mail", "Time Team"]
    assert [t["active"] for t in got["tabs"]] == [True, False, False]
    assert "active 9" in got["calls"] and "focused" in got["calls"]


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_a_hung_page_is_said_to_be_one_not_waited_on(tmp_path):
    """A YouTube page hung, and every request after waited Holly's whole 20 s on it (6 December). A
    page that doesn't answer a script in time is said to have hung, so the steps can open it afresh."""
    assert "isn't answering" in run(tmp_path, "hung")["error"]
