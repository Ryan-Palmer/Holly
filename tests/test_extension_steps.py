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
  media: () => ({found: true, playing: true, fullscreen}),
};
const chrome = {
  storage: {local: {get: async () => ({})}, session: {get: async () => ({tabId: 7}), set: async () => {}, remove: async () => {}},
            onChanged: listener},
  alarms: {create: noop, onAlarm: listener},
  runtime: {onStartup: listener, onInstalled: listener, onMessage: listener, getURL: s => s},
  action: {setBadgeText: noop, setBadgeBackgroundColor: noop},
  tabs: {get: async () => ({...tab}), update: async () => ({...tab})},
  windows: {update: async () => {}},
  scripting: {executeScript: async ({files, args}) => {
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
      if (method === 'Input.dispatchMouseEvent' && params.type === 'mousePressed' && scenario === 'button') fullscreen = true;
      if (method === 'Runtime.evaluate' && params.userGesture && scenario !== 'stubborn') fullscreen = true;
      return {};
    },
  },
};
const ctx = vm.createContext({chrome, WebSocket: class { constructor() { this.readyState = 0; } close() {} },
  importScripts: noop, console, fetch: async () => ({json: async () => ({})}), hollyFilter: () => () => false, hollyConfirm: () => () => false,
  setTimeout: (f, ms) => realTimeout(f, Math.min(ms, 50)), setInterval: noop, clearInterval: noop,
  URL, JSON, Promise, Error, String, Math, Date, Object, Array});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
const OPS = vm.runInContext('OPS', ctx);
(async () => {
  let out = {};
  if (scenario === 'search') {
    pageItems = [{n: 3, kind: 'search box', name: 'Search'}];
    await OPS.type({n: 3, words: 'Gamers Nexus', enter: true});
    calls.push('returned');
    pageItems = [];
  } else {
    if (scenario === 'button') pageItems = [{n: 5, kind: 'button', name: 'Full screen (f)'}];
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
