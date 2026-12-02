"""The extension's link to Holly (extension/background.js), under Node with Chrome and the
WebSocket stood in: one connection at a time. Live, the alarm, start-up and the worker waking all
called connect() at once; two sockets connected, Holly kept the newer, the older one's close
cleared it and started another, round and round, and a request landed in a gap: "Chrome went away
mid-step" (30 November). Skipped without Node."""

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
const sockets = [];
class FakeSocket {
  static CONNECTING = 0; static OPEN = 1; static CLOSED = 3;
  constructor(url) { this.url = url; this.readyState = 0; this.sent = []; sockets.push(this); }
  send(s) { this.sent.push(s); }
  close() { this.readyState = 3; this.onclose && this.onclose({code: 1000}); }
}
const noop = () => {};
const listener = {addListener: noop};
const chrome = {
  storage: {local: {get: async () => ({token: 't'})}, session: {get: async () => ({}), set: async () => {}},
            onChanged: listener},
  alarms: {create: noop, onAlarm: listener},
  runtime: {onStartup: listener, onInstalled: listener, onMessage: listener, getURL: s => s},
  action: {setBadgeText: noop, setBadgeBackgroundColor: noop},
};
const ctx = vm.createContext({chrome, WebSocket: FakeSocket, importScripts: noop, console,
  fetch: () => new Promise(noop), hollyFilter: noop, hollyConfirm: noop, setTimeout: noop, setInterval: noop, clearInterval: noop,
  URL, JSON, Promise, Error, String, Math, Date, crypto: globalThis.crypto, TextEncoder});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
(async () => {
  await new Promise(r => setImmediate(r));          // the connect() the script makes as it loads
  await Promise.all([vm.runInContext('connect()', ctx), vm.runInContext('connect()', ctx),
                     vm.runInContext('connect()', ctx)]);
  const once = sockets.length;
  // A socket already replaced closes: the current one stays his link.
  const current = sockets[sockets.length - 1];
  const old = new FakeSocket('old');
  vm.runInContext('listen', ctx)(old, 't');
  old.close();
  const kept = vm.runInContext('ws', ctx) === current;
  console.log(JSON.stringify({once, kept}));
})();
"""


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_one_connection_at_a_time(tmp_path):
    (tmp_path / "harness.js").write_text(HARNESS, encoding="utf-8")
    out = subprocess.run([NODE, str(tmp_path / "harness.js"), str(ROOT / "extension" / "background.js")],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got == {"once": 1, "kept": True}
