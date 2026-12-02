"""The extension's side of the handshake (extension/background.js), run under Node with Chrome
stubbed (tests/ext_worker.js): it never sends the token, does nothing asked before Holly has
proved he knows it, and its proof is the one app/browser_link.py checks (the code review,
2 December: it sent the token to whatever answered, and did what that asked)."""

import json
import shutil
import subprocess
import threading
from pathlib import Path

import pytest
from websockets.sync.server import serve

from app import browser_link as bl

NODE = shutil.which("node")
WORKER = Path(__file__).with_name("ext_worker.js")
TOKEN = "s3cret-token-for-the-test"


def run_against(handler) -> tuple[list, str]:
    """The worker connected to a server running `handler(ws, seen)`; what the server saw, and
    what the worker printed."""
    seen: list = []
    with serve(lambda ws: handler(ws, seen), "127.0.0.1", 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.socket.getsockname()[1]
        out = subprocess.run([NODE, str(WORKER), str(port), TOKEN], capture_output=True, text=True, timeout=20)
        server.shutdown()
    return seen, out.stdout + out.stderr


def holly(ws, seen):
    hello = json.loads(ws.recv())
    seen.append(hello)
    ws.send(json.dumps({"challenge": "c" * 32, "proof": bl.proof(TOKEN, "holly", hello["nonce"], "c" * 32)}))
    answer = json.loads(ws.recv())
    seen.append(answer["answer"] == bl.proof(TOKEN, "extension", "c" * 32, hello["nonce"]))
    ws.send(json.dumps({"welcome": 2}))
    ws.send(json.dumps({"id": 1, "op": "url"}))
    seen.append(json.loads(ws.recv()))


def impostor(ws, seen):
    hello = json.loads(ws.recv())
    seen.append(hello)
    ws.send(json.dumps({"challenge": "c" * 32, "proof": "0" * 64}))
    ws.send(json.dumps({"welcome": 2}))
    ws.send(json.dumps({"id": 1, "op": "url"}))
    try:
        for raw in ws:
            seen.append(json.loads(raw))
    except Exception:
        pass
    seen.append(("closed", ws.close_code))


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_with_holly_it_proves_itself_and_then_acts():
    seen, printed = run_against(holly)
    assert TOKEN not in json.dumps(seen[0]) and len(seen[0]["nonce"]) >= 16, printed
    assert seen[1] is True, printed  # its proof is the one Holly checks
    assert seen[2]["id"] == 1, printed  # and only now does what he asks
    assert "badge (ready)" in printed


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_with_anything_else_on_the_port_it_does_nothing_and_goes():
    seen, printed = run_against(impostor)
    assert TOKEN not in json.dumps(seen[0])
    assert not any(isinstance(m, dict) and ("id" in m or "answer" in m) for m in seen[1:]), seen
    assert ("closed", 4403) in seen and "badge !" in printed, (seen, printed)


@pytest.mark.skipif(not NODE, reason="Node isn't installed")
def test_the_extension_opens_websites_not_this_pc_or_the_home_network():
    # As browser_steps.not_a_website (the code review, 2 December).
    from app.browser_steps import not_a_website

    urls = ["https://www.bbc.co.uk/", "http://127.0.0.1:8765/state", "http://192.168.1.1", "http://localhost:8765",
            "http://router.lan", "http://[::1]/", "http://8.8.8.8", "http://172.20.0.1", "https://youtube.com/watch",
            # Written other ways (the code review, 2 December: Python and the extension disagreed).
            "http://127.1/", "http://0x7f.0.0.1/", "http://0177.0.0.1/", "http://[::ffff:127.0.0.1]/",
            "http://[::ffff:192.168.1.1]/", "http://[::ffff:8.8.8.8]/"]
    script = ("require(process.argv[3]);"
              "const src = require('fs').readFileSync(process.argv[1], 'utf8');"
              r"eval(src.match(/function guardAddress[\s\S]*?\r?\n}\r?\n/)[0]);"
              "for (const u of JSON.parse(process.argv[2])) { let ok = true; try { guardAddress(u) } catch (e) { ok = false }"
              " console.log(ok) }")
    ext = WORKER.parent.parent / "extension"
    out = subprocess.run([NODE, "-e", script, str(ext / "background.js"), json.dumps(urls), str(ext / "filter.js")],
                         capture_output=True, text=True, timeout=20)
    assert out.stdout.split() == [str(not_a_website(u) is None).lower() for u in urls], out.stderr
    assert out.stdout.split()[:2] == ["true", "false"]
