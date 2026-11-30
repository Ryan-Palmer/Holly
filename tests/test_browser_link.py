"""The link to Holly's Chrome extension (app/browser_link.py): who may connect, the protocol,
and ExtensionBackend over it, with a fake extension standing in for Chrome."""

import base64
import json
import threading

import pytest
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from app import browser_link as bl
from app import browser_steps as bs

SECRET = "s3cret-token"
EXT = "chrome-extension://abcdefghijklmnop"


@pytest.fixture
def link():
    lk = bl.Link(SECRET, port=0).start()
    yield lk
    lk.stop()


def url(lk):
    return f"ws://127.0.0.1:{lk.port}"


class FakeExtension:
    """Says hello, then answers each request from `pages`, like the real one's content script."""

    def __init__(self, lk, secret=SECRET, origin=EXT):
        self.ws = connect(url(lk), origin=origin, legacy=True)
        self.ws.send(json.dumps({"hello": secret, "version": 1}))
        self.welcome = json.loads(self.ws.recv())
        self.at, self.log = "https://tv.example/", []
        self.pages = {"https://tv.example/": [{"n": 0, "kind": "link", "name": "The Quiz"},
                                              {"n": 1, "kind": "search box", "name": "Search"}]}
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        try:
            for raw in self.ws:
                m = json.loads(raw)
                self.log.append(m)
                op, result = m["op"], None
                if op == "read":
                    result = self.pages.get(self.at, [])
                elif op == "title":
                    result = "TV"
                elif op == "url":
                    result = self.at
                elif op == "go":
                    self.at = m["url"]
                elif op == "screenshot":
                    result = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8 pixels").decode()
                elif op == "click" and m["n"] == 9:
                    self.ws.send(json.dumps({"id": m["id"], "ok": False, "error": "no such element"}))
                    continue
                self.ws.send(json.dumps({"id": m["id"], "ok": True, "result": result}))
        except ConnectionClosed:
            pass


def test_the_token_is_made_once_and_kept(tmp_path):
    f = tmp_path / "data" / "browser_link.token"
    first = bl.token(f)
    assert len(first) >= 30 and bl.token(f) == first


def test_a_web_page_cant_connect(link):
    with pytest.raises(InvalidStatus) as e:
        connect(url(link), origin="https://evil.example")
    assert e.value.response.status_code == 403


def test_the_wrong_token_is_closed_on(link):
    ws = connect(url(link), origin=EXT, legacy=True)
    ws.send(json.dumps({"hello": "guess", "version": 1}))
    with pytest.raises(ConnectionClosed) as e:
        ws.recv()
    assert e.value.rcvd.code == bl.CLOSED_BAD_HELLO
    assert not link.connected.is_set()


def test_a_named_extension_only_that_one(tmp_path):
    lk = bl.Link(SECRET, port=0, extension_id="abcdefghijklmnop").start()
    try:
        with pytest.raises(InvalidStatus):
            connect(url(lk), origin="chrome-extension://someotherextension")
        assert FakeExtension(lk).welcome == {"welcome": 1}
    finally:
        lk.stop()


def test_with_no_extension_it_says_so(link):
    with pytest.raises(bl.NotConnected):
        link.ask("title", timeout=1)


def test_the_backend_drives_the_extension(link):
    ext = FakeExtension(link)
    assert ext.welcome == {"welcome": 1} and link.wait_for_extension(2)
    b = bl.ExtensionBackend(link)
    assert b.title() == "TV" and b.url() == "https://tv.example/"
    assert [e["name"] for e in b.read()] == ["The Quiz", "Search"]
    b.type({"n": 1}, "quiz", True)
    b.go("https://tv.example/quiz")
    assert b.url() == "https://tv.example/quiz"
    assert b.screenshot([[0, "1"]]) == b"\xff\xd8 pixels"
    assert {"id": 4, "op": "type", "n": 1, "words": "quiz", "enter": True} in ext.log


def test_an_extension_error_comes_back_as_one(link):
    FakeExtension(link)
    link.wait_for_extension(2)
    with pytest.raises(RuntimeError, match="no such element"):
        bl.ExtensionBackend(link).click({"n": 9})


def test_a_new_extension_replaces_the_old(link):
    old = FakeExtension(link)
    new = FakeExtension(link)
    new.at = "https://new.example/"
    assert bl.ExtensionBackend(link).url() == "https://new.example/"
    with pytest.raises(ConnectionClosed):
        old.ws.recv(timeout=2)


def test_steps_run_through_the_link(link):
    """The whole loop, through the WebSocket: the scripted model types into the search box."""
    FakeExtension(link)
    link.wait_for_extension(2)

    class Lm:
        answers = ["TYPE 2 quiz", "DONE"]

        def ask_sure(self, *a, **k):
            return self.answers.pop(0), 0.99

    said = bs.Steps(bl.ExtensionBackend(link), Lm(), None, say=lambda *_: None).do("search for the quiz")
    assert said == "Done."


def test_only_to_this_machine_by_its_own_name():
    """A web page can point its own domain at 127.0.0.1 (DNS rebinding): its Host header says so."""
    assert bl.allowed_host("127.0.0.1:8766", 8766) and bl.allowed_host("localhost:8766", 8766)
    assert not bl.allowed_host("evil.example:8766", 8766) and not bl.allowed_host(None, 8766)
