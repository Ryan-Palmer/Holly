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


def hello(ws, secret=SECRET, nonce="n" * 32):
    """The handshake, as the extension does it: Holly's proof checked, then its own answer."""
    ws.send(json.dumps({"hello": 2, "version": 2, "nonce": nonce}))
    got = json.loads(ws.recv())
    assert got["proof"] == bl.proof(SECRET, "holly", nonce, got["challenge"])  # Holly knows it
    assert SECRET not in json.dumps(got)  # and never says it
    ws.send(json.dumps({"answer": bl.proof(secret, "extension", got["challenge"], nonce)}))
    return json.loads(ws.recv())


class FakeExtension:
    """Says hello, then answers each request from `pages`, like the real one's content script."""

    def __init__(self, lk, secret=SECRET, origin=EXT):
        self.ws = connect(url(lk), origin=origin, legacy=True)
        self.welcome = hello(self.ws, secret)
        self.at, self.log = "https://tv.example/", []
        self.pages = {"https://tv.example/": [{"n": 0, "kind": "link", "name": "The Quiz"},
                                              {"n": 1, "kind": "search box", "name": "Search"}],
                      "https://tv.example/quiz": [{"n": 0, "kind": "button", "name": "Clear watch history"},
                                                  {"n": 1, "kind": "link", "name": "Home", "href": "https://tv.example/"}]}
        # The page's video and scroll, as page.js's media() and state() report them. `stuck`: the
        # page takes no notice of what it's told (a pause that doesn't pause, a scroll that doesn't).
        self.video = {"found": True, "playing": True, "fullscreen": False, "muted": False, "volume": 60}
        self.y, self.unsaved, self.stuck = 0, False, False
        threading.Thread(target=self.serve, daemon=True).start()

    def act(self, op, m):
        """What the page does when it's told: nothing, if it's stuck."""
        if self.stuck:
            return
        v = self.video
        if op == "click" and m["n"] == 1 and self.at == "https://tv.example/quiz":
            self.at = "https://tv.example/"
        elif op in ("pause", "resume"):
            v["playing"] = op == "resume"
        elif op in ("fullscreen", "exitFullscreen"):
            v["fullscreen"] = op == "fullscreen"
        elif op == "volume":
            if m["which"] in ("mute", "unmute"):
                v["muted"] = m["which"] == "mute"
            else:
                v["volume"] = max(5, min(100, v["volume"] + (20 if m["which"] == "up" else -20)))
        elif op == "seek":
            v["seconds"] = max(0, v.get("seconds", 300) + m["seconds"])
        elif op == "scroll":
            self.y = (2100 if m["down"] else 0) if m["end"] else max(0, min(2100, self.y + (700 if m["down"] else -700)))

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
                elif op == "go" and not self.stuck:
                    self.at = m["url"]
                elif op == "screenshot":
                    result = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8 pixels").decode()
                    if self.video.get("black_in_photo"):  # background.js withFrame: the video's own frame put in
                        result = {"jpeg": result, "note": "the video was black in Chrome's photograph (2/255); "
                                                          "the page's frame (88) put in its place"}
                elif op == "click" and m["n"] == 9:
                    self.ws.send(json.dumps({"id": m["id"], "ok": False, "error": "no such element"}))
                    continue
                elif op == "click" and self.pages.get(self.at, [{}] * (m["n"] + 1))[m["n"]].get("name") == "Clear watch history" \
                        and not m.get("confirmed"):  # the extension's check on what's hard to undo
                    self.ws.send(json.dumps({"id": m["id"], "ok": False, "error": "hard to undo: the crew must say yes"}))
                    continue
                elif op == "media":
                    result = dict(self.video)
                elif op == "state":
                    result = {"y": self.y, "height": 3000, "viewport": 900, "unsaved": self.unsaved}
                if op in ("click", "pause", "resume", "fullscreen", "exitFullscreen", "volume", "scroll"):
                    self.act(op, m)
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
    with pytest.raises(ConnectionClosed) as e:
        hello(ws, "guess")
    assert e.value.rcvd.code == bl.CLOSED_BAD_HELLO
    assert not link.connected.is_set()


def test_an_old_hello_with_the_token_in_it_is_refused(link):
    # The token sent as it was, before the code review (2 December): never again.
    ws = connect(url(link), origin=EXT, legacy=True)
    ws.send(json.dumps({"hello": SECRET, "version": 1}))
    with pytest.raises(ConnectionClosed) as e:
        ws.recv()
    assert e.value.rcvd.code == bl.CLOSED_BAD_HELLO and not link.connected.is_set()


def test_the_proofs_differ_by_side_and_nonce():
    assert bl.proof("k", "holly", "a", "b") != bl.proof("k", "extension", "a", "b")
    assert bl.proof("k", "holly", "a", "b") != bl.proof("k", "holly", "b", "a")
    assert bl.proof("k", "holly", "a", "b") != bl.proof("j", "holly", "a", "b")


def test_a_named_extension_only_that_one(tmp_path):
    lk = bl.Link(SECRET, port=0, extension_id="abcdefghijklmnop").start()
    try:
        with pytest.raises(InvalidStatus):
            connect(url(lk), origin="chrome-extension://someotherextension")
        assert FakeExtension(lk).welcome == {"welcome": 2}
    finally:
        lk.stop()


def test_with_no_extension_it_says_so(link):
    with pytest.raises(bl.NotConnected):
        link.ask("title", timeout=1)


def test_the_backend_drives_the_extension(link):
    ext = FakeExtension(link)
    assert ext.welcome == {"welcome": 2} and link.wait_for_extension(2)
    b = bl.ExtensionBackend(link)
    assert b.title() == "TV" and b.url() == "https://tv.example/"
    assert [e["name"] for e in b.read()] == ["The Quiz", "Search"]
    b.type({"n": 1}, "quiz", True)
    b.go("https://tv.example/quiz")
    assert b.url() == "https://tv.example/quiz"
    assert b.screenshot([[0, "1"]]) == b"\xff\xd8 pixels"
    assert {"id": 4, "op": "type", "n": 1, "words": "quiz", "enter": True} in ext.log


def test_a_screenshot_with_the_videos_frame_put_in_says_so_in_his_log(link):
    # Chrome's photograph of a full-screen YouTube video came back black (15 December): the
    # extension puts the page's own frame in, and his log says it did.
    ext = FakeExtension(link)
    assert link.wait_for_extension(2)
    b = bl.ExtensionBackend(link)
    assert b.screenshot([]) == b"\xff\xd8 pixels" and b.shot_note == ""
    ext.video["black_in_photo"] = True
    said = []
    steps = bs.Steps(b, None, None, say=said.append)
    assert steps.shot([]) == b"\xff\xd8 pixels"
    assert said == ["  [screenshot] the video was black in Chrome's photograph (2/255); the page's frame (88) put in its place"]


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


# Each action checked on the page, through the link (1 December) ------------------------------

class NoModel:
    def __init__(self, *answers):
        self.answers = list(answers)

    def ask_sure(self, *a, **k):
        return self.answers.pop(0), 0.99


def steps_on(lk, *answers, at="https://tv.example/quiz"):
    ext = FakeExtension(lk)
    lk.wait_for_extension(2)
    ext.at = at
    s = bs.Steps(bl.ExtensionBackend(lk), NoModel(*answers), None, say=lambda *_: None)
    s.VERIFY_WAIT_S = s.SETTLE_S = s.HOLD_S = 0
    return s, ext


def test_the_page_state_comes_through_the_link(link):
    s, ext = steps_on(link)
    b = bl.ExtensionBackend(link)
    assert b.media()["volume"] == 60 and b.state() == {"y": 0, "height": 3000, "viewport": 900, "unsaved": False}


@pytest.mark.parametrize("request_, check", [
    ("pause", lambda e: not e.video["playing"]),
    ("make it full screen", lambda e: e.video["fullscreen"]),
    ("turn it down", lambda e: e.video["volume"] == 40),
    ("mute it", lambda e: e.video["muted"]),
    ("scroll down", lambda e: e.y == 700),
])
def test_through_the_link_each_kind_is_checked_and_passes(link, request_, check):
    s, ext = steps_on(link)
    assert s.do(request_) == "Done." and check(ext)


@pytest.mark.parametrize("request_, why", [
    ("pause", "pause was pressed, but it's still playing"),
    ("make it full screen", "fullscreen was pressed, but it didn't go full screen"),
    ("turn it down", "volume down was pressed, but the volume didn't change"),
    ("mute it", "mute was pressed, but it isn't muted"),
    ("scroll down", "the page didn't move"),
])
def test_through_the_link_each_kind_is_checked_and_fails(link, request_, why):
    s, ext = steps_on(link)
    ext.stuck, ext.y = True, 700  # part way down the page, which takes no notice
    assert s.do(request_) == f"Not done: {why}."


def test_through_the_link_resume_is_checked(link):
    s, ext = steps_on(link)
    ext.video["playing"] = False
    assert s.do("resume") == "Done." and ext.video["playing"]
    ext.video["playing"], ext.stuck = False, True
    assert s.do("resume") == "Not done: resume was pressed, but it isn't playing."


def test_through_the_link_opening_and_a_link_are_checked(link):
    s, ext = steps_on(link, "CLICK 2", "DONE")
    assert s.do("go home") == "Done." and ext.at == "https://tv.example/"
    s, ext = steps_on(link, "OPEN tv.example/news", "DONE")
    assert s.do("open the news") == "Done." and ext.at == "https://tv.example/news"
    s, ext = steps_on(link, "CLICK 2")
    ext.stuck = True
    assert s.do("go home") == "Not done: the link 'Home' was clicked, but the page didn't change."
    s, ext = steps_on(link, "OPEN tv.example/news")
    ext.stuck = True
    assert s.do("open the news") == "Not done: https://tv.example/news was opened, but the page didn't change."


def test_through_the_link_hard_to_undo_waits_for_a_yes(link):
    s, ext = steps_on(link, "CLICK 1")
    assert s.do("subscribe").startswith(bs.CONFIRM_ASK)
    assert not [m for m in ext.log if m["op"] == "click"]  # not pressed while he asks
    assert s.answer(True) == "Done."
    assert [m for m in ext.log if m["op"] == "click"][-1] == {"id": ext.log[-1]["id"], "op": "click", "n": 0,
                                                               "confirmed": True}
    s, ext = steps_on(link, "CLICK 1")
    s.do("subscribe")
    assert s.answer(False).startswith("Not done: the crew said no")
    assert not [m for m in ext.log if m["op"] == "click"]


def test_through_the_link_unconfirmed_is_refused_by_the_extension(link):
    FakeExtension(link).at = "https://tv.example/quiz"
    link.wait_for_extension(2)
    with pytest.raises(bl.Refused, match="hard to undo"):
        bl.ExtensionBackend(link).click({"n": 0, "kind": "button", "name": "Clear watch history"})


def test_through_the_link_closing_with_words_typed_asks_first(link):
    s, ext = steps_on(link)
    ext.unsaved = True
    assert s.do("close this tab").startswith(bs.CONFIRM_ASK)
    assert not [m for m in ext.log if m["op"] == "closeTab"]
    assert s.answer(True) == "Done." and [m for m in ext.log if m["op"] == "closeTab"]
