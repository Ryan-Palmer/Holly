"""The link between Holly and his Chrome extension (stage 2 of the extension plan): a WebSocket
on 127.0.0.1 that the extension connects to, and ExtensionBackend, browser_steps.Backend over it.

Who may connect: only a Chrome extension (its Origin is chrome-extension://..., which no web
page can claim), and only one that knows the token in data/browser_link.token, written here the
first time and pasted once into the extension's options. A web page can't connect at all; another
program on the PC can fake the Origin, but not know the token. Holly listens on 127.0.0.1
only, and checks the Host header too, so a web page can't reach it through a DNS trick.

The token itself is never sent, either way. Each side proves it knows it, Holly first: the
extension sent it to whatever answered on 127.0.0.1:8766, and acted on what that asked before
any welcome (the code review, 2 December), so a program there while Holly was off could have
had the token, and the pages in his tab. Now it obeys only once Holly has proved himself.

The protocol, JSON both ways (proof(who, a, b) = HMAC-SHA256 of "who|a|b" with the token, in hex):
  extension, first:  {"hello": 2, "version": 2, "nonce": N}
  Holly:             {"challenge": C, "proof": proof("holly", N, C)}   (the extension checks it)
  extension:         {"answer": proof("extension", C, N)}
  Holly:             {"welcome": 2}, or closes (4401)
  Holly asks:        {"id": 7, "op": "read" | "title" | "url" | "go" | "click" | "type"
                       | "scroll" | "screenshot" | "media" | "state" | ..., ...its arguments}
  extension answers: {"id": 7, "ok": true, "result": ...}  or  {"id": 7, "ok": false, "error": "..."}
  extension, every 20 s, to keep Chrome's background worker awake: {"ping": 1}

One extension at a time: a new one replaces the old. The server runs on its own thread with
its own event loop, so the steps (blocking, on a worker thread) can call it from anywhere.

    python -m app.browser_link       # wait for the extension, then report what's on its page
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import secrets
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKEN_FILE = ROOT / "data" / "browser_link.token"
HOST = "127.0.0.1"
PORT = 8766
VERSION = 2
HELLO_TIMEOUT_S = 5.0
ANSWER_TIMEOUT_S = 20.0  # a page load can take a while
CLOSED_BAD_HELLO = 4401


class NotConnected(RuntimeError):
    """No extension is connected: Chrome closed, or the extension not installed."""

    @property
    def reason(self) -> str:
        return str(self)


class Refused(RuntimeError):
    """The extension wouldn't, or couldn't: `reason` is its own words ("that's one of the sites
    you've told me to leave alone"), fit to tell the crew."""

    def __init__(self, op: str, reason: str):
        super().__init__(f"the extension couldn't {op}: {reason}")
        self.reason = reason


def token(path: Path = TOKEN_FILE) -> str:
    """The shared secret, made the first time: 32 random characters, kept in data/ (not in git)."""
    if path.exists() and (t := path.read_text(encoding="utf-8").strip()):
        return t
    path.parent.mkdir(parents=True, exist_ok=True)
    t = secrets.token_urlsafe(24)
    path.write_text(t + "\n", encoding="utf-8")
    return t


def proof(secret: str, who: str, a: str, b: str) -> str:
    """What proves `who` knows the token, for these two nonces, without sending it."""
    return hmac.new(secret.encode(), f"{who}|{a}|{b}".encode(), hashlib.sha256).hexdigest()


def allowed_origin(origin: str | None, extension_id: str | None = None) -> bool:
    if not origin or not origin.startswith("chrome-extension://"):
        return False
    return extension_id is None or origin == f"chrome-extension://{extension_id}"


def allowed_host(host: str | None, port: int) -> bool:
    return host in (f"{HOST}:{port}", f"localhost:{port}")


class Link:
    """The server, and the one extension connected to it."""

    def __init__(self, secret: str, port: int = PORT, extension_id: str | None = None):
        self.secret, self.port, self.extension_id = secret, port, extension_id
        self.loop = asyncio.new_event_loop()
        self.conn = None  # the extension's connection, once it's said hello
        self.pending: dict[int, asyncio.Future] = {}
        self.next_id = 0
        self.connected = threading.Event()
        self.started = threading.Event()
        self._server = None
        self.thread = threading.Thread(target=self._run, name="browser-link", daemon=True)

    # The server, on its own thread ----------------------------------------------------

    def start(self) -> "Link":
        self.thread.start()
        self.started.wait(5)
        return self

    def stop(self) -> None:
        """Closes the extension's connection and the server, then the loop: in that order, or
        the connection's tasks are left behind on a closed loop."""
        async def shutdown():
            if self._server:
                self._server.close()
                await self._server.wait_closed()

        try:
            asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result(5)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(5)
            if not self.thread.is_alive():
                self.loop.close()

    def _run(self) -> None:
        from websockets.asyncio.server import serve

        asyncio.set_event_loop(self.loop)

        async def main():
            self._server = await serve(self._handle, HOST, self.port, process_request=self._check_request,
                                       max_size=8 * 1024 * 1024)  # a screenshot is ~200 KB
            self.port = self._server.sockets[0].getsockname()[1]  # when 0 was asked: the one given
            self.started.set()

        self.loop.run_until_complete(main())
        self.loop.run_forever()

    def _check_request(self, connection, request):
        """Before the WebSocket opens: from an extension, to 127.0.0.1. Anything else, refused."""
        if not allowed_origin(request.headers.get("Origin"), self.extension_id):
            return connection.respond(403, "Not from Holly's extension\n")
        if not allowed_host(request.headers.get("Host"), self.port):
            return connection.respond(403, "Wrong host\n")
        return None

    async def _handle(self, conn) -> None:
        try:
            hello = json.loads(await asyncio.wait_for(conn.recv(), HELLO_TIMEOUT_S))
        except Exception:
            await conn.close(CLOSED_BAD_HELLO, "no hello")
            return
        nonce = hello.get("nonce") if isinstance(hello, dict) else None
        if not isinstance(nonce, str) or not 16 <= len(nonce) <= 128:
            await conn.close(CLOSED_BAD_HELLO, "an old extension: reload it")
            return
        mine = secrets.token_hex(16)
        await conn.send(json.dumps({"challenge": mine, "proof": proof(self.secret, "holly", nonce, mine)}))
        try:
            answer = json.loads(await asyncio.wait_for(conn.recv(), HELLO_TIMEOUT_S))
        except Exception:
            await conn.close(CLOSED_BAD_HELLO, "no answer")
            return
        if not isinstance(answer, dict) or not hmac.compare_digest(
                str(answer.get("answer", "")), proof(self.secret, "extension", mine, nonce)):
            await conn.close(CLOSED_BAD_HELLO, "wrong token")
            return
        if self.conn is not None:  # a new extension (Chrome restarted, say) replaces the old
            await self.conn.close(1000, "replaced")
        self.conn = conn
        self.connected.set()
        await conn.send(json.dumps({"welcome": VERSION}))
        try:
            async for raw in conn:
                msg = json.loads(raw)
                if "ping" in msg:
                    continue
                fut = self.pending.pop(msg.get("id"), None)
                if fut and not fut.done():
                    fut.set_result(msg)
        except Exception:
            pass
        finally:
            if self.conn is conn:
                self.conn = None
                self.connected.clear()
                for fut in self.pending.values():
                    if not fut.done():
                        fut.set_exception(NotConnected("Chrome went away mid-step"))
                self.pending.clear()

    async def _ask(self, op: str, args: dict, timeout: float):
        if self.conn is None:
            raise NotConnected("Chrome isn't connected: is it open, with Holly's extension?")
        self.next_id += 1
        n = self.next_id
        fut = self.loop.create_future()
        self.pending[n] = fut
        await self.conn.send(json.dumps({"id": n, "op": op, **args}))
        try:
            msg = await asyncio.wait_for(fut, timeout)
        finally:
            self.pending.pop(n, None)
        if not msg.get("ok"):
            raise Refused(op, msg.get("error") or "no reason given")
        return msg.get("result")

    # From any thread ----------------------------------------------------------------

    def ask(self, op: str, timeout: float = ANSWER_TIMEOUT_S, **args):
        """One request to the extension, blocking until it answers."""
        return asyncio.run_coroutine_threadsafe(self._ask(op, args, timeout), self.loop).result(timeout + 1)

    def wait_for_extension(self, timeout: float) -> bool:
        return self.connected.wait(timeout)


VOLUMES = {"volume_up": "up", "volume_down": "down", "mute": "mute", "unmute": "unmute"}


class ExtensionBackend:
    """browser_steps.Backend in your own Chrome, through the extension. Elements are found again
    by the number the extension's page script put on them (data-holly-n), as on the bench."""

    def __init__(self, link: Link):
        self.link = link

    def read(self) -> list[dict]:
        return self.link.ask("read")

    def text(self, limit: int = 6000) -> str:
        """The page's words (page.js text()). An extension not reloaded since it was added has no
        "text": the caller goes by the screenshot alone."""
        return self.link.ask("text", limit=limit)

    def title(self) -> str:
        return self.link.ask("title")

    def url(self) -> str:
        return self.link.ask("url")

    def go(self, url: str) -> None:
        self.link.ask("go", url=url)

    def click(self, el: dict) -> None:
        """`confirmed`: the crew said yes to it; the extension won't press a button on the ask-first list
        (filter.json's "confirm": a comment's Comment button, Clear watch history) without."""
        self.link.ask("click", n=el["n"], **({"confirmed": True} if el.get("confirmed") else {}))

    def type(self, el: dict, words: str, enter: bool) -> None:
        self.link.ask("type", n=el["n"], words=words, enter=enter)

    def scroll(self, down: bool, end: bool = False) -> None:
        self.link.ask("scroll", down=down, end=end)

    def media(self) -> dict:
        return self.link.ask("media")

    def tabs(self) -> list[dict]:
        """His tabs in his group, in order: {"title", "url", "active"}."""
        return self.link.ask("tabs")

    def switch_tab(self, index: int) -> None:
        self.link.ask("switchTab", index=index)

    def state(self) -> dict:
        return self.link.ask("state")

    def show_media(self) -> None:
        self.link.ask("showMedia")

    COMMANDS = {"fullscreen": "fullscreen", "exit_fullscreen": "exitFullscreen", "pause": "pause",
                "resume": "resume", "back": "back", "new_tab": "newTab", "close_tab": "closeTab",
                "close_all_tabs": "closeAllTabs", "expand_small": "expandSmall"}

    def command(self, name: str, url: str = "") -> None:
        if name == "seek":  # `url` carries the seconds, back negative
            self.link.ask("seek", seconds=int(url))
            return
        if name in VOLUMES:
            self.link.ask("volume", which=VOLUMES[name])
            return
        if name == "volume_set":  # `url` carries the level, 0 to 100
            self.link.ask("volume", which="set", level=int(url))
            return
        return self.link.ask(self.COMMANDS[name], **({"url": url} if url else {}))  # expand_small: what it pressed

    shot_note = ""  # what the extension did to the last screenshot, if anything, for his log

    def screenshot(self, pairs: list[list]) -> bytes:
        """A JPEG of the page with these numbers drawn on, sent base64 (or as a data: URL), with a
        note beside it when the extension put the video's own frame in (background.js withFrame)."""
        data = self.link.ask("screenshot", pairs=pairs)
        self.shot_note = data.get("note", "") if isinstance(data, dict) else ""
        data = data["jpeg"] if isinstance(data, dict) else data
        return base64.b64decode(data.split(",", 1)[1] if data.startswith("data:") else data)


def main() -> None:
    link = Link(token()).start()
    print(f"Listening on {HOST}:{link.port}. The extension's token is in {TOKEN_FILE}.")
    print("Waiting for the extension...", flush=True)
    try:
        while not link.wait_for_extension(1.0):
            pass
        b = ExtensionBackend(link)
        print(f"Connected. On: {b.title()} ({b.url()}), {len(b.read())} links, buttons and boxes.")
    except KeyboardInterrupt:
        pass
    finally:
        link.stop()


if __name__ == "__main__":
    main()
