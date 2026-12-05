"""His face going away mid-reply (its window closed, or its sound stalled): his voice
carries on through the speakers, and nothing freezes."""

import asyncio
import socket
import subprocess
import sys
from pathlib import Path
import threading

import numpy as np
import pytest

from app import face_player
from app.face_player import HEADER, FacePlayer
from conftest import SilentPlayer


class Speakers(SilentPlayer):
    """The fallback Player, without a sound device."""
    instances = []

    def __init__(self, *args, **kwargs):
        self.chunks = 0
        Speakers.instances.append(self)

    def start(self):
        pass

    def put(self, audio):
        self.chunks += 1


def face_server(reads: int | None):
    """A stand-in face server: it reads `reads` messages, then closes; or with None,
    reads nothing at all, as when its sound device stalled. Returns its port."""
    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]

    def serve():
        conn, _ = srv.accept()
        if reads is None:
            threading.Event().wait(30)  # stuck
        for _ in range(reads or 0):
            head = conn.recv(HEADER.size, socket.MSG_WAITALL)
            if not head:
                break
            kind, size = HEADER.unpack(head)
            if size:
                conn.recv(size, socket.MSG_WAITALL)
        conn.close()
        srv.close()

    threading.Thread(target=serve, daemon=True).start()
    return port


@pytest.fixture
def face(monkeypatch):
    monkeypatch.setattr(face_player, "Player", Speakers)
    Speakers.instances.clear()
    made = []

    def make(reads):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        fp = FacePlayer(48000, face_server(reads), proc)
        made.append((fp, proc))
        fp.start()
        return fp, proc

    yield make
    for fp, proc in made:
        fp.close()
        proc.kill()


async def a_turn(fp: FacePlayer, chunks: int, size: int = 4800, pause: float = 0.0) -> None:
    fp.begin_turn()
    for i in range(chunks):
        fp.put(np.zeros(size, np.float32))
        if i == 0 and pause:
            await asyncio.sleep(pause)
    fp.end_turn()
    await asyncio.wait_for(fp.wait_done(), 10)


def test_window_closed_mid_reply(face):
    fp, proc = face(3)  # the sample rate, the turn's start, one chunk: then gone

    async def go():
        await a_turn(fp, 6, pause=0.5)
        assert fp.fallback is Speakers.instances[0] and Speakers.instances[0].chunks
        fp.wake()  # used to raise
        await a_turn(fp, 2)  # the next reply too

    asyncio.run(go())
    assert proc.wait(5) is not None  # the face's process is stopped


def test_stalled_face_doesnt_freeze_him(face, monkeypatch):
    monkeypatch.setattr(face_player, "SEND_TIMEOUT_S", 0.5)
    fp, proc = face(None)

    async def go():
        # Big chunks fill the socket's buffers; then a send times out and the speakers take over.
        await a_turn(fp, 200, size=48000)

    asyncio.run(asyncio.wait_for(go(), 20))
    assert fp.fallback is not None and "stopped taking audio" not in fp.device_name
    assert proc.wait(5) is not None


@pytest.mark.parametrize("crt", [True, False])
def test_the_crt_look_reaches_the_face(cfg, tmp_path, monkeypatch, crt):
    import dataclasses

    from app import face_player
    started = []
    monkeypatch.setattr(face_player, "ROOT", tmp_path)  # its log goes here, not over the real one
    monkeypatch.setattr(face_player.subprocess, "Popen", lambda args, **kw: started.append(args))
    face_player.start_server(dataclasses.replace(cfg.face, crt=crt), "WASAPI", "Speakers")
    assert ("--crt" in started[0]) == crt


def test_the_case_picture_reaches_the_face(cfg, tmp_path, monkeypatch):
    import dataclasses

    from app import face_player
    started = []
    monkeypatch.setattr(face_player, "ROOT", tmp_path)
    monkeypatch.setattr(face_player.subprocess, "Popen", lambda args, **kw: started.append(args))
    face_player.start_server(dataclasses.replace(cfg.face, crt=True, case="face/data/case.png"), "WASAPI", "Out")
    face_player.start_server(dataclasses.replace(cfg.face, crt=False, case="face/data/case.png"), "WASAPI", "Out")
    assert started[0][started[0].index("--case") + 1] == str(tmp_path / "face/data/case.png")
    assert "--case" not in started[1]  # only with the CRT look


def test_full_screen_reaches_the_face(cfg, tmp_path, monkeypatch):
    import dataclasses

    from app import face_player
    started = []
    monkeypatch.setattr(face_player, "ROOT", tmp_path)
    monkeypatch.setattr(face_player.subprocess, "Popen", lambda args, **kw: started.append(args))
    face_player.start_server(dataclasses.replace(cfg.face, full_screen=True), "WASAPI", "Out")
    face_player.start_server(cfg.face, "WASAPI", "Out")
    assert "--full-screen" in started[0] and "--full-screen" not in started[1]


def test_full_screen_turns_the_face_on(make_holly):
    from conftest import FakeLm

    holly = make_holly(FakeLm(), full_screen=True)
    assert holly.cfg.face.full_screen and holly.cfg.face.enabled
    assert not make_holly(FakeLm()).cfg.face.full_screen


def test_he_starts_without_the_face_if_it_isnt_installed(cfg, tmp_path, monkeypatch):
    import dataclasses

    from app import face_player
    monkeypatch.setattr(face_player, "ROOT", tmp_path)
    assert face_player.missing(cfg.face).startswith("its venv")
    for d in (cfg.face.python, "face/ditto-src", "face/checkpoints", cfg.face.image):
        (tmp_path / d).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / d).write_text("") if "." in Path(d).name else (tmp_path / d).mkdir(exist_ok=True)
    assert face_player.missing(cfg.face) == ""
    assert face_player.missing(dataclasses.replace(cfg.face, image="face/data/none.jpg")).startswith("the still")


def test_a_reply_starts_once_enough_is_in_hand():
    """His voice streams, and its first pieces can come slower than they play: a reply
    waits for START_BUFFER_S of it before it starts, so it doesn't run dry and glitch."""
    from face.server import SR, START_BUFFER_S, Turn, ready_to_start

    turn = Turn(1)
    turn.pending_len = int(START_BUFFER_S * SR) - 1
    assert not ready_to_start(turn)
    turn.pending_len += 1
    assert ready_to_start(turn)

    short = Turn(2)  # a reply shorter than the buffer: all of it here
    short.pending_len, short.ended = 100, True
    assert ready_to_start(short)

    searching = Turn(3)  # a few words, then a search: they go out now
    searching.pending_len, searching.gap = 100, True
    assert ready_to_start(searching)

    started = Turn(4)  # once playing, it plays on (a stutter is counted, not held)
    started.start = 0
    assert ready_to_start(started)


def test_static_eases_in_and_out_now_and_then():
    """Static on his screen: bursts a while apart, each rising smoothly from nothing to its
    peak and falling back, never a jump; nothing between them."""
    import sys
    sys.path.insert(0, str(Path(__file__).parents[1] / "face"))
    from screen import Static

    s = Static(every_s=60, rise_s=0.8, hold_s=0.5, fall_s=1.4, seed=1)
    levels = [s.level(i / 100) for i in range(100 * 3600)]  # an hour, at 100 Hz
    assert max(abs(a - b) for a, b in zip(levels, levels[1:])) < 0.03  # eased: no jumps
    bursts = sum(1 for a, b in zip(levels, levels[1:]) if a == 0 and b > 0)
    assert 30 <= bursts <= 100  # about one a minute
    assert sum(x > 0 for x in levels) / len(levels) < 0.1  # quiet most of the time
    assert 0.35 <= max(levels) <= 0.75


def test_ready_reaches_the_face(face, monkeypatch):
    """Once he's listening, the face is told, so its ship gives way to him (face/server.py)."""
    kinds = []
    srv = socket.create_server(("127.0.0.1", 0))

    def serve():
        conn, _ = srv.accept()
        while head := conn.recv(HEADER.size, socket.MSG_WAITALL):
            kind, size = HEADER.unpack(head)
            if size:
                conn.recv(size, socket.MSG_WAITALL)
            kinds.append(kind)

    threading.Thread(target=serve, daemon=True).start()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    fp = FacePlayer(48000, srv.getsockname()[1], proc)
    try:
        fp.ready()
        deadline = threading.Event()
        for _ in range(50):
            if b"L" in kinds:
                break
            deadline.wait(0.05)
        assert b"L" in kinds and fp.fallback is None
    finally:
        fp.close()
        proc.kill()


def test_the_ship_turns_in_the_face_window(tmp_path):
    """The face's start-up ship (face/ship.py): drawn from the monitor's line set; none without it."""
    import shutil

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "face"))
    import ship

    assert ship.load(tmp_path / "none.js") is None  # his still, as before
    if not shutil.which("node"):
        pytest.skip("no node")
    js = tmp_path / "ship.js"
    js.write_text("window.SHIP = { v: [[0, 0, 0], [4, 1, 0], [4, -1, 1]], e: [[0, 1], [1, 2], [2, 0]] };")
    points, lines = ship.load(js)
    img = ship.Ship(points, lines).draw(3.0, (320, 180))
    assert img.shape == (180, 320, 3) and img.any()


def _stage():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "face"))
    import stage
    return stage


def test_the_ship_until_hes_up_then_a_cut_and_a_fade():
    S = _stage()
    st = S.Stage(0.0)
    assert st.at(5.0) == ("ship", 1.0)
    assert st.up(10.0) and not st.up(10.1)  # a second "up" changes nothing
    assert st.at(10.1) == ("black", 0.0)
    what, a = st.at(10.0 + S.BLACK_S + S.FADE_S / 2)
    assert what == "face" and 0.4 < a < 0.6
    assert st.at(11.0) == ("face", 1.0) and not st.up(12.0)  # already his face: nothing


def test_dozing_off_fades_to_the_ship_and_his_name_brings_him_back():
    S = _stage()
    st = S.Stage(0.0)
    st.up(0.0)
    assert st.at(5.0) == ("face", 1.0)
    assert st.dozed(20.0) and not st.dozed(20.1)
    what, a = st.at(20.0 + S.FACE_OUT_S / 2)
    assert what == "face" and 0.4 < a < 0.6  # his face going, as his eyes close
    what, a = st.at(20.0 + S.FACE_OUT_S + S.OUT_S / 2)
    assert what == "ship" and 0.4 < a < 0.6  # the ship coming
    assert st.at(30.0) == ("ship", 1.0)
    assert st.up(40.0) and st.at(40.1) == ("black", 0.0) and st.at(41.0) == ("face", 1.0)


def test_called_while_he_fades_out_he_comes_straight_back():
    S = _stage()
    st = S.Stage(0.0)
    st.up(0.0)
    st.at(5.0)
    st.dozed(20.0)
    assert st.up(20.2)  # mid fade-out
    assert st.at(20.3) == ("black", 0.0) and st.at(21.0) == ("face", 1.0)


def test_no_ship_his_face_all_along():
    S = _stage()
    st = S.Stage(0.0, ship=False)
    assert st.at(1.0) == ("face", 1.0) and not st.dozed(2.0) and not st.up(3.0)
    assert st.at(4.0) == ("face", 1.0)


def test_up_from_the_link_thread_while_the_window_reads():
    S = _stage()
    st = S.Stage(0.0)
    t = threading.Thread(target=st.up, args=(1.0,))
    t.start()
    t.join()
    assert st.at(1.1) == ("black", 0.0)


def test_the_overview_stays_inside_the_old_monitors_glass(tmp_path):
    """The screensaver's overview (face/overview.py): drawn within the middle the old monitor shows, every
    gauge reading or "--" when it can't be read."""
    import shutil

    if not shutil.which("node"):
        pytest.skip("no node")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "face"))
    import overview
    import ship

    got = ship.load()
    if got is None:
        pytest.skip("no ship")
    ov = overview.Overview(ship.Ship(*got), (1820, 1024))
    ov.begin()
    w, h = 1820, 1024
    seen = int(h * overview.SAFE_ASPECT)
    for t, stats in ((0.0, {}), (11.9, {"cpu": 99.0, "gpu": 50.0, "gpu_temp": 85.0, "ram": 40.0, "vram": 100.0})):
        img = ov.draw(t, stats)
        assert img.shape == (h, w, 3)
        lit = np.argwhere(img.max(axis=2) > 40)
        assert lit[:, 1].min() >= (w - seen) // 2 and lit[:, 1].max() <= (w + seen) // 2
        assert lit[:, 0].min() >= h * 0.05 and lit[:, 0].max() <= h * 0.95


def test_the_scanline_spacing_follows_the_window():
    """The overview's strokes are spread to about a scanline, which is further apart in a smaller window
    (face/screen.py's shader: the glass's height over three, at most 360 lines)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "face"))
    import screen

    s = screen.Screen.__new__(screen.Screen)
    s.crt, s.frame_size, s.lines, s.bezel, s.hole, s.aspect = True, (1820, 1024), 360, 0.065, (0.14, 0.16, 0.71, 0.68), 1.28
    full_hd, small = s.scanline_rows((1920, 1080)), s.scanline_rows((920, 720))
    assert 3.5 < full_hd < 5 and small > 5.5
    s.crt = False
    assert s.scanline_rows((1920, 1080)) == 0.0


def test_the_power_light_wavers_gently():
    """The monitor's green power light brightens and dims a little, as with a wavering supply
    (5 December): never a jump, never far from steady, and now and then a brief dip."""
    import sys
    sys.path.insert(0, str(Path(__file__).parents[1] / "face"))
    from screen import Hum, led_spot

    h = Hum(seed=1)
    levels = [h.level(i / 50) for i in range(50 * 600)]  # ten minutes at 50 Hz
    assert 0.8 < min(levels) < 0.95 and 1.02 < max(levels) < 1.12
    assert max(abs(a - b) for a, b in zip(levels, levels[1:])) < 0.04  # eased: no flicker jumps
    case = np.zeros((100, 200, 4), np.uint8)
    case[..., 3] = 255
    case[..., :3] = (100, 90, 70)
    case[80:86, 150:156, :3] = (120, 255, 140)  # a green light
    x, y, r = led_spot(case)
    assert abs(x - 152.5 / 200) < 0.01 and abs(y - 82.5 / 100) < 0.01 and 0.02 < r < 0.05
    case[80:86, 150:156, :3] = (100, 90, 70)
    assert led_spot(case) is None  # no light, nothing wavers
