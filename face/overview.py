"""The ship's computer at rest: the screensaver the face window shows while Holly dozes.

The ship turning (ship.py), with a ship's-computer overview round it: the clock, gauges
fed by this PC's own load (the drive is the CPU, the reactor the GPU, its core
temperature the GPU's, the memory banks the RAM and VRAM), a scanner sweeping, and a
status log typing itself out. All drawn in the monitor's greens, within the middle 4:3
of the frame: the old-monitor look shows only that much (screen.py).

Stats are read on a thread, only while the overview shows, every STATS_S: the CPU and
RAM from Windows, the GPU from nvidia-smi. One that can't be read shows as "--"."""

from __future__ import annotations

import ctypes
import math
import random
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ship import BRIGHT, FAINT, Ship

DIM = (0x5A, 0xA8, 0x74)  # the monitor's --dim
HOT = (0xFF, 0xB0, 0x60)  # a gauge past its mark
STATS_S = 2.0
SAFE_ASPECT = 1.32  # the monitor picture's glass, width over height
MARGIN = 0.08  # of the safe box: the glass curves, its corners round
# Drawn this many times over and scaled down, for smooth edges; strokes about a scanline thick
# (the old monitor's 360 lines: 1 to 2 pixel lines and letters fell between them, jagged and
# cut off at the top, the user said, 3 December).
SUPER = 2
STROKE = 0.35  # of a layout unit
# Each row lit as brightly as the rows this far above and below it: a horizontal stroke 1 to 3
# pixels tall fell between the old monitor's scanlines (~3 pixels apart on this frame), so an
# I lost its bars and read as a T, and 3 as ] (the user: "dark pixels that make it look clipped").
SPREAD = 1
GAUGES = (  # label, stat, unit, full scale, mark (past it: HOT)
    ("DRIVE OUTPUT", "cpu", "%", 100, 85),
    ("REACTOR LOAD", "gpu", "%", 100, 90),
    ("CORE TEMP", "gpu_temp", "C", 100, 80),
    ("MEMORY BANKS", "ram", "%", 100, 90),
    ("DEEP STORE", "vram", "%", 100, 95),
)
LOG = tuple(f"{what:.<13} {state}" for what, state in (  # original lines: the ship ticking over
    ("NAVIGATION", "HOLDING COURSE"), ("LIFE SUPPORT", "NOMINAL"), ("SCANNERS", "NOTHING OF NOTE"),
    ("AUTOPILOT", "ENGAGED"), ("GALLEY", "UNATTENDED"), ("CREW", "OFF DUTY"), ("HULL", "HOLDING TOGETHER"),
    ("COMPUTER", "IQ 6000, DOZING"), ("COFFEE", "LOW"), ("THRUSTERS", "IDLE"), ("MAIL", "NONE TODAY"),
    ("ENGINEERING", "STILL HUMMING")))


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("consolab.ttf", "lucon.ttf", "courbd.ttf", "DejaVuSansMono-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


class Stats:
    """This PC's load, read on a thread while `wanted` is set."""

    def __init__(self):
        self.now: dict[str, float | None] = {k: None for _, k, *_ in GAUGES}
        self.wanted = threading.Event()
        self._cpu_last = None
        self._smi = shutil.which("nvidia-smi")
        threading.Thread(target=self._run, daemon=True, name="stats").start()

    def _run(self):
        while True:
            self.wanted.wait()
            try:
                self.now.update(self.read())
            except Exception:  # a stat that can't be read stays as it was
                pass
            time.sleep(STATS_S)

    def read(self) -> dict[str, float | None]:
        out = {"cpu": self._cpu(), "ram": self._ram()}
        out.update(self._gpu())
        return out

    def _cpu(self) -> float | None:
        if sys.platform != "win32":
            return None
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        now = (idle.value, kernel.value + user.value)  # kernel time includes idle
        last, self._cpu_last = self._cpu_last, now
        if last is None or now[1] == last[1]:
            return None
        return 100.0 * (1 - (now[0] - last[0]) / (now[1] - last[1]))

    @staticmethod
    def _ram() -> float | None:
        if sys.platform != "win32":
            return None

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "free", "pt", "pf", "vt", "vf", "ef")]

        s = Status()
        s.length = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return float(s.load)

    def _gpu(self) -> dict[str, float | None]:
        if not self._smi:
            return {}
        out = subprocess.run([self._smi, "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        util, temp, used, total = (float(x) for x in out.stdout.splitlines()[0].split(","))
        return {"gpu": util, "gpu_temp": temp, "vram": 100.0 * used / total}


class Overview:
    def __init__(self, ship: Ship, size: tuple[int, int]):
        self.ship, self.out = ship, size
        self.size = w, h = size[0] * SUPER, size[1] * SUPER
        bw = min(w, round(h * SAFE_ASPECT))  # the box the old monitor shows
        mx, my = round(bw * MARGIN), round(h * MARGIN)
        self.box = ((w - bw) // 2 + mx, my, (w + bw) // 2 - mx, h - my)
        x0, y0, x1, y1 = self.box
        self.unit = (y1 - y0) / 100  # layout in hundredths of the box's height
        u = self.unit
        # Text at least ~8 scanlines tall full screen at 1080 (~4 frame rows a line): at 6 it broke up.
        self.big, self.mid, self.small = _font(round(u * 5.6)), _font(round(u * 4.4)), _font(round(u * 3.8))
        self.stroke = max(1, round(u * STROKE))
        self.ship_box = (x0, y0 + 12 * u, x1 - 34 * u, y0 + 56 * u)
        self.scope = (x1 - 16 * u, y0 + 31 * u, 14 * u)  # centre x, y, radius
        self.log_x = x0 + 68 * u
        self.blips = [(random.uniform(0, 2 * math.pi), random.uniform(0.25, 0.9)) for _ in range(5)]
        self.started = time.time()
        self.starting = True  # Holly himself still starting: no "say Holly" yet
        self.back = self._background()

    def begin(self) -> None:
        """He's dozed off: the standby clock starts over."""
        self.started = time.time()
        self.starting = False

    def _background(self) -> Image.Image:
        """What doesn't move: frames, labels, the scope's rings."""
        img = Image.new("RGB", self.size)
        g = ImageDraw.Draw(img)
        x0, y0, x1, y1 = self.box
        u = self.unit
        g.text((x0, y0), "SHIP'S COMPUTER", font=self.big, fill=BRIGHT)

        g.line((x0, y0 + 10 * u, x1, y0 + 10 * u), fill=FAINT, width=self.stroke)
        g.line((x0, y0 + 58 * u, x1, y0 + 58 * u), fill=FAINT, width=self.stroke)
        for i, (label, *_rest) in enumerate(GAUGES):
            g.text((x0, y0 + (61 + i * 6) * u), label, font=self.small, fill=DIM)
        cx, cy, r = self.scope
        for f in (1.0, 0.66, 0.33):
            g.ellipse((cx - r * f, cy - r * f, cx + r * f, cy + r * f), outline=FAINT, width=self.stroke)
        g.line((cx - r, cy, cx + r, cy), fill=FAINT, width=self.stroke)
        g.line((cx, cy - r, cx, cy + r), fill=FAINT, width=self.stroke)
        g.text((cx, cy + r + u), "LONG-RANGE SCAN", font=self.small, fill=DIM, anchor="ma")
        g.text((self.log_x, y0 + 61 * u), "SHIP'S LOG", font=self.small, fill=DIM)
        return img

    def draw(self, t: float, stats: dict[str, float | None], spread: int = SPREAD) -> np.ndarray:
        """The overview `t` seconds in: (h, w, 3) RGB, each row spread `spread` rows up and down."""
        img = self.back.copy()
        g = ImageDraw.Draw(img)
        x0, y0, x1, y1 = self.box
        u = self.unit
        now = time.localtime()
        clock = time.strftime("%H:%M:%S", now)
        g.text((x1, y0), clock, font=self.big, fill=BRIGHT, anchor="ra")
        g.text((x1, y0 + 6 * u), time.strftime("%a %d %b %Y", now).upper(), font=self.small, fill=DIM, anchor="ra")

        sx0, sy0, sx1, sy1 = self.ship_box
        ship = self.ship.draw(t, (round(sx1 - sx0), round(sy1 - sy0)), fill=0.88, thin=self.stroke)
        img.paste(Image.fromarray(ship), (round(sx0), round(sy0)))

        bar_x0, bar_x1 = x0 + 28 * u, x0 + 52 * u
        for i, (_label, key, unit, full, mark) in enumerate(GAUGES):
            y = y0 + (61 + i * 6) * u
            v = stats.get(key)
            g.rectangle((bar_x0, y, bar_x1, y + 3 * u), outline=FAINT, width=self.stroke)
            if v is not None:
                frac = max(0.0, min(1.0, v / full))
                g.rectangle((bar_x0 + 0.8 * u, y + 0.8 * u, bar_x0 + 0.8 * u + (bar_x1 - bar_x0 - 1.6 * u) * frac,
                             y + 2.2 * u), fill=HOT if v >= mark else BRIGHT)
            text = "--" if v is None else f"{v:3.0f}{unit}"
            g.text((bar_x1 + 12 * u, y), text, anchor="ra", font=self.small, fill=HOT if v is not None and v >= mark else BRIGHT)

        cx, cy, r = self.scope
        sweep = (t / 4.0) % 1 * 2 * math.pi  # once round every 4 s
        for k in range(6):  # the sweep and its fading trail
            a = sweep - k * 0.06
            col = BRIGHT if k == 0 else tuple(round(c * (1 - k / 6)) for c in DIM)
            g.line((cx, cy, cx + r * math.cos(a), cy + r * math.sin(a)), fill=col, width=self.stroke)
        for ang, dist in self.blips:  # lit as the sweep passes, then fading
            since = (sweep - ang) % (2 * math.pi) / (2 * math.pi) * 4.0
            if since < 2.5:
                fade = 1 - since / 2.5
                bx, by, br = cx + r * dist * math.cos(ang), cy + r * dist * math.sin(ang), 0.9 * u
                g.ellipse((bx - br, by - br, bx + br, by + br), fill=tuple(round(c * fade) for c in BRIGHT))

        # The status log: a line types itself out every 3 s, the last few kept above it.
        step = int(t / 3.0)
        typed = (t % 3.0) / 1.2
        for row in range(4):
            n = step - 3 + row
            if n < 0:
                continue
            line = LOG[n % len(LOG)]
            if row == 3:
                line = line[:int(len(line) * min(1.0, typed))] + ("_" if int(t * 2) % 2 else "")
            g.text((self.log_x, y0 + (66 + row * 5) * u), line, font=self.small, fill=BRIGHT if row == 3 else DIM)

        dozing = int(time.time() - self.started)
        g.text((x0, y0 + 6 * u), ("STARTING UP " if self.starting else "STANDBY ") +
               f"{dozing // 3600}:{dozing // 60 % 60:02d}:{dozing % 60:02d}", font=self.small, fill=DIM)
        if int(t) % 2 == 0 and not self.starting:
            g.text(((x0 + x1) / 2, y0 + 95 * u), "SAY \"HOLLY\" TO WAKE", font=self.mid, fill=BRIGHT, anchor="ma")
        a = np.asarray(img.reduce(SUPER))
        out = a.copy()
        for k in range(1, spread + 1):
            np.maximum(out[k:], a[:-k], out=out[k:])
            np.maximum(out[:-k], a[k:], out=out[:-k])
        return out
