"""The ship, turning, for the face window while Holly starts up: the monitor's green wireframe
(app/monitor_ship.js), drawn as the monitor page draws it.

The line set is JavaScript, made for the page, so node runs it once and hands back the points;
without the file or node there's no ship, and the window shows his still as it did before."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SHIP_JS = Path(__file__).resolve().parent.parent / "app" / "monitor_ship.js"
BRIGHT, FAINT = (0x9D, 0xFF, 0xB8), (0x2F, 0x6A, 0x46)  # the monitor's --fg and --faint
GLOW = tuple(round(c * 0.22) for c in BRIGHT)  # the near side's halo, on black
PERIOD_S = 48.0  # one turn, as on the monitor
START = -0.75  # three quarters, prow to the right
TILT = 0.32  # tipped towards us, radians


def load(js: Path = SHIP_JS) -> tuple[np.ndarray, list[tuple[int, int]]] | None:
    """The ship's points (n, 3) and lines, or None if it can't be had."""
    node = shutil.which("node")
    if not js.exists() or not node:
        return None
    script = "globalThis.window = {};\n" + js.read_text(encoding="utf-8") + \
        "\nprocess.stdout.write(JSON.stringify(window.SHIP));"
    try:
        out = subprocess.run([node, "-"], input=script, capture_output=True, text=True, timeout=20, check=True)
        ship = json.loads(out.stdout)
        return np.array(ship["v"], dtype=np.float64), [tuple(e) for e in ship["e"]]
    except (subprocess.SubprocessError, OSError, ValueError, KeyError):
        return None


class Ship:
    def __init__(self, points: np.ndarray, lines: list[tuple[int, int]]):
        mid = (points.min(0) + points.max(0)) / 2
        self.pts = points - mid  # centred on its own middle
        self.lines = lines
        self.reach = float(np.hypot(self.pts[:, 0], self.pts[:, 2]).max())
        self.tall = float(np.abs(self.pts[:, 1]).max())

    def draw(self, t: float, size: tuple[int, int], fill: float = 0.7, thin: int = 0) -> np.ndarray:
        """The ship `t` seconds into its turn, on black: (h, w, 3) RGB for a (w, h) frame, at its
        widest `fill` of the frame, its lines `thin` pixels wide (0: by the frame's height)."""
        w, h = size
        ct, st = math.cos(TILT), math.sin(TILT)
        eye = self.reach * 3.2
        scale = min(w / 2 / self.reach, h / 2 / (self.tall * ct + self.reach * st)) * fill
        angle = START + t / PERIOD_S * 2 * math.pi
        ca, sa = math.cos(angle), math.sin(angle)
        x, y, z = self.pts.T
        x1, z1 = x * ca + z * sa, z * ca - x * sa  # turn about y
        y2, z2 = y * ct - z1 * st, z1 * ct + y * st  # then tip it towards us
        k = eye / (eye + z2)
        xs, ys = w / 2 + x1 * k * scale, h / 2 - y2 * k * scale
        img = Image.new("RGB", (w, h))
        g = ImageDraw.Draw(img)
        thin = thin or max(1, round(h / 600))
        near = [(a, b) for a, b in self.lines if z2[a] + z2[b] < 0]
        far = [(a, b) for a, b in self.lines if z2[a] + z2[b] >= 0]
        for a, b in far:
            g.line((xs[a], ys[a], xs[b], ys[b]), fill=FAINT, width=thin)
        for a, b in near:  # the glow first, then the line over it
            g.line((xs[a], ys[a], xs[b], ys[b]), fill=GLOW, width=thin * 3)
        for a, b in near:
            g.line((xs[a], ys[a], xs[b], ys[b]), fill=BRIGHT, width=thin)
        return np.asarray(img)
