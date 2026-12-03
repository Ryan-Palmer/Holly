"""What the face window shows: Holly, or the ship (the screensaver), and the fades between.

The ship shows while Holly starts up and again once his face has dozed off, his eyes
closed (fading as they close). When he's up, or he's addressed by name, or he speaks (a timer due, a typed
line): a cut to black and he fades in. Dozing off: his face fades to black and the ship
fades in. Speech that isn't for him (the TV) doesn't bring him back: it wakes his face
behind the ship (Ditto needs ~0.6 s to come round), so he's ready if it was.

Plain logic, no pygame: told what happens, it says what to draw (tests/test_face.py)."""

from __future__ import annotations

import threading

BLACK_S, FADE_S = 0.25, 0.5  # coming up: the cut to black, then his fade-in
FACE_OUT_S = 1.0  # dozing off: his face to black as his eyes close (server.py's DOZE_STEP: ~1 s)
OUT_S = 0.5  # then the ship in from black


class Stage:
    def __init__(self, now: float, ship: bool = True):
        self.state = "ship" if ship else "face"  # ship, to_face, face, to_ship
        self.since = now
        self.ship = ship
        self.lock = threading.Lock()  # up() comes from the link's thread

    def up(self, now: float) -> bool:
        """He's up, addressed or speaking: back to his face. True if this starts the change."""
        with self.lock:
            if self.state in ("ship", "to_ship"):
                self.state, self.since = "to_face", now
                return True
            return False

    def dozed(self, now: float) -> bool:
        """His face has just dozed off (eyes closed): over to the ship. True if this starts it."""
        with self.lock:
            if self.ship and self.state == "face":
                self.state, self.since = "to_ship", now
                return True
            return False

    def at(self, now: float) -> tuple[str, float]:
        """What to draw: ("ship" | "face" | "black", brightness 0 to 1)."""
        with self.lock:
            gone = now - self.since
            if self.state == "to_face":
                if gone < BLACK_S:
                    return "black", 0.0
                if gone < BLACK_S + FADE_S:
                    return "face", (gone - BLACK_S) / FADE_S
                self.state, self.since = "face", self.since + BLACK_S + FADE_S
            elif self.state == "to_ship":
                if gone < FACE_OUT_S:
                    return "face", 1 - gone / FACE_OUT_S
                if gone < FACE_OUT_S + OUT_S:
                    return "ship", (gone - FACE_OUT_S) / OUT_S
                self.state, self.since = "ship", self.since + FACE_OUT_S + OUT_S
            return (self.state, 1.0)
