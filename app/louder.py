"""Holly's voice made louder at the speakers, its peaks rounded off rather than clipped.

VoxCPM speaks at about -18 LUFS (-15 to -19.5 a sentence, measured on 5 December), while YouTube
plays at about -14: next to a video at full volume he sounded quiet. His peaks already reach -0.1
to -3 dBFS, so a plain gain would clip them. Above KNEE, the peaks are bent smoothly towards
CEILING instead: no lookahead, so no delay, and a block at a time gives the same result as all of
it at once.

Done at the speakers (the face's audio callback, or the plain player's), so the face's lip sync
hears his voice as it was made. The echo canceller's reference is the output's loopback, so it
hears him at the new level.

Numpy only: face/server.py, in its own environment, imports it too.
"""

from __future__ import annotations

import numpy as np

KNEE = 0.7  # -3.1 dBFS: below it, the gain alone
CEILING = 0.98  # -0.2 dBFS: nothing goes past it


def louder(block: np.ndarray, gain_db: float) -> np.ndarray:
    """`block` (float32, -1 to 1) raised by `gain_db`, its peaks over KNEE bent towards CEILING.
    0 dB leaves it alone."""
    if not gain_db:
        return block
    y = block * np.float32(10 ** (gain_db / 20))
    over = np.abs(y) > KNEE
    if over.any():
        room = CEILING - KNEE
        a = np.abs(y[over])
        y[over] = np.sign(y[over]) * (KNEE + room * np.tanh((a - KNEE) / room))
    return y.astype(np.float32, copy=False)
