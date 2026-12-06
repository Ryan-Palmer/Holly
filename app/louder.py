"""Holly's voice made louder at the speakers, a limiter keeping his peaks under full scale.

VoxCPM speaks at about -18 LUFS (-15 to -19.5 a sentence, measured on 5 December), while YouTube
plays at about -14: next to a video at full volume he sounded quiet. His peaks already reach -0.1
to -3 dBFS, so a plain gain would clip them.

The first answer (5 December) bent each sample over a knee towards the ceiling. That's a
waveshaper: at +4 dB it squashed his loudest peaks by up to 4 dB, a sample at a time, and the
distortion was only 23 to 35 dB under his voice. He sounded as if he clipped (6 December).

So this is a limiter: it turns the whole signal down, smoothly, just before a peak, and holds it
down for HOLD_S before letting it back up. A gain that moves over 5 ms and stays put for 80 ms
changes the level, not the wave's shape (his voice's period is about 10 ms). It looks LOOKAHEAD_S
ahead, so his voice leaves the speakers that much later: the callers move their clocks by `delay_s`.

Done at the speakers (the face's audio callback, or the plain player's), so the face's lip sync
hears his voice as it was made. The echo canceller's reference is the output's loopback, so it
hears him at the new level.

Numpy only, no Python loop over samples: face/server.py, in its own environment and inside its
audio callback, uses it too.
"""

from __future__ import annotations

import numpy as np

CEILING = 0.89  # -1 dBFS: nothing goes past it, leaving room for Windows' mix with a video
LOOKAHEAD_S = 0.005  # how far ahead a peak is seen: the gain comes down over this long
HOLD_S = 0.08  # how long it stays down after a peak, before coming back up over LOOKAHEAD_S


def sliding_min(a: np.ndarray, w: int) -> np.ndarray:
    """The minimum of every `w` in a row of `a` (len(a) - w + 1 of them), in linear time
    (van Herk / Gil-Werman: running minima forwards and backwards within blocks of `w`)."""
    n = len(a)
    k = -(-n // w)
    padded = np.full(k * w, np.inf)
    padded[:n] = a
    blocks = padded.reshape(k, w)
    fwd = np.minimum.accumulate(blocks, axis=1).ravel()
    bwd = np.minimum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1].ravel()
    return np.minimum(bwd[:n - w + 1], fwd[w - 1:n])


class Limiter:
    """`gain_db` on a stream fed a block at a time, its peaks held under CEILING. Its output is
    the input `delay_s` later; a block at a time gives the same as all of it at once.

    Feed it every block the speakers play, silence included, so the last few ms of a sentence
    come out after it."""

    def __init__(self, gain_db: float, rate: int = 48000):
        self.gain = 10 ** (gain_db / 20)
        self.d = max(1, round(LOOKAHEAD_S * rate))
        self.r = max(self.d, round(HOLD_S * rate))  # at least d, so a peak is always covered
        self.delay_s = self.d / rate
        self.reset()

    def reset(self) -> None:
        self.held = np.zeros(self.d, np.float32)  # the last d samples in, raised, still to go out
        self.need = np.ones(self.r + self.d)  # the gain each recent sample in needed, at most 1

    def __call__(self, block: np.ndarray) -> np.ndarray:
        """The next len(block) samples out: raised, peaks held down, `d` samples behind `block`."""
        n = len(block)
        if not n:
            return block
        raised = block.astype(np.float32) * np.float32(self.gain)
        loud = np.abs(raised) > CEILING
        need = np.ones(n)
        need[loud] = CEILING / np.abs(raised[loud])
        needs = np.concatenate([self.need, need])
        if needs.min() >= 1.0:  # nothing near the ceiling, now or HOLD_S back: the gain alone
            gain = None
        else:
            # A sample's gain: the least needed over the HOLD_S before it, averaged over the
            # next d. A peak's own gain then covers it: every value averaged saw the peak.
            held = sliding_min(needs, self.r + 1)  # d + n of them, from d samples back
            c = np.concatenate([[0.0], np.cumsum(held)])
            gain = ((c[self.d:self.d + n] - c[:n]) / self.d).astype(np.float32)
        both = np.concatenate([self.held, raised])
        out = both[:n] if gain is None else both[:n] * gain
        self.held = both[n:].copy()
        self.need = needs[-(self.r + self.d):]
        return np.clip(out, -CEILING, CEILING).astype(np.float32, copy=False)
