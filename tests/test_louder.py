"""His voice made louder at the speakers (app/louder.py): next to a video at full volume he sounded
quiet (5 December). Raised, never clipped, the same a block at a time."""

import numpy as np

from app.louder import CEILING, KNEE, louder


def test_no_gain_leaves_it_alone():
    x = np.linspace(-1, 1, 101, dtype=np.float32)
    assert louder(x, 0.0) is x


def test_quiet_speech_is_raised_by_the_gain_exactly():
    x = (0.2 * np.sin(np.linspace(0, 60, 4800))).astype(np.float32)  # well under the knee once raised
    y = louder(x, 4.0)
    assert np.allclose(y, x * 10 ** (4 / 20), atol=1e-6) and y.dtype == np.float32


def test_peaks_are_rounded_off_never_clipped():
    x = np.linspace(-1, 1, 2001, dtype=np.float32)  # his loudest peaks reach -0.1 dBFS
    y = louder(x, 4.0)
    assert np.abs(y).max() < CEILING
    assert np.all(np.diff(y) > 0)  # still in order: bent, not flattened
    raised = x * 10 ** (4 / 20)
    assert np.allclose(y[np.abs(raised) <= KNEE], raised[np.abs(raised) <= KNEE], atol=1e-6)


def test_a_block_at_a_time_is_the_same_as_all_at_once():
    rng = np.random.default_rng(5)
    x = np.clip(rng.normal(0, 0.3, 48000), -1, 1).astype(np.float32)
    whole = louder(x.copy(), 4.0)
    blocks = np.concatenate([louder(x[i:i + 960].copy(), 4.0) for i in range(0, len(x), 960)])
    assert np.array_equal(whole, blocks)
