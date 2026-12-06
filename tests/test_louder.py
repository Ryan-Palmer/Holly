"""His voice made louder at the speakers (app/louder.py): next to a video at full volume he sounded
quiet (5 December). Peaks rounded off a sample at a time then sounded like clipping (6 December),
so a limiter: raised, never past the ceiling, the wave's shape kept, the same a block at a time."""

import numpy as np

from app.louder import CEILING, Limiter, sliding_min

SR = 48000


def run(x, gain_db=4.0, block=960):
    lim = Limiter(gain_db, SR)
    return lim, np.concatenate([lim(x[i:i + block]) for i in range(0, len(x), block)])


def test_its_sliding_minimum_is_the_plain_one():
    rng = np.random.default_rng(1)
    a = rng.random(1000)
    for w in (1, 7, 241, 1000):
        plain = np.array([a[i:i + w].min() for i in range(len(a) - w + 1)])
        assert np.array_equal(sliding_min(a, w), plain)


def test_quiet_speech_is_the_gain_exactly_a_lookahead_late():
    x = (0.2 * np.sin(np.linspace(0, 600, SR))).astype(np.float32)  # well under the ceiling raised
    lim, y = run(x)
    d = lim.d
    assert d == 240 and lim.delay_s == 0.005
    assert np.all(y[:d] == 0)
    assert np.allclose(y[d:], x[:-d] * 10 ** (4 / 20), atol=1e-6) and y.dtype == np.float32


def test_peaks_never_pass_the_ceiling():
    rng = np.random.default_rng(5)
    x = np.clip(rng.normal(0, 0.4, SR), -1, 1).astype(np.float32)  # his peaks reach -0.1 dBFS
    _, y = run(x)
    assert np.abs(y).max() <= CEILING


def test_a_steady_tone_over_the_ceiling_keeps_its_shape():
    # The old knee bent a 150 Hz tone like this into harmonics 23-35 dB down. Turned down, not
    # bent, it stays a sine: its harmonics far below it.
    t = np.arange(SR) / SR
    x = (0.95 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    _, y = run(x)
    steady = y[SR // 2:]
    spectrum = np.abs(np.fft.rfft(steady * np.hanning(len(steady))))
    hz = np.fft.rfftfreq(len(steady), 1 / SR)
    tone = spectrum[np.abs(hz - 150) < 5].max()
    harmonics = max(spectrum[np.abs(hz - 150 * k) < 5].max() for k in range(2, 8))
    assert 20 * np.log10(harmonics / tone) < -60
    assert 0.8 * CEILING < np.abs(steady).max() <= CEILING  # turned down to the ceiling, no lower


def test_the_gain_does_not_follow_each_cycle_of_his_voice():
    # Gain riding a 10 ms pitch period is a waveshaper again: once down for a peak, it stays down
    # through the next cycles of a held loud vowel.
    t = np.arange(SR // 4) / SR
    x = (0.95 * np.sin(2 * np.pi * 100 * t)).astype(np.float32)
    _, y = run(x)
    raised = x * np.float32(10 ** (4 / 20))
    d = 240
    gain = y[d + 2400:] / np.where(np.abs(raised[2400:-d]) > 0.1, raised[2400:-d], np.nan)
    assert np.nanmax(gain) - np.nanmin(gain) < 0.01


def test_a_block_at_a_time_is_the_same_as_all_at_once():
    rng = np.random.default_rng(5)
    x = np.clip(rng.normal(0, 0.4, SR), -1, 1).astype(np.float32)
    whole = Limiter(4.0, SR)(x)
    for block in (960, 441, 100):
        assert np.allclose(run(x, block=block)[1], whole, atol=1e-6)


def test_the_last_of_a_sentence_comes_out_in_the_silence_after_it():
    x = (0.2 * np.sin(np.linspace(0, 60, 4800))).astype(np.float32)
    lim = Limiter(4.0, SR)
    y = np.concatenate([lim(x), lim(np.zeros(960, np.float32))])
    assert np.allclose(y[lim.d:lim.d + len(x)], x * 10 ** (4 / 20), atol=1e-6)
    assert np.all(y[lim.d + len(x):] == 0)


def test_reset_forgets_what_it_held():
    lim = Limiter(4.0, SR)
    lim(np.full(960, 0.9, np.float32))
    lim.reset()
    assert np.all(lim(np.zeros(960, np.float32)) == 0)
