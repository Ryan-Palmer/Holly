"""Echo cancellation (app/aec.py), without audio hardware: the far end's timeline, the resampler,
the canceller on a synthetic echo, and how the listener takes it up or falls back."""

import dataclasses

import numpy as np
import pytest

from app.aec import FRAME, LEAD_MS, RATE, EchoCanceller, ReferenceBuffer, Resampler
from app.listen import ECHO_TAIL_S, after_speaking, cancelling, only_his_name

WAKE = {"holly", "hollie", "holley"}


def ramp(n, start=0):
    return (np.arange(start, start + n) % 1000 / 1000).astype(np.float32)


def test_reference_reads_back_what_was_pushed_where_it_was_stamped():
    ref = ReferenceBuffer()
    for k in range(10):  # 10 ms blocks, stamped as they arrive
        ref.push(ramp(160, 160 * k), 1.0 + (k + 1) * 0.01)
    got = ref.read(1.0 + 0.1, 1600)
    assert np.allclose(got, ramp(1600))
    assert np.allclose(ref.read(1.05, 160), ramp(160, 640))  # the middle


def test_a_gap_with_nothing_played_reads_as_silence():
    """WASAPI sends no loopback blocks while the output is silent: the next block goes where its
    stamp says, not straight after the last."""
    ref = ReferenceBuffer()
    ref.push(np.ones(160, np.float32), 1.01)
    ref.push(np.ones(160, np.float32) * 2, 1.51)  # half a second later
    got = ref.read(1.51, 8160)  # 1.0 .. 1.51
    assert np.allclose(got[:160], 1) and np.allclose(got[-160:], 2)
    assert np.allclose(got[160:-160], 0)


def test_blocks_running_early_or_late_are_put_back_on_their_stamps():
    """Past the slack either way (dropped callbacks, a slow thread), a block goes where it was
    stamped, so the echo lag the canceller was told stays true."""
    ref = ReferenceBuffer(slack_ms=20)
    ref.push(np.ones(1600, np.float32), 1.1)  # 1.0 .. 1.1
    ref.push(np.full(160, 3.0, np.float32), 1.08)  # stamped 30 ms early: overwrites 1.07 .. 1.08
    assert np.allclose(ref.read(1.08, 160), 3.0)
    ref.push(np.full(160, 5.0, np.float32), 1.14)  # 50 ms late: 1.13 .. 1.14, silence before it
    assert np.allclose(ref.read(1.14, 160), 5.0)
    assert np.allclose(ref.read(1.13, 160), 0.0)
    # within the slack it's jitter: straight after the last block
    ref.push(np.full(160, 7.0, np.float32), 1.16)  # 10 ms past where it would go
    assert np.allclose(ref.read(1.15, 160), 7.0)


def test_what_hasnt_arrived_or_is_too_old_reads_as_silence():
    ref = ReferenceBuffer(seconds=1.0)
    assert np.allclose(ref.read(5.0, 512), 0)  # nothing pushed at all
    ref.push(np.ones(160, np.float32), 1.01)
    got = ref.read(1.02, 320)  # its second half not here yet
    assert np.allclose(got[:160], 1) and np.allclose(got[160:], 0)
    ref.push(np.ones(32000, np.float32) * 2, 3.01)  # two seconds on: the first block's gone
    assert np.allclose(ref.read(1.01, 160), 0)


@pytest.mark.parametrize("rate_in", [48_000, 44_100])
def test_the_resampler_turns_a_stereo_tone_into_16k_mono_seamlessly(rate_in):
    t = np.arange(rate_in) / rate_in  # one second
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    stereo = np.stack([tone, tone], axis=1).astype(np.float32)
    rs = Resampler(rate_in)
    blocks = np.array_split(stereo, 97)  # odd-sized blocks: the joins must be seamless
    out = np.concatenate([rs(b) for b in blocks])
    assert abs(len(out) - RATE) <= 1
    delay = (len(rs.taps) - 1) / 2 / rate_in  # the filter's
    expected = 0.5 * np.sin(2 * np.pi * 440 * (np.arange(len(out)) / RATE - delay))
    middle = slice(400, -200)
    assert np.max(np.abs(out[middle] - expected[middle])) < 0.02


def test_the_canceller_takes_a_synthetic_echo_out():
    """Noise played, and the mic hearing it 100 ms later, quieter, plus a little room noise:
    at least 15 dB of it gone once the canceller has settled."""
    rng = np.random.default_rng(0)
    seconds, block = 8, 512
    far = (rng.standard_normal(seconds * RATE) * 0.1).astype(np.float32)
    lag = int(0.1 * RATE)
    mic = np.zeros_like(far)
    mic[lag:] = 0.3 * far[:-lag]
    mic += (rng.standard_normal(len(mic)) * 0.0005).astype(np.float32)
    ref = ReferenceBuffer(seconds=10)
    t0 = 100.0
    # the loopback's whole stream, stamped as it would be (the far end leads the mic)
    for i in range(0, len(far), 160):
        ref.push(far[i:i + 160], t0 + (i + 160) / RATE)
    canceller = EchoCanceller(ref, delay_ms=100)
    out = np.concatenate([canceller.process(mic[i:i + block], t0 + (i + block) / RATE)
                          for i in range(0, len(mic) - block + 1, block)])
    settled = slice(4 * RATE, len(out))
    db = lambda x: 10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12)
    assert db(mic[:len(out)][settled]) - db(out[settled]) >= 15


def test_the_canceller_gives_back_as_many_samples_as_it_takes():
    """Blocks of 512 through 10 ms frames: one frame's lag, nothing lost or added."""
    class Passthrough:
        def process_reverse_stream(self, frame): pass
        def process_stream(self, frame): pass
        def set_stream_delay_ms(self, ms): self.ms = ms
    canceller = EchoCanceller(ReferenceBuffer(), delay_ms=100, apm_factory=Passthrough)
    x = (np.arange(512 * 20) % 2000 / 4000).astype(np.float32)
    out = np.concatenate([canceller.process(x[i:i + 512], 1.0 + i / RATE) for i in range(0, len(x), 512)])
    assert len(out) == len(x)
    lag = FRAME
    assert np.allclose(out[:lag], 0)
    assert np.allclose(out[lag:], x[:-lag], atol=2 / 32768)  # through int16 and back
    assert canceller.apm.ms == 100 - LEAD_MS


def test_jittery_mic_stamps_still_read_the_far_end_straight_through():
    """Mic stamps wobble by ±2 ms; reading the reference at each one spliced it every block (2-3 dB
    less echo removed, replaying the 30 November takes). Read straight on instead, back to the
    stamp only past the slack."""
    class Recorder:
        def __init__(self): self.reverse = []
        def process_reverse_stream(self, frame): self.reverse.append(np.frombuffer(frame.data, np.int16).copy())
        def process_stream(self, frame): pass
        def set_stream_delay_ms(self, ms): pass
    ref = ReferenceBuffer(seconds=10)
    far = ramp(5 * RATE)
    for i in range(0, len(far), 160):
        ref.push(far[i:i + 160], 10.0 + (i + 160) / RATE)
    canceller = EchoCanceller(ref, delay_ms=100, apm_factory=Recorder)
    rng = np.random.default_rng(1)
    for k in range(100):
        canceller.process(np.zeros(512, np.float32), 11.0 + (k + 1) * 512 / RATE + rng.uniform(-0.002, 0.002))
    got = np.concatenate(canceller.apm.reverse).astype(np.float32) / 32767
    diffs = np.diff(got)
    steps = np.round(diffs * 1000).astype(int) % 1000  # the ramp climbs 1/1000 a sample, wrapping at 1
    assert np.all(steps == 1), "the reference skipped or repeated samples"
    # and a jump past the slack is followed: 50 ms late
    before = canceller.read_end
    canceller.process(np.zeros(512, np.float32), before + LEAD_MS / 1000 + 512 / RATE + 0.05)
    assert canceller.read_end == pytest.approx(before + 512 / RATE + 0.05)


@pytest.mark.parametrize("text, alone", [
    ("Holly.", True),
    ("Holly?", True),
    ("Hey, Holly!", True),
    ("Hollie", True),
    ("Holly, what day is it today?", False),
    ("Hello, Holly.", False),  # a greeting: he answers it
    ("Thanks, Holly.", False),
    ("Hey.", False),  # not his name at all
    ("", False),
])
def test_only_his_name_is_just_his_name(text, alone):
    assert only_his_name(text, WAKE) is alone


def test_the_cleaned_mic_listens_with_its_own_thresholds(tmp_path):
    from app.config import load_config

    listen = load_config().listen
    cleaned = cancelling(listen)
    assert (cleaned.start_threshold, cleaned.end_threshold) == (listen.echo_start_threshold,
                                                                listen.echo_end_threshold)
    assert dataclasses.replace(cleaned, start_threshold=listen.start_threshold,
                               end_threshold=listen.end_threshold) == listen  # nothing else changed


def test_with_echo_cancellation_there_is_no_echo_tail():
    assert after_speaking(10.0, 10.6, 30.0, tail=0.0) == (10.6, 40.6)
    assert after_speaking(10.0, 10.6, 30.0)[0] == pytest.approx(10.6 + ECHO_TAIL_S)


def _holly(echo_cancel: bool):
    from app import listen
    from app.config import load_config

    cfg = load_config()
    holly = listen.ListeningHolly.__new__(listen.ListeningHolly)
    holly.cfg = dataclasses.replace(cfg, listen=dataclasses.replace(cfg.listen, echo_cancel=echo_cancel))
    holly.loopback = None
    holly.echo_tail = ECHO_TAIL_S
    return holly


def test_if_echo_cancellation_cant_start_he_listens_as_before(monkeypatch, capsys):
    from app import aec

    def no_loopback(*args, **kwargs):
        raise ValueError("No WASAPI loopback for an output device matching 'Speakers'")
    monkeypatch.setattr(aec, "Loopback", no_loopback)
    holly = _holly(True)
    before = holly.cfg.listen
    assert holly._start_echo_cancel() is None
    assert holly.cfg.listen == before and holly.echo_tail == ECHO_TAIL_S and holly.loopback is None
    assert "couldn't start" in capsys.readouterr().out


def test_when_it_starts_the_cleaned_mics_settings_are_used(monkeypatch):
    from types import SimpleNamespace
    from app import aec

    monkeypatch.setattr(aec, "Loopback", lambda device, reference: SimpleNamespace(device_name=device))
    monkeypatch.setattr(aec, "EchoCanceller", lambda reference, delay_ms: ("canceller", delay_ms))
    holly = _holly(True)
    listen = holly.cfg.listen
    assert holly._start_echo_cancel() == ("canceller", listen.echo_delay_ms)
    assert holly.cfg.listen == cancelling(listen)
    assert holly.echo_tail == 0.0 and holly.loopback is not None


def test_a_canceller_that_fails_leaves_the_raw_mic():
    """Raising in the audio callback would lose every block: the mic drops the canceller instead."""
    import asyncio
    from types import SimpleNamespace
    from app.mic import Mic

    class Broken:
        def process(self, block, captured):
            raise RuntimeError("apm gone")
    mic = Mic.__new__(Mic)
    mic.queue, mic._channels, mic.canceller, mic.canceller_failed = asyncio.Queue(), [0], Broken(), None
    queued = []
    mic._loop = SimpleNamespace(call_soon_threadsafe=lambda f, item: queued.append(item))
    t = SimpleNamespace(currentTime=1.0, inputBufferAdcTime=0.99)
    block = np.full((512, 1), 0.25, np.float32)
    mic._callback(block, 512, t, None)
    mic._callback(block, 512, t, None)
    assert len(queued) == 2 and np.allclose(queued[0][0], 0.25)  # the raw blocks, both
    assert mic.canceller is None and isinstance(mic.canceller_failed, RuntimeError)


def test_when_the_canceller_fails_he_listens_as_without_it(monkeypatch, capsys):
    from types import SimpleNamespace
    from app import aec

    monkeypatch.setattr(aec, "Loopback", lambda device, reference: SimpleNamespace(device_name=device))
    monkeypatch.setattr(aec, "EchoCanceller", lambda reference, delay_ms: "canceller")
    holly = _holly(True)
    raw = holly.cfg.listen
    holly._start_echo_cancel()
    closed = []
    holly.loopback = SimpleNamespace(close=lambda: closed.append(True))
    holly.detector = SimpleNamespace(cfg=holly.cfg.listen)
    holly._echo_failed(RuntimeError("apm gone"))
    assert holly.cfg.listen == raw and holly.detector.cfg == raw
    assert holly.echo_tail == ECHO_TAIL_S and holly.loopback is None and closed == [True]
    assert "Echo cancellation failed" in capsys.readouterr().out


def test_off_in_holly_toml_nothing_is_started(monkeypatch):
    from app import aec

    monkeypatch.setattr(aec, "Loopback", lambda *a: pytest.fail("opened a loopback"))
    holly = _holly(False)
    assert holly._start_echo_cancel() is None and holly.echo_tail == ECHO_TAIL_S
