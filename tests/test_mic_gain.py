"""The mic's level brought down when it runs over full scale (app/mic.py Gain): a phone on Steam
Link came in ~30x over (4 December), and the canceller, working in 16 bits, took out next to
nothing; over music his name went unheard."""

import numpy as np

from app.mic import Gain


def tone(peak, n=512):
    return (np.sin(np.linspace(0, 40, n)) * peak).astype(np.float32)


def test_under_full_scale_its_left_alone():
    g = Gain()
    b = tone(0.9)
    assert g.apply(b, 0.0) is b and g.gain == 1.0 and not g.changed  # the desk mic at home: untouched


def test_over_full_scale_its_brought_down_at_once():
    g = Gain()
    out = g.apply(tone(30.0), 0.0)
    assert g.changed and abs(np.abs(out).max() - Gain.TARGET) < 0.01 and g.loudest > 29


def test_it_rises_only_slowly_and_only_after_real_sound():
    g = Gain(0.01)
    t = 0.0
    for _ in range(40):  # 40 s of silence: no evidence, no rise
        g.apply(np.zeros(512, np.float32), t)
        t += 1.0
    assert g.gain == 0.01
    for _ in range(31):  # 30 s of sound well under: up 2 dB, no more
        g.apply(tone(10.0), t)  # 10 x 0.01 = 0.1 heard
        t += 1.0
    assert abs(g.gain - 0.01 * Gain.RISE) < 1e-6


def test_it_never_rises_past_one():
    g = Gain(0.95)
    t = 0.0
    for _ in range(31):
        g.apply(tone(0.1), t)
        t += 1.0
    assert g.gain == 1.0


def test_flat_tops_are_counted():
    g = Gain()
    b = tone(1.5)
    g.apply(np.clip(b, -1.0, 1.0), 0.0)  # clipped before it got here: a ceiling of 1.0
    assert g.flat_tops == 1
    g2 = Gain()
    g2.apply(tone(30.0), 0.0)  # smooth, however loud: nothing to count
    assert g2.flat_tops == 0


def test_the_level_is_logged_and_kept_for_that_mic(tmp_path):
    import json
    from types import SimpleNamespace

    from app import events as ev
    from app import listen

    holly = listen.ListeningHolly.__new__(listen.ListeningHolly)
    holly.events = ev.EventLog(tmp_path / "events")
    holly.mic = SimpleNamespace(device_name="Microphone (Steam Streaming Microphone) (Windows WASAPI)")
    g = Gain()
    g.apply(tone(30.0), 0.0)
    holly._gain_changed(g)
    assert not g.changed
    assert holly._gains() == {holly.mic.device_name: round(g.gain, 4)}
    logged = [json.loads(x) for f in (tmp_path / "events").glob("*.jsonl") for x in f.read_text().splitlines()]
    assert any(e["kind"] == "mic_gain" and e["loudest"] > 29 for e in logged)
