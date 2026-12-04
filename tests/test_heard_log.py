"""Each utterance in the event log, kept or not (listen._log_heard, stt.whisper_stats): over a
phone's mic in the bath (3 December), a quarter of the lines were "Thank you." from noise, and the
log held only the lines let through, without how sure Whisper was or how soon after his voice."""

import dataclasses
import json
import wave
from types import SimpleNamespace

import numpy as np

from app import events as ev
from app import listen
from app.stt import whisper_stats


def seg(logprob, no_speech, compression):
    return SimpleNamespace(avg_logprob=logprob, no_speech_prob=no_speech, compression_ratio=compression)


def test_whisper_stats_take_the_worst_segment():
    s = whisper_stats("Thank you.", False, [seg(-0.2, 0.1, 1.1), seg(-0.9, 0.7, 1.4)])
    assert s == dict(text="Thank you.", noise=False, logprob=-0.9, no_speech=0.7, compression=1.4)
    assert whisper_stats("", True, [])["logprob"] == 0.0


def make(tmp_path, cfg, save):
    holly = listen.ListeningHolly.__new__(listen.ListeningHolly)
    holly.cfg = dataclasses.replace(cfg, listen=dataclasses.replace(cfg.listen, save_heard=save))
    holly.events = ev.EventLog(tmp_path / "events")
    holly.stt = SimpleNamespace(last=whisper_stats("Thank you.", False, [seg(-0.5, 0.4, 1.0)]))
    holly.turns, holly.heard_n, holly.spoke_until = 3, 0, 100.0
    return holly


def logged(tmp_path):
    return [json.loads(line) for f in (tmp_path / "events").glob("*.jsonl")
            for line in f.read_text(encoding="utf-8").splitlines()]


def test_an_utterance_is_logged_with_its_timing_and_level(tmp_path, cfg):
    holly = make(tmp_path, cfg, save=False)
    audio = np.full(16_000, 0.1, dtype=np.float32)
    holly._log_heard(SimpleNamespace(audio=audio, duration_ms=1000), 100.4, "for him")
    [e] = [e for e in logged(tmp_path) if e["kind"] == "utterance"]
    assert e["outcome"] == "for him" and e["text"] == "Thank you." and e["no_speech"] == 0.4
    assert e["after_him_s"] == 0.4 and e["duration_s"] == 1.0 and e["level_db"] == -20.0
    assert e["clip"] is None and not (tmp_path / "heard_clips").exists()  # your voice: not kept unless asked


def test_its_audio_is_kept_only_when_asked(tmp_path, cfg):
    holly = make(tmp_path, cfg, save=True)
    holly._log_heard(SimpleNamespace(audio=np.zeros(1600, dtype=np.float32), duration_ms=100), 101.0, "noise")
    [e] = [e for e in logged(tmp_path) if e["kind"] == "utterance"]
    with wave.open(str(tmp_path / "heard_clips" / e["clip"])) as w:
        assert w.getframerate() == 16_000 and w.getnframes() == 1600


def test_turns_and_replay_pass_over_them(tmp_path, cfg):
    holly = make(tmp_path, cfg, save=False)
    holly._log_heard(SimpleNamespace(audio=np.zeros(160, dtype=np.float32), duration_ms=10), 100.1, "noise")
    holly.events.live("devices", None, mic="Microphone (Steam Streaming Microphone)", loopback=None, echo_delay_ms=None)
    assert ev.turns(logged(tmp_path)) == []
