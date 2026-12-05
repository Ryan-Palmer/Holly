"""Whisper at an unsure pause (listen._start_early, _heard; vad.TurnDetector.early): 19% of turns
waited the full 1.5 s before Whisper started (29 November to 5 December). The turn as it stood at
the pause is transcribed during the wait, and used only if the turn ended as it stood."""

import asyncio
import dataclasses
import threading
import time
from types import SimpleNamespace

import numpy as np

from app import listen


class SlowWhisper:
    """Transcribes in 50 ms, noting how many run at once."""
    def __init__(self):
        self.calls, self.running, self.most, self.lock = [], 0, 0, threading.Lock()

    def transcribe(self, audio):
        with self.lock:
            self.running += 1
            self.most = max(self.most, self.running)
        time.sleep(0.05)
        with self.lock:
            self.running -= 1
        self.calls.append(len(audio))
        self.last = {"text": f"heard {len(audio)}", "logprob": -0.1}
        return f"heard {len(audio)}"


def holly(cfg, on=True):
    h = listen.ListeningHolly.__new__(listen.ListeningHolly)
    h.cfg = dataclasses.replace(cfg, listen=dataclasses.replace(cfg.listen, early_transcribe=on))
    h.stt, h._early, h._early_used, h._whisper = SlowWhisper(), None, False, asyncio.Lock()
    h.detector = SimpleNamespace(early=None)
    return h


def utterance(n):
    return SimpleNamespace(audio=np.zeros(n, np.float32), speech_end=0.0, duration_ms=n // 16)


def test_the_turn_ended_as_it_stood_its_early_text_is_used(cfg):
    async def go():
        h = holly(cfg)
        u = utterance(1600)
        h.detector.early = u
        h._start_early()
        h._start_early()  # the same pause, fed again: not transcribed twice
        await asyncio.sleep(0.1)  # the wait
        t0 = time.perf_counter()
        text = await h._heard(u)
        return h, text, time.perf_counter() - t0
    h, text, waited = asyncio.run(go())
    assert text == "heard 1600" and h._early_used and h.stt.calls == [1600]
    assert waited < 0.03 and h.stt.last["text"] == "heard 1600"


def test_more_said_after_the_pause_its_transcribed_afresh_one_at_a_time(cfg):
    async def go():
        h = holly(cfg)
        h.detector.early = utterance(1600)
        h._start_early()
        await asyncio.sleep(0.01)  # it's started
        return h, await h._heard(utterance(3200))  # the turn went on: a longer one ended
    h, text = asyncio.run(go())
    assert text == "heard 3200" and not h._early_used
    assert h.stt.calls == [1600, 3200] and h.stt.most == 1  # never two Whispers at once


def test_an_early_one_not_yet_started_is_skipped(cfg):
    async def go():
        h = holly(cfg)
        h.detector.early = utterance(1600)
        h._start_early()
        text = await h._heard(utterance(3200))
        await asyncio.sleep(0.1)
        return h, text
    h, text = asyncio.run(go())
    assert text == "heard 3200" and h.stt.calls == [3200]


def test_off_nothing_is_transcribed_early(cfg):
    async def go():
        h = holly(cfg, on=False)
        h.detector.early = u = utterance(1600)
        h._start_early()
        return h, await h._heard(u)
    h, text = asyncio.run(go())
    assert h.stt.calls == [1600] and not h._early_used
