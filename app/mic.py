"""Microphone capture: 16 kHz mono blocks, timestamped, into an asyncio queue."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import sounddevice as sd

from .player import find_device
from .vad import BLOCK, SAMPLE_RATE


class Gain:
    """The mic's level, brought down when it runs over full scale, before the echo canceller.

    Over a phone on Steam Link (4 December) the mic came in ~30 times over full scale (peaks of 31,
    12% of samples over 1.0): smooth, not clipped (no flat tops), but the canceller works in 16 bits
    and cut it off there, so it took out next to nothing, and over music his name went unheard.
    Replayed brought down to a sane level, it heard "Holly, could you pause the music please?"
    over the same music, and his own voice's tail stopped coming back as "Thank you."

    Down at once, to put the loudest block at TARGET, whenever one goes over full scale; up only
    slowly (RISE every RISE_EVERY_S, never past 1 or past TARGET for what's been heard), and only
    after real sound that stayed well under: silence never raises it. A gain that moves changes
    the echo's path under the canceller, so it moves seldom. Flat-topped blocks (three samples on
    end at the same peak magnitude) are counted: clipped before the PC, which no gain can undo."""

    TARGET = 0.5
    RISE = 10 ** (2 / 20)  # 2 dB
    RISE_EVERY_S = 30.0
    QUIET = 0.05  # under this (after the gain), a window is silence: no evidence to raise it

    def __init__(self, gain: float = 1.0):
        self.gain = min(1.0, max(gain, 1e-3))
        self.changed = False  # set on each change, cleared by whoever logs it
        self.loudest = 0.0  # the peak, before the gain, that brought it down last
        self.flat_tops = 0
        self._window_peak, self._window_start = 0.0, None

    def apply(self, block: np.ndarray, now: float) -> np.ndarray:
        peak = float(np.abs(block).max()) if block.size else 0.0
        if peak * self.gain > 1.0:
            self.gain, self.loudest, self.changed = self.TARGET / peak, peak, True
        if peak >= 0.98:
            a = np.abs(block)
            top = a >= peak * 0.9999
            if np.any(top[2:] & top[1:-1] & top[:-2]):
                self.flat_tops += 1
        if self._window_start is None:
            self._window_start = now
        self._window_peak = max(self._window_peak, peak)
        if now - self._window_start >= self.RISE_EVERY_S:
            heard = self._window_peak * self.gain
            if self.gain < 1.0 and self.QUIET < heard < self.TARGET / 2:
                self.gain = min(1.0, self.gain * self.RISE, self.TARGET / self._window_peak)
                self.changed = True
            self._window_peak, self._window_start = 0.0, now
        return block * self.gain if self.gain != 1.0 else block


class Mic:
    tap = None  # app.raw_tap.RawTap, when listen.save_raw is on
    gain: Gain | None = None  # its level, kept under full scale (listen.auto_gain)

    def __init__(self, host_api: str, device: str, channels: list[int], canceller=None):
        """`canceller`: an app.aec.EchoCanceller, which each block goes through before it's queued."""
        self.queue: asyncio.Queue[tuple[np.ndarray, float]] = asyncio.Queue()
        self.canceller = canceller
        self.tap = None  # app.raw_tap.RawTap: each block as it comes, before the canceller (listen.save_raw)
        self.canceller_failed: Exception | None = None  # why it was dropped, if it failed
        self._loop: asyncio.AbstractEventLoop | None = None
        index, api_name = find_device("input", host_api, device)
        info = sd.query_devices(index)
        self.device_name = f"{info['name']} ({api_name})"
        n = info["max_input_channels"]
        self._channels = [c - 1 for c in channels if 1 <= c <= n] or list(range(n))
        extra = sd.WasapiSettings(auto_convert=True) if "WASAPI" in api_name else None
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=n,
            dtype="float32",
            blocksize=BLOCK,
            latency="low",
            device=index,
            extra_settings=extra,
            callback=self._callback,
        )

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self.stream.start()

    def close(self) -> None:
        self.stream.stop()
        self.stream.close()

    def _callback(self, indata, frames, time_info, status) -> None:
        now = time.perf_counter()
        block = indata[:, self._channels].mean(axis=1).astype(np.float32)
        # When the block's last sample was captured, if the driver says.
        age = time_info.currentTime - time_info.inputBufferAdcTime
        captured = now - age + frames / SAMPLE_RATE if 0 < age < 1 else now
        if self.tap is not None:
            self.tap.add("mic", block, captured)
        if self.gain is not None:
            block = self.gain.apply(block, captured)
        if self.canceller is not None:
            try:
                block = self.canceller.process(block, captured)
            except Exception as e:  # raising here would lose every block: the raw mic from now on
                self.canceller, self.canceller_failed = None, e
        assert self._loop is not None
        self._loop.call_soon_threadsafe(self.queue.put_nowait, (block, captured))
